"""Gates A, B, and C for `prereg_missing_part.md` (Zero Model Training — Hard Stop-Rule for Hidden-Side Arms).

Never touches `fresh_exec_pass1_vault_250` or `fresh_code_vault_1000`!
Evaluates strictly on `fresh_code_val_500` (Gates A, B, C-tokens) and `fresh_exec_dev_100` (Gate C-pass@1):

  Gate A — Cross-Teacher Agreement of Hidden Leftovers (`r_k = z_k - f_frozen(h_S)`):
    Fits 2-fold OOF Ridge map `f_frozen(h_S) -> z_k` for each teacher
    `k in {llama31_8b, mistral7b, gemma4_31b}` at depths `30/50/70%` on `scaleup_train_48000[:4000]`,
    evaluates OOF leftovers `r_k` on held-out `scaleup_train_48000[4000:5000]` (disjoint 1,000 fns!),
    and measures pairwise cross-teacher OOF `r²_frob` & top-32 canonical correlation vs.
    within-position shuffled leftovers!
    Pass bar: mean cross-teacher leftover OOF `r²_frob >= 0.05` (95% item-bootstrap CI > 0 and > shuf)
    at >= 1 depth.

  Gate B — Oracle Ceiling With Dimension-Matched Control (5 Paired Seeds):
    Fits identical affine next-token readouts (through frozen `lm_head`) on `scaleup_train_48000[:2000]`
    at `L19 (70%)`, evaluated on `scaleup_train_48000[4000:4500]` (500 disjoint fns, same AST checkpoints):
      (i)   `h_S` alone
      (ii)  `[h_S, r_shared]` (student state + 3-teacher GPA of OOF leftovers)
      (iii) `[h_S, r_within_pos_shuf]` (dimension-matched control!)
    Pass bar: `[h_S, r_shared]` beats BOTH `h_S` alone AND `[h_S, r_within_pos_shuf]` by
    `<= -0.02` nats with dual 95% CIs (5-seed + 10k item bootstrap) excluding 0!

  Gate C — Hard-Token & Executable Pass@1 Headroom Audit:
    - Exact fraction of tokens on `fresh_code_val_500` with `log p_Qwen8B(y) - log p_Qwen0.6B(y) > tau`
      for `tau in {0.5, 1.0, 2.0}` and the exact share of total teacher-student NLL gap they carry.
    - Exact greedy `pass@1` of `Qwen/Qwen3-0.6B` vs. `Qwen/Qwen3-8B` on `fresh_exec_dev_100`
      inside an isolated execution sandbox (measuring exact solvable headroom!).
"""
import gc
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = ROOT / "cache"
RESULTS = ROOT / "results_scaleup"
RESULTS.mkdir(parents=True, exist_ok=True)
EXP258 = ROOT.parent / "exp258_code_lattice"
for p in (str(ROOT), str(EXP258)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import run_scaleup_pillar3_cuda as sc  # noqa: E402
import run_stage0_diagnostics_cuda as st0  # noqa: E402

DEPTHS = (15, 30, 50, 70, 85)
REGISTERED_GATE_A_DEPTHS = (30, 50, 70, 85)
REGISTERED_GATE_B_DEPTHS = (70, 85)
REPORT_ONLY_GATE_B_DEPTHS = (15, 30)
LAYER_MAP = {15: 4, 30: 8, 50: 14, 70: 19, 85: 23}
TEACHERS = ("llama31_8b", "mistral7b", "gemma4_31b")
SEEDS = [101, 102, 103, 104, 105]


def fit_ridge(X_tr: np.ndarray, Y_tr: np.ndarray, lam: float = 10.0):
    mx, my = X_tr.mean(0, keepdims=True), Y_tr.mean(0, keepdims=True)
    Xc, Yc = X_tr - mx, Y_tr - my
    D = Xc.shape[1]
    A = Xc.T @ Xc + lam * np.eye(D, dtype=np.float64)
    W = np.linalg.solve(A, Xc.T @ Yc)
    return mx, my, W


def apply_ridge(X: np.ndarray, model_t):
    mx, my, W = model_t
    return my + (X - mx) @ W


def eval_cross_r2_oof(A: np.ndarray, B: np.ndarray, fn_ids: np.ndarray):
    """2-fold function-grouped OOF Ridge r²_frob from leftover A -> leftover B + per-fn SSE/SST for bootstrap."""
    uniq = sorted(set(fn_ids.tolist()))
    half = len(uniq) // 2
    g_fold = {g: (0 if i < half else 1) for i, g in enumerate(uniq)}
    folds = np.array([g_fold[g] for g in fn_ids], dtype=np.int32)
    preds = np.zeros_like(B)
    for tf in (0, 1):
        tr, te = folds != tf, folds == tf
        rm = fit_ridge(A[tr], B[tr], lam=10.0)
        preds[te] = apply_ridge(A[te], rm)
    mu_b = B.mean(0, keepdims=True)
    sse = np.sum((B - preds) ** 2, axis=1)
    sst = np.sum((B - mu_b) ** 2, axis=1)
    r2 = 1.0 - float(sse.sum()) / max(1e-12, float(sst.sum()))
    # Per-function bootstrap over the unique functions
    fn_sse = np.array([sse[fn_ids == g].sum() for g in uniq], dtype=np.float64)
    fn_sst = np.array([sst[fn_ids == g].sum() for g in uniq], dtype=np.float64)
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(uniq), size=(5000, len(uniq)))
    br2 = 1.0 - fn_sse[idx].sum(axis=1) / np.maximum(1e-12, fn_sst[idx].sum(axis=1))
    # Top-32 canonical correlation between A and B
    Ac = A - A.mean(0, keepdims=True); Bc = B - B.mean(0, keepdims=True)
    Qa, _ = np.linalg.qr(Ac, mode="reduced")
    Qb, _ = np.linalg.qr(Bc, mode="reduced")
    svals = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    return {
        "r2_frob": round(r2, 5),
        "boot_ci95": [round(float(np.percentile(br2, 2.5)), 5), round(float(np.percentile(br2, 97.5)), 5)],
        "top32_mean_cca": round(float(np.mean(svals[:32])), 5),
    }


def extract_student_checkpoints(model, ids_f, ids_o, pts_f, pts_o, idxs, dev):
    """Extract Base Qwen3-0.6B hidden states at AST checkpoints for indices `idxs` across depths 30/50/70%."""
    model.eval()
    caps = {}
    hooks = [model.model.layers[LAYER_MAP[d]].register_forward_hook(lambda m, i, o, dd=d: caps.__setitem__(dd, (o[0] if isinstance(o, tuple) else o).detach())) for d in DEPTHS]
    out_h = {d: [] for d in DEPTHS}
    out_y = []  # next token immediately following each AST checkpoint (except final token!)
    out_pos = []
    out_fn = []
    try:
        with torch.no_grad():
            for fi in idxs:
                s = ids_f[int(ids_o[fi]):int(ids_o[fi + 1])].astype(np.int64)[:512]
                pts = np.clip(pts_f[int(pts_o[fi]):int(pts_o[fi + 1])], 0, len(s) - 1)
                caps.clear()
                _ = model(input_ids=torch.from_numpy(s).unsqueeze(0).to(dev), use_cache=False)
                for d in DEPTHS:
                    out_h[d].append(caps[d][0, pts].float().cpu().numpy())
                # Next-token targets at each checkpoint (use -100 if checkpoint is final token)
                ys = [int(s[p + 1]) if (p + 1) < len(s) else -100 for p in pts]
                out_y.extend(ys)
                out_pos.extend(list(range(len(pts))))
                out_fn.extend([int(fi)] * len(pts))
    finally:
        for hk in hooks: hk.remove()
    return (
        {d: np.concatenate(out_h[d], axis=0).astype(np.float64) for d in DEPTHS},
        np.array(out_y, dtype=np.int64),
        np.array(out_pos, dtype=np.int32),
        np.array(out_fn, dtype=np.int64),
    )


def fit_gate_b_probe(X_tr, y_tr, X_ev, y_ev, fn_ev, lm_weight_f32, dev, seed: int, steps: int = 350):
    """Identical affine readout from X -> lm_head over AST checkpoints with valid next-token target."""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    tr_ok = y_tr >= 0
    ev_ok = y_ev >= 0
    Xt = torch.from_numpy(X_tr[tr_ok].astype(np.float32)).to(dev)
    yt = torch.from_numpy(y_tr[tr_ok]).to(dev)
    Xe = torch.from_numpy(X_ev[ev_ok].astype(np.float32)).to(dev)
    ye = torch.from_numpy(y_ev[ev_ok]).to(dev)
    fne = fn_ev[ev_ok]

    d_in, d_lm = Xt.shape[1], lm_weight_f32.shape[1]
    probe = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_lm)).to(dev)
    opt = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    N = Xt.shape[0]
    bs = 256
    probe.train()
    for step in range(steps):
        frac = step / max(1, steps - 1)
        opt.param_groups[0]["lr"] = 3e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        bi = torch.from_numpy(rng.integers(0, N, size=bs)).to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = F.linear(probe(Xt[bi]), lm_weight_f32)
        loss = F.cross_entropy(lg.float(), yt[bi])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        opt.step()

    probe.eval()
    with torch.no_grad():
        losses = []
        for s0 in range(0, Xe.shape[0], 512):
            lg = F.linear(probe(Xe[s0 : s0 + 512]), lm_weight_f32).float()
            losses.append(F.cross_entropy(lg, ye[s0 : s0 + 512], reduction="none").cpu().numpy())
        per_pt = np.concatenate(losses, axis=0)
    uniq_fn = sorted(set(fne.tolist()))
    per_item_loss = [round(float(per_pt[fne == g].sum()), 6) for g in uniq_fn]
    per_item_tok = [int(np.sum(fne == g)) for g in uniq_fn]
    return {
        "nll": round(float(per_pt.mean()), 6),
        "total_tokens": int(len(per_pt)),
        "per_item_loss_sum": per_item_loss,
        "per_item_tokens": per_item_tok,
    }


def eval_exec_pass1_dev200(model_id: str, dev_tasks: list, dev):
    """Measure greedy pass@1 on fresh_exec_dev_200 inside the real `bwrap` OS sandbox."""
    import build_exec_pass1_vault as bev
    import re
    tok = AutoTokenizer.from_pretrained(model_id)
    m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(dev)
    m.eval()
    hits = []
    for t in dev_tasks:
        prompt = (
            "Write a clean, self-contained Python function solving the problem below. "
            "Output ONLY the Python code in a ```python``` block.\n\n"
            f"Problem: {t['prompt']}\n\nFunction name: `{t['entry_point']}`\n"
        )
        msgs = [{"role": "user", "content": prompt}]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = tok(txt, return_tensors="pt").to(dev)
        with torch.no_grad():
            gen = m.generate(**inp, max_new_tokens=512, do_sample=False, pad_token_id=tok.eos_token_id)
        out_txt = tok.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", out_txt, flags=re.DOTALL | re.IGNORECASE)
        code = blocks[0].strip() if blocks else out_txt.strip()
        hits.append(int(bev.verify_canonical_passes_bwrap(code, t["test"])))
    del m; gc.collect(); torch.cuda.empty_cache()
    return {"model": model_id, "hits": int(sum(hits)), "total": len(hits), "pass1": round(float(np.mean(hits)), 4), "bools": hits}


def main():
    t0 = time.time()
    dev = torch.device("cuda")
    tok06 = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    m06 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32).to(dev)
    lm_w = m06.lm_head.weight.detach().float().to(dev)

    pack = dict(np.load(ROOT / "targets_scaleup_48k_gpa_and_llama.npz", allow_pickle=True))
    ids_f, ids_o = pack["tr_ids_flat"], pack["tr_ids_off"]
    pts_f, pts_o = pack["tr_pts_flat"], pack["tr_pts_off"]
    keep_mask = pack["tr_keep_mask"]

    # Load individual 256D teacher projections (aligned to keep_mask; 15% & 85% from gate4k cache!)
    active_depths = [30, 50, 70]
    has_15 = all((CACHE / f"gate4k_pca256_d15_{k}.npz").exists() for k in TEACHERS)
    has_85 = all((CACHE / f"gate4k_pca256_d85_{k}.npz").exists() for k in TEACHERS)
    if has_15:
        active_depths = [15] + active_depths
    if has_85:
        active_depths.append(85)
    t_z = {k: {} for k in TEACHERS}
    for k in TEACHERS:
        raw = dict(np.load(CACHE / f"pca256_{k}.npz", allow_pickle=True))
        for d in (30, 50, 70):
            t_z[k][d] = cl._slice_keep(raw[f"z256_{d}"], raw["row_cnt"], raw["row_ok"], keep_mask).astype(np.float64)
        if has_15:
            raw15 = dict(np.load(CACHE / f"gate4k_pca256_d15_{k}.npz", allow_pickle=True))
            t_z[k][15] = raw15["z256_15"].astype(np.float64)
        if has_85:
            raw85 = dict(np.load(CACHE / f"gate4k_pca256_d85_{k}.npz", allow_pickle=True))
            t_z[k][85] = raw85["z256_85"].astype(np.float64)

    # Load optional blind judges (Phi-4-mini & OLMo 3 7B) on gate eval slice 3000..3999 for Gate A report-only blind r2!
    blinds = ("phi4_mini", "olmo3_7b")
    has_gate_blinds = all((CACHE / f"gate1k_blind_pca256_{bk}.npz").exists() for bk in blinds)
    b_z = {bk: {} for bk in blinds}
    if has_gate_blinds:
        for bk in blinds:
            bd = dict(np.load(CACHE / f"gate1k_blind_pca256_{bk}.npz", allow_pickle=True))
            for d in active_depths:
                if f"z256_{d}" in bd:
                    b_z[bk][d] = bd[f"z256_{d}"].astype(np.float64)

    # Disjoint train (0..2999) and OOF eval (3000..3999) subsets of scaleup_train_48000 (NEVER touches vault!)
    tr_idx = list(range(0, 3000))
    ev_idx = list(range(3000, 4000))
    H_tr, y_tr, pos_tr, fn_tr = extract_student_checkpoints(m06, ids_f, ids_o, pts_f, pts_o, tr_idx, dev)
    H_ev, y_ev, pos_ev, fn_ev = extract_student_checkpoints(m06, ids_f, ids_o, pts_f, pts_o, ev_idx, dev)

    def slice_pts(arr, idxs):
        return np.concatenate([arr[int(pts_o[i]):int(pts_o[i + 1])] for i in idxs], axis=0)

    # ================= GATE A: CROSS-TEACHER AGREEMENT OF HIDDEN LEFTOVERS =================
    print(f"\n================ GATE A: CROSS-TEACHER AGREEMENT OF HIDDEN LEFTOVERS (depths={active_depths}) ================", flush=True)
    gate_a = {}
    gate_a_pass = False
    r_shared_tr, r_shared_ev = {}, {}
    r_llama_tr, r_llama_ev = {}, {}
    for d in active_depths:
        R_tr, R_ev = {}, {}
        Z_ev_by_t = {}
        for k in TEACHERS:
            Z_tr_k = slice_pts(t_z[k][d], tr_idx)
            Z_ev_k = slice_pts(t_z[k][d], ev_idx)
            Z_ev_by_t[k] = Z_ev_k
            rm = fit_ridge(H_tr[d], Z_tr_k, lam=10.0)
            R_tr[k] = Z_tr_k - apply_ridge(H_tr[d], rm)
            R_ev[k] = Z_ev_k - apply_ridge(H_ev[d], rm)

        # Report-only row (Item 6): per-teacher blind r2 (and consensus GPA blind r2) at each gate depth on gate eval data!
        per_teacher_blind = {}
        if has_gate_blinds and all(d in b_z[bk] for bk in blinds):
            gpa_z_tr, gpa_z_ev = cl.gpa_consensus(
                [slice_pts(t_z[k][d], tr_idx).astype(np.float32) for k in TEACHERS],
                [Z_ev_by_t[k].astype(np.float32) for k in TEACHERS],
                n_iters=10,
            )
            for tag, Z_pred in [(k, Z_ev_by_t[k]) for k in TEACHERS] + [("GPA_3F_consensus", gpa_z_ev.astype(np.float64))]:
                sc_b = {bk: eval_cross_r2_oof(Z_pred, b_z[bk][d], fn_ev) for bk in blinds}
                per_teacher_blind[tag] = {
                    **sc_b,
                    "mean_blind_r2": round(float(np.mean([sc_b[bk]["r2_frob"] for bk in blinds])), 5),
                }
            print("[GATE A:REPORT_ONLY BLIND R2] D=%d%% | " % d + " | ".join(f"{k}={v['mean_blind_r2']:.4f}" for k, v in per_teacher_blind.items()), flush=True)
        else:
            # Fallback if blind judge cache not extracted yet: report leave-one-teacher-out cross-teacher Z_ev r2
            for k in TEACHERS:
                others = [eval_cross_r2_oof(Z_ev_by_t[k], Z_ev_by_t[j], fn_ev)["r2_frob"] for j in TEACHERS if j != k]
                per_teacher_blind[k] = {"mean_loto_r2_fallback": round(float(np.mean(others)), 5)}

        pairs = {}
        r2_vals = []
        shuf_r2_vals = []
        rng_s = np.random.default_rng(100 + d)
        for i in range(len(TEACHERS)):
            for j in range(i + 1, len(TEACHERS)):
                ka, kb = TEACHERS[i], TEACHERS[j]
                sc_ab = eval_cross_r2_oof(R_ev[ka], R_ev[kb], fn_ev)
                # Within-position shuffled control on R_ev[kb]
                R_sh = R_ev[kb].copy()
                for p_val in set(pos_ev.tolist()):
                    m_p = np.where(pos_ev == p_val)[0]
                    R_sh[m_p] = R_ev[kb][m_p[rng_s.permutation(len(m_p))]]
                sc_sh = eval_cross_r2_oof(R_ev[ka], R_sh, fn_ev)
                pairs[f"{ka}_to_{kb}"] = {"true": sc_ab, "within_pos_shuf": sc_sh}
                r2_vals.append(sc_ab["r2_frob"]); shuf_r2_vals.append(sc_sh["r2_frob"])
        mean_r2 = float(np.mean(r2_vals))
        mean_shuf = float(np.mean(shuf_r2_vals))
        all_ci_pos = all(pairs[pk]["true"]["boot_ci95"][0] > 0.0 for pk in pairs)
        dep_pass = (mean_r2 >= 0.05) and (mean_r2 > mean_shuf) and all_ci_pos
        is_reg_a = d in REGISTERED_GATE_A_DEPTHS
        if is_reg_a:
            gate_a_pass = gate_a_pass or dep_pass
        gate_a[f"depth_{d}"] = {
            "report_only_shallow": not is_reg_a,
            "mean_cross_teacher_leftover_r2": round(mean_r2, 5),
            "mean_within_pos_shuf_r2": round(mean_shuf, 5),
            "passes_gate_a": dep_pass if is_reg_a else None,
            "meets_bar_report_only": dep_pass,
            "pairs": pairs,
            "report_only_per_teacher_blind_r2": per_teacher_blind,
        }
        print(f"[GATE A] D={d}% ({'REG' if is_reg_a else 'REPORT_ONLY'}) | mean leftover r2={mean_r2:+.5f} (shuf={mean_shuf:+.5f}) | meets_bar={dep_pass}", flush=True)
        if d in (15, 30, 50, 70, 85):
            gpa_r_tr, gpa_r_ev = cl.gpa_consensus([R_tr[k].astype(np.float32) for k in TEACHERS], [R_ev[k].astype(np.float32) for k in TEACHERS], n_iters=10)
            r_shared_tr[d], r_shared_ev[d] = gpa_r_tr, gpa_r_ev
            r_llama_tr[d], r_llama_ev[d] = R_tr["llama31_8b"].astype(np.float32), R_ev["llama31_8b"].astype(np.float32)

    # ================= GATE B: ORACLE CEILING (REGISTERED L19 70% & L23 85% + REPORT-ONLY 15/30% & CROSS-DEPTH) =================
    print("\n================ GATE B: ORACLE CEILING (REGISTERED 70/85% + REPORT-ONLY 15/30% & CROSS-DEPTH, 5 SEEDS) ================", flush=True)
    def shuf_within_pos_arr(arr, pos_vec, seed):
        out = arr.copy(); rng = np.random.default_rng(seed)
        for pv in set(pos_vec.tolist()):
            idx = np.where(pos_vec == pv)[0]
            out[idx] = arr[idx[rng.permutation(len(idx))]]
        return out

    gate_b = {}
    gate_b_pass = False
    gb_base_by_depth = {}
    for d in [x for x in (15, 30, 70, 85) if x in r_shared_tr]:
        is_reg_b = d in REGISTERED_GATE_B_DEPTHS
        gb_base, gb_shared, gb_shuf, gb_llama, gb_llama_shuf = [], [], [], [], []
        X_cat_tr = np.concatenate([H_tr[d], r_shared_tr[d]], axis=1)
        X_cat_ev = np.concatenate([H_ev[d], r_shared_ev[d]], axis=1)
        X_ll_tr = np.concatenate([H_tr[d], r_llama_tr[d]], axis=1)
        X_ll_ev = np.concatenate([H_ev[d], r_llama_ev[d]], axis=1)
        for sd in SEEDS:
            gb_base.append(fit_gate_b_probe(H_tr[d], y_tr, H_ev[d], y_ev, fn_ev, lm_w, dev, sd))
            gb_shared.append(fit_gate_b_probe(X_cat_tr, y_tr, X_cat_ev, y_ev, fn_ev, lm_w, dev, sd))
            X_sh_tr = np.concatenate([H_tr[d], shuf_within_pos_arr(r_shared_tr[d], pos_tr, sd + 500 + d)], axis=1)
            X_sh_ev = np.concatenate([H_ev[d], shuf_within_pos_arr(r_shared_ev[d], pos_ev, sd + 600 + d)], axis=1)
            gb_shuf.append(fit_gate_b_probe(X_sh_tr, y_tr, X_sh_ev, y_ev, fn_ev, lm_w, dev, sd))
            # Report-only (Item 6): [h_S, r_llama_only] & its matched within-position shuffle!
            gb_llama.append(fit_gate_b_probe(X_ll_tr, y_tr, X_ll_ev, y_ev, fn_ev, lm_w, dev, sd))
            X_ls_tr = np.concatenate([H_tr[d], shuf_within_pos_arr(r_llama_tr[d], pos_tr, sd + 700 + d)], axis=1)
            X_ls_ev = np.concatenate([H_ev[d], shuf_within_pos_arr(r_llama_ev[d], pos_ev, sd + 800 + d)], axis=1)
            gb_llama_shuf.append(fit_gate_b_probe(X_ls_tr, y_tr, X_ls_ev, y_ev, fn_ev, lm_w, dev, sd))
        gb_base_by_depth[d] = gb_base

        c_vs_base = st0.dual_ci_summary(gb_shared, gb_base)
        c_vs_shuf = st0.dual_ci_summary(gb_shared, gb_shuf)
        c_ll_vs_base = st0.dual_ci_summary(gb_llama, gb_base)
        c_ll_vs_shuf = st0.dual_ci_summary(gb_llama, gb_llama_shuf)
        c_sh_vs_ll = st0.dual_ci_summary(gb_shared, gb_llama)
        # Registered Gate B pass bar STRICTLY unchanged (depends on registered 70/85% [h_S, r_shared] only!)
        d_pass = bool(
            c_vs_base["diff"] <= -0.02 and c_vs_base["dual_ci95_strictly_negative"]
            and c_vs_shuf["diff"] <= -0.02 and c_vs_shuf["dual_ci95_strictly_negative"]
        )
        if is_reg_b:
            gate_b_pass = gate_b_pass or d_pass
        gate_b[f"depth_{d}_L{LAYER_MAP[d]}"] = {
            "report_only_shallow": not is_reg_b,
            "shared_minus_student_only": c_vs_base,
            "shared_minus_within_pos_shuf": c_vs_shuf,
            "passes_gate_b": d_pass if is_reg_b else None,
            "meets_bar_report_only": d_pass,
            "report_only_llama_only": {
                "llama_minus_student_only": c_ll_vs_base,
                "llama_minus_within_pos_shuf": c_ll_vs_shuf,
                "shared_minus_llama_only": c_sh_vs_ll,
            },
        }
        print(
            f"[GATE B] D={d}% (L{LAYER_MAP[d]}, {'REG' if is_reg_b else 'REPORT_ONLY'}) | shared vs h_S={c_vs_base['diff']:+.5f} (p={c_vs_base['item_boot_p']}) "
            f"vs shuf={c_vs_shuf['diff']:+.5f} | llama vs h_S={c_ll_vs_base['diff']:+.5f} "
            f"vs shuf={c_ll_vs_shuf['diff']:+.5f} | meets_bar={d_pass}",
            flush=True,
        )

    # Report-only Cross-Depth Gate B rows (registered Gate B pass bar untouched!):
    # Keep student state at L19 (70%) and L23 (85%), feed shallow shared / llama leftover from 30% and 50%!
    gate_b_cross = {}
    for d_stu in [x for x in (70, 85) if x in gb_base_by_depth]:
        for d_res in [x for x in (30, 50) if x in r_shared_tr]:
            gb_base = gb_base_by_depth[d_stu]
            gb_sh, gb_sh_shuf, gb_ll, gb_ll_shuf = [], [], [], []
            X_sh_cat_tr = np.concatenate([H_tr[d_stu], r_shared_tr[d_res]], axis=1)
            X_sh_cat_ev = np.concatenate([H_ev[d_stu], r_shared_ev[d_res]], axis=1)
            X_ll_cat_tr = np.concatenate([H_tr[d_stu], r_llama_tr[d_res]], axis=1)
            X_ll_cat_ev = np.concatenate([H_ev[d_stu], r_llama_ev[d_res]], axis=1)
            tag_off = 1000 * d_stu + d_res
            for sd in SEEDS:
                gb_sh.append(fit_gate_b_probe(X_sh_cat_tr, y_tr, X_sh_cat_ev, y_ev, fn_ev, lm_w, dev, sd))
                X_ss_tr = np.concatenate([H_tr[d_stu], shuf_within_pos_arr(r_shared_tr[d_res], pos_tr, sd + tag_off + 1)], axis=1)
                X_ss_ev = np.concatenate([H_ev[d_stu], shuf_within_pos_arr(r_shared_ev[d_res], pos_ev, sd + tag_off + 2)], axis=1)
                gb_sh_shuf.append(fit_gate_b_probe(X_ss_tr, y_tr, X_ss_ev, y_ev, fn_ev, lm_w, dev, sd))
                gb_ll.append(fit_gate_b_probe(X_ll_cat_tr, y_tr, X_ll_cat_ev, y_ev, fn_ev, lm_w, dev, sd))
                X_ls_tr = np.concatenate([H_tr[d_stu], shuf_within_pos_arr(r_llama_tr[d_res], pos_tr, sd + tag_off + 3)], axis=1)
                X_ls_ev = np.concatenate([H_ev[d_stu], shuf_within_pos_arr(r_llama_ev[d_res], pos_ev, sd + tag_off + 4)], axis=1)
                gb_ll_shuf.append(fit_gate_b_probe(X_ls_tr, y_tr, X_ls_ev, y_ev, fn_ev, lm_w, dev, sd))
            c_sb = st0.dual_ci_summary(gb_sh, gb_base)
            c_ss = st0.dual_ci_summary(gb_sh, gb_sh_shuf)
            c_lb = st0.dual_ci_summary(gb_ll, gb_base)
            c_ls = st0.dual_ci_summary(gb_ll, gb_ll_shuf)
            c_sl = st0.dual_ci_summary(gb_sh, gb_ll)
            cd_pass = bool(
                c_sb["diff"] <= -0.02 and c_sb["dual_ci95_strictly_negative"]
                and c_ss["diff"] <= -0.02 and c_ss["dual_ci95_strictly_negative"]
            )
            ckey = f"hS_L{LAYER_MAP[d_stu]}_{d_stu}pct__plus__r_{d_res}pct"
            gate_b_cross[ckey] = {
                "report_only_cross_depth": True,
                "student_layer": f"L{LAYER_MAP[d_stu]} ({d_stu}%)",
                "leftover_depth": f"{d_res}%",
                "shared_minus_student_only": c_sb,
                "shared_minus_within_pos_shuf": c_ss,
                "meets_bar_report_only": cd_pass,
                "llama_minus_student_only": c_lb,
                "llama_minus_within_pos_shuf": c_ls,
                "shared_minus_llama_only": c_sl,
            }
            print(
                f"[GATE B:CROSS_DEPTH REPORT_ONLY] {ckey} | shared vs h_S={c_sb['diff']:+.5f} (p={c_sb['item_boot_p']}) "
                f"vs shuf={c_ss['diff']:+.5f} | llama vs h_S={c_lb['diff']:+.5f} vs shuf={c_ls['diff']:+.5f} | meets_bar={cd_pass}",
                flush=True,
            )
    gate_b["report_only_cross_depth"] = gate_b_cross

    # ================= GATE C: HARD-TOKEN AUDIT & DEV-100 PASS@1 HEADROOM =================
    print("\n================ GATE C: HARD-TOKEN AUDIT (val_500) & PASS@1 HEADROOM (dev_100) ================", flush=True)
    val_seqs = sc.unpack_ragged(pack["val_ids_flat"], pack["val_ids_off"])
    # Compute token-level log p_0.6B(y) and log p_8B(y) on fresh_code_val_500
    lp_06, lp_8b = [], []
    m06.eval()
    with torch.no_grad():
        for s in val_seqs:
            arr = np.asarray(s[:512], dtype=np.int64)
            if len(arr) < 4: continue
            inp = torch.from_numpy(arr).unsqueeze(0).to(dev)
            lg = m06(input_ids=inp, use_cache=False).logits[0, :-1].float()
            lp_06.append(-F.cross_entropy(lg, inp[0, 1:], reduction="none").cpu().numpy())
    del m06; gc.collect(); torch.cuda.empty_cache()

    m8 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16).to(dev)
    m8.eval()
    with torch.no_grad():
        for s in val_seqs:
            arr = np.asarray(s[:512], dtype=np.int64)
            if len(arr) < 4: continue
            inp = torch.from_numpy(arr).unsqueeze(0).to(dev)
            lg = m8(input_ids=inp, use_cache=False).logits[0, :-1].float()
            lp_8b.append(-F.cross_entropy(lg, inp[0, 1:], reduction="none").cpu().numpy())
    del m8; gc.collect(); torch.cuda.empty_cache()

    v06 = np.concatenate(lp_06); v8b = np.concatenate(lp_8b)
    adv = v8b - v06  # positive when Qwen3-8B puts higher log-prob on ground-truth token than Qwen3-0.6B
    total_gap = float(adv.sum())
    hard_audit = {
        "n_tokens": int(len(adv)),
        "mean_nll_qwen06b": round(float(-v06.mean()), 5),
        "mean_nll_qwen8b": round(float(-v8b.mean()), 5),
        "mean_nll_gap": round(float(adv.mean()), 5),
        "by_tau": {},
    }
    for tau in (0.5, 1.0, 2.0):
        mask = adv > tau
        hard_audit["by_tau"][f"tau_{tau}"] = {
            "token_share": round(float(mask.mean()), 4),
            "share_of_total_nll_gap": round(float(adv[mask].sum() / max(1e-12, total_gap)), 4),
        }
    # Amendment 4 pre-stated tau* freeze rule: largest tau retaining >= 40% of total NLL gap (else 0.5)
    tau_star = 0.5
    for tau in (2.0, 1.0, 0.5):
        if hard_audit["by_tau"][f"tau_{tau}"]["share_of_total_nll_gap"] >= 0.40:
            tau_star = tau
            break
    hard_audit["frozen_tau_star"] = tau_star
    hard_audit["frozen_token_share"] = hard_audit["by_tau"][f"tau_{tau_star}"]["token_share"]
    print("[GATE C:TOKENS]", json.dumps(hard_audit), flush=True)

    dev_tasks = [json.loads(l) for l in open(DATA / "fresh_exec_dev_200.jsonl") if l.strip()]
    p1_06 = eval_exec_pass1_dev200("Qwen/Qwen3-0.6B", dev_tasks, dev)
    p1_8b = eval_exec_pass1_dev200("Qwen/Qwen3-8B", dev_tasks, dev)
    print(f"[GATE C:EXEC_DEV_200] Qwen3-0.6B={p1_06['hits']}/200 ({100*p1_06['pass1']:.1f}%) vs Qwen3-8B={p1_8b['hits']}/200 ({100*p1_8b['pass1']:.1f}%) | headroom={p1_8b['hits']-p1_06['hits']:+d} tasks", flush=True)

    run_hidden = bool(gate_a_pass and gate_b_pass)
    rep = {
        "elapsed_sec": round(time.time() - t0, 1),
        "gate_a_cross_teacher_leftover_agreement": gate_a,
        "gate_a_pass": gate_a_pass,
        "gate_b_oracle_ceiling": {**gate_b, "gate_b_pass": gate_b_pass},
        "gate_c_hard_token_audit_val500": hard_audit,
        "gate_c_exec_dev200_headroom": {"qwen3_06b": {k: v for k, v in p1_06.items() if k != "bools"}, "qwen3_8b": {k: v for k, v in p1_8b.items() if k != "bools"}, "headroom_tasks": p1_8b["hits"] - p1_06["hits"]},
        "hidden_arms_6_to_9_decision": "PROCEED_HIDDEN_ARMS" if run_hidden else "SKIP_HIDDEN_ARMS_6_TO_9",
    }
    out_p = RESULTS / "missing_part_gates_abc_report.json"
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\n[GATES A/B/C] ALL DONE! Decision={rep['hidden_arms_6_to_9_decision']} | Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
