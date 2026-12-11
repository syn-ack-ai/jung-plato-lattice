"""Exploratory Test A, Step A2 (MLX Re-Extraction + CUDA Training/Eval): Random Word-Boundary Read Positions.

STATUS: EXPLORATORY_UNREGISTERED. Committed prior to execution.
Queue position: strictly AFTER Stage 1 report, Tier 1, Output-KD, ce_plus_jpl/ce_plus_shuf, AND ONLY IF
Step A1 passes its locked gate (`concentration_ratio >= 2.0` with CI excluding `1.0` on `held_myth` or
`held_gut_unseen_books`). Refuses to run unless A1 report records `passes_rule_a1_proceed_to_a2 == True`.
One change per arm: NEVER combine Test A and Test B.

Two phases:
  1. `--phase extract-mlx` (Apple Silicon MLX):
     - Selects a deterministic stratified 1,200-passage subset of All-4 (proportional across the 4 sub-corpora).
     - For each passage, keeps the exact original boundary read positions (`boundary_pts`) AND samples an
       equal number of strictly random word-boundary token positions (`random_pts`, non-punctuation word ends
       drawn without replacement across the passage).
     - Re-extracts the 5 consensus teachers (`gemma4_31b`, `qwen38_27b`, `inkling2_mini`, `llama31_8b`,
       `mistral7b`) at depths `30%, 50%, 70%, 85%` at BOTH boundary positions and random word boundaries.
     - Explicit projection note: PCA and GCCA projection matrices were NOT stored in
       `targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz` (only projected targets were stored).
       Therefore, PCA (d=256) and 5-family GCCA projections are refitted strictly on the 1,200-passage
       boundary states, then FROZEN and applied identically to project BOTH the boundary states AND the
       random word-boundary states into the exact same target space (explicitly logged in report!).
     - Writes `cache/targets_all4_test_a2_1200_boundary_vs_random.npz`.

  2. `--phase train-and-eval-cuda` (CUDA):
     - Trains 4 arms on the exact 1,200-passage subset (Qwen3-0.6B, blocks 2..27, r=16, o_proj+down_proj,
       60 steps, seeds 101..105, unmerged adapters saved, `verify_lora_toggle_guard` on every load):
         * `a2_boundary_true`, `a2_boundary_shuf`
         * `a2_random_true`,   `a2_random_shuf`
     - Evaluates all 4 arms in canonical FP32 across all 13 Stage 1 views (full step-60 AND at the exact
       dose `alpha` matching each seed's Stage 1 `pure_jpl_all4_mega_4d` Frobenius norm), reporting per-group
       Frobenius norms (`G1..G5`) and Stage 1 unified table format with paired dual CIs.
     - Runs A1 signed-distance Concentration Ratio (`|d| <= 4`) on `held_myth` for both boundary and random
       arms (with paired 10k group-bootstrap CI on `CR_random - CR_boundary`).
     - Runs exact left-context truncation profile `k in {1, 2, 4, 8, 16, 32, 64, full}` on `held_myth`
       for all 4 arms (standalone `k`-token windows on matched `t >= 64` targets, zero receptive-field leakage).
     - Evaluates BOTH locked Rule A2 criteria:
         * Broadening: `CR_random < CR_boundary` (paired CI excluding 0) AND `< 50%` of random arm's
           full-context `true - shuf` gain is present at `k = 8`.
         * Gain: random-position `true - shuf` on `held_myth` beats boundary `true - shuf` (paired by
           seed, CI excluding 0) with `wikitext2` and `code_eval` cost not larger.
"""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np

DEPTHS = (30, 50, 70, 85)
SEEDS = [101, 102, 103, 104, 105]
K_LIST = (1, 2, 4, 8, 16, 32, 64)
N_SUBSET = 1200

TEACHERS_5 = (
    ("gemma4_31b", "mlx-community/gemma-4-31b-it-4bit"),
    ("qwen38_27b", "Qwen3.8-27B-MLX-8bit"),
    ("inkling2_mini", "mlx-community/Inkling-2-Mini-4bit"),
    ("llama31_8b", "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"),
    ("mistral7b", "mlx-community/Mistral-7B-Instruct-v0.3-4bit"),
)


def assert_a1_passed(a1_report_path: Path):
    assert a1_report_path.exists(), f"[GATE BLOCKED] A1 report missing: {a1_report_path}. Run A1 first!"
    a1 = json.loads(a1_report_path.read_text())
    passed = bool(a1.get("locked_rule_a1_verdict", {}).get("passes_rule_a1_proceed_to_a2", False))
    assert passed, (
        f"[GATE BLOCKED] Rule A1 did NOT pass ({a1.get('locked_rule_a1_verdict')}). "
        "Locked protocol requires stopping Test A and NOT running A2!"
    )
    print(f"[A2 GATE PASS] Verified A1 passed: {a1['locked_rule_a1_verdict']}", flush=True)
    return a1


def select_stratified_1200(passage_canon_id: np.ndarray, n_sub: int = N_SUBSET, seed: int = 2026):
    rng = np.random.default_rng(seed)
    cids = sorted(set(int(x) for x in passage_canon_id.tolist()))
    n_tot = len(passage_canon_id)
    chosen = []
    for c in cids:
        pool = np.where(passage_canon_id == c)[0]
        k = max(1, int(round(n_sub * len(pool) / float(n_tot))))
        k = min(k, len(pool))
        chosen.extend(rng.choice(pool, size=k, replace=False).tolist())
    chosen = sorted(set(chosen))
    # Trim or top-up cleanly to exact n_sub
    if len(chosen) > n_sub:
        chosen = sorted(rng.choice(chosen, size=n_sub, replace=False).tolist())
    elif len(chosen) < n_sub:
        rem = sorted(set(range(n_tot)) - set(chosen))
        chosen = sorted(chosen + rng.choice(rem, size=n_sub - len(chosen), replace=False).tolist())
    return np.array(chosen, dtype=np.int64)


def sample_random_word_boundaries(ids: np.ndarray, n_pts: int, tok, rng: np.random.Generator):
    """Sample `n_pts` strictly increasing random word-boundary token indices inside `ids` (avoiding
    punctuation-only tokens where possible, matching exact per-passage count `n_pts`)."""
    L = len(ids)
    pieces = [tok.decode([int(t)], clean_up_tokenization_spaces=False) for t in ids]
    word_ends = []
    for i in range(1, L - 1):
        cur_has_alnum = any(c.isalnum() for c in pieces[i])
        nxt_starts_sep = len(pieces[i + 1]) > 0 and (pieces[i + 1][0].isspace() or not pieces[i + 1][0].isalnum())
        if cur_has_alnum and nxt_starts_sep:
            word_ends.append(i)
    if len(word_ends) < n_pts:
        word_ends = list(range(1, L))
    pick = sorted(rng.choice(word_ends, size=min(n_pts, len(word_ends)), replace=False).tolist())
    return np.array(pick, dtype=np.int64)


def fit_pca_and_gcca_on_boundary_then_apply(X_bnd_by_k: dict, X_rnd_by_k: dict, d_pca: int = 256, d_gcca: int = 256, reg: float = 1e-2):
    """Fit PCA (d=256) and 5-family regularized GCCA projections strictly on `X_bnd_by_k`, then freeze
    and apply identically to project BOTH boundary and random states into the unchanged target space."""
    keys = sorted(X_bnd_by_k.keys())
    Z_bnd, Z_rnd = {}, {}
    for k in keys:
        Xb = X_bnd_by_k[k].astype(np.float64)
        Xr = X_rnd_by_k[k].astype(np.float64)
        mu = Xb.mean(axis=0, keepdims=True)
        Xbc = Xb - mu
        _, _, Vt = np.linalg.svd(Xbc, full_matrices=False)
        V = Vt[:d_pca].T  # (D, d_pca)
        zb = Xbc @ V
        zr = (Xr - mu) @ V
        rms = max(1e-12, float(np.sqrt(np.mean(zb ** 2))))
        Z_bnd[k] = zb / rms
        Z_rnd[k] = zr / rms

    # Regularized GCCA via Carroll's sum-of-projection-matrices formulation on boundary states
    N = Z_bnd[keys[0]].shape[0]
    P_sum = np.zeros((N, N), dtype=np.float64)
    A_mats = {}
    for k in keys:
        Zk = Z_bnd[k]
        C = (Zk.T @ Zk) / float(N) + reg * np.eye(Zk.shape[1])
        C_inv = np.linalg.inv(C)
        A_mats[k] = C_inv
        P_sum += (Zk @ C_inv @ Zk.T) / float(N)
    evals, evecs = np.linalg.eigh(P_sum)
    order = np.argsort(evals)[::-1][:d_gcca]
    G_bnd = evecs[:, order]  # (N, d_gcca)
    # Solve frozen per-family projection matrices W_k = argmin ||Z_bnd[k] W_k - G_bnd||_F^2 + reg||W_k||_F^2
    bnd_projs, rnd_projs = [], []
    for k in keys:
        Wk = (A_mats[k] @ Z_bnd[k].T @ G_bnd) / float(N)
        bnd_projs.append(Z_bnd[k] @ Wk)
        rnd_projs.append(Z_rnd[k] @ Wk)
    T_bnd = np.mean(bnd_projs, axis=0)
    T_rnd = np.mean(rnd_projs, axis=0)
    mu_t = T_bnd.mean(axis=0, keepdims=True)
    sd_t = T_bnd.std(axis=0, keepdims=True) + 1e-6
    return ((T_bnd - mu_t) / sd_t).astype(np.float32), ((T_rnd - mu_t) / sd_t).astype(np.float32)


def run_extract_mlx(cache_dir: Path, a1_report_path: Path):
    assert_a1_passed(a1_report_path)
    import mlx.core as mx
    from mlx_lm import load as mlx_load
    from transformers import AutoTokenizer

    d_all4 = dict(np.load(cache_dir / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True))
    aux = dict(np.load(cache_dir / "all4_phase_a_isolation_aux.npz", allow_pickle=True))
    tok_q = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

    sub_idx = select_stratified_1200(aux["passage_canon_id"], n_sub=N_SUBSET, seed=2026)
    ids_f, ids_o = d_all4["tr_ids_flat"], d_all4["tr_ids_off"]
    pts_f, pts_o = d_all4["tr_pts_flat"], d_all4["tr_pts_off"]
    rng = np.random.default_rng(20260810)

    sub_ids, sub_bnd_pts, sub_rnd_pts, sub_texts = [], [], [], []
    sub_bnd_chars, sub_rnd_chars = [], []
    for pi in sub_idx:
        ids = ids_f[int(ids_o[pi]):int(ids_o[pi + 1])].astype(np.int64)[:512]
        bpts = np.clip(pts_f[int(pts_o[pi]):int(pts_o[pi + 1])].astype(np.int64), 0, len(ids) - 1)
        rpts = sample_random_word_boundaries(ids, len(bpts), tok_q, rng)
        pieces = [tok_q.decode([int(t)], clean_up_tokenization_spaces=False) for t in ids]
        txt = "".join(pieces)
        char_ends = np.cumsum([len(p) for p in pieces])
        sub_ids.append(ids)
        sub_bnd_pts.append(bpts)
        sub_rnd_pts.append(rpts)
        sub_texts.append(txt)
        sub_bnd_chars.append(char_ends[bpts].tolist())
        sub_rnd_chars.append(char_ends[rpts].tolist())

    raw_bnd = {dep: {} for dep in DEPTHS}
    raw_rnd = {dep: {} for dep in DEPTHS}

    for tname, mid in TEACHERS_5:
        t0 = time.time()
        print(f"[A2:MLX] Loading {tname} ({mid})...", flush=True)
        model, t_tok = mlx_load(mid)
        layers = model.model.layers if hasattr(model, "model") and hasattr(model.model, "layers") else model.layers
        n_layers = len(layers)
        dep_idx = {dep: max(0, min(n_layers - 1, int(round((dep / 100.0) * (n_layers - 1))))) for dep in DEPTHS}
        buf_b = {dep: [] for dep in DEPTHS}
        buf_r = {dep: [] for dep in DEPTHS}

        for txt, bc, rc in zip(sub_texts, sub_bnd_chars, sub_rnd_chars):
            t_ids = t_tok.encode(txt)[:768]
            t_pieces = [t_tok.decode([int(i)]) for i in t_ids]
            t_ends = np.cumsum([len(p) for p in t_pieces])
            def _map_chars(clist):
                return [min(len(t_ids) - 1, int(np.searchsorted(t_ends, c, side="left"))) for c in clist]
            bi_t = _map_chars(bc)
            ri_t = _map_chars(rc)
            # Forward through layers capturing exact depth indices
            h = model.model.embed_tokens(mx.array(t_ids, dtype=mx.int32)[None, :])
            for li, lyr in enumerate(layers):
                h = lyr(h, mask="causal")
                for dep, target_li in dep_idx.items():
                    if li == target_li:
                        arr = np.array(h[0].astype(mx.float32))
                        buf_b[dep].append(arr[bi_t])
                        buf_r[dep].append(arr[ri_t])
            mx.eval()

        for dep in DEPTHS:
            raw_bnd[dep][tname] = np.concatenate(buf_b[dep], axis=0).astype(np.float32)
            raw_rnd[dep][tname] = np.concatenate(buf_r[dep], axis=0).astype(np.float32)
        del model
        gc.collect()
        mx.clear_cache()
        print(f"[A2:MLX] Finished {tname} in {time.time() - t0:.1f}s", flush=True)

    # Pack exact flat arrays + boundary-fitted frozen PCA+GCCA targets for both boundary and random!
    pack = {
        "subset_orig_indices": sub_idx,
        "projection_note": np.array("pca_and_gcca_refit_on_1200_boundary_states_frozen_applied_to_both"),
        "tr_ids_flat": np.concatenate(sub_ids).astype(np.int32),
        "tr_ids_off": np.concatenate([[0], np.cumsum([len(x) for x in sub_ids])]).astype(np.int64),
        "bnd_pts_flat": np.concatenate(sub_bnd_pts).astype(np.int32),
        "bnd_pts_off": np.concatenate([[0], np.cumsum([len(x) for x in sub_bnd_pts])]).astype(np.int64),
        "rnd_pts_flat": np.concatenate(sub_rnd_pts).astype(np.int32),
        "rnd_pts_off": np.concatenate([[0], np.cumsum([len(x) for x in sub_rnd_pts])]).astype(np.int64),
    }
    for dep in DEPTHS:
        tb, tr = fit_pca_and_gcca_on_boundary_then_apply(raw_bnd[dep], raw_rnd[dep], d_pca=256, d_gcca=256)
        pack[f"bnd_gcca_{dep}_tr"] = tb
        pack[f"rnd_gcca_{dep}_tr"] = tr

    out_npz = cache_dir / "targets_all4_test_a2_1200_boundary_vs_random.npz"
    np.savez_compressed(out_npz, **pack)
    print(f"[A2:MLX] Saved {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB)", flush=True)


def run_train_and_eval_cuda(root: Path, a1_report_path: Path):
    assert_a1_passed(a1_report_path)
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    exp258_dir = root.parent / "exp258_code_lattice"
    exp257_dir = root.parent / "exp257_rigorous"
    for p in (str(root), str(exp258_dir), str(exp257_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import eval_rigorous as ev  # noqa: E402
    import run_dev_code_cuda as base258  # noqa: E402
    import run_exploratory_test_a1_segment_distance_cuda as a1m  # noqa: E402
    import run_phase_a_isolation_stage1_cuda as s1  # noqa: E402

    t0 = time.time()
    cache = root / "cache"
    out_dir = root / "results_phase_a_isolation"
    ad_dir = out_dir / "adapters"
    ref = json.loads((out_dir / "stage1_ref_cache.json").read_text())
    true_fros = list(ref["fros_true"])
    base_res = ref["base"]

    d_a2 = dict(np.load(cache / "targets_all4_test_a2_1200_boundary_vs_random.npz", allow_pickle=True))
    d_c = dict(np.load(exp258_dir / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_m_eval = dict(np.load(cache / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))

    paths = ev.default_paths()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(s1.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(s1.MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    sets = s1.load_all_5_sets(tok, base258.EXP257_DATA, paths["plato_dir"], d_c, d_m_eval)
    myth_views = s1.build_held_myth_views(tok, sets["held_myth"][0], d_m_eval)
    view_names = [vn for vn, _, _ in myth_views["views"]] + [sn for sn in sets if sn != "held_myth"]
    n_code_tr = len(d_c["tr_ids_off"]) - 1

    # Build exact Stage-1-compatible dataset dicts for boundary and random read positions
    d_bnd = {
        "tr_ids_flat": d_a2["tr_ids_flat"],
        "tr_ids_off": d_a2["tr_ids_off"],
        "tr_pts_flat": d_a2["bnd_pts_flat"],
        "tr_pts_off": d_a2["bnd_pts_off"],
        **{f"myth5_gcca_{dep}_tr": d_a2[f"bnd_gcca_{dep}_tr"] for dep in DEPTHS},
    }
    d_rnd = {
        "tr_ids_flat": d_a2["tr_ids_flat"],
        "tr_ids_off": d_a2["tr_ids_off"],
        "tr_pts_flat": d_a2["rnd_pts_flat"],
        "tr_pts_off": d_a2["rnd_pts_off"],
        **{f"myth5_gcca_{dep}_tr": d_a2[f"rnd_gcca_{dep}_tr"] for dep in DEPTHS},
    }

    arms_a2 = (
        ("a2_boundary_true", d_bnd, False),
        ("a2_boundary_shuf", d_bnd, True),
        ("a2_random_true", d_rnd, False),
        ("a2_random_shuf", d_rnd, True),
    )

    # 1. Train & save all 4 arms x 5 seeds + record per-group Frobenius norms (G1..G5)
    train_diags = {a: [] for a, _, _ in arms_a2}
    group_fros = {a: {g: [] for g, _, _ in s1.BLOCK_GROUPS} for a, _, _ in arms_a2}
    tot_fros = {a: [] for a, _, _ in arms_a2}
    for si, sd in enumerate(SEEDS):
        for aname, d_use, shuf_f in arms_a2:
            st, fro_v, stp, td, dt = s1.train_phase_a_and_save(
                model, tok, d_use, sd, shuffle_geo=shuf_f, steps=60, n_code_tr=n_code_tr, active_depths=DEPTHS
            )
            torch.save(st, ad_dir / f"{aname}_s{sd}.pt")
            tot_fros[aname].append(fro_v)
            for gname, lo_l, hi_l in s1.BLOCK_GROUPS:
                group_fros[aname][gname].append(s1.adapter_fro(st, lambda li, lo=lo_l, hi=hi_l: lo <= li <= hi))
            train_diags[aname].append({"seed": sd, "fro": fro_v, "steps": stp, "wall_sec": dt, **td})
            del st
            print(f"[A2:TRAIN {aname:18s} s={sd}] fro={fro_v:.5f} wall={dt:.1f}s", flush=True)

    # 2. Evaluate full step-60 AND norm-matched dose alpha across all 13 Stage 1 views + A1 concentration + k=1..64,full!
    guard_tuple = s1.capture_unwrapped_guard_logits(model, sets["held_myth"][0], pad_id, dev)
    wrappers = s1.attach_lora_wrappers(model, rank=16)
    toggle_guards = []

    eval_full = {a: {vn: [] for vn in view_names} for a, _, _ in arms_a2}
    eval_nm = {a: {vn: [] for vn in view_names} for a, _, _ in arms_a2}
    myth_tok_nll = {a: [] for a, _, _ in arms_a2}
    dists_myth, items_myth, n_it_myth = a1m.compute_signed_distances_for_set(sets["held_myth"][0], sets["held_myth"][1], tok, style="all4")

    # Matched k-truncation targets on held_myth (24 positions per passage with t >= 64)
    k_targets = []
    for gi, ids in enumerate(sets["held_myth"][0]):
        L = len(ids) - 1
        if L <= 68:
            continue
        ts = np.linspace(64, L - 1, min(24, L - 64)).round().astype(int).tolist()
        ts = sorted(set(ts))
        for t in ts:
            k_targets.append((gi, t, int(ids[t + 1])))

    def score_k_profile_cur_model():
        out_k = {}
        seqs_m = sets["held_myth"][0]
        with torch.no_grad():
            for kv in list(K_LIST) + ["full"]:
                nll_sum, cnt = 0.0, 0
                bs = 64 if kv != "full" else 4
                if kv == "full":
                    # Score full passages directly on exact k_targets
                    by_gi = {}
                    for gi, t, y in k_targets:
                        by_gi.setdefault(gi, []).append((t, y))
                    gis = sorted(by_gi.keys())
                    for s0 in range(0, len(gis), 4):
                        b_gis = gis[s0 : s0 + 4]
                        ml = max(len(seqs_m[g]) for g in b_gis)
                        inp = torch.full((len(b_gis), ml), pad_id, dtype=torch.long, device=dev)
                        att = torch.zeros((len(b_gis), ml), dtype=torch.long, device=dev)
                        for bi, g in enumerate(b_gis):
                            inp[bi, :len(seqs_m[g])] = torch.tensor(seqs_m[g], dtype=torch.long, device=dev); att[bi, :len(seqs_m[g])] = 1
                        lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits
                        for bi, g in enumerate(b_gis):
                            for t, y in by_gi[g]:
                                v = lg[bi, t].float()
                                nll_sum += float((torch.logsumexp(v, dim=-1) - v[y]).item())
                                cnt += 1
                        del lg, inp, att
                else:
                    for s0 in range(0, len(k_targets), bs):
                        chunk = k_targets[s0 : s0 + bs]
                        inp = torch.tensor([seqs_m[gi][t - kv + 1 : t + 1] for gi, t, _ in chunk], dtype=torch.long, device=dev)
                        tgt = torch.tensor([y for _, _, y in chunk], dtype=torch.long, device=dev)
                        lg = model(input_ids=inp, use_cache=False).logits[:, -1, :].float()
                        nll_sum += float(F.cross_entropy(lg, tgt, reduction="sum").item())
                        cnt += len(chunk)
                        del lg, inp, tgt
                out_k[f"k_{kv}"] = round(nll_sum / max(1, cnt), 6)
        torch.cuda.empty_cache()
        return out_k

    k_profiles = {a: [] for a, _, _ in arms_a2}
    try:
        for _, _, _, _, w in wrappers:
            w.enabled = False
        k_base = score_k_profile_cur_model()
        for si, sd in enumerate(SEEDS):
            for aname, _, _ in arms_a2:
                st = torch.load(ad_dir / f"{aname}_s{sd}.pt", map_location="cpu", weights_only=True)
                b_sc = s1.load_adapter_into_wrappers(wrappers, st, dev)
                tg = s1.verify_lora_toggle_guard(model, wrappers, b_sc, guard_tuple, dev, label=f"A2:{aname}_s{sd}")
                toggle_guards.append(tg)
                alpha_nm = true_fros[si] / max(1e-9, tot_fros[aname][si])
                cfgs = [("full", lambda li: 1.0), ("norm_matched", lambda li, a=alpha_nm: a)]
                all_r = s1.eval_all_views_multi_configs_fp32(model, wrappers, b_sc, sets, myth_views, pad_id, dev, cfgs, batch_size=4, need_kl=True)
                for vn in view_names:
                    eval_full[aname][vn].append({"seed": sd, **all_r[vn]["full"]})
                    eval_nm[aname][vn].append({"seed": sd, "alpha": round(alpha_nm, 5), **all_r[vn]["norm_matched"]})
                # Per-token held_myth NLL at full for A1 concentration ratio
                for tag, _, _, _, w in wrappers:
                    w.scale = b_sc[tag]; w.enabled = True
                lp = s1.collect_per_token_logp_scaled(model, sets["held_myth"][0], sets["held_myth"][1], all_r["held_myth"]["full"]["cv2_T"], pad_id, dev, batch_size=8)
                myth_tok_nll[aname].append(-lp)
                k_profiles[aname].append(score_k_profile_cur_model())
                del st
    finally:
        s1.detach_lora_wrappers(wrappers)

    # 3. Evaluate locked Rule A2 criteria (broadening + gain)
    cr_bnd = a1m.summarize_distance_bins(
        [t - s for t, s in zip(myth_tok_nll["a2_boundary_true"], myth_tok_nll["a2_boundary_shuf"])],
        dists_myth, items_myth, n_it_myth, seed=5100,
    )
    cr_rnd = a1m.summarize_distance_bins(
        [t - s for t, s in zip(myth_tok_nll["a2_random_true"], myth_tok_nll["a2_random_shuf"])],
        dists_myth, items_myth, n_it_myth, seed=5200,
    )
    # Paired seed CI on CR_rnd - CR_bnd
    cr_diff_seed = s1.sample_stats([
        r - b for r, b in zip(cr_rnd["concentration_ratio"]["per_seed"]["values"], cr_bnd["concentration_ratio"]["per_seed"]["values"])
    ])
    # Context-length true - shuf at each k
    k_ts = {}
    for pfx in ("a2_boundary", "a2_random"):
        k_ts[pfx] = {}
        for kk in [f"k_{x}" for x in K_LIST] + ["k_full"]:
            k_ts[pfx][kk] = s1.sample_stats([
                k_profiles[f"{pfx}_true"][i][kk] - k_profiles[f"{pfx}_shuf"][i][kk] for i in range(len(SEEDS))
            ])
    rnd_k8_share = (
        k_ts["a2_random"]["k_8"]["mean"] / k_ts["a2_random"]["k_full"]["mean"]
        if abs(k_ts["a2_random"]["k_full"]["mean"]) > 1e-9 else None
    )

    def _ts_diff(ev_dict, pfx_a, pfx_b, vn):
        # (a_true - a_shuf) - (b_true - b_shuf); negative => pfx_a has LARGER true-shuf loss drop than pfx_b
        va = [t["cv2_nll"] - s["cv2_nll"] for t, s in zip(ev_dict[f"{pfx_a}_true"][vn], ev_dict[f"{pfx_a}_shuf"][vn])]
        vb = [t["cv2_nll"] - s["cv2_nll"] for t, s in zip(ev_dict[f"{pfx_b}_true"][vn], ev_dict[f"{pfx_b}_shuf"][vn])]
        return s1.sample_stats([a - b for a, b in zip(va, vb)])

    gain_myth_full = _ts_diff(eval_full, "a2_random", "a2_boundary", "held_myth")
    gain_myth_nm = _ts_diff(eval_nm, "a2_random", "a2_boundary", "held_myth")
    wt2_diff_full = s1.sample_stats([
        r["cv2_nll"] - b["cv2_nll"] for r, b in zip(eval_full["a2_random_true"]["wikitext2"], eval_full["a2_boundary_true"]["wikitext2"])
    ])
    code_diff_full = s1.sample_stats([
        r["cv2_nll"] - b["cv2_nll"] for r, b in zip(eval_full["a2_random_true"]["code_eval"], eval_full["a2_boundary_true"]["code_eval"])
    ])

    passes_broadening = bool(cr_diff_seed["ci95_hi"] < 0.0 and rnd_k8_share is not None and rnd_k8_share < 0.50)
    passes_gain = bool(gain_myth_full["ci95_hi"] < 0.0 and wt2_diff_full["ci95_lo"] <= 0.0 and code_diff_full["ci95_lo"] <= 0.0)

    def _pack_table(ev_dict):
        out = {}
        for aname, _, _ in arms_a2:
            out[aname] = {}
            for vn in view_names:
                rr, bs = ev_dict[aname][vn], base_res[vn]
                out[aname][vn] = {
                    "raw_T1_delta": {
                        "seed_ci": s1.sample_stats([r["nll_T1"] - bs["nll_T1"] for r in rr]),
                        "item_ci": s1.item_boot_nll([r["item_raw_sum"] for r in rr], bs["item_raw_sum"], bs["item_tok"]),
                    },
                    "cv2_delta": {
                        "seed_ci": s1.sample_stats([r["cv2_nll"] - bs["cv2_nll"] for r in rr]),
                        "item_ci": s1.item_boot_nll([r["item_cv2_sum"] for r in rr], bs["item_cv2_sum"], bs["item_tok"]),
                    },
                    "token_kl_from_base": s1.sample_stats([r["token_kl_from_base"] for r in rr]),
                }
        return out

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "step": "Test_A_Step_A2_random_word_boundary_read_positions",
        "projection_refit_note": str(d_a2["projection_note"]),
        "stage1_module_sha256": hashlib.sha256(Path(s1.__file__).read_bytes()).hexdigest(),
        "toggle_guards_verified_all": all(v["verified"] for v in toggle_guards),
        "per_group_frobenius_norms": {a: {g: s1.sample_stats(v) for g, v in group_fros[a].items()} for a, _, _ in arms_a2},
        "total_frobenius_norms": {a: s1.sample_stats(tot_fros[a]) for a, _, _ in arms_a2},
        "eval_full_step60": _pack_table(eval_full),
        "eval_norm_matched_to_pure_jpl": _pack_table(eval_nm),
        "held_myth_concentration_boundary_vs_random": {
            "boundary_true_minus_shuf": cr_bnd,
            "random_true_minus_shuf": cr_rnd,
            "cr_random_minus_boundary_seed_ci": cr_diff_seed,
        },
        "context_length_profile_held_myth": {
            "base": k_base,
            "true_minus_shuf": k_ts,
            "random_k8_share_of_full": round(float(rnd_k8_share), 5) if rnd_k8_share is not None else None,
        },
        "locked_rule_a2_verdict": {
            "passes_broadening_rule": passes_broadening,
            "passes_gain_rule": passes_gain,
            "random_minus_boundary_true_minus_shuf_held_myth_full": gain_myth_full,
            "random_minus_boundary_true_minus_shuf_held_myth_norm_matched": gain_myth_nm,
            "random_minus_boundary_wikitext2_full": wt2_diff_full,
            "random_minus_boundary_code_eval_full": code_diff_full,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = out_dir / "exploratory_test_a2_random_read_positions_report.json"
    out_p.write_text(json.dumps(report, separators=(",", ":")))
    print(f"\n[DONE A2] broadening={passes_broadening} gain={passes_gain} | saved {out_p} in {report['elapsed_sec']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("extract-mlx", "train-and-eval-cuda"), required=True)
    ap.add_argument("--a1-report", type=Path, default=Path("results_phase_a_isolation/exploratory_test_a1_segment_distance_report.json"))
    args = ap.parse_args()
    root = Path(__file__).resolve().parent
    if args.phase == "extract-mlx":
        run_extract_mlx(root / "cache", args.a1_report)
    else:
        run_train_and_eval_cuda(root, args.a1_report)


if __name__ == "__main__":
    main()
