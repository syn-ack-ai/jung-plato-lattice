"""Exploratory Test F (Arm F1): Adapter Sites (`q_proj`, `k_proj`, `v_proj` + `o_proj`, `down_proj` in Blocks 2..23).

STATUS: EXPLORATORY_UNREGISTERED. Committed prior to execution.
Order: (0) Stage 1 + Tier 1 + Output-KD + ce_plus_jpl/shuf -> (1) Test C -> (2) Test D -> (3) Test B -> (4) Test A -> (5) Test E -> (6) Test F.
HARD GATE: Runs ONLY AFTER Tests A and B are reported (and PAUSED if Test C fails). One change per arm.

Protocol:
  - Common settings: Qwen/Qwen3-0.6B, rank 16, 60 steps, seeds 101..105, standard Stage 1 `myth5_gcca_{dep}_tr`
    target (`normalize_targets=True`, 4 depths 30/50/70/85% = blocks 8, 14, 19, 23), true and shuffled-target
    versions (`f1_qkv_o_down_L2_23_true`, `f1_qkv_o_down_L2_23_shuf`), adapters saved unmerged,
    `verify_lora_toggle_guard` on every load, Stage 1 unified table format across all 5 held sets / 13 views
    (raw T1 & cv2), per-group Frobenius norms (G1..G5) + per-module-type norms (`q/k/v/o/down`), evaluated at
    BOTH `alpha = 1.0` AND per-seed dose `alpha` matching Stage 1 `pure_jpl_all4_mega_4d` total Frobenius norm.
  - Change under test (F1): adds rank-16 `ToggleLoRALinear` adapters on `q_proj`, `k_proj`, and `v_proj` in
    blocks 2..23 beside `o_proj` and `down_proj` (5 modules x 22 blocks = 110 adapters; blocks 24..27 untouched).
  - Context-length profile `k = 1, 2, 4, 8, 16, 32, 64, full` on `held_myth` (exact standalone left-context
    truncation windows with zero receptive-field leakage, evaluated at BOTH `alpha = 1.0` and matched-norm
    `alpha`, reporting `base`, `true`, `shuf`, and `true - shuf` with paired 5-seed t-CIs + 10k item CIs,
    plus exact share of full-context `true - shuf` present at `k = 4, 8, 16`).

Locked Rules for Test F:
  - Broadened: iff LESS THAN 50% of full-context `true - shuf` is present at `k = 8` (reported at both
    matched norm [primary] and `alpha = 1.0`).
  - Gain (same rule as Test E): iff F1's `true - shuf` on `held_myth` beats Stage 1 standard
    `pure_jpl - pure_shuf` at matched Frobenius norm (paired by seed 101..105, 95% CI excluding 0) with
    `wikitext2` and `code_eval` cost not larger.
  - Same-GPU / cross-GPU parity guard enforced; nulls reported in full.
"""
import argparse
import gc
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
OUT_DIR = ROOT / "results_phase_a_isolation"
EXP258_DIR = ROOT.parent / "exp258_code_lattice"
EXP257_DIR = ROOT.parent / "exp257_rigorous"
for p in (str(ROOT), str(EXP258_DIR), str(EXP257_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_rigorous as ev  # noqa: E402
import pillar2_grpo_transition_mlp as p2  # noqa: E402
import run_dev_code_cuda as base258  # noqa: E402
import run_exploratory_test_d_like_for_like_ce_cuda as td_mod  # noqa: E402
import run_p2_jpl_5fam_4depth_showdown as s4d  # noqa: E402
import run_phase_a_isolation_stage1_cuda as s1  # noqa: E402

SEEDS = s1.SEEDS
DEPTHS = (30, 50, 70, 85)
ACTIVE_LAYERS_L2_23 = list(range(2, 24))
F1_MODULES = (
    ("q_proj", "self_attn", "q_proj"),
    ("k_proj", "self_attn", "k_proj"),
    ("v_proj", "self_attn", "v_proj"),
    ("o_proj", "self_attn", "o_proj"),
    ("down_proj", "mlp", "down_proj"),
)
K_LIST = (1, 2, 4, 8, 16, 32, 64)


def attach_f1_wrappers(model, rank=16):
    wrappers = []
    for li in ACTIVE_LAYERS_L2_23:
        layer = model.model.layers[li]
        for mname, sub_attr, attr in F1_MODULES:
            parent = getattr(layer, sub_attr)
            w = p2.ToggleLoRALinear(getattr(parent, attr), r=rank, alpha=float(rank))
            setattr(parent, attr, w)
            wrappers.append((f"L{li}.{mname}", li, parent, attr, w))
    return wrappers


def per_module_fro_audit(state_dict: dict):
    by_m = {}
    tot_sq = 0.0
    for mname, _, _ in F1_MODULES:
        m_sq = 0.0
        for tag, st in state_dict.items():
            if tag.endswith(f".{mname}"):
                dw = (st["lora_B"].float() @ st["lora_A"].float()) * float(st["scale"])
                m_sq += float(torch.linalg.matrix_norm(dw).item() ** 2)
        by_m[mname] = m_sq
        tot_sq += m_sq
    return {
        m: {"fro": round(math.sqrt(sq), 5), "sq_share": round(sq / max(1e-12, tot_sq), 5)}
        for m, sq in by_m.items()
    }


def train_f1_and_save(model, tok, d_all4, seed: int, shuffle_geo: bool, n_code_tr: int):
    """Exact Stage 1 pure-alignment recipe with rank-16 q/k/v/o/down_proj adapters on blocks 2..23."""
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    dev = next(model.parameters()).device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    lr, rank, jpl_w, steps = 1.5e-4, 16, 0.40, 60

    for prm in model.parameters():
        prm.requires_grad_(False)
    wrappers_raw, train_params = [], []
    for li in ACTIVE_LAYERS_L2_23:
        layer = model.model.layers[li]
        for mname, sub_attr, attr in F1_MODULES:
            parent = getattr(layer, sub_attr)
            w = p2.ToggleLoRALinear(getattr(parent, attr), r=rank, alpha=float(rank))
            setattr(parent, attr, w)
            wrappers_raw.append((f"L{li}.{mname}", parent, attr, w))
            train_params.extend([w.lora_A, w.lora_B])

    jpl_tgts, jpl_mlps = {}, {}
    for dep in DEPTHS:
        am = d_all4[f"myth5_gcca_{dep}_tr"].astype(np.float32)
        am = (am - am.mean(0, keepdims=True)) / (am.std(0, keepdims=True) + 1e-6)
        if shuffle_geo:
            am = am[np.random.default_rng(seed + dep + 500).permutation(len(am))]
        jpl_tgts[dep] = am
        mm = p2.DiscardableTransitionMLP(d_in=1024, d_hid=512, d_out=am.shape[1]).to(dev)
        jpl_mlps[dep] = mm
        train_params.extend(list(mm.parameters()))

    s4d.prewarm_mlps_depths(model, wrappers_raw, d_all4, jpl_tgts, jpl_mlps, DEPTHS, pad_id, dev, seed + 888)
    prewarm_fit = s1.eval_prewarm_mlp_fit(model, wrappers_raw, d_all4, jpl_tgts, jpl_mlps, DEPTHS, pad_id, dev)

    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed)
    _ = rng.permutation(0)
    _ = rng.permutation(n_code_tr)
    j_perm = rng.permutation(len(d_all4["tr_ids_off"]) - 1); j_cur = 0
    loss_step0, loss_step60 = None, None
    try:
        for step in range(steps):
            frac = step / max(1, steps - 1)
            lr_mul = min(1.0, (step + 1) / 8.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = lr * lr_mul
            opt.zero_grad(set_to_none=True)
            j_perm, j_cur, lval = s1.geo_step_with_loss(
                model, d_all4, jpl_tgts, jpl_mlps, DEPTHS, j_perm, j_cur, rng, pad_id, dev, weight=jpl_w
            )
            if step == 0:
                loss_step0 = round(lval, 6)
            if step == 59:
                loss_step60 = round(lval, 6)
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()

        state, fro_sq = {}, 0.0
        for tag, parent, attr, w in wrappers_raw:
            with torch.no_grad():
                dw = ((w.lora_B @ w.lora_A) * w.scale).detach().float()
                fro_sq += float(torch.linalg.matrix_norm(dw).item() ** 2)
                state[tag] = {
                    "lora_A": w.lora_A.detach().cpu().clone(),
                    "lora_B": w.lora_B.detach().cpu().clone(),
                    "scale": float(w.scale),
                }
            setattr(parent, attr, w.base)
        td = {
            "layers": "2..23_only",
            "modules": ["q_proj", "k_proj", "v_proj", "o_proj", "down_proj"],
            "n_adapters": len(state),
            "prewarm_mlp_fit": prewarm_fit,
            "loss_step0": loss_step0,
            "loss_step60": loss_step60,
            "hit_step": steps,
            "wall_sec": round(time.time() - t0, 1),
        }
        return state, round(math.sqrt(fro_sq), 5), td
    except Exception:
        for _, parent, attr, w in wrappers_raw:
            setattr(parent, attr, w.base)
        raise
    finally:
        del wrappers_raw, jpl_mlps, opt; gc.collect(); torch.cuda.empty_cache()


@torch.no_grad()
def score_k_profile_per_item(model, seqs_m, k_targets, n_items: int, pad_id, dev):
    """Exact standalone left-context truncation windows (zero receptive-field leakage) for k in 1..64 and full,
    accumulating per-item NLL sums & counts so both 5-seed t-CIs and 10k item bootstrap CIs are exact."""
    model.eval()
    out_k = {}
    by_gi = {}
    for gi, t, y in k_targets:
        by_gi.setdefault(gi, []).append((t, y))
    gis = sorted(by_gi.keys())

    for kv in list(K_LIST) + ["full"]:
        it_sum = np.zeros(n_items, dtype=np.float64)
        it_cnt = np.zeros(n_items, dtype=np.int64)
        if kv == "full":
            for s0 in range(0, len(gis), 4):
                b_gis = gis[s0 : s0 + 4]
                ml = max(len(seqs_m[g]) for g in b_gis)
                inp = torch.full((len(b_gis), ml), pad_id, dtype=torch.long, device=dev)
                att = torch.zeros((len(b_gis), ml), dtype=torch.long, device=dev)
                for bi, g in enumerate(b_gis):
                    inp[bi, : len(seqs_m[g])] = torch.tensor(seqs_m[g], dtype=torch.long, device=dev)
                    att[bi, : len(seqs_m[g])] = 1
                lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits
                for bi, g in enumerate(b_gis):
                    for t, y in by_gi[g]:
                        v = lg[bi, t].float()
                        it_sum[g] += float((torch.logsumexp(v, dim=-1) - v[y]).item())
                        it_cnt[g] += 1
                del lg, inp, att
        else:
            bs = 64
            for s0 in range(0, len(k_targets), bs):
                chunk = k_targets[s0 : s0 + bs]
                inp = torch.tensor([seqs_m[gi][t - kv + 1 : t + 1] for gi, t, _ in chunk], dtype=torch.long, device=dev)
                tgt = torch.tensor([y for _, _, y in chunk], dtype=torch.long, device=dev)
                lg = model(input_ids=inp, use_cache=False).logits[:, -1, :].float()
                losses = F.cross_entropy(lg, tgt, reduction="none").cpu().numpy()
                for (gi, _, _), lv in zip(chunk, losses):
                    it_sum[gi] += float(lv)
                    it_cnt[gi] += 1
                del lg, inp, tgt
        keep = it_cnt > 0
        out_k[f"k_{kv}"] = {
            "mean_nll": round(float(it_sum[keep].sum() / max(1, int(it_cnt[keep].sum()))), 6),
            "item_sum": [round(float(x), 6) for x in it_sum[keep]],
            "item_cnt": [int(x) for x in it_cnt[keep]],
        }
    torch.cuda.empty_cache()
    return out_k


def summarize_k_profiles(k_base: dict, k_true_seeds: list, k_shuf_seeds: list):
    out = {"by_k": {}}
    k_keys = [f"k_{kv}" for kv in K_LIST] + ["k_full"]
    for kk in k_keys:
        b_m = k_base[kk]["mean_nll"]
        b_it = k_base[kk]["item_sum"]
        cnt = k_base[kk]["item_cnt"]
        t_ms = [r[kk]["mean_nll"] for r in k_true_seeds]
        s_ms = [r[kk]["mean_nll"] for r in k_shuf_seeds]
        t_it = [r[kk]["item_sum"] for r in k_true_seeds]
        s_it = [r[kk]["item_sum"] for r in k_shuf_seeds]
        out["by_k"][kk] = {
            "base_nll": b_m,
            "true_minus_base": {
                "seed_ci": s1.sample_stats([x - b_m for x in t_ms]),
                "item_ci": s1.item_boot_nll(t_it, b_it, cnt),
            },
            "shuf_minus_base": {
                "seed_ci": s1.sample_stats([x - b_m for x in s_ms]),
                "item_ci": s1.item_boot_nll(s_it, b_it, cnt),
            },
            "true_minus_shuf": {
                "seed_ci": s1.sample_stats([t - s for t, s in zip(t_ms, s_ms)]),
                "item_ci": s1.item_boot_nll(t_it, s_it, cnt),
            },
        }
    full_ts = out["by_k"]["k_full"]["true_minus_shuf"]["seed_ci"]["mean"]
    shares = {}
    for kv in (4, 8, 16):
        v = out["by_k"][f"k_{kv}"]["true_minus_shuf"]["seed_ci"]["mean"]
        shares[f"k_{kv}_share_of_full"] = round(v / full_ts, 5) if abs(full_ts) > 1e-9 else None
    out["true_minus_shuf_shares_of_full"] = shares
    out["broadened_k8_lt_50pct"] = bool(shares["k_8_share_of_full"] is not None and shares["k_8_share_of_full"] < 0.50)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-cross-gpu-parity", action="store_true")
    ap.add_argument("--out-json", type=Path, default=OUT_DIR / "exploratory_test_f_adapter_sites_report.json")
    args = ap.parse_args()

    t0 = time.time()
    s1_rep_path = OUT_DIR / "phase_a_isolation_stage1_report.json"
    s1_ref_path = OUT_DIR / "stage1_ref_cache.json"
    assert s1_rep_path.exists() and s1_ref_path.exists(), "Stage 1 report & ref cache must exist before Test F!"
    s1_rep = json.loads(s1_rep_path.read_text())
    s1_ref = json.loads(s1_ref_path.read_text())
    base_res = s1_ref["base"]
    fros_true = s1_ref["fros_true"]

    paths = ev.default_paths()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(s1.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(s1.MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_m_eval = dict(np.load(CACHE / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    d_all4 = dict(np.load(CACHE / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True))
    sets = s1.load_all_5_sets(tok, base258.EXP257_DATA, paths["plato_dir"], d_c, d_m_eval)
    myth_views = s1.build_held_myth_views(tok, sets["held_myth"][0], d_m_eval)
    view_names = [vn for vn, _, _ in myth_views["views"]] + [sn for sn in sets if sn != "held_myth"]
    n_code_tr = len(d_c["tr_ids_off"]) - 1

    gpu_guard = td_mod.verify_same_gpu_or_cross_gpu_parity(
        model, tok, d_all4, sets, myth_views, s1_rep, pad_id, dev, n_code_tr, args.verify_cross_gpu_parity
    )

    arms_f = (
        ("f1_qkv_o_down_L2_23_true", False),
        ("f1_qkv_o_down_L2_23_shuf", True),
    )
    ad_dir = OUT_DIR / "adapters_test_f"
    ad_dir.mkdir(parents=True, exist_ok=True)
    train_diags = {a: [] for a, _ in arms_f}
    group_audits = {a: [] for a, _ in arms_f}
    mod_audits = {a: [] for a, _ in arms_f}
    tot_fros = {a: [] for a, _ in arms_f}

    for sd in SEEDS:
        for aname, shuf_f in arms_f:
            pt_p = ad_dir / f"{aname}_s{sd}.pt"
            dg_p = ad_dir / f"{aname}_s{sd}_diag.json"
            if pt_p.exists() and dg_p.exists():
                st = torch.load(pt_p, map_location="cpu", weights_only=True)
                td = json.loads(dg_p.read_text())
                fro_v = s1.adapter_fro(st)
            else:
                st, fro_v, td = train_f1_and_save(model, tok, d_all4, sd, shuffle_geo=shuf_f, n_code_tr=n_code_tr)
                td["fro"] = fro_v
                torch.save(st, pt_p); dg_p.write_text(json.dumps(td, indent=2))
            tot_fros[aname].append(fro_v)
            group_audits[aname].append({"seed": sd, **td_mod.per_group_fro_and_sq_shares(st)})
            mod_audits[aname].append({"seed": sd, **per_module_fro_audit(st)})
            train_diags[aname].append({"seed": sd, **td})
            print(f"[F1:TRAIN {aname:26s} s={sd}] fro={fro_v:.5f} L0={td['loss_step0']}->L60={td['loss_step60']}", flush=True)
            del st

    # Matched k-truncation targets on held_myth (24 positions per passage with t >= 64, matching Test A2)
    seqs_m = sets["held_myth"][0]
    k_targets = []
    for gi, ids in enumerate(seqs_m):
        L = len(ids) - 1
        if L <= 68:
            continue
        ts = sorted(set(np.linspace(64, L - 1, min(24, L - 64)).round().astype(int).tolist()))
        for t in ts:
            k_targets.append((gi, t, int(ids[t + 1])))

    guard_tuple = s1.capture_unwrapped_guard_logits(model, seqs_m, pad_id, dev)
    wrappers = attach_f1_wrappers(model, rank=16)
    toggle_guards = []

    eval_full = {a: {vn: [] for vn in view_names} for a, _ in arms_f}
    eval_nm = {a: {vn: [] for vn in view_names} for a, _ in arms_f}
    nm_alphas = {a: [] for a, _ in arms_f}
    k_full = {a: [] for a, _ in arms_f}
    k_nm = {a: [] for a, _ in arms_f}

    try:
        for _, _, _, _, w in wrappers:
            w.enabled = False
        k_base = score_k_profile_per_item(model, seqs_m, k_targets, len(seqs_m), pad_id, dev)

        for si, sd in enumerate(SEEDS):
            for aname, _ in arms_f:
                st = torch.load(ad_dir / f"{aname}_s{sd}.pt", map_location="cpu", weights_only=True)
                b_sc = s1.load_adapter_into_wrappers(wrappers, st, dev)
                toggle_guards.append(s1.verify_lora_toggle_guard(model, wrappers, b_sc, guard_tuple, dev, label=f"F1:{aname}_s{sd}"))
                alpha_nm = float(fros_true[si]) / max(1e-9, float(tot_fros[aname][si]))
                nm_alphas[aname].append(round(alpha_nm, 5))

                res = s1.eval_all_views_multi_configs_fp32(
                    model, wrappers, b_sc, sets, myth_views, pad_id, dev,
                    [("full", lambda li: 1.0), ("norm_matched", lambda li, a=alpha_nm: a)],
                    batch_size=4, need_kl=True,
                )
                for vn in view_names:
                    eval_full[aname][vn].append({"seed": sd, **res[vn]["full"]})
                    eval_nm[aname][vn].append({"seed": sd, "alpha": round(alpha_nm, 5), **res[vn]["norm_matched"]})

                # Context-length k=1..64,full at alpha=1.0 AND at matched-norm alpha!
                for tag, _, _, _, w in wrappers:
                    w.scale = b_sc[tag]; w.enabled = True
                k_full[aname].append(score_k_profile_per_item(model, seqs_m, k_targets, len(seqs_m), pad_id, dev))

                for tag, _, _, _, w in wrappers:
                    w.scale = b_sc[tag] * alpha_nm; w.enabled = True
                k_nm[aname].append(score_k_profile_per_item(model, seqs_m, k_targets, len(seqs_m), pad_id, dev))

                print(
                    f"[F1:EVAL  {aname:26s} s={sd}] myth full={res['held_myth']['full']['cv2_nll']:.5f} "
                    f"nm(a={alpha_nm:.3f})={res['held_myth']['norm_matched']['cv2_nll']:.5f} "
                    f"k8_nm={k_nm[aname][-1]['k_8']['mean_nll']:.5f} kfull_nm={k_nm[aname][-1]['k_full']['mean_nll']:.5f}",
                    flush=True,
                )
                del st
    finally:
        s1.detach_lora_wrappers(wrappers)
        del model; gc.collect(); torch.cuda.empty_cache()

    k_summary_full = summarize_k_profiles(k_base, k_full["f1_qkv_o_down_L2_23_true"], k_full["f1_qkv_o_down_L2_23_shuf"])
    k_summary_nm = summarize_k_profiles(k_base, k_nm["f1_qkv_o_down_L2_23_true"], k_nm["f1_qkv_o_down_L2_23_shuf"])

    # --- Locked Gain Rule (same as Test E, matched norm, paired by seed vs Stage 1) ---
    s1_true_myth = [r["cv2_nll"] for r in s1_ref["true"]["held_myth"]]
    s1_shuf_myth = [r["cv2_nll"] for r in s1_ref["shuf"]["held_myth"]]
    s1_ts_myth = [t - s for t, s in zip(s1_true_myth, s1_shuf_myth)]
    s1_true_wt2 = [r["cv2_nll"] for r in s1_ref["true"]["wikitext2"]]
    s1_true_code = [r["cv2_nll"] for r in s1_ref["true"]["code_eval"]]

    f1_ts_nm = [
        t["cv2_nll"] - s["cv2_nll"]
        for t, s in zip(eval_nm["f1_qkv_o_down_L2_23_true"]["held_myth"], eval_nm["f1_qkv_o_down_L2_23_shuf"]["held_myth"])
    ]
    diff_ts = s1.sample_stats([v - b for v, b in zip(f1_ts_nm, s1_ts_myth)])
    wt2_diff = s1.sample_stats([r["cv2_nll"] - b for r, b in zip(eval_nm["f1_qkv_o_down_L2_23_true"]["wikitext2"], s1_true_wt2)])
    code_diff = s1.sample_stats([r["cv2_nll"] - b for r, b in zip(eval_nm["f1_qkv_o_down_L2_23_true"]["code_eval"], s1_true_code)])
    beats_myth = bool(diff_ts["ci95_hi"] < 0.0)
    wt2_ok = bool(wt2_diff["mean"] <= 0.0 or wt2_diff["ci95_lo"] <= 0.0)
    code_ok = bool(code_diff["mean"] <= 0.0 or code_diff["ci95_lo"] <= 0.0)

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "TEST_F_ADAPTER_SITES_QKV_O_DOWN_L2_23",
        "stage1_module_sha256": s1.stage1_module_sha256(),
        "gpu_parity_guard": gpu_guard,
        "elapsed_sec": round(time.time() - t0, 1),
        "toggle_guards_verified_count": len(toggle_guards),
        "all_toggle_guards_passed": all(g["verified"] for g in toggle_guards),
        "norm_matched_alphas": nm_alphas,
        "train_diagnostics": train_diags,
        "per_group_fro_audit": group_audits,
        "per_module_fro_audit": mod_audits,
        "locked_verdict": {
            "broadened_norm_matched_k8_lt_50pct": k_summary_nm["broadened_k8_lt_50pct"],
            "broadened_alpha1_k8_lt_50pct": k_summary_full["broadened_k8_lt_50pct"],
            "k_shares_norm_matched": k_summary_nm["true_minus_shuf_shares_of_full"],
            "k_shares_alpha1": k_summary_full["true_minus_shuf_shares_of_full"],
            "f1_true_minus_shuf_held_myth_nm": s1.sample_stats(f1_ts_nm),
            "stage1_true_minus_shuf_held_myth": s1.sample_stats(s1_ts_myth),
            "f1_minus_stage1_true_minus_shuf_nm": diff_ts,
            "f1_minus_stage1_wikitext2_nm": wt2_diff,
            "f1_minus_stage1_code_eval_nm": code_diff,
            "beats_stage1_held_myth_ci_excl_0": beats_myth,
            "wt2_cost_not_larger": wt2_ok,
            "code_cost_not_larger": code_ok,
            "counts_as_gain": bool(beats_myth and wt2_ok and code_ok),
        },
        "context_length_profile_norm_matched": k_summary_nm,
        "context_length_profile_alpha1": k_summary_full,
        "main_table_full_alpha1": td_mod.summarize_unified_table(eval_full, base_res, view_names),
        "main_table_norm_matched": td_mod.summarize_unified_table(eval_nm, base_res, view_names),
    }
    args.out_json.write_text(json.dumps(report, indent=2))
    print(
        f"[TEST_F DONE] broadened_nm={k_summary_nm['broadened_k8_lt_50pct']} "
        f"gain={report['locked_verdict']['counts_as_gain']} | saved -> {args.out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
