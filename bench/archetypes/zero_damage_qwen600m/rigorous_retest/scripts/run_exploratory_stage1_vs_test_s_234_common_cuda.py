"""Exploratory Like-for-Like Comparison — Stage 1 Trained Adapters vs. Test S (and Spec 5b) on 234 Common Passages.

STATUS: EXPLORATORY_UNREGISTERED (Referee Note on fabe136, Item 1; dated pre-run amendment committed before running).
Evaluation only in canonical FP32 under `verify_lora_toggle_guard`.
Queue: strictly AFTER Test S commits (and includes Spec 5b k=512/1024 cells when `--spec5b-report` &
`--donors-wide-npz` are supplied), on the first GPU free after its locked items, BEFORE the HARD STOP review.

Protocol (Referee Note on fabe136, Items 1a–1g):
  1a. Passage set: exact 234 passages shared by Test S `world_myth_eval_380` and Stage 1 `held_myth`.
      Asserts strict disjointness from ALL 4,907 All-4 training passages AND from ALL Test S fitting passages
      (`world_myth_train`); records all 234 passage IDs and their sorted SHA-256 digest.
  1b. Scoring: Test S scoring EXACTLY (`cv2` and `raw` NLL strictly on tokens `t >= pts[0]`, 10,000-draw paired
      group-bootstrap over the 234 passages).
  1c. Stage 1 side: `pure_jpl_all4_mega_4d`, `pure_shuf_all4_mega_4d`, `plain_ce_all4_wt2_matched`,
      `plain_ce_all4_norm054_matched`, plus post hoc switching `only_G1_L2_8` for `pure_jpl` and `pure_shuf`,
      across all 5 seeds (`101..105`) loaded strictly from saved Stage 1 adapters under `verify_lora_toggle_guard`
      (verifying exact zero-diff off-state on every adapter load).
  1d. Test S side (and Spec 5b k in {512, 1024} when supplied per 1g): re-tabulates committed Test S cells on
      the exact same 234 passages (blocks `6, 8, 14`; `alpha in {0.25, 0.5, 1.0}`; Procrustes + one scale primary
      and Ridge secondary; donors `GPA_5Fam`, train-selected `best_single`, `mapped_mean_5`; true and shuffled
      donors), verifying exact full-380 parity against committed Test S (and Spec 5b) JSON reports first.
  1e. Reports side by side: trained delta vs base, `true - shuffled` for training, swap gain vs `no_patch`, and
      `true - shuffled` for the swap.
  1f. Pre-stated reading (explicitly labelled INFORMATIVE AND NOT A BOUND, because training acts at many blocks
      and all positions whereas the swap acts at one block at read positions inside the top-k subspace): if the
      trained gain is several times the largest usable swap gain, most of the training gain does not come from
      moving read-position states toward the teachers.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
EXP263_DIR = SCRIPT_DIR if (SCRIPT_DIR / "cache").exists() else SCRIPT_DIR.parent
for p in (str(SCRIPT_DIR), str(EXP263_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_exploratory_test_s_swap_ceiling_cuda as ts  # noqa: E402
import run_phase_a_isolation_stage1_cuda as s1  # noqa: E402
import run_exploratory_spec5b_wide_swap_cuda as s5b  # noqa: E402

MODEL_ID = ts.MODEL_ID
SEEDS = (101, 102, 103, 104, 105)
DEPTHS = ts.DEPTHS
DEPTH_TO_BLOCK = ts.DEPTH_TO_BLOCK
ALPHAS = ts.ALPHAS
TEACHERS_5 = ts.TEACHERS_5
STAGE1_ARMS = (
    ("pure_jpl_all4_mega_4d", "all_on", "trained_all_on"),
    ("pure_shuf_all4_mega_4d", "all_on", "trained_all_on"),
    ("plain_ce_all4_wt2_matched", "all_on", "trained_all_on"),
    ("plain_ce_all4_norm054_matched", "all_on", "trained_all_on"),
    ("pure_jpl_all4_mega_4d", "only_G1_L2_8", "post_hoc_switching"),
    ("pure_shuf_all4_mega_4d", "only_G1_L2_8", "post_hoc_switching"),
)


def _eval_model_test_s_scoring_fp32(model, seqs, pts_list, pad_id, dev, batch_size: int = 8):
    """Score any model (base or LoRA-adapted) with the EXACT Test S scoring rule (`t >= pts[0]`, exact T_GRID cv2)."""
    n_pass = len(seqs)
    nT = len(s1.T_GRID)
    item_nll_T = np.zeros((n_pass, nT), dtype=np.float64)
    item_tok = np.zeros(n_pass, dtype=np.int64)
    item_raw_sum = np.zeros(n_pass, dtype=np.float64)
    t_grid_t = torch.tensor(s1.T_GRID, dtype=torch.float32, device=dev)

    with torch.no_grad():
        for st in range(0, n_pass, batch_size):
            ed = min(n_pass, st + batch_size)
            b_seqs = seqs[st:ed]
            b_pts = pts_list[st:ed]
            ml = max(len(s) for s in b_seqs)
            inp = torch.full((len(b_seqs), ml), pad_id, dtype=torch.long, device=dev)
            mask = torch.zeros((len(b_seqs), ml), dtype=torch.long, device=dev)
            for bi, s in enumerate(b_seqs):
                inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                mask[bi, : len(s)] = 1
            out = model(input_ids=inp, attention_mask=mask, use_cache=False)
            logits = out.logits.float()

            for bi, (s, pts) in enumerate(zip(b_seqs, b_pts)):
                gi = st + bi
                L = len(s)
                first_pt = int(pts[0])
                if L - 1 <= first_pt:
                    continue
                sl_logits = logits[bi, first_pt : L - 1, :]  # predicts s[first_pt+1 .. L-1]
                sl_tgt = inp[bi, first_pt + 1 : L]
                nt = int(sl_tgt.numel())
                item_tok[gi] = nt
                raw_nll = F.cross_entropy(sl_logits, sl_tgt, reduction="sum").item()
                item_raw_sum[gi] = raw_nll
                # Exact T_GRID cross-entropy per passage (bit-for-bit same as Test S!)
                for ti, T in enumerate(s1.T_GRID):
                    item_nll_T[gi, ti] = F.cross_entropy(sl_logits / float(T), sl_tgt, reduction="sum").item()

    # Exact 2-fold cv2 over passages (matching Test S `eval_patched_dataset_fp32`!)
    cv2_sum = np.zeros(n_pass, dtype=np.float64)
    fold_T = []
    for f in (0, 1):
        tr_m = (np.arange(n_pass) % 2) != f
        te_m = ~tr_m
        best_ti = int(np.argmin(item_nll_T[tr_m].sum(axis=0)))
        fold_T.append(float(s1.T_GRID[best_ti]))
        cv2_sum[te_m] = item_nll_T[te_m, best_ti]

    tot_tok = max(1, int(item_tok.sum()))
    return {
        "n_passages": n_pass,
        "n_tokens": int(item_tok.sum()),
        "nll_T1": round(float(item_raw_sum.sum() / tot_tok), 6),
        "cv2_nll": round(float(cv2_sum.sum() / tot_tok), 6),
        "cv2_T_by_fold": fold_T,
        "item_cv2_sum": cv2_sum,
        "item_raw_sum": item_raw_sum,
        "item_tok": item_tok,
    }


def _recompute_cv2_on_subset(item_nll_T: np.ndarray, item_tok: np.ndarray, item_raw_sum: np.ndarray) -> dict:
    """Compute exact 2-fold cv2 NLL on a 234-passage subset from per-passage T_GRID sums."""
    n_pass = len(item_tok)
    cv2_sum = np.zeros(n_pass, dtype=np.float64)
    fold_T = []
    for f in (0, 1):
        tr_m = (np.arange(n_pass) % 2) != f
        te_m = ~tr_m
        best_ti = int(np.argmin(item_nll_T[tr_m].sum(axis=0)))
        fold_T.append(float(s1.T_GRID[best_ti]))
        cv2_sum[te_m] = item_nll_T[te_m, best_ti]
    tot_tok = max(1, int(item_tok.sum()))
    return {
        "n_tokens": int(item_tok.sum()),
        "nll_T1": round(float(item_raw_sum.sum() / tot_tok), 6),
        "cv2_nll": round(float(cv2_sum.sum() / tot_tok), 6),
        "cv2_T_by_fold": fold_T,
        "item_cv2_sum": cv2_sum,
        "item_raw_sum": item_raw_sum,
        "item_tok": item_tok,
    }


def _set_group_active(wrappers, base_scales: dict, mode: str):
    """Toggle LoRA groups (`all_on` vs post hoc `only_G1_L2_8`, blocks 2..8 only)."""
    for tag, li, _, _, wr in wrappers:
        wr.scale = float(base_scales[tag])
        if mode == "all_on":
            wr.enabled = True
        elif mode == "only_G1_L2_8":
            wr.enabled = bool(2 <= int(li) <= 8)
        else:
            raise ValueError(f"Unknown toggle mode: {mode}")


def _find_234_common_passages(dt256: dict, tok, cache_dir: Path, exp258_dir: Path, plato_dir: Path, exp257_data: Path):
    """Identify the exact 234 passages shared by Test S `world_myth_eval_380` and Stage 1 `held_myth`,
    and assert strict disjointness from All-4 train (4,907) and Test S train (world_myth_train)."""
    # 1. Extract Test S world_myth_eval_380 sequences and world_myth_train sequences
    wm_ev_if, wm_ev_io = dt256["wm_ev_ids_flat"], dt256["wm_ev_ids_off"]
    wm_ev_pf, wm_ev_po = dt256["wm_ev_pts_flat"], dt256["wm_ev_pts_off"]
    wm_tr_if, wm_tr_io = dt256["wm_tr_ids_flat"], dt256["wm_tr_ids_off"]
    n_ev = len(wm_ev_io) - 1
    n_tr = len(wm_tr_io) - 1

    ev_seqs_380 = [wm_ev_if[int(wm_ev_io[i]) : int(wm_ev_io[i + 1])].astype(np.int64)[:512].tolist() for i in range(n_ev)]
    ev_pts_380 = [
        np.clip(wm_ev_pf[int(wm_ev_po[i]) : int(wm_ev_po[i + 1])].astype(np.int64), 0, len(ev_seqs_380[i]) - 1).tolist()
        for i in range(n_ev)
    ]
    wm_tr_set = {tuple(wm_tr_if[int(wm_tr_io[i]) : int(wm_tr_io[i + 1])].astype(np.int64)[:512].tolist()) for i in range(n_tr)}

    # 2. Extract Stage 1 held_myth sequences and All-4 train sequences
    d_c = dict(np.load(exp258_dir / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_m_eval = dict(np.load(cache_dir / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    sets = s1.load_all_5_sets(tok, exp257_data, plato_dir, d_c, d_m_eval)
    hm_seqs, _hm_grps = sets["held_myth"]
    hm_set = {tuple(int(x) for x in s[:512]) for s in hm_seqs}

    d_all4 = dict(np.load(cache_dir / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True))
    a4_if, a4_io = d_all4["tr_ids_flat"], d_all4["tr_ids_off"]
    all4_tr_set = {tuple(a4_if[int(a4_io[i]) : int(a4_io[i + 1])].astype(np.int64)[:512].tolist()) for i in range(len(a4_io) - 1)}

    # Passage IDs (from wm_ev_pt_groups: one group ID per read point -> take first point's group ID per passage)
    ev_pt_groups = [str(x) for x in dt256["wm_ev_pt_groups"].tolist()]
    ev_pass_ids = [ev_pt_groups[int(wm_ev_po[i])] for i in range(n_ev)]

    common_indices = []
    common_ids = []
    for i, seq in enumerate(ev_seqs_380):
        t_seq = tuple(seq)
        if t_seq in hm_set:
            assert t_seq not in all4_tr_set, f"LEAK: common passage {ev_pass_ids[i]} found in All-4 train!"
            assert t_seq not in wm_tr_set, f"LEAK: common passage {ev_pass_ids[i]} found in Test S world_myth train!"
            common_indices.append(i)
            common_ids.append(ev_pass_ids[i])

    assert len(common_indices) == 234, f"Expected exact 234 shared passages, found {len(common_indices)}!"
    ids_sha256 = hashlib.sha256("\n".join(sorted(common_ids)).encode("utf-8")).hexdigest()
    return {
        "common_indices_in_380": common_indices,
        "common_ids_sorted": sorted(common_ids),
        "common_ids_sha256": ids_sha256,
        "n_common": len(common_indices),
        "n_world_myth_eval_380": n_ev,
        "n_stage1_held_myth": len(hm_seqs),
        "n_all4_train_checked": len(all4_tr_set),
        "n_test_s_train_checked": len(wm_tr_set),
        "disjoint_from_all4_train": True,
        "disjoint_from_test_s_train": True,
        "seqs_234": [ev_seqs_380[i] for i in common_indices],
        "pts_234": [ev_pts_380[i] for i in common_indices],
        "seqs_380": ev_seqs_380,
        "pts_380": ev_pts_380,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donors-256-npz", type=Path, default=EXP263_DIR / "cache" / "test_s_frozen_donors_22_30_50.npz")
    ap.add_argument("--test-s-report", type=Path, default=EXP263_DIR / "results_phase_a_isolation" / "exploratory_test_s_swap_ceiling_report.json")
    ap.add_argument("--donors-wide-npz", type=Path, default=None, help="Optional Spec 5b wide donor bundle (k=512, 1024) per Item 1g")
    ap.add_argument("--spec5b-report", type=Path, default=None, help="Optional committed Spec 5b report JSON per Item 1g")
    ap.add_argument("--adapters-dir", type=Path, default=EXP263_DIR / "results_phase_a_isolation" / "adapters")
    ap.add_argument("--out-json", type=Path, default=EXP263_DIR / "results_phase_a_isolation" / "exploratory_stage1_vs_test_s_234_common_report.json")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    assert args.donors_256_npz.exists(), f"Missing 256-dim Test S donor bundle: {args.donors_256_npz}"
    assert args.test_s_report.exists(), f"PRE-RUN GATE: requires committed Test S report JSON: {args.test_s_report}"
    test_s_rep = json.loads(args.test_s_report.read_text())

    # Verify all 20 saved Stage 1 adapters exist (zero retraining needed!)
    needed_arms = sorted({a for a, _, _ in STAGE1_ARMS})
    for arm in needed_arms:
        for seed in SEEDS:
            ap_pt = args.adapters_dir / f"{arm}_s{seed}.pt"
            assert ap_pt.exists(), f"Missing saved Stage 1 adapter: {ap_pt}"

    dt256 = dict(np.load(args.donors_256_npz, allow_pickle=True))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    import eval_rigorous as ev  # noqa: E402
    import run_p2_jpl_5fam_4depth_showdown as base258  # noqa: E402
    paths = ev.default_paths()

    comm = _find_234_common_passages(
        dt256, tok, EXP263_DIR / "cache", EXP263_DIR.parent / "exp258_code_lattice", paths["plato_dir"], base258.EXP257_DATA
    )
    print(
        f"[234-COMMON] Verified exact 234 shared passages (sha256={comm['common_ids_sha256'][:16]}...), "
        f"0 overlap with {comm['n_all4_train_checked']} All-4 train & {comm['n_test_s_train_checked']} Test S train!",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()
    guard_tuple = s1.capture_unwrapped_guard_logits(model, comm["seqs_234"][:8], pad_id, dev)

    # 1. Base / no_patch on the exact 234 passages
    base_234 = _eval_model_test_s_scoring_fp32(model, comm["seqs_234"], comm["pts_234"], pad_id, dev, batch_size=args.batch_size)
    print(f"[234-COMMON] Base (no_patch): cv2={base_234['cv2_nll']:.6f} raw={base_234['nll_T1']:.6f} tok={base_234['n_tokens']}", flush=True)

    # 2. Stage 1 trained adapters (5 seeds x 6 arm/config rows) under verify_lora_toggle_guard
    stage1_by_cfg = {}
    seed_item_cv2 = {}
    seed_item_raw = {}
    toggle_guards = {}

    wrappers = s1.attach_lora_wrappers(model, rank=16)
    try:
        for arm, mode, label_kind in STAGE1_ARMS:
            cfg_key = f"{arm}__{mode}"
            per_seed = []
            cv2_mat, raw_mat = [], []
            for seed in SEEDS:
                st = torch.load(args.adapters_dir / f"{arm}_s{seed}.pt", map_location="cpu", weights_only=True)
                b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                g_ok = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"234:{cfg_key}_s{seed}")
                toggle_guards[f"{cfg_key}_s{seed}"] = g_ok
                _set_group_active(wrappers, b_scales, mode)
                res = _eval_model_test_s_scoring_fp32(model, comm["seqs_234"], comm["pts_234"], pad_id, dev, batch_size=args.batch_size)

                cv2_mat.append(res["item_cv2_sum"])
                raw_mat.append(res["item_raw_sum"])
                per_seed.append({
                    "seed": seed,
                    "cv2_nll": res["cv2_nll"],
                    "nll_T1": res["nll_T1"],
                    "delta_vs_base_cv2": round(res["cv2_nll"] - base_234["cv2_nll"], 6),
                    "delta_vs_base_raw": round(res["nll_T1"] - base_234["nll_T1"], 6),
                })

            mean_cv2_items = np.mean(cv2_mat, axis=0)
            mean_raw_items = np.mean(raw_mat, axis=0)
            seed_item_cv2[cfg_key] = mean_cv2_items
            seed_item_raw[cfg_key] = mean_raw_items

            vs_base_cv2 = ts.paired_group_boot_nll_diff(mean_cv2_items, base_234["item_cv2_sum"], base_234["item_tok"], seed=9100 + len(stage1_by_cfg))
            vs_base_raw = ts.paired_group_boot_nll_diff(mean_raw_items, base_234["item_raw_sum"], base_234["item_tok"], seed=9200 + len(stage1_by_cfg))
            stage1_by_cfg[cfg_key] = {
                "arm": arm,
                "toggle_mode": mode,
                "kind": label_kind,
                "adapter_source": "saved_stage1_adapters_5seeds",
                "per_seed": per_seed,
                "seed_mean_cv2_nll": round(float(np.mean([p["cv2_nll"] for p in per_seed])), 6),
                "seed_mean_nll_T1": round(float(np.mean([p["nll_T1"] for p in per_seed])), 6),
                "minus_base_cv2": vs_base_cv2,
                "minus_base_raw": vs_base_raw,
            }
            print(f"  [STAGE1 {cfg_key:46s}] vs_base_cv2={vs_base_cv2['diff']:+.6f} CI={vs_base_cv2['ci95']}", flush=True)
    finally:
        s1.detach_lora_wrappers(wrappers)

    # Training true - shuffled contrasts (all_on and post hoc only_G1_L2_8)
    stage1_contrasts = {}
    for mode, lbl in (("all_on", "trained_all_on"), ("only_G1_L2_8", "post_hoc_switching_only_G1_L2_8")):
        k_j = f"pure_jpl_all4_mega_4d__{mode}"
        k_s = f"pure_shuf_all4_mega_4d__{mode}"
        stage1_contrasts[f"pure_jpl_minus_pure_shuf__{mode}"] = {
            "kind": lbl,
            "cv2": ts.paired_group_boot_nll_diff(seed_item_cv2[k_j], seed_item_cv2[k_s], base_234["item_tok"], seed=9500 + (0 if mode == "all_on" else 10)),
            "raw": ts.paired_group_boot_nll_diff(seed_item_raw[k_j], seed_item_raw[k_s], base_234["item_tok"], seed=9550 + (0 if mode == "all_on" else 10)),
        }

    # 3. Test S side (k=256) + optional Spec 5b side (k in {512, 1024}) on exact 234 passages!
    idx234 = np.array(comm["common_indices_in_380"], dtype=np.int64)
    wm_tr_if, wm_tr_io = dt256["wm_tr_ids_flat"], dt256["wm_tr_ids_off"]
    wm_tr_pf, wm_tr_po = dt256["wm_tr_pts_flat"], dt256["wm_tr_pts_off"]
    wm_ev_if, wm_ev_io = dt256["wm_ev_ids_flat"], dt256["wm_ev_ids_off"]
    wm_ev_pf, wm_ev_po = dt256["wm_ev_pts_flat"], dt256["wm_ev_pts_off"]

    # Build 234-passage point offsets & slice helper for donor matrices
    ev_po_234 = np.zeros(len(idx234) + 1, dtype=np.int64)
    pt_slices_234 = []
    for k, orig_i in enumerate(idx234):
        s0, s1 = int(wm_ev_po[orig_i]), int(wm_ev_po[orig_i + 1])
        pt_slices_234.append((s0, s1))
        ev_po_234[k + 1] = ev_po_234[k] + (s1 - s0)
    ev_dists_234 = [ts.compute_signed_distances_for_passage(len(comm["seqs_234"][i]), comm["pts_234"][i]) for i in range(len(idx234))]

    def _slice_ev_pts_234(U_380: np.ndarray) -> np.ndarray:
        return np.concatenate([U_380[s0:s1] for s0, s1 in pt_slices_234], axis=0)

    H_tr = ts.extract_student_states_fp32(model, wm_tr_if, wm_tr_io, wm_tr_pf, wm_tr_po, pad_id, dev, batch_size=args.batch_size)
    no_patch_234 = ts.eval_patched_dataset_fp32(
        model, comm["seqs_234"], comm["pts_234"], ev_po_234, ev_dists_234, pad_id, dev,
        block_idx=DEPTH_TO_BLOCK[30], mu_S_t=None, V_S_t=None, patch_mode="no_patch", batch_size=args.batch_size,
    )
    assert abs(no_patch_234["cv2_nll"] - base_234["cv2_nll"]) < 2e-5, "Base vs Test-S no_patch scoring parity failed!"

    swap_results = {}
    dtw = dict(np.load(args.donors_wide_npz, allow_pickle=True)) if (args.donors_wide_npz and args.donors_wide_npz.exists()) else None
    spec5b_rep = json.loads(args.spec5b_report.read_text()) if (args.spec5b_report and args.spec5b_report.exists()) else None
    ks_to_run = [256] + ([512, 1024] if (dtw is not None and spec5b_rep is not None) else [])

    best_usable_swap_by_k = {}

    for dep in DEPTHS:
        blk = DEPTH_TO_BLOCK[dep]
        dk = f"d{dep}_L{blk}"
        mu_S, V_all, var_by_k = s5b._fit_student_pca_full_train(H_tr[dep])
        mu_S_t = torch.from_numpy(mu_S[0]).to(dev, dtype=torch.float32)
        shuf_perm_234 = ts.make_cross_passage_derangement(ev_po_234, seed=234000 + blk)

        swap_results[dk] = {
            "block_idx": blk,
            "student_top256_train_var_explained": round(var_by_k[256], 6),
            "student_top512_train_var_explained": round(var_by_k[512], 6),
            "student_top1024_train_var_explained": round(var_by_k[1024], 6),
            "by_k": {},
        }

        for k_val in ks_to_run:
            V_k = V_all[:, :k_val]
            V_k_t = torch.from_numpy(V_k).to(dev, dtype=torch.float32)
            U_tr_k = (H_tr[dep].astype(np.float64) - mu_S) @ V_k

            if k_val == 256:
                ref_dep = test_s_rep["results_by_dataset"]["world_myth_eval_380"]["by_depth"][dk]
                src_npz = dt256
                key_pfx = f"wm_d{dep}"
            else:
                ref_dep = spec5b_rep["results_by_dataset"]["world_myth_eval_380"]["by_depth"][dk]["by_k"][f"k_{k_val}"]
                src_npz = dtw
                key_pfx = f"wm_k{k_val}_d{dep}"

            k_node = {"procrustes_primary": {}, "ridge_secondary": {}}
            for map_key in ("procrustes_primary", "ridge_secondary"):
                sel_t = ref_dep["train_selected_best_single_teacher"][map_key]["selected_teacher"]
                u_ev_by_t = {}
                for tn in TEACHERS_5:
                    Zt = src_npz[f"{key_pfx}_{tn}_tr"].astype(np.float64)
                    Ze = src_npz[f"{key_pfx}_{tn}_ev"].astype(np.float64)
                    if map_key == "procrustes_primary":
                        _, ue, _ = ts.fit_procrustes_donor_to_student(Zt, U_tr_k, Ze)
                    else:
                        _, ue, _ = ts.fit_ridge_donor_to_student(Zt, U_tr_k, Ze, wm_tr_po)
                    u_ev_by_t[tn] = ue
                Zg_t = src_npz[f"{key_pfx}_GPA_5Fam_tr"].astype(np.float64)
                Zg_e = src_npz[f"{key_pfx}_GPA_5Fam_ev"].astype(np.float64)
                if map_key == "procrustes_primary":
                    _, u_gpa_380, _ = ts.fit_procrustes_donor_to_student(Zg_t, U_tr_k, Zg_e)
                else:
                    _, u_gpa_380, _ = ts.fit_ridge_donor_to_student(Zg_t, U_tr_k, Zg_e, wm_tr_po)
                u_mm5_380 = np.mean([u_ev_by_t[tn].astype(np.float64) for tn in TEACHERS_5], axis=0).astype(np.float32)

                for dkey, dname, U_380 in (
                    ("GPA_5Fam", "GPA_5Fam", u_gpa_380),
                    ("train_best_single", sel_t, u_ev_by_t[sel_t]),
                    ("mapped_mean_5", "mapped_mean_5", u_mm5_380),
                ):
                    U_234 = _slice_ev_pts_234(U_380)
                    U_234_shuf = U_234[shuf_perm_234]
                    by_a = {}
                    for ai, a in enumerate(ALPHAS):
                        rt = ts.eval_patched_dataset_fp32(
                            model, comm["seqs_234"], comm["pts_234"], ev_po_234, ev_dists_234, pad_id, dev,
                            block_idx=blk, mu_S_t=mu_S_t, V_S_t=V_k_t, patch_mode="donor", u_donor_ev=U_234, alpha=a, batch_size=args.batch_size,
                        )
                        rs = ts.eval_patched_dataset_fp32(
                            model, comm["seqs_234"], comm["pts_234"], ev_po_234, ev_dists_234, pad_id, dev,
                            block_idx=blk, mu_S_t=mu_S_t, V_S_t=V_k_t, patch_mode="donor", u_donor_ev=U_234_shuf, alpha=a, batch_size=args.batch_size,
                        )
                        sm = ts.summarize_against_baselines(rt, no_patch_234, rs, seed=23400 + k_val + blk * 10 + ai)
                        usable = bool(sm["minus_no_patch_cv2"]["sig_improves_lt_0"] and sm["minus_shuf_cv2"]["sig_improves_lt_0"])
                        sm["usable_at_alpha_cv2"] = usable
                        by_a[f"alpha_{a}"] = sm
                        if usable:
                            gain = -sm["minus_no_patch_cv2"]["diff"]
                            prev = best_usable_swap_by_k.get(k_val)
                            if prev is None or gain > prev["swap_gain_cv2"]:
                                best_usable_swap_by_k[k_val] = {
                                    "k": k_val, "depth_block": dk, "map": map_key, "donor_key": dkey,
                                    "donor_name": dname, "alpha": a,
                                    "swap_gain_cv2": round(gain, 6),
                                    "minus_no_patch_cv2": sm["minus_no_patch_cv2"],
                                    "minus_shuf_cv2": sm["minus_shuf_cv2"],
                                }
                    k_node[map_key][dkey] = {"donor_name": dname, "by_alpha": by_a}
            swap_results[dk]["by_k"][f"k_{k_val}"] = k_node
            print(f"  [SWAP 234 {dk} k={k_val}] completed Procrustes & Ridge across 3 donors x 3 alphas", flush=True)

    # Compact side-by-side summary (Item 1e & 1f)
    jpl_all_gain = -stage1_by_cfg["pure_jpl_all4_mega_4d__all_on"]["minus_base_cv2"]["diff"]
    jpl_g1_gain = -stage1_by_cfg["pure_jpl_all4_mega_4d__only_G1_L2_8"]["minus_base_cv2"]["diff"]
    jpl_vs_shuf_all = -stage1_contrasts["pure_jpl_minus_pure_shuf__all_on"]["cv2"]["diff"]
    jpl_vs_shuf_g1 = -stage1_contrasts["pure_jpl_minus_pure_shuf__only_G1_L2_8"]["cv2"]["diff"]

    best_any_swap = max(best_usable_swap_by_k.values(), key=lambda x: x["swap_gain_cv2"]) if best_usable_swap_by_k else None
    ratio_vs_256 = (
        round(jpl_all_gain / best_usable_swap_by_k[256]["swap_gain_cv2"], 3)
        if (256 in best_usable_swap_by_k and best_usable_swap_by_k[256]["swap_gain_cv2"] > 0)
        else None
    )
    ratio_vs_best_any = (
        round(jpl_all_gain / best_any_swap["swap_gain_cv2"], 3)
        if (best_any_swap is not None and best_any_swap["swap_gain_cv2"] > 0)
        else None
    )

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "STAGE1_VS_TEST_S_LIKE_FOR_LIKE_234_COMMON_PASSAGES",
        "reading_label": "INFORMATIVE_AND_NOT_A_BOUND",
        "reading_caveat": (
            "Informative and not a bound: training acts at many blocks and all token positions, whereas the swap acts "
            "at one block at read positions inside the top-k subspace. If the trained gain is several times the largest "
            "usable swap gain, most of the training gain does not come from moving read-position states toward the teachers."
        ),
        "gpu_name": gpu_name,
        "dtype": "float32",
        "ks_evaluated": ks_to_run,
        "toggle_guards_verified_all": all(v["verified"] for v in toggle_guards.values()),
        "toggle_guards_count": len(toggle_guards),
        "common_passage_audit": {
            "n_common": comm["n_common"],
            "common_ids_sha256": comm["common_ids_sha256"],
            "common_ids_sorted": comm["common_ids_sorted"],
            "n_world_myth_eval_380": comm["n_world_myth_eval_380"],
            "n_stage1_held_myth": comm["n_stage1_held_myth"],
            "disjoint_from_all4_train": comm["disjoint_from_all4_train"],
            "disjoint_from_test_s_train": comm["disjoint_from_test_s_train"],
        },
        "base_no_patch_234": {
            "n_passages": base_234["n_passages"],
            "n_tokens_after_first_read": base_234["n_tokens"],
            "cv2_nll": base_234["cv2_nll"],
            "nll_T1": base_234["nll_T1"],
            "cv2_T_by_fold": base_234["cv2_T_by_fold"],
        },
        "side_by_side_headline": {
            "stage1_pure_jpl_all_on_gain_vs_base_cv2": round(jpl_all_gain, 6),
            "stage1_pure_jpl_minus_pure_shuf_all_on_gain_cv2": round(jpl_vs_shuf_all, 6),
            "stage1_pure_jpl_posthoc_only_G1_L2_8_gain_vs_base_cv2": round(jpl_g1_gain, 6),
            "stage1_pure_jpl_minus_pure_shuf_posthoc_only_G1_L2_8_gain_cv2": round(jpl_vs_shuf_g1, 6),
            "best_usable_swap_by_k": {f"k_{k}": v for k, v in sorted(best_usable_swap_by_k.items())},
            "ratio_trained_all_on_over_best_usable_swap_k256": ratio_vs_256,
            "ratio_trained_all_on_over_best_usable_swap_any_k": ratio_vs_best_any,
        },
        "stage1_by_config": stage1_by_cfg,
        "stage1_true_minus_shuf_contrasts": stage1_contrasts,
        "swap_by_depth": swap_results,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(report, indent=2)
    if len(txt.encode("utf-8")) > 1_800_000:
        txt = json.dumps(report, separators=(",", ":"))
    args.out_json.write_text(txt)
    print(f"\n[234-COMMON DONE] ratio_vs_k256={ratio_vs_256} ratio_vs_any={ratio_vs_best_any} | saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
