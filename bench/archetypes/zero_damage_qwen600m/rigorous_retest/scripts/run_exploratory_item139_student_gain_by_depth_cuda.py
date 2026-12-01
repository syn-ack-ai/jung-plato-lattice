#!/usr/bin/env python3
"""
Exploratory Item 139 (Test D) — Student Gain by Depth (`L0..L27`) on `Qwen3-0.6B` (dreamer RTX 4090, FP32).

STATUS: EXPLORATORY_UNREGISTERED (Follow-Up Test D, pre-registered at 7c4fce6 & amended per Referee Note on 42db3b3
Point 4 BEFORE running; forward passes ONLY on saved Item 102 LoRA checkpoints; zero training; zero dataset text
stored in repo/JSON/logs; stdout emits allow-listed `[ITEM139 ...]` lines only).

By-layer method (one line):
  Apply Qwen3-0.6B's own final RMSNorm + unembedding (`model.lm_head(model.model.norm(h_L))`) at every decoder
  layer L0..L27 in FP32 to score exact Item 102 `cv2` next-word NLL (with L27 verified bit-matched to full-model
  Item 102 NLL to < 1e-4).

Arms & Roles (Referee Note Point 4):
  - Sign convention: `delta = arm - base` next-word NLL (`cv2`); NEGATIVE is better (loss reduction),
    POSITIVE is worse (loss increase / harm).
  - 4a. Registered arm: `T2 x1` (`120c` frozen primary, plus `120d` trainable sensitivity) on `wm234` next-word loss
        (with `fl295` conclusion tokens reported beside it).
  - 4b. Reference rows: `base`, `C0 x1` (`120c` frozen & `120d` trainable), `plain_ce x1` (`120c` frozen),
        plus `T2s x1` (`120c` frozen shuffled control).
  - 4c. Exploratory add-on (explicitly labelled `exploratory_addon`): `T1 x4` (`120c` frozen & `120d` trainable) on
        the same by-layer measure, reporting the first layer where harm (`delta > 0`, both CIs > 0) appears relative
        to the aligned blocks `8 / 14 / 19 / 23` (`d30 / d50 / d70 / d85`).
  - Secondary causal check: progressive adapter layer-prefix sweep (LoRA active on L2..k only) for `T2 x1`, `C0 x1`,
    and exploratory `T1 x4` (`120c` frozen).
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_item102_teacher_dose_grid_cuda as I102

MODEL_ID = "Qwen/Qwen3-0.6B"
SEEDS = (101, 102, 103, 104, 105)
ALIGNED_BLOCKS = {"d30": 8, "d50": 14, "d70": 19, "d85": 23}
PREFIX_KS = (2, 5, 8, 11, 14, 17, 19, 21, 23, 25, 27)


@torch.no_grad()
def eval_logit_lens_all_layers_fp32(model, seqs: list, pts_list: list, slice_masks: dict, pad_id: int, dev, batch_size: int = 16):
    """Fast packed-token FP32 logit-lens `cv2` NLL at EVERY layer L0..L27 (`lm_head(norm(h_L))`).
    Mathematically identical to per-sequence FP32 `eval_nll_slices_fp32` at L27, ~12x faster on RTX 4090."""
    model.eval()
    layers = model.model.layers
    n_layers = len(layers)
    norm_fn = model.model.norm
    lm_head = model.lm_head
    n_items = len(seqs)
    nT = len(I102.T_GRID)
    inv_ts = [1.0 / float(T) for T in I102.T_GRID]
    snames = list(slice_masks.keys())

    item_nll = {sn: np.zeros((n_layers, n_items, nT), dtype=np.float64) for sn in snames}
    item_tok = {sn: np.zeros(n_items, dtype=np.int64) for sn in snames}
    for gi in range(n_items):
        for sn in snames:
            item_tok[sn][gi] = int(slice_masks[sn][gi].sum())

    cap = {}
    hooks = [
        layers[li].register_forward_hook(
            lambda _m, _i, out, idx=li: cap.__setitem__(idx, (out[0] if isinstance(out, tuple) else out).detach())
        )
        for li in range(n_layers)
    ]

    try:
        for st in range(0, n_items, batch_size):
            batch = seqs[st : st + batch_size]
            ml = max(len(x) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)

            # Build packed valid-token coordinate lists once per batch
            b_idx_l, t_idx_l, tgt_l = [], [], []
            spans = []  # (gi, start_off, end_off)
            cur_off = 0
            for bi, ids in enumerate(batch):
                gi = st + bi
                L = len(ids)
                inp[bi, :L] = torch.tensor(ids, dtype=torch.long, device=dev)
                att[bi, :L] = 1
                fp = int(pts_list[gi][0]) if pts_list is not None else 0
                L_sc = max(0, (L - 1) - fp)
                if L_sc > 0:
                    b_idx_l.extend([bi] * L_sc)
                    t_idx_l.extend(range(fp, L - 1))
                    tgt_l.extend(ids[fp + 1 : L])
                    spans.append((gi, cur_off, cur_off + L_sc))
                    cur_off += L_sc

            if cur_off == 0:
                continue

            b_idx_t = torch.tensor(b_idx_l, dtype=torch.long, device=dev)
            t_idx_t = torch.tensor(t_idx_l, dtype=torch.long, device=dev)
            tgt_t = torch.tensor(tgt_l, dtype=torch.long, device=dev)

            cap.clear()
            _ = model.model(input_ids=inp, attention_mask=att, use_cache=False)

            # Process packed scored tokens in chunks of 2048 so VRAM stays tiny (~1.2 GB peak)
            chunk_sz = 2048
            for li in range(n_layers):
                h_pack = cap[li][b_idx_t, t_idx_t]  # (N_tok, D)
                nll_pack = np.empty((cur_off, nT), dtype=np.float64)
                for c0 in range(0, cur_off, chunk_sz):
                    c1 = min(cur_off, c0 + chunk_sz)
                    lg = lm_head(norm_fn(h_pack[c0:c1])).float()  # (C, V)
                    t_c = tgt_t[c0:c1]
                    tgt_lg = lg.gather(1, t_c.unsqueeze(1)).squeeze(1)
                    for ti, invT in enumerate(inv_ts):
                        nll_pack[c0:c1, ti] = (torch.logsumexp(lg * invT, dim=-1) - tgt_lg * invT).cpu().numpy()
                    del lg
                for gi, o0, o1 in spans:
                    sub = nll_pack[o0:o1]
                    for sn in snames:
                        m = slice_masks[sn][gi]
                        if m.any():
                            item_nll[sn][li, gi] = sub[m].sum(axis=0)
            cap.clear()
            del inp, att, b_idx_t, t_idx_t, tgt_t
        torch.cuda.empty_cache()
    finally:
        for hk in hooks:
            hk.remove()

    folds = np.array([i % 2 for i in range(n_items)], dtype=np.int32)
    by_layer = []
    for li in range(n_layers):
        all_nll = item_nll["all_tokens"][li]
        all_tok = item_tok["all_tokens"]
        cv2_ti = []
        for f in (0, 1):
            tr_m = folds != f
            ti = int(np.argmin(all_nll[tr_m].sum(axis=0) / max(1, int(all_tok[tr_m].sum()))))
            cv2_ti.append(ti)
        layer_rec = {"layer": li, "cv2_T": [I102.T_GRID[cv2_ti[0]], I102.T_GRID[cv2_ti[1]]], "slices": {}}
        for sn in snames:
            mat = item_nll[sn][li]
            tk = item_tok[sn]
            tot_tok = int(tk.sum())
            cv2_sums = np.zeros(n_items, dtype=np.float64)
            for f in (0, 1):
                te_m = folds == f
                cv2_sums[te_m] = mat[te_m, cv2_ti[f]]
            layer_rec["slices"][sn] = {
                "n_tokens": tot_tok,
                "nll_cv2": round(float(cv2_sums.sum() / max(1, tot_tok)), 6),
                "item_cv2_sum": cv2_sums,
                "item_tok": tk,
            }
        by_layer.append(layer_rec)
    return by_layer


@torch.no_grad()
def capture_layer_hidden_samples(model, seqs: list, pad_id: int, dev, max_seqs: int = 40, batch_size: int = 16):
    layers = model.model.layers
    n_layers = len(layers)
    sub = seqs[:max_seqs]
    d_model = int(model.get_input_embeddings().weight.shape[1])
    out = np.zeros((n_layers, len(sub), d_model), dtype=np.float32)
    cap = {}
    hooks = [
        layers[li].register_forward_hook(
            lambda _m, _i, o, idx=li: cap.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach())
        )
        for li in range(n_layers)
    ]
    try:
        for st in range(0, len(sub), batch_size):
            batch = sub[st : st + batch_size]
            ml = max(len(x) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            for bi, ids in enumerate(batch):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                att[bi, : len(ids)] = 1
            cap.clear()
            _ = model.model(input_ids=inp, attention_mask=att, use_cache=False)
            for li in range(n_layers):
                h_l = cap[li].float()
                for bi, ids in enumerate(batch):
                    L = len(ids)
                    out[li, st + bi] = h_l[bi, 1:L].mean(dim=0).cpu().numpy()
            cap.clear()
            del inp, att
    finally:
        for hk in hooks:
            hk.remove()
    return out


def _summarize_depth_profile(base_layers: list, seed_layers_list: list, slice_name: str, tag: str) -> dict:
    """Summarize arm - base NLL (negative = better, positive = harm) at every layer L0..L27
    with BOTH 5-seed t-CI and 10k passage-bootstrap CI."""
    n_layers = len(base_layers)
    per_layer = []
    for li in range(n_layers):
        bs = base_layers[li]["slices"][slice_name]
        seed_d = [sl[li]["slices"][slice_name]["nll_cv2"] - bs["nll_cv2"] for sl in seed_layers_list]
        mean_item_d = np.mean([sl[li]["slices"][slice_name]["item_cv2_sum"] - bs["item_cv2_sum"] for sl in seed_layers_list], axis=0)
        st_ci = I102._five_seed_t_ci(seed_d)
        bt_ci = I102._boot_nll_diff_ci(mean_item_d, bs["item_tok"], I102._det_seed(f"139|{tag}|{slice_name}|L{li}"))
        sig_gain = bool(st_ci["sig_lt_0"] and bt_ci["sig_lt_0"])
        sig_harm = bool(st_ci["sig_gt_0"] and bt_ci["sig_gt_0"])
        per_layer.append({
            "layer": li,
            "depth_pct": round(100.0 * li / max(1, n_layers - 1), 1),
            "is_aligned_block": li in ALIGNED_BLOCKS.values(),
            "base_nll_cv2": bs["nll_cv2"],
            "arm_nll_cv2_mean": round(float(np.mean([sl[li]["slices"][slice_name]["nll_cv2"] for sl in seed_layers_list])), 6),
            "delta_mean": st_ci["mean"],
            "seed_t_ci95": st_ci["ci95"],
            "passage_boot_ci95": bt_ci["ci95"],
            "both_cis_lt_0_gain": sig_gain,
            "both_cis_gt_0_harm": sig_harm,
        })

    gain_layers = [r["layer"] for r in per_layer if r["both_cis_lt_0_gain"]]
    harm_layers = [r["layer"] for r in per_layer if r["both_cis_gt_0_harm"]]
    first_gain_layer = gain_layers[0] if gain_layers else None
    first_harm_layer = harm_layers[0] if harm_layers else None
    best_row = min(per_layer, key=lambda r: r["delta_mean"])
    worst_row = max(per_layer, key=lambda r: r["delta_mean"])
    peak_gain_layer = int(best_row["layer"]) if best_row["both_cis_lt_0_gain"] else None

    first_post_peak_null_layer = None
    if peak_gain_layer is not None:
        for r in per_layer[peak_gain_layer + 1 :]:
            if not r["both_cis_lt_0_gain"]:
                first_post_peak_null_layer = int(r["layer"])
                break

    first_topdown_null_layer = None
    if per_layer[-1]["both_cis_lt_0_gain"]:
        for r in reversed(per_layer):
            if not r["both_cis_lt_0_gain"]:
                first_topdown_null_layer = int(r["layer"])
                break

    return {
        "sign_convention": "arm_minus_base_cv2_NLL_negative_is_better_positive_is_harm",
        "aligned_blocks": ALIGNED_BLOCKS,
        "first_layer_with_sig_gain_bottom_up": first_gain_layer,
        "peak_gain_layer": peak_gain_layer,
        "peak_gain_delta": best_row["delta_mean"],
        "first_layer_after_peak_indistinguishable_from_zero": first_post_peak_null_layer,
        "first_layer_going_down_from_L27_indistinguishable_from_zero": first_topdown_null_layer,
        "gain_persists_at_final_L27": bool(per_layer[-1]["both_cis_lt_0_gain"]),
        "first_layer_with_sig_harm_bottom_up": first_harm_layer,
        "peak_harm_layer": int(worst_row["layer"]) if worst_row["both_cis_gt_0_harm"] else None,
        "peak_harm_delta": worst_row["delta_mean"],
        "final_L27_delta": per_layer[-1]["delta_mean"],
        "by_layer": per_layer,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp263-dir", type=Path, default=I102.EXP263_DIR)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s1 = I102.s1
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    dt = np.load(args.exp263_dir / "cache/test_s_frozen_donors_22_30_50.npz", allow_pickle=True)
    d_m_eval = dict(np.load(args.exp263_dir / "cache/targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))

    wm_f, wm_o = dt["wm_ev_ids_flat"], dt["wm_ev_ids_off"]
    wm_pf, wm_po = dt["wm_ev_pts_flat"], dt["wm_ev_pts_off"]
    wm380_seqs = [wm_f[int(wm_o[i]) : int(wm_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(len(wm_o) - 1)]
    wm380_pts = [np.clip(wm_pf[int(wm_po[i]) : int(wm_po[i + 1])].astype(np.int64), 1, len(wm380_seqs[i]) - 1).tolist() for i in range(len(wm_o) - 1)]
    hm_f, hm_o = d_m_eval["ev_ids_flat"], d_m_eval["ev_ids_off"]
    hm_set = {tuple(hm_f[int(hm_o[i]) : int(hm_o[i + 1])].astype(np.int64)[:512].tolist()) for i in range(len(hm_o) - 1)}
    common_234_idxs = [i for i, s in enumerate(wm380_seqs) if tuple(s) in hm_set]
    assert len(common_234_idxs) == 234
    wm234_seqs = [wm380_seqs[i] for i in common_234_idxs]
    wm234_pts = [wm380_pts[i] for i in common_234_idxs]
    wm234_slices = {"all_tokens": [np.ones(max(0, (len(sq) - 1) - int(pt[0])), dtype=bool) for sq, pt in zip(wm234_seqs, wm234_pts)]}

    lg_f, lg_o = dt["lg_ev_ids_flat"], dt["lg_ev_ids_off"]
    lg_pf, lg_po = dt["lg_ev_pts_flat"], dt["lg_ev_pts_off"]
    fl295_seqs = [lg_f[int(lg_o[i]) : int(lg_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(len(lg_o) - 1)]
    fl295_pts = [np.clip(lg_pf[int(lg_po[i]) : int(lg_po[i + 1])].astype(np.int64), 1, len(fl295_seqs[i]) - 1).tolist() for i in range(len(lg_o) - 1)]
    assert len(fl295_seqs) == 295
    fl_conc_masks, fl_conc_meta = I102.c234._build_formal_logic_conclusion_slices(fl295_seqs, fl295_pts, tok)
    assert fl_conc_meta["conclusion_mask_sha256"] == I102.EXPECTED_FL_MASK_SHA256
    assert fl_conc_meta["n_conclusion_tokens"] == 6879
    fl295_slices = {
        "all_tokens": [np.ones(max(0, (len(sq) - 1) - int(pt[0])), dtype=bool) for sq, pt in zip(fl295_seqs, fl295_pts)],
        "conclusion_tokens": fl_conc_masks["conclusion_tokens"],
    }
    print(f"[ITEM139] loaded wm234={len(wm234_seqs)} fl295={len(fl295_seqs)} conc_tok={fl_conc_meta['n_conclusion_tokens']}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()
    guard_tuple = s1.capture_unwrapped_guard_logits(model, wm234_seqs, pad_id, dev)

    tb = time.time()
    base_wm = eval_logit_lens_all_layers_fp32(model, wm234_seqs, wm234_pts, wm234_slices, pad_id, dev, args.batch_size)
    base_fl = eval_logit_lens_all_layers_fp32(model, fl295_seqs, fl295_pts, fl295_slices, pad_id, dev, args.batch_size)
    base_h = capture_layer_hidden_samples(model, wm234_seqs, pad_id, dev, max_seqs=40, batch_size=args.batch_size)
    wm_l27_err = abs(base_wm[-1]["slices"]["all_tokens"]["nll_cv2"] - 3.602828)
    fl_l27_err = abs(base_fl[-1]["slices"]["conclusion_tokens"]["nll_cv2"] - 2.551533)
    assert wm_l27_err < 1e-4 and fl_l27_err < 1e-4, f"L27 parity mismatch: wm={wm_l27_err}, fl={fl_l27_err}"
    print(f"[ITEM139] base L27 parity PASS wm_err={wm_l27_err:.2e} fl_err={fl_l27_err:.2e} elapsed_s={time.time()-tb:.1f}", flush=True)

    fdir = args.exp263_dir / "results_item102_wave1_primary_frozen/adapters"
    tdir = args.exp263_dir / "results_item102_wave1_sensitivity_trainable/adapters"
    arm_specs = [
        ("120c_frozen_x1_T2",       "registered_primary_4a", fdir, "x1_T2"),
        ("120d_trainable_x1_T2",    "registered_sensitivity_4a", tdir, "x1_T2"),
        ("120c_frozen_x1_C0",       "reference_4b",          fdir, "x1_C0"),
        ("120d_trainable_x1_C0",    "reference_4b",          tdir, "x1_C0"),
        ("120c_frozen_x1_plain_ce", "reference_4b",          fdir, "x1_plain_ce"),
        ("120c_frozen_x1_T2s",      "reference_shuffled_4b", fdir, "x1_T2s"),
        ("120c_frozen_x4_T1",       "exploratory_addon_4c",  fdir, "x4_T1"),
        ("120d_trainable_x4_T1",    "exploratory_addon_4c",  tdir, "x4_T1"),
    ]

    arms_out = {}
    for arm_tag, role_label, adir, pfx in arm_specs:
        ta = time.time()
        wm_seeds, fl_seeds, rel_shifts = [], [], []
        tguards_ok = True
        for sd in SEEDS:
            pt_p = adir / f"{pfx}_s{sd}.pt"
            st = torch.load(pt_p, map_location="cpu", weights_only=True)
            wrappers = s1.attach_lora_wrappers(model, rank=16)
            try:
                b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"139:{arm_tag}_s{sd}")
                tguards_ok = tguards_ok and bool(tg["verified"])
                wm_seeds.append(eval_logit_lens_all_layers_fp32(model, wm234_seqs, wm234_pts, wm234_slices, pad_id, dev, args.batch_size))
                fl_seeds.append(eval_logit_lens_all_layers_fp32(model, fl295_seqs, fl295_pts, fl295_slices, pad_id, dev, args.batch_size))
                arm_h = capture_layer_hidden_samples(model, wm234_seqs, pad_id, dev, max_seqs=40, batch_size=args.batch_size)
                num = np.linalg.norm(arm_h - base_h, axis=-1).mean(axis=1)
                den = np.maximum(1e-8, np.linalg.norm(base_h, axis=-1).mean(axis=1))
                rel_shifts.append((num / den).tolist())
            finally:
                s1.detach_lora_wrappers(wrappers)
                del wrappers, st
                gc.collect()
                torch.cuda.empty_cache()

        wm_prof = _summarize_depth_profile(base_wm, wm_seeds, "all_tokens", f"{arm_tag}|wm234")
        fl_prof = _summarize_depth_profile(base_fl, fl_seeds, "conclusion_tokens", f"{arm_tag}|fl_conc")
        arms_out[arm_tag] = {
            "role": role_label,
            "toggle_guards_all_passed": tguards_ok,
            "wm234_all_tokens": wm_prof,
            "fl295_conclusion_tokens": fl_prof,
            "mean_rel_hidden_shift_by_layer": [round(float(x), 6) for x in np.mean(rel_shifts, axis=0).tolist()],
            "elapsed_sec": round(time.time() - ta, 1),
        }
        print(
            f"[ITEM139] arm={arm_tag} ({role_label}) wm_L27={wm_prof['final_L27_delta']:+.5f} "
            f"[gain_first=L{wm_prof['first_layer_with_sig_gain_bottom_up']} peak=L{wm_prof['peak_gain_layer']} "
            f"post_null={wm_prof['first_layer_after_peak_indistinguishable_from_zero']} harm_first=L{wm_prof['first_layer_with_sig_harm_bottom_up']}] | "
            f"fl_L27={fl_prof['final_L27_delta']:+.5f} [gain_first=L{fl_prof['first_layer_with_sig_gain_bottom_up']} harm_first=L{fl_prof['first_layer_with_sig_harm_bottom_up']}] "
            f"elapsed_s={arms_out[arm_tag]['elapsed_sec']}",
            flush=True,
        )

    # Secondary: progressive adapter layer-prefix causal sweep (LoRA active on L2..k only)
    prefix_sweep = {}
    for arm_tag, role_label, adir, pfx in (
        ("120c_frozen_x1_T2", "registered_primary_4a", fdir, "x1_T2"),
        ("120c_frozen_x1_C0", "reference_4b",          fdir, "x1_C0"),
        ("120c_frozen_x4_T1", "exploratory_addon_4c",  fdir, "x4_T1"),
    ):
        sw_rows = []
        for k_max in PREFIX_KS:
            wm_d_seeds, fl_d_seeds = [], []
            for sd in SEEDS:
                pt_p = adir / f"{pfx}_s{sd}.pt"
                st_full = torch.load(pt_p, map_location="cpu", weights_only=True)
                st_pref = {}
                for k_name, v in st_full.items():
                    li = int(k_name.split(".")[0][1:])
                    if li <= k_max:
                        st_pref[k_name] = v
                    else:
                        st_pref[k_name] = {
                            "lora_A": torch.zeros_like(v["lora_A"]),
                            "lora_B": torch.zeros_like(v["lora_B"]),
                            "scale": float(v["scale"]),
                        }
                wrappers = s1.attach_lora_wrappers(model, rank=16)
                try:
                    s1.load_adapter_into_wrappers(wrappers, st_pref, dev)
                    ew = I102.eval_nll_slices_fp32(model, wm234_seqs, wm234_pts, wm234_slices, pad_id, dev, args.batch_size)
                    ef = I102.eval_nll_slices_fp32(model, fl295_seqs, fl295_pts, fl295_slices, pad_id, dev, args.batch_size)
                    wm_d_seeds.append(ew["slices"]["all_tokens"]["nll_cv2"] - base_wm[-1]["slices"]["all_tokens"]["nll_cv2"])
                    fl_d_seeds.append(ef["slices"]["conclusion_tokens"]["nll_cv2"] - base_fl[-1]["slices"]["conclusion_tokens"]["nll_cv2"])
                finally:
                    s1.detach_lora_wrappers(wrappers)
                    del wrappers, st_full, st_pref
                    gc.collect()
                    torch.cuda.empty_cache()
            sw_rows.append({
                "lora_active_through_layer": int(k_max),
                "wm234_final_delta": I102._five_seed_t_ci(wm_d_seeds),
                "fl_conc_final_delta": I102._five_seed_t_ci(fl_d_seeds),
            })
        prefix_sweep[arm_tag] = {"role": role_label, "cutoffs": sw_rows}
        print(f"[ITEM139] prefix_sweep done arm={arm_tag} n_cutoffs={len(sw_rows)}", flush=True)

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 139 (Test D) — Student Gain by Depth (L0..L27, Qwen3-0.6B, Item 102 Saved Adapters)",
        "by_layer_method_one_line": "FP32 logit-lens `model.lm_head(model.model.norm(h_L))` exact Item 102 cv2 next-word NLL at every layer L0..L27 (L27 parity-verified <1e-4 against full model).",
        "sign_convention": "arm_minus_base_cv2_NLL_negative_is_better_positive_is_harm",
        "aligned_blocks": ALIGNED_BLOCKS,
        "zero_dataset_text_stored": True,
        "script_sha256": script_sha,
        "base_L27_parity_guard": {"wm234_abs_err": wm_l27_err, "fl_conc_abs_err": fl_l27_err, "passed": True},
        "base_by_layer": [
            {
                "layer": li,
                "wm234_nll_cv2": base_wm[li]["slices"]["all_tokens"]["nll_cv2"],
                "fl_conc_nll_cv2": base_fl[li]["slices"]["conclusion_tokens"]["nll_cv2"],
            }
            for li in range(len(base_wm))
        ],
        "arms_logit_lens_by_layer": arms_out,
        "secondary_adapter_prefix_causal_sweep": prefix_sweep,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM139] ALL_DONE out={args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
