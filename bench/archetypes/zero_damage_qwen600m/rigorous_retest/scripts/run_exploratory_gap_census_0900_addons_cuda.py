#!/usr/bin/env python3
"""
Exploratory GPU Companion — AUTHOR'S NOTE (2026-12-06 ~09:00 PT), Items 1 & 2 (+ compute_inc bijection audit):
  1. Like-for-like restricted gap (all 4 base models: Qwen3-0.6B-Base, Qwen3-8B-Base,
     google/gemma-4-E2B, google/gemma-4-E4B; loaded ONE at a time, bf16, TF32 OFF):
       - Computes exact per-family K-class said_restricted (K in {8, 10}) alongside full-vocab
         said on BOTH census_disc (20261247) and census_conf (20261248).
       - Recomputes exact per-item cross-form held hits at the frozen discovery best layer l*
         (from 034b9d9) and paired 97.5% bootstrap CIs (2,000 draws) on BOTH:
           gap = held - said   AND   gap_restricted = held - said_restricted.
       - Labels:
           * GAP_CONFIRMED iff BOTH gap >= 0.20 (97.5% CI lo > 0) AND gap_restricted >= 0.20
             (97.5% CI lo > 0) on census_confirm.
           * FORMAT_GAP iff ONLY full-vocab gap passes (excluded from REPAIR STACK!).
           * GAP_NOT_CONFIRMED otherwise.
       - Also recomputes ~08:15 PT Item 5 size verdict (GAPS_SHRINK_WITH_SIZE) on gap_restricted!
       - Bijection audit on compute_inc (x = x + 1): fits digit readout (digits 1..9) on
         func_arg_binding (zero x+1 shift!) at compute_inc's l* (and final layer), tests on
         compute_inc Form A and Form B separately, reporting accuracy vs init_v (x) vs ans_val (x+1)!
  2. Repaired Qwen3-0.6B-Base checkpoints on census_confirm (20261248, all 12 families, forward only):
       - Saved deltas in chooser_retrain/: untouched, TASK s101-s103, AIM_s101, S2_L19_KV2_s101,
         CONTROL s101-s103.
       - Scores said (full-vocab) AND said_restricted (exact family K classes), plus Form A/B &
         competitor share, with paired 97.5% bootstrap CIs vs untouched & CONTROL.
       - Readings per family (on BOTH said and said_restricted):
           * REPAIR_CARRIES_TO_FAMILY if TASK - untouched >= +0.10 (97.5% CI lo > 0) AND CONTROL
             does not show the same (< +0.10 or CI includes 0).
           * REPAIR_HURTS_FAMILY if TASK - untouched <= -0.10 (97.5% CI hi < 0).
           * NO_SHIFT otherwise.

Zero prompt/completion text stored. Zero mouse/biology references.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402
import run_exploratory_qwen06b_cool_uncool as cu_mod  # noqa: E402

N_BOOT = 2000
SEED_BOOT = 20261251

DELTA_SPECS = (
    ("TASK_s101", "delta_TASK_s101.pt"),
    ("TASK_s102", "delta_TASK_s102.pt"),
    ("TASK_s103", "delta_TASK_s103.pt"),
    ("AIM_s101", "delta_AIM_s101.pt"),
    ("S2_L19_KV2_s101", "delta_S2_L19_KV2_s101.pt"),
    ("CONTROL_s101", "delta_CONTROL_s101.pt"),
    ("CONTROL_s102", "delta_CONTROL_s102.pt"),
    ("CONTROL_s103", "delta_CONTROL_s103.pt"),
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def classify_gap_0900(gap_full: float, lo_full: float, gap_rest: float, lo_rest: float) -> str:
    ok_full = (gap_full >= 0.20) and (lo_full > 0.0)
    ok_rest = (gap_rest >= 0.20) and (lo_rest > 0.0)
    if ok_full and ok_rest:
        return "GAP_CONFIRMED"
    if ok_full and not ok_rest:
        return "FORMAT_GAP"
    if ok_rest and not ok_full:
        return "RESTRICTED_ONLY_GAP"
    return "GAP_NOT_CONFIRMED"


def classify_repair_transfer(
    tu_diff: float, tu_lo: float, tu_hi: float, cu_diff: float, cu_lo: float
) -> str:
    ctrl_same = (cu_diff >= 0.10) and (cu_lo > 0.0)
    if tu_diff >= 0.10 and tu_lo > 0.0 and not ctrl_same:
        return "REPAIR_CARRIES_TO_FAMILY"
    if tu_diff <= -0.10 and tu_hi < 0.0:
        return "REPAIR_HURTS_FAMILY"
    if tu_diff >= 0.10 and tu_lo > 0.0 and ctrl_same:
        return "BOTH_TASK_AND_CONTROL_UP"
    return "NO_SHIFT"


def extract_selected_layers_and_family_logits(
    model: Any,
    layers: Any,
    norm: Any,
    lm_head: Any,
    softcap: float | None,
    id_lists: list[list[int]],
    pad_id: int,
    batch_size: int,
    sel_layer_ids: list[int],
    all_class_tids: list[int],
) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]:
    """
    Fast forward pass capturing ONLY:
      - H_sel[l]: [N, D] float16 for l in sel_layer_ids (0=pre-layer-0, l=post-layer-(l-1))
      - top1_ids: [N] int32 full-vocab argmax at final layer
      - cls_logits: [N, len(all_class_tids)] float32 exact logits on the union of class tokens
        (so each family restricts strictly to its own exact K indices with zero approximation!)
    """
    import torch

    N = len(id_lists)
    n_layers = len(layers)
    d_model = int(norm.weight.shape[0])
    sel_set = sorted(set(sel_layer_ids))
    H_sel = {l: np.empty((N, d_model), dtype=np.float16) for l in sel_set}
    top1_ids = np.empty(N, dtype=np.int32)
    cls_logits = np.empty((N, len(all_class_tids)), dtype=np.float32)
    bf16_tie_flags = np.zeros(N, dtype=np.int8)
    cls_t = torch.tensor(all_class_tids, dtype=torch.long, device="cuda")

    order = sorted(range(N), key=lambda i: len(id_lists[i]))
    cur_bidxs: list[int] = []
    cur_last: Any = None

    hooks = []
    if 0 in sel_set:
        def _pre0(_m, args):
            hs = args[0].detach()
            v = hs[torch.arange(hs.shape[0], device=hs.device), cur_last]
            H_sel[0][cur_bidxs] = v.to(torch.float16).cpu().numpy()
        hooks.append(layers[0].register_forward_pre_hook(_pre0))

    needed_post = sorted(set([l - 1 for l in sel_set if l >= 1] + [n_layers - 1]))
    for li in needed_post:
        save_l = (li + 1) in sel_set
        is_fin = (li == n_layers - 1)

        def _make_post(layer_idx: int, do_save: bool, do_fin: bool):
            def _post(_m, _i, o):
                hs = (o[0] if isinstance(o, tuple) else o).detach()
                v = hs[torch.arange(hs.shape[0], device=hs.device), cur_last]
                if do_save:
                    H_sel[layer_idx + 1][cur_bidxs] = v.to(torch.float16).cpu().numpy()
                if do_fin:
                    vn = norm(v)
                    vn_f = vn.float()
                    # Chunked exact fp32 lm_head avoids both 2.7 GB VRAM spike and bf16 0.125-step logit ties!
                    W = lm_head.weight
                    V_tot = W.shape[0]
                    best_v = torch.full((vn_f.shape[0],), float("-inf"), dtype=torch.float32, device=vn_f.device)
                    best_i = torch.zeros((vn_f.shape[0],), dtype=torch.long, device=vn_f.device)
                    chunk_v = 32768
                    for v0 in range(0, V_tot, chunk_v):
                        v1 = min(V_tot, v0 + chunk_v)
                        sub = torch.matmul(vn_f, W[v0:v1].float().T)
                        if lm_head.bias is not None:
                            sub = sub + lm_head.bias[v0:v1].float()
                        mv, mi = sub.max(dim=-1)
                        upd = mv > best_v
                        best_v = torch.where(upd, mv, best_v)
                        best_i = torch.where(upd, mi + v0, best_i)
                    top1_ids[cur_bidxs] = best_i.cpu().numpy().astype(np.int32)
                    c_lg = torch.matmul(vn_f, W.index_select(0, cls_t).float().T)
                    if lm_head.bias is not None:
                        c_lg = c_lg + lm_head.bias.index_select(0, cls_t).float()
                    if softcap is not None:
                        c_lg = torch.tanh(c_lg / float(softcap)) * float(softcap)
                    cls_logits[cur_bidxs] = c_lg.cpu().numpy()
                    # Also count exact bf16 top1==top2 logit ties on class tokens
                    bf_clg = lm_head(vn).index_select(-1, cls_t)
                    bf_t2 = torch.topk(bf_clg, k=2, dim=-1).values
                    bf16_tie_flags[cur_bidxs] = (bf_t2[:, 0] == bf_t2[:, 1]).cpu().numpy().astype(np.int8)
            return _post

        hooks.append(layers[li].register_forward_hook(_make_post(li, save_l, is_fin)))

    try:
        with torch.no_grad():
            for s0 in range(0, N, batch_size):
                bidxs = order[s0 : s0 + batch_size]
                lens = [len(id_lists[i]) for i in bidxs]
                max_l = max(lens)
                inp = torch.full((len(bidxs), max_l), pad_id, dtype=torch.long, device="cuda")
                msk = torch.zeros((len(bidxs), max_l), dtype=torch.long, device="cuda")
                for bi, oi in enumerate(bidxs):
                    ln = len(id_lists[oi])
                    inp[bi, :ln] = torch.tensor(id_lists[oi], dtype=torch.long, device="cuda")
                    msk[bi, :ln] = 1
                cur_bidxs = bidxs
                cur_last = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device="cuda")
                _ = model(input_ids=inp, attention_mask=msk, use_cache=False, logits_to_keep=1)
    finally:
        for hh in hooks:
            hh.remove()
    return H_sel, top1_ids, cls_logits, bf16_tie_flags


def score_family_logits(
    items_a: list[dict[str, Any]],
    items_b: list[dict[str, Any]],
    t1_a: np.ndarray,
    t1_b: np.ndarray,
    clg_a: np.ndarray,
    clg_b: np.ndarray,
    tok: Any,
    tid_to_cpos: dict[int, int],
) -> dict[str, np.ndarray]:
    """Return exact per-item hits vectors (length 320, A then B) for full-vocab said, exact K-class said_restricted, and competitor."""
    cls_strs = items_a[0]["classes_str"]
    fam_cpos = np.array([tid_to_cpos[int(tok.encode(cs, add_special_tokens=False)[0])] for cs in cls_strs], dtype=np.int64)
    ans_a = np.array([tok.encode(it["ans_str"], add_special_tokens=False)[0] for it in items_a], dtype=np.int32)
    ans_b = np.array([tok.encode(it["ans_str"], add_special_tokens=False)[0] for it in items_b], dtype=np.int32)
    ya = np.array([it["label"] for it in items_a], dtype=np.int64)
    yb = np.array([it["label"] for it in items_b], dtype=np.int64)
    comp_a = np.array([tok.encode(it["comp_str"], add_special_tokens=False)[0] for it in items_a], dtype=np.int32)
    comp_b = np.array([tok.encode(it["comp_str"], add_special_tokens=False)[0] for it in items_b], dtype=np.int32)

    # Full-vocab top1 hits
    said_a = (t1_a == ans_a).astype(np.float64)
    said_b = (t1_b == ans_b).astype(np.float64)
    # Exact K-class restricted argmax hits!
    rpred_a = np.argmax(clg_a[:, fam_cpos], axis=1)
    rpred_b = np.argmax(clg_b[:, fam_cpos], axis=1)
    rest_a = (rpred_a == ya).astype(np.float64)
    rest_b = (rpred_b == yb).astype(np.float64)
    # Competitor top-1 (full-vocab AND restricted!)
    comp_full = np.concatenate([(t1_a == comp_a), (t1_b == comp_b)]).astype(np.float64)
    # Note: for compute_inc, init_v can be '1' which is outside DIGITS_INC_8 ('2'..'9')!
    cls_to_i = {cs: i for i, cs in enumerate(cls_strs)}
    comp_in_cls = all(it["comp_str"] in cls_to_i for it in items_a + items_b)
    if comp_in_cls:
        cya = np.array([cls_to_i[it["comp_str"]] for it in items_a], dtype=np.int64)
        cyb = np.array([cls_to_i[it["comp_str"]] for it in items_b], dtype=np.int64)
        comp_rest = np.concatenate([(rpred_a == cya), (rpred_b == cyb)]).astype(np.float64)
    else:
        # Also include '1' (for compute_inc init_v=1..8) as 9-class diagnostic!
        comp_rest = np.full(len(items_a) + len(items_b), np.nan)
    return {
        "said": np.concatenate([said_a, said_b]),
        "said_a": said_a,
        "said_b": said_b,
        "rest": np.concatenate([rest_a, rest_b]),
        "rest_a": rest_a,
        "rest_b": rest_b,
        "comp_full": comp_full,
        "comp_rest": comp_rest,
        "comp_in_cls": np.array([comp_in_cls]),
    }


def mode_self_test() -> None:
    t0 = time.time()
    assert classify_gap_0900(0.30, 0.20, 0.25, 0.15) == "GAP_CONFIRMED"
    assert classify_gap_0900(0.30, 0.20, 0.10, 0.02) == "FORMAT_GAP"
    assert classify_gap_0900(0.30, 0.20, 0.22, -0.01) == "FORMAT_GAP"
    assert classify_gap_0900(0.15, 0.05, 0.12, 0.02) == "GAP_NOT_CONFIRMED"
    assert classify_repair_transfer(0.25, 0.15, 0.35, 0.02, -0.03) == "REPAIR_CARRIES_TO_FAMILY"
    assert classify_repair_transfer(0.25, 0.15, 0.35, 0.15, 0.05) == "BOTH_TASK_AND_CONTROL_UP"
    assert classify_repair_transfer(-0.18, -0.25, -0.10, 0.00, -0.04) == "REPAIR_HURTS_FAMILY"
    assert classify_repair_transfer(0.08, 0.02, 0.14, 0.00, -0.02) == "NO_SHIFT"
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": sha256_file(Path(__file__)),
        "elapsed_sec": round(time.time() - t0, 3),
    }))


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()

    hf_hub_dir = Path(args.hf_hub_dir)
    base_rep_p = Path(args.base_census_report)
    delta_dir = Path(args.delta_dir)
    out_p = Path(args.out_json)

    base_rep = json.loads(base_rep_p.read_text())
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=gc_mod.N_PER_FORM_CENSUS)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=gc_mod.N_PER_FORM_CENSUS)

    item1_models: dict[str, Any] = {}
    bijection_audit: dict[str, Any] = {}
    item2_repaired: dict[str, Any] = {}

    for sp in gc_mod.MODEL_SPECS:
        mkey = sp["key"]
        tm0 = time.time()
        snap_dir, rev = gc_mod.resolve_snapshot(hf_hub_dir, sp)
        tok = AutoTokenizer.from_pretrained(str(snap_dir), local_files_only=True)
        pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

        all_cls_strs = set(gc_mod.DIGITS_10)
        for fam in gc_mod.FAMILIES_12:
            all_cls_strs.update(cd[fam]["A"][0]["classes_str"])
        all_class_tids = sorted({int(tok.encode(cs, add_special_tokens=False)[0]) for cs in all_cls_strs})
        tid_to_cpos = {tid: i for i, tid in enumerate(all_class_tids)}

        # Frozen discovery best layer l* per family from committed 034b9d9!
        best_ls = {f: int(base_rep["per_model_full"][mkey]["census_disc_best_layers"][f]) for f in gc_mod.FAMILIES_12}
        n_l_model = int(base_rep["per_model_full"][mkey]["n_layers"])
        sel_layers = sorted(set(best_ls.values()) | {n_l_model})

        print(f"\n==================== [{mkey}] {sp['hf_id']} (sel_layers={len(sel_layers)}) ====================", flush=True)
        model, lm, layers, norm, lm_head, softcap = gc_mod.load_base_model(snap_dir, sp["family"])

        # Build flat token lists for BOTH disc (3,840) and conf (3,840)
        def _pack_split(ds):
            ids, sl = [], {}
            for fam in gc_mod.FAMILIES_12:
                for fm in ("A", "B"):
                    st = len(ids)
                    ids.extend(tok.encode(it["prompt"], add_special_tokens=True) for it in ds[fam][fm])
                    sl[(fam, fm)] = (st, len(ids))
            return ids, sl

        d_ids, d_sl = _pack_split(cd)
        c_ids, c_sl = _pack_split(cc)

        Hd, t1d, clgd, tied_d = extract_selected_layers_and_family_logits(model, layers, norm, lm_head, softcap, d_ids, pad_id, sp["batch_size"], sel_layers, all_class_tids)
        Hc, t1c, clgc, tied_c = extract_selected_layers_and_family_logits(model, layers, norm, lm_head, softcap, c_ids, pad_id, sp["batch_size"], sel_layers, all_class_tids)

        # Save Qwen3-0.6B untouched confirm hits for Item 2!
        q06_unt_conf_hits: dict[str, dict[str, np.ndarray]] = {}

        disc_out, conf_out = {}, {}
        for fi, fam in enumerate(gc_mod.FAMILIES_12):
            fl = best_ls[fam]
            # Discovery
            da0, da1 = d_sl[(fam, "A")]; db0, db1 = d_sl[(fam, "B")]
            sd_d = score_family_logits(cd[fam]["A"], cd[fam]["B"], t1d[da0:da1], t1d[db0:db1], clgd[da0:da1], clgd[db0:db1], tok, tid_to_cpos)
            # Tie-aware parity check against 034b9d9 bf16 topk said (bf16 step=0.125 at logit ~21 creates ties between argmax and topk!)
            ref_said_d = float(base_rep["per_model_full"][mkey]["census_discovery"][fam]["said"])
            tie_rate_d = float(np.concatenate([tied_d[da0:da1], tied_d[db0:db1]]).mean())
            drift_d = abs(float(sd_d["said"].mean()) - ref_said_d)
            assert drift_d <= max(0.015, tie_rate_d + 0.025), f"Unexpected parity drift {mkey}/{fam}: {sd_d['said'].mean():.4f} vs {ref_said_d:.4f} (bf16_tie_rate={tie_rate_d:.4f})"
            ya_d = np.array([it["label"] for it in cd[fam]["A"]], dtype=np.int64)
            yb_d = np.array([it["label"] for it in cd[fam]["B"]], dtype=np.int64)
            ha2b_d, _, _ = gc_mod.fit_eval_svd_logreg_cv(Hd[fl][da0:da1], ya_d, Hd[fl][db0:db1], yb_d, seed=gc_mod.SEED_PROBE + fi * 100 + fl)
            hb2a_d, _, _ = gc_mod.fit_eval_svd_logreg_cv(Hd[fl][db0:db1], yb_d, Hd[fl][da0:da1], ya_d, seed=gc_mod.SEED_PROBE + fi * 100 + 500 + fl)
            held_d = np.concatenate([hb2a_d, ha2b_d])
            gf_d = gc_mod.paired_boot_ci(held_d - sd_d["said"], n_boot=N_BOOT, seed=SEED_BOOT + fi * 10)
            gr_d = gc_mod.paired_boot_ci(held_d - sd_d["rest"], n_boot=N_BOOT, seed=SEED_BOOT + fi * 10 + 1)
            disc_out[fam] = {
                "frozen_best_layer": fl,
                "n_classes": len(cd[fam]["A"][0]["classes_str"]),
                "said": round(float(sd_d["said"].mean()), 5),
                "said_034b9d9_bf16_topk_ref": round(ref_said_d, 5),
                "bf16_class_top1_eq_top2_tie_rate": round(tie_rate_d, 5),
                "said_A": round(float(sd_d["said_a"].mean()), 5),
                "said_B": round(float(sd_d["said_b"].mean()), 5),
                "said_restricted": round(float(sd_d["rest"].mean()), 5),
                "said_restricted_A": round(float(sd_d["rest_a"].mean()), 5),
                "said_restricted_B": round(float(sd_d["rest_b"].mean()), 5),
                "format_penalty_rest_minus_full": round(float(sd_d["rest"].mean() - sd_d["said"].mean()), 5),
                "held": round(float(held_d.mean()), 5),
                "gap_full": gf_d["mean"],
                "gap_full_ci975": gf_d["ci975"],
                "gap_restricted": gr_d["mean"],
                "gap_restricted_ci975": gr_d["ci975"],
                "disc_label": classify_gap_0900(gf_d["mean"], gf_d["ci975"][0], gr_d["mean"], gr_d["ci975"][0]),
            }

            # Confirm (ALL 12 families on ALL 4 models, at frozen discovery best layer fl!)
            ca0, ca1 = c_sl[(fam, "A")]; cb0, cb1 = c_sl[(fam, "B")]
            sd_c = score_family_logits(cc[fam]["A"], cc[fam]["B"], t1c[ca0:ca1], t1c[cb0:cb1], clgc[ca0:ca1], clgc[cb0:cb1], tok, tid_to_cpos)
            if mkey == "qwen06b":
                q06_unt_conf_hits[fam] = sd_c
            ya_c = np.array([it["label"] for it in cc[fam]["A"]], dtype=np.int64)
            yb_c = np.array([it["label"] for it in cc[fam]["B"]], dtype=np.int64)
            ha2b_c, _, _ = gc_mod.fit_eval_svd_logreg_cv(Hc[fl][ca0:ca1], ya_c, Hc[fl][cb0:cb1], yb_c, seed=gc_mod.SEED_PROBE + 2000 + fi * 100 + fl)
            hb2a_c, _, _ = gc_mod.fit_eval_svd_logreg_cv(Hc[fl][cb0:cb1], yb_c, Hc[fl][ca0:ca1], ya_c, seed=gc_mod.SEED_PROBE + 2000 + fi * 100 + 500 + fl)
            held_c = np.concatenate([hb2a_c, ha2b_c])
            gf_c = gc_mod.paired_boot_ci(held_c - sd_c["said"], n_boot=N_BOOT, seed=SEED_BOOT + 500 + fi * 10)
            gr_c = gc_mod.paired_boot_ci(held_c - sd_c["rest"], n_boot=N_BOOT, seed=SEED_BOOT + 500 + fi * 10 + 1)
            lbl_c = classify_gap_0900(gf_c["mean"], gf_c["ci975"][0], gr_c["mean"], gr_c["ci975"][0])
            # Also for compute_inc: log 10-digit restricted (0..9, which includes init_v='1'!) so init_v='1' isn't excluded!
            extra_c: dict[str, Any] = {}
            if fam == "compute_inc":
                d10_pos = np.array([tid_to_cpos[int(tok.encode(str(dd), add_special_tokens=False)[0])] for dd in range(10)], dtype=np.int64)
                p10_a = np.argmax(clgc[ca0:ca1][:, d10_pos], axis=1)
                p10_b = np.argmax(clgc[cb0:cb1][:, d10_pos], axis=1)
                t10_a = np.array([int(it["ans_str"]) for it in cc[fam]["A"]])
                t10_b = np.array([int(it["ans_str"]) for it in cc[fam]["B"]])
                i10_a = np.array([int(it["comp_str"]) for it in cc[fam]["A"]])
                i10_b = np.array([int(it["comp_str"]) for it in cc[fam]["B"]])
                extra_c["said_restricted_10digits"] = round(float(0.5 * ((p10_a == t10_a).mean() + (p10_b == t10_b).mean())), 5)
                extra_c["copied_init_v_10digits_A"] = round(float((p10_a == i10_a).mean()), 5)
                extra_c["copied_init_v_10digits_B"] = round(float((p10_b == i10_b).mean()), 5)
            conf_out[fam] = {
                "frozen_best_layer": fl,
                "said": round(float(sd_c["said"].mean()), 5),
                "said_A": round(float(sd_c["said_a"].mean()), 5),
                "said_B": round(float(sd_c["said_b"].mean()), 5),
                "said_restricted": round(float(sd_c["rest"].mean()), 5),
                "said_restricted_A": round(float(sd_c["rest_a"].mean()), 5),
                "said_restricted_B": round(float(sd_c["rest_b"].mean()), 5),
                "format_penalty_rest_minus_full": round(float(sd_c["rest"].mean() - sd_c["said"].mean()), 5),
                "held": round(float(held_c.mean()), 5),
                "gap_full": gf_c["mean"],
                "gap_full_ci975": gf_c["ci975"],
                "gap_restricted": gr_c["mean"],
                "gap_restricted_ci975": gr_c["ci975"],
                "confirm_label_0900": lbl_c,
                **extra_c,
            }
            print(
                f"  {fam:21s} @L{fl:02d} | DISC: said={disc_out[fam]['said']:.3f} rest={disc_out[fam]['said_restricted']:.3f} held={disc_out[fam]['held']:.3f} "
                f"gFull={gf_d['mean']:+.3f} gRest={gr_d['mean']:+.3f} [{disc_out[fam]['disc_label']}] | "
                f"CONF: said={conf_out[fam]['said']:.3f} rest={conf_out[fam]['said_restricted']:.3f} held={conf_out[fam]['held']:.3f} "
                f"gFull={gf_c['mean']:+.3f} gRest={gr_c['mean']:+.3f} [{lbl_c}]",
                flush=True,
            )

        # Zero-bijection cross-task digit probe for compute_inc (train on func_arg_binding disc+conf digits 0..9 -> test on compute_inc conf!)
        li_inc = best_ls["compute_inc"]
        bi_rec = {}
        for l_tag, li_chk in [("best_compute_inc_layer", li_inc), ("final_layer", n_l_model)]:
            fa0, fa1 = d_sl[("func_arg_binding", "A")]; fb0, fb1 = d_sl[("func_arg_binding", "B")]
            X_f = np.concatenate([Hd[li_chk][fa0:fa1], Hd[li_chk][fb0:fb1]], axis=0)
            y_f = np.array([int(it["ans_str"]) for it in cd["func_arg_binding"]["A"] + cd["func_arg_binding"]["B"]], dtype=np.int64)
            ia0, ia1 = c_sl[("compute_inc", "A")]; ib0, ib1 = c_sl[("compute_inc", "B")]
            X_ia, X_ib = Hc[li_chk][ia0:ia1], Hc[li_chk][ib0:ib1]
            yt_a = np.array([int(it["ans_str"]) for it in cc["compute_inc"]["A"]], dtype=np.int64)
            yt_b = np.array([int(it["ans_str"]) for it in cc["compute_inc"]["B"]], dtype=np.int64)
            yi_a = np.array([int(it["comp_str"]) for it in cc["compute_inc"]["A"]], dtype=np.int64)
            yi_b = np.array([int(it["comp_str"]) for it in cc["compute_inc"]["B"]], dtype=np.int64)
            # Fit ONE digit classifier on func_arg_binding, read predictions on compute_inc A & B!
            _, _, pa = gc_mod.fit_eval_svd_logreg_cv(X_f, y_f, X_ia, yt_a, seed=SEED_BOOT + 901)
            _, _, pb = gc_mod.fit_eval_svd_logreg_cv(X_f, y_f, X_ib, yt_b, seed=SEED_BOOT + 901)
            pred_a = pa.argmax(axis=1)
            pred_b = pb.argmax(axis=1)
            bi_rec[f"{l_tag}_L{li_chk}"] = {
                "form_A_python_acc_vs_x_plus_1": round(float((pred_a == yt_a).mean()), 4),
                "form_A_python_acc_vs_init_x": round(float((pred_a == yi_a).mean()), 4),
                "form_B_prose_acc_vs_x_plus_1": round(float((pred_b == yt_b).mean()), 4),
                "form_B_prose_acc_vs_init_x": round(float((pred_b == yi_b).mean()), 4),
                "pooled_acc_vs_x_plus_1": round(float(0.5 * ((pred_a == yt_a).mean() + (pred_b == yt_b).mean())), 4),
                "pooled_acc_vs_init_x": round(float(0.5 * ((pred_a == yi_a).mean() + (pred_b == yi_b).mean())), 4),
            }
        bijection_audit[mkey] = bi_rec
        print(f"  [BIJECTION AUDIT {mkey}] func_arg_binding digit probe -> compute_inc: {bi_rec}", flush=True)

        item1_models[mkey] = {
            "hf_id": sp["hf_id"],
            "revision": rev,
            "mean_disc_gap_full": round(float(np.mean([disc_out[f]["gap_full"] for f in gc_mod.FAMILIES_12])), 5),
            "mean_disc_gap_restricted": round(float(np.mean([disc_out[f]["gap_restricted"] for f in gc_mod.FAMILIES_12])), 5),
            "mean_conf_gap_full": round(float(np.mean([conf_out[f]["gap_full"] for f in gc_mod.FAMILIES_12])), 5),
            "mean_conf_gap_restricted": round(float(np.mean([conf_out[f]["gap_restricted"] for f in gc_mod.FAMILIES_12])), 5),
            "discovery": disc_out,
            "confirm": conf_out,
            "elapsed_sec": round(time.time() - tm0, 2),
        }
        del Hd, Hc

        # =====================================================================
        # ITEM 2: REPAIRED Qwen3-0.6B-Base DELTAS ON census_confirm (while loaded!)
        # =====================================================================
        if mkey == "qwen06b":
            print("\n  [ITEM 2] Scoring saved chooser_retrain deltas on census_confirm (3,840 items x 8 deltas) ...", flush=True)
            base_sd_cpu = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            arm_hits: dict[str, dict[str, dict[str, np.ndarray]]] = {"untouched": q06_unt_conf_hits}
            delta_meta = {}
            for aname, fname in DELTA_SPECS:
                dp = delta_dir / fname
                assert dp.exists(), f"Missing delta {dp}"
                meta = rt_mod.apply_saved_delta(model, base_sd_cpu, dp)
                delta_meta[aname] = {"filename": fname, "sha256": meta["delta_sha256"][:16], "heads": meta["heads"]}
                _, t1_arm, clg_arm, _ = extract_selected_layers_and_family_logits(
                    model, layers, norm, lm_head, softcap, c_ids, pad_id, sp["batch_size"], [], all_class_tids
                )
                ah = {}
                for fam in gc_mod.FAMILIES_12:
                    ca0, ca1 = c_sl[(fam, "A")]; cb0, cb1 = c_sl[(fam, "B")]
                    ah[fam] = score_family_logits(cc[fam]["A"], cc[fam]["B"], t1_arm[ca0:ca1], t1_arm[cb0:cb1], clg_arm[ca0:ca1], clg_arm[cb0:cb1], tok, tid_to_cpos)
                arm_hits[aname] = ah
            del base_sd_cpu

            fam_rows = {}
            for fi, fam in enumerate(gc_mod.FAMILIES_12):
                u = arm_hits["untouched"][fam]
                t_said = np.mean([arm_hits[f"TASK_s{s}"][fam]["said"] for s in (101, 102, 103)], axis=0)
                t_rest = np.mean([arm_hits[f"TASK_s{s}"][fam]["rest"] for s in (101, 102, 103)], axis=0)
                c_said = np.mean([arm_hits[f"CONTROL_s{s}"][fam]["said"] for s in (101, 102, 103)], axis=0)
                c_rest = np.mean([arm_hits[f"CONTROL_s{s}"][fam]["rest"] for s in (101, 102, 103)], axis=0)
                aim = arm_hits["AIM_s101"][fam]
                s2a = arm_hits["S2_L19_KV2_s101"][fam]

                def _contrasts(key: str, t_vec, c_vec, off: int):
                    uv = u[key]
                    tu = gc_mod.paired_boot_ci(t_vec - uv, n_boot=N_BOOT, seed=SEED_BOOT + 3000 + fi * 20 + off)
                    cu = gc_mod.paired_boot_ci(c_vec - uv, n_boot=N_BOOT, seed=SEED_BOOT + 3000 + fi * 20 + off + 1)
                    tc = gc_mod.paired_boot_ci(t_vec - c_vec, n_boot=N_BOOT, seed=SEED_BOOT + 3000 + fi * 20 + off + 2)
                    au = gc_mod.paired_boot_ci(aim[key] - uv, n_boot=N_BOOT, seed=SEED_BOOT + 3000 + fi * 20 + off + 3)
                    su = gc_mod.paired_boot_ci(s2a[key] - uv, n_boot=N_BOOT, seed=SEED_BOOT + 3000 + fi * 20 + off + 4)
                    rd = classify_repair_transfer(tu["mean"], tu["ci975"][0], tu["ci975"][1], cu["mean"], cu["ci975"][0])
                    return {
                        "untouched": round(float(uv.mean()), 5),
                        "TASK_3seed": round(float(t_vec.mean()), 5),
                        "TASK_seeds": [round(float(arm_hits[f"TASK_s{s}"][fam][key].mean()), 5) for s in (101, 102, 103)],
                        "CONTROL_3seed": round(float(c_vec.mean()), 5),
                        "AIM_s101": round(float(aim[key].mean()), 5),
                        "S2_s101": round(float(s2a[key].mean()), 5),
                        "TASK_minus_unt": tu,
                        "CONTROL_minus_unt": cu,
                        "TASK_minus_CTRL": tc,
                        "AIM_minus_unt": au,
                        "S2_minus_unt": su,
                        "reading": rd,
                    }

                fs = _contrasts("said", t_said, c_said, 0)
                fr = _contrasts("rest", t_rest, c_rest, 10)
                fam_rows[fam] = {
                    "said_full_vocab": fs,
                    "said_restricted_K": fr,
                    "form_A_B_said_unt_vs_TASK": {
                        "unt_A": round(float(u["said_a"].mean()), 4),
                        "unt_B": round(float(u["said_b"].mean()), 4),
                        "TASK_A": round(float(np.mean([arm_hits[f"TASK_s{s}"][fam]["said_a"].mean() for s in (101, 102, 103)])), 4),
                        "TASK_B": round(float(np.mean([arm_hits[f"TASK_s{s}"][fam]["said_b"].mean() for s in (101, 102, 103)])), 4),
                        "AIM_A": round(float(aim["said_a"].mean()), 4),
                        "AIM_B": round(float(aim["said_b"].mean()), 4),
                        "S2_A": round(float(s2a["said_a"].mean()), 4),
                        "S2_B": round(float(s2a["said_b"].mean()), 4),
                    },
                }
                print(
                    f"    [REPAIR {fam:21s}] FULL: unt={fs['untouched']:.3f} TASK={fs['TASK_3seed']:.3f}({fs['TASK_minus_unt']['mean']:+.3f}) "
                    f"CTRL={fs['CONTROL_3seed']:.3f}({fs['CONTROL_minus_unt']['mean']:+.3f}) AIM={fs['AIM_s101']:.3f} S2={fs['S2_s101']:.3f} [{fs['reading']}] | "
                    f"REST: unt={fr['untouched']:.3f} TASK={fr['TASK_3seed']:.3f}({fr['TASK_minus_unt']['mean']:+.3f}) [{fr['reading']}]",
                    flush=True,
                )
            item2_repaired = {"delta_provenance": delta_meta, "by_family": fam_rows}

        del model, lm, layers, norm, lm_head
        gc.collect()
        torch.cuda.empty_cache()

    # Final 09:00 PT nominations & size verdicts (full vs restricted!)
    q06_c = item1_models["qwen06b"]["confirm"]
    q06_d = item1_models["qwen06b"]["discovery"]
    q06_ranked_rest = sorted(gc_mod.FAMILIES_12, key=lambda f: q06_d[f]["gap_restricted"], reverse=True)
    q06_confirmed_both = [f for f in q06_ranked_rest if q06_c[f]["confirm_label_0900"] == "GAP_CONFIRMED"]
    q06_format_gaps = [f for f in gc_mod.FAMILIES_12 if q06_c[f]["confirm_label_0900"] == "FORMAT_GAP" or q06_d[f]["disc_label"] == "FORMAT_GAP"]

    sr_full = gc_mod.decide_size_reading(
        item1_models["qwen06b"]["mean_disc_gap_full"],
        item1_models["qwen8b"]["mean_disc_gap_full"],
        item1_models["gemma_e2b"]["mean_disc_gap_full"],
        item1_models["gemma_e4b"]["mean_disc_gap_full"],
    )
    sr_rest = gc_mod.decide_size_reading(
        item1_models["qwen06b"]["mean_disc_gap_restricted"],
        item1_models["qwen8b"]["mean_disc_gap_restricted"],
        item1_models["gemma_e2b"]["mean_disc_gap_restricted"],
        item1_models["gemma_e4b"]["mean_disc_gap_restricted"],
    )

    rep = {
        "status": "OK",
        "authority_ref": "Author Note 2026-12-06 ~09:00 PT, Items 1 (like-for-like said_restricted / FORMAT_GAP) & 2 (repaired Qwen3-0.6B deltas on census_confirm) + compute_inc bijection audit",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "base_census_report_sha256": sha256_file(base_rep_p),
        "headline_0900": {
            "qwen06b_confirmed_both_full_and_restricted": q06_confirmed_both,
            "qwen06b_format_gaps_excluded_from_repair_stack": q06_format_gaps,
            "qwen06b_disc_ranked_by_gap_restricted": q06_ranked_rest,
            "size_reading_disc_full": {
                "q06": item1_models["qwen06b"]["mean_disc_gap_full"],
                "q8": item1_models["qwen8b"]["mean_disc_gap_full"],
                "e2b": item1_models["gemma_e2b"]["mean_disc_gap_full"],
                "e4b": item1_models["gemma_e4b"]["mean_disc_gap_full"],
                "reading": sr_full,
            },
            "size_reading_disc_restricted": {
                "q06": item1_models["qwen06b"]["mean_disc_gap_restricted"],
                "q8": item1_models["qwen8b"]["mean_disc_gap_restricted"],
                "e2b": item1_models["gemma_e2b"]["mean_disc_gap_restricted"],
                "e4b": item1_models["gemma_e4b"]["mean_disc_gap_restricted"],
                "reading": sr_rest,
            },
        },
        "item1_restricted_gap_by_model": item1_models,
        "compute_inc_bijection_audit": bijection_audit,
        "item2_repaired_qwen06b_on_census_confirm": item2_repaired,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha = cu_mod.check_privacy_and_write(rep, out_p)
    print(f"\n[0900_ADDONS DONE] elapsed={rep['elapsed_sec']:.1f}s | sha={sha[:12]} | confirmed_both={q06_confirmed_both} | format_gaps={q06_format_gaps} | size_rest={sr_rest}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="GAP CENSUS ~09:00 PT additions (Items 1 & 2 + compute_inc bijection audit)")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default="")
    ap.add_argument("--base-census-report", default="")
    ap.add_argument("--delta-dir", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
