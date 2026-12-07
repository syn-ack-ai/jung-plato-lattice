#!/usr/bin/env python3
"""
Gemma-4-E2B Forward-Only Damper Checks (Single Model Load, Two Separate Reports)
================================================================================
1. DOES THE REPAIR USE THE DAMPER (~21:15 PT Item 4)
   -> exploratory_gemma4_e2b_repair_damper_report.json
   On untouched, Q_only (s101..103, primary), and Q_plus_L14K (s101..103, ref):
     (a) Attention of {L24H3, L29H1, L29H0} on newest/first[/mid] on 2a & 3a
         python_assign_nr & prose_ledger_nr; linear & exact post-softcap zero-out
         c10 on newest & first digit for each head.
     (b) Zero L29H0 alone (all_pos & t_read) vs 2 matched single-head L29 controls
         (seed=20261310, excl. {L29H0, L29H1}): d_acc on 3a & 2a python_assign_nr,
         prose_ledger_nr, compute_inc A3 & A2.
   Reading (on Python, per seed + 2-of-3 majority):
     - REPAIR_USES_THE_DAMPER  : L29H0 first > newest AND zeroing lowers 3a py_nr
                                 by >= 0.05 beyond BOTH matched controls
     - RE_AIMED_BUT_NOT_NEEDED : first > newest AND zeroing drop < 0.05 beyond both ctrls
     - DAMPER_SWITCHED_OFF     : both newest < 0.05 AND first < 0.05
     - MIXED                   : otherwise
   Prediction logged first: RE_AIMED_BUT_NOT_NEEDED.

2. McDougall et al. 2023 Parts c, d, e on Untouched Gemma-4-E2B L29H0 (~21:35 PT)
   -> exploratory_gemma4_e2b_l29h0_cde_report.json
   (c) OV 10x10 table + full-vocab (262,144) self-rank through KV-shared donor
       L14 v_proj -> L14 v_norm -> L29 o_proj slice -> L29 post_attention_layernorm
       * cum_layer_scalar(29) * final lm.norm * W_lm (real residuals >= 100/digit).
   (d) QK unembedding steering just before L29 reversing L28 lens gap via exact
       bisection through final lm.norm: (i) unfavoured candidate, (ii) absent digit,
       (iii) norm-matched random direction (seed=20261311).
   (e) Upstream chooser dose beta in {0, 0.5, 1, 1.5, 2}: scales {L24H3} alone,
       {L24H3, L19H1, L19H6} (upstream full-attn >=0.30), and {L24H3, L29H1};
       reports L29H0 linear & exact c10 and beta=0 compensation fraction.

Zero prompt text is stored in either JSON.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

SCRIPT_DIR = Path(__file__).resolve().parent
V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_damper_gemma4_e2b_cuda as dg_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

SEEDS_3 = (101, 102, 103)
SEED_CTRL_L29 = 20261310
SEED_RAND_D = 20261311
TARGET_3 = ((24, 3), (29, 1), (29, 0))
BETAS = (0.0, 0.5, 1.0, 1.5, 2.0)

OUT_RD = V4_DIR / "exploratory_gemma4_e2b_repair_damper_report.json"
OUT_CDE = V4_DIR / "exploratory_gemma4_e2b_l29h0_cde_report.json"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def pick_l29_controls(seed: int) -> tuple[int, int]:
    rng = random.Random(seed)
    # Exclude target L29H0 & positive copier L29H1 (also note L29H2..7 pool)
    pool = [h for h in range(8) if h not in (0, 1)]
    a, b = sorted(rng.sample(pool, 2))
    return a, b


def decide_repair_damper_seed(
    att_new_2a: float,
    att_fst_2a: float,
    att_new_3a: float,
    att_fst_3a: float,
    d_acc_3a_h0: float,
    d_acc_3a_ca: float,
    d_acc_3a_cb: float,
) -> dict[str, Any]:
    """Registered rule (~21:15 PT Item 4) on Python (using 3a primary, checking 2a parity too)."""
    switched_off = (att_new_3a < 0.05 and att_fst_3a < 0.05)
    aim_first = (att_fst_3a > att_new_3a) and (not switched_off)
    # "lowers 3a python_assign_nr by at least 0.05 beyond both controls"
    drop_beyond_ca = (d_acc_3a_ca - d_acc_3a_h0) >= 0.05
    drop_beyond_cb = (d_acc_3a_cb - d_acc_3a_h0) >= 0.05
    drop_abs = (-d_acc_3a_h0) >= 0.05
    zero_clause = bool(drop_beyond_ca and drop_beyond_cb and drop_abs)
    if switched_off:
        lbl = "DAMPER_SWITCHED_OFF"
    elif aim_first and zero_clause:
        lbl = "REPAIR_USES_THE_DAMPER"
    elif aim_first and not zero_clause:
        lbl = "RE_AIMED_BUT_NOT_NEEDED"
    else:
        lbl = "MIXED"
    return {
        "label": lbl,
        "prediction": "RE_AIMED_BUT_NOT_NEEDED",
        "att_3a_py_new": round(float(att_new_3a), 5),
        "att_3a_py_fst": round(float(att_fst_3a), 5),
        "att_2a_py_new": round(float(att_new_2a), 5),
        "att_2a_py_fst": round(float(att_fst_2a), 5),
        "d_3a_py_zero_L29H0": round(float(d_acc_3a_h0), 5),
        "d_3a_py_zero_ctrl_a": round(float(d_acc_3a_ca), 5),
        "d_3a_py_zero_ctrl_b": round(float(d_acc_3a_cb), 5),
        "drop_beyond_ctrl_min": round(float(min(d_acc_3a_ca, d_acc_3a_cb) - d_acc_3a_h0), 5),
        "aim_first": bool(aim_first),
        "zero_clause_ge_005": bool(zero_clause),
        "switched_off_lt_005": bool(switched_off),
    }


def majority_2of3(labels: list[str]) -> str:
    cnt = Counter(labels)
    top_l, top_n = cnt.most_common(1)[0]
    return top_l if top_n >= 2 else "MIXED"


def mode_self_test() -> None:
    t0 = time.time()
    ca, cb = pick_l29_controls(SEED_CTRL_L29)
    assert ca not in (0, 1) and cb not in (0, 1) and ca != cb
    assert decide_repair_damper_seed(0.004, 0.55, 0.001, 0.69, -0.08, 0.0, -0.01)["label"] == "REPAIR_USES_THE_DAMPER"
    assert decide_repair_damper_seed(0.004, 0.55, 0.001, 0.69, -0.01, 0.0, 0.0)["label"] == "RE_AIMED_BUT_NOT_NEEDED"
    assert decide_repair_damper_seed(0.005, 0.001, 0.002, 0.001, 0.0, 0.0, 0.0)["label"] == "DAMPER_SWITCHED_OFF"
    assert decide_repair_damper_seed(0.40, 0.20, 0.40, 0.20, 0.0, 0.0, 0.0)["label"] == "MIXED"
    assert majority_2of3(["RE_AIMED_BUT_NOT_NEEDED", "RE_AIMED_BUT_NOT_NEEDED", "MIXED"]) == "RE_AIMED_BUT_NOT_NEEDED"
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "l29_ctrls": [f"L29H{ca}", f"L29H{cb}"],
        "elapsed_sec": round(time.time() - t0, 3),
    }))


def get_linear_c10_3heads(
    lm: Any,
    layers: Any,
    norm: Any,
    W_d10_f: Any,
    id_lists: list[list[int]],
    v_new: list[int],
    v_fst: list[int],
    pad_id: int,
    ls_after: dict[int, float],
    batch_size: int = 32,
) -> dict[str, dict[str, float]]:
    """Exact sandwich-norm + layer_scalar + final-norm linear c10 for {L24H3, L29H1, L29H0}."""
    import torch

    N = len(id_lists)
    need_l = (24, 29)
    hw_b: dict[int, Any] = {}
    pa_b: dict[int, Any] = {}
    fn_b: list[Any] = []
    cur_last: Any = None
    hks = []

    for li in need_l:
        sa = layers[li].self_attn
        hd = int(sa.head_dim)
        op_w = sa.o_proj.weight
        def _mk_o(lii: int, hdd: int, ow: Any):
            def _pre(_m, args):
                z = args[0]; B = z.shape[0]
                zt = z[torch.arange(B, device=z.device), cur_last, :].view(B, 8, hdd).float()
                ws = ow.float().view(ow.shape[0], 8, hdd)
                hw_b[lii] = torch.einsum("bhd,ohd->bho", zt, ws)
            return _pre
        hks.append(sa.o_proj.register_forward_pre_hook(_mk_o(li, hd, op_w)))

        paln = layers[li].post_attention_layernorm
        peps = float(getattr(paln, "eps", getattr(paln, "variance_epsilon", 1e-6)))
        pw = paln.weight.detach().float()
        def _mk_p(lii: int, ep: float, w: Any):
            def _post(_m, args, _out):
                xp = args[0][torch.arange(args[0].shape[0], device=args[0].device), cur_last, :].float()
                ir = torch.rsqrt(xp.pow(2).mean(dim=-1, keepdim=True) + ep)
                pa_b[lii] = ir * w.view(1, -1)
            return _post
        hks.append(paln.register_forward_hook(_mk_p(li, peps, pw)))

    feps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))
    fw = norm.weight.detach().float()
    def _fn(_m, args, _out):
        xp = args[0][torch.arange(args[0].shape[0], device=args[0].device), cur_last, :].float()
        ir = torch.rsqrt(xp.pow(2).mean(dim=-1, keepdim=True) + feps)
        fn_b.append(ir * fw.view(1, -1))
    hks.append(norm.register_forward_hook(_fn))

    d10_out = {lh: np.empty((N, 10), dtype=np.float32) for lh in TARGET_3}
    order = sorted(range(N), key=lambda i: len(id_lists[i]))
    try:
        with torch.inference_mode():
            for b0 in range(0, N, batch_size):
                bidxs = order[b0 : b0 + batch_size]
                inp, am = gp_mod.make_padded_batch([id_lists[i] for i in bidxs], pad_id, W_d10_f.device)
                cur_last = torch.tensor([len(id_lists[i]) - 1 for i in bidxs], dtype=torch.long, device=W_d10_f.device)
                hw_b.clear(); pa_b.clear(); fn_b.clear()
                _ = lm(input_ids=inp, attention_mask=am, use_cache=False)
                fs = fn_b[0]
                for li, hi in TARGET_3:
                    sc = fs * pa_b[li] * ls_after[li]
                    lg = torch.matmul(hw_b[li][:, hi, :] * sc, W_d10_f.T)
                    d10_out[(li, hi)][bidxs] = lg.cpu().numpy()
    finally:
        for hk in hks: hk.remove()

    vn = np.asarray(v_new); vf = np.asarray(v_fst); ar = np.arange(N)
    res = {}
    for li, hi in TARGET_3:
        c = d10_out[(li, hi)] - d10_out[(li, hi)].mean(axis=1, keepdims=True)
        res[f"L{li}H{hi}"] = {
            "lin_c10_newest": round(float(c[ar, vn].mean()), 5),
            "lin_c10_first": round(float(c[ar, vf].mean()), 5),
        }
    return res


def solve_flip_scale_rms(h_vec: Any, u_dir: Any, w_fav: Any, w_unfav: Any, norm_w: Any, eps: float) -> float:
    """Exact 1D bisection for smallest s > 0 so ln(h + s*u) . (w_unfav - w_fav) == +gap_orig."""
    import torch
    dw = (w_unfav - w_fav) * norm_w
    def _gap(s: float) -> float:
        x = h_vec + s * u_dir
        inv_r = torch.rsqrt(x.pow(2).mean() + eps)
        return float((x * inv_r * dw).sum().item())
    g0 = _gap(0.0)  # negative when fav > unfav
    target = -g0
    if g0 >= 0.0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(25):
        if _gap(hi) >= target or hi > 1e5:
            break
        hi *= 2.0
    if _gap(hi) < target:
        return hi
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if _gap(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    script_sha = sha256_file(Path(__file__).resolve())
    hf_hub = Path(args.hf_hub)
    ckpt_dir = Path(args.ckpt_dir)
    snap = hf_hub / "models--google--gemma-4-E2B" / "snapshots" / gp_mod.GEMMA_E2B_REV
    gtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    pad_id = int(gtok.pad_token_id)
    d10_tids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]

    ca_h, cb_h = pick_l29_controls(SEED_CTRL_L29)
    print(f"[CTRLS L29] seed={SEED_CTRL_L29}: L29H{ca_h}, L29H{cb_h} (excl. L29H0, L29H1)", flush=True)

    # Datasets
    s2a = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3a = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    prior_c = {x["prompt"] for fd in (cd, cc) for fdict in fd.values() for lst in fdict.values() for x in lst}
    c2 = gc_mod.generate_census_dataset(seed=bnd_mod.SEED_CENSUS_CONF2, n_per_form=160, exclude_prompts=prior_c)

    sub_sets: dict[str, dict[str, Any]] = {}
    for snm, slist, is3 in [("2a", s2a, False), ("3a", s3a, True)]:
        for lay, tag in [("python_assign", "py_nr"), ("prose_ledger", "pr_nr")]:
            key = f"{snm}_{tag}"
            rows = [x for x in slist if x["layout"] == lay and not x["is_recent"]]
            ids = [gp_mod.encode_with_bos(gtok, x["prompt"]) for x in rows]
            pn, pf, pm, vn, vf = [], [], [], [], []
            for x in rows:
                sn = x["spans"][x["k_ans"]]
                sf = x["spans"][x["k_first"] if is3 else x["stale_stmt_idxs"][0]]
                pn.append(fb_mod.locate_single_char_tok(gtok, x["prompt"], sn["val_s"], sn["val_e"], str(x["ans_val"])))
                pf.append(fb_mod.locate_single_char_tok(gtok, x["prompt"], sf["val_s"], sf["val_e"], str(x["val_first"] if is3 else x["stale_vals"][0])))
                vn.append(int(x["ans_val"]))
                vf.append(int(x["val_first"] if is3 else x["stale_vals"][0]))
                if is3:
                    sm = x["spans"][x["k_mid"]]
                    pm.append(fb_mod.locate_single_char_tok(gtok, x["prompt"], sm["val_s"], sm["val_e"], str(x["val_mid"])))
            tpd = {"newest": pn, "first": pf}
            if is3:
                tpd["mid"] = pm
            sub_sets[key] = {"rows": rows, "ids": ids, "tpd": tpd, "vn": vn, "vf": vf, "ans_tids": [d10_tids[v] for v in vn]}

    cinc_a3_ids = [gp_mod.encode_with_bos(gtok, cw_mod.to_form_a3(x["prompt"])) for x in c2["compute_inc"]["A"]]
    cinc_a2_ids = [gp_mod.encode_with_bos(gtok, cw_mod.to_form_a2(x["prompt"])) for x in c2["compute_inc"]["A"]]
    cinc_ans = [d10_tids[int(x["ans_str"])] for x in c2["compute_inc"]["A"]]

    flat_ids: list[list[int]] = []
    flat_ans: list[int] = []
    fl_sl: dict[str, tuple[int, int]] = {}
    for key in ("3a_py_nr", "2a_py_nr", "3a_pr_nr", "2a_pr_nr"):
        i0 = len(flat_ids)
        flat_ids.extend(sub_sets[key]["ids"])
        flat_ans.extend(sub_sets[key]["ans_tids"])
        fl_sl[key] = (i0, len(flat_ids))
    for key, ids in [("cinc_A3", cinc_a3_ids), ("cinc_A2", cinc_a2_ids)]:
        i0 = len(flat_ids)
        flat_ids.extend(ids)
        flat_ans.extend(cinc_ans)
        fl_sl[key] = (i0, len(flat_ids))
    flat_ans_arr = np.asarray(flat_ans, dtype=np.int64)

    # Load Gemma-4-E2B ONCE
    model, lm, layers, norm, lm_head, softcap = gc_mod.load_base_model(snap, "gemma4")
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    W_lm = lm_head.weight.detach()
    dev = W_lm.device
    W_d10_f = W_lm.index_select(0, torch.tensor(d10_tids, dtype=torch.long, device=dev)).float()
    orig_w = gp_mod.snapshot_target_weights(lm)

    # Startup exact bf16 parity
    with torch.inference_mode():
        pi, pa = gp_mod.make_padded_batch(flat_ids[:2], pad_id, dev)
        rl = model(input_ids=pi, attention_mask=pa, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[:, -1, :]
        par_bf16 = float((gp_mod.apply_softcap(F.linear(hl, W_lm), softcap).float() - rl.float()).abs().max().item())
        assert par_bf16 < 1e-3, f"Parity fail: {par_bf16}"
    print(f"[STARTUP PARITY OK] bf16_max={par_bf16:.6f}", flush=True)

    # Cumulative layer_scalar product (Gemma-4)
    ls_after = {}
    for li in (24, 29):
        prod = 1.0
        for lj in range(li, len(layers)):
            lp = getattr(layers[lj], "layer_scalar", None)
            if lp is not None:
                prod *= float(lp.detach().float().item())
        ls_after[li] = prod

    # =========================================================================
    # REPORT 1: DOES THE REPAIR USE THE DAMPER (~21:15 PT Item 4)
    # =========================================================================
    if not args.only_cde:
        print("\n=== [PART 1] DOES THE REPAIR USE THE DAMPER (untouched + Q_only x3 + Q_plus_L14K x3) ===", flush=True)
        arms_rd: list[tuple[str, Path | None]] = [("untouched", None)]
        delta_shas: dict[str, str] = {}
        for fam in ("Q_only", "Q_plus_L14K"):
            for s in SEEDS_3:
                dp = ckpt_dir / f"delta_{fam}_s{s}.pt"
                assert dp.exists(), f"Missing {dp}"
                delta_shas[f"{fam}_s{s}"] = sha256_file(dp)
                arms_rd.append((f"{fam}_s{s}", dp))

        rd_models: dict[str, Any] = {}
        zero_targets = {
            "L29H0": [(29, 0)],
            "CTRL_a": [(29, ca_h)],
            "CTRL_b": [(29, cb_h)],
            "L24H3": [(24, 3)],
            "L29H1": [(29, 1)],
        }

        for an, dp in arms_rd:
            if dp is None:
                gp_mod.restore_target_weights(lm, orig_w)
            else:
                gp_mod.apply_gemma_delta_file(lm, orig_w, dp)
            gp_mod.set_gemma_attn_impl(model, "sdpa")

            # Base forward on flat bank
            t1_b, lg_b = dg_mod.eval_zero_group(lm, layers, W_lm, float(softcap), flat_ids, pad_id, d10_tids, [], "all_pos", 32)
            base_acc = {k: round(float((t1_b[i0:i1] == flat_ans_arr[i0:i1]).mean()), 5) for k, (i0, i1) in fl_sl.items()}

            # Attention + linear c10 on 4 cells
            attn_c = {}
            lin_c = {}
            for k in ("2a_py_nr", "3a_py_nr", "2a_pr_nr", "3a_pr_nr"):
                ss = sub_sets[k]
                attn_c[k] = gp_mod.capture_selected_heads_attn(model, ss["ids"], ss["tpd"], list(TARGET_3), pad_id, 32)
                lin_c[k] = get_linear_c10_3heads(lm, layers, norm, W_d10_f, ss["ids"], ss["vn"], ss["vf"], pad_id, ls_after, 32)

            # Exact zeroing (all_pos & t_read for L29H0 + controls; t_read also gives exact post-softcap c10 for L24H3/L29H1/L29H0!)
            z_acc: dict[str, dict[str, Any]] = {"all_pos": {}, "t_read": {}}
            z_dacc: dict[str, dict[str, Any]] = {"all_pos": {}, "t_read": {}}
            exact_c10: dict[str, dict[str, Any]] = {k: {} for k in ("2a_py_nr", "3a_py_nr", "2a_pr_nr", "3a_pr_nr")}
            for gnm, ghs in zero_targets.items():
                modes = ("all_pos", "t_read") if gnm in ("L29H0", "CTRL_a", "CTRL_b") else ("t_read",)
                for md in modes:
                    t1_z, lg_z = dg_mod.eval_zero_group(lm, layers, W_lm, float(softcap), flat_ids, pad_id, d10_tids, ghs, md, 32)
                    ac = {k: round(float((t1_z[i0:i1] == flat_ans_arr[i0:i1]).mean()), 5) for k, (i0, i1) in fl_sl.items()}
                    z_acc[md][gnm] = ac
                    z_dacc[md][gnm] = {k: round(float(ac[k] - base_acc[k]), 5) for k in ac}
                    if md == "t_read" and gnm in ("L24H3", "L29H1", "L29H0"):
                        for k in ("2a_py_nr", "3a_py_nr", "2a_pr_nr", "3a_pr_nr"):
                            i0, i1 = fl_sl[k]
                            diff = lg_b[i0:i1] - lg_z[i0:i1]
                            cc10 = diff - diff.mean(axis=1, keepdims=True)
                            vn = np.asarray(sub_sets[k]["vn"]); vf = np.asarray(sub_sets[k]["vf"]); ar = np.arange(len(vn))
                            exact_c10[k][gnm] = {
                                "exact_c10_newest": round(float(cc10[ar, vn].mean()), 5),
                                "exact_c10_first": round(float(cc10[ar, vf].mean()), 5),
                            }

            rd_models[an] = {
                "base_acc": base_acc,
                "attn": attn_c,
                "linear_c10": lin_c,
                "exact_zero_c10_tread": exact_c10,
                "zero_acc": z_acc,
                "zero_dacc": z_dacc,
            }
            print(
                f"  [{an:16s}] 3a_py={base_acc['3a_py_nr']:.4f} | "
                f"d_L29H0={z_dacc['all_pos']['L29H0']['3a_py_nr']:+.4f} "
                f"(c {z_dacc['all_pos']['CTRL_a']['3a_py_nr']:+.4f}/{z_dacc['all_pos']['CTRL_b']['3a_py_nr']:+.4f}) | "
                f"d_cIncA3={z_dacc['all_pos']['L29H0']['cinc_A3']:+.4f} "
                f"A2={z_dacc['all_pos']['L29H0']['cinc_A2']:+.4f} | "
                f"H0 3a_py att={attn_c['3a_py_nr']['L29H0']['newest']:.3f}/{attn_c['3a_py_nr']['L29H0']['first']:.3f} "
                f"lin={lin_c['3a_py_nr']['L29H0']['lin_c10_newest']:+.3f}/{lin_c['3a_py_nr']['L29H0']['lin_c10_first']:+.3f} "
                f"ex={exact_c10['3a_py_nr']['L29H0']['exact_c10_newest']:+.3f}/{exact_c10['3a_py_nr']['L29H0']['exact_c10_first']:+.3f}",
                flush=True,
            )

        rd_verdicts: dict[str, Any] = {}
        for fam in ("Q_only", "Q_plus_L14K"):
            for md in ("all_pos", "t_read"):
                ps = {}
                for s in SEEDS_3:
                    m = rd_models[f"{fam}_s{s}"]
                    ps[f"s{s}"] = decide_repair_damper_seed(
                        m["attn"]["2a_py_nr"]["L29H0"]["newest"], m["attn"]["2a_py_nr"]["L29H0"]["first"],
                        m["attn"]["3a_py_nr"]["L29H0"]["newest"], m["attn"]["3a_py_nr"]["L29H0"]["first"],
                        m["zero_dacc"][md]["L29H0"]["3a_py_nr"],
                        m["zero_dacc"][md]["CTRL_a"]["3a_py_nr"],
                        m["zero_dacc"][md]["CTRL_b"]["3a_py_nr"],
                    )
                maj = majority_2of3([ps[f"s{s}"]["label"] for s in SEEDS_3])
                rd_verdicts[f"{fam}|{md}"] = {"majority_2of3": maj, "prediction": "RE_AIMED_BUT_NOT_NEEDED", "per_seed": ps}
            print(f"  >>> VERDICT {fam:12s}: AP={rd_verdicts[f'{fam}|all_pos']['majority_2of3']} ({[rd_verdicts[f'{fam}|all_pos']['per_seed'][f's{s}']['label'] for s in SEEDS_3]})", flush=True)

        rep_rd = {
            "status": "OK",
            "experiment": "DOES_THE_REPAIR_USE_THE_DAMPER",
            "authority_ref": "Author Note 2026-12-06 ~21:15 PT Item 4.",
            "independent_lineage_note": "google/gemma-4-E2B is an independent lineage from Qwen3.",
            "fp32_readout_note": "Single-token accuracy uses exact chunked fp32 read-out (matches fp64 on 400/400 on 0.6B; bf16 matches 379, bs=32).",
            "self_repair_note": "Later heads can compensate (self-repair, McDougall et al. 2023), so zeroing effects are lower bounds.",
            "zero_text_stored": True,
            "script_sha256": script_sha,
            "ctrl_rng_seed": SEED_CTRL_L29,
            "controls_l29": {"CTRL_a": f"L29H{ca_h}", "CTRL_b": f"L29H{cb_h}"},
            "delta_sha256s": delta_shas,
            "primary_verdict": rd_verdicts["Q_only|all_pos"],
            "verdicts": rd_verdicts,
            "models": rd_models,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        Path(args.out_rd).write_text(json.dumps(rep_rd, indent=2) + "\n")
        print(f"[WROTE] {Path(args.out_rd).name} sha={sha256_file(Path(args.out_rd))}", flush=True)

    # =========================================================================
    # REPORT 2: McDougall et al. 2023 Parts c, d, e on Untouched L29H0 (~21:35 PT)
    # =========================================================================
    t_cde = time.time()
    print("\n=== [PART 2] McDougall Parts c, d, e on Untouched Gemma-4-E2B L29H0 ===", flush=True)
    gp_mod.restore_target_weights(lm, orig_w)
    gp_mod.set_gemma_attn_impl(model, "sdpa")

    # --- (c) OV 10x10 table + full-vocab self-rank (real L14 v_norm outputs from s2a, >=100 per digit!) ---
    s2a_ids = [gp_mod.encode_with_bos(gtok, x["prompt"]) for x in s2a]
    dpos_by_digit: dict[int, list[tuple[int, int]]] = {d: [] for d in range(10)}
    for i, x in enumerate(s2a):
        for sp in x["spans"]:
            ch = x["prompt"][sp["val_s"] : sp["val_e"]]
            if ch.isdigit():
                tp = fb_mod.locate_single_char_tok(gtok, x["prompt"], sp["val_s"], sp["val_e"], ch)
                dpos_by_digit[int(ch)].append((i, tp))
    # s2a samples values in range(1, 10) (0 occurrences of '0'); add 200 balanced (50/layout)
    # single-span '0'-substituted s2a look-up prompts for real digit-0 residuals at L14/L29.
    digit_0_added = 0
    if len(dpos_by_digit[0]) < 200:
        by_lay_cnt: dict[str, int] = {}
        for i, x in enumerate(s2a):
            lay = x["layout"]
            if by_lay_cnt.get(lay, 0) >= 50:
                continue
            sp = x["spans"][i % len(x["spans"])]
            p0 = x["prompt"][: sp["val_s"]] + "0" + x["prompt"][sp["val_e"] :]
            tp0 = fb_mod.locate_single_char_tok(gtok, p0, sp["val_s"], sp["val_s"] + 1, "0")
            idx_new = len(s2a_ids)
            s2a_ids.append(gp_mod.encode_with_bos(gtok, p0))
            dpos_by_digit[0].append((idx_new, tp0))
            by_lay_cnt[lay] = by_lay_cnt.get(lay, 0) + 1
            digit_0_added += 1
    for d in range(10):
        assert len(dpos_by_digit[d]) >= 100, f"Digit {d} count {len(dpos_by_digit[d])} < 100!"

    # Capture donor L14 post-v_norm vectors [512] at digit positions + mean L29 post_attn_ln & final_norm scales at t_read!
    v_vecs_by_d: dict[int, list[np.ndarray]] = {d: [] for d in range(10)}
    cur_pos_map: dict[int, list[tuple[int, int]]] = {}
    pa29_scales = []
    fn_scales = []
    cur_last_c: Any = None

    sa14 = layers[14].self_attn
    paln29 = layers[29].post_attention_layernorm
    peps29 = float(getattr(paln29, "eps", getattr(paln29, "variance_epsilon", 1e-6)))
    pw29 = paln29.weight.detach().float()
    feps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))
    fw = norm.weight.detach().float()

    def _cap_v14(_m, _a, out):
        # out: [B, L, 1, 512] after v_norm
        v = out.squeeze(2).float() if out.dim() == 4 else out.float()
        for bi, pairs in cur_pos_map.items():
            for dig, tp in pairs:
                v_vecs_by_d[dig].append(v[bi, tp].cpu().numpy())

    def _cap_pa29(_m, args, _out):
        xp = args[0][torch.arange(args[0].shape[0], device=args[0].device), cur_last_c, :].float()
        ir = torch.rsqrt(xp.pow(2).mean(dim=-1, keepdim=True) + peps29)
        pa29_scales.append((ir * pw29.view(1, -1)).mean(dim=0).cpu().numpy())

    def _cap_fn(_m, args, _out):
        xp = args[0][torch.arange(args[0].shape[0], device=args[0].device), cur_last_c, :].float()
        ir = torch.rsqrt(xp.pow(2).mean(dim=-1, keepdim=True) + feps)
        fn_scales.append((ir * fw.view(1, -1)).mean(dim=0).cpu().numpy())

    # Cap at 200 positions/digit for fast clean estimate (>= 100 required!)
    keep_by_item: dict[int, list[tuple[int, int]]] = {}
    counts_c = {}
    for d in range(10):
        sub_p = dpos_by_digit[d][:200]
        counts_c[str(d)] = len(sub_p)
        for ii, tp in sub_p:
            keep_by_item.setdefault(ii, []).append((d, tp))
    needed_items = sorted(keep_by_item.keys())

    h_v = sa14.v_norm.register_forward_hook(_cap_v14)
    h_p = paln29.register_forward_hook(_cap_pa29)
    h_f = norm.register_forward_hook(_cap_fn)
    try:
        with torch.inference_mode():
            for b0 in range(0, len(needed_items), 32):
                bidxs = needed_items[b0 : b0 + 32]
                cur_pos_map = {bi: keep_by_item[ii] for bi, ii in enumerate(bidxs)}
                inp, am = gp_mod.make_padded_batch([s2a_ids[ii] for ii in bidxs], pad_id, dev)
                cur_last_c = torch.tensor([len(s2a_ids[ii]) - 1 for ii in bidxs], dtype=torch.long, device=dev)
                _ = lm(input_ids=inp, attention_mask=am, use_cache=False)
    finally:
        h_v.remove(); h_p.remove(); h_f.remove()

    mean_tot_scale = torch.tensor(np.mean(pa29_scales, axis=0) * np.mean(fn_scales, axis=0) * ls_after[29], dtype=torch.float32, device=dev)
    op29_w = layers[29].self_attn.o_proj.weight.detach().float()  # [1536, 4096]
    V_full = int(W_lm.shape[0])

    part_c_heads = {}
    for hnm, hi in [("L29H0", 0), (f"L29H{ca_h}", ca_h), (f"L29H{cb_h}", cb_h), ("L29H1_copier_ref", 1)]:
        w_oh = op29_w[:, hi * 512 : (hi + 1) * 512]  # [1536, 512]
        mat = np.zeros((10, 10), dtype=np.float64)
        self_ranks_neg = []  # rank 1 = MOST NEGATIVE out of 262,144 vocab tokens!
        n_most_neg = 0
        with torch.inference_mode():
            for d in range(10):
                vd = torch.tensor(np.stack(v_vecs_by_d[d]), dtype=torch.float32, device=dev)  # [M, 512]
                mu_out = (vd.mean(dim=0) @ w_oh.T) * mean_tot_scale  # [1536]
                lg10 = (mu_out @ W_d10_f.T).cpu().numpy()
                c10 = lg10 - lg10.mean()
                mat[d] = c10
                if int(np.argmin(c10)) == d:
                    n_most_neg += 1
                # Full-vocab rank (1 = most negative logit!)
                tid_d = d10_tids[d]
                self_val = float((mu_out * W_lm[tid_d].float()).sum().item())
                n_lower = 0
                for v0 in range(0, V_full, 32768):
                    v1 = min(V_full, v0 + 32768)
                    zv = torch.matmul(W_lm[v0:v1].float(), mu_out)
                    n_lower += int((zv < self_val).sum().item())
                self_ranks_neg.append(n_lower + 1)
        part_c_heads[hnm] = {
            "n_rows_self_most_negative_of_10": int(n_most_neg),
            "n_rows_self_most_negative_of_9_untouched_1to9": int(sum(1 for dd in range(1, 10) if int(np.argmin(mat[dd, 1:])) + 1 == dd)),
            "c10_10x10_rounded": [[round(float(x), 4) for x in row] for row in mat],
            "diag_c10_mean": round(float(np.diag(mat).mean()), 5),
            "offdiag_c10_mean": round(float((mat.sum() - np.diag(mat).sum()) / 90.0), 5),
            "full_vocab_rank_most_neg_1_to_V": self_ranks_neg,
            "median_vocab_rank_most_neg": float(np.median(self_ranks_neg)),
        }
    c_pass = (
        part_c_heads["L29H0"]["n_rows_self_most_negative_of_10"] >= 8
        and part_c_heads[f"L29H{ca_h}"]["n_rows_self_most_negative_of_10"] <= 2
        and part_c_heads[f"L29H{cb_h}"]["n_rows_self_most_negative_of_10"] <= 2
    )
    print(f"  [Part c OV] PASS={c_pass} | L29H0={part_c_heads['L29H0']['n_rows_self_most_negative_of_10']}/10 (med_rank={part_c_heads['L29H0']['median_vocab_rank_most_neg']:.0f}/{V_full}) | ctrls={part_c_heads[f'L29H{ca_h}']['n_rows_self_most_negative_of_10']},{part_c_heads[f'L29H{cb_h}']['n_rows_self_most_negative_of_10']}/10 | L29H1_ref={part_c_heads['L29H1_copier_ref']['n_rows_self_most_negative_of_10']}/10", flush=True)

    # --- (d) QK unembedding steering just before L29 reversing L28 lens gap ---
    rng_d = np.random.default_rng(SEED_RAND_D)
    part_d = {}
    for ckey in ("2a_py_nr", "2a_pr_nr"):
        ss = sub_sets[ckey]
        rows, ids, tpd, vn, vf = ss["rows"], ss["ids"], ss["tpd"], ss["vn"], ss["vf"]
        N = len(ids)
        # Capture pre-L29 residual at t_read
        h28_all = np.empty((N, 1536), dtype=np.float32)
        cur_bi: list[int] = []; cur_l_d: Any = None
        def _cap28(_m, args):
            x = args[0]
            h28_all[cur_bi] = x[torch.arange(x.shape[0], device=x.device), cur_l_d, :].float().cpu().numpy()
        hk28 = layers[29].register_forward_pre_hook(_cap28)
        with torch.inference_mode():
            for b0 in range(0, N, 32):
                cur_bi = list(range(b0, min(N, b0 + 32)))
                inp, am = gp_mod.make_padded_batch([ids[i] for i in cur_bi], pad_id, dev)
                cur_l_d = torch.tensor([len(ids[i]) - 1 for i in cur_bi], dtype=torch.long, device=dev)
                _ = lm(input_ids=inp, attention_mask=am, use_cache=False)
        hk28.remove()

        # Compute per-item L28 favored/unfavored & absent digit & exact bisection scale s
        fav_v, unf_v, abs_v, scales = [], [], [], []
        fav_p, unf_p = [], []
        with torch.inference_mode():
            for i in range(N):
                hv = torch.tensor(h28_all[i], dtype=torch.float32, device=dev)
                ir = torch.rsqrt(hv.pow(2).mean() + feps)
                lg10 = (hv * ir * fw) @ W_d10_f.T
                d_n, d_f = vn[i], vf[i]
                if float(lg10[d_n].item()) >= float(lg10[d_f].item()):
                    fv, uv = d_n, d_f
                    fp, up = tpd["newest"][i], tpd["first"][i]
                else:
                    fv, uv = d_f, d_n
                    fp, up = tpd["first"][i], tpd["newest"][i]
                present = set(int(z) for z in rows[i]["all_vals"])
                ab_pool = [dd for dd in range(10) if dd not in present]
                av = int(ab_pool[i % len(ab_pool)])
                u_unf = W_d10_f[uv] / W_d10_f[uv].norm()
                s_val = solve_flip_scale_rms(hv, u_unf, W_d10_f[fv], W_d10_f[uv], fw, feps)
                fav_v.append(fv); unf_v.append(uv); abs_v.append(av); scales.append(s_val)
                fav_p.append(fp); unf_p.append(up)

        rand_dirs = rng_d.standard_normal((N, 1536)).astype(np.float32)
        rand_dirs /= np.linalg.norm(rand_dirs, axis=1, keepdims=True)

        cond_res = {}
        for cond in ("base", "i_unfav", "ii_absent", "iii_rand"):
            delta_mat = torch.zeros((N, 1536), dtype=torch.float32, device=dev)
            if cond == "i_unfav":
                for i in range(N):
                    u = W_d10_f[unf_v[i]] / W_d10_f[unf_v[i]].norm()
                    delta_mat[i] = scales[i] * u
            elif cond == "ii_absent":
                for i in range(N):
                    u = W_d10_f[abs_v[i]] / W_d10_f[abs_v[i]].norm()
                    delta_mat[i] = scales[i] * u
            elif cond == "iii_rand":
                rd_t = torch.tensor(rand_dirs, dtype=torch.float32, device=dev)
                sc_t = torch.tensor(scales, dtype=torch.float32, device=dev).unsqueeze(1)
                delta_mat = sc_t * rd_t

            # Eager L29 attention + linear c10 on fav & unf with steering hook at layers[29] pre-hook
            prev = gp_mod.set_gemma_attn_impl(model, "eager")
            af = np.empty(N, dtype=np.float32); au = np.empty(N, dtype=np.float32)
            c10_f = np.empty(N, dtype=np.float32); c10_u = np.empty(N, dtype=np.float32)
            hw29_l, pa29_l, fn_l = [], [], []
            def _steer(_m, args):
                if cond == "base": return args
                x = args[0].clone()
                bar = torch.arange(x.shape[0], device=x.device)
                idx_t = torch.tensor(cur_bi, dtype=torch.long, device=x.device)
                x[bar, cur_l_d, :] = (x[bar, cur_l_d, :].float() + delta_mat[idx_t]).to(x.dtype)
                return (x,) + args[1:]
            def _att29(_m, _a, ret):
                aw = ret[1]; B = aw.shape[0]; bar = torch.arange(B, device=aw.device)
                pr = aw[bar, 0, cur_l_d, :].float()  # L29H0
                af[cur_bi] = pr[bar, torch.tensor([fav_p[i] for i in cur_bi], device=aw.device)].cpu().numpy()
                au[cur_bi] = pr[bar, torch.tensor([unf_p[i] for i in cur_bi], device=aw.device)].cpu().numpy()
            def _o29(_m, args):
                z = args[0]; B = z.shape[0]
                zt = z[torch.arange(B, device=z.device), cur_l_d, 0:512].float()
                hw29_l.append(zt @ op29_w[:, 0:512].T)
            def _p29(_m, args, _out):
                xp = args[0][torch.arange(args[0].shape[0], device=args[0].device), cur_l_d, :].float()
                pa29_l.append(torch.rsqrt(xp.pow(2).mean(dim=-1, keepdim=True) + peps29) * pw29.view(1, -1))
            def _fn29(_m, args, _out):
                xp = args[0][torch.arange(args[0].shape[0], device=args[0].device), cur_l_d, :].float()
                fn_l.append(torch.rsqrt(xp.pow(2).mean(dim=-1, keepdim=True) + feps) * fw.view(1, -1))

            hks_d = [
                layers[29].register_forward_pre_hook(_steer),
                layers[29].self_attn.register_forward_hook(_att29),
                layers[29].self_attn.o_proj.register_forward_pre_hook(_o29),
                paln29.register_forward_hook(_p29),
                norm.register_forward_hook(_fn29),
            ]
            try:
                with torch.inference_mode():
                    for b0 in range(0, N, 32):
                        cur_bi = list(range(b0, min(N, b0 + 32)))
                        inp, am = gp_mod.make_padded_batch([ids[i] for i in cur_bi], pad_id, dev)
                        cur_l_d = torch.tensor([len(ids[i]) - 1 for i in cur_bi], dtype=torch.long, device=dev)
                        hw29_l.clear(); pa29_l.clear(); fn_l.clear()
                        _ = lm(input_ids=inp, attention_mask=am, use_cache=False)
                        lg10 = (hw29_l[0] * pa29_l[0] * fn_l[0] * ls_after[29]) @ W_d10_f.T
                        cc = (lg10 - lg10.mean(dim=-1, keepdim=True)).cpu().numpy()
                        for bi, ii in enumerate(cur_bi):
                            c10_f[ii] = cc[bi, fav_v[ii]]; c10_u[ii] = cc[bi, unf_v[ii]]
            finally:
                for hk in hks_d: hk.remove()
                gp_mod.set_gemma_attn_impl(model, prev[2] or "sdpa")
            cond_res[cond] = {
                "att_orig_fav": round(float(af.mean()), 5),
                "att_orig_unfav": round(float(au.mean()), 5),
                "c10_orig_fav": round(float(c10_f.mean()), 5),
                "c10_orig_unfav": round(float(c10_u.mean()), 5),
            }
        b_u = cond_res["base"]["att_orig_unfav"]
        du_i = cond_res["i_unfav"]["att_orig_unfav"] - b_u
        du_ii = abs(cond_res["ii_absent"]["att_orig_unfav"] - b_u)
        du_iii = abs(cond_res["iii_rand"]["att_orig_unfav"] - b_u)
        df_ii = abs(cond_res["ii_absent"]["att_orig_fav"] - cond_res["base"]["att_orig_fav"])
        df_iii = abs(cond_res["iii_rand"]["att_orig_fav"] - cond_res["base"]["att_orig_fav"])
        push_moved = cond_res["i_unfav"]["c10_orig_unfav"] < cond_res["i_unfav"]["c10_orig_fav"]
        d_ok = bool(du_i >= 0.15 and push_moved and max(du_ii, df_ii) < 0.05 and max(du_iii, df_iii) < 0.05)
        part_d[ckey] = {
            "pass": d_ok,
            "mean_scale_s": round(float(np.mean(scales)), 4),
            "mean_ratio_s_to_hnorm": round(float(np.mean(np.array(scales) / np.linalg.norm(h28_all, axis=1))), 4),
            "d_att_unfav_i": round(du_i, 5),
            "max_d_att_ii_absent": round(max(du_ii, df_ii), 5),
            "max_d_att_iii_rand": round(max(du_iii, df_iii), 5),
            "larger_neg_push_moved_to_unfav": bool(push_moved),
            "conds": cond_res,
        }
        print(f"  [Part d QK {ckey}] PASS={d_ok} | d_unfav={du_i:+.4f} push_moved={push_moved} | ii={max(du_ii,df_ii):.4f} iii={max(du_iii,df_iii):.4f} (s/||h||={part_d[ckey]['mean_ratio_s_to_hnorm']:.3f})", flush=True)

    # --- (e) Upstream chooser dose beta in {0, 0.5, 1, 1.5, 2} ---
    part_e = {}
    dose_sets = {
        "L24H3_only": [(24, 3)],
        "upstream_L19_L24_3h": [(19, 1), (19, 6), (24, 3)],
        "L24H3_and_L29H1": [(24, 3), (29, 1)],
    }
    for dnm, dheads in dose_sets.items():
        part_e[dnm] = {}
        for ckey in ("2a_pr_nr", "2a_py_nr"):
            ss = sub_sets[ckey]
            ids, vn, vf = ss["ids"], ss["vn"], ss["vf"]
            N = len(ids)
            # Target digit = newest on prose (1.000 att), first on Python (0.744 att)
            att_d = np.asarray(vn if "pr" in ckey else vf)
            by_beta = {}
            by_l_s: dict[int, list[int]] = {}
            for li, hi in dheads:
                by_l_s.setdefault(li, []).append(hi)
            for beta in BETAS:
                cur_l_e: Any = None
                c10_h0 = np.empty(N, dtype=np.float32)
                tot_lg_att = np.empty(N, dtype=np.float32)
                hw29_l, pa29_l, fn_l = [], [], []
                hks_e = []
                for li, hs in by_l_s.items():
                    hd = int(layers[li].self_attn.head_dim)
                    def _mk_sc(hlist: list[int], hdd: int, bt: float):
                        def _pre(_m, args):
                            if bt == 1.0: return args
                            z = args[0].clone()
                            bar = torch.arange(z.shape[0], device=z.device)
                            for hh in hlist:
                                z[bar, cur_l_e, hh * hdd : (hh + 1) * hdd] *= bt
                            return (z,) + args[1:]
                        return _pre
                    hks_e.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_sc(hs, hd, beta)))
                def _o29e(_m, args):
                    z = args[0]; B = z.shape[0]
                    hw29_l.append(z[torch.arange(B, device=z.device), cur_l_e, 0:512].float() @ op29_w[:, 0:512].T)
                def _p29e(_m, args, _out):
                    xp = args[0][torch.arange(args[0].shape[0], device=args[0].device), cur_l_e, :].float()
                    pa29_l.append(torch.rsqrt(xp.pow(2).mean(dim=-1, keepdim=True) + peps29) * pw29.view(1, -1))
                def _fne(_m, args, _out):
                    xp = args[0][torch.arange(args[0].shape[0], device=args[0].device), cur_l_e, :].float()
                    fn_l.append(torch.rsqrt(xp.pow(2).mean(dim=-1, keepdim=True) + feps) * fw.view(1, -1))
                hks_e.extend([
                    layers[29].self_attn.o_proj.register_forward_pre_hook(_o29e),
                    paln29.register_forward_hook(_p29e),
                    norm.register_forward_hook(_fne),
                ])
                try:
                    with torch.inference_mode():
                        for b0 in range(0, N, 32):
                            bidxs = list(range(b0, min(N, b0 + 32)))
                            inp, am = gp_mod.make_padded_batch([ids[i] for i in bidxs], pad_id, dev)
                            cur_l_e = torch.tensor([len(ids[i]) - 1 for i in bidxs], dtype=torch.long, device=dev)
                            hw29_l.clear(); pa29_l.clear(); fn_l.clear()
                            hout = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[torch.arange(len(bidxs), device=dev), cur_l_e, :].float()
                            lg_tot = hout @ W_d10_f.T
                            ct = (lg_tot - lg_tot.mean(dim=-1, keepdim=True)).cpu().numpy()
                            lg_h = (hw29_l[0] * pa29_l[0] * fn_l[0] * ls_after[29]) @ W_d10_f.T
                            ch = (lg_h - lg_h.mean(dim=-1, keepdim=True)).cpu().numpy()
                            for bi, ii in enumerate(bidxs):
                                c10_h0[ii] = ch[bi, att_d[ii]]
                                tot_lg_att[ii] = ct[bi, att_d[ii]]
                finally:
                    for hk in hks_e: hk.remove()
                by_beta[str(beta)] = {
                    "L29H0_c10_att": round(float(c10_h0.mean()), 5),
                    "total_presoftcap_c10_att": round(float(tot_lg_att.mean()), 5),
                }
            vals = [by_beta[str(b)]["L29H0_c10_att"] for b in BETAS]
            # Monotone more negative as beta increases: vals[0] >= vals[1] >= ... >= vals[4]
            mono = all(vals[i] >= vals[i + 1] - 1e-6 for i in range(len(vals) - 1))
            b0_v, b1_v = by_beta["0.0"]["L29H0_c10_att"], by_beta["1.0"]["L29H0_c10_att"]
            lt_third = bool(b1_v < 0.0 and (b0_v > b1_v / 3.0))  # magnitude under 1/3 of beta=1 (or flipped positive)
            # Compensation fraction: -(b1_v - b0_v) / lost_logit_if_no_h0
            d_h0 = b0_v - b1_v  # positive if damper relaxed!
            d_tot = by_beta["0.0"]["total_presoftcap_c10_att"] - by_beta["1.0"]["total_presoftcap_c10_att"]
            lost_no_h0 = -(d_tot - d_h0)
            comp_frac = d_h0 / lost_no_h0 if abs(lost_no_h0) > 1e-6 else 0.0
            part_e[dnm][ckey] = {
                "pass": bool(mono and lt_third),
                "monotone_more_neg": bool(mono),
                "beta0_under_third_of_beta1": bool(lt_third),
                "ratio_b0_to_b1": round(b0_v / b1_v, 4) if abs(b1_v) > 1e-9 else None,
                "compensation_frac_at_b0": round(float(comp_frac), 4),
                "by_beta": by_beta,
            }
        print(f"  [Part e dose {dnm:20s}] pr: vals={[part_e[dnm]['2a_pr_nr']['by_beta'][str(b)]['L29H0_c10_att'] for b in BETAS]} pass={part_e[dnm]['2a_pr_nr']['pass']} comp={part_e[dnm]['2a_pr_nr']['compensation_frac_at_b0']:.3f}", flush=True)

    rep_cde = {
        "status": "OK",
        "experiment": "GEMMA4_E2B_L29H0_MCDOUGALL_CDE",
        "authority_ref": "Author Note 2026-12-06 ~21:35 PT closing request (McDougall et al. 2023 parts c, d, e on Gemma-4-E2B L29H0).",
        "independent_lineage_note": "google/gemma-4-E2B is an independent model lineage from Qwen3.",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "controls_l29": {"CTRL_a": f"L29H{ca_h}", "CTRL_b": f"L29H{cb_h}"},
        "part_c_ov_10x10": {"pass": bool(c_pass), "digit_0_substituted_s2a_count": int(digit_0_added), "digit_0_note": "s2a uses digits 1..9; digit 0 uses 200 balanced (50/layout) single-span 0-substituted s2a lookup prompts; 9x9 untouched 1..9 count co-reported.", "counts_per_digit": counts_c, "vocab_size": V_full, "heads": part_c_heads},
        "part_d_qk_unembed_steer": part_d,
        "part_e_chooser_dose": part_e,
        "elapsed_sec": round(time.time() - t_cde, 2),
    }
    Path(args.out_cde).write_text(json.dumps(rep_cde, indent=2) + "\n")
    print(f"[WROTE] {Path(args.out_cde).name} sha={sha256_file(Path(args.out_cde))}", flush=True)

    del model, lm, layers, norm, lm_head, W_lm, W_d10_f
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub", type=str, default=str(gp_mod.default_hf_hub()))
    ap.add_argument("--ckpt-dir", type=str, default=str(gp_mod.default_ckpt_dir()))
    ap.add_argument("--out-rd", type=str, default=str(OUT_RD))
    ap.add_argument("--out-cde", type=str, default=str(OUT_CDE))
    ap.add_argument("--only-cde", action="store_true", help="Skip Part 1 (already committed) and run Part 2 only.")
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
