#!/usr/bin/env python3
"""
Exploratory Phase G1(f) — THE WEAK CELLS, BEFORE ANY TRAINING (`google/gemma-4-E2B-it`).

Authority:
  AUTHOR'S NOTE (2026-12-07 ~09:35 PT) (paper agent), Phase G1(f) (forward-only).
  Primary prompt form (chat template + prefilled Answer stem, enable_thinking=False).
  Zero training, zero paper/ edits, zero raw prompt/reply text stored.

Cells (`n = 160` each, `primary` prompt form):
  1. s3a:kv_log_not_recent (right = ans_val; wrong = stale asked-name first & mid; also rec_val)
  2. scope_V1:py_nocmt     (right = outer; wrong = inner)
  3. scope_V2:py_nocmt     (right = outer; wrong = inner)

Sub-parts:
  (i)  Held vs said (same 10-digit linear read-outs as G1(c): within-wording 4-fold CV +
       shuffled-label control, same-wording transfer [s3a->lk3_fresh for kv_log; fresh
       disjoint scope_V1/V2 split SEED=20261331], cross-wording prose->cell, and logit-lens
       across L0..L34). For each cell & read-out, reports whether held >= said + 0.15.
       GPU model is UNLOADED strictly BEFORE CPU sklearn probes (standing power rule b).
  (ii) Spotlight 6 heads (L29H1, L27H7, L29H5, L21H6, L24H3, L29H0):
       - Eager attention at answer_pos on right candidate, wrong candidate(s), other.
       - Exact linearized direct logit push at answer_pos (accounting for Gemma-4's
         post_attention_layernorm, cumulative layer_scalar product L_i..L_34, and final
         RMSNorm w/ norm_add_one=False): centered c10 push, raw pre-softcap push, and
         post-softcap Jacobian push on right, wrong, and margin (right - wrong).
  (iii) Full 280-head eager attention screen on scope_V1:py_nocmt & scope_V2:py_nocmt
        (plus s3a:kv_log_not_recent). Lists SCOPE_TOP5 (pooled V1+V2 mean by `either =
        attn(right) + attn(wrong)` as primary definition, plus V1-only and V2-only top-5).
        Checks overlap with CHAT_OWN = {L29H1, L27H7, L29H5} to decide whether Step 2 adds
        SCOPE_HEADS (<2 overlap -> triggered).
  (iv) Single-head zero-out (o_proj input slice zeroed at ALL positions / answer_pos;
       per-layer head_dim-aware: 256 sliding, 512 full; lower bounds due to self-repair!)
       for every head in (SCOPE_TOP5_union | SPOTLIGHT_6) on all 3 cells.

Referee prediction (~09:35 PT, logged before running):
  Held is well above said on both scope cells, less so on key-value.
  At least two CHAT_OWN heads are in SCOPE_TOP5.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as sr1_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID
FULL_ATTN_LAYERS = {4, 9, 14, 19, 24, 29, 34}

# Fresh disjoint seeds from registry (last used: 20261329 in cancelled 0d73f71)
SEED_G1F_PROBE = 20261330
SEED_G1F_SCOPE_XFER = 20261331

CHAT_OWN_3: tuple[tuple[int, int], ...] = ((29, 1), (27, 7), (29, 5))
SPOTLIGHT_6: tuple[tuple[int, int], ...] = (
    (29, 1),
    (27, 7),
    (29, 5),
    (21, 6),
    (24, 3),
    (29, 0),
)
CELL_ORDER: tuple[str, ...] = (
    "s3a:kv_log_not_recent",
    "scope_V1:py_nocmt",
    "scope_V2:py_nocmt",
)
EXPECTED_PRIMARY_SPEC_SHA = g2s1_mod.EXPECTED_SPEC_HASHES["primary"]

REFEREE_PRED = (
    "Held is well above said on both scope cells, less so on key-value. "
    "At least two CHAT_OWN heads are in SCOPE_TOP5."
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def head_str(lh: tuple[int, int]) -> str:
    return f"L{lh[0]}H{lh[1]}"


def topk_heads_from_matrices(
    either: np.ndarray,
    right: np.ndarray,
    wrong: np.ndarray,
    wrong_mid: np.ndarray | None = None,
    k: int = 20,
) -> list[dict[str, Any]]:
    rows = []
    n_l, n_h = either.shape
    for li in range(n_l):
        for hi in range(n_h):
            r = {
                "head": f"L{li}H{hi}",
                "layer": li,
                "h": hi,
                "is_full_attn": li in FULL_ATTN_LAYERS,
                "either": round(float(either[li, hi]), 5),
                "right": round(float(right[li, hi]), 5),
                "wrong": round(float(wrong[li, hi]), 5),
                "other": round(float(max(0.0, 1.0 - either[li, hi])), 5),
            }
            if wrong_mid is not None:
                r["wrong_mid"] = round(float(wrong_mid[li, hi]), 5)
            rows.append(r)
    rows.sort(key=lambda z: (-z["either"], z["layer"], z["h"]))
    for rank_i, row in enumerate(rows[:k], 1):
        row["rank"] = rank_i
    return rows[:k]


def compute_exact_rank(either: np.ndarray, li: int, hi: int) -> int:
    flat = [(-float(either[l, h]), l, h) for l in range(either.shape[0]) for h in range(either.shape[1])]
    flat.sort()
    for idx, (_, l, h) in enumerate(flat, 1):
        if l == li and h == hi:
            return idx
    raise RuntimeError(f"Missing head L{li}H{hi}")


def locate_in_primary(gtok: Any, raw_prompt: str, char_s: int, char_e: int, expected_tid: int) -> int:
    """Locate character span [char_s, char_e) of raw_prompt inside render_primary_text(gtok, raw_prompt)."""
    full_txt = g1_mod.render_primary_text(gtok, raw_prompt)
    raw_stripped = raw_prompt.rstrip()
    base_off = full_txt.find(raw_stripped)
    assert base_off >= 0, "Could not find raw prompt body inside primary rendered text!"
    assert full_txt[base_off + char_s : base_off + char_e] == raw_prompt[char_s:char_e]
    return g1_mod.locate_char_span_token(
        gtok, full_txt, base_off + char_s, base_off + char_e, expected_tid, prepend_bos=False
    )


def compute_direct_push_exact_gemma(
    lm: Any,
    layers: Any,
    norm: Any,
    W_d10: Any,
    softcap: float | None,
    id_lists: list[list[int]],
    ans_d: list[int],
    wrong_d: list[int],
    mid_d: list[int] | None,
    rec_d: list[int] | None,
    heads: list[tuple[int, int]],
    device: Any,
    batch_size: int = 16,
) -> tuple[dict[str, dict[str, float]], float]:
    """
    Exact linearized direct logit push at answer_pos for Gemma-4:
      u_h = z_h @ W_o[:, h*hd:(h+1)*hd].T   (where sum_h u_h == o_proj(z) == attn_out)
      delta_resid_h = u_h * inv_rms(attn_out) * w_post_attn_norm[li]
      delta_final_h = delta_resid_h * prod_{j=li}^{34} layer_scalar[j]
      h_norm_h = delta_final_h * inv_rms(h_34) * w_final_norm
      push_raw_h = h_norm_h @ W_d10.T   (fp32, pre-softcap)
      push_c10_h = push_raw_h - mean(push_raw_h, dim=-1, keepdim=True)
      push_cap_h = push_raw_h * (1 - tanh(z_final_d10 / softcap)^2)
    Also returns max linearity verification error ||sum_h delta_resid_h - pa_norm(attn_out)|| / ||pa_norm(attn_out)||.
    """
    import torch

    n_layers = len(layers)
    n = len(id_lists)
    # Cumulative layer_scalar product from li through n_layers-1
    l_scalars = [float(layers[j].layer_scalar.detach().float().item()) for j in range(n_layers)]
    cum_s = [1.0] * n_layers
    acc_s = 1.0
    for j in range(n_layers - 1, -1, -1):
        acc_s *= l_scalars[j]
        cum_s[j] = acc_s

    target_layers = sorted({li for li, _ in heads})
    by_layer: dict[int, list[int]] = {}
    for li, hi in heads:
        by_layer.setdefault(li, []).append(hi)

    w_fn = norm.weight.detach().float().to(device)
    eps_fn = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))
    W10 = W_d10.detach().float().to(device)  # [10, D]

    accum: dict[str, dict[str, float]] = {}
    for li, hi in heads:
        accum[f"L{li}H{hi}"] = {
            "raw_right": 0.0, "raw_wrong": 0.0, "raw_margin": 0.0,
            "c10_right": 0.0, "c10_wrong": 0.0, "c10_margin": 0.0,
            "cap_right": 0.0, "cap_wrong": 0.0, "cap_margin": 0.0,
            "raw_mid": 0.0, "c10_mid": 0.0,
            "raw_rec": 0.0, "c10_rec": 0.0,
            "resid_l2": 0.0,
        }

    cap_buf: dict[str, Any] = {}
    cur_last: Any = None
    hooks = []
    for li in target_layers:
        def _mk_o(layer_i: int):
            def _hk(_mod: Any, args: tuple[Any, ...], out: Any) -> None:
                bi = torch.arange(out.shape[0], device=out.device)
                cap_buf[f"z_{layer_i}"] = args[0][bi, cur_last, :].detach().float()
                cap_buf[f"a_{layer_i}"] = out[bi, cur_last, :].detach().float()
            return _hk
        def _mk_pa(layer_i: int):
            def _hk(_mod: Any, _args: tuple[Any, ...], out: Any) -> None:
                bi = torch.arange(out.shape[0], device=out.device)
                cap_buf[f"pa_{layer_i}"] = out[bi, cur_last, :].detach().float()
            return _hk
        hooks.append(layers[li].self_attn.o_proj.register_forward_hook(_mk_o(li)))
        hooks.append(layers[li].post_attention_layernorm.register_forward_hook(_mk_pa(li)))

    def _hk_last(_mod: Any, _args: tuple[Any, ...], out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        bi = torch.arange(h.shape[0], device=h.device)
        cap_buf["h_34"] = h[bi, cur_last, :].detach().float()

    hooks.append(layers[n_layers - 1].register_forward_hook(_hk_last))
    max_rel_lin_err = 0.0

    try:
        with torch.inference_mode():
            for b0 in range(0, n, batch_size):
                b1 = min(n, b0 + batch_size)
                sub = id_lists[b0:b1]
                mb = len(sub)
                inp, att = gp_mod.make_padded_batch(sub, PAD_ID, device)
                cur_last = torch.tensor([len(s) - 1 for s in sub], dtype=torch.long, device=device)
                cap_buf.clear()
                lm(input_ids=inp, attention_mask=att, use_cache=False)

                h34 = cap_buf["h_34"]  # [B, D]
                inv_r_fn = torch.rsqrt((h34 * h34).mean(dim=-1, keepdim=True) + eps_fn)
                h_fn_full = h34 * inv_r_fn * w_fn.unsqueeze(0)
                z_full_10 = h_fn_full @ W10.T  # [B, 10]
                if softcap is not None:
                    th = torch.tanh(z_full_10 / float(softcap))
                    jac_cap = 1.0 - th * th
                else:
                    jac_cap = torch.ones_like(z_full_10)

                bi = torch.arange(mb, device=device)
                ia = torch.tensor(ans_d[b0:b1], dtype=torch.long, device=device)
                iw = torch.tensor(wrong_d[b0:b1], dtype=torch.long, device=device)
                im = torch.tensor(mid_d[b0:b1], dtype=torch.long, device=device) if mid_d is not None else None
                ir = torch.tensor(rec_d[b0:b1], dtype=torch.long, device=device) if rec_d is not None else None

                for li in target_layers:
                    sa = layers[li].self_attn
                    hd = int(sa.head_dim)
                    Wo = sa.o_proj.weight.detach().float()  # [D, 8*hd]
                    pan = layers[li].post_attention_layernorm
                    w_pa = pan.weight.detach().float()
                    eps_pa = float(getattr(pan, "eps", getattr(pan, "variance_epsilon", 1e-6)))
                    z_cat = cap_buf[f"z_{li}"]  # [B, 8*hd]
                    a_out = cap_buf[f"a_{li}"]  # [B, D]
                    inv_r_pa = torch.rsqrt((a_out * a_out).mean(dim=-1, keepdim=True) + eps_pa)

                    # Verify exact linearity on first batch
                    if b0 == 0:
                        pa_obs = cap_buf[f"pa_{li}"]
                        pa_rec = (z_cat @ Wo.T) * inv_r_pa * w_pa.unsqueeze(0)
                        rel_e = float(((pa_rec - pa_obs).norm() / (pa_obs.norm() + 1e-9)).item())
                        max_rel_lin_err = max(max_rel_lin_err, rel_e)

                    for hi in by_layer[li]:
                        zh = z_cat[:, hi * hd : (hi + 1) * hd]
                        woh = Wo[:, hi * hd : (hi + 1) * hd]
                        uh = zh @ woh.T
                        d_res = uh * inv_r_pa * w_pa.unsqueeze(0) * cum_s[li]
                        h_nh = d_res * inv_r_fn * w_fn.unsqueeze(0)
                        pr = h_nh @ W10.T  # [B, 10]
                        pc = pr - pr.mean(dim=-1, keepdim=True)
                        pk = pr * jac_cap
                        rec = accum[f"L{li}H{hi}"]
                        rec["raw_right"] += float(pr[bi, ia].sum().item())
                        rec["raw_wrong"] += float(pr[bi, iw].sum().item())
                        rec["raw_margin"] += float((pr[bi, ia] - pr[bi, iw]).sum().item())
                        rec["c10_right"] += float(pc[bi, ia].sum().item())
                        rec["c10_wrong"] += float(pc[bi, iw].sum().item())
                        rec["c10_margin"] += float((pc[bi, ia] - pc[bi, iw]).sum().item())
                        rec["cap_right"] += float(pk[bi, ia].sum().item())
                        rec["cap_wrong"] += float(pk[bi, iw].sum().item())
                        rec["cap_margin"] += float((pk[bi, ia] - pk[bi, iw]).sum().item())
                        rec["resid_l2"] += float(d_res.norm(dim=-1).sum().item())
                        if im is not None:
                            rec["raw_mid"] += float(pr[bi, im].sum().item())
                            rec["c10_mid"] += float(pc[bi, im].sum().item())
                        if ir is not None:
                            rec["raw_rec"] += float(pr[bi, ir].sum().item())
                            rec["c10_rec"] += float(pc[bi, ir].sum().item())
                del inp, att
    finally:
        for hk in hooks:
            hk.remove()

    assert max_rel_lin_err < 0.025, f"post_attention_layernorm linearity check failed: {max_rel_lin_err}"
    out_d: dict[str, dict[str, float]] = {}
    for hk_nm, rec in accum.items():
        d_out = {k: round(v / n, 5) for k, v in rec.items() if (mid_d is not None or "mid" not in k) and (rec_d is not None or "rec" not in k)}
        li_int = int(hk_nm.split("H")[0][1:])
        d_out["cum_layer_scalar"] = round(cum_s[li_int], 5)
        out_d[hk_nm] = d_out
    return out_d, round(max_rel_lin_err, 6)


def eval_single_head_zeroout_any_hd(
    lm: Any,
    W_lm: Any,
    softcap: float | None,
    id_lists: list[list[int]],
    ans_tids: np.ndarray,
    wrong_tids: np.ndarray,
    mid_tids: np.ndarray | None,
    d10_tids: list[int],
    heads: list[tuple[int, int]],
    batch_size: int = 32,
) -> dict[str, Any]:
    """Mixed head_dim (256 sliding / 512 full) single-head o_proj input zero-out (all positions, matching G1(d))."""
    import torch

    tid_to_i = {t: i for i, t in enumerate(d10_tids)}
    ai = np.asarray([tid_to_i[int(t)] for t in ans_tids], dtype=np.int64)
    wi = np.asarray([tid_to_i[int(t)] for t in wrong_tids], dtype=np.int64)
    ar = np.arange(len(id_lists))

    def _score(target: tuple[int, int] | None) -> dict[str, float]:
        hk = None
        if target is not None:
            li, hh = target
            hd = int(lm.layers[li].self_attn.head_dim)
            def _pre(_mod: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
                z = args[0].clone()
                z[:, :, hh * hd : (hh + 1) * hd] = 0
                return (z,) + args[1:]
            hk = lm.layers[li].self_attn.o_proj.register_forward_pre_hook(_pre)
        try:
            t1, clg = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, id_lists, PAD_ID, d10_tids, batch_size=batch_size)
        finally:
            if hk is not None:
                hk.remove()
        sr = float((t1 == ans_tids).mean())
        sw = float((t1 == wrong_tids).mean())
        sm = float((t1 == mid_tids).mean()) if mid_tids is not None else 0.0
        sw_any = sw + sm
        so = float(max(0.0, 1.0 - sr - sw_any))
        lr = float(clg[ar, ai].mean())
        lw = float(clg[ar, wi].mean())
        res = {"acc": sr, "said_wrong": sw, "said_other": so, "margin": lr - lw, "lg_right": lr, "lg_wrong": lw}
        if mid_tids is not None:
            res["said_mid"] = sm
            res["said_wrong_stale_any"] = sw_any
        return res

    base = _score(None)
    per_h: dict[str, Any] = {}
    for li, hh in heads:
        r = _score((li, hh))
        entry = {
            **{k: round(v, 5) for k, v in r.items()},
            "d_acc": round(r["acc"] - base["acc"], 5),
            "d_said_wrong": round(r["said_wrong"] - base["said_wrong"], 5),
            "d_margin": round(r["margin"] - base["margin"], 5),
            "d_lg_right": round(r["lg_right"] - base["lg_right"], 5),
            "d_lg_wrong": round(r["lg_wrong"] - base["lg_wrong"], 5),
            "is_full_attn": li in FULL_ATTN_LAYERS,
        }
        if mid_tids is not None:
            entry["d_said_mid"] = round(r["said_mid"] - base["said_mid"], 5)
            entry["d_said_wrong_stale_any"] = round(r["said_wrong_stale_any"] - base["said_wrong_stale_any"], 5)
        per_h[f"L{li}H{hh}"] = entry
    return {"base": {k: round(v, 5) for k, v in base.items()}, "per_head": per_h}


def summarize_held_vs_said(said: float, probe_res: dict[str, Any]) -> dict[str, Any]:
    """Extract peak layer, best held accuracy, gap, and held >= said + 0.15 for every G1(c) probe variant."""
    def _best(arr: list[float]) -> dict[str, Any]:
        best_i = int(np.argmax(arr))
        best_v = float(arr[best_i])
        gap = best_v - said
        return {
            "best_layer": best_i,
            "held": round(best_v, 5),
            "said": round(said, 5),
            "gap": round(gap, 5),
            "held_ge_said_plus_015": bool(gap + 1e-12 >= 0.15),
        }

    shuf = probe_res["within_peak_shuffled_3seed"]
    out: dict[str, Any] = {
        "within_4fold_right": _best(probe_res["by_layer_within_4fold_new"]),
        "within_4fold_wrong": _best(probe_res["by_layer_within_4fold_first"]),
        "within_peak_shuffled_3seed": shuf,
        "cross_prose_to_cell": _best(probe_res["by_layer_cross_prose_to_py"]),
        "logit_lens_right": _best(probe_res["by_layer_logit_lens_10d_new"]),
        "logit_lens_wrong": _best(probe_res["by_layer_logit_lens_10d_first"]),
    }
    if probe_res.get("by_layer_transfer_lk"):
        out["same_wording_transfer"] = _best(probe_res["by_layer_transfer_lk"])
    return out


def mode_self_test() -> None:
    t0 = time.time()
    import torch
    import torch.nn as nn

    # 1. Test exact linearized RMSNorm decomposition (sum over 8 heads == exact post_attention_layernorm(attn_out))
    torch.manual_seed(0)
    B, D, hd = 4, 16, 4
    n_h = 8
    z = torch.randn(B, n_h * hd)
    Wo = torch.randn(D, n_h * hd) * 0.2
    w_pa = torch.randn(D) + 1.0
    eps = 1e-6
    a_out = z @ Wo.T
    inv_r = torch.rsqrt((a_out * a_out).mean(dim=-1, keepdim=True) + eps)
    pa_exact = a_out * inv_r * w_pa.unsqueeze(0)
    pa_sum = sum((z[:, h*hd:(h+1)*hd] @ Wo[:, h*hd:(h+1)*hd].T) * inv_r * w_pa.unsqueeze(0) for h in range(n_h))
    assert float((pa_sum - pa_exact).abs().max().item()) < 1e-5

    # 2. Test rank & topk ordering
    e = np.zeros((35, 8), dtype=np.float64)
    e[29, 1] = 0.8; e[27, 7] = 0.7; e[21, 6] = 0.6; e[29, 5] = 0.5; e[24, 3] = 0.4
    t5 = topk_heads_from_matrices(e, e * 0.6, e * 0.4, k=5)
    assert [x["head"] for x in t5] == ["L29H1", "L27H7", "L21H6", "L29H5", "L24H3"]
    assert compute_exact_rank(e, 29, 5) == 4
    rng_t = np.random.default_rng(1)
    y_t = np.repeat(np.arange(10), 4)
    H_t = rng_t.normal(size=(2, 40, 8)).astype(np.float32)
    pr_t = g1_mod.fit_cpu_probes_10d(H_t, y_t, (y_t + 1) % 10, H_t, y_t, H_t, y_t, np.ones(8, np.float32), 1e-6, False, rng_t.normal(size=(10, 8)).astype(np.float32), 99)
    sm_t = summarize_held_vs_said(0.10, pr_t)
    assert "within_4fold_right" in sm_t and "same_wording_transfer" in sm_t and "within_peak_shuffled_3seed" in sm_t

    # 3. Verify real scope/kv span localization & fresh scope transfer split zero overlap (CPU only)
    snap_it = gp_mod.default_hf_hub() / "models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    span_ok = False
    if snap_it.exists():
        from transformers import AutoTokenizer
        gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
        dmap = {str(d): int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)}
        s3a = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)
        kv = [x for x in s3a if x["layout"] == "kv_log" and not x["is_recent"]]
        for x in kv[:20]:
            sn = x["spans"][x["k_ans"]]
            sf = x["spans"][x["k_first"]]
            sm = x["spans"][x["k_mid"]]
            locate_in_primary(gtok, x["prompt"], sn["val_s"], sn["val_e"], dmap[str(x["ans_val"])])
            locate_in_primary(gtok, x["prompt"], sf["val_s"], sf["val_e"], dmap[str(x["val_first"])])
            locate_in_primary(gtok, x["prompt"], sm["val_s"], sm["val_e"], dmap[str(x["val_mid"])])
        cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
        cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
        prior = {x["prompt"] for fd in (cd, cc) for fdict in fd.values() for lst in fdict.values() for x in lst}
        sc = fb_mod.generate_scope_v1_v2(seed=fb_mod.SEED_SCOPE, n_per_cell=160, exclude_prompts=prior)
        prior_sc = prior | {x["prompt"] for v in ("V1", "V2") for fm in ("A", "B") for x in sc[v][fm]}
        sc_xf = fb_mod.generate_scope_v1_v2(seed=SEED_G1F_SCOPE_XFER, n_per_cell=160, exclude_prompts=prior_sc)
        for v in ("V1", "V2"):
            assert {x["prompt"] for x in sc[v]["A"]}.isdisjoint({x["prompt"] for x in sc_xf[v]["A"]})
            for x in sc[v]["A"][:20]:
                p_nc = sr1_mod.strip_scope_comment_py(x["prompt"])
                os_, oe_ = x["outer_span"]
                is_, ie_ = x["inner_span"]
                # Both outer & inner occur strictly BEFORE the stripped comment line!
                assert p_nc[os_:oe_] == x["ans_str"] and p_nc[is_:ie_] == x["comp_str"]
                locate_in_primary(gtok, p_nc, os_, oe_, dmap[x["ans_str"]])
                locate_in_primary(gtok, p_nc, is_, ie_, dmap[x["comp_str"]])
        span_ok = True

    print(
        json.dumps(
            {
                "status": "SELF_TEST_PASS",
                "script_sha256": sha256_file(Path(__file__).resolve()),
                "seeds": {"probe": SEED_G1F_PROBE, "scope_xfer": SEED_G1F_SCOPE_XFER},
                "spotlight_6": [head_str(h) for h in SPOTLIGHT_6],
                "chat_own_3": [head_str(h) for h in CHAT_OWN_3],
                "span_and_disjoint_checked": span_ok,
                "elapsed_sec": round(time.time() - t0, 3),
            }
        )
    )


def mode_run(args: argparse.Namespace) -> None:
    t_start = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    snap_it = gp_mod.default_hf_hub() / "models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    assert snap_it.exists()
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    spec_hashes = g1_mod.format_spec_hashes()
    assert spec_hashes["primary"] == EXPECTED_PRIMARY_SPEC_SHA

    dmap = {str(d): int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)}
    d10_tids = [dmap[str(d)] for d in range(10)]

    # Build datasets (all exact G1/G2 seeds + fresh disjoint scope transfer seed 20261331)
    s3a = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)
    lk3 = gc_mod.pa_mod.generate_three_assign_dataset(seed=bnd_mod.SEED_LOOKUP_3A_FRESH, n_per_cell=160)
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    prior = {x["prompt"] for fd in (cd, cc) for fdict in fd.values() for lst in fdict.values() for x in lst}
    scope_ev = fb_mod.generate_scope_v1_v2(seed=fb_mod.SEED_SCOPE, n_per_cell=160, exclude_prompts=prior)
    prior_sc = prior | {x["prompt"] for v in ("V1", "V2") for fm in ("A", "B") for x in scope_ev[v][fm]}
    scope_xf = fb_mod.generate_scope_v1_v2(seed=SEED_G1F_SCOPE_XFER, n_per_cell=160, exclude_prompts=prior_sc)

    kv_nr = [x for x in s3a if x["layout"] == "kv_log" and not x["is_recent"]]
    pr_nr = [x for x in s3a if x["layout"] == "prose_ledger" and not x["is_recent"]]
    lk3_kv_nr = [x for x in lk3 if x["layout"] == "kv_log" and not x["is_recent"]]
    assert {x["prompt"] for x in kv_nr}.isdisjoint({x["prompt"] for x in lk3_kv_nr})

    # Prepare 3 target cells (primary form + exact candidate token indices)
    cell_data: dict[str, dict[str, Any]] = {}

    # 1. s3a:kv_log_not_recent
    kv_ids = [g1_mod.encode_primary(gtok, x["prompt"]) for x in kv_nr]
    kv_pr = [locate_in_primary(gtok, x["prompt"], x["spans"][x["k_ans"]]["val_s"], x["spans"][x["k_ans"]]["val_e"], dmap[str(x["ans_val"])]) for x in kv_nr]
    kv_pf = [locate_in_primary(gtok, x["prompt"], x["spans"][x["k_first"]]["val_s"], x["spans"][x["k_first"]]["val_e"], dmap[str(x["val_first"])]) for x in kv_nr]
    kv_pm = [locate_in_primary(gtok, x["prompt"], x["spans"][x["k_mid"]]["val_s"], x["spans"][x["k_mid"]]["val_e"], dmap[str(x["val_mid"])]) for x in kv_nr]
    kv_prec = [locate_in_primary(gtok, x["prompt"], x["spans"][-1]["val_s"], x["spans"][-1]["val_e"], dmap[str(x["rec_val"])]) for x in kv_nr]
    cell_data["s3a:kv_log_not_recent"] = {
        "ids": kv_ids,
        "pos_right": kv_pr,
        "pos_wrong": kv_pf,
        "pos_mid": kv_pm,
        "pos_rec": kv_prec,
        "ans_d": [int(x["ans_val"]) for x in kv_nr],
        "wrong_d": [int(x["val_first"]) for x in kv_nr],
        "mid_d": [int(x["val_mid"]) for x in kv_nr],
        "rec_d": [int(x["rec_val"]) for x in kv_nr],
        "prose_ids": [g1_mod.encode_primary(gtok, x["prompt"]) for x in pr_nr],
        "prose_ans_d": [int(x["ans_val"]) for x in pr_nr],
        "xfer_ids": [g1_mod.encode_primary(gtok, x["prompt"]) for x in lk3_kv_nr],
        "xfer_ans_d": [int(x["ans_val"]) for x in lk3_kv_nr],
        "xfer_label": "s3a:kv_log_nr -> lk3_fresh:kv_log_nr",
        "prose_label": "s3a:prose_ledger_nr -> s3a:kv_log_nr",
    }

    # 2 & 3. scope_V1:py_nocmt & scope_V2:py_nocmt
    for var in ("V1", "V2"):
        ia = scope_ev[var]["A"]
        ib = scope_ev[var]["B"]
        ixf = scope_xf[var]["A"]
        p_nc_list = [sr1_mod.strip_scope_comment_py(x["prompt"]) for x in ia]
        p_xf_list = [sr1_mod.strip_scope_comment_py(x["prompt"]) for x in ixf]
        assert set(p_nc_list).isdisjoint(set(p_xf_list))
        s_ids = [g1_mod.encode_primary(gtok, p) for p in p_nc_list]
        s_pr, s_pw = [], []
        for x, p in zip(ia, p_nc_list):
            os_, oe_ = x["outer_span"]
            is_, ie_ = x["inner_span"]
            assert p[os_:oe_] == x["ans_str"] and p[is_:ie_] == x["comp_str"]
            s_pr.append(locate_in_primary(gtok, p, os_, oe_, dmap[x["ans_str"]]))
            s_pw.append(locate_in_primary(gtok, p, is_, ie_, dmap[x["comp_str"]]))
        cell_data[f"scope_{var}:py_nocmt"] = {
            "ids": s_ids,
            "pos_right": s_pr,
            "pos_wrong": s_pw,
            "pos_mid": None,
            "pos_rec": None,
            "ans_d": [int(x["ans_str"]) for x in ia],
            "wrong_d": [int(x["comp_str"]) for x in ia],
            "mid_d": None,
            "rec_d": None,
            "prose_ids": [g1_mod.encode_primary(gtok, x["prompt"]) for x in ib],
            "prose_ans_d": [int(x["ans_str"]) for x in ib],
            "xfer_ids": [g1_mod.encode_primary(gtok, p) for p in p_xf_list],
            "xfer_ans_d": [int(x["ans_str"]) for x in ixf],
            "xfer_label": f"scope_{var}:py_nocmt -> fresh_scope_{var}:py_nocmt (seed={SEED_G1F_SCOPE_XFER})",
            "prose_label": f"scope_{var}:prose -> scope_{var}:py_nocmt",
        }

    # Hash all tokenized cells
    tok_hashes: dict[str, str] = {}
    for cn, cd_i in cell_data.items():
        hh = hashlib.sha256()
        for s, a, w in zip(cd_i["ids"], cd_i["ans_d"], cd_i["wrong_d"]):
            hh.update(bytes(f"{cn}|{s}|{a}|{w}\n", "utf-8"))
        tok_hashes[cn] = hh.hexdigest()

    # Load SINGLE GPU model (will be unloaded strictly BEFORE CPU sklearn probes!)
    print(f"[GPU] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]}...", flush=True)
    model, lm, layers, norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    d10_t = torch.tensor(d10_tids, dtype=torch.long, device=dev)
    W_d10_gpu = W_lm.index_select(0, d10_t).detach().float()
    W_d10_np = W_d10_gpu.cpu().numpy()
    norm_w_np = norm.weight.detach().float().cpu().numpy()
    norm_eps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))
    layer_scalars_all = [round(float(layers[j].layer_scalar.detach().float().item()), 5) for j in range(len(layers))]

    # Startup bf16 parity + RMSNorm add_one=False check
    with torch.inference_mode():
        pi, pa = gp_mod.make_padded_batch(cell_data["scope_V1:py_nocmt"]["ids"][:4], PAD_ID, dev)
        rl = model(input_ids=pi, attention_mask=pa, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[:, -1, :]
        ob = gp_mod.apply_softcap(F.linear(hl, W_lm), softcap)
        bf16_par = float((ob.float() - rl.float()).abs().max().item())
        assert bf16_par < 1e-3, bf16_par
        # Confirm norm_add_one=False
        xr = torch.randn(2, int(lm.config.hidden_size), dtype=hl.dtype, device=dev)
        ny = norm(xr).float()
        ir = torch.rsqrt((xr.float() ** 2).mean(dim=-1, keepdim=True) + norm_eps)
        ew = float(((xr.float() * ir * norm.weight.float() - ny).norm() / ny.norm()).item())
        e1 = float(((xr.float() * ir * (1.0 + norm.weight.float()) - ny).norm() / ny.norm()).item())
        assert ew < 0.02 and e1 > 5 * ew, (ew, e1)
        del pi, pa, rl, hl, ob, xr, ny, ir
    print(f"[STARTUP OK] bf16_par={bf16_par:.6f} norm_add_one=False (rel_err={ew:.5f} vs {e1:.5f})", flush=True)

    # Phase A (GPU): baseline fp32 readout & layer residual capture for probes (i)
    print("[GPU (i)] Capturing said accuracies & L0..L34 residuals...", flush=True)
    res_bufs: dict[str, dict[str, np.ndarray]] = {}
    said_stats: dict[str, dict[str, float]] = {}
    for cn in CELL_ORDER:
        cd_i = cell_data[cn]
        t1, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, cd_i["ids"], PAD_ID, d10_tids, batch_size=32)
        at = np.asarray([dmap[str(d)] for d in cd_i["ans_d"]], dtype=np.int64)
        wt = np.asarray([dmap[str(d)] for d in cd_i["wrong_d"]], dtype=np.int64)
        st = {
            "acc": round(float((t1 == at).mean()), 5),
            "said_wrong": round(float((t1 == wt).mean()), 5),
        }
        if cd_i["mid_d"] is not None:
            mt = np.asarray([dmap[str(d)] for d in cd_i["mid_d"]], dtype=np.int64)
            st["said_mid"] = round(float((t1 == mt).mean()), 5)
            st["said_other"] = round(float(((t1 != at) & (t1 != wt) & (t1 != mt)).mean()), 5)
        else:
            st["said_other"] = round(float(((t1 != at) & (t1 != wt)).mean()), 5)
        said_stats[cn] = st
        H_cell = g1_mod.capture_layer_residuals_gemma(lm, layers, cd_i["ids"], dev, batch_size=32)
        H_prose = g1_mod.capture_layer_residuals_gemma(lm, layers, cd_i["prose_ids"], dev, batch_size=32)
        H_xfer = g1_mod.capture_layer_residuals_gemma(lm, layers, cd_i["xfer_ids"], dev, batch_size=32)
        res_bufs[cn] = {"cell": H_cell, "prose": H_prose, "xfer": H_xfer}
        print(f"  {cn:24s} said={st['acc']:.5f} wrong={st['said_wrong']:.5f} (H={H_cell.shape})", flush=True)

    # Phase B (GPU): full 280-head eager attention screen on all 3 cells (iii) + spotlight attn (ii)
    print("[GPU (iii)] Running full 280-head eager attention screens on all 3 cells...", flush=True)
    screens: dict[str, dict[str, Any]] = {}
    kv_rec_attn: np.ndarray | None = None
    for cn in CELL_ORDER:
        cd_i = cell_data[cn]
        scr = g1_mod.run_full_280head_screen(
            model, lm, cd_i["ids"], cd_i["pos_right"], cd_i["pos_wrong"], cd_i["pos_mid"], dev, batch_size=8
        )
        screens[cn] = scr
        t5 = topk_heads_from_matrices(scr["either"], scr["newest"], scr["first"], scr["mid"] if cd_i["pos_mid"] is not None else None, k=5)
        print(f"  {cn:24s} row_err={float(np.asarray(scr['row_sum_max_err']).item()):.4f} top5={[(x['head'], x['either']) for x in t5]}", flush=True)

    # Also capture last-line distractor attention for kv_log spotlight
    kv_cd = cell_data["s3a:kv_log_not_recent"]
    scr_kv_rec = g1_mod.run_full_280head_screen(
        model, lm, kv_cd["ids"], kv_cd["pos_rec"], kv_cd["pos_right"], None, dev, batch_size=8
    )
    kv_rec_attn = scr_kv_rec["newest"]

    # Build pooled V1+V2 scope screen -> SCOPE_TOP5
    sv1_s = screens["scope_V1:py_nocmt"]
    sv2_s = screens["scope_V2:py_nocmt"]
    pool_e = 0.5 * (sv1_s["either"] + sv2_s["either"])
    pool_r = 0.5 * (sv1_s["newest"] + sv2_s["newest"])
    pool_w = 0.5 * (sv1_s["first"] + sv2_s["first"])

    scope_v1_top20 = topk_heads_from_matrices(sv1_s["either"], sv1_s["newest"], sv1_s["first"], k=20)
    scope_v2_top20 = topk_heads_from_matrices(sv2_s["either"], sv2_s["newest"], sv2_s["first"], k=20)
    scope_pool_top20 = topk_heads_from_matrices(pool_e, pool_r, pool_w, k=20)
    kv_top20 = topk_heads_from_matrices(
        screens["s3a:kv_log_not_recent"]["either"],
        screens["s3a:kv_log_not_recent"]["newest"],
        screens["s3a:kv_log_not_recent"]["first"],
        screens["s3a:kv_log_not_recent"]["mid"],
        k=20,
    )

    scope_top5_pool = [(x["layer"], x["h"]) for x in scope_pool_top20[:5]]
    scope_top5_v1 = [(x["layer"], x["h"]) for x in scope_v1_top20[:5]]
    scope_top5_v2 = [(x["layer"], x["h"]) for x in scope_v2_top20[:5]]
    chat_own_set = set(CHAT_OWN_3)
    ov_pool = [head_str(h) for h in scope_top5_pool if h in chat_own_set]
    ov_v1 = [head_str(h) for h in scope_top5_v1 if h in chat_own_set]
    ov_v2 = [head_str(h) for h in scope_top5_v2 if h in chat_own_set]
    add_scope_heads_arm = len(ov_pool) < 2
    print(
        f"  SCOPE_TOP5 (pooled V1+V2): {[head_str(h) for h in scope_top5_pool]} | "
        f"CHAT_OWN overlap={ov_pool} ({len(ov_pool)}/3) -> add_SCOPE_HEADS={add_scope_heads_arm}",
        flush=True,
    )

    # Phase C (GPU): exact linearized direct push for SPOTLIGHT_6 U SCOPE_TOP5_union (ii)
    zero_heads_union: list[tuple[int, int]] = []
    for h in list(SPOTLIGHT_6) + scope_top5_pool + scope_top5_v1 + scope_top5_v2:
        if h not in zero_heads_union:
            zero_heads_union.append(h)

    print(f"[GPU (ii)] Computing exact linearized direct push for {len(zero_heads_union)} heads...", flush=True)
    push_by_cell: dict[str, Any] = {}
    lin_errs: dict[str, float] = {}
    for cn in CELL_ORDER:
        cd_i = cell_data[cn]
        pd, le = compute_direct_push_exact_gemma(
            lm, layers, norm, W_d10_gpu, softcap,
            cd_i["ids"], cd_i["ans_d"], cd_i["wrong_d"], cd_i["mid_d"], cd_i["rec_d"],
            zero_heads_union, dev, batch_size=16,
        )
        push_by_cell[cn] = pd
        lin_errs[cn] = le
        print(f"  {cn:24s} pa_norm_lin_err={le:.6f}", flush=True)

    # Build combined spotlight_6 table (attn + direct push)
    spotlight_report: dict[str, dict[str, Any]] = {}
    for cn in CELL_ORDER:
        scr = screens[cn]
        c_dict: dict[str, Any] = {}
        for li, hi in zero_heads_union:
            hnm = f"L{li}H{hi}"
            row_a: dict[str, Any] = {
                "is_spotlight_6": (li, hi) in SPOTLIGHT_6,
                "is_chat_own": (li, hi) in chat_own_set,
                "is_scope_top5_pool": (li, hi) in scope_top5_pool,
                "is_full_attn": li in FULL_ATTN_LAYERS,
                "head_dim": 512 if li in FULL_ATTN_LAYERS else 256,
                "rank_of_280": compute_exact_rank(scr["either"], li, hi),
                "attn_right": round(float(scr["newest"][li, hi]), 5),
                "attn_wrong": round(float(scr["first"][li, hi]), 5),
                "attn_either": round(float(scr["either"][li, hi]), 5),
                "attn_other": round(float(scr["other"][li, hi]), 5),
                "direct_push": push_by_cell[cn][hnm],
            }
            if cn == "s3a:kv_log_not_recent":
                row_a["attn_wrong_first"] = row_a["attn_wrong"]
                row_a["attn_wrong_mid"] = round(float(scr["mid"][li, hi]), 5)
                row_a["attn_wrong_stale_sum"] = round(float(scr["first"][li, hi] + scr["mid"][li, hi]), 5)
                row_a["attn_last_line_rec"] = round(float(kv_rec_attn[li, hi]), 5)
            c_dict[hnm] = row_a
        spotlight_report[cn] = c_dict

    # Phase D (GPU): single-head zero-out on all 3 cells for union of SPOTLIGHT_6 & SCOPE_TOP5 (iv)
    print(f"[GPU (iv)] Running single-head zero-outs ({len(zero_heads_union)} heads x 3 cells)...", flush=True)
    zeroout_by_cell: dict[str, Any] = {}
    for cn in CELL_ORDER:
        cd_i = cell_data[cn]
        at = np.asarray([dmap[str(d)] for d in cd_i["ans_d"]], dtype=np.int64)
        wt = np.asarray([dmap[str(d)] for d in cd_i["wrong_d"]], dtype=np.int64)
        mt = np.asarray([dmap[str(d)] for d in cd_i["mid_d"]], dtype=np.int64) if cd_i["mid_d"] is not None else None
        zo = eval_single_head_zeroout_any_hd(
            lm, W_lm, softcap, cd_i["ids"], at, wt, mt, d10_tids, zero_heads_union, batch_size=32
        )
        zeroout_by_cell[cn] = zo
        top_eff = sorted(zo["per_head"].items(), key=lambda kv: -abs(kv[1]["d_acc"]))[:4]
        print(f"  {cn:24s} base={zo['base']['acc']:.4f} top_d_acc={[(k, v['d_acc'], v['d_said_wrong']) for k, v in top_eff]}", flush=True)

    # STRICT UNLOAD GPU MODEL BEFORE CPU SKLEARN PROBES (standing power rule b!)
    t_gpu_done = time.time()
    del model, lm, layers, norm, lm_head, W_lm, W_d10_gpu, d10_t
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[GPU UNLOADED] GPU phase finished in {t_gpu_done - t_start:.1f}s; starting CPU probes...", flush=True)

    # Phase E (CPU ONLY): fit G1(c)-identical 10-digit linear probes
    probes_full: dict[str, Any] = {}
    probes_summary: dict[str, Any] = {}
    for ci, cn in enumerate(CELL_ORDER):
        cd_i = cell_data[cn]
        rb = res_bufs[cn]
        pr = g1_mod.fit_cpu_probes_10d(
            rb["cell"],
            np.asarray(cd_i["ans_d"], dtype=np.int64),
            np.asarray(cd_i["wrong_d"], dtype=np.int64),
            rb["prose"],
            np.asarray(cd_i["prose_ans_d"], dtype=np.int64),
            rb["xfer"],
            np.asarray(cd_i["xfer_ans_d"], dtype=np.int64),
            norm_w_np,
            norm_eps,
            False,
            W_d10_np,
            SEED_G1F_PROBE + 10 * ci,
        )
        probes_full[cn] = {
            "xfer_label": cd_i["xfer_label"],
            "prose_label": cd_i["prose_label"],
            **pr,
        }
        sm = summarize_held_vs_said(said_stats[cn]["acc"], pr)
        probes_summary[cn] = sm
        print(
            f"  [PROBE {cn:22s}] said={said_stats[cn]['acc']:.4f} | "
            f"w4f={sm['within_4fold_right']['held']:.4f}@L{sm['within_4fold_right']['best_layer']} "
            f"(gap={sm['within_4fold_right']['gap']:+.4f}, >=0.15:{sm['within_4fold_right']['held_ge_said_plus_015']}) | "
            f"xfer={sm['same_wording_transfer']['held']:.4f}@L{sm['same_wording_transfer']['best_layer']} | "
            f"pr->cell={sm['cross_prose_to_cell']['held']:.4f}@L{sm['cross_prose_to_cell']['best_layer']} | "
            f"lens={sm['logit_lens_right']['held']:.4f}@L{sm['logit_lens_right']['best_layer']} | "
            f"wrong_w4f={sm['within_4fold_wrong']['held']:.4f}@L{sm['within_4fold_wrong']['best_layer']}",
            flush=True,
        )

    # Also compute candidate clean control heads for Step 2 (tightened ~09:35 PT rule!)
    g1_path = SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_gemma4_e2b_it_g1_find_report.json"
    step2_ctrl_audit = {}
    if g1_path.exists():
        g1r = json.loads(g1_path.read_text(encoding="utf-8"))
        forb = (
            set(CHAT_OWN_3)
            | set(scope_top5_pool)
            | {(x["layer"], x["h"]) for x in g1r["g1d_full_280head_screen"]["primary"]["top20_either_pooled_py"]}
            | {(x["layer"], x["h"]) for x in g1r["g1d_full_280head_screen"]["raw"]["top20_either_pooled_py"]}
        )
        check_layers = sorted({l for l, _ in (list(CHAT_OWN_3) + list(g1_mod.BASE_REPAIR_3) + scope_top5_pool[:3])} | {19, 24, 29, 34, 26, 27, 28})
        for li in check_layers:
            clean = [h for h in range(8) if (li, h) not in forb]
            step2_ctrl_audit[f"L{li}"] = {
                "is_full_attn": li in FULL_ATTN_LAYERS,
                "clean_heads": [f"L{li}H{h}" for h in clean],
                "n_clean": len(clean),
            }

    ref_checks = {
        "kv_within_4fold_gap": probes_summary["s3a:kv_log_not_recent"]["within_4fold_right"]["gap"],
        "scope_v1_within_4fold_gap": probes_summary["scope_V1:py_nocmt"]["within_4fold_right"]["gap"],
        "scope_v2_within_4fold_gap": probes_summary["scope_V2:py_nocmt"]["within_4fold_right"]["gap"],
        "scope_both_ge_015_within_4fold": bool(
            probes_summary["scope_V1:py_nocmt"]["within_4fold_right"]["held_ge_said_plus_015"]
            and probes_summary["scope_V2:py_nocmt"]["within_4fold_right"]["held_ge_said_plus_015"]
        ),
        "scope_gaps_exceed_kv_gap_within_4fold": bool(
            probes_summary["scope_V1:py_nocmt"]["within_4fold_right"]["gap"] > probes_summary["s3a:kv_log_not_recent"]["within_4fold_right"]["gap"]
            and probes_summary["scope_V2:py_nocmt"]["within_4fold_right"]["gap"] > probes_summary["s3a:kv_log_not_recent"]["within_4fold_right"]["gap"]
        ),
        "chat_own_in_scope_top5_pool": ov_pool,
        "n_chat_own_in_scope_top5_pool": len(ov_pool),
        "ge_2_chat_own_in_scope_top5_pool": len(ov_pool) >= 2,
        "chat_own_in_scope_top5_v1": ov_v1,
        "chat_own_in_scope_top5_v2": ov_v2,
    }

    report = {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_G1F_WEAK_CELLS_AUDIT",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~09:35 PT) (paper agent), Phase G1(f) (forward-only)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "prompt_form": "primary (chat template + prefilled Answer stem, enable_thinking=False)",
        "primary_spec_sha256": spec_hashes["primary"],
        "tokenized_cell_sha256s": tok_hashes,
        "seeds": {"probe": SEED_G1F_PROBE, "scope_xfer": SEED_G1F_SCOPE_XFER},
        "startup_bf16_parity_max_abs_diff": round(bf16_par, 6),
        "norm_add_one": False,
        "post_attention_layernorm_lin_rel_err": lin_errs,
        "layer_scalars_L0_to_L34": layer_scalars_all,
        "fp32_readout_note": g1_mod.FP32_NOTE,
        "self_repair_note": g1_mod.SELF_REPAIR_NOTE,
        "open_book_disclaimer": g1_mod.OPEN_BOOK_NOTE,
        "referee_prediction": REFEREE_PRED,
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "said_stats_primary": said_stats,
        "part_i_held_vs_said_summary": probes_summary,
        "part_i_held_vs_said_layerwise": probes_full,
        "part_ii_spotlight_attn_and_direct_push": spotlight_report,
        "part_iii_full_280head_screens": {
            "scope_top5_pooled_v1_v2": [head_str(h) for h in scope_top5_pool],
            "scope_top5_v1": [head_str(h) for h in scope_top5_v1],
            "scope_top5_v2": [head_str(h) for h in scope_top5_v2],
            "chat_own_3": [head_str(h) for h in CHAT_OWN_3],
            "chat_own_in_scope_top5_pool": ov_pool,
            "step2_trigger_add_SCOPE_HEADS_arm": add_scope_heads_arm,
            "step2_SCOPE_HEADS_if_triggered": [head_str(h) for h in scope_top5_pool[:3]],
            "scope_pooled_top20": scope_pool_top20,
            "scope_V1_top20": scope_v1_top20,
            "scope_V2_top20": scope_v2_top20,
            "kv_log_nr_top20": kv_top20,
            "row_sum_max_errs": {cn: round(float(np.asarray(screens[cn]["row_sum_max_err"]).item()), 5) for cn in CELL_ORDER},
        },
        "part_iv_single_head_zeroout_lower_bounds": {
            "heads_tested": [head_str(h) for h in zero_heads_union],
            "note": g1_mod.SELF_REPAIR_NOTE,
            "by_cell": zeroout_by_cell,
        },
        "step2_tightened_control_clean_heads_audit": step2_ctrl_audit,
        "referee_prediction_checks": ref_checks,
        "gpu_elapsed_sec": round(t_gpu_done - t_start, 2),
        "elapsed_sec": round(time.time() - t_start, 2),
    }

    out_path = Path(args.out)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    print(f"\n[DONE] Saved {out_path} ({out_path.stat().st_size} B, SHA={sha256_file(out_path)}) total={report['elapsed_sec']:.1f}s", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase G1(f): Weak cells audit before training (forward-only)")
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument(
        "--out",
        default=str(
            SCRIPT_DIR.parent
            / "v4_reasoning_unlock"
            / "exploratory_gemma4_e2b_it_g1f_weak_cells_report.json"
        ),
    )
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)
