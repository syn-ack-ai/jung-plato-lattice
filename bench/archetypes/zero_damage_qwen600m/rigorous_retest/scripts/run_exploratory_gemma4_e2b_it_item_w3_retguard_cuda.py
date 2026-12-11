#!/usr/bin/env python3
"""Item W3-RetGuard: Cross-Family Curvature-Only Function-Return Guard on Gemma-4-E2B-it (UNION6, W3 Mix).

Scientific Motivation (Completing N = 3 Family Universal Curvature-Only Protection):
  1. Unguarded Q-row repair damages held-out V:S3_scope_return across ALL THREE tested architectures:
       - Gemma-4-E2B-it (W3 / UNION6, 24c9998): V:S3 raw crashes 0.93 -> 0.40 (-53 pp), alias_chain:B 0.61 (-15.3 pp).
       - Mistral-7B-Instruct (M7_WOV7, 415a8ca): V:S3 pri 1.00 -> 0.63 / raw 0.99 -> 0.54.
       - Qwen3-8B-Base (Q8_WOV8, 92c32fd): V:S3 raw 1.00 -> 0.64 (-36.3 pp).
  2. On Mistral-7B-Instruct (Iter 8 & Iter 10: 98f391d / b54a066), adding a 0.98%-overhead
     curvature-only F_ret guard (160 disjoint 4-body Python return prompts, 0 assert/==, ZERO
     return task training, mu_ret = 50.0) proved 594x preferential nullspace intrusion and cured
     BOTH V:S3 (+22.5/+27.5 pp) AND alias_chain:B (0/30 missed c2: bars) while hitting new high
     V_ALL_7 = 0.8089 and lowering OASST2 KD to 0.953x!
  3. Test here on Gemma-4-E2B-it (mixed 256/512 head_dims, PLE, sliding/global alternation,
     softcap=30, ZERO return task training, W3 Mix & kfac_w3_bigchat_1024_union6.pt UNCHANGED):
       L_kfac = mu_kfac * F_w3(dQ) + mu_ret * F_ret(dQ)
     (A) Pre-train nullspace intrusion audit on saved W3@1000 (s101..s103) & U6B@500 (s101) vs
         unit-norm random probe (testing whether Gemma UNION6 — especially L27H7 & L29H1 — shows
         the exact same preferential nullspace intrusion into F_ret!).
     (B) Train UNION6 on W3 mix (s101, 1,000 steps, LR=3e-4, mu=2000, mu_ret=50.0 default) and
         measure whether raw V:S3 (0.40 -> 0.80+?) and alias_chain:B (0.61 -> 0.70+?) recover
         while keeping W3's strong WEAK-8 (~0.93), V:T1/T2 (~0.62), V:S1 (~0.69), & low chat50 KL!

Safety invariants:
  - 300 W GPU cap, TF32=False, zero_text_stored=True, 0 paper/ edits, privacy-clean JSON.
  - Pre-train untouched RETGUARD_160 gate (>= 0.85 pri & raw, 100% single-digit concat parity).
  - Exact 0.0 zero-delta gate, exact untargeted-row invariance, exact 0.000e+00 fp32 chat50
    ZERO_CONTROL, atomic saves with partial-overwrite guard, <128 MB residual VRAM post-unload.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_audit_b_and_item_v_cuda as abv_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_chat50_fp32_cuda as c50_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step1_stack_cuda as g2s1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_v0935_cuda as v0935  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_kv14_frozen_key_alignment_cuda as kv14_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_m_swap3_spec4_cuda as itm_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w2_1000steps_cuda as w2_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3_bigchat_kfac_cuda as w3_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testb_replay_fisher_cuda as tb_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_testd_d0_curvature_cuda as d0_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_g2_3seed_option_a_cuda as opt_a  # noqa: E402
import run_exploratory_mistral7b_it_item_m7_kfac_retguard_cuda as m7rg  # noqa: E402


# ---------------------------------------------------------------------------
# Pinned Constants & Cache Paths
# ---------------------------------------------------------------------------
SEED_W3_RETGUARD_GEN = m7rg.SEED_RETGUARD_GEN  # Exact same 160 prompts as Mistral & Qwen3!
SEED_W3_RETGUARD_MC = 20263061
SEED_W3_RETGUARD_PROBE = 20263062
BOOT_SEED_W3_RETGUARD = 20263063

N_RETGUARD_ITEMS = m7rg.N_RETGUARD_ITEMS  # 160 (80 primary + 80 raw!)
RETGUARD_MC_SAMPLES = w3_mod.W3_MC_SAMPLES  # 2

UNION6 = w3_mod.UNION6
UNION6_LAYERS = w3_mod.UNION6_LAYERS  # (15, 24, 27, 29)
EXPECTED_HEAD_DIMS_U6 = w3_mod.EXPECTED_HEAD_DIMS_U6  # {15: 256, 24: 512, 27: 256, 29: 512}
EXPECTED_U6_PARAMS = w3_mod.EXPECTED_U6B_PARAMS  # 3,932,160
START_LAYER = w3_mod.START_LAYER  # 15
PAD_ID = w3_mod.PAD_ID
BOS_ID = w3_mod.BOS_ID
N_Q_HEADS = w3_mod.N_Q_HEADS

DEFAULT_MU_KFAC = w3_mod.FROZEN_MU  # 2000.0
DEFAULT_MU_RET = 50.0
DEFAULT_LR = w3_mod.FROZEN_LR  # 3e-4
DEFAULT_STEPS = w3_mod.W3_TOTAL_STEPS  # 1000
EARLY_STEP = w3_mod.W3_EARLY_STEP  # 500


def format_mu_tag(prefix: str, val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return f"{prefix}{int(round(val))}"
    return m7rg.format_float_tag(prefix, val)


def w3_retguard_cache_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "gemma4_e2b_it_item_w3_retguard"


def w3_retguard_kfac_cache_path() -> Path:
    return w3_retguard_cache_dir() / "kfac_retguard_160_gemma_u6.pt"


def run_ckpt_dir(mu_ret: float, lr_peak: float, seed: int) -> Path:
    tag = f"gemma_u6_{format_mu_tag('mr', mu_ret)}_{m7rg.format_float_tag('lr', lr_peak)}_s{seed}"
    return w3_retguard_cache_dir() / tag


def default_report_path(mu_ret: float, lr_peak: float, seed: int) -> Path:
    tag = f"{format_mu_tag('mr', mu_ret)}_{m7rg.format_float_tag('lr', lr_peak)}_s{seed}"
    return (
        SCRIPT_DIR.parent
        / "v4_reasoning_unlock"
        / f"exploratory_gemma4_e2b_it_item_w3_retguard_{tag}_report.json"
    )


# ---------------------------------------------------------------------------
# Build Exact Disjoint RETGUARD_160 Pool in Gemma-4-E2B Primary + Raw Format
# ---------------------------------------------------------------------------
def build_gemma_retguard_160_pool(gtok: Any, d10_tids: list[int]) -> dict[str, Any]:
    """Generate the exact 160 disjoint 4-body Python return prompts in Gemma primary (80) + raw (80)."""
    disj_audit = m7rg.assert_retguard_pool_disjointness()
    rng = random.Random(SEED_W3_RETGUARD_GEN)

    seen_raw: set[str] = set()
    seqs: list[list[int]] = []
    gold_tids: list[int] = []
    comp_tids: list[int] = []
    forms: list[str] = []
    templates: list[str] = []

    n_per_tmpl = N_RETGUARD_ITEMS // len(m7rg.RETGUARD_TEMPLATES)
    assert n_per_tmpl * len(m7rg.RETGUARD_TEMPLATES) == N_RETGUARD_ITEMS and n_per_tmpl % 4 == 0

    for tmpl in m7rg.RETGUARD_TEMPLATES:
        for i in range(n_per_tmpl):
            order = "before" if (i % 2 == 0) else "after"
            form = "primary" if ((i // 2) % 2 == 0) else "raw"
            while True:
                v_q, v_d = rng.sample(list(m7rg.RETGUARD_VARS), 2)
                fn = rng.choice(m7rg.RETGUARD_FUNCS)
                d_out, d_d1, d_in, d_d2 = rng.sample(list(range(1, 10)), 4)

                if tmpl == "ret_val_res":
                    def_blk = [f"def {fn}():", f"    {v_d} = {d_d1}", f"    {v_q} = {d_in}", f"    return {v_q}"]
                    outer_blk = [f"{v_q} = {d_out}"]
                    tail = [f"res = {fn}()", "# Value of res: "]
                elif tmpl == "ret_print_out":
                    def_blk = [f"def {fn}():", f"    return {d_in}"]
                    outer_blk = [f"{v_q} = {d_out}", f"{v_d} = {d_d1}"]
                    tail = [f"print({fn}())  # output: "]
                elif tmpl == "ret_eval_to":
                    def_blk = [f"def {fn}():", f"    {v_d} = {d_in}", f"    return {v_d}"]
                    outer_blk = [f"{v_q} = {d_out}", f"{v_q} = {d_d2}"]
                    tail = [f"# {fn}() evaluates to "]
                else:
                    assert tmpl == "ret_got_digit"
                    def_blk = [f"def {fn}(arg_p={d_d1}):", f"    {v_q} = {d_in}", f"    return {v_q}"]
                    outer_blk = [f"{v_q} = {d_out}"]
                    tail = [f"got = {fn}()", "# Returned digit: "]

                code_lines = (outer_blk + def_blk) if order == "before" else (def_blk + outer_blk)
                rp = "\n".join(code_lines + tail)
                assert "assert" not in rp.lower() and "==" not in rp
                if rp not in seen_raw:
                    seen_raw.add(rp)
                    break

            m7rg._verify_python_return_exec(code_lines, fn, d_in)

            if form == "primary":
                ids = list(g1_mod.encode_primary(gtok, rp))
                # Verify single-digit concat parity on Gemma primary form (STEM_SPACE = "Answer: " + digit)
                dec_p = gtok.decode(ids[1:], skip_special_tokens=False)
                for dig in range(0, 10):
                    c_ids = [BOS_ID] + list(gtok.encode(dec_p + str(dig), add_special_tokens=False))
                    assert c_ids == ids + [int(d10_tids[dig])], f"Gemma primary parity fail {tmpl} d={dig}"
            else:
                ids = list(g1_mod.encode_raw(gtok, rp))
                for dig in range(0, 10):
                    c_ids = list(g1_mod.encode_raw(gtok, rp + str(dig)))
                    assert c_ids == ids + [int(d10_tids[dig])], f"Gemma raw parity fail {tmpl} d={dig}"
            assert ids[0] == BOS_ID and len(ids) >= 8

            seqs.append(ids)
            gold_tids.append(int(d10_tids[d_in]))
            comp_tids.append(int(d10_tids[d_out]))
            forms.append(form)
            templates.append(tmpl)

    assert len(seqs) == N_RETGUARD_ITEMS
    assert sum(1 for f in forms if f == "primary") == N_RETGUARD_ITEMS // 2
    assert sum(1 for f in forms if f == "raw") == N_RETGUARD_ITEMS // 2

    h_ids = hashlib.sha256()
    for s, g, c, fm, tm in zip(seqs, gold_tids, comp_tids, forms, templates):
        h_ids.update(f"{fm}|{tm}|{g}|{c}|".encode("utf-8"))
        h_ids.update(np.asarray(s, dtype=np.int32).tobytes())

    return {
        "seqs": seqs,
        "gold_tids": gold_tids,
        "comp_tids": comp_tids,
        "forms": forms,
        "templates": templates,
        "raw_prompts_set": seen_raw,
        "pool_sha256": h_ids.hexdigest(),
        "disjointness_audit": disj_audit,
    }


def verify_gemma_retguard_zero_overlap(ret_pool: dict[str, Any], inp: dict[str, Any]) -> dict[str, Any]:
    ret_seq_set = {tuple(s) for s in ret_pool["seqs"]}
    assert len(ret_seq_set) == N_RETGUARD_ITEMS

    eval_seq_set: set[tuple[int, ...]] = set()
    for r in inp["records"]:
        for k in ("ids_pri", "ids_raw", "ids_fre"):
            v = r.get(k)
            if v is not None:
                eval_seq_set.add(tuple(v))
    assert len(ret_seq_set & eval_seq_set) == 0, "Token overlap with Gemma eval!"
    assert len(ret_seq_set & {tuple(s) for s in inp["tr_ids"]}) == 0, "Overlap with W3 train!"
    assert len(ret_seq_set & {tuple(s) for s in inp["xs_ids"]}) == 0, "Overlap with X_struct!"
    assert len(ret_seq_set & {tuple(s) for s in inp["dolly_prompt_ids"]}) == 0, "Overlap with Dolly-1024!"
    assert len(ret_seq_set & {tuple(s) for s in inp["chat50_ids"]}) == 0, "Overlap with chat50!"
    assert len(ret_seq_set & {tuple(s) for s in inp["kd_prompt_ids"]}) == 0, "Overlap with KD fresh!"

    v_raws = {str(it["raw_prompt"]) for it in inp["v_items"]}
    v_canon = {m7rg._canonicalize_retguard_prompt(rp) for rp in v_raws}
    ret_raws = ret_pool["raw_prompts_set"]
    ret_canon = {m7rg._canonicalize_retguard_prompt(rp) for rp in ret_raws}
    assert len(ret_raws & v_raws) == 0, "Exact raw overlap with Item V!"
    assert len(ret_canon & v_canon) == 0, "Canonical template overlap with Item V!"
    n_canon = len(ret_canon)
    del v_raws, v_canon, ret_canon, ret_pool["raw_prompts_set"]
    return {
        "eval_seq_overlap": 0,
        "train_seq_overlap": 0,
        "xstruct_seq_overlap": 0,
        "dolly_seq_overlap": 0,
        "chat_kd_seq_overlap": 0,
        "item_v_raw_overlap": 0,
        "item_v_canonical_template_overlap": 0,
        "n_distinct_canonical_templates": n_canon,
        "n_retguard_items": N_RETGUARD_ITEMS,
        "pool_sha256": ret_pool["pool_sha256"],
    }


def eval_gemma_retguard_160(
    lm: Any,
    W_lm: Any,
    softcap: float,
    ret_pool: dict[str, Any],
    d10_tids: list[int],
) -> dict[str, Any]:
    res = abv_mod.eval_fp32_next_token_full(lm, W_lm, softcap, ret_pool["seqs"], PAD_ID, d10_tids, batch_size=32)
    golds = np.asarray(ret_pool["gold_tids"], dtype=np.int64)
    comps = np.asarray(ret_pool["comp_tids"], dtype=np.int64)
    forms = np.asarray(ret_pool["forms"])
    is_pri = forms == "primary"
    is_raw = forms == "raw"
    tmpls = np.asarray(ret_pool["templates"])
    by_tmpl: dict[str, dict[str, float]] = {}
    for tm in m7rg.RETGUARD_TEMPLATES:
        mp = is_pri & (tmpls == tm)
        mr = is_raw & (tmpls == tm)
        by_tmpl[tm] = {
            "pri_top1": round(float((res["top1"][mp] == golds[mp]).mean()), 6),
            "raw_top1": round(float((res["top1"][mr] == golds[mr]).mean()), 6),
        }
    return {
        "n_items": len(golds),
        "acc_all_top1": round(float((res["top1"] == golds).mean()), 6),
        "acc_pri_top1": round(float((res["top1"][is_pri] == golds[is_pri]).mean()), 6),
        "acc_raw_top1": round(float((res["top1"][is_raw] == golds[is_raw]).mean()), 6),
        "acc_pri_d10": round(float((res["d10_top1"][is_pri] == golds[is_pri]).mean()), 6),
        "acc_raw_d10": round(float((res["d10_top1"][is_raw] == golds[is_raw]).mean()), 6),
        "said_comp_pri": round(float((res["top1"][is_pri] == comps[is_pri]).mean()), 6),
        "said_comp_raw": round(float((res["top1"][is_raw] == comps[is_raw]).mean()), 6),
        "mean_d10_mass_pri": round(float(res["d10_mass"][is_pri].mean()), 5),
        "mean_d10_mass_raw": round(float(res["d10_mass"][is_raw].mean()), 5),
        "by_template": by_tmpl,
    }


# ---------------------------------------------------------------------------
# Build or Load Cached True-Fisher F_ret on Gemma UNION6 (Mixed 256/512 head_dims!)
# ---------------------------------------------------------------------------
def build_or_load_gemma_retguard_kfac(
    model: Any,
    lm: Any,
    W_lm: Any,
    softcap: float,
    ret_pool: dict[str, Any],
    untouched_ret_stats: dict[str, Any],
    dev: Any,
) -> tuple[dict[int, Any], dict[tuple[int, int], Any], dict[str, Any], str]:
    import torch
    import torch.nn.functional as F

    cache_path = w3_retguard_kfac_cache_path()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.is_file():
        pl = torch.load(cache_path, map_location="cpu", weights_only=False)
        assert pl.get("pool_sha256") == ret_pool["pool_sha256"]
        assert int(pl.get("pos_cnt", -1)) == N_RETGUARD_ITEMS
        assert int(pl.get("draw_cnt", -1)) == N_RETGUARD_ITEMS * RETGUARD_MC_SAMPLES
        assert int(pl.get("seed_retguard_mc", -1)) == SEED_W3_RETGUARD_MC
        assert pl.get("model_revision") == w3_mod.EXPECTED_REV_E2B_IT
        assert tuple((int(x[0]), int(x[1])) for x in pl["heads"]) == UNION6
        assert tuple(int(x) for x in pl["layers"]) == UNION6_LAYERS
        A_ret = {int(k): v.float().cpu() for k, v in pl["A_ret"].items()}
        G_ret = {(int(k[0]), int(k[1])): v.float().cpu() for k, v in pl["G_ret"].items()}
        D = int(lm.config.hidden_size)
        for li in UNION6_LAYERS:
            assert A_ret[li].shape == (D, D) and torch.isfinite(A_ret[li]).all()
        for (li, hi) in UNION6:
            hd = EXPECTED_HEAD_DIMS_U6[li]
            assert G_ret[(li, hi)].shape == (hd, hd) and torch.isfinite(G_ret[(li, hi)]).all()
        sha = old_s2.sha256_file(cache_path)
        meta = dict(pl["meta"])
        meta["loaded_from_cache"] = True
        return A_ret, G_ret, meta, sha

    print(
        f"[W3-RetGuard] Accumulating true-Fisher F_ret on {N_RETGUARD_ITEMS} disjoint return prompts "
        f"(Gemma UNION6, mixed 256/512 hd, MC={RETGUARD_MC_SAMPLES})...",
        flush=True,
    )
    t0 = time.time()
    D = int(lm.config.hidden_size)
    A_acc = {li: torch.zeros((D, D), dtype=torch.float64) for li in UNION6_LAYERS}
    G_acc = {(l, h): torch.zeros((EXPECTED_HEAD_DIMS_U6[l], EXPECTED_HEAD_DIMS_U6[l]), dtype=torch.float64) for l, h in UNION6}
    pos_cnt = 0
    draw_cnt = 0
    gen = torch.Generator(device=dev).manual_seed(SEED_W3_RETGUARD_MC)

    # Switch to eager attention for exact protocol parity with F_w3 (tb_mod 4D float masks + backward),
    # always restoring sdpa via try/finally!
    gp_mod.set_gemma_attn_impl(model, "eager")
    try:
        blks = tb_mod.cache_full_seq_prefix(lm, ret_pool["seqs"], START_LAYER, dev, batch_size=8)
        for blk in blks:
            M = len(blk["lens"])
            sb_t = torch.arange(M, dtype=torch.long, device=dev)
            sp_t = torch.tensor([int(lj) - 1 for lj in blk["lens"]], dtype=torch.long, device=dev)
            dq_leaves: dict[int, Any] = {}
            x_caps: dict[int, Any] = {}
            hooks = []
            for li in UNION6_LAYERS:
                def _mk(layer_i: int) -> Any:
                    def _post(_mod: Any, args: Any, out: Any) -> Any:
                        x_caps[layer_i] = args[0][sb_t, sp_t, :].detach().to(torch.float64)
                        dl = torch.zeros((M, out.shape[2]), dtype=torch.float32, device=out.device, requires_grad=True)
                        dq_leaves[layer_i] = dl
                        o2 = out.clone()
                        o2[sb_t, sp_t, :] = o2[sb_t, sp_t, :] + dl.to(out.dtype)
                        return o2
                    return _post
                hooks.append(lm.layers[li].self_attn.q_proj.register_forward_hook(_mk(li)))

            try:
                for mc in range(RETGUARD_MC_SAMPLES):
                    dq_leaves.clear()
                    x_caps.clear()
                    h_seq = tb_mod.replay_full_seq_batch(lm, blk, START_LAYER, dev)
                    hr = h_seq[sb_t, sp_t, :]
                    lg = gp_mod.apply_softcap(F.linear(hr.to(W_lm.dtype), W_lm).float(), softcap)
                    with torch.no_grad():
                        p0 = F.softmax(lg, dim=-1)
                        y_samp = torch.multinomial(p0, num_samples=1, generator=gen).squeeze(-1)
                    loss = F.cross_entropy(lg, y_samp, reduction="sum")
                    loss.backward()
                    if mc == 0:
                        for li in UNION6_LAYERS:
                            xc = x_caps[li]
                            A_acc[li] += (xc.t() @ xc).cpu()
                        pos_cnt += M
                    for li in UNION6_LAYERS:
                        hd = EXPECTED_HEAD_DIMS_U6[li]
                        g = dq_leaves[li].grad.detach().view(M, N_Q_HEADS, hd).to(torch.float64)
                        for l2, h2 in UNION6:
                            if l2 != li:
                                continue
                            gh = g[:, h2, :]
                            G_acc[(li, h2)] += (gh.t() @ gh).cpu()
                    draw_cnt += M
                    del h_seq, hr, lg, p0, y_samp, loss
            finally:
                for hk in hooks:
                    hk.remove()
                dq_leaves.clear()
                x_caps.clear()
        del blks
    finally:
        gp_mod.set_gemma_attn_impl(model, "sdpa")
    gc.collect()
    torch.cuda.empty_cache()

    assert pos_cnt == N_RETGUARD_ITEMS and draw_cnt == N_RETGUARD_ITEMS * RETGUARD_MC_SAMPLES
    A_f64 = {li: 0.5 * (A_acc[li] + A_acc[li].t()) / float(pos_cnt) for li in UNION6_LAYERS}
    G_f64 = {lh: 0.5 * (G_acc[lh] + G_acc[lh].t()) / float(draw_cnt) for lh in UNION6}

    a_traces: dict[str, float] = {}
    a_min_eigs: dict[str, float] = {}
    g_traces: dict[str, float] = {}
    g_min_eigs: dict[str, float] = {}
    for li in UNION6_LAYERS:
        assert torch.isfinite(A_f64[li]).all()
        ea = torch.linalg.eigvalsh(A_f64[li])
        mea = float(ea[0].item())
        tr_a = float(torch.trace(A_f64[li]).item())
        assert mea >= -1e-10 and tr_a > 0.0, (li, mea, tr_a)
        a_traces[f"L{li}"] = round(tr_a, 4)
        a_min_eigs[f"L{li}"] = float(f"{mea:.3e}")
    for (li, hi) in UNION6:
        hn = f"L{li}H{hi}"
        assert torch.isfinite(G_f64[(li, hi)]).all()
        eigs = torch.linalg.eigvalsh(G_f64[(li, hi)])
        me = float(eigs[0].item())
        tr_g = float(torch.trace(G_f64[(li, hi)]).item())
        assert me >= -1e-10 and tr_g > 0.0, (hn, me, tr_g)
        g_traces[hn] = float(f"{tr_g:.6e}")
        g_min_eigs[hn] = float(f"{me:.3e}")

    A_ret_f32 = {li: A_f64[li].to(torch.float32).cpu() for li in UNION6_LAYERS}
    G_ret_f32 = {lh: G_f64[lh].to(torch.float32).cpu() for lh in UNION6}
    meta = {
        "loaded_from_cache": False,
        "pos_cnt": pos_cnt,
        "draw_cnt": draw_cnt,
        "mc_samples": RETGUARD_MC_SAMPLES,
        "seed_retguard_gen": SEED_W3_RETGUARD_GEN,
        "seed_retguard_mc": SEED_W3_RETGUARD_MC,
        "pool_sha256": ret_pool["pool_sha256"],
        "untouched_retguard_stats": untouched_ret_stats,
        "A_trace_by_layer": a_traces,
        "A_min_eig_by_layer": a_min_eigs,
        "G_trace_by_head": g_traces,
        "G_min_eig_by_head": g_min_eigs,
        "build_elapsed_sec": round(time.time() - t0, 2),
    }
    old_s2.atomic_torch_save(
        cache_path,
        {
            "pool_sha256": ret_pool["pool_sha256"],
            "pos_cnt": pos_cnt,
            "draw_cnt": draw_cnt,
            "seed_retguard_mc": SEED_W3_RETGUARD_MC,
            "model_revision": w3_mod.EXPECTED_REV_E2B_IT,
            "heads": [[l, h] for (l, h) in UNION6],
            "layers": list(UNION6_LAYERS),
            "A_ret": A_ret_f32,
            "G_ret": G_ret_f32,
            "meta": meta,
        },
    )
    sha = old_s2.sha256_file(cache_path)
    del A_acc, G_acc, A_f64, G_f64
    return A_ret_f32, G_ret_f32, meta, sha


# ---------------------------------------------------------------------------
# Pre-Train Nullspace Intrusion Audit on Gemma UNION6 (Saved W3@1000 & U6B@500)
# ---------------------------------------------------------------------------
def eval_gemma_quad_cpu(
    dq_map: dict[tuple[int, int], Any],
    A_cpu: dict[int, Any],
    G_cpu: dict[tuple[int, int], Any],
) -> tuple[float, dict[str, float]]:
    import torch

    tot = 0.0
    by_h: dict[str, float] = {}
    with torch.no_grad():
        for (li, hi) in UNION6:
            dt = dq_map[(li, hi)].detach().cpu().to(torch.float64)
            v = float(tb_mod.fisher_quad_penalty(dt, G_cpu[(li, hi)].to(torch.float64), A_cpu[li].to(torch.float64)).item())
            tot += v
            by_h[f"L{li}H{hi}"] = float(f"{v:.6e}")
    return tot, by_h


def run_gemma_nullspace_intrusion_audit(
    A_w3_f32: dict[int, Any],
    G_w3_f32: dict[tuple[int, int], Any],
    A_ret_f32: dict[int, Any],
    G_ret_f32: dict[tuple[int, int], Any],
    mu_kfac: float,
    mu_ret: float,
    saved_deltas: dict[str, dict[tuple[int, int], Any]],
    hidden_size: int,
) -> dict[str, Any]:
    import torch

    g_pr = torch.Generator(device="cpu").manual_seed(SEED_W3_RETGUARD_PROBE)
    raw_probe = {
        (li, hi): torch.randn((EXPECTED_HEAD_DIMS_U6[li], hidden_size), generator=g_pr, dtype=torch.float32)
        for (li, hi) in UNION6
    }
    nrm = math.sqrt(sum(float(v.pow(2).sum().item()) for v in raw_probe.values()))
    unit_probe = {lh: v / nrm for lh, v in raw_probe.items()}

    def _score(dq_map: dict[tuple[int, int], Any]) -> tuple[dict[str, Any], float]:
        dl2 = math.sqrt(sum(float(v.detach().cpu().float().pow(2).sum().item()) for v in dq_map.values()))
        fp_w3, fp_w3_h = eval_gemma_quad_cpu(dq_map, A_w3_f32, G_w3_f32)
        fp_ret, fp_ret_h = eval_gemma_quad_cpu(dq_map, A_ret_f32, G_ret_f32)
        ratio = fp_ret / max(fp_w3, 1e-30)
        rec = {
            "delta_l2": round(dl2, 5),
            "fp_w3": float(f"{fp_w3:.6e}"),
            "fp_ret": float(f"{fp_ret:.6e}"),
            "fp_w3_by_head": fp_w3_h,
            "fp_ret_by_head": fp_ret_h,
            "ratio_ret_over_w3": float(f"{ratio:.6e}"),
            "weighted_mu_ret_over_mu_w3": float(f"{(mu_ret * fp_ret) / max(mu_kfac * fp_w3, 1e-30):.6e}"),
        }
        return rec, ratio

    pr_rec, pr_r = _score(unit_probe)
    out: dict[str, Any] = {"unit_norm_random_probe": pr_rec}
    for name, dq in saved_deltas.items():
        sc, sc_r = _score(dq)
        sc["intrusion_mult_ret_vs_w3"] = round(sc_r / max(pr_r, 1e-30), 2)
        out[name] = sc
    return out


# ---------------------------------------------------------------------------
# Checkpoint Resume Guard & Additive 2-Term K-FAC Trainer on Gemma UNION6
# ---------------------------------------------------------------------------
def try_resume_w3_retguard_ckpts(
    p500: Path,
    p1000: Path,
    seed: int,
    rng_seed: int,
    arm_tag: str,
    lr_peak: float,
    mu_kfac: float,
    mu_ret: float,
    w3_kfac_sha: str,
    ret_kfac_sha: str,
    hidden_size: int = 1536,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    import torch

    if not (p500.is_file() and p1000.is_file()):
        return None
    itm_mod.assert_q_row_only(p500, UNION6, EXPECTED_U6_PARAMS)
    itm_mod.assert_q_row_only(p1000, UNION6, EXPECTED_U6_PARAMS)
    d5, m5, _ = d0_mod.load_delta_dq(p500)
    d10, m10, _ = d0_mod.load_delta_dq(p1000)
    for dq_m, tm, exp_step in ((d5, m5, EARLY_STEP), (d10, m10, DEFAULT_STEPS)):
        assert tuple(sorted(dq_m.keys())) == tuple(sorted(UNION6))
        assert tuple((int(x[0]), int(x[1])) for x in tm.get("heads", [])) == UNION6
        assert tm.get("arm_base") == arm_tag
        assert int(tm.get("seed", -1)) == seed
        assert int(tm.get("rng_seed", -1)) == rng_seed
        assert int(tm.get("checkpoint_step", -1)) == exp_step
        assert abs(float(tm.get("lr_peak", -1.0)) - lr_peak) < 1e-12
        assert abs(float(tm.get("mu", -1.0)) - mu_kfac) < 1e-9
        assert abs(float(tm.get("mu_ret", -1.0)) - mu_ret) < 1e-9
        assert tm.get("w3_kfac_sha256") == w3_kfac_sha
        assert tm.get("retguard_kfac_sha256") == ret_kfac_sha
        for (li, hi) in UNION6:
            assert dq_m[(li, hi)].shape == (EXPECTED_HEAD_DIMS_U6[li], hidden_size) and torch.isfinite(dq_m[(li, hi)]).all()
    tm5 = dict(m5)
    tm10 = dict(m10)
    tm5["resumed_from_verified_ckpts"] = True
    tm10["resumed_from_verified_ckpts"] = True
    return tm5, tm10


def train_one_seed_gemma_retguard(
    arm_tag: str,
    seed: int,
    rng_seed: int,
    tr_ids: list[list[int]],
    tr_ans: list[int],
    A_w3_cpu: dict[int, Any],
    G_w3_cpu: dict[tuple[int, int], Any],
    A_ret_cpu: dict[int, Any],
    G_ret_cpu: dict[tuple[int, int], Any],
    w3_kfac_sha: str,
    ret_kfac_sha: str,
    lr_peak: float,
    mu_kfac: float,
    mu_ret: float,
    lm: Any,
    W_lm: Any,
    softcap: float,
    orig_snap: dict[str, Any],
    p500: Path,
    p1000: Path,
    dev: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch
    import torch.nn.functional as F

    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    torch.manual_seed(rng_seed)
    rng = np.random.default_rng(rng_seed)
    n_tr = len(tr_ids)
    lk_perm = rng.permutation(n_tr)
    lk_ptr = 0

    A_w3_g = {li: (0.5 * (A_w3_cpu[li] + A_w3_cpu[li].t())).to(device=dev, dtype=torch.float32) for li in UNION6_LAYERS}
    G_w3_g = {lh: (0.5 * (G_w3_cpu[lh] + G_w3_cpu[lh].t())).to(device=dev, dtype=torch.float32) for lh in UNION6}
    A_ret_g = {li: (0.5 * (A_ret_cpu[li] + A_ret_cpu[li].t())).to(device=dev, dtype=torch.float32) for li in UNION6_LAYERS}
    G_ret_g = {lh: (0.5 * (G_ret_cpu[lh] + G_ret_cpu[lh].t())).to(device=dev, dtype=torch.float32) for lh in UNION6}

    ta = time.time()
    torch.cuda.reset_peak_memory_stats(dev)
    tm5: dict[str, Any] = {}
    tm10: dict[str, Any] = {}
    hist: list[dict[str, Any]] = []

    def _save_ckpt(cur_step: int, sp_obj: dict[str, Any], path_out: Path) -> dict[str, Any]:
        dq_out: dict[str, Any] = {}
        sq_sum = 0.0
        fp_w3_p = 0.0
        fp_ret_p = 0.0
        per_h_l2: dict[str, float] = {}
        with torch.no_grad():
            for (li, hi), prm in sorted(sp_obj["dq"].items()):
                dt_g = prm.detach().to(torch.float32)
                fp_w3_p += float(tb_mod.fisher_quad_penalty(dt_g, G_w3_g[(li, hi)], A_w3_g[li]).item())
                fp_ret_p += float(tb_mod.fisher_quad_penalty(dt_g, G_ret_g[(li, hi)], A_ret_g[li]).item())
                dt = dt_g.cpu().clone()
                hs = float((dt * dt).sum().item())
                sq_sum += hs
                per_h_l2[f"L{li}H{hi}"] = round(math.sqrt(hs), 6)
                dq_out[f"{li}:{hi}"] = dt
        tm = {
            "arm_base": arm_tag,
            "arm_name": f"{arm_tag}_step{cur_step}",
            "seed": seed,
            "rng_seed": rng_seed,
            "checkpoint_step": cur_step,
            "total_schedule_steps": DEFAULT_STEPS,
            "lr_peak": lr_peak,
            "mu": mu_kfac,
            "mu_ret": mu_ret,
            "w3_kfac_sha256": w3_kfac_sha,
            "retguard_kfac_sha256": ret_kfac_sha,
            "heads": [[li, hi] for li, hi in UNION6],
            "n_trainable": sum(int(p.numel()) for p in sp_obj["params"]),
            "delta_l2": round(math.sqrt(sq_sum), 6),
            "per_head_l2": per_h_l2,
            "fp_w3_post": float(f"{fp_w3_p:.6e}"),
            "fp_ret_post": float(f"{fp_ret_p:.6e}"),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3), 2),
            "elapsed_train_sec": round(time.time() - ta, 2),
            "resumed_from_verified_ckpts": False,
            "history": list(hist),
        }
        old_s2.atomic_torch_save(
            path_out,
            {"dq": dq_out, "heads": [[li, hi] for li, hi in UNION6], "q_heads": [[li, hi] for li, hi in UNION6], "meta_json": json.dumps(tm)},
        )
        return tm

    with old_s2.sparse_gemma_patch_any_hd(lm, list(UNION6), dev) as sp:
        n_trainable = sum(int(p.numel()) for p in sp["params"])
        assert n_trainable == EXPECTED_U6_PARAMS, (n_trainable, EXPECTED_U6_PARAMS)

        # Exact 0.0 step-0 zero-delta invariance check
        with torch.inference_mode():
            tb, tab = gp_mod.make_padded_batch(tr_ids[:2], PAD_ID, dev)
            sp["enabled"] = False
            h0 = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
            sp["enabled"] = True
            h1 = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
            assert float((h1 - h0).abs().max().item()) == 0.0
            del tb, tab, h0, h1

        opt = torch.optim.AdamW(sp["params"], lr=lr_peak, weight_decay=gp_mod.WEIGHT_DECAY)
        for step in range(1, DEFAULT_STEPS + 1):
            cur_lr = w2_mod.cosine_lr_at_step(step, DEFAULT_STEPS) * (lr_peak / w3_mod.FROZEN_LR)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            s_ce = 0.0
            for _ga in range(gp_mod.GRAD_ACCUM):
                if lk_ptr + gp_mod.LOOKUP_MB > n_tr:
                    lk_perm = rng.permutation(n_tr)
                    lk_ptr = 0
                bi_idx = lk_perm[lk_ptr : lk_ptr + gp_mod.LOOKUP_MB].tolist()
                lk_ptr += gp_mod.LOOKUP_MB
                seqs_l = [tr_ids[g] for g in bi_idx]
                inp_l, att_l = gp_mod.make_padded_batch(seqs_l, PAD_ID, dev)
                lp_l = torch.tensor([len(s) - 1 for s in seqs_l], dtype=torch.long, device=dev)
                ans_t = torch.tensor([tr_ans[g] for g in bi_idx], dtype=torch.long, device=dev)

                sp["enabled"] = True
                hs_l = lm(input_ids=inp_l, attention_mask=att_l, use_cache=False).last_hidden_state
                h_r = hs_l[torch.arange(gp_mod.LOOKUP_MB, device=dev), lp_l, :]
                lg_r = gp_mod.apply_softcap(F.linear(h_r.to(W_lm.dtype), W_lm).float(), softcap)
                l_ce = F.cross_entropy(lg_r, ans_t)
                s_ce += float(l_ce.item()) / float(gp_mod.GRAD_ACCUM)
                (l_ce / float(gp_mod.GRAD_ACCUM)).backward()
                del inp_l, att_l, lp_l, ans_t, hs_l, h_r, lg_r, l_ce

            fp_w3_t = torch.zeros((), dtype=torch.float32, device=dev)
            fp_ret_t = torch.zeros((), dtype=torch.float32, device=dev)
            for lh in UNION6:
                dt = sp["dq"][lh]
                fp_w3_t = fp_w3_t + tb_mod.fisher_quad_penalty(dt, G_w3_g[lh], A_w3_g[lh[0]])
                fp_ret_t = fp_ret_t + tb_mod.fisher_quad_penalty(dt, G_ret_g[lh], A_ret_g[lh[0]])
            fp_w3_v = float(fp_w3_t.item())
            fp_ret_v = float(fp_ret_t.item())
            loss_pen = (float(mu_kfac) * fp_w3_t) + (float(mu_ret) * fp_ret_t)
            loss_pen.backward()
            del fp_w3_t, fp_ret_t, loss_pen

            gnorm = float(torch.nn.utils.clip_grad_norm_(sp["params"], gp_mod.GRAD_CLIP).item())
            assert math.isfinite(s_ce) and math.isfinite(fp_w3_v) and math.isfinite(fp_ret_v) and math.isfinite(gnorm)
            opt.step()

            if step in (1, 50, 100, 250, 500, 700, 1000):
                with torch.no_grad():
                    dl2 = math.sqrt(sum(float(sp["dq"][lh].detach().float().pow(2).sum().item()) for lh in UNION6))
                row = {
                    "step": step, "lr": round(cur_lr, 8), "loss_ce": round(s_ce, 5),
                    "mu_w3_pre": round(float(mu_kfac) * fp_w3_v, 5),
                    "mu_ret_pre": round(float(mu_ret) * fp_ret_v, 5),
                    "fp_w3": float(f"{fp_w3_v:.6e}"), "fp_ret": float(f"{fp_ret_v:.6e}"),
                    "dq_l2": round(dl2, 5), "gnorm_raw": round(gnorm, 4),
                }
                hist.append(row)
                print(
                    f"    [{arm_tag} s{seed} step {step:4d}] ce={s_ce:.4f} mu_w3={row['mu_w3_pre']:.4f} "
                    f"mu_ret={row['mu_ret_pre']:.4f} fp_ret={fp_ret_v:.2e} ||dQ||={dl2:.3f} gnorm={gnorm:.2f}",
                    flush=True,
                )

            if step == EARLY_STEP:
                tm5 = _save_ckpt(EARLY_STEP, sp, p500)
            elif step == DEFAULT_STEPS:
                tm10 = _save_ckpt(DEFAULT_STEPS, sp, p1000)
        del opt

    del A_w3_g, G_w3_g, A_ret_g, G_ret_g, sp
    old_s2.restore_q_weights_any_hd(lm, orig_snap)
    assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True
    gc.collect()
    torch.cuda.empty_cache()
    itm_mod.assert_q_row_only(p500, UNION6, EXPECTED_U6_PARAMS)
    itm_mod.assert_q_row_only(p1000, UNION6, EXPECTED_U6_PARAMS)
    return tm5, tm10


# ---------------------------------------------------------------------------
# CPU Self-Test (--mode self_test)
# ---------------------------------------------------------------------------
def run_self_test(mu_ret: float, lr_peak: float, seed: int, report_path: Path) -> None:
    import torch
    from transformers import AutoTokenizer

    assert seed in w3_mod.SEEDS_3
    assert w3_mod.REV_E2B_IT == w3_mod.EXPECTED_REV_E2B_IT
    assert math.isfinite(mu_ret) and mu_ret >= 0.0 and math.isfinite(lr_peak) and lr_peak > 0.0
    assert "paper" not in report_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    if platform.system() == "Linux":
        assert w3s_mod.assert_gpu_power_cap_le_300w(300.01) <= 300.01

    w3_dir = w3_mod.default_out_dir()
    w3_kfac_p = w3_dir / "kfac_w3_bigchat_1024_union6.pt"
    assert w3_kfac_p.is_file() and old_s2.sha256_file(w3_kfac_p) == w3_mod.FROZEN_2016E50_KFAC_SHA
    assert (w3_dir / f"delta_{w3_mod.GROUP_NAME}_s{seed}.pt").is_file()

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / w3_mod.REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    assert int(gtok.bos_token_id) == BOS_ID and int(gtok.pad_token_id) == PAD_ID
    inp = w3_mod._build_all_cpu_inputs(gtok, qtok)
    ret_pool = build_gemma_retguard_160_pool(gtok, inp["d10_tids"])
    ov = verify_gemma_retguard_zero_overlap(ret_pool, inp)
    assert ov["eval_seq_overlap"] == 0 and ov["item_v_canonical_template_overlap"] == 0

    # Analytic 2-term K-FAC autograd parity test (mixed hd=256 and hd=512!)
    rng = torch.Generator().manual_seed(99)
    for hd in (256, 512):
        dq = torch.randn(hd, 64, generator=rng, dtype=torch.float32, requires_grad=True)
        M1, N1 = torch.randn(hd, 8, generator=rng), torch.randn(64, 8, generator=rng)
        M2, N2 = torch.randn(hd, 8, generator=rng), torch.randn(64, 8, generator=rng)
        G1, A1, G2, A2 = M1 @ M1.T, N1 @ N1.T, M2 @ M2.T, N2 @ N2.T
        loss2 = DEFAULT_MU_KFAC * tb_mod.fisher_quad_penalty(dq, G1, A1) + max(1.0, mu_ret) * tb_mod.fisher_quad_penalty(dq, G2, A2)
        g_auto = torch.autograd.grad(loss2, dq)[0]
        with torch.no_grad():
            g_ana = DEFAULT_MU_KFAC * (G1 @ dq @ A1) + max(1.0, mu_ret) * (G2 @ dq @ A2)
            rel_err = float((g_auto - g_ana).abs().max().item() / max(float(g_ana.abs().max().item()), 1e-12))
        assert rel_err < 1e-5, (hd, rel_err)

    # Round-trip save -> resume guard unit test (matching d0_mod.load_delta_dq 3-tuple + assert_q_row_only!)
    arm_tag = f"W3_RETGUARD_{format_mu_tag('mr', mu_ret)}"
    rng_seed = int(v0935.SEED_TRAIN_BASE_BROAD + seed)
    synth_dq = {f"{li}:{hi}": torch.zeros((EXPECTED_HEAD_DIMS_U6[li], 1536), dtype=torch.float32) for li, hi in UNION6}
    with tempfile.TemporaryDirectory() as td:
        p5, p10 = Path(td) / "step500.pt", Path(td) / "step1000.pt"
        for tp, stp in ((p5, EARLY_STEP), (p10, DEFAULT_STEPS)):
            tm = {
                "arm_base": arm_tag, "arm_name": f"{arm_tag}_step{stp}", "seed": seed, "rng_seed": rng_seed,
                "checkpoint_step": stp, "total_schedule_steps": DEFAULT_STEPS, "lr_peak": lr_peak,
                "mu": DEFAULT_MU_KFAC, "mu_ret": mu_ret, "w3_kfac_sha256": "w3sha", "retguard_kfac_sha256": "rsha",
                "heads": [[li, hi] for li, hi in UNION6], "n_trainable": EXPECTED_U6_PARAMS, "history": [],
            }
            old_s2.atomic_torch_save(
                tp, {"dq": synth_dq, "heads": [[li, hi] for li, hi in UNION6], "q_heads": [[li, hi] for li, hi in UNION6], "meta_json": json.dumps(tm)}
            )
        assert try_resume_w3_retguard_ckpts(
            p5, p10, seed, rng_seed, arm_tag, lr_peak, DEFAULT_MU_KFAC, mu_ret, "w3sha", "rsha"
        ) is not None
        caught = False
        try:
            try_resume_w3_retguard_ckpts(
                p5, p10, seed, rng_seed, arm_tag, lr_peak, DEFAULT_MU_KFAC, mu_ret + 1.0, "w3sha", "rsha"
            )
        except AssertionError:
            caught = True
        assert caught

    kv14_mod._assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), "w3_retguard_self_script")
    kv14_mod._assert_no_privacy_leak(json.dumps(ov), "w3_retguard_self_audit")
    print(
        f"SELF_TEST_OK: Item W3-RetGuard (Gemma UNION6, mu_ret={mu_ret}, s{seed}) | "
        f"160 RETGUARD (80 pri + 80 raw, 100% Gemma digit parity, 0 overlap), W3 K-FAC SHA verified, "
        f"mixed 256/512 K-FAC autograd + resume guard OK | privacy clean.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main Run (--mode run)
# ---------------------------------------------------------------------------
def run_all(mu_ret: float, lr_peak: float, seed: int, report_path: Path) -> None:
    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    assert seed in w3_mod.SEEDS_3 and w3_mod.REV_E2B_IT == w3_mod.EXPECTED_REV_E2B_IT
    assert math.isfinite(mu_ret) and mu_ret >= 0.0 and math.isfinite(lr_peak) and lr_peak > 0.0
    assert platform.system() == "Linux" and torch.cuda.is_available()
    assert "paper" not in report_path.resolve().parts, "HARD_BLOCK: zero paper/ writes allowed!"
    pwr_cap = w3s_mod.assert_gpu_power_cap_le_300w(300.01)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    w3_dir = w3_mod.default_out_dir()
    w3_kfac_p = w3_dir / "kfac_w3_bigchat_1024_union6.pt"
    w3_kfac_sha = old_s2.sha256_file(w3_kfac_p)
    assert w3_kfac_sha == w3_mod.FROZEN_2016E50_KFAC_SHA
    kf_obj = torch.load(w3_kfac_p, map_location="cpu", weights_only=True)
    A_w3_f32 = {li: kf_obj["A_all"][str(li)].to(torch.float32).cpu() for li in UNION6_LAYERS}
    G_w3_f32 = {(l, h): kf_obj["G_all"][f"{l}:{h}"].to(torch.float32).cpu() for l, h in UNION6}
    del kf_obj

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / w3_mod.REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    assert int(gtok.bos_token_id) == BOS_ID and int(gtok.pad_token_id) == PAD_ID
    inp = w3_mod._build_all_cpu_inputs(gtok, qtok)
    ret_pool = build_gemma_retguard_160_pool(gtok, inp["d10_tids"])
    ov_audit = verify_gemma_retguard_zero_overlap(ret_pool, inp)

    # Load saved W3@1000 (s101..s103) & U6B@500 (s101) deltas for pre-train nullspace intrusion audit
    saved_deltas: dict[str, dict[tuple[int, int], Any]] = {}
    w3_same_seed_p = w3_dir / f"delta_{w3_mod.GROUP_NAME}_s{seed}.pt"
    for s_chk in w3_mod.SEEDS_3:
        dp = w3_dir / f"delta_{w3_mod.GROUP_NAME}_s{s_chk}.pt"
        if dp.is_file():
            dq_u, _, _ = d0_mod.load_delta_dq(dp)
            saved_deltas[f"w3_unguarded_s{s_chk}_step1000"] = dq_u
    u6b_s101_p = inp["up_iw"]["u6b_delta_paths"][101]
    if u6b_s101_p.is_file():
        dq_u6, _, _ = d0_mod.load_delta_dq(u6b_s101_p)
        saved_deltas["u6b_s101_step500"] = dq_u6
    assert w3_same_seed_p.is_file()

    print(f"[W3-RetGuard] Loading Gemma-4-E2B-it via gc_mod.load_base_model (bf16, sdpa, pwr_cap={pwr_cap:.1f}W)...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    del p
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    sc_val = float(softcap)
    assert abs(sc_val - 30.0) < 1e-6, sc_val
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, UNION6_LAYERS)

    # Untouched RETGUARD_160 gate (Gemma-4-E2B-it is 0.975 pri / 0.7375 raw / 0.85625 all, d10_mass > 0.997)
    ret_eval_base = eval_gemma_retguard_160(lm, W_lm, sc_val, ret_pool, inp["d10_tids"])
    print(f"[W3-RetGuard] Untouched RETGUARD_160: {ret_eval_base}", flush=True)
    assert (
        ret_eval_base["acc_pri_top1"] >= 0.90
        and ret_eval_base["acc_raw_top1"] >= 0.70
        and ret_eval_base["acc_all_top1"] >= 0.85
        and ret_eval_base["mean_d10_mass_pri"] >= 0.95
        and ret_eval_base["mean_d10_mass_raw"] >= 0.95
    ), ret_eval_base

    # Build/load F_ret (eager attention parity with F_w3!) & run pre-train nullspace intrusion audit!
    A_ret_f32, G_ret_f32, ret_kfac_meta, ret_kfac_sha = build_or_load_gemma_retguard_kfac(
        model, lm, W_lm, sc_val, ret_pool, ret_eval_base, dev
    )
    nullspace_audit = run_gemma_nullspace_intrusion_audit(
        A_w3_f32, G_w3_f32, A_ret_f32, G_ret_f32,
        DEFAULT_MU_KFAC, mu_ret, saved_deltas, int(lm.config.hidden_size),
    )
    print(f"[W3-RetGuard] Pre-train F_ret audit: {json.dumps(nullspace_audit, allow_nan=False)}", flush=True)

    # Prepare eval inputs (WEAK-8 + cost_bars + Item V pri/raw + WT2 + chat50)
    records = inp["records"]
    slice_indices = inp["slice_indices"]
    all_cls = inp["all_cls"]
    ans_arr = inp["ans_arr"]
    cmp_arr = inp["cmp_arr"]
    mid_arr = inp["mid_arr"]
    d10_tids = inp["d10_tids"]
    d10_set = set(d10_tids)
    pri_ids = [r["ids_pri"] for r in records]
    raw_ids = [r["ids_raw"] for r in records]
    v_items = inp["v_items"]
    cix = inp["cix"]
    v_pri = [g1_mod.encode_primary(gtok, it["raw_prompt"]) for it in v_items]
    v_raw = [g1_mod.encode_raw(gtok, it["raw_prompt"]) for it in v_items]
    v_ans = np.asarray([d10_tids[int(it["ans_str"])] for it in v_items], dtype=np.int64)
    wt2_raw, wt2_bos = w2_mod._build_wt2_chunks(gtok)

    cc_0, ref_chat_cache = g2s1_mod.eval_chat_cost_50(model, lm, W_lm, sc_val, gtok, inp["chat50_ids"], dev, None)
    assert cc_0["replies_sha256"] == inp["up_iw"]["chat_rec"]["chat_cost_50"]["replies_sha256"]
    u_wt2_bos = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, sc_val, wt2_bos, 64))
    u_wt2_raw = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, sc_val, wt2_raw, 64))

    def _eval_full_gemma(tag: str, dp: Path | None) -> tuple[dict[str, Any], np.ndarray, dict[str, np.ndarray]]:
        if dp is not None:
            old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
            assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, list(UNION6))["untargeted_q_o_and_donor_k_exact_match"] is True
        else:
            old_s2.restore_q_weights_any_hd(lm, orig_snap)
            assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True

        t1_p, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, sc_val, pri_ids, PAD_ID, all_cls, batch_size=32)
        t1_r, _ = gp_mod.eval_fp32_readout_batched(lm, W_lm, sc_val, raw_ids, PAD_ID, all_cls, batch_size=32)
        sc_p = w2_mod._summarize_synthetic_top1(t1_p, records, slice_indices, ans_arr, cmp_arr, mid_arr, d10_set)
        sc_r = w2_mod._summarize_synthetic_top1(t1_r, records, slice_indices, ans_arr, cmp_arr, mid_arr, d10_set)
        vp = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, v_pri, PAD_ID, d10_tids, batch_size=32)
        vr = abv_mod.eval_fp32_next_token_full(lm, W_lm, sc_val, v_raw, PAD_ID, d10_tids, batch_size=32)
        rt = eval_gemma_retguard_160(lm, W_lm, sc_val, ret_pool, d10_tids)
        wb = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, sc_val, wt2_bos, 64))
        wr = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, sc_val, wt2_raw, 64))
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        assert old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, [])["untargeted_q_o_and_donor_k_exact_match"] is True

        v_sum = {"primary": {}, "raw": {}}
        for fm, rdict in (("primary", vp), ("raw", vr)):
            for sk in ("V:T1_table_near", "V:T2_table_markdown", "V:T3_table_csv", "V:K1_kv_set_log",
                       "V:S1_scope_shapes", "V:S2_scope_contrast", "V:S2_global", "V:S2_no_global",
                       "V:S3_scope_return", "V:T1_T2_pooled", "V:ALL_7_pooled"):
                if sk in cix:
                    ix = cix[sk]
                    v_sum[fm][sk] = round(float((rdict["top1"][ix] == v_ans[ix]).mean()), 6)
        ag_p = v0935.compute_aggregates(sc_p)
        ag_r = v0935.compute_aggregates(sc_r)
        rec = {
            "tag": tag,
            "weak8_pri": round(float(ag_p["WEAK_8"]), 6),
            "weak8_raw": round(float(ag_r["WEAK_8"]), 6),
            "table_rows_2_pri": round(0.5 * (sc_p[w3_mod.TABLE_2_CELLS[0]]["acc"] + sc_p[w3_mod.TABLE_2_CELLS[1]]["acc"]), 6),
            "scope_V1_pri": round(float(sc_p["scope_V1:py_nocmt"]["acc"]), 6),
            "alias_chain_A_pri": round(float(sc_p["c2:alias_chain:A"]["acc"]), 6),
            "alias_chain_B_pri": round(float(sc_p["c2:alias_chain:B"]["acc"]), 6),
            "d_wt2_bos_nll": round(wb - u_wt2_bos, 6),
            "d_wt2_raw_nll": round(wr - u_wt2_raw, 6),
            "item_v": v_sum,
            "retguard_160": rt,
            "primary_cells": sc_p,
        }
        return rec, t1_p.astype(np.int64), {"pri": vp["top1"].astype(np.int64), "raw": vr["top1"].astype(np.int64)}

    ev_base, _, _ = _eval_full_gemma("UNTOUCHED", None)
    ev_w3_u, pr_w3_u, v_w3_u = _eval_full_gemma(f"W3_UNGUARDED_s{seed}", w3_same_seed_p)

    # Train (or resume verified) additive Gemma UNION6 + F_ret
    arm_tag = f"W3_RETGUARD_{format_mu_tag('mr', mu_ret)}"
    cdir = run_ckpt_dir(mu_ret, lr_peak, seed)
    cdir.mkdir(parents=True, exist_ok=True)
    p500, p1000 = cdir / "step500.pt", cdir / "step1000.pt"
    rng_seed = int(v0935.SEED_TRAIN_BASE_BROAD + seed)

    resumed = try_resume_w3_retguard_ckpts(
        p500, p1000, seed, rng_seed, arm_tag, lr_peak, DEFAULT_MU_KFAC, mu_ret,
        w3_kfac_sha, ret_kfac_sha, hidden_size=int(lm.config.hidden_size),
    )
    if resumed is not None:
        print(f"[W3-RetGuard] Resuming verified checkpoints from {cdir.name}...", flush=True)
        tm5, tm10 = resumed
    else:
        assert not p500.exists() and not p1000.exists(), (
            f"Refusing overwrite of partial checkpoints: p500={p500.exists()}, p1000={p1000.exists()}"
        )
        print(f"[W3-RetGuard] Training {arm_tag} s{seed} (lr={lr_peak:.1e}, mu={DEFAULT_MU_KFAC}, mu_ret={mu_ret})...", flush=True)
        tm5, tm10 = train_one_seed_gemma_retguard(
            arm_tag, seed, rng_seed, inp["tr_ids"], inp["tr_ans"],
            A_w3_f32, G_w3_f32, A_ret_f32, G_ret_f32, w3_kfac_sha, ret_kfac_sha,
            lr_peak, DEFAULT_MU_KFAC, mu_ret, lm, W_lm, sc_val, orig_snap, p500, p1000, dev,
        )

    ev_500, _, _ = _eval_full_gemma(f"{arm_tag}_s{seed}_step500", p500)
    ev_1000, pr_1000, v_1000 = _eval_full_gemma(f"{arm_tag}_s{seed}_step1000", p1000)

    cb_w3_u = v0935.evaluate_cost_bars(ev_base["primary_cells"], [ev_w3_u["primary_cells"]], [ev_w3_u["d_wt2_bos_nll"]], u_wt2_bos)
    cb_500 = v0935.evaluate_cost_bars(ev_base["primary_cells"], [ev_500["primary_cells"]], [ev_500["d_wt2_bos_nll"]], u_wt2_bos)
    cb_1000 = v0935.evaluate_cost_bars(ev_base["primary_cells"], [ev_1000["primary_cells"]], [ev_1000["d_wt2_bos_nll"]], u_wt2_bos)

    # Phase B: Exact IEEE fp32 chat50 KL + id48 (89851fa protocol, L15 tail)
    print("[W3-RetGuard] Phase B: Exact IEEE fp32 L15-tail chat50 KL & id48...", flush=True)
    fp32_ctx = c50_mod.build_chat50_fp32_context(
        model, lm, W_lm, sc_val, gtok, inp["chat50_ids"], ref_chat_cache, UNION6_LAYERS, START_LAYER, dev, batch_size=10
    )
    zc = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, {}, dev, scale=0.0)
    assert zc["mean_kl_first32_full_vocab"] == 0.0 and zc["frac_identical_tok_seq_48"] == 1.0
    dq_w3_u, _, _ = d0_mod.load_delta_dq(w3_same_seed_p)
    dq_500, _, _ = d0_mod.load_delta_dq(p500)
    dq_1000, _, _ = d0_mod.load_delta_dq(p1000)
    kl_w3_u = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dq_w3_u, dev, scale=1.0)
    kl_500 = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dq_500, dev, scale=1.0)
    kl_1000 = c50_mod.eval_chat50_fp32_cached(fp32_ctx, lm, dq_1000, dev, scale=1.0)
    c50_mod.release_chat50_fp32_context(fp32_ctx)
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    del fp32_ctx, ref_chat_cache, model, lm, W_lm, _layers, _norm, lm_head, orig_snap
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    res_mb = round(torch.cuda.memory_allocated(dev) / (1024.0 ** 2), 2)
    assert res_mb < 128.0

    # Paired 10k item bootstrap vs W3 unguarded same seed!
    w8_ix = np.concatenate([np.asarray(slice_indices[c], dtype=np.int64) for c in v0935.WEAK_8_CELLS])
    acB_ix = np.asarray(slice_indices["c2:alias_chain:B"], dtype=np.int64)
    s3_ix = cix["V:S3_scope_return"]
    s1_ix = cix["V:S1_scope_shapes"]
    t12_ix = cix["V:T1_T2_pooled"]
    all7_ix = cix["V:ALL_7_pooled"]
    paired_vs_w3 = {
        "WEAK8_pri": opt_a.paired_item_bootstrap_diff((pr_1000[w8_ix] == ans_arr[w8_ix]).astype(np.float64)[None, :], (pr_w3_u[w8_ix] == ans_arr[w8_ix]).astype(np.float64)[None, :], BOOT_SEED_W3_RETGUARD),
        "alias_chain_B_pri": opt_a.paired_item_bootstrap_diff((pr_1000[acB_ix] == ans_arr[acB_ix]).astype(np.float64)[None, :], (pr_w3_u[acB_ix] == ans_arr[acB_ix]).astype(np.float64)[None, :], BOOT_SEED_W3_RETGUARD + 1),
        "V:S3_pri": opt_a.paired_item_bootstrap_diff((v_1000["pri"][s3_ix] == v_ans[s3_ix]).astype(np.float64)[None, :], (v_w3_u["pri"][s3_ix] == v_ans[s3_ix]).astype(np.float64)[None, :], BOOT_SEED_W3_RETGUARD + 2),
        "V:S3_raw": opt_a.paired_item_bootstrap_diff((v_1000["raw"][s3_ix] == v_ans[s3_ix]).astype(np.float64)[None, :], (v_w3_u["raw"][s3_ix] == v_ans[s3_ix]).astype(np.float64)[None, :], BOOT_SEED_W3_RETGUARD + 3),
        "V:S1_pri": opt_a.paired_item_bootstrap_diff((v_1000["pri"][s1_ix] == v_ans[s1_ix]).astype(np.float64)[None, :], (v_w3_u["pri"][s1_ix] == v_ans[s1_ix]).astype(np.float64)[None, :], BOOT_SEED_W3_RETGUARD + 4),
        "V:T1_T2_pri": opt_a.paired_item_bootstrap_diff((v_1000["pri"][t12_ix] == v_ans[t12_ix]).astype(np.float64)[None, :], (v_w3_u["pri"][t12_ix] == v_ans[t12_ix]).astype(np.float64)[None, :], BOOT_SEED_W3_RETGUARD + 5),
        "V:ALL_7_pri": opt_a.paired_item_bootstrap_diff((v_1000["pri"][all7_ix] == v_ans[all7_ix]).astype(np.float64)[None, :], (v_w3_u["pri"][all7_ix] == v_ans[all7_ix]).astype(np.float64)[None, :], BOOT_SEED_W3_RETGUARD + 6),
        "V:ALL_7_raw": opt_a.paired_item_bootstrap_diff((v_1000["raw"][all7_ix] == v_ans[all7_ix]).astype(np.float64)[None, :], (v_w3_u["raw"][all7_ix] == v_ans[all7_ix]).astype(np.float64)[None, :], BOOT_SEED_W3_RETGUARD + 7),
    }

    # Drop verbose primary_cells dict before dumping clean summary report
    for ev_d in (ev_base, ev_w3_u, ev_500, ev_1000):
        ev_d.pop("primary_cells", None)

    report = {
        "schema": "exploratory_gemma4_e2b_it_item_w3_retguard_v1",
        "experiment": f"Item W3-RetGuard ({arm_tag}, s{seed})",
        "model_id": "google/gemma-4-E2B-it",
        "model_revision": w3_mod.EXPECTED_REV_E2B_IT,
        "zero_text_stored": True,
        "hardware_and_safety": {
            "gpu_power_cap_w": pwr_cap,
            "tf32_enabled": False,
            "residual_vram_mb_post_unload": res_mb,
            "total_elapsed_sec": round(time.time() - t0, 2),
        },
        "config": {
            "arm_tag": arm_tag,
            "heads": [f"L{l}H{h}" for l, h in UNION6],
            "n_params": EXPECTED_U6_PARAMS,
            "mix": "w3_varied_9600_unchanged_zero_return_task_training",
            "w3_kfac_sha256": w3_kfac_sha,
            "retguard_kfac_sha256": ret_kfac_sha,
            "lr_peak": lr_peak,
            "mu_kfac": DEFAULT_MU_KFAC,
            "mu_ret": mu_ret,
            "steps": DEFAULT_STEPS,
            "seed": seed,
            "chat50_ref_sha256": cc_0["replies_sha256"],
            "ckpt_500_sha256": old_s2.sha256_file(p500),
            "ckpt_1000_sha256": old_s2.sha256_file(p1000),
        },
        "retguard_pool_and_kfac": {
            "disjointness_audit": ret_pool["disjointness_audit"],
            "zero_overlap_audit": ov_audit,
            "ret_kfac_meta": ret_kfac_meta,
            "pre_train_nullspace_intrusion_audit": nullspace_audit,
        },
        "train_meta": {"step500": tm5, "step1000": tm10},
        "bf16_evals": {"UNTOUCHED": ev_base, "W3_UNGUARDED_STEP1000": ev_w3_u, "STEP500": ev_500, "STEP1000": ev_1000},
        "cost_bars": {"W3_UNGUARDED_STEP1000": cb_w3_u, "STEP500": cb_500, "STEP1000": cb_1000},
        "chat50_fp32": {"ZERO_CONTROL": zc, "W3_UNGUARDED_STEP1000": kl_w3_u, "STEP500": kl_500, "STEP1000": kl_1000},
        "paired_bootstrap_vs_w3_unguarded_same_seed": paired_vs_w3,
        "script_sha256": old_s2.sha256_file(Path(__file__)),
    }

    txt = json.dumps(report, indent=2, allow_nan=False)
    kv14_mod._assert_no_privacy_leak(txt, "w3_retguard_report_json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = report_path.with_suffix(report_path.suffix + ".tmp")
    tmp_p.write_text(txt + "\n", encoding="utf-8")
    os.replace(tmp_p, report_path)
    rep_sha = old_s2.sha256_file(report_path)

    k10 = float(kl_1000["mean_kl_first32_full_vocab"])
    ku = float(kl_w3_u["mean_kl_first32_full_vocab"])
    print(
        f"[W3-RetGuard DONE in {time.time()-t0:.1f}s] W8={ev_1000['weak8_pri']:.4f} (W3={ev_w3_u['weak8_pri']:.4f}) "
        f"acB={ev_1000['alias_chain_B_pri']:.4f} (W3={ev_w3_u['alias_chain_B_pri']:.4f}) miss={cb_1000['n_missed_cost_bars']} | "
        f"V:S3 pri={ev_1000['item_v']['primary']['V:S3_scope_return']:.4f} raw={ev_1000['item_v']['raw']['V:S3_scope_return']:.4f} "
        f"(W3 raw={ev_w3_u['item_v']['raw']['V:S3_scope_return']:.4f}) | chat50={k10:.3e} ({k10/max(ku,1e-30):.3f}x W3) | "
        f"report={report_path.name} (sha={rep_sha[:12]})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--mu-ret", type=float, default=DEFAULT_MU_RET)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--seed", type=int, choices=list(w3_mod.SEEDS_3), default=101)
    ap.add_argument("--report-path", type=str, default="")
    args = ap.parse_args()
    rp = Path(args.report_path) if args.report_path else default_report_path(args.mu_ret, args.lr, args.seed)
    if args.mode == "self_test":
        run_self_test(args.mu_ret, args.lr, args.seed, rp)
    else:
        run_all(args.mu_ret, args.lr, args.seed, rp)


if __name__ == "__main__":
    main()
