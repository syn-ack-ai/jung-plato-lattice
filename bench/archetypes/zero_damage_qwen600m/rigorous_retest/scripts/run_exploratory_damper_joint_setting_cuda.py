#!/usr/bin/env python3
"""Item 4 (~07:50 PT): DAMPERS, ONE JOINT SETTING (Qwen3-0.6B-Base, forward-only).

Authority: AUTHOR'S NOTE (2026-12-07 ~07:50 PT) (paper agent), Item 4.
Same 6,240 items / 44 slices as 5495599 (reuses s123_mod.build_datasets and
sh_mod.eval_with_l22_scales, asserting exact prompts_sha256 and untouched anchor
parity).

Sweep (untouched Qwen3-0.6B-Base@da87bfb6):
  - L22H8 fixed at 0.0; L22H7 in {1.0, 1.5, 2.0, 3.0}.
  - Exact anchors: (H8=1, H7=1), D=(0, 0), D=(3, 3).
  - Matched L22 random controls from Step 1 (SEED_CTRL_L22 = 20261312):
      CTRL_pair_a: L22H15=0.0, L22H5  in {1.0, 1.5, 2.0, 3.0}
      CTRL_pair_b: L22H12=0.0, L22H11 in {1.0, 1.5, 2.0, 3.0}
      CTRL_ab:     L22H5 =0.0, L22H11 in {1.0, 1.5, 2.0, 3.0}
  - Descriptive 3-seed companion on S2g_NC (s101, s102, s103; no verdict label):
      (1, 1) and (H8=0.0, H7 in {1.0, 1.5, 2.0, 3.0}).

Registered reading (untouched, primary s2a:pr_nr and cinc:A3):
  - ONE_SETTING if any point in {1.0, 1.5, 2.0, 3.0} satisfies
    s2a:pr_nr >= 0.712 AND cinc:A3 >= 0.525 (co-reports exact 0.7125 half-gain
    bar; for n=160, 113/160=0.70625 < 0.712 < 0.7125=114/160 so both bars are
    identical at >= 114/160).
  - TRADE_OFF otherwise.
Referee prediction: TRADE_OFF.

Zero raw text stored in JSON. Open-book scores only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_damper_dial_single_head_cuda as sh_mod  # noqa: E402
import run_exploratory_damper_steps123_06b_cuda as s123_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_Q06 = s123_mod.REV_Q06
SEEDS_3 = s123_mod.SEEDS_3
H7_ALPHAS: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0)

EXPECTED_PROMPTS_SHA256 = (
    "b54814e000204a55ad938a88319807ba06ce77ff2824f65f4e275cb445328a83"
)
# Exact 5495599 / cfb4b98 untouched anchors (n=160 per cell)
ANCHOR_BASE_PR = 0.63125
ANCHOR_BASE_CI = 0.25000
ANCHOR_D00_PR = 0.79375
ANCHOR_D00_CI = 0.07500
ANCHOR_D33_PR = 0.08750
ANCHOR_D33_CI = 0.80000
ANCHOR_H80_H71_PR = 0.77500
ANCHOR_H80_H71_CI = 0.20000

REG_PR_BAR = 0.712
EXACT_PR_BAR = 0.7125  # exact 114/160 = (101+127)/320
REG_CI_BAR = 0.525
EXACT_CI_BAR = 0.525  # exact 84/160 = (40+128)/320

V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
OUT_JSON = V4_DIR / "exploratory_damper_joint_setting_report.json"

KEY_REPORT_SLICES: tuple[str, ...] = (
    "s2a:pr_nr",
    "s3a:pr_nr",
    "s2a:py_nr",
    "s3a:py_nr",
    "lk2_fresh:prose_ledger:not_recent",
    "lk2_fresh:python_assign:not_recent",
    "lk2_fresh:kv_log:not_recent",
    "lk2_fresh:table_rows:not_recent",
    "lk2_fresh:all",
    "cinc:A3",
    "cinc:A2",
    "cinc:B",
    "heldout:var_shadowing:A",
    "heldout:var_shadowing:B",
    "heldout:pronoun_reference:A",
    "heldout:pronoun_reference:B",
    "scope:V1:py_nc",
    "scope:V1:py_cmt",
    "scope:V1:prose",
    "scope:V2:py_nc",
    "scope:V2:py_cmt",
    "scope:V2:prose",
)

FP32_NOTE = sh_mod.FP32_NOTE
SELF_REPAIR_NOTE = sh_mod.SELF_REPAIR_NOTE
OPEN_BOOK_NOTE = sh_mod.OPEN_BOOK_NOTE
NAMING_LOCK = sh_mod.NAMING_LOCK
WORDING_LOCK_2D = (
    "Single-head dial label stays MIXED. Allowed: 'each head has a main job' and "
    "'L22H7 follows the pick; L22H8 has its own aim'. Not allowed: 'clean split'."
)
REFEREE_PRED = (
    "TRADE_OFF. In 5495599d, L22H7 alone turned up took prose as low as 0.24."
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_joint_controls() -> dict[str, dict[str, int]]:
    """Deterministic L22 control pairs from Step 1 (SEED_CTRL_L22 = 20261312)."""
    c = s123_mod.build_controls()
    pa = c["CTRL_D_a"]  # ((22, 5), (22, 15))
    pb = c["CTRL_D_b"]  # ((22, 11), (22, 12))
    assert pa[0][0] == 22 and pa[1][0] == 22
    assert pb[0][0] == 22 and pb[1][0] == 22
    return {
        "CTRL_pair_a": {"zero_head": int(pa[1][1]), "sweep_head": int(pa[0][1])},
        "CTRL_pair_b": {"zero_head": int(pb[1][1]), "sweep_head": int(pb[0][1])},
        "CTRL_ab": {"zero_head": int(pa[0][1]), "sweep_head": int(pb[0][1])},
    }


def decide_joint_verdict(
    sweep_by_alpha: dict[str, dict[str, dict[str, Any]]],
    pr_cell: str = "s2a:pr_nr",
    ci_cell: str = "cinc:A3",
    pr_bar: float = REG_PR_BAR,
    ci_bar: float = REG_CI_BAR,
) -> dict[str, Any]:
    """Registered Item 4 reading: ONE_SETTING if any alpha passes both bars, else TRADE_OFF."""
    per_point: list[dict[str, Any]] = []
    passing: list[float] = []
    for a in H7_ALPHAS:
        ak = str(float(a))
        sl = sweep_by_alpha[ak]
        pr_acc = float(sl[pr_cell]["acc"])
        ci_acc = float(sl[ci_cell]["acc"])
        pr_share = (pr_acc - ANCHOR_BASE_PR) / (ANCHOR_D00_PR - ANCHOR_BASE_PR)
        ci_share = (ci_acc - ANCHOR_BASE_CI) / (ANCHOR_D33_CI - ANCHOR_BASE_CI)
        pr_ok = pr_acc >= pr_bar
        ci_ok = ci_acc >= ci_bar
        both_ok = pr_ok and ci_ok
        if both_ok:
            passing.append(float(a))
        per_point.append(
            {
                "h8_scale": 0.0,
                "h7_scale": float(a),
                "pr_acc": round(pr_acc, 6),
                "pr_said_other": round(float(sl[pr_cell].get("said_other", 0.0)), 6),
                "pr_share_of_pair_a0": round(pr_share, 6),
                "ci_acc": round(ci_acc, 6),
                "ci_said_other": round(float(sl[ci_cell].get("said_other", 0.0)), 6),
                "ci_share_of_pair_a3": round(ci_share, 6),
                "pr_ge_bar": bool(pr_ok),
                "ci_ge_bar": bool(ci_ok),
                "both_ge_bar": bool(both_ok),
                "min_share": round(min(pr_share, ci_share), 6),
                "sum_acc": round(pr_acc + ci_acc, 6),
            }
        )
    label = "ONE_SETTING" if passing else "TRADE_OFF"
    best_min_share = max(per_point, key=lambda r: (r["min_share"], r["sum_acc"]))
    return {
        "label": label,
        "pr_cell": pr_cell,
        "ci_cell": ci_cell,
        "pr_bar": float(pr_bar),
        "ci_bar": float(ci_bar),
        "passing_h7_alphas": passing,
        "best_point_by_min_share": {
            "h7_scale": best_min_share["h7_scale"],
            "pr_acc": best_min_share["pr_acc"],
            "ci_acc": best_min_share["ci_acc"],
            "min_share": best_min_share["min_share"],
        },
        "per_point": per_point,
        "referee_prediction": REFEREE_PRED,
        "referee_prediction_matched": (label == "TRADE_OFF"),
    }


def _extract_compact(
    sl_summary: dict[str, dict[str, Any]],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for k in KEY_REPORT_SLICES:
        if k in sl_summary:
            r = sl_summary[k]
            out[k] = {
                "acc": round(float(r["acc"]), 6),
                "said_other": round(float(r.get("said_other", 0.0)), 6),
            }
    return out


def mode_self_test() -> None:
    ctrls = build_joint_controls()
    assert ctrls == {
        "CTRL_pair_a": {"zero_head": 15, "sweep_head": 5},
        "CTRL_pair_b": {"zero_head": 12, "sweep_head": 11},
        "CTRL_ab": {"zero_head": 5, "sweep_head": 11},
    }, ctrls
    assert abs(EXACT_PR_BAR - 0.7125) < 1e-12
    assert abs(EXACT_CI_BAR - 0.5250) < 1e-12
    # Verify n=160 grid equivalence of 0.712 and 0.7125
    assert 113 / 160 < REG_PR_BAR < EXACT_PR_BAR == 114 / 160
    assert 83 / 160 < REG_CI_BAR == EXACT_CI_BAR == 84 / 160

    def _mk(pts: dict[float, tuple[float, float]]) -> dict[str, dict[str, dict[str, float]]]:
        return {
            str(float(a)): {
                "s2a:pr_nr": {"acc": pr, "said_other": 0.0},
                "cinc:A3": {"acc": ci, "said_other": 0.0},
            }
            for a, (pr, ci) in pts.items()
        }

    # Case 1: 113/160 fails both 0.712 and 0.7125
    sw_fail_pr = _mk(
        {
            1.0: (0.775, 0.200),
            1.5: (0.725, 0.400),
            2.0: (113 / 160, 84 / 160),
            3.0: (0.300, 0.750),
        }
    )
    assert decide_joint_verdict(sw_fail_pr, pr_bar=REG_PR_BAR)["label"] == "TRADE_OFF"
    assert decide_joint_verdict(sw_fail_pr, pr_bar=EXACT_PR_BAR)["label"] == "TRADE_OFF"
    assert decide_joint_verdict(sw_fail_pr)["referee_prediction_matched"] is True

    # Case 2: 83/160 fails cinc:A3
    sw_fail_ci = _mk(
        {
            1.0: (0.775, 0.200),
            1.5: (114 / 160, 83 / 160),
            2.0: (0.650, 0.600),
            3.0: (0.300, 0.750),
        }
    )
    assert decide_joint_verdict(sw_fail_ci)["label"] == "TRADE_OFF"

    # Case 3: exact 114/160 and 84/160 passes both
    sw_pass = _mk(
        {
            1.0: (0.775, 0.200),
            1.5: (0.750, 0.450),
            2.0: (114 / 160, 84 / 160),
            3.0: (0.400, 0.750),
        }
    )
    vp = decide_joint_verdict(sw_pass, pr_bar=REG_PR_BAR)
    vpe = decide_joint_verdict(sw_pass, pr_bar=EXACT_PR_BAR)
    assert vp["label"] == "ONE_SETTING" and vp["passing_h7_alphas"] == [2.0]
    assert vpe["label"] == "ONE_SETTING" and vpe["passing_h7_alphas"] == [2.0]
    assert vp["referee_prediction_matched"] is False

    # Case 4: continuous float between 0.712 and 0.7125 differs only off the 1/160 grid
    sw_mid = _mk({1.0: (0.775, 0.2), 1.5: (0.7122, 0.525), 2.0: (0.5, 0.6), 3.0: (0.2, 0.7)})
    assert decide_joint_verdict(sw_mid, pr_bar=REG_PR_BAR)["label"] == "ONE_SETTING"
    assert decide_joint_verdict(sw_mid, pr_bar=EXACT_PR_BAR)["label"] == "TRADE_OFF"

    print("SELF_TEST_PASS")


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    from transformers import AutoTokenizer

    home = Path.home()
    snap = (
        home
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--Qwen--Qwen3-0.6B-Base"
        / "snapshots"
        / REV_Q06
    )
    ckpt_dir = home / "systemone" / "saved_livesync_ckpts" / "selective_repair"
    assert snap.exists(), f"Missing snapshot: {snap}"

    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = [int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    d10_set = set(d10_tids)

    items, slices, _ = s123_mod.build_datasets(tok, d10_tids)
    all_order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    all_sl_names = sorted(slices.keys())

    h_prom = hashlib.sha256()
    for it in items:
        h_prom.update(bytes(f"{it['ids']}|{it['ans_tid']}|{it['comp_tid']}\n", "utf-8"))
    prompts_sha = h_prom.hexdigest()
    assert prompts_sha == EXPECTED_PROMPTS_SHA256, (
        f"prompts_sha256 mismatch: {prompts_sha} != {EXPECTED_PROMPTS_SHA256}"
    )
    assert len(items) == 6240 and len(all_sl_names) == 44
    print(
        f"[DATA OK] total_items={len(items)} slices={len(all_sl_names)} "
        f"prompts_sha256={prompts_sha[:16]}... (exact 5495599 match)",
        flush=True,
    )

    ctrls = build_joint_controls()
    delta_paths = {f"S2g_NC_s{s}": ckpt_dir / f"delta_S2g_NC_s{s}.pt" for s in SEEDS_3}
    delta_shas: dict[str, str] = {}
    for k, dp in delta_paths.items():
        assert dp.exists(), f"Missing delta: {dp}"
        delta_shas[k] = sha256_file(dp)

    # Load Qwen3-0.6B-Base ONCE
    model, lm, layers, norm, lm_head, _ = gc_mod.load_base_model(snap, "qwen3")
    model.eval()
    s123_mod.set_qwen_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    W_lm_f = W_lm.float()
    W_d10_f = W_lm_f.index_select(0, torch.tensor(d10_tids, dtype=torch.long, device=dev))
    fn_w = norm.weight.detach().float()
    fn_eps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))
    hd = int(layers[22].self_attn.head_dim)
    assert hd == 128

    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Startup exact bf16 parity check
    with torch.inference_mode():
        pi, pa, pl = s123_mod.make_right_padded(
            [items[0]["ids"], items[1]["ids"]], pad_id, dev
        )
        bar2 = torch.arange(2, device=dev)
        rl = model(input_ids=pi, attention_mask=pa, use_cache=False).logits[bar2, pl, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[bar2, pl, :]
        ml = hl @ W_lm.T
        bf16_max = float((rl - ml).abs().max().item())
        assert bf16_max < 1e-3, f"Startup bf16 parity failed: {bf16_max}"
    print(f"[STARTUP PARITY OK] bf16_max={bf16_max:.6f}", flush=True)

    def _run_pt(scales: dict[int, float]) -> dict[str, dict[str, Any]]:
        ev = sh_mod.eval_with_l22_scales(
            lm, layers, norm, W_lm_f, W_d10_f, fn_w, fn_eps, hd,
            items, all_order, pad_id, dev, scales,
            capture_corner=False, capture_l21_lens=False, bs=args.bs,
        )
        return s123_mod.summarize_preds(ev["preds"], items, slices, d10_set, all_sl_names)

    # 1. Untouched anchors
    unt_base = _run_pt({})
    unt_d00 = _run_pt({7: 0.0, 8: 0.0})
    unt_d33 = _run_pt({7: 3.0, 8: 3.0})

    def _chk(name: str, got: float, exp: float) -> None:
        assert abs(got - exp) < 1e-9, f"Anchor mismatch {name}: got {got} != exp {exp}"

    _chk("base pr", unt_base["s2a:pr_nr"]["acc"], ANCHOR_BASE_PR)
    _chk("base ci", unt_base["cinc:A3"]["acc"], ANCHOR_BASE_CI)
    _chk("D00 pr", unt_d00["s2a:pr_nr"]["acc"], ANCHOR_D00_PR)
    _chk("D00 ci", unt_d00["cinc:A3"]["acc"], ANCHOR_D00_CI)
    _chk("D33 pr", unt_d33["s2a:pr_nr"]["acc"], ANCHOR_D33_PR)
    _chk("D33 ci", unt_d33["cinc:A3"]["acc"], ANCHOR_D33_CI)
    print(
        f"[ANCHORS OK] base=({unt_base['s2a:pr_nr']['acc']:.5f},{unt_base['cinc:A3']['acc']:.5f}) "
        f"D00=({unt_d00['s2a:pr_nr']['acc']:.5f},{unt_d00['cinc:A3']['acc']:.5f}) "
        f"D33=({unt_d33['s2a:pr_nr']['acc']:.5f},{unt_d33['cinc:A3']['acc']:.5f})",
        flush=True,
    )

    # 2. Primary untouched joint sweep: L22H8=0.0, L22H7 in {1.0, 1.5, 2.0, 3.0}
    unt_joint: dict[str, dict[str, dict[str, Any]]] = {}
    for a in H7_ALPHAS:
        ts = time.time()
        sm = _run_pt({8: 0.0, 7: float(a)})
        unt_joint[str(float(a))] = sm
        if a == 1.0:
            _chk("H8=0,H7=1 pr", sm["s2a:pr_nr"]["acc"], ANCHOR_H80_H71_PR)
            _chk("H8=0,H7=1 ci", sm["cinc:A3"]["acc"], ANCHOR_H80_H71_CI)
        print(
            f"  [unt H8=0.0 H7={a:.1f}] {time.time()-ts:.1f}s | "
            f"s2a_pr={sm['s2a:pr_nr']['acc']:.4f}(o={sm['s2a:pr_nr']['said_other']:.3f}) "
            f"s3a_pr={sm['s3a:pr_nr']['acc']:.4f} "
            f"lk2_pr={sm['lk2_fresh:prose_ledger:not_recent']['acc']:.4f} | "
            f"cinc A3={sm['cinc:A3']['acc']:.4f}(o={sm['cinc:A3']['said_other']:.3f}) "
            f"A2={sm['cinc:A2']['acc']:.4f} B={sm['cinc:B']['acc']:.4f} | "
            f"vsA={sm['heldout:var_shadowing:A']['acc']:.4f} "
            f"prA={sm['heldout:pronoun_reference:A']['acc']:.4f} "
            f"s2a_py={sm['s2a:py_nr']['acc']:.4f}",
            flush=True,
        )

    # 3. Matched L22 random controls (untouched)
    unt_ctrls: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for cname, cspec in ctrls.items():
        zh, sh = cspec["zero_head"], cspec["sweep_head"]
        unt_ctrls[cname] = {}
        for a in H7_ALPHAS:
            sm = _run_pt({zh: 0.0, sh: float(a)})
            unt_ctrls[cname][str(float(a))] = sm
        prs = [unt_ctrls[cname][str(float(a))]["s2a:pr_nr"]["acc"] for a in H7_ALPHAS]
        cis = [unt_ctrls[cname][str(float(a))]["cinc:A3"]["acc"] for a in H7_ALPHAS]
        print(
            f"  [unt {cname:11s} H{zh}=0, H{sh} swept] "
            f"pr={[round(x,4) for x in prs]} ciA3={[round(x,4) for x in cis]}",
            flush=True,
        )

    # 4. Descriptive companion: S2g_NC 3 seeds (no verdict label)
    s2g_per_seed: dict[str, Any] = {}
    for s in SEEDS_3:
        snm = f"S2g_NC_s{s}"
        rt_mod.apply_saved_delta(model, base_sd_cpu, delta_paths[snm])
        model.eval()
        s123_mod.set_qwen_attn_impl(model, "sdpa")
        sb = _run_pt({})
        sj: dict[str, dict[str, dict[str, Any]]] = {}
        for a in H7_ALPHAS:
            sj[str(float(a))] = _run_pt({8: 0.0, 7: float(a)})
        s2g_per_seed[snm] = {"base_1_1": sb, "h8_0_sweep": sj}
        print(
            f"  [{snm}] base pr={sb['s2a:pr_nr']['acc']:.4f} ciA3={sb['cinc:A3']['acc']:.4f} | "
            + " ".join(
                f"a{a:.1f}=({sj[str(float(a))]['s2a:pr_nr']['acc']:.3f},"
                f"{sj[str(float(a))]['cinc:A3']['acc']:.3f})"
                for a in H7_ALPHAS
            ),
            flush=True,
        )

    # Mean across S2g_NC 3 seeds (compact + all 44 slices acc/said_other)
    s2g_mean: dict[str, dict[str, dict[str, float]]] = {}
    for pt_key in ("base_1_1",) + tuple(str(float(a)) for a in H7_ALPHAS):
        s2g_mean[pt_key] = {}
        for sln in all_sl_names:
            if pt_key == "base_1_1":
                accs = [s2g_per_seed[f"S2g_NC_s{s}"]["base_1_1"][sln]["acc"] for s in SEEDS_3]
                oths = [s2g_per_seed[f"S2g_NC_s{s}"]["base_1_1"][sln]["said_other"] for s in SEEDS_3]
            else:
                accs = [s2g_per_seed[f"S2g_NC_s{s}"]["h8_0_sweep"][pt_key][sln]["acc"] for s in SEEDS_3]
                oths = [s2g_per_seed[f"S2g_NC_s{s}"]["h8_0_sweep"][pt_key][sln]["said_other"] for s in SEEDS_3]
            s2g_mean[pt_key][sln] = {
                "acc": round(float(np.mean(accs)), 6),
                "said_other": round(float(np.mean(oths)), 6),
            }

    primary_v = decide_joint_verdict(
        unt_joint, pr_cell="s2a:pr_nr", ci_cell="cinc:A3",
        pr_bar=REG_PR_BAR, ci_bar=REG_CI_BAR,
    )
    exact_v = decide_joint_verdict(
        unt_joint, pr_cell="s2a:pr_nr", ci_cell="cinc:A3",
        pr_bar=EXACT_PR_BAR, ci_bar=EXACT_CI_BAR,
    )
    ctrl_verdicts = {
        cn: decide_joint_verdict(unt_ctrls[cn], pr_bar=REG_PR_BAR, ci_bar=REG_CI_BAR)
        for cn in ctrls
    }

    report: dict[str, Any] = {
        "status": "OK",
        "experiment": "DAMPERS_ONE_JOINT_SETTING",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~07:50 PT) (paper agent), Item 4",
        "model": f"Qwen/Qwen3-0.6B-Base@{REV_Q06}",
        "naming_lock": NAMING_LOCK,
        "wording_lock_2d": WORDING_LOCK_2D,
        "fp32_readout_note": FP32_NOTE,
        "self_repair_note": SELF_REPAIR_NOTE,
        "open_book_disclaimer": OPEN_BOOK_NOTE,
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "reused_single_head_script_sha256": sha256_file(Path(sh_mod.__file__).resolve()),
        "reused_step1_script_sha256": sha256_file(Path(s123_mod.__file__).resolve()),
        "prompts_sha256": prompts_sha,
        "matches_5495599_prompts_sha256": True,
        "n_total_items": len(items),
        "n_slices": len(all_sl_names),
        "bs": int(args.bs),
        "startup_bf16_parity_max_abs_diff": bf16_max,
        "h8_fixed_scale": 0.0,
        "h7_alphas": list(H7_ALPHAS),
        "control_seed": int(s123_mod.SEED_CTRL_L22),
        "controls": ctrls,
        "delta_sha256s": delta_shas,
        "anchors_verified_against_5495599": {
            "base_1_1": {"s2a:pr_nr": ANCHOR_BASE_PR, "cinc:A3": ANCHOR_BASE_CI},
            "D_a0_0": {"s2a:pr_nr": ANCHOR_D00_PR, "cinc:A3": ANCHOR_D00_CI},
            "D_a3_3": {"s2a:pr_nr": ANCHOR_D33_PR, "cinc:A3": ANCHOR_D33_CI},
            "H8_0_H7_1": {"s2a:pr_nr": ANCHOR_H80_H71_PR, "cinc:A3": ANCHOR_H80_H71_CI},
        },
        "threshold_note": (
            "For n=160, 113/160=0.70625 < 0.712 < 0.7125=114/160, so registered bar >=0.712 "
            "and exact half-gain bar >=0.7125 are identical (>=114/160). "
            "Exact cinc:A3 half-gain is 0.5250 (=84/160)."
        ),
        "primary_verdict": primary_v,
        "exact_half_gain_verdict": exact_v,
        "control_verdicts_untouched": ctrl_verdicts,
        "untouched_compact": {
            "base_1_1": _extract_compact(unt_base),
            "D_a0_0": _extract_compact(unt_d00),
            "D_a3_3": _extract_compact(unt_d33),
            "h8_0_sweep": {str(float(a)): _extract_compact(unt_joint[str(float(a))]) for a in H7_ALPHAS},
        },
        "untouched_full_44slices": {
            "anchors": {
                "base_1_1": unt_base,
                "D_a0_0": unt_d00,
                "D_a3_3": unt_d33,
            },
            "h8_0_sweep": unt_joint,
            "controls": unt_ctrls,
        },
        "s2g_nc_3seed_descriptive_no_label": {
            "mean_44slices": s2g_mean,
            "per_seed": s2g_per_seed,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    rsha = sha256_file(OUT_JSON)
    print(
        f"\n>>> [ITEM 4 VERDICT]: {primary_v['label']} | "
        f"exact={exact_v['label']} | passing={primary_v['passing_h7_alphas']} | "
        f"referee_matched={primary_v['referee_prediction_matched']}",
        flush=True,
    )
    print(
        f"[WROTE] {OUT_JSON.name} bytes={OUT_JSON.stat().st_size} "
        f"sha256={rsha} elapsed={report['elapsed_sec']:.2f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--bs", type=int, default=32)
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
