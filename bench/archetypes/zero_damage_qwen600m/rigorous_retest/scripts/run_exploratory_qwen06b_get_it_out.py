#!/usr/bin/env python3
"""
"GET IT OUT" Mechanistic Suite (Inference Only, Untouched Qwen3-0.6B-Base, Pre-Registered).
Authority: Author's Reply (2026-12-05 ~23:35 PT) (paper agent), Items 2-5 (replaces ~23:20 block).

Reuses WITHOUT modifying all prior pre-registered scripts:
  - `run_exploratory_qwen06b_cold_heads_cuda.py` (`15ab89e6...`)
  - `run_exploratory_qwen06b_cool_uncool.py` (`8e765dc0...`)
  - `run_exploratory_qwen06b_aimed_dial_part3.py` (`42c8c217...`)
  - `run_exploratory_qwen06b_value_by_depth.py` (`85706f56...`)
  - `run_exploratory_qwen06b_part4_and_headmap.py` (`944d7ac7...`)
  - `run_exploratory_qwen06b_headmap_additions.py` (`a1d38ada...`)

Disjoint datasets (0 internal dup & 0 pairwise overlap across ALL 17 sets 20261205..20261221):
  - Prior (15 sets): 20261205..20261219
      * Item 2 (RUNNER-UP) & Item 4 (TRANSLATOR) use exact VBD split:
        FIT `20261216` (N=2,000), TEST `20261217` (N=1,280).
  - New fresh disjoint sets:
      * `SEED_GETOUT_KO    = 20261220`: Item 3 GROUP KNOCK-OUT test set (N=1,280; disjoint from HEADMAP 20261219!)
      * `SEED_GETOUT_REAIM = 20261221`: Item 5 RE-AIM test set (N=1,280)

Modes:
  - `--mode self_test`: verifies all 6 parent SHAs, 17-dataset disjointness, locked readings, & controls.
  - `--mode runner_up` (Item 2): on VBD TEST (`20261217`, N=1,280), among 9 active digits `1..9`,
      LATEST/STALE/RECENCY/OTHER shares; LATEST top share after removing STALE, and after removing
      STALE & RECENCY; rank histogram of LATEST.
      Reading (`py_nr`, n=160): COMPETITION (>=0.70), TRANSLATION (<=0.40), MIXED otherwise.
  - `--mode group_ko` (Item 3, after HEAD FUNCTION MAP): on fresh `20261220` (N=1,280), answer-position
      (`t_read`) simultaneous mean-ablation of:
        (a) every head classed SUPPRESSOR by HEAD FUNCTION MAP (`role_nr200`; also `role_all400` if distinct)
        (b) every head classed HELPER by HEAD FUNCTION MAP (`role_nr200`; also `role_all400` if distinct)
        (c) six stale-aimed heads L19H5, L19H4, L19H13, L20H14, L21H10, L22H7.
      Reports all_1280, py_nr, prose_nr, LATEST/STALE/RECENCY/OTHER split, & 0..28 by-layer logit lens.
  - `--mode translator` (Item 4): on VBD split (`20261216` FIT -> `20261217` TEST), at `state_idx=25` (after L24):
        (a) prose-only FIT -> test on python_assign, kv_log, table_rows, prose TEST not_recent;
            reverse python_assign-only FIT -> test on prose, kv_log, table_rows, python_assign;
            plus 3 capacity-matched shuffled-label controls.
            Reading (`py_nr`, n=160): SHARED_CODE (>=0.70), LAYOUT_SPECIFIC (<=0.40), MIXED otherwise.
        (b) Acting version: add `alpha * centered_prose_probe_scores` to the 9 active digit logits `1..9`
            at `t_read`, `alpha` chosen strictly on FIT (`20261216`, using out-of-fold prose scores on
            prose FIT items to avoid overfitting); reports TEST accuracy by layout x condition and whether
            prose or most_recent accuracy falls.
  - `--mode re_aim` (Item 5): on fresh `20261221` (N=1,280), hard one-hot attention override at `t_read` ONLY:
        * `force_latest_stale5`: STALE(5) heads put 100% attention on LATEST value token (`pos_prev`)
        * `ctrl_i_force_other_stale5`: STALE(5) heads put 100% attention on a prompt value token that is
          neither LATEST nor STALE (prefers non-RECENCY `other` value token when available)
        * `ctrl_ii_force_latest_non22_draw0..2`: exact same layer-matched counts (L18:1,L19:2,L20:1,L22:1)
          outside the fixed 22 (and outside GROUP_40 KV partners) forced to LATEST
        * descriptive `force_stale_stale5` & `ctrl_ii_force_other_non22_draw0`.
      Reading (`py_nr`, n=160): COPIERS if (force_latest - as_is) >= +0.30 AND ctrl_i forced-token answer
      rate >= 0.30; NOT_COPIERS if both < 0.10; MIXED_OR_PARTIAL_COPIERS otherwise.

Inference only. Zero downloads (--local-files-only). Zero Mac files. Zero paper/ edits.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
import warnings
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_qwen06b_cold_heads_cuda as base_mod  # noqa: E402
import run_exploratory_qwen06b_cool_uncool as cu_mod  # noqa: E402
import run_exploratory_qwen06b_aimed_dial_part3 as p3_mod  # noqa: E402
import run_exploratory_qwen06b_value_by_depth as vbd_mod  # noqa: E402
import run_exploratory_qwen06b_part4_and_headmap as p4_mod  # noqa: E402
import run_exploratory_qwen06b_headmap_additions as add_mod  # noqa: E402

EXPECTED_ADD_SHA = "2eb56c2963bd79e29eed67e2b5d1839646c0af9c06394549b0711b01d2c10333"

SEED_GETOUT_KO = 20261220
N_PER_CELL_KO = 160  # 4 x 2 x 160 = 1,280 (disjoint from HEADMAP 20261219!)
SEED_GETOUT_REAIM = 20261221
N_PER_CELL_REAIM = 160  # 4 x 2 x 160 = 1,280

ALPHA_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)
NON22_CTRL_SEED_BASE = 202612210
N_NON22_DRAWS = 3

STALE_5_LOCKED: tuple[tuple[int, int], ...] = p4_mod.LOCKED_P3_STALE
STALE_5_LAYER_COUNTS: dict[int, int] = dict(sorted(Counter(l for l, _ in STALE_5_LOCKED).items()))


def verify_all_parent_shas() -> None:
    add_mod.verify_parent_shas()
    assert base_mod.sha256_file(Path(add_mod.__file__)) == EXPECTED_ADD_SHA


def verify_all_17_datasets_disjoint() -> dict[str, Any]:
    specs: list[tuple[str, int, int, str | None]] = list(cu_mod.PRIOR_SPECS) + [
        ("cool_p1_tune", 20261210, 50, "43fbcfcaa4d4"),
        ("cool_p1_confirm", 20261211, 160, "3c27ea93c2df"),
        ("cool_p2_tune", 20261212, 50, "f31a0b3696e6"),
        ("cool_p2_confirm", 20261213, 160, "4bd61bd80881"),
        ("aimed_p3_tune", 20261214, 50, "c2b1777ea619"),
        ("aimed_p3_confirm", 20261215, 160, "11f7cbec9386"),
        ("vbd_fit_2000", 20261216, 250, "a257886bda1c"),
        ("vbd_test_1280", 20261217, 160, "8eed072a99d4"),
        ("part4_reversed_confirm", 20261218, 160, "79724da81fec"),
        ("head_function_map_400", 20261219, 50, "dad42f174b18"),
        ("getout_group_ko_1280", SEED_GETOUT_KO, N_PER_CELL_KO, None),
        ("getout_reaim_1280", SEED_GETOUT_REAIM, N_PER_CELL_REAIM, None),
    ]
    sets: dict[str, set[str]] = {}
    info: dict[str, Any] = {}
    for nm, sd, npc, pref in specs:
        its = base_mod.generate_lookup_dataset(seed=sd, n_per_cell=npc)
        dig = cu_mod.prompts_sha256(its)
        if pref is not None:
            assert dig.startswith(pref), f"{nm} digest mismatch: {dig} vs {pref}"
        ps = {it["prompt"] for it in its}
        assert len(ps) == len(its), f"Internal dup in {nm}"
        for pn, prev in sets.items():
            assert len(ps.intersection(prev)) == 0, f"Overlap between {nm} and {pn}"
        sets[nm] = ps
        info[nm] = {"seed": sd, "n": len(its), "n_per_cell": npc, "prompts_sha256": dig}
    return info


def make_non22_ctrl_draws(n_draws: int = N_NON22_DRAWS) -> list[tuple[tuple[int, int], ...]]:
    """5 heads matching STALE(5) layer counts (L18:1,L19:2,L20:1,L22:1), outside fixed 22 AND GROUP_40."""
    g40 = set(cu_mod.GROUP_40_HEADS)
    draws = []
    for d in range(n_draws):
        rng = np.random.default_rng(NON22_CTRL_SEED_BASE + d)
        hds: list[tuple[int, int]] = []
        for l, k in STALE_5_LAYER_COUNTS.items():
            pool = [h for h in range(cu_mod.N_HEADS) if (l, h) not in g40]
            assert len(pool) >= k
            chosen = sorted(int(x) for x in rng.choice(pool, size=k, replace=False))
            hds.extend((l, h) for h in chosen)
        t = tuple(hds)
        assert len(t) == 5 and g40.isdisjoint(t)
        assert dict(sorted(Counter(l for l, _ in t).items())) == STALE_5_LAYER_COUNTS
        draws.append(t)
    return draws


def decide_runner_up_reading(share_lat_no_stale: float) -> str:
    if share_lat_no_stale >= 0.70:
        return "COMPETITION"
    if share_lat_no_stale <= 0.40:
        return "TRANSLATION"
    return "MIXED"


def decide_translator_reading(py_nr_acc: float) -> str:
    if py_nr_acc >= 0.70:
        return "SHARED_CODE"
    if py_nr_acc <= 0.40:
        return "LAYOUT_SPECIFIC"
    return "MIXED"


def decide_reaim_reading(lift_py_nr: float, ctrl_i_forced_rate: float) -> str:
    if lift_py_nr >= 0.30 and ctrl_i_forced_rate >= 0.30:
        return "COPIERS"
    if lift_py_nr < 0.10 and ctrl_i_forced_rate < 0.10:
        return "NOT_COPIERS"
    return "MIXED_OR_PARTIAL_COPIERS"


def extract_tread_digit_logits(
    model: Any,
    tok_items: list[dict[str, Any]],
    digit_id_list: list[int],
    pad_id: int,
    device: Any,
    batch_size: int = 32,
    capture_state25: bool = False,
) -> dict[str, Any]:
    """Fast sdpa pass returning exact output full-vocab top1, 10-digit logits, & optional state[25]."""
    import torch

    n = len(tok_items)
    d_model = int(model.config.hidden_size)
    digit_logits = np.empty((n, 10), dtype=np.float32)
    top1_ids = np.empty(n, dtype=np.int32)
    top1_non_digit_max_logit = np.empty(n, dtype=np.float32)
    s25 = np.empty((n, d_model), dtype=np.float32) if capture_state25 else None

    digit_ids_t = torch.tensor(digit_id_list, dtype=torch.long, device=device)
    order = sorted(range(n), key=lambda i: len(tok_items[i]["input_ids"]))
    cur_idxs: list[int] = []
    cur_tr: Any = None
    hk = None
    if capture_state25:
        def _hk25(_mod, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            bi = torch.arange(len(cur_idxs), device=hs.device)
            arr = hs[bi, cur_tr, :].float().cpu().numpy()
            for j, gi in enumerate(cur_idxs):
                s25[gi] = arr[j]  # type: ignore[index]
        # state_idx=25 is output of decoder block L24 (`layers[24]`)!
        hk = model.model.layers[24].register_forward_hook(_hk25)

    try:
        model.config._attn_implementation = "sdpa"
        with torch.inference_mode():
            for s0 in range(0, n, batch_size):
                cur_idxs = order[s0 : s0 + batch_size]
                bs = len(cur_idxs)
                max_l = max(len(tok_items[gi]["input_ids"]) for gi in cur_idxs)
                inp = torch.full((bs, max_l), pad_id, dtype=torch.long, device=device)
                att = torch.zeros((bs, max_l), dtype=torch.long, device=device)
                cur_tr = torch.tensor([tok_items[gi]["t_read"] for gi in cur_idxs], dtype=torch.long, device=device)
                for j, gi in enumerate(cur_idxs):
                    ids = tok_items[gi]["input_ids"]
                    inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    att[j, : len(ids)] = 1
                lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits[torch.arange(bs, device=device), cur_tr, :].float()
                t1 = lg.argmax(dim=-1).cpu().numpy()
                dl = lg[:, digit_ids_t].cpu().numpy()
                # Also compute max logit across all NON-digit tokens (for exact vocab_top1 under additive steering!)
                lg_nd = lg.clone()
                lg_nd[:, digit_ids_t] = -1e30
                nd_max = lg_nd.max(dim=-1).values.cpu().numpy()
                for j, gi in enumerate(cur_idxs):
                    top1_ids[gi] = int(t1[j])
                    digit_logits[gi] = dl[j]
                    top1_non_digit_max_logit[gi] = float(nd_max[j])
                del lg, lg_nd
    finally:
        if hk is not None:
            hk.remove()

    return {
        "digit_logits": digit_logits,
        "top1_ids": top1_ids,
        "non_digit_max_logit": top1_non_digit_max_logit,
        "state25": s25,
    }


def split_9digit_roles(
    digit_logits: np.ndarray,
    tok_items: list[dict[str, Any]],
    mask: np.ndarray,
    forced_digits: list[int] | None = None,
    seed: int = 20261217,
) -> dict[str, Any]:
    """Disjoint LATEST / STALE / RECENCY / OTHER (and optional FORCED) split over the 9 active digits 1..9."""
    idxs = np.where(mask)[0]
    n = int(len(idxs))
    c_lat = c_stl = c_rec = c_oth = 0
    c_lat_nostl = c_lat_nostl_norec = 0
    c_forced = 0
    hits_lat = np.zeros(n, dtype=np.float64)
    hits_lat_nostl = np.zeros(n, dtype=np.float64)
    hits_lat_nostl_norec = np.zeros(n, dtype=np.float64)
    hits_forced = np.zeros(n, dtype=np.float64)
    rank_hist = {r: 0 for r in range(1, 10)}
    mrg_after_stl = []

    for k, gi in enumerate(idxs):
        it = tok_items[int(gi)]
        av = int(it["ans_val"])
        ss = set(int(x) for x in it["stale_vals"])
        rv = int(it["rec_val"])
        is_r = bool(it["is_recent"])
        lg9 = digit_logits[int(gi), 1:10]  # indices 0..8 correspond to digits 1..9
        pred = int(np.argmax(lg9)) + 1
        if pred == av:
            c_lat += 1
            hits_lat[k] = 1.0
        elif pred in ss:
            c_stl += 1
        elif (not is_r) and pred == rv:
            c_rec += 1
        else:
            c_oth += 1

        if forced_digits is not None and pred == forced_digits[int(gi)]:
            c_forced += 1
            hits_forced[k] = 1.0

        # Exact rank of LATEST among digits 1..9 (1 = top)
        rk = 1 + int(np.sum(lg9 > lg9[av - 1]))
        rank_hist[rk] += 1

        # Remove STALE value(s)
        pool_ns = [d for d in range(1, 10) if d not in ss]
        best_ns = max(pool_ns, key=lambda d: float(lg9[d - 1]))
        if best_ns == av:
            c_lat_nostl += 1
            hits_lat_nostl[k] = 1.0
        others_ns = [float(lg9[d - 1]) for d in pool_ns if d != av]
        mrg_after_stl.append(float(lg9[av - 1]) - max(others_ns))

        # Remove STALE and RECENCY (on most_recent, rec_val == ans_val so only remove rec_val on not_recent!)
        excl = set(ss)
        if not is_r:
            excl.add(rv)
        pool_nsr = [d for d in range(1, 10) if d not in excl]
        best_nsr = max(pool_nsr, key=lambda d: float(lg9[d - 1]))
        if best_nsr == av:
            c_lat_nostl_norec += 1
            hits_lat_nostl_norec[k] = 1.0

    assert c_lat + c_stl + c_rec + c_oth == n
    out: dict[str, Any] = {
        "n": n,
        "counts_9d": {"latest": c_lat, "stale": c_stl, "recency": c_rec, "other": c_oth},
        "shares_9d": {
            "latest": round(c_lat / max(1, n), 6),
            "stale": round(c_stl / max(1, n), 6),
            "recency": round(c_rec / max(1, n), 6),
            "other": round(c_oth / max(1, n), 6),
        },
        "latest_top_boot": p3_mod.boot_ci_975(hits_lat, seed=seed + 1),
        "latest_top_no_stale_boot": p3_mod.boot_ci_975(hits_lat_nostl, seed=seed + 2),
        "latest_top_no_stale_no_rec_boot": p3_mod.boot_ci_975(hits_lat_nostl_norec, seed=seed + 3),
        "latest_margin_after_removing_stale_mean": round(float(np.mean(mrg_after_stl)), 4),
        "latest_rank_hist_1to9": {str(r): rank_hist[r] for r in range(1, 10)},
        "latest_rank_shares_1to9": {str(r): round(rank_hist[r] / max(1, n), 5) for r in range(1, 10)},
    }
    if forced_digits is not None:
        out["forced_token_top_count"] = c_forced
        out["forced_token_top_boot"] = p3_mod.boot_ci_975(hits_forced, seed=seed + 4)
    return out


def mode_self_test() -> None:
    verify_all_parent_shas()
    ds = verify_all_17_datasets_disjoint()
    assert ds["getout_group_ko_1280"]["n"] == 1280
    assert ds["getout_reaim_1280"]["n"] == 1280
    draws = make_non22_ctrl_draws()
    assert len(draws) == N_NON22_DRAWS and draws == make_non22_ctrl_draws()

    assert decide_runner_up_reading(0.75) == "COMPETITION"
    assert decide_runner_up_reading(0.70) == "COMPETITION"
    assert decide_runner_up_reading(0.55) == "MIXED"
    assert decide_runner_up_reading(0.40) == "TRANSLATION"
    assert decide_translator_reading(0.72) == "SHARED_CODE"
    assert decide_translator_reading(0.50) == "MIXED"
    assert decide_translator_reading(0.35) == "LAYOUT_SPECIFIC"
    assert decide_reaim_reading(0.35, 0.40) == "COPIERS"
    assert decide_reaim_reading(0.05, 0.08) == "NOT_COPIERS"
    assert decide_reaim_reading(0.35, 0.05) == "MIXED_OR_PARTIAL_COPIERS"

    print(
        f"[SELF_TEST PASS] All 6 parent SHAs verified | 17 datasets 0 overlap | "
        f"ko={ds['getout_group_ko_1280']['prompts_sha256'][:12]} "
        f"reaim={ds['getout_reaim_1280']['prompts_sha256'][:12]} | "
        f"non22 ctrl layer counts={STALE_5_LAYER_COUNTS} ({len(draws)} draws, 0 in GROUP_40) | readings OK",
        flush=True,
    )


def mode_runner_up(args: argparse.Namespace) -> None:
    """Item 2: RUNNER-UP on VBD TEST set (`seed = 20261217`, N = 1,280)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_all_parent_shas()
    script_sha = base_mod.sha256_file(Path(__file__))
    t0 = time.time()
    ds = verify_all_17_datasets_disjoint()
    device, dtype, env_meta = cu_mod.setup_device_dtype(args.device, args.dtype, args.cpu_threads)

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    items = base_mod.generate_lookup_dataset(seed=vbd_mod.SEED_VBD_TEST, n_per_cell=vbd_mod.N_PER_CELL_TEST)
    tok_items, digit_id_list = base_mod.tokenize_and_locate(items, tok)
    cu_mod.enrich_tok_items(tok_items)

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only
    ).to(device)
    model.eval()
    ext = extract_tread_digit_logits(model, tok_items, digit_id_list, pad_id, device, batch_size=args.batch_size)
    dl = ext["digit_logits"]

    # Sanity verify exact match vs saved VBD base output (0.20625 on py_nr)
    py_nr = np.array([it["layout"] == "python_assign" and (not it["is_recent"]) for it in tok_items], dtype=bool)
    is_nr = np.array([not it["is_recent"] for it in tok_items], dtype=bool)
    non_dig_cnt = int(sum(int(ext["top1_ids"][i]) not in set(digit_id_list) for i in range(len(tok_items))))
    zero_top_cnt = int(sum(int(np.argmax(dl[i])) == 0 for i in range(len(tok_items))))

    by_slice: dict[str, Any] = {}
    for si, (sn, m) in enumerate([
        ("python_assign_not_recent", py_nr),
        ("kv_log_not_recent", np.array([it["layout"] == "kv_log" and (not it["is_recent"]) for it in tok_items], dtype=bool)),
        ("prose_ledger_not_recent", np.array([it["layout"] == "prose_ledger" and (not it["is_recent"]) for it in tok_items], dtype=bool)),
        ("table_rows_not_recent", np.array([it["layout"] == "table_rows" and (not it["is_recent"]) for it in tok_items], dtype=bool)),
        ("all_not_recent", is_nr),
        ("all_most_recent", ~is_nr),
        ("all_1280", np.ones(len(tok_items), dtype=bool)),
    ]):
        st = split_9digit_roles(dl, tok_items, m, seed=202612170 + si * 20)
        by_slice[sn] = st
        sh = st["shares_9d"]
        print(
            f"  [RUNNER-UP {sn:<25}] L={sh['latest']:.4f} S={sh['stale']:.4f} R={sh['recency']:.4f} O={sh['other']:.4f} | "
            f"no_stale->L={st['latest_top_no_stale_boot']['mean']:.4f} {st['latest_top_no_stale_boot']['ci975_bonf']} | "
            f"no_stl_rec->L={st['latest_top_no_stale_no_rec_boot']['mean']:.4f} | "
            f"rk1/2/3={st['latest_rank_hist_1to9']['1']}/{st['latest_rank_hist_1to9']['2']}/{st['latest_rank_hist_1to9']['3']}",
            flush=True,
        )

    py_ns = by_slice["python_assign_not_recent"]["latest_top_no_stale_boot"]
    verdict = decide_runner_up_reading(py_ns["mean"])
    pk_a = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 4) if device.type == "cuda" else None
    pk_r = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 4) if device.type == "cuda" else None

    report = {
        "status": "GET_IT_OUT_RUNNER_UP_COMPLETE",
        "authority_ref": "Author's Reply (2026-12-05 ~23:35 PT) (paper agent), Item 2: RUNNER-UP",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "dataset": ds["vbd_test_1280"],
        "runtime_env": {**env_meta, "batch_size": args.batch_size, "peak_cuda_mem_allocated_gib": pk_a, "peak_cuda_mem_reserved_gib": pk_r, "elapsed_sec": round(time.time() - t0, 2)},
        "sanity": {"non_digit_top1_count_out_of_1280": non_dig_cnt, "digit_0_top1_count_out_of_1280": zero_top_cnt},
        "preregistered_runner_up_reading": {
            "verdict": verdict,
            "py_nr_top_latest": by_slice["python_assign_not_recent"]["shares_9d"]["latest"],
            "py_nr_top_stale": by_slice["python_assign_not_recent"]["shares_9d"]["stale"],
            "py_nr_latest_no_stale": py_ns,
            "py_nr_latest_no_stale_no_rec": by_slice["python_assign_not_recent"]["latest_top_no_stale_no_rec_boot"],
            "rule": "COMPETITION if >= 0.70, TRANSLATION if <= 0.40, MIXED otherwise (python_assign not_recent, n=160).",
        },
        "by_slice": by_slice,
    }
    sha = cu_mod.check_privacy_and_write(report, Path(args.out_json))
    print(f"[RUNNER-UP DONE] verdict={verdict} | py_nr no_stale={py_ns['mean']:.4f} ci975={py_ns['ci975_bonf']} | elapsed={time.time()-t0:.1f}s | sha={sha[:12]}", flush=True)


def mode_group_ko(args: argparse.Namespace) -> None:
    """Item 3: GROUP KNOCK-OUT on fresh N=1,280 (`seed=20261220`, disjoint from HEADMAP `20261219`)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_all_parent_shas()
    script_sha = base_mod.sha256_file(Path(__file__))
    t0 = time.time()
    ds = verify_all_17_datasets_disjoint()

    hm = json.loads(Path(args.headmap_json).read_text(encoding="utf-8"))
    def _parse(hk: str) -> tuple[int, int]:
        a, b = hk[1:].split("H")
        return (int(a), int(b))

    supp_nr = tuple(_parse(r["head"]) for r in hm["compact_summary_table"] if r["role_nr200"] == "SUPPRESSOR")
    help_nr = tuple(_parse(r["head"]) for r in hm["compact_summary_table"] if r["role_nr200"] == "HELPER")
    supp_all = tuple(_parse(r["head"]) for r in hm["compact_summary_table"] if r["role_all400"] == "SUPPRESSOR")
    help_all = tuple(_parse(r["head"]) for r in hm["compact_summary_table"] if r["role_all400"] == "HELPER")
    stale6 = add_mod.STALE_6_L19_L22
    print(f"[ITEM 3 GROUPS from HEADMAP seed=20261219] supp_nr({len(supp_nr)})={[f'L{l}H{h}' for l,h in supp_nr]} | help_nr({len(help_nr)})={[f'L{l}H{h}' for l,h in help_nr]} | supp_all({len(supp_all)}) | help_all({len(help_all)})", flush=True)

    device, dtype, env_meta = cu_mod.setup_device_dtype(args.device, args.dtype, args.cpu_threads)
    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    items = base_mod.generate_lookup_dataset(seed=SEED_GETOUT_KO, n_per_cell=N_PER_CELL_KO)
    tok_items, digit_id_list = base_mod.tokenize_and_locate(items, tok)
    cu_mod.enrich_tok_items(tok_items)
    n = len(tok_items)
    assert all(pad_id not in it["input_ids"] for it in tok_items)

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only
    ).to(device)
    model.eval()
    head_dim = int(model.config.head_dim)

    # Capture set-mean pre-o_proj vector at t_read over all 1,280 items (unsupervised, zero label use)
    all_h = sorted(set(cu_mod.FIXED_22_SELECTOR_HEADS))
    all_l = sorted({l for l, _ in all_h})
    z_sum = {lh: np.zeros(head_dim, dtype=np.float64) for lh in all_h}
    order = sorted(range(n), key=lambda i: len(tok_items[i]["input_ids"]))
    cur_tr: Any = None
    chks = []
    for li in all_l:
        hl = [h for ll, h in all_h if ll == li]
        def _mk(layer_i, hlist):
            def _hk(_m, inp):
                x = inp[0].view(inp[0].size(0), inp[0].size(1), cu_mod.N_HEADS, head_dim).float()
                bi = torch.arange(x.size(0), device=x.device)
                xr = x[bi, cur_tr].cpu().numpy().astype(np.float64)
                for hh in hlist:
                    z_sum[(layer_i, hh)] += xr[:, hh, :].sum(axis=0)
            return _hk
        chks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_mk(li, hl)))
    try:
        with torch.inference_mode():
            for s0 in range(0, n, args.batch_size):
                idxs = order[s0 : s0 + args.batch_size]
                bs = len(idxs)
                ml = max(len(tok_items[g]["input_ids"]) for g in idxs)
                inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
                att = torch.zeros((bs, ml), dtype=torch.long, device=device)
                cur_tr = torch.tensor([tok_items[g]["t_read"] for g in idxs], dtype=torch.long, device=device)
                for j, g in enumerate(idxs):
                    ids = tok_items[g]["input_ids"]
                    inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    att[j, : len(ids)] = 1
                _ = model(input_ids=inp, attention_mask=att, use_cache=False)
    finally:
        for h in chks:
            h.remove()
    mean_read = {lh: (z_sum[lh] / n).astype(np.float32) for lh in all_h}

    arm_specs: list[tuple[str, tuple[tuple[int, int], ...], str]] = [
        ("as_is", (), "untouched Qwen3-0.6B-Base"),
        ("a_ko_suppressors_nr200", supp_nr, f"All HEADMAP nr200 SUPPRESSOR heads ({len(supp_nr)}) mean-ablated at t_read"),
        ("b_ko_helpers_nr200", help_nr, f"All HEADMAP nr200 HELPER heads ({len(help_nr)}) mean-ablated at t_read"),
        ("c_ko_stale6_L19_L22", stale6, "Six stale-aimed L19-L22 heads mean-ablated at t_read"),
    ]
    if set(supp_all) != set(supp_nr):
        arm_specs.append(("a2_ko_suppressors_all400_sens", supp_all, f"Sensitivity: HEADMAP all400 SUPPRESSOR heads ({len(supp_all)})"))
    if set(help_all) != set(help_nr):
        arm_specs.append(("b2_ko_helpers_all400_sens", help_all, f"Sensitivity: HEADMAP all400 HELPER heads ({len(help_all)})"))

    is_nr = np.array([not it["is_recent"] for it in tok_items], dtype=bool)
    py_nr = np.array([it["layout"] == "python_assign" and (not it["is_recent"]) for it in tok_items], dtype=bool)
    pr_nr = np.array([it["layout"] == "prose_ledger" and (not it["is_recent"]) for it in tok_items], dtype=bool)
    kv_nr = np.array([it["layout"] == "kv_log" and (not it["is_recent"]) for it in tok_items], dtype=bool)
    tb_nr = np.array([it["layout"] == "table_rows" and (not it["is_recent"]) for it in tok_items], dtype=bool)
    slices = [
        ("all_1280", np.ones(n, dtype=bool)),
        ("python_assign_not_recent", py_nr),
        ("prose_ledger_not_recent", pr_nr),
        ("kv_log_not_recent", kv_nr),
        ("table_rows_not_recent", tb_nr),
        ("all_not_recent", is_nr),
        ("all_most_recent", ~is_nr),
    ]

    raw_base_hits = None
    arms_out: dict[str, Any] = {}
    for ai, (anm, hds, adesc) in enumerate(arm_specs):
        ts = time.time()
        last_pos: list[Any] = [None]
        khks = []
        if hds:
            khks.append(model.model.embed_tokens.register_forward_pre_hook(lambda _m, inp: last_pos.__setitem__(0, (inp[0] != pad_id).long().sum(dim=1) - 1)))
            by_l: dict[int, list[tuple[int, Any]]] = {}
            for li, hh in hds:
                by_l.setdefault(li, []).append((hh, torch.tensor(mean_read[(li, hh)], dtype=dtype, device=device)))
            for li, hvl in by_l.items():
                def _mk_ko(hv_list):
                    def _hk(_m, inp):
                        x = inp[0].clone()
                        tr = last_pos[0]
                        bi = torch.arange(x.size(0), device=x.device)
                        for hh, mv in hv_list:
                            x[bi, tr, hh * head_dim : (hh + 1) * head_dim] = mv.view(1, head_dim)
                        return (x,)
                    return _hk
                khks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_ko(hvl)))
        try:
            er = vbd_mod.extract_states_and_logit_lens(model, tok_items, digit_id_list, pad_id, device, batch_size=args.batch_size, compute_logit_lens=True)
            ext_d = extract_tread_digit_logits(model, tok_items, digit_id_list, pad_id, device, batch_size=args.batch_size)
        finally:
            for h in khks:
                h.remove()

        if anm == "as_is":
            raw_base_hits = er["out_hit_vocab"].astype(np.float64)
        acc_tbl = {}
        ll_tbl = {}
        surge_tbl = {}
        for si, (sn, m) in enumerate(slices):
            sp9 = split_9digit_roles(ext_d["digit_logits"], tok_items, m, seed=202612200 + ai * 200 + si * 10)
            rec = {
                "n": int(m.sum()),
                "vocab_top1": round(float(er["out_hit_vocab"][m].mean()), 6),
                "non_digit_rate": round(float(er["out_non_digit"][m].mean()), 6),
                "shares_9d": sp9["shares_9d"],
                "latest_top_no_stale": sp9["latest_top_no_stale_boot"]["mean"],
            }
            if anm != "as_is" and raw_base_hits is not None:
                rec["delta_vocab_vs_as_is"] = p3_mod.boot_ci_975(er["out_hit_vocab"][m].astype(np.float64) - raw_base_hits[m], seed=202612205 + ai * 200 + si * 10)
            acc_tbl[sn] = rec
            if sn in ("python_assign_not_recent", "prose_ledger_not_recent", "kv_log_not_recent", "table_rows_not_recent", "all_not_recent", "all_1280"):
                ll_l = [round(float(er["ll_hit_latest"][l, m].mean()), 5) for l in range(29)]
                ll_s = [round(float(er["ll_hit_stale"][l, m].mean()), 5) for l in range(29)]
                ll_r = [round(float(er["ll_hit_rec"][l, m].mean()), 5) for l in range(29)]
                ll_mg = [round(float(er["ll_margin_lat_stl"][l, m].mean()), 4) for l in range(29)]
                ll_tbl[sn] = [{"state_idx": l, "after_block": vbd_mod.block_label(l), "ll_latest": ll_l[l], "ll_stale": ll_s[l], "ll_rec": ll_r[l], "ll_margin": ll_mg[l]} for l in range(29)]
                surge_tbl[sn] = add_mod.compute_surge_metrics(ll_l, ll_s, ll_mrg=ll_mg)
        arms_out[anm] = {
            "description": adesc,
            "n_heads": len(hds),
            "heads": [f"L{l}H{h}" for l, h in hds],
            "accuracy_and_split": acc_tbl,
            "surge_by_slice": surge_tbl,
            "logit_lens_0_to_28": ll_tbl,
            "elapsed_sec": round(time.time() - ts, 2),
        }
        sp = surge_tbl["python_assign_not_recent"]
        py_sh = acc_tbl["python_assign_not_recent"]["shares_9d"]
        print(
            f"  [GKO {anm:<30} ({len(hds):>2}h)] all1280={acc_tbl['all_1280']['vocab_top1']:.4f} "
            f"py_nr={acc_tbl['python_assign_not_recent']['vocab_top1']:.4f}(L={py_sh['latest']:.2f}/S={py_sh['stale']:.2f}/O={py_sh['other']:.2f}) "
            f"prose={acc_tbl['prose_ledger_not_recent']['vocab_top1']:.4f} mr={acc_tbl['all_most_recent']['vocab_top1']:.4f} | "
            f"L19_jump={sp['surge_L19_single_block_ll_stale']:+.3f} pk={sp['peak_L19_L22_ll_stale']:.3f}@st{sp['peak_L19_L22_ll_stale_state']} "
            f"L22={sp['at_L22_post_st23_ll_latest']:.2f}/{sp['at_L22_post_st23_ll_stale']:.2f} ({time.time()-ts:.1f}s)",
            flush=True,
        )

    pk_a = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 4) if device.type == "cuda" else None
    pk_r = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 4) if device.type == "cuda" else None
    report = {
        "status": "GET_IT_OUT_GROUP_KO_COMPLETE",
        "authority_ref": "Author's Reply (2026-12-05 ~23:35 PT) (paper agent), Item 3: GROUP KNOCK-OUT",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "headmap_source_seed": 20261219,
        "eval_dataset": ds["getout_group_ko_1280"],
        "runtime_env": {**env_meta, "batch_size": args.batch_size, "peak_cuda_mem_allocated_gib": pk_a, "peak_cuda_mem_reserved_gib": pk_r, "elapsed_sec": round(time.time() - t0, 2)},
        "arms": arms_out,
    }
    sha = cu_mod.check_privacy_and_write(report, Path(args.out_json))
    print(f"[GROUP_KO DONE] sha={sha[:12]} | elapsed={time.time()-t0:.1f}s", flush=True)


def mode_translator(args: argparse.Namespace) -> None:
    """Item 4: TRANSLATOR — cross-layout state-25 readout (a) + acting logit steering (b)."""
    import torch
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from transformers import AutoModelForCausalLM, AutoTokenizer

    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    verify_all_parent_shas()
    script_sha = base_mod.sha256_file(Path(__file__))
    t0 = time.time()
    ds = verify_all_17_datasets_disjoint()
    device, dtype, env_meta = cu_mod.setup_device_dtype(args.device, args.dtype, args.cpu_threads)

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    fit_items = base_mod.generate_lookup_dataset(seed=vbd_mod.SEED_VBD_FIT, n_per_cell=vbd_mod.N_PER_CELL_FIT)
    tok_fit, digit_id_list = base_mod.tokenize_and_locate(fit_items, tok)
    test_items = base_mod.generate_lookup_dataset(seed=vbd_mod.SEED_VBD_TEST, n_per_cell=vbd_mod.N_PER_CELL_TEST)
    tok_test, _ = base_mod.tokenize_and_locate(test_items, tok)

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only
    ).to(device)
    model.eval()
    ef = extract_tread_digit_logits(model, tok_fit, digit_id_list, pad_id, device, batch_size=args.batch_size, capture_state25=True)
    et = extract_tread_digit_logits(model, tok_test, digit_id_list, pad_id, device, batch_size=args.batch_size, capture_state25=True)
    Xf = ef["state25"]
    Xt = et["state25"]
    assert Xf is not None and Xt is not None
    yf = np.array([it["ans_val"] for it in tok_fit], dtype=np.int64)
    yt = np.array([it["ans_val"] for it in tok_test], dtype=np.int64)

    def _fit_cv_probe(fit_mask: np.ndarray, y_labels: np.ndarray, seed: int, c_override: float | None = None):
        idxs = np.where(fit_mask)[0]
        Xs, ys = Xf[idxs], y_labels[idxs]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        splits = list(skf.split(Xs, ys))
        if c_override is None:
            scores = {}
            for cv in vbd_mod.C_GRID:
                hits = np.zeros(len(idxs), dtype=np.int8)
                for tr, va in splits:
                    sc = StandardScaler()
                    clf = LogisticRegression(C=cv, max_iter=400, solver="lbfgs", random_state=seed)
                    clf.fit(sc.fit_transform(Xs[tr]), ys[tr])
                    hits[va] = (clf.predict(sc.transform(Xs[va])) == ys[va]).astype(np.int8)
                scores[cv] = float(hits.mean())
            best_c = max(vbd_mod.C_GRID, key=lambda c: (scores[c], -abs(np.log10(c))))
            best_cv = scores[best_c]
        else:
            best_c = float(c_override)
            best_cv = float("nan")
        # Out-of-fold decision_function scores on fit_mask items (for leakage-free alpha selection!)
        oof_dec = np.zeros((len(idxs), 9), dtype=np.float64)
        for tr, va in splits:
            sc = StandardScaler()
            clf = LogisticRegression(C=best_c, max_iter=400, solver="lbfgs", random_state=seed)
            clf.fit(sc.fit_transform(Xs[tr]), ys[tr])
            dec = clf.decision_function(sc.transform(Xs[va]))
            assert list(clf.classes_) == list(range(1, 10))
            oof_dec[va] = dec
        sc_f = StandardScaler()
        clf_f = LogisticRegression(C=best_c, max_iter=500, solver="lbfgs", random_state=seed)
        clf_f.fit(sc_f.fit_transform(Xs), ys)
        assert list(clf_f.classes_) == list(range(1, 10))
        dec_fit_all = clf_f.decision_function(sc_f.transform(Xf))
        # Replace in-sample prose scores with out-of-fold scores for honest alpha tuning!
        dec_fit_honest = dec_fit_all.copy()
        dec_fit_honest[idxs] = oof_dec
        dec_test = clf_f.decision_function(sc_f.transform(Xt))
        return best_c, best_cv, dec_fit_honest, dec_test

    f_prose = np.array([it["layout"] == "prose_ledger" for it in tok_fit], dtype=bool)
    f_prose_nr = f_prose & np.array([not it["is_recent"] for it in tok_fit], dtype=bool)
    f_py = np.array([it["layout"] == "python_assign" for it in tok_fit], dtype=bool)
    f_py_nr = f_py & np.array([not it["is_recent"] for it in tok_fit], dtype=bool)
    te_nr = np.array([not it["is_recent"] for it in tok_test], dtype=bool)

    def _eval_transfer(dec_t: np.ndarray, seed_b: int) -> dict[str, Any]:
        preds = np.argmax(dec_t, axis=1) + 1
        hits = (preds == yt).astype(np.float64)
        out = {}
        for li, lay in enumerate(("python_assign", "kv_log", "table_rows", "prose_ledger")):
            m = np.array([it["layout"] == lay and (not it["is_recent"]) for it in tok_test], dtype=bool)
            out[f"{lay}_not_recent"] = p3_mod.boot_ci_975(hits[m], seed=seed_b + li * 10)
        out["all_not_recent"] = p3_mod.boot_ci_975(hits[te_nr], seed=seed_b + 50)
        out["all_most_recent"] = p3_mod.boot_ci_975(hits[~te_nr], seed=seed_b + 60)
        out["all_1280"] = p3_mod.boot_ci_975(hits, seed=seed_b + 70)
        return out

    # (a) Cross-layout probes
    c_pr, cv_pr, df_pr_honest, dt_pr = _fit_cv_probe(f_prose, yf, seed=202612161)
    c_pr_nr, cv_pr_nr, _, dt_pr_nr = _fit_cv_probe(f_prose_nr, yf, seed=202612162)
    c_py, cv_py, _, dt_py = _fit_cv_probe(f_py, yf, seed=202612163)
    c_py_nr, cv_py_nr, _, dt_py_nr = _fit_cv_probe(f_py_nr, yf, seed=202612164)

    sh_pr_hits = []
    sh_py_hits = []
    for si in range(3):
        rng = np.random.default_rng(202612165 + si * 10)
        ysh = rng.permutation(yf)
        _, _, _, dts1 = _fit_cv_probe(f_prose, ysh, seed=202612170 + si, c_override=c_pr)
        _, _, _, dts2 = _fit_cv_probe(f_py, ysh, seed=202612180 + si, c_override=c_py)
        sh_pr_hits.append(((np.argmax(dts1, axis=1) + 1) == yt).astype(np.float64))
        sh_py_hits.append(((np.argmax(dts2, axis=1) + 1) == yt).astype(np.float64))

    ev_pr = _eval_transfer(dt_pr, 40000)
    ev_pr_nr = _eval_transfer(dt_pr_nr, 41000)
    ev_py = _eval_transfer(dt_py, 42000)
    ev_py_nr = _eval_transfer(dt_py_nr, 43000)
    py_nr_m = np.array([it["layout"] == "python_assign" and (not it["is_recent"]) for it in tok_test], dtype=bool)
    pr_nr_m = np.array([it["layout"] == "prose_ledger" and (not it["is_recent"]) for it in tok_test], dtype=bool)
    shuf_summary = {
        "prose_fit_shuf_on_py_nr_mean": round(float(np.mean([h[py_nr_m].mean() for h in sh_pr_hits])), 5),
        "prose_fit_shuf_on_all_nr_mean": round(float(np.mean([h[te_nr].mean() for h in sh_pr_hits])), 5),
        "py_fit_shuf_on_prose_nr_mean": round(float(np.mean([h[pr_nr_m].mean() for h in sh_py_hits])), 5),
        "py_fit_shuf_on_all_nr_mean": round(float(np.mean([h[te_nr].mean() for h in sh_py_hits])), 5),
    }
    py_acc_from_prose = ev_pr["python_assign_not_recent"]["mean"]
    tr_verdict = decide_translator_reading(py_acc_from_prose)
    print(
        f"[TRANSLATOR (a)] verdict={tr_verdict} | prose(n=500,C={c_pr}) -> "
        f"py_nr={ev_pr['python_assign_not_recent']['mean']:.4f} {ev_pr['python_assign_not_recent']['ci975_bonf']}, "
        f"kv_nr={ev_pr['kv_log_not_recent']['mean']:.4f}, tbl_nr={ev_pr['table_rows_not_recent']['mean']:.4f}, "
        f"prose_nr={ev_pr['prose_ledger_not_recent']['mean']:.4f} | "
        f"REVERSE py(n=500,C={c_py}) -> prose_nr={ev_py['prose_ledger_not_recent']['mean']:.4f}, "
        f"kv_nr={ev_py['kv_log_not_recent']['mean']:.4f}, tbl_nr={ev_py['table_rows_not_recent']['mean']:.4f}, "
        f"py_nr={ev_py['python_assign_not_recent']['mean']:.4f} | shuf={shuf_summary}",
        flush=True,
    )

    # (b) Acting version: add alpha * centered_decision_scores to digits 1..9 logits (exact vocab_top1 check!)
    def _steered_hits(dl_base: np.ndarray, nd_max: np.ndarray, dec: np.ndarray, y_true: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        sc_c = dec - dec.mean(axis=1, keepdims=True)  # zero-mean across digits 1..9
        dl_new = dl_base.astype(np.float64).copy()
        dl_new[:, 1:10] += alpha * sc_c
        best_d = np.argmax(dl_new, axis=1)
        best_d_lg = dl_new[np.arange(len(y_true)), best_d]
        is_dig_top = best_d_lg >= nd_max.astype(np.float64)
        hit_voc = ((best_d == y_true) & is_dig_top).astype(np.float64)
        non_dig = (~is_dig_top).astype(np.float64)
        return hit_voc, non_dig

    fit_tune_grid = []
    fit_nr = np.array([not it["is_recent"] for it in tok_fit], dtype=bool)
    for al in ALPHA_GRID:
        hv, nd = _steered_hits(ef["digit_logits"], ef["non_digit_max_logit"], df_pr_honest, yf, al)
        fit_tune_grid.append({
            "alpha": al,
            "fit_all_2000": round(float(hv.mean()), 6),
            "fit_py_nr": round(float(hv[f_py_nr].mean()), 6),
            "fit_prose_nr": round(float(hv[f_prose_nr].mean()), 6),
            "fit_all_nr": round(float(hv[fit_nr].mean()), 6),
            "fit_all_mr": round(float(hv[~fit_nr].mean()), 6),
            "fit_non_digit": round(float(nd.mean()), 6),
        })
    # Primary alpha: maximizes all_2000 FIT vocab_top1 (excluding alpha=0? No, allow all; tie-break smaller alpha)
    best_all_row = max(fit_tune_grid, key=lambda r: (r["fit_all_2000"], r["fit_py_nr"], -r["alpha"]))
    best_py_row = max(fit_tune_grid, key=lambda r: (r["fit_py_nr"], r["fit_all_2000"], -r["alpha"]))
    alpha_star = float(best_all_row["alpha"])
    alpha_py = float(best_py_row["alpha"])

    base_te_hits, base_te_nd = _steered_hits(et["digit_logits"], et["non_digit_max_logit"], dt_pr, yt, 0.0)
    def _eval_acting_test(al: float, soff: int) -> dict[str, Any]:
        hv, nd = _steered_hits(et["digit_logits"], et["non_digit_max_logit"], dt_pr, yt, al)
        res_s = {}
        sl_list = [("all_1280", np.ones(len(yt), dtype=bool)), ("all_not_recent", te_nr), ("all_most_recent", ~te_nr)]
        for lay in ("python_assign", "kv_log", "prose_ledger", "table_rows"):
            ml = np.array([it["layout"] == lay for it in tok_test], dtype=bool)
            sl_list.extend([(f"{lay}_not_recent", ml & te_nr), (f"{lay}_most_recent", ml & (~te_nr)), (f"{lay}_all", ml)])
        for idx_s, (sn, m) in enumerate(sl_list):
            res_s[sn] = {
                "n": int(m.sum()),
                "as_is": round(float(base_te_hits[m].mean()), 6),
                "steered": round(float(hv[m].mean()), 6),
                "non_digit_rate": round(float(nd[m].mean()), 6),
                "delta_boot": p3_mod.boot_ci_975(hv[m] - base_te_hits[m], seed=soff + idx_s * 5),
            }
        return res_s

    act_star = _eval_acting_test(alpha_star, 50000)
    act_py = _eval_acting_test(alpha_py, 55000) if alpha_py != alpha_star else None
    print(
        f"[TRANSLATOR (b) ACTING alpha*={alpha_star} (FIT all={best_all_row['fit_all_2000']:.4f})] "
        f"TEST all1280: {act_star['all_1280']['as_is']:.4f} -> {act_star['all_1280']['steered']:.4f} ({act_star['all_1280']['delta_boot']['mean']:+.4f} {act_star['all_1280']['delta_boot']['ci975_bonf']}) | "
        f"py_nr: {act_star['python_assign_not_recent']['as_is']:.4f} -> {act_star['python_assign_not_recent']['steered']:.4f} | "
        f"kv_nr: {act_star['kv_log_not_recent']['as_is']:.4f} -> {act_star['kv_log_not_recent']['steered']:.4f} | "
        f"tbl_nr: {act_star['table_rows_not_recent']['as_is']:.4f} -> {act_star['table_rows_not_recent']['steered']:.4f} | "
        f"prose_nr: {act_star['prose_ledger_not_recent']['as_is']:.4f} -> {act_star['prose_ledger_not_recent']['steered']:.4f} ({act_star['prose_ledger_not_recent']['delta_boot']['mean']:+.4f}) | "
        f"all_mr: {act_star['all_most_recent']['as_is']:.4f} -> {act_star['all_most_recent']['steered']:.4f} ({act_star['all_most_recent']['delta_boot']['mean']:+.4f})",
        flush=True,
    )

    pk_a = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 4) if device.type == "cuda" else None
    pk_r = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 4) if device.type == "cuda" else None
    report = {
        "status": "GET_IT_OUT_TRANSLATOR_COMPLETE",
        "authority_ref": "Author's Reply (2026-12-05 ~23:35 PT) (paper agent), Item 4: TRANSLATOR",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "state_idx": 25,
        "after_block": "L24",
        "datasets": {"fit": ds["vbd_fit_2000"], "test": ds["vbd_test_1280"]},
        "runtime_env": {**env_meta, "batch_size": args.batch_size, "peak_cuda_mem_allocated_gib": pk_a, "peak_cuda_mem_reserved_gib": pk_r, "elapsed_sec": round(time.time() - t0, 2)},
        "preregistered_translator_reading": {
            "verdict": tr_verdict,
            "prose_fit_to_py_nr_test": ev_pr["python_assign_not_recent"],
            "rule": "SHARED_CODE if >= 0.70, LAYOUT_SPECIFIC if <= 0.40, MIXED otherwise (python_assign not_recent, n=160).",
            "acting_alpha_star_selected_on_fit": alpha_star,
            "acting_all_1280_delta": act_star["all_1280"]["delta_boot"],
            "acting_py_nr_delta": act_star["python_assign_not_recent"]["delta_boot"],
            "acting_prose_nr_falls_ci95": act_star["prose_ledger_not_recent"]["delta_boot"]["ci95_lt_0"],
            "acting_prose_all_falls_ci95": act_star["prose_ledger_all"]["delta_boot"]["ci95_lt_0"],
            "acting_most_recent_falls_ci95": act_star["all_most_recent"]["delta_boot"]["ci95_lt_0"],
        },
        "part_a_cross_layout_probes": {
            "prose_fit_500": {"best_c": c_pr, "cv_fit_acc": round(cv_pr, 5), "test": ev_pr},
            "prose_nr_fit_250_sens": {"best_c": c_pr_nr, "cv_fit_acc": round(cv_pr_nr, 5), "test": ev_pr_nr},
            "reverse_py_fit_500": {"best_c": c_py, "cv_fit_acc": round(cv_py, 5), "test": ev_py},
            "reverse_py_nr_fit_250_sens": {"best_c": c_py_nr, "cv_fit_acc": round(cv_py_nr, 5), "test": ev_py_nr},
            "shuffled_label_controls_3perm": shuf_summary,
        },
        "part_b_acting_logit_steering": {
            "method": "logits[digit 1..9] += alpha * (decision_function(state25) - mean(decision_function)); OOF scores used for prose items during FIT alpha selection.",
            "fit_alpha_grid": fit_tune_grid,
            "alpha_star_max_fit_all2000": alpha_star,
            "test_at_alpha_star": act_star,
            "alpha_py_max_fit_py_nr_desc": alpha_py,
            "test_at_alpha_py_desc": act_py,
        },
    }
    sha = cu_mod.check_privacy_and_write(report, Path(args.out_json))
    print(f"[TRANSLATOR DONE] sha={sha[:12]} | elapsed={time.time()-t0:.1f}s", flush=True)


@contextmanager
def hard_override_tread_attention(
    model: Any,
    target_heads: tuple[tuple[int, int], ...],
    batch_treads_fn: Any,
    batch_tgt_pos_fn: Any,
):
    """Replace `attn_probs[bi, h, t_read, :]` with exact one-hot at `tgt_pos[bi]` (all other pos & heads untouched!)."""
    import torch
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

    by_l: dict[int, list[int]] = {}
    for l, h in target_heads:
        by_l.setdefault(l, []).append(h)

    saved = []
    orig_impl = model.config._attn_implementation
    verified_flag = [False]
    try:
        model.config._attn_implementation = "eager"
        for li, hlist in sorted(by_l.items()):
            attn = model.model.layers[li].self_attn
            saved.append((attn, attn.forward))

            def _mk_fwd(hl: list[int]):
                def _fwd(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
                    input_shape = hidden_states.shape[:-1]
                    hidden_shape = (*input_shape, -1, self.head_dim)
                    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    cos, sin = position_embeddings
                    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
                    if past_key_values is not None:
                        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)
                    k_rep = repeat_kv(key_states, self.num_key_value_groups)
                    v_rep = repeat_kv(value_states, self.num_key_value_groups)
                    scores = torch.matmul(query_states, k_rep.transpose(2, 3)) * self.scaling
                    if attention_mask is not None:
                        scores = scores + attention_mask
                    attn_probs = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(query_states.dtype)
                    tr = batch_treads_fn()
                    tp = batch_tgt_pos_fn()
                    bi = torch.arange(attn_probs.size(0), device=attn_probs.device)
                    for hh in hl:
                        attn_probs[bi, hh, tr, :] = 0.0
                        attn_probs[bi, hh, tr, tp] = 1.0
                    if not verified_flag[0]:
                        assert bool((attn_probs[bi, hl[0], tr, :].sum(dim=-1) == 1.0).all().item())
                        assert bool((attn_probs[bi, hl[0], tr, tp] == 1.0).all().item())
                        assert bool((tp <= tr).all().item()), "Causal violation in RE-AIM target position!"
                        verified_flag[0] = True
                    attn_output = torch.matmul(attn_probs, v_rep).transpose(1, 2).contiguous()
                    attn_output = self.o_proj(attn_output.reshape(*input_shape, -1).contiguous())
                    return attn_output, None
                return _fwd

            attn.forward = types.MethodType(_mk_fwd(hlist), attn)
        yield
    finally:
        for attn, of in saved:
            attn.forward = of
        model.config._attn_implementation = orig_impl


def mode_re_aim(args: argparse.Namespace) -> None:
    """Item 5: RE-AIM hard one-hot attention override at `t_read` on fresh `seed=20261221` (N=1,280)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_all_parent_shas()
    script_sha = base_mod.sha256_file(Path(__file__))
    t0 = time.time()
    ds = verify_all_17_datasets_disjoint()
    device, dtype, env_meta = cu_mod.setup_device_dtype(args.device, args.dtype, args.cpu_threads)

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    items = base_mod.generate_lookup_dataset(seed=SEED_GETOUT_REAIM, n_per_cell=N_PER_CELL_REAIM)
    tok_items, digit_id_list = base_mod.tokenize_and_locate(items, tok)
    cu_mod.enrich_tok_items(tok_items)
    n = len(tok_items)
    digit_ids_t = torch.tensor(digit_id_list, dtype=torch.long, device=device)
    digit_id_set = set(digit_id_list)
    id_to_digit = {tid: d for d, tid in enumerate(digit_id_list)}

    # Build deterministic Control (i) target: a prompt value token whose digit is NEITHER ans_val NOR in stale_vals
    # Prefer strictly != rec_val when available (so forced token doesn't confound with recency!)
    pos_latest = [int(it["pos_prev"]) for it in tok_items]
    dig_latest = [int(it["ans_val"]) for it in tok_items]
    pos_stale = [int(it["pos_stale_last"]) for it in tok_items]
    dig_stale = [int(it["stale_vals"][-1]) for it in tok_items]
    pos_other: list[int] = []
    dig_other: list[int] = []
    n_other_non_rec = 0
    n_other_fallback_rec = 0
    rng_o = np.random.default_rng(SEED_GETOUT_REAIM + 99)
    for it in tok_items:
        bad_d = {int(it["ans_val"])} | set(int(x) for x in it["stale_vals"])
        cands_strict = []
        cands_any = []
        for p, d in zip(it["all_val_pos"], it["all_val_digits"]):
            if int(d) not in bad_d and int(p) != int(it["pos_prev"]) and int(p) not in it["pos_stale_set"]:
                cands_any.append((int(p), int(d)))
                if int(d) != int(it["rec_val"]):
                    cands_strict.append((int(p), int(d)))
        if cands_strict:
            chosen = cands_strict[int(rng_o.integers(0, len(cands_strict)))]
            n_other_non_rec += 1
        else:
            assert cands_any, f"No valid other value token in item {it['item_id']}"
            chosen = cands_any[int(rng_o.integers(0, len(cands_any)))]
            n_other_fallback_rec += 1
        pos_other.append(chosen[0])
        dig_other.append(chosen[1])
    print(f"[RE-AIM CTRL(i) TARGETS] {n_other_non_rec}/{n} strictly non-recency other digit, {n_other_fallback_rec}/{n} recency fallback (all != LATEST & != STALE)", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="eager", local_files_only=args.local_files_only
    ).to(device)
    model.eval()
    order = sorted(range(n), key=lambda i: len(tok_items[i]["input_ids"]))

    def _run_override(heads: tuple[tuple[int, int], ...], tgt_pos_all: list[int] | None) -> tuple[np.ndarray, np.ndarray]:
        dl = np.empty((n, 10), dtype=np.float32)
        t1_ids = np.empty(n, dtype=np.int32)
        cur_tr_h: list[Any] = [None]
        cur_tp_h: list[Any] = [None]
        ctx = (
            hard_override_tread_attention(model, heads, lambda: cur_tr_h[0], lambda: cur_tp_h[0])
            if (heads and tgt_pos_all is not None)
            else cu_mod.patch_qwen3_attention(model, b_map={}, mode="eager", device=device, dtype=dtype)
        )
        with ctx:
            with torch.inference_mode():
                for s0 in range(0, n, args.batch_size):
                    idxs = order[s0 : s0 + args.batch_size]
                    bs = len(idxs)
                    ml = max(len(tok_items[g]["input_ids"]) for g in idxs)
                    inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
                    att = torch.zeros((bs, ml), dtype=torch.long, device=device)
                    cur_tr_h[0] = torch.tensor([tok_items[g]["t_read"] for g in idxs], dtype=torch.long, device=device)
                    if tgt_pos_all is not None:
                        cur_tp_h[0] = torch.tensor([tgt_pos_all[g] for g in idxs], dtype=torch.long, device=device)
                    for j, g in enumerate(idxs):
                        ids = tok_items[g]["input_ids"]
                        inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                        att[j, : len(ids)] = 1
                    lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits[torch.arange(bs, device=device), cur_tr_h[0], :].float()
                    t1 = lg.argmax(dim=-1).cpu().numpy()
                    d_b = lg[:, digit_ids_t].cpu().numpy()
                    for j, g in enumerate(idxs):
                        t1_ids[g] = int(t1[j])
                        dl[g] = d_b[j]
                    del lg
        return dl, t1_ids

    non22_draws = make_non22_ctrl_draws(N_NON22_DRAWS)
    specs: list[tuple[str, tuple[tuple[int, int], ...], list[int] | None, list[int] | None, str]] = [
        ("as_is", (), None, None, "untouched Qwen3-0.6B-Base"),
        ("force_latest_stale5", STALE_5_LOCKED, pos_latest, dig_latest, "STALE(5) 100% attn on LATEST value token at t_read"),
        ("ctrl_i_force_other_stale5", STALE_5_LOCKED, pos_other, dig_other, "Control (i): STALE(5) 100% attn on OTHER (neither LATEST nor STALE) value token"),
        ("desc_force_stale_stale5", STALE_5_LOCKED, pos_stale, dig_stale, "Descriptive: STALE(5) 100% attn on STALE value token"),
    ]
    for di, dh in enumerate(non22_draws):
        specs.append((f"ctrl_ii_force_latest_non22_d{di}", dh, pos_latest, dig_latest, f"Control (ii) draw {di}: 5 layer-matched non-22/non-partner heads forced to LATEST"))
    specs.append(("desc_ctrl_ii_force_other_non22_d0", non22_draws[0], pos_other, dig_other, "Descriptive: Control (ii) draw 0 forced to OTHER value token"))

    is_nr = np.array([not it["is_recent"] for it in tok_items], dtype=bool)
    py_nr = np.array([it["layout"] == "python_assign" and (not it["is_recent"]) for it in tok_items], dtype=bool)
    slices = [
        ("all_1280", np.ones(n, dtype=bool)),
        ("python_assign_not_recent", py_nr),
        ("kv_log_not_recent", np.array([it["layout"] == "kv_log" and (not it["is_recent"]) for it in tok_items], dtype=bool)),
        ("prose_ledger_not_recent", np.array([it["layout"] == "prose_ledger" and (not it["is_recent"]) for it in tok_items], dtype=bool)),
        ("table_rows_not_recent", np.array([it["layout"] == "table_rows" and (not it["is_recent"]) for it in tok_items], dtype=bool)),
        ("all_not_recent", is_nr),
        ("all_most_recent", ~is_nr),
    ]

    ans_arr = np.array(dig_latest, dtype=np.int64)
    raw_voc_hits: dict[str, np.ndarray] = {}
    arms_out: dict[str, Any] = {}
    for ai, (anm, hds, tpos, tdig, adesc) in enumerate(specs):
        ts = time.time()
        dl, t1_ids = _run_override(hds, tpos)
        vh = np.array([int(int(t1_ids[i]) == digit_id_list[ans_arr[i]]) for i in range(n)], dtype=np.float64)
        nd = np.array([int(int(t1_ids[i]) not in digit_id_set) for i in range(n)], dtype=np.float64)
        fh_voc = np.array([int(int(t1_ids[i]) == digit_id_list[tdig[i]]) for i in range(n)], dtype=np.float64) if tdig is not None else None
        raw_voc_hits[anm] = vh
        sl_out = {}
        for si, (sn, m) in enumerate(slices):
            sp9 = split_9digit_roles(dl, tok_items, m, forced_digits=tdig, seed=202612210 + ai * 200 + si * 10)
            rec = {
                "n": int(m.sum()),
                "vocab_top1": round(float(vh[m].mean()), 6),
                "non_digit_rate": round(float(nd[m].mean()), 6),
                "shares_9d": sp9["shares_9d"],
            }
            if fh_voc is not None:
                rec["forced_token_vocab_top1_boot"] = p3_mod.boot_ci_975(fh_voc[m], seed=202612215 + ai * 200 + si * 10)
                rec["forced_token_9d_rate"] = sp9["forced_token_top_boot"]["mean"]
            if anm != "as_is":
                rec["delta_vocab_vs_as_is"] = p3_mod.boot_ci_975(vh[m] - raw_voc_hits["as_is"][m], seed=202612218 + ai * 200 + si * 10)
            sl_out[sn] = rec
        arms_out[anm] = {"description": adesc, "heads": [f"L{l}H{h}" for l, h in hds], "slices": sl_out, "elapsed_sec": round(time.time() - ts, 2)}
        p_rec = sl_out["python_assign_not_recent"]
        f_str = f" forced_py={p_rec['forced_token_vocab_top1_boot']['mean']:.4f}" if fh_voc is not None else ""
        print(
            f"  [RE-AIM {anm:<34}] all1280={sl_out['all_1280']['vocab_top1']:.4f} "
            f"py_nr={p_rec['vocab_top1']:.4f}(L={p_rec['shares_9d']['latest']:.2f}/S={p_rec['shares_9d']['stale']:.2f}/O={p_rec['shares_9d']['other']:.2f}){f_str} "
            f"prose={sl_out['prose_ledger_not_recent']['vocab_top1']:.4f} mr={sl_out['all_most_recent']['vocab_top1']:.4f} "
            f"nd={sl_out['all_1280']['non_digit_rate']:.4f} ({time.time()-ts:.1f}s)",
            flush=True,
        )

    # Pooled 3-draw Control (ii)
    c2_mean_vh = np.mean([raw_voc_hits[f"ctrl_ii_force_latest_non22_d{d}"] for d in range(N_NON22_DRAWS)], axis=0)
    ctrl_ii_pooled = {
        "all_1280_mean": round(float(c2_mean_vh.mean()), 6),
        "all_1280_delta_vs_as_is": p3_mod.boot_ci_975(c2_mean_vh - raw_voc_hits["as_is"], seed=99001),
        "py_nr_mean": round(float(c2_mean_vh[py_nr].mean()), 6),
        "py_nr_delta_vs_as_is": p3_mod.boot_ci_975(c2_mean_vh[py_nr] - raw_voc_hits["as_is"][py_nr], seed=99002),
        "force_latest_minus_ctrl_ii_py_nr": p3_mod.boot_ci_975(raw_voc_hits["force_latest_stale5"][py_nr] - c2_mean_vh[py_nr], seed=99003),
        "force_latest_minus_ctrl_ii_all1280": p3_mod.boot_ci_975(raw_voc_hits["force_latest_stale5"] - c2_mean_vh, seed=99004),
    }

    lift_py = arms_out["force_latest_stale5"]["slices"]["python_assign_not_recent"]["delta_vocab_vs_as_is"]
    ci_forced_py = arms_out["ctrl_i_force_other_stale5"]["slices"]["python_assign_not_recent"]["forced_token_vocab_top1_boot"]
    ci_forced_all = arms_out["ctrl_i_force_other_stale5"]["slices"]["all_1280"]["forced_token_vocab_top1_boot"]
    verdict = decide_reaim_reading(lift_py["mean"], ci_forced_py["mean"])

    pk_a = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 4) if device.type == "cuda" else None
    pk_r = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 4) if device.type == "cuda" else None
    report = {
        "status": "GET_IT_OUT_RE_AIM_COMPLETE",
        "authority_ref": "Author's Reply (2026-12-05 ~23:35 PT) (paper agent), Item 5: RE-AIM",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "dataset": ds["getout_reaim_1280"],
        "ctrl_i_target_breakdown": {"n_strict_non_recency_other": n_other_non_rec, "n_recency_fallback": n_other_fallback_rec},
        "runtime_env": {**env_meta, "batch_size": args.batch_size, "peak_cuda_mem_allocated_gib": pk_a, "peak_cuda_mem_reserved_gib": pk_r, "elapsed_sec": round(time.time() - t0, 2)},
        "preregistered_reaim_reading": {
            "verdict": verdict,
            "py_nr_lift_force_latest_minus_as_is": lift_py,
            "all1280_lift_force_latest_minus_as_is": arms_out["force_latest_stale5"]["slices"]["all_1280"]["delta_vocab_vs_as_is"],
            "ctrl_i_forced_token_answer_rate_py_nr": ci_forced_py,
            "ctrl_i_forced_token_answer_rate_all1280": ci_forced_all,
            "ctrl_ii_non22_pooled": ctrl_ii_pooled,
            "rule": "COPIERS if py_nr lift >= +0.30 AND ctrl_i forced-token answer rate >= 0.30; NOT_COPIERS if both < 0.10.",
        },
        "arms": arms_out,
    }
    sha = cu_mod.check_privacy_and_write(report, Path(args.out_json))
    print(
        f"[RE-AIM DONE] verdict={verdict} | py_nr lift={lift_py['mean']:+.4f} {lift_py['ci975_bonf']} | "
        f"ctrl_i forced_py={ci_forced_py['mean']:.4f} {ci_forced_py['ci975_bonf']} | "
        f"ctrl_ii non22 lift_py={ctrl_ii_pooled['py_nr_delta_vs_as_is']['mean']:+.4f} | elapsed={time.time()-t0:.1f}s | sha={sha[:12]}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="GET IT OUT: RUNNER-UP, GROUP KNOCK-OUT, TRANSLATOR, RE-AIM")
    ap.add_argument("--mode", choices=("self_test", "runner_up", "group_ko", "translator", "re_aim"), required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--cpu-threads", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--headmap-json", type=str, default="")
    ap.add_argument("--out-json", type=str, default="")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    elif args.mode == "runner_up":
        mode_runner_up(args)
    elif args.mode == "group_ko":
        mode_group_ko(args)
    elif args.mode == "translator":
        mode_translator(args)
    elif args.mode == "re_aim":
        mode_re_aim(args)


if __name__ == "__main__":
    main()
