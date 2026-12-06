#!/usr/bin/env python3
"""
HEAD FUNCTION MAP Additions (c) & (d) + VALUE BY DEPTH Side-by-Side Comparison.
Authority: Author's Reply (2026-12-05 ~23:20 PT) (paper agent), Points 2 & 3.

Reuses WITHOUT modifying all prior pre-registered scripts:
  - `run_exploratory_qwen06b_cold_heads_cuda.py` (`15ab89e6...`)
  - `run_exploratory_qwen06b_cool_uncool.py` (`8e765dc0...`)
  - `run_exploratory_qwen06b_aimed_dial_part3.py` (`42c8c217...`)
  - `run_exploratory_qwen06b_value_by_depth.py` (`85706f56...`)
  - `run_exploratory_qwen06b_part4_and_headmap.py` (`944d7ac7...`)

Modes:
  - `--mode self_test`: verifies all 5 parent SHAs, head-group definitions, & surge calculation helper.
  - `--mode group_ko`: (c) Simultaneous mean-ablation knock-outs on HEADMAP set (`seed=20261219`, N=400, fp32):
      * `as_is`
      * `ko_stale6_L19_L22`  = (L19H5, L19H4, L19H13, L20H14, L21H10, L22H7)
      * `ko_latest5_L16_L18` = (L18H2, L16H7, L17H2, L17H1, L18H4)
      * `ko_latest4_no_l18h4` = (L18H2, L16H7, L17H2, L17H1) [descriptive sensitivity]
      Evaluated under BOTH `t_read` (primary) and `all_pos` (sensitivity) mean ablation, with
      all_400, python_assign not_recent, prose_ledger not_recent, kv_log_nr, table_rows_nr,
      all_nr, all_mr, error types, and full `0..28` by-layer logit lens!
  - `--mode reversed_vbd`: (d) Full `0..28` logit lens + linear probes (`all_2000` + `nr_1000` + 3 shuffles)
      under `REVERSED` (`b=0.25` on LATEST(5), `b=1.5` on STALE(5)) on the EXACT `VALUE BY DEPTH` split
      (`FIT seed=20261216 N=2,000`, `TEST seed=20261217 N=1,280`, uniform fp32 TF32 OFF) for exact
      1-to-1 layer comparison against `step0_untouched`!
  - `--mode compare_vbd`: Builds compact side-by-side `0..28` table & the 3 headline metrics per model
      (`step0_untouched`, `REVERSED`, 3-seed `a`, 3-seed `b_prime`):
        1. Gap (best-layer LATEST probe minus output)
        2. Stale surge across L19-L22 (st=20 single-block, st=20..23 peak, st=23 net minus st=19)
        3. LATEST & STALE logit-lens shares at L22 (`st=23`, post-L22; `st=22` pre-L22 beside it).

Inference only. Zero downloads (--local-files-only). Zero Mac files. Zero paper/ edits.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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

EXPECTED_VBD_SHA = "85706f5697e4bef5805e8a5a626e5c0e8d7d4a31a695db870f86db7bac219c54"
EXPECTED_P4_SHA = "944d7ac71589a50f3aa51434d8ef04a8d2e12f44947f6366939ee890899daa71"

STALE_6_L19_L22: tuple[tuple[int, int], ...] = (
    (19, 5), (19, 4), (19, 13), (20, 14), (21, 10), (22, 7),
)
LATEST_5_L16_L18: tuple[tuple[int, int], ...] = p4_mod.LOCKED_P3_LATEST
LATEST_4_NO_L18H4: tuple[tuple[int, int], ...] = p4_mod.LOCKED_P3_LATEST_NO_L18H4
BOOT_SEED_ADD = 202612195


def compute_surge_metrics(ll_lat: list[float] | np.ndarray, ll_stl: list[float] | np.ndarray, p_stl: list[float] | None = None, ll_mrg: list[float] | None = None) -> dict[str, Any]:
    """Compute exact L19-L22 stale surge metrics (st=19 is after L18; st=20..23 are after L19..L22)."""
    la = np.asarray(ll_lat, dtype=np.float64)
    st = np.asarray(ll_stl, dtype=np.float64)
    assert len(la) == 29 and len(st) == 29
    out: dict[str, Any] = {
        "st19_after_L18_ll_latest": round(float(la[19]), 5),
        "st19_after_L18_ll_stale": round(float(st[19]), 5),
        "st20_after_L19_ll_latest": round(float(la[20]), 5),
        "st20_after_L19_ll_stale": round(float(st[20]), 5),
        "surge_L19_single_block_ll_stale": round(float(st[20] - st[19]), 5),
        "peak_L19_L22_ll_stale": round(float(st[20:24].max()), 5),
        "peak_L19_L22_ll_stale_state": int(20 + np.argmax(st[20:24])),
        "surge_L19_L22_peak_minus_L18_ll_stale": round(float(st[20:24].max() - st[19]), 5),
        "surge_L19_L22_net_st23_minus_st19_ll_stale": round(float(st[23] - st[19]), 5),
        "at_L22_post_st23_ll_latest": round(float(la[23]), 5),
        "at_L22_post_st23_ll_stale": round(float(st[23]), 5),
        "at_L22_pre_st22_after_L21_ll_latest": round(float(la[22]), 5),
        "at_L22_pre_st22_after_L21_ll_stale": round(float(st[22]), 5),
        "at_final_L27_st28_ll_latest": round(float(la[28]), 5),
        "at_final_L27_st28_ll_stale": round(float(st[28]), 5),
    }
    if p_stl is not None:
        ps = np.asarray(p_stl, dtype=np.float64)
        out["surge_L19_single_block_probe_stale"] = round(float(ps[20] - ps[19]), 5)
        out["surge_L19_L22_peak_minus_L18_probe_stale"] = round(float(ps[20:24].max() - ps[19]), 5)
        out["at_L22_post_st23_probe_stale"] = round(float(ps[23]), 5)
    if ll_mrg is not None:
        mg = np.asarray(ll_mrg, dtype=np.float64)
        out["st19_margin"] = round(float(mg[19]), 4)
        out["st20_margin"] = round(float(mg[20]), 4)
        out["st23_after_L22_margin"] = round(float(mg[23]), 4)
        out["surge_L19_L22_min_margin"] = round(float(mg[20:24].min()), 4)
        out["delta_margin_st23_minus_st19"] = round(float(mg[23] - mg[19]), 4)
    return out


def verify_parent_shas() -> None:
    assert base_mod.sha256_file(Path(base_mod.__file__)) == p4_mod.EXPECTED_BASE_SHA
    assert base_mod.sha256_file(Path(cu_mod.__file__)) == p4_mod.EXPECTED_CU_SHA
    assert base_mod.sha256_file(Path(p3_mod.__file__)) == p4_mod.EXPECTED_P3_SHA
    assert base_mod.sha256_file(Path(vbd_mod.__file__)) == EXPECTED_VBD_SHA
    assert base_mod.sha256_file(Path(p4_mod.__file__)) == EXPECTED_P4_SHA


def mode_self_test() -> None:
    verify_parent_shas()
    assert len(STALE_6_L19_L22) == 6 and set(STALE_6_L19_L22).issubset(cu_mod.FIXED_22_SET)
    assert len(LATEST_5_L16_L18) == 5 and set(LATEST_5_L16_L18).issubset(cu_mod.FIXED_22_SET)
    assert len(LATEST_4_NO_L18H4) == 4 and set(LATEST_4_NO_L18H4) == set(LATEST_5_L16_L18) - {(18, 4)}
    assert set(STALE_6_L19_L22).isdisjoint(LATEST_5_L16_L18)
    la = np.linspace(0.1, 0.2, 29)
    st = np.zeros(29)
    st[19] = 0.14
    st[20] = 0.37
    st[22] = 0.83
    st[23] = 0.80
    sm = compute_surge_metrics(la, st)
    assert abs(sm["surge_L19_single_block_ll_stale"] - 0.23) < 1e-6
    assert abs(sm["surge_L19_L22_peak_minus_L18_ll_stale"] - 0.69) < 1e-6
    assert sm["peak_L19_L22_ll_stale_state"] == 22
    print("[SELF_TEST PASS] All 5 parent SHAs verified | STALE_6 / LATEST_5 / LATEST_4 disjoint & subset of fixed 22 | surge helper OK", flush=True)


def mode_group_ko(args: argparse.Namespace) -> None:
    """(c) Simultaneous group mean-ablation knock-outs + full 0..28 by-layer logit lens."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_parent_shas()
    script_sha = base_mod.sha256_file(Path(__file__))
    t0 = time.time()
    device, dtype, env_meta = cu_mod.setup_device_dtype(args.device, args.dtype, args.cpu_threads)

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    items = base_mod.generate_lookup_dataset(seed=p4_mod.SEED_HEADMAP, n_per_cell=p4_mod.N_PER_CELL_HM)
    tok_items, digit_id_list = base_mod.tokenize_and_locate(items, tok)
    cu_mod.enrich_tok_items(tok_items)
    n = len(tok_items)
    order = sorted(range(n), key=lambda i: len(tok_items[i]["input_ids"]))

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only
    ).to(device)
    model.eval()
    head_dim = int(model.config.head_dim)

    all_target_heads = sorted(set(STALE_6_L19_L22) | set(LATEST_5_L16_L18))
    all_target_layers = sorted({l for l, _ in all_target_heads})

    # Capture set-mean pre-o_proj vectors (both at t_read AND across all valid tokens)
    z_read_sum = {lh: np.zeros(head_dim, dtype=np.float64) for lh in all_target_heads}
    z_all_sum = {lh: np.zeros(head_dim, dtype=np.float64) for lh in all_target_heads}
    alltok_cnt = 0
    cur_idxs: list[int] = []
    cur_tr: Any = None
    cur_lens: list[int] = []
    cap_hooks = []
    for li in all_target_layers:
        hs_l = [h for ll, h in all_target_heads if ll == li]
        def _mk(layer_i: int, h_list: list[int]):
            def _hk(_mod, inp):
                x = inp[0].view(len(cur_idxs), inp[0].size(1), cu_mod.N_HEADS, head_dim).float()
                bi_ar = torch.arange(len(cur_idxs), device=x.device)
                xr = x[bi_ar, cur_tr].cpu().numpy().astype(np.float64)
                for hh in h_list:
                    z_read_sum[(layer_i, hh)] += xr[:, hh, :].sum(axis=0)
                for bi, L in enumerate(cur_lens):
                    for hh in h_list:
                        z_all_sum[(layer_i, hh)] += x[bi, :L, hh, :].sum(dim=0).cpu().numpy().astype(np.float64)
            return _hk
        cap_hooks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_mk(li, hs_l)))

    try:
        with torch.inference_mode():
            for s0 in range(0, n, args.batch_size):
                cur_idxs = order[s0 : s0 + args.batch_size]
                bs = len(cur_idxs)
                cur_lens = [len(tok_items[gi]["input_ids"]) for gi in cur_idxs]
                alltok_cnt += sum(cur_lens)
                max_l = max(cur_lens)
                inp = torch.full((bs, max_l), pad_id, dtype=torch.long, device=device)
                att = torch.zeros((bs, max_l), dtype=torch.long, device=device)
                cur_tr = torch.tensor([tok_items[gi]["t_read"] for gi in cur_idxs], dtype=torch.long, device=device)
                for bi, gi in enumerate(cur_idxs):
                    inp[bi, : cur_lens[bi]] = torch.tensor(tok_items[gi]["input_ids"], dtype=torch.long, device=device)
                    att[bi, : cur_lens[bi]] = 1
                _ = model(input_ids=inp, attention_mask=att, use_cache=False)
    finally:
        for h in cap_hooks:
            h.remove()

    mean_read = {lh: (z_read_sum[lh] / n).astype(np.float32) for lh in all_target_heads}
    mean_all = {lh: (z_all_sum[lh] / alltok_cnt).astype(np.float32) for lh in all_target_heads}

    def _run_with_group_ko(heads: tuple[tuple[int, int], ...], all_pos: bool) -> dict[str, Any]:
        mv_map = mean_all if all_pos else mean_read
        by_l: dict[int, list[tuple[int, Any]]] = {}
        for li, hh in heads:
            by_l.setdefault(li, []).append((hh, torch.tensor(mv_map[(li, hh)], dtype=dtype, device=device)))
        # Custom wrapper passing exact active cur_treads inside extract_states_and_logit_lens
        # Note: extract_states_and_logit_lens processes batches of sorted lengths; detect exact t_read per row via attention_mask?
        # Even cleaner: hook model.model.embed_tokens to record each batch's last non-pad index from attention_mask!
        last_pos_holder: list[Any] = [None]
        def _emb_pre(_mod, inp):
            ids_b = inp[0]
            # pad_id tokens are strictly right-padded; real tokens never equal pad_id (Qwen pad_id=151643)
            last_pos_holder[0] = (ids_b != pad_id).long().sum(dim=1) - 1
        khks = []
        if heads:
            khks.append(model.model.embed_tokens.register_forward_pre_hook(_emb_pre))
            for li, h_vecs in by_l.items():
                def _mk_ko(hv_list):
                    def _hk(_mod, inp):
                        x = inp[0].clone()
                        if all_pos:
                            for hh, mv in hv_list:
                                x[:, :, hh * head_dim : (hh + 1) * head_dim] = mv.view(1, 1, head_dim)
                        else:
                            tr = last_pos_holder[0]
                            bi_ar = torch.arange(x.size(0), device=x.device)
                            for hh, mv in hv_list:
                                x[bi_ar, tr, hh * head_dim : (hh + 1) * head_dim] = mv.view(1, head_dim)
                        return (x,)
                    return _hk
                khks.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_ko(h_vecs)))
        try:
            # Verify pad_id never appears inside real prompt tokens
            assert all(pad_id not in it["input_ids"] for it in tok_items)
            return vbd_mod.extract_states_and_logit_lens(model, tok_items, digit_id_list, pad_id, device, batch_size=args.batch_size, compute_logit_lens=True)
        finally:
            for h in khks:
                h.remove()

    # Exact slice masks
    is_nr = np.array([not it["is_recent"] for it in tok_items], dtype=bool)
    py_nr = np.array([it["layout"] == "python_assign" and (not it["is_recent"]) for it in tok_items], dtype=bool)
    pr_nr = np.array([it["layout"] == "prose_ledger" and (not it["is_recent"]) for it in tok_items], dtype=bool)
    kv_nr = np.array([it["layout"] == "kv_log" and (not it["is_recent"]) for it in tok_items], dtype=bool)
    tb_nr = np.array([it["layout"] == "table_rows" and (not it["is_recent"]) for it in tok_items], dtype=bool)
    slices = [
        ("all_400", np.ones(n, dtype=bool)),
        ("python_assign_not_recent", py_nr),
        ("prose_ledger_not_recent", pr_nr),
        ("kv_log_not_recent", kv_nr),
        ("table_rows_not_recent", tb_nr),
        ("all_not_recent", is_nr),
        ("all_most_recent", ~is_nr),
    ]

    specs = [
        ("as_is", (), False, "untouched Qwen3-0.6B-Base"),
        ("ko_stale6_tread", STALE_6_L19_L22, False, "6 stale-aimed L19-L22 heads mean-ablated at t_read"),
        ("ko_latest5_tread", LATEST_5_L16_L18, False, "5 LATEST-aimed L16-L18 heads mean-ablated at t_read"),
        ("ko_latest4_no_l18h4_tread", LATEST_4_NO_L18H4, False, "4 LATEST-aimed L16-L18 heads (excl. L18H4 sink) at t_read"),
        ("ko_stale6_allpos", STALE_6_L19_L22, True, "6 stale-aimed L19-L22 heads mean-ablated at ALL positions"),
        ("ko_latest5_allpos", LATEST_5_L16_L18, True, "5 LATEST-aimed L16-L18 heads mean-ablated at ALL positions"),
        ("ko_latest4_no_l18h4_allpos", LATEST_4_NO_L18H4, True, "4 LATEST-aimed L16-L18 heads (excl. L18H4 sink) at ALL positions"),
    ]

    raw_res: dict[str, dict[str, Any]] = {}
    out_arms: dict[str, Any] = {}
    for si, (nm, hds, ap_flag, desc) in enumerate(specs):
        ts = time.time()
        er = _run_with_group_ko(hds, ap_flag)
        raw_res[nm] = er
        acc_tbl = {}
        ll_tbl = {}
        surge_tbl = {}
        for sn, m in slices:
            acc_tbl[sn] = {
                "n": int(m.sum()),
                "vocab_top1": round(float(er["out_hit_vocab"][m].mean()), 6),
                "digit_top1": round(float(er["out_hit_digit"][m].mean()), 6),
                "stale_digit_rate": round(float(er["out_hit_stale"][m].mean()), 6),
                "rec_digit_rate": round(float(er["out_hit_rec"][m].mean()), 6),
                "non_digit_rate": round(float(er["out_non_digit"][m].mean()), 6),
            }
            if nm != "as_is":
                b_acc = p3_mod.boot_ci_975(
                    er["out_hit_vocab"][m].astype(np.float64) - raw_res["as_is"]["out_hit_vocab"][m].astype(np.float64),
                    seed=BOOT_SEED_ADD + si * 100 + len(acc_tbl),
                )
                acc_tbl[sn]["delta_vs_as_is_boot"] = b_acc
            ll_l = [round(float(er["ll_hit_latest"][l, m].mean()), 5) for l in range(29)]
            ll_s = [round(float(er["ll_hit_stale"][l, m].mean()), 5) for l in range(29)]
            ll_r = [round(float(er["ll_hit_rec"][l, m].mean()), 5) for l in range(29)]
            ll_mg = [round(float(er["ll_margin_lat_stl"][l, m].mean()), 4) for l in range(29)]
            if sn in ("python_assign_not_recent", "prose_ledger_not_recent", "kv_log_not_recent", "table_rows_not_recent", "all_not_recent", "all_400"):
                ll_tbl[sn] = [
                    {"state_idx": l, "after_block": vbd_mod.block_label(l), "ll_latest": ll_l[l], "ll_stale": ll_s[l], "ll_rec": ll_r[l], "ll_margin": ll_mg[l]}
                    for l in range(29)
                ]
                surge_tbl[sn] = compute_surge_metrics(ll_l, ll_s, ll_mrg=ll_mg)
        out_arms[nm] = {
            "description": desc,
            "heads": [f"L{l}H{h}" for l, h in hds],
            "all_positions": ap_flag,
            "parity_l28_diff": er["parity_l28_max_abs_logit_diff"],
            "parity_l28_mismatches": er["parity_l28_top_digit_mismatches"],
            "accuracy_by_slice": acc_tbl,
            "surge_by_slice": surge_tbl,
            "logit_lens_0_to_28": ll_tbl,
            "elapsed_sec": round(time.time() - ts, 2),
        }
        sp = surge_tbl["python_assign_not_recent"]
        print(
            f"  [GRP_KO {nm:<27}] all400={acc_tbl['all_400']['vocab_top1']:.4f} "
            f"py_nr={acc_tbl['python_assign_not_recent']['vocab_top1']:.4f} "
            f"prose_nr={acc_tbl['prose_ledger_not_recent']['vocab_top1']:.4f} "
            f"all_mr={acc_tbl['all_most_recent']['vocab_top1']:.4f} | "
            f"py L19_surge={sp['surge_L19_single_block_ll_stale']:+.3f} "
            f"peak_L19_22={sp['peak_L19_L22_ll_stale']:.3f}@st{sp['peak_L19_L22_ll_stale_state']} "
            f"L22(lat/stl)={sp['at_L22_post_st23_ll_latest']:.3f}/{sp['at_L22_post_st23_ll_stale']:.3f} ({time.time()-ts:.1f}s)",
            flush=True,
        )

    pk_a = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 4) if device.type == "cuda" else None
    pk_r = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 4) if device.type == "cuda" else None
    report = {
        "status": "HEAD_FUNCTION_MAP_GROUP_KO_COMPLETE",
        "authority_ref": "Author's Reply (2026-12-05 ~23:20 PT) (paper agent), Point 2(c): group knock-outs + by-layer logit lens",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "dataset_seed": p4_mod.SEED_HEADMAP,
        "dataset_n": n,
        "runtime_env": {**env_meta, "batch_size": args.batch_size, "peak_cuda_mem_allocated_gib": pk_a, "peak_cuda_mem_reserved_gib": pk_r, "total_elapsed_sec": round(time.time() - t0, 2)},
        "arms": out_arms,
    }
    if args.headmap_json and Path(args.headmap_json).exists():
        hm = json.loads(Path(args.headmap_json).read_text(encoding="utf-8"))
        hm["group_knockouts_author_pt2c"] = report
        sha = cu_mod.check_privacy_and_write(hm, Path(args.headmap_json))
        print(f"[MERGED INTO HEADMAP JSON] sha={sha[:12]}", flush=True)
    if args.out_json:
        sha2 = cu_mod.check_privacy_and_write(report, Path(args.out_json))
        print(f"[SAVED GROUP_KO JSON] sha={sha2[:12]}", flush=True)


def mode_reversed_vbd(args: argparse.Namespace) -> None:
    """(d) Full 0..28 logit lens + linear probes under REVERSED on exact VALUE BY DEPTH split (20261216/17)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_parent_shas()
    script_sha = base_mod.sha256_file(Path(__file__))
    t0 = time.time()
    device, dtype, env_meta = cu_mod.setup_device_dtype(args.device, args.dtype, args.cpu_threads)

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    fit_items = base_mod.generate_lookup_dataset(seed=vbd_mod.SEED_VBD_FIT, n_per_cell=vbd_mod.N_PER_CELL_FIT)
    tok_fit, digit_id_list = base_mod.tokenize_and_locate(fit_items, tok)
    test_items = base_mod.generate_lookup_dataset(seed=vbd_mod.SEED_VBD_TEST, n_per_cell=vbd_mod.N_PER_CELL_TEST)
    tok_test, _ = base_mod.tokenize_and_locate(test_items, tok)
    p1_heads = vbd_mod.load_part1_heads_by_state_idx(args.part1_json)

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only
    ).to(device)
    model.eval()

    rev_map = p3_mod.make_dual_b_map(list(p4_mod.LOCKED_P3_STALE), p4_mod.LOCKED_B_SHARPEN, list(p4_mod.LOCKED_P3_LATEST), p4_mod.LOCKED_B_SOFTEN)
    with cu_mod.patch_qwen3_attention(model, b_map=rev_map, mode="sdpa", device=device, dtype=dtype):
        res = vbd_mod.analyze_single_model(
            model, tok_fit, tok_test, digit_id_list, pad_id, device, args.batch_size,
            label="reversed_0p25L_1p5S", include_secondary_probes=True, part1_heads_by_block=p1_heads,
        )

    py_rows = res["layers_by_slice"]["python_assign_not_recent"]
    surge_py = compute_surge_metrics(
        [x["ll_latest_0to9"] for x in py_rows],
        [x["ll_stale_0to9"] for x in py_rows],
        [x["probe_all2000_stale"] for x in py_rows],
        [x["ll_margin_lat_minus_stl"] for x in py_rows],
    )
    pk_a = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 4) if device.type == "cuda" else None
    pk_r = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 4) if device.type == "cuda" else None
    report = {
        "status": "VALUE_BY_DEPTH_REVERSED_COMPLETE",
        "authority_ref": "Author's Reply (2026-12-05 ~23:20 PT) (paper agent), Point 2(d): by-layer logit lens & probes under REVERSED",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "intervention": {
            "LATEST_5_softened_b_0p25": [f"L{l}H{h}" for l, h in p4_mod.LOCKED_P3_LATEST],
            "STALE_5_sharpened_b_1p50": [f"L{l}H{h}" for l, h in p4_mod.LOCKED_P3_STALE],
        },
        "datasets": {"fit_seed": vbd_mod.SEED_VBD_FIT, "fit_n": 2000, "test_seed": vbd_mod.SEED_VBD_TEST, "test_n": 1280},
        "runtime_env": {**env_meta, "attn_implementation": "sdpa", "batch_size": args.batch_size, "peak_cuda_mem_allocated_gib": pk_a, "peak_cuda_mem_reserved_gib": pk_r, "total_elapsed_sec": round(time.time() - t0, 2)},
        "surge_py_nr": surge_py,
        "reversed": vbd_mod.strip_raw(res),
    }
    sha = cu_mod.check_privacy_and_write(report, Path(args.out_json))
    cv_b = res["primary_reading_all2000"]["best_layer_selected_by_fit_cv_LEAKAGE_FREE"]
    print(
        f"[REVERSED VBD DONE] reading={cv_b['reading']} st={cv_b['layer']}({cv_b['after_block']}) "
        f"probe={cv_b['test_py_nr_probe_latest']['mean']:.4f} out={cv_b['test_py_nr_output_vocab_top1']:.4f} "
        f"gap={cv_b['gap_minus_output_vocab_top1']['mean']:+.4f} | "
        f"L19_surge={surge_py['surge_L19_single_block_ll_stale']:+.3f} "
        f"peak_L19_22={surge_py['peak_L19_L22_ll_stale']:.3f}@st{surge_py['peak_L19_L22_ll_stale_state']} "
        f"L22(lat/stl)={surge_py['at_L22_post_st23_ll_latest']:.3f}/{surge_py['at_L22_post_st23_ll_stale']:.3f} | "
        f"elapsed={time.time()-t0:.1f}s | sha={sha[:12]}",
        flush=True,
    )


def mode_compare_vbd(args: argparse.Namespace) -> None:
    """Build exact Point-3 side-by-side table across base, REVERSED, a (3-seed), and b_prime (3-seed)."""
    rb = json.loads(Path(args.base_json).read_text(encoding="utf-8"))
    rt = json.loads(Path(args.trained_json).read_text(encoding="utf-8"))
    rr = json.loads(Path(args.reversed_json).read_text(encoding="utf-8")) if args.reversed_json and Path(args.reversed_json).exists() else None

    b_rows = rb["step0_untouched"]["layers_by_slice"]["python_assign_not_recent"]
    b_cv = rb["step0_untouched"]["primary_reading_all2000"]["best_layer_selected_by_fit_cv_LEAKAGE_FREE"]
    b_surge = compute_surge_metrics([x["ll_latest_0to9"] for x in b_rows], [x["ll_stale_0to9"] for x in b_rows], [x["probe_all2000_stale"] for x in b_rows], [x["ll_margin_lat_minus_stl"] for x in b_rows])

    t_rows = rt["py_nr_3seed_mean_by_layer"]
    a_mrg = [float(np.mean([rt["per_checkpoint"][f"a_s{s}"]["layers_by_slice"]["python_assign_not_recent"][l]["ll_margin_lat_minus_stl"] for s in (101, 102, 103)])) for l in range(29)]
    bp_mrg = [float(np.mean([rt["per_checkpoint"][f"b_prime_s{s}"]["layers_by_slice"]["python_assign_not_recent"][l]["ll_margin_lat_minus_stl"] for s in (101, 102, 103)])) for l in range(29)]
    a_surge = compute_surge_metrics([x["a_ll_latest"] for x in t_rows], [x["a_ll_stale"] for x in t_rows], [x["a_probe_stale"] for x in t_rows], a_mrg)
    bp_surge = compute_surge_metrics([x["bprime_ll_latest"] for x in t_rows], [x["bprime_ll_stale"] for x in t_rows], [x["bprime_probe_stale"] for x in t_rows], bp_mrg)

    headline = {
        "step0_base_fp32": {
            "output_py_nr": b_cv["test_py_nr_output_vocab_top1"],
            "best_layer": b_cv["layer"],
            "best_block": b_cv["after_block"],
            "best_probe_latest": b_cv["test_py_nr_probe_latest"]["mean"],
            "gap": b_cv["gap_minus_output_vocab_top1"]["mean"],
            "gap_ci975": b_cv["gap_minus_output_vocab_top1"]["ci975_bonf"],
            "surge": b_surge,
        },
        "a_3seed_bf16": {
            "output_py_nr": rt["arm_3seed_gap_summary_descriptive"]["a"]["output_py_nr_3seed_mean"],
            "best_layer": rt["arm_3seed_gap_summary_descriptive"]["a"]["best_layer_3seed_mean"],
            "best_block": rt["arm_3seed_gap_summary_descriptive"]["a"]["best_after_block"],
            "best_probe_latest": rt["arm_3seed_gap_summary_descriptive"]["a"]["probe_latest_3seed_mean"],
            "gap": rt["arm_3seed_gap_summary_descriptive"]["a"]["gap_3seed_boot"]["mean"],
            "gap_ci975": rt["arm_3seed_gap_summary_descriptive"]["a"]["gap_3seed_boot"]["ci975_bonf"],
            "surge": a_surge,
        },
        "b_prime_3seed_bf16": {
            "output_py_nr": rt["arm_3seed_gap_summary_descriptive"]["b_prime"]["output_py_nr_3seed_mean"],
            "best_layer": rt["arm_3seed_gap_summary_descriptive"]["b_prime"]["best_layer_3seed_mean"],
            "best_block": rt["arm_3seed_gap_summary_descriptive"]["b_prime"]["best_after_block"],
            "best_probe_latest": rt["arm_3seed_gap_summary_descriptive"]["b_prime"]["probe_latest_3seed_mean"],
            "gap": rt["arm_3seed_gap_summary_descriptive"]["b_prime"]["gap_3seed_boot"]["mean"],
            "gap_ci975": rt["arm_3seed_gap_summary_descriptive"]["b_prime"]["gap_3seed_boot"]["ci975_bonf"],
            "surge": bp_surge,
        },
    }
    if rr is not None:
        r_cv = rr["reversed"]["primary_reading_all2000"]["best_layer_selected_by_fit_cv_LEAKAGE_FREE"]
        headline["reversed_base_fp32"] = {
            "output_py_nr": r_cv["test_py_nr_output_vocab_top1"],
            "best_layer": r_cv["layer"],
            "best_block": r_cv["after_block"],
            "best_probe_latest": r_cv["test_py_nr_probe_latest"]["mean"],
            "gap": r_cv["gap_minus_output_vocab_top1"]["mean"],
            "gap_ci975": r_cv["gap_minus_output_vocab_top1"]["ci975_bonf"],
            "surge": rr["surge_py_nr"],
        }

    side_by_side = []
    for l in range(29):
        row = {
            "state_idx": l,
            "after_block": vbd_mod.block_label(l),
            "base_pLat": b_rows[l]["probe_all2000_latest"],
            "base_pStl": b_rows[l]["probe_all2000_stale"],
            "base_llLat": b_rows[l]["ll_latest_0to9"],
            "base_llStl": b_rows[l]["ll_stale_0to9"],
            "a_pLat": t_rows[l]["a_probe_latest"],
            "a_pStl": t_rows[l]["a_probe_stale"],
            "a_llLat": t_rows[l]["a_ll_latest"],
            "a_llStl": t_rows[l]["a_ll_stale"],
            "bp_pLat": t_rows[l]["bprime_probe_latest"],
            "bp_pStl": t_rows[l]["bprime_probe_stale"],
            "bp_llLat": t_rows[l]["bprime_ll_latest"],
            "bp_llStl": t_rows[l]["bprime_ll_stale"],
            "bp_minus_a_pLat_ci975": t_rows[l]["diff_probe_latest_ci975"],
            "bp_minus_a_llLat_ci975": t_rows[l]["diff_ll_latest_ci975"],
        }
        if rr is not None:
            rx = rr["reversed"]["layers_by_slice"]["python_assign_not_recent"][l]
            row["rev_pLat"] = rx["probe_all2000_latest"]
            row["rev_pStl"] = rx["probe_all2000_stale"]
            row["rev_llLat"] = rx["ll_latest_0to9"]
            row["rev_llStl"] = rx["ll_stale_0to9"]
        side_by_side.append(row)

    rt["comparison_vs_base_and_reversed_author_pt3"] = {
        "headline_three_numbers_per_model": headline,
        "side_by_side_py_nr_0_to_28": side_by_side,
    }
    sha = cu_mod.check_privacy_and_write(rt, Path(args.trained_json))
    print(f"[COMPARE_VBD MERGED INTO TRAINED JSON] sha={sha[:12]}", flush=True)
    for k, v in headline.items():
        sg = v["surge"]
        print(
            f"  {k:<20} out={v['output_py_nr']:.4f} best_pLat={v['best_probe_latest']:.4f}@st{v['best_layer']}({v['best_block']}) "
            f"gap={v['gap']:+.4f} ci975={v['gap_ci975']} | "
            f"L19_jump={sg['surge_L19_single_block_ll_stale']:+.3f} peak_L19_22_surge={sg['surge_L19_L22_peak_minus_L18_ll_stale']:+.3f}(pk={sg['peak_L19_L22_ll_stale']:.3f}@st{sg['peak_L19_L22_ll_stale_state']}) | "
            f"L22_post(st23) lat={sg['at_L22_post_st23_ll_latest']:.3f} stl={sg['at_L22_post_st23_ll_stale']:.3f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="HEAD FUNCTION MAP (c)&(d) + VALUE BY DEPTH comparison")
    ap.add_argument("--mode", choices=("self_test", "group_ko", "reversed_vbd", "compare_vbd"), required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--cpu-threads", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--part1-json", type=str, default="")
    ap.add_argument("--headmap-json", type=str, default="")
    ap.add_argument("--base-json", type=str, default="")
    ap.add_argument("--trained-json", type=str, default="")
    ap.add_argument("--reversed-json", type=str, default="")
    ap.add_argument("--out-json", type=str, default="")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    elif args.mode == "group_ko":
        mode_group_ko(args)
    elif args.mode == "reversed_vbd":
        mode_reversed_vbd(args)
    elif args.mode == "compare_vbd":
        mode_compare_vbd(args)


if __name__ == "__main__":
    main()
