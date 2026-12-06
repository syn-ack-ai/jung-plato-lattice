#!/usr/bin/env python3
"""
FINAL CONFIRM (seed=20261227) & COOL THE CHOOSER (seed=20261228) — Pre-Registered Inference Only.
Authority: Author's Note (2026-12-06 ~02:35 PT) (paper agent), Items 2 & 3.

Eliminates selection optimism on best-arm choice (picked on CONFIRM 20261225) by evaluating
untouched, best arm s101..s103, and CONTROL s101..s103 ONCE on fresh FINAL CONFIRM 20261227 (N=1,280).
Then tests COOL THE CHOOSER on fresh seed=20261228 (N=1,280): dialing L19H5 alone at
b in {0.5, 0.75, 1.0, 1.5, 2.0, 4.0} on untouched vs repaired best arm s101 (bf16, TF32 OFF).

Zero downloads (--local-files-only). Zero Mac files. Zero paper/ edits. Zero text stored.
All 24 datasets (20261205..20261228, 31,160 items) verified 0 internal dup & 0 pairwise prompt overlap.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_qwen06b_cold_heads_cuda as base_mod  # noqa: E402
import run_exploratory_qwen06b_cool_uncool as cu_mod  # noqa: E402
import run_exploratory_qwen06b_aimed_dial_part3 as p3_mod  # noqa: E402
import run_exploratory_qwen06b_layer_write_map as lwm_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402

EXPECTED_RT_SHA = "fd6a575a18ddb528360f3aa3044f24c018f552ed0070149715b2844ae015c793"

SEED_FINAL_CONFIRM = 20261227
N_PER_CELL_FC = 160      # N = 1,280 (scored ONCE)
SEED_COOL_CHOOSER = 20261228
N_PER_CELL_CC = 160      # N = 1,280 (scored ONCE)

DIAL_B_VALUES: tuple[float, ...] = (0.5, 0.75, 1.0, 1.5, 2.0, 4.0)
L19H5_ONLY: tuple[tuple[int, int], ...] = ((19, 5),)
BOOT_SEED_FC = 202612271
BOOT_SEED_CC = 202612281


def verify_parent_sha() -> None:
    rt_mod.verify_parent_shas()
    got = base_mod.sha256_file(Path(rt_mod.__file__))
    assert got == EXPECTED_RT_SHA, f"chooser_retrain SHA mismatch: {got} != {EXPECTED_RT_SHA}"


def verify_all_24_datasets_disjoint() -> dict[str, Any]:
    prior = rt_mod.verify_all_22_datasets_disjoint()
    seen: dict[str, set[str]] = {}
    for nm, meta in prior.items():
        its = base_mod.generate_lookup_dataset(seed=int(meta["seed"]), n_per_cell=int(meta["n_per_cell"]))
        seen[nm] = {it["prompt"] for it in its}
    out = dict(prior)
    for nm, sd, npc in [
        ("final_confirm", SEED_FINAL_CONFIRM, N_PER_CELL_FC),
        ("cool_the_chooser", SEED_COOL_CHOOSER, N_PER_CELL_CC),
    ]:
        its = base_mod.generate_lookup_dataset(seed=sd, n_per_cell=npc)
        ps = {it["prompt"] for it in its}
        assert len(ps) == len(its) == 8 * npc, f"Internal dup in {nm}"
        for pn, prev in seen.items():
            assert len(ps.intersection(prev)) == 0, f"Overlap between {nm} and {pn}"
        seen[nm] = ps
        out[nm] = {"seed": sd, "n": len(its), "n_per_cell": npc, "prompts_sha256": cu_mod.prompts_sha256(its)}
    return out


def decide_cool_chooser_reading(
    untouched_deltas_gt1: dict[float, dict[str, Any]],
    repaired_deltas_gt1: dict[float, dict[str, Any]],
) -> dict[str, Any]:
    """Locked Item 3 (~02:35 PT) reading across b in {1.5, 2.0, 4.0} on python_assign_not_recent."""
    gt1 = sorted(repaired_deltas_gt1.keys())
    rep_pos_bs = [b for b in gt1 if repaired_deltas_gt1[b]["ci975_bonf"][0] > 0.0]
    rep_neg_bs = [b for b in gt1 if repaired_deltas_gt1[b]["ci975_bonf"][1] < 0.0]
    unt_neg_mean_bs = [b for b in gt1 if untouched_deltas_gt1[b]["mean"] < 0.0]
    unt_neg_ci_bs = [b for b in gt1 if untouched_deltas_gt1[b]["ci975_bonf"][1] < 0.0]

    best_rep_b = max(gt1, key=lambda b: (repaired_deltas_gt1[b]["mean"], -b))
    if rep_pos_bs and any(untouched_deltas_gt1[b]["mean"] < 0.0 for b in rep_pos_bs):
        verdict = "COOLING_HELPS_ONCE_AIMED"
    elif rep_pos_bs:
        verdict = "COOLING_HELPS_REPAIRED_ONLY"
    elif rep_neg_bs:
        verdict = "COOLING_HURTS"
    else:
        verdict = "NO_EXTRA_FROM_COOLING"
    return {
        "verdict": verdict,
        "best_b_gt1_repaired": best_rep_b,
        "best_b_gt1_repaired_delta": repaired_deltas_gt1[best_rep_b],
        "same_b_untouched_delta": untouched_deltas_gt1[best_rep_b],
        "repaired_ci975_gt0_bs": rep_pos_bs,
        "repaired_ci975_lt0_bs": rep_neg_bs,
        "untouched_mean_lt0_bs": unt_neg_mean_bs,
        "untouched_ci975_lt0_bs": unt_neg_ci_bs,
        "strict_both_ci_opposite": bool(any(b in unt_neg_ci_bs for b in rep_pos_bs)),
    }


def mode_self_test() -> None:
    t0 = time.time()
    verify_parent_sha()
    ds = verify_all_24_datasets_disjoint()
    assert len(ds) == 24
    # Synthetic reading checks
    u_neg = {1.5: {"mean": -0.05, "ci975_bonf": [-0.10, -0.01]}, 2.0: {"mean": -0.08, "ci975_bonf": [-0.14, -0.02]}}
    r_pos = {1.5: {"mean": +0.06, "ci975_bonf": [+0.01, +0.11]}, 2.0: {"mean": +0.02, "ci975_bonf": [-0.03, +0.07]}}
    r_flt = {1.5: {"mean": +0.01, "ci975_bonf": [-0.03, +0.05]}, 2.0: {"mean": -0.01, "ci975_bonf": [-0.05, +0.03]}}
    r_neg = {1.5: {"mean": -0.06, "ci975_bonf": [-0.11, -0.01]}, 2.0: {"mean": -0.09, "ci975_bonf": [-0.15, -0.03]}}
    assert decide_cool_chooser_reading(u_neg, r_pos)["verdict"] == "COOLING_HELPS_ONCE_AIMED"
    assert decide_cool_chooser_reading(u_neg, r_flt)["verdict"] == "NO_EXTRA_FROM_COOLING"
    assert decide_cool_chooser_reading(u_neg, r_neg)["verdict"] == "COOLING_HURTS"
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": base_mod.sha256_file(Path(__file__)),
        "chooser_retrain_sha256": EXPECTED_RT_SHA,
        "datasets_disjoint": len(ds),
        "final_confirm_digest": ds["final_confirm"]["prompts_sha256"][:12],
        "cool_the_chooser_digest": ds["cool_the_chooser"]["prompts_sha256"][:12],
        "elapsed_sec": round(time.time() - t0, 3),
    }), flush=True)


def mode_final_confirm(args: argparse.Namespace) -> None:
    """Item 2 (~02:35 PT): Score untouched, best arm s101..s103, CONTROL s101..s103 ONCE on fresh seed=20261227."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_parent_sha()
    script_sha = base_mod.sha256_file(Path(__file__))
    device, dtype, env = cu_mod.setup_device_dtype("cuda:0", "bf16", args.cpu_threads)
    t0 = time.time()

    r3_p = Path(args.confirm3_json)
    r3 = json.load(r3_p.open("r", encoding="utf-8"))
    best_prefix = r3["best_arm"]["prefix"]
    ckpt_dir = Path(args.ckpt_dir)

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    items = base_mod.generate_lookup_dataset(seed=SEED_FINAL_CONFIRM, n_per_cell=N_PER_CELL_FC)
    dig = cu_mod.prompts_sha256(items)
    tok_items, digit_id_list = base_mod.tokenize_and_locate(items, tok)
    cu_mod.enrich_tok_items(tok_items)
    assert all(pad_id not in it["input_ids"] for it in tok_items)

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="sdpa", local_files_only=args.local_files_only
    ).to(device)
    model.eval()
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    base_ev, base_hits = rt_mod.eval_lookup_full(
        model, tok_items, digit_id_list, pad_id, device, batch_size=args.batch_size, boot_seed=BOOT_SEED_FC, with_lens_and_aim=True
    )
    print(f"[FINAL CONFIRM BASE 20261227] all={base_ev['by_slice']['all_1280']['vocab_top1']:.4f} py={base_ev['by_slice']['python_assign_not_recent']['vocab_top1']:.4f} pr={base_ev['by_slice']['prose_ledger_not_recent']['vocab_top1']:.4f}", flush=True)

    per_arm: dict[str, Any] = {"untouched_step0": base_ev}
    hits_map: dict[tuple[str, int], np.ndarray] = {}
    for grp, pref in [("best", best_prefix), ("control", "CONTROL")]:
        for sd in (101, 102, 103):
            anm = f"{pref}_s{sd}"
            dp = ckpt_dir / f"delta_{anm}.pt"
            assert dp.exists(), f"Missing delta file: {dp}"
            dm = rt_mod.apply_saved_delta(model, base_sd_cpu, dp)
            ev, vh = rt_mod.eval_lookup_full(
                model, tok_items, digit_id_list, pad_id, device, batch_size=args.batch_size,
                base_hits=base_hits, boot_seed=BOOT_SEED_FC + sd * 13 + (0 if grp == "best" else 5000),
                with_lens_and_aim=(grp == "best"),
            )
            hits_map[(grp, sd)] = vh
            per_arm[anm] = {"delta_meta": dm, **ev}
            print(f"  [FC {anm:<18}] all={ev['by_slice']['all_1280']['vocab_top1']:.4f} py={ev['by_slice']['python_assign_not_recent']['vocab_top1']:.4f} kv={ev['by_slice']['kv_log_not_recent']['vocab_top1']:.4f} tbl={ev['by_slice']['table_rows_not_recent']['vocab_top1']:.4f} pr={ev['by_slice']['prose_ledger_not_recent']['vocab_top1']:.4f}", flush=True)

    # Side-by-side pooled 3-seed headline table (FINAL CONFIRM 20261227 vs CONFIRM 20261225)
    slices = lwm_mod.build_standard_slices(tok_items)
    pooled_fc = {}
    for sn, m in slices:
        bh = base_hits[m]
        mb = np.mean([hits_map[("best", s)][m] for s in (101, 102, 103)], axis=0)
        mc = np.mean([hits_map[("control", s)][m] for s in (101, 102, 103)], axis=0)
        pooled_fc[sn] = {
            "n": int(m.sum()),
            "base": round(float(bh.mean()), 6),
            "best_3seed_mean": round(float(mb.mean()), 6),
            "control_3seed_mean": round(float(mc.mean()), 6),
            "best_minus_base_clustered": p3_mod.boot_ci_975(mb - bh, seed=BOOT_SEED_FC + 9001),
            "control_minus_base_clustered": p3_mod.boot_ci_975(mc - bh, seed=BOOT_SEED_FC + 9002),
            "best_minus_control_clustered": p3_mod.boot_ci_975(mb - mc, seed=BOOT_SEED_FC + 9003),
            "per_seed_best_delta": [round(float((hits_map[("best", s)][m] - bh).mean()), 6) for s in (101, 102, 103)],
            "per_seed_control_delta": [round(float((hits_map[("control", s)][m] - bh).mean()), 6) for s in (101, 102, 103)],
            "confirm_20261225_best_minus_base_ref": r3["pooled_3seed_by_slice"][sn]["best_minus_base_clustered"],
        }

    # Apply locked reading using FINAL CONFIRM 20261227 lookup + Step B bf16 WT2/vault from confirm3
    mean_dw = float(r3["best_3seed_mean_delta_nll"]["wt2"])
    mean_dv = float(r3["best_3seed_mean_delta_nll"]["vault"])
    py_c = pooled_fc["python_assign_not_recent"]["best_minus_base_clustered"]
    pr_c = pooled_fc["prose_ledger_not_recent"]["best_minus_base_clustered"]
    rd_fc = rt_mod.decide_retrain_reading(py_c["mean"], py_c["ci975_bonf"][0], pr_c["mean"], mean_dw, mean_dv)

    rep = {
        "status": "OK",
        "authority_ref": "Author Note 2026-12-06 ~02:35 PT, Item 2 (FINAL CONFIRM seed=20261227, unbiased 3-seed headline)",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "source_confirm3_sha256": base_mod.sha256_file(r3_p),
        "best_arm": r3["best_arm"],
        "dataset": {"name": "final_confirm", "seed": SEED_FINAL_CONFIRM, "n": len(tok_items), "prompts_sha256": dig},
        "nll_delta_from_confirm3_bf16": {"wt2": mean_dw, "vault": mean_dv},
        "headline_final_confirm_reading": rd_fc,
        "pooled_3seed_by_slice": pooled_fc,
        "per_arm": per_arm,
        "runtime_env": env,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha = cu_mod.check_privacy_and_write(rep, Path(args.out_json))
    print(f"[FINAL_CONFIRM DONE] HEADLINE verdict={rd_fc['verdict']} | py_nr={py_c['mean']:+.4f} {py_c['ci975_bonf']} (ref 20261225={r3['pooled_3seed_by_slice']['python_assign_not_recent']['best_minus_base_clustered']['mean']:+.4f}) | prose={pr_c['mean']:+.4f} | all={pooled_fc['all_1280']['best_minus_base_clustered']['mean']:+.4f} | sha={sha[:12]}", flush=True)


def mode_cool_chooser(args: argparse.Namespace) -> None:
    """Item 3 (~02:35 PT): Dial L19H5 alone at b in {0.5,0.75,1,1.5,2,4} on untouched & repaired s101 (seed=20261228)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_parent_sha()
    script_sha = base_mod.sha256_file(Path(__file__))
    device, dtype, env = cu_mod.setup_device_dtype("cuda:0", "bf16", args.cpu_threads)
    t0 = time.time()

    r1 = json.load(Path(args.confirm1_json).open("r", encoding="utf-8"))
    best_key = r1["best_arm_1seed"]["arm_key"]
    delta_p = Path(args.ckpt_dir) / f"delta_{best_key}.pt"
    assert delta_p.exists(), f"Missing {delta_p}"

    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    items = base_mod.generate_lookup_dataset(seed=SEED_COOL_CHOOSER, n_per_cell=N_PER_CELL_CC)
    dig = cu_mod.prompts_sha256(items)
    tok_items, digit_id_list = base_mod.tokenize_and_locate(items, tok)
    cu_mod.enrich_tok_items(tok_items)
    n = len(tok_items)
    digit_ids_t = torch.tensor(digit_id_list, dtype=torch.long, device=device)
    digit_id_set = set(digit_id_list)
    ans_tok_ids = np.array([digit_id_list[int(it["ans_val"])] for it in tok_items], dtype=np.int32)
    order = sorted(range(n), key=lambda i: len(tok_items[i]["input_ids"]))
    slices = lwm_mod.build_standard_slices(tok_items)

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="eager", local_files_only=args.local_files_only
    ).to(device)
    model.eval()
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def _run_dial_model(mtag: str, seed_off: int) -> dict[str, Any]:
        # Stock parity check at b=1.0
        ids0 = torch.tensor([tok_items[0]["input_ids"]], dtype=torch.long, device=device)
        with torch.inference_mode():
            lg_stock = model(input_ids=ids0, use_cache=False).logits[0, -1, :].float()
        with cu_mod.patch_qwen3_attention(model, b_map=cu_mod.heads_to_b_map(L19H5_ONLY, 1.0), mode="eager", device=device, dtype=dtype):
            with torch.inference_mode():
                lg_b1 = model(input_ids=ids0, use_cache=False).logits[0, -1, :].float()
        b1_diff = float((lg_stock - lg_b1).abs().max().item())
        assert b1_diff == 0.0, f"b=1.0 parity failed on {mtag}: {b1_diff}"

        by_b: dict[str, Any] = {}
        hits_b1: np.ndarray | None = None
        # Run b=1.0 first so deltas vs b=1.0 are immediately computed for all other b!
        b_order = [1.0] + [b for b in DIAL_B_VALUES if b != 1.0]
        print(f"\n=== COOL THE CHOOSER [{mtag}] (L19H5 alone, seed={SEED_COOL_CHOOSER}, N=1280, bf16) ===", flush=True)
        for bi_i, bv in enumerate(b_order):
            b_map = cu_mod.heads_to_b_map(L19H5_ONLY, bv) if bv != 1.0 else {}
            dl = np.empty((n, 10), dtype=np.float32)
            t1_ids = np.empty(n, dtype=np.int32)
            p_lat_v = np.zeros(n, dtype=np.float64)
            p_stl_v = np.zeros(n, dtype=np.float64)
            p_t0_v = np.zeros(n, dtype=np.float64)
            h_no0_v = np.zeros(n, dtype=np.float64)
            with cu_mod.patch_qwen3_attention(model, b_map=b_map, mode="eager", device=device, dtype=dtype):
                with torch.inference_mode():
                    for s0 in range(0, n, args.batch_size):
                        ix = order[s0 : s0 + args.batch_size]
                        bs_ = len(ix)
                        ml = max(len(tok_items[g]["input_ids"]) for g in ix)
                        inp = torch.full((bs_, ml), pad_id, dtype=torch.long, device=device)
                        att = torch.zeros((bs_, ml), dtype=torch.long, device=device)
                        tr_l = [int(tok_items[g]["t_read"]) for g in ix]
                        for j, g in enumerate(ix):
                            ids = tok_items[g]["input_ids"]
                            inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                            att[j, : len(ids)] = 1
                        out_e = model(input_ids=inp, attention_mask=att, output_attentions=True, use_cache=False)
                        tr_t = torch.tensor(tr_l, dtype=torch.long, device=device)
                        lg = out_e.logits[torch.arange(bs_, device=device), tr_t, :].float()
                        t1 = lg.argmax(dim=-1).cpu().numpy()
                        db = lg[:, digit_ids_t].cpu().numpy()
                        al19 = out_e.attentions[19][:, 5, :, :].float()
                        for j, g in enumerate(ix):
                            it = tok_items[g]
                            tr = tr_l[j]
                            t1_ids[g] = int(t1[j])
                            dl[g] = db[j]
                            row = al19[j, tr, : tr + 1].cpu().numpy().astype(np.float64)
                            p_lat_v[g] = row[int(it["pos_prev"])]
                            p_stl_v[g] = sum(row[int(p)] for p in it["pos_stale_set"])
                            p_t0_v[g] = row[0]
                            tail = row[1:]
                            ts = tail.sum()
                            if ts > 1e-12:
                                q = tail / ts
                                q = q[q > 0]
                                h_no0_v[g] = float(-(q * np.log(q)).sum())
                        del out_e, lg, al19

            vh = (t1_ids == ans_tok_ids).astype(np.float64)
            if bv == 1.0:
                hits_b1 = vh.copy()
            ld_a, sd_a, hs_a = lwm_mod.compute_item_stale_digit(tok_items, dl)
            margins = np.full(n, np.nan, dtype=np.float64)
            vi = np.where(hs_a)[0]
            margins[vi] = dl[vi, ld_a[vi]].astype(np.float64) - dl[vi, sd_a[vi]].astype(np.float64)

            stbl = {}
            for si, (sn, m) in enumerate(slices):
                mv = m & hs_a
                md = lwm_mod.compute_margin_distribution(margins[mv], seed=BOOT_SEED_CC + seed_off + bi_i * 200 + si * 15)
                rec: dict[str, Any] = {
                    "n": int(m.sum()),
                    "vocab_top1": round(float(vh[m].mean()), 6),
                    "non_digit_rate": round(float(np.mean([int(x) not in digit_id_set for x in t1_ids[m]])), 6),
                    "l19h5_p_latest": round(float(p_lat_v[m].mean()), 5),
                    "l19h5_p_stale": round(float(p_stl_v[m].mean()), 5),
                    "l19h5_p_tok0": round(float(p_t0_v[m].mean()), 5),
                    "l19h5_H_no0": round(float(h_no0_v[m].mean()), 5),
                    "margin_mean": md["mean_boot"]["mean"],
                    "margin_median": md["quantiles"]["median"],
                    "margin_shares_gt": {
                        k: {"count": md["shares_above_threshold"][k]["count_gt"], "share": md["shares_above_threshold"][k]["share_gt"]}
                        for k in ("gt_0", "gt_-1", "gt_-2", "gt_-3")
                    },
                }
                if bv != 1.0 and hits_b1 is not None:
                    n10 = int(((vh[m] == 1) & (hits_b1[m] == 0)).sum())
                    n01 = int(((vh[m] == 0) & (hits_b1[m] == 1)).sum())
                    rec["delta_vs_b1"] = p3_mod.boot_ci_975(vh[m] - hits_b1[m], seed=BOOT_SEED_CC + seed_off + bi_i * 200 + si * 15 + 7)
                    rec["paired_win_loss"] = {"win": n10, "loss": n01, "mcnemar_p": round(float(cu_mod.exact_mcnemar_p(n10, n01)), 8)}
                stbl[sn] = rec
            by_b[str(bv)] = {"b": bv, "by_slice": stbl}

        for bv in DIAL_B_VALUES:
            st = by_b[str(bv)]["by_slice"]
            py = st["python_assign_not_recent"]
            pr = st["prose_ledger_not_recent"]
            al = st["all_1280"]
            dstr = f" (d={py['delta_vs_b1']['mean']:+.4f} {py['delta_vs_b1']['ci975_bonf']})" if "delta_vs_b1" in py else " (ref)                      "
            print(
                f"  b={bv:4.2f} | all={al['vocab_top1']:.4f} py={py['vocab_top1']:.4f}{dstr} pr={pr['vocab_top1']:.4f} | "
                f"py L19H5 L={py['l19h5_p_latest']:.3f} S={py['l19h5_p_stale']:.3f} H={py['l19h5_H_no0']:.2f} | "
                f"m>0/-1/-2={py['margin_shares_gt']['gt_0']['share']:.2f}/{py['margin_shares_gt']['gt_-1']['share']:.2f}/{py['margin_shares_gt']['gt_-2']['share']:.2f}",
                flush=True,
            )
        return {"b1_parity_max_abs_diff": b1_diff, "by_b": {str(b): by_b[str(b)] for b in DIAL_B_VALUES}}

    res_unt = _run_dial_model("untouched_step0", 0)
    dm = rt_mod.apply_saved_delta(model, base_sd_cpu, delta_p)
    res_rep = _run_dial_model(f"repaired_{best_key}", 50000)

    unt_gt1 = {b: res_unt["by_b"][str(b)]["by_slice"]["python_assign_not_recent"]["delta_vs_b1"] for b in DIAL_B_VALUES if b > 1.0}
    rep_gt1 = {b: res_rep["by_b"][str(b)]["by_slice"]["python_assign_not_recent"]["delta_vs_b1"] for b in DIAL_B_VALUES if b > 1.0}
    reading = decide_cool_chooser_reading(unt_gt1, rep_gt1)

    rep = {
        "status": "OK",
        "authority_ref": "Author Note 2026-12-06 ~02:35 PT, Item 3 (COOL THE CHOOSER: L19H5 alone dial on untouched vs repaired s101)",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "repaired_arm_key": best_key,
        "repaired_delta_meta": dm,
        "dataset": {"name": "cool_the_chooser", "seed": SEED_COOL_CHOOSER, "n": n, "prompts_sha256": dig},
        "dial_head": "L19H5",
        "dial_b_values": list(DIAL_B_VALUES),
        "preregistered_reading": reading,
        "untouched_step0": res_unt,
        "repaired_best_s101": res_rep,
        "runtime_env": env,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha = cu_mod.check_privacy_and_write(rep, Path(args.out_json))
    print(f"\n[COOL_CHOOSER DONE] verdict={reading['verdict']} | best_b={reading['best_b_gt1_repaired']} rep_d={reading['best_b_gt1_repaired_delta']['mean']:+.4f} {reading['best_b_gt1_repaired_delta']['ci975_bonf']} | unt_d={reading['same_b_untouched_delta']['mean']:+.4f} | elapsed={rep['elapsed_sec']:.1f}s | sha={sha[:12]}", flush=True)


def main() -> None:
    warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*")
    ap = argparse.ArgumentParser(description="FINAL CONFIRM (20261227) & COOL THE CHOOSER (20261228)")
    ap.add_argument("--mode", choices=("self_test", "final_confirm", "cool_chooser"), required=True)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--ckpt-dir", type=str, default="")
    ap.add_argument("--confirm1-json", type=str, default="")
    ap.add_argument("--confirm3-json", type=str, default="")
    ap.add_argument("--out-json", type=str, default="")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    elif args.mode == "final_confirm":
        mode_final_confirm(args)
    elif args.mode == "cool_chooser":
        mode_cool_chooser(args)


if __name__ == "__main__":
    main()
