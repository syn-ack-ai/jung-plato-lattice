#!/usr/bin/env python3
"""
Telemetry-only L19H5 attention capture addendum for COOL THE CHOOSER (seed=20261228).

In exploratory_qwen06b_cool_the_chooser_report.json (63a72b5f3567...), cu_mod.patch_qwen3_attention
scaled layer-19 scores accurately (exact logits/accuracy/margins/verdict) but returned
(attn_output, None), causing HF output_attentions=True to drop layer 19 from out_e.attentions
for b != 1.0 (shifting out_e.attentions[19] to L20H5). This script re-runs the exact same
seed=20261228 pass using capture_cb on layer 19, asserts exact parity of ALL vocab_top1 and
margin_mean values vs 63a72b5f3567, and records the true post-scaling L19H5 p_latest / p_stale /
p_tok0 / H_no0 for every b in {0.5, 0.75, 1.0, 1.5, 2.0, 4.0}.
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
import run_exploratory_qwen06b_layer_write_map as lwm_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402
import run_exploratory_qwen06b_final_confirm_and_cool_chooser as fc_mod  # noqa: E402


def main() -> None:
    warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--orig-json", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    orig_p = Path(args.orig_json)
    orig = json.load(orig_p.open("r", encoding="utf-8"))
    orig_sha = base_mod.sha256_file(orig_p)
    best_key = orig["repaired_arm_key"]
    delta_p = Path(args.ckpt_dir) / f"delta_{best_key}.pt"

    device, dtype, env = cu_mod.setup_device_dtype("cuda:0", "bf16", args.cpu_threads)
    tok = AutoTokenizer.from_pretrained(base_mod.MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    items = base_mod.generate_lookup_dataset(seed=fc_mod.SEED_COOL_CHOOSER, n_per_cell=fc_mod.N_PER_CELL_CC)
    tok_items, digit_id_list = base_mod.tokenize_and_locate(items, tok)
    cu_mod.enrich_tok_items(tok_items)
    n = len(tok_items)
    digit_ids_t = torch.tensor(digit_id_list, dtype=torch.long, device=device)
    ans_tok_ids = np.array([digit_id_list[int(it["ans_val"])] for it in tok_items], dtype=np.int32)
    order = sorted(range(n), key=lambda i: len(tok_items[i]["input_ids"]))
    slices = lwm_mod.build_standard_slices(tok_items)

    model = AutoModelForCausalLM.from_pretrained(
        base_mod.MODEL_ID, dtype=dtype, attn_implementation="eager", local_files_only=args.local_files_only
    ).to(device)
    model.eval()
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def _run(mtag: str, orig_sec: dict[str, Any]) -> dict[str, Any]:
        out_b: dict[str, Any] = {}
        max_top1_diff = 0.0
        max_margin_diff = 0.0
        print(f"\n=== TRUE L19H5 ATTN [{mtag}] (seed={fc_mod.SEED_COOL_CHOOSER}) ===", flush=True)
        for bv in fc_mod.DIAL_B_VALUES:
            b_map = cu_mod.heads_to_b_map(fc_mod.L19H5_ONLY, bv)
            dl = np.empty((n, 10), dtype=np.float32)
            t1_ids = np.empty(n, dtype=np.int32)
            p_lat_v = np.zeros(n, dtype=np.float64)
            p_stl_v = np.zeros(n, dtype=np.float64)
            p_t0_v = np.zeros(n, dtype=np.float64)
            h_no0_v = np.zeros(n, dtype=np.float64)
            cap_buf: dict[str, Any] = {"probs": None}

            def _cb(li: int, _scores_pre: Any, probs: Any) -> None:
                if li == 19:
                    cap_buf["probs"] = probs[:, 5, :, :].detach().float()

            with cu_mod.patch_qwen3_attention(
                model, b_map=b_map, mode="eager", capture_cb=_cb, capture_layers={19}, device=device, dtype=dtype
            ):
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
                        cap_buf["probs"] = None
                        out_e = model(input_ids=inp, attention_mask=att, output_attentions=False, use_cache=False)
                        al19 = cap_buf["probs"]
                        assert al19 is not None
                        tr_t = torch.tensor(tr_l, dtype=torch.long, device=device)
                        lg = out_e.logits[torch.arange(bs_, device=device), tr_t, :].float()
                        t1 = lg.argmax(dim=-1).cpu().numpy()
                        db = lg[:, digit_ids_t].cpu().numpy()
                        for j, g in enumerate(ix):
                            it = tok_items[g]
                            tr = tr_l[j]
                            t1_ids[g] = int(t1[j])
                            dl[g] = db[j]
                            row = al19[j, tr, : tr + 1].cpu().numpy().astype(np.float64)
                            assert abs(row.sum() - 1.0) < 1e-2, f"Attn row sum={row.sum()}"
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
            ld_a, sd_a, hs_a = lwm_mod.compute_item_stale_digit(tok_items, dl)
            margins = np.full(n, np.nan, dtype=np.float64)
            vi = np.where(hs_a)[0]
            margins[vi] = dl[vi, ld_a[vi]].astype(np.float64) - dl[vi, sd_a[vi]].astype(np.float64)

            sb = {}
            orig_bs = orig_sec["by_b"][str(bv)]["by_slice"]
            for sn, m in slices:
                mv = m & hs_a
                t1_r = round(float(vh[m].mean()), 6)
                mg_r = float(margins[mv].mean())
                max_top1_diff = max(max_top1_diff, abs(t1_r - float(orig_bs[sn]["vocab_top1"])))
                max_margin_diff = max(max_margin_diff, abs(mg_r - float(orig_bs[sn]["margin_mean"])))
                sb[sn] = {
                    "vocab_top1_verified": t1_r,
                    "l19h5_p_latest": round(float(p_lat_v[m].mean()), 5),
                    "l19h5_p_stale": round(float(p_stl_v[m].mean()), 5),
                    "l19h5_p_tok0": round(float(p_t0_v[m].mean()), 5),
                    "l19h5_H_no0": round(float(h_no0_v[m].mean()), 5),
                    "margin_mean_verified": round(mg_r, 6),
                }
                if bv == 1.0:
                    assert abs(sb[sn]["l19h5_p_latest"] - float(orig_bs[sn]["l19h5_p_latest"])) <= 2e-5
                    assert abs(sb[sn]["l19h5_p_stale"] - float(orig_bs[sn]["l19h5_p_stale"])) <= 2e-5
            out_b[str(bv)] = sb
            py = sb["python_assign_not_recent"]
            pr = sb["prose_ledger_not_recent"]
            print(
                f"  b={bv:4.2f} | py top1={py['vocab_top1_verified']:.4f} L={py['l19h5_p_latest']:.4f} S={py['l19h5_p_stale']:.4f} t0={py['l19h5_p_tok0']:.4f} H={py['l19h5_H_no0']:.3f} mg={py['margin_mean_verified']:+.3f} | "
                f"pr top1={pr['vocab_top1_verified']:.4f} L={pr['l19h5_p_latest']:.4f} S={pr['l19h5_p_stale']:.4f} H={pr['l19h5_H_no0']:.3f}",
                flush=True,
            )
        assert max_top1_diff == 0.0, f"top1 parity diff={max_top1_diff}"
        assert max_margin_diff < 1e-3, f"margin parity diff={max_margin_diff}"
        print(f"  -> PARITY PASS: max_top1_diff={max_top1_diff:.1e}, max_margin_diff={max_margin_diff:.2e}", flush=True)
        return {"max_top1_diff_vs_orig": max_top1_diff, "max_margin_diff_vs_orig": round(max_margin_diff, 8), "by_b": out_b}

    res_u = _run("untouched_step0", orig["untouched_step0"])
    rt_mod.apply_saved_delta(model, base_sd_cpu, delta_p)
    res_r = _run(f"repaired_{best_key}", orig["repaired_best_s101"])

    rep = {
        "status": "OK",
        "kind": "telemetry_only_l19h5_attn_capture_addendum",
        "zero_text_stored": True,
        "script_sha256": base_mod.sha256_file(Path(__file__)),
        "source_cool_chooser_report_sha256": orig_sha,
        "bug_explanation": (
            "In 63a72b5f3567, cu_mod.patch_qwen3_attention returned (attn_output, None) on patched layer 19 for b != 1.0. "
            "Forward outputs/logits/margins/verdict were exact (0.0 top1 diff verified below); only HF output_attentions "
            "omitted layer 19, shifting out_e.attentions[19] to L20H5. This addendum captures true layer-19 head-5 post-scaling "
            "softmax probabilities via capture_cb."
        ),
        "dataset": orig["dataset"],
        "repaired_arm_key": best_key,
        "preregistered_reading_unchanged": orig["preregistered_reading"],
        "untouched_step0": res_u,
        "repaired_best_s101": res_r,
        "runtime_env": env,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sha = cu_mod.check_privacy_and_write(rep, Path(args.out_json))
    print(f"[ATTN_FIX DONE] sha={sha[:12]} elapsed={rep['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
