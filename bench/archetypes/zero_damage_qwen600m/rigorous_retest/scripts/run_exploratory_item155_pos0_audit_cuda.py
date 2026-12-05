#!/usr/bin/env python3
"""
Exploratory Item 155 (Author Working-Out Direction Step 0a, 2026-11-30 22:57 PT) —
Position-0 Outlier Audit on BOS-less Models (Qwen Family + OLMo-3, Base & Chat; 200 Sec. 4.1 Passages; BF16 CUDA).

STATUS: EXPLORATORY_UNREGISTERED (Pre-committed BEFORE running; runs on `partb1` BEFORE B1/B3 extraction;
forward passes ONLY; zero training; zero passage text stored in reports/logs; stdout emits allow-listed
`[ITEM155 ...]` lines only).

Protocol (Step 0a):
  - Models: Every BOS-less (`native: none`) model in our registry — Qwen family (base & chat: `qwen3_06b_base`,
    `qwen3_06b`, `qwen35_9b_base`, `qwen35_9b`, `qwen38_27b`) plus `olmo3_7b_base` & `olmo3_7b` (also `native: none`).
  - Passages: First 200 Sec. 4.1 eval passages (`sec41_passages_segs.json["eval_segs"][:200]`), exact 6 depths
    (`15, 30, 50, 70, 85, 90%`), BF16 CUDA with `PAD_GUARD` parity vs `B=1`.
  - Measures per model & depth:
      1. Position-0 L2 state norm vs median token L2 norm (`norm_ratio_pos0_over_median`: mean, median, p95),
         both on native raw text and on `"\n"`-prefixed raw text (checking position 0 = `"\n"` vs first passage token pos 1).
      2. Participation ratio `PR = (sum lambda_i)^2 / sum(lambda_i^2)` and top-1 variance share
         `lambda_1 / sum(lambda_i)` of the 200-passage read cloud (mean-centered SVD) for BOTH `word_mean`
         and `clause_end`, under 3 conditions:
           a. `with_pos0`              (explicitly including token 0 in the read cloud)
           b. `excl_pos0_current`      (our current `min_tok=1` / `max(1,...)` read — already excludes pos 0!)
           c. `newline_prefix_excl_pos0` (plain `"\n"` prefixed before tokenization; read strictly on passage tokens >= 1)
  - Decision flag: `pos0_is_outlier = True` iff median `norm_ratio_pos0_over_median >= 3.0` (or `<= 0.33`) at any depth.
    Code audit verified BEFORE running: existing `extract_partb_108_109_110_111_113b_cuda.py` (`min_tok=1`) and
    `run_exploratory_item129a_130_whole_story_read_mlx_cpu.py` (`min_tok=1`) ALREADY exclude position 0 from `word_mean`
    and `clause_end`; if `pos0_is_outlier` is True, we still explicitly record `word_mean_excl_pos0` in the B1/B3
    extractor as a dated deviation and run the `"\n"`-prefix variant beside native raw in Items 140, 141, 150, 156–157.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB

DEPTHS_6 = PB.DEPTHS_6
BOSLESS_MODELS = (
    "qwen3_06b_base", "qwen3_06b",
    "qwen35_9b_base", "qwen35_9b",
    "qwen38_27b",
    "olmo3_7b_base", "olmo3_7b",
)
UNICODE_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _pr_and_top1(X: np.ndarray) -> dict:
    Xc = X.astype(np.float64) - X.astype(np.float64).mean(axis=0, keepdims=True)
    # Eigenvalues of covariance proportional to singular values squared
    s = np.linalg.svd(Xc, full_matrices=False, compute_uv=False)
    ev = s ** 2
    tot = float(ev.sum())
    if tot <= 1e-18:
        return {"participation_ratio": 0.0, "top1_var_share": 0.0}
    pr = float((tot ** 2) / max(1e-18, float(np.sum(ev ** 2))))
    top1 = float(ev[0] / tot)
    return {"participation_ratio": round(pr, 4), "top1_var_share": round(top1, 5)}


def _word_ends_with_opt_pos0(tok, text: str, ids: list[int], min_tok: int, char_offset: int = 0) -> list[int]:
    T = len(ids)
    if T <= min_tok:
        return [0] if T > 0 else []
    full_txt = ("\n" * char_offset) + text if char_offset > 0 else text
    enc = tok(full_txt, add_special_tokens=False, return_offsets_mapping=True)
    offs = list(enc["offset_mapping"])[:T]
    if len(offs) != T:
        return list(range(min_tok, T))
    out = []
    ti = min_tok
    for m in UNICODE_WORD_RE.finditer(text):
        ws = m.start() + char_offset
        we = m.end() + char_offset
        while ti < T and offs[ti][1] <= ws:
            ti += 1
        last_t = -1
        tj = ti
        while tj < T and offs[tj][0] < we:
            if offs[tj][1] > ws:
                last_t = tj
            tj += 1
        if last_t >= min_tok:
            out.append(last_t)
    return out if out else list(range(min_tok, T))


def _clause_ends_with_opt_pos0(tok, segs: list[str], prefix: str = "", allow_pos0: bool = False, max_len: int = 1024):
    full_text = prefix + "".join(segs)
    full_ids = PB._encode_native_raw(tok, full_text, max_len=max_len)
    if len(full_ids) < 2:
        return full_ids, [0]
    min_i = 0 if allow_pos0 else 1
    pts = []
    acc = prefix
    for j, s in enumerate(segs):
        acc += s
        if j == len(segs) - 1:
            idx = len(full_ids) - 1
        else:
            p_ids = PB._encode_native_raw(tok, acc.rstrip(), max_len=max_len)
            idx = max(min_i, min(len(full_ids) - 1, len(p_ids) - 1))
        if not pts or idx > pts[-1]:
            pts.append(idx)
    if allow_pos0 and pts and pts[0] != 0:
        pts = [0] + pts
    return full_ids, pts


@torch.no_grad()
def _audit_one_model(model, tok, segs_200: list[list[str]], mkey: str, batch_size: int, max_len: int) -> dict:
    layers, _ = PB._find_decoder_layers_and_embed(model)
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id)
    d2li = {d: PB._depth_to_layer_idx(len(layers), d) for d in DEPTHS_6}
    uniq_lis = sorted(set(d2li.values()))
    d_model = int(model.get_input_embeddings().weight.shape[1])
    N = len(segs_200)

    def _run_condition(prefix: str):
        seqs, wm_incl0, wm_excl0, ce_incl0, ce_excl0 = [], [], [], [], []
        for segs in segs_200:
            txt = "".join(segs)
            ids, c_ex = _clause_ends_with_opt_pos0(tok, segs, prefix=prefix, allow_pos0=False, max_len=max_len)
            _, c_in = _clause_ends_with_opt_pos0(tok, segs, prefix=prefix, allow_pos0=True, max_len=max_len)
            co = len(prefix)
            w_ex = _word_ends_with_opt_pos0(tok, txt, ids, min_tok=1, char_offset=co)
            w_in = _word_ends_with_opt_pos0(tok, txt, ids, min_tok=0, char_offset=co)
            if 0 not in w_in:
                w_in = [0] + w_in
            seqs.append(ids)
            wm_excl0.append(w_ex)
            wm_incl0.append(w_in)
            ce_excl0.append(c_ex)
            ce_incl0.append(c_in)

        bos_audit = PB._check_native_bos_84f_85(f"{mkey}_{'nl' if prefix else 'raw'}", tok, seqs)
        pos0_norms = {d: np.zeros(N, dtype=np.float64) for d in DEPTHS_6}
        pos1_norms = {d: np.zeros(N, dtype=np.float64) for d in DEPTHS_6}
        med_norms = {d: np.zeros(N, dtype=np.float64) for d in DEPTHS_6}
        clouds = {
            name: {d: np.zeros((N, d_model), dtype=np.float32) for d in DEPTHS_6}
            for name in ("word_mean_with_pos0", "word_mean_excl_pos0", "clause_end_with_pos0", "clause_end_excl_pos0")
        }

        cap = {}
        hooks = [
            layers[li].register_forward_hook(
                lambda _m, _i, o, idx=li: cap.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach())
            )
            for li in uniq_lis
        ]
        try:
            eff_bs = int(batch_size)
            if eff_bs > 1:
                s0_t, s1_t = seqs[0], seqs[1]
                for kk in range(1, min(N, 20)):
                    if len(seqs[kk]) != len(s0_t):
                        s1_t = seqs[kk]
                        break
                if len(s0_t) != len(s1_t):
                    short_s, long_s = (s0_t, s1_t) if len(s0_t) < len(s1_t) else (s1_t, s0_t)
                    cap.clear()
                    inp1 = torch.tensor([short_s], dtype=torch.long, device=dev)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        PB._forward_hidden_only(model, inp1, torch.ones_like(inp1))
                    h1 = cap[d2li[90]][0, len(short_s) - 1].float().cpu().numpy()
                    cap.clear()
                    inp2 = torch.full((2, len(long_s)), pad_id, dtype=torch.long, device=dev)
                    att2 = torch.zeros((2, len(long_s)), dtype=torch.long, device=dev)
                    inp2[0, : len(short_s)] = torch.tensor(short_s, dtype=torch.long, device=dev); att2[0, : len(short_s)] = 1
                    inp2[1, : len(long_s)] = torch.tensor(long_s, dtype=torch.long, device=dev); att2[1, : len(long_s)] = 1
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        PB._forward_hidden_only(model, inp2, att2)
                    h2 = cap[d2li[90]][0, len(short_s) - 1].float().cpu().numpy()
                    cap.clear()
                    if float(np.linalg.norm(h1 - h2) / max(1e-8, np.linalg.norm(h1))) > 0.01:
                        eff_bs = 1

            order = sorted(range(N), key=lambda i: len(seqs[i]))
            for s0 in range(0, N, eff_bs):
                b_idx = order[s0 : s0 + eff_bs]
                ml = max(len(seqs[i]) for i in b_idx)
                inp = torch.full((len(b_idx), ml), pad_id, dtype=torch.long, device=dev)
                att = torch.zeros((len(b_idx), ml), dtype=torch.long, device=dev)
                for bi, oi in enumerate(b_idx):
                    sq = seqs[oi]
                    inp[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=dev)
                    att[bi, : len(sq)] = 1
                cap.clear()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    PB._forward_hidden_only(model, inp, att)
                for d in DEPTHS_6:
                    hd = cap[d2li[d]].float()
                    for bi, oi in enumerate(b_idx):
                        L = len(seqs[oi])
                        hs = hd[bi, :L].cpu().numpy()
                        norms = np.linalg.norm(hs, axis=1)
                        pos0_norms[d][oi] = float(norms[0])
                        pos1_norms[d][oi] = float(norms[1]) if L > 1 else float(norms[0])
                        med_norms[d][oi] = float(np.median(norms[1:])) if L > 1 else float(norms[0])
                        clouds["word_mean_with_pos0"][d][oi] = hs[wm_incl0[oi]].mean(axis=0)
                        clouds["word_mean_excl_pos0"][d][oi] = hs[wm_excl0[oi]].mean(axis=0)
                        clouds["clause_end_with_pos0"][d][oi] = hs[ce_incl0[oi]].mean(axis=0)
                        clouds["clause_end_excl_pos0"][d][oi] = hs[ce_excl0[oi]].mean(axis=0)
                cap.clear()
                del inp, att
        finally:
            for hk in hooks:
                hk.remove()

        by_d = {}
        max_med_ratio = 0.0
        for d in DEPTHS_6:
            ratios = pos0_norms[d] / np.maximum(1e-8, med_norms[d])
            r1 = pos1_norms[d] / np.maximum(1e-8, med_norms[d])
            med_r = float(np.median(ratios))
            max_med_ratio = max(max_med_ratio, med_r)
            by_d[f"d{d}"] = {
                "pos0_norm_median": round(float(np.median(pos0_norms[d])), 3),
                "tok_gt0_median_norm": round(float(np.median(med_norms[d])), 3),
                "pos0_over_median_ratio": {
                    "mean": round(float(np.mean(ratios)), 4),
                    "median": round(med_r, 4),
                    "p95": round(float(np.percentile(ratios, 95)), 4),
                },
                "pos1_over_median_ratio_median": round(float(np.median(r1)), 4),
                "clouds": {cn: _pr_and_top1(clouds[cn][d]) for cn in clouds},
            }
        return {
            "effective_bs": eff_bs,
            "bos_audit": bos_audit,
            "max_median_pos0_over_median_ratio": round(max_med_ratio, 4),
            "pos0_is_outlier_ge_3x": bool(max_med_ratio >= 3.0),
            "by_depth": by_d,
        }

    raw_res = _run_condition("")
    nl_res = _run_condition("\n")
    print(
        f"[ITEM155] {mkey:15s} | raw max_pos0/med={raw_res['max_median_pos0_over_median_ratio']:.2f}x (outlier={raw_res['pos0_is_outlier_ge_3x']}) | "
        f"d70 wm_ex PR={raw_res['by_depth']['d70']['clouds']['word_mean_excl_pos0']['participation_ratio']:.2f} "
        f"top1={raw_res['by_depth']['d70']['clouds']['word_mean_excl_pos0']['top1_var_share']:.3f} vs "
        f"wm_in0 PR={raw_res['by_depth']['d70']['clouds']['word_mean_with_pos0']['participation_ratio']:.2f} "
        f"top1={raw_res['by_depth']['d70']['clouds']['word_mean_with_pos0']['top1_var_share']:.3f} | "
        f"nl_wm_ex PR={nl_res['by_depth']['d70']['clouds']['word_mean_excl_pos0']['participation_ratio']:.2f} "
        f"top1={nl_res['by_depth']['d70']['clouds']['word_mean_excl_pos0']['top1_var_share']:.3f}",
        flush=True,
    )
    return {"native_raw": raw_res, "newline_prefix": nl_res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec41-segs-json", type=Path, required=True)
    ap.add_argument("--models", type=str, default=",".join(BOSLESS_MODELS))
    ap.add_argument("--n-passages", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--clean-hf-cache", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    sec41 = json.loads(args.sec41_segs_json.read_text(encoding="utf-8"))
    segs_200 = sec41["eval_segs"][: args.n_passages]
    mkeys = [m.strip() for m in args.models.split(",") if m.strip()]
    print(f"[ITEM155] n_passages={len(segs_200)} models={mkeys}", flush=True)

    models_out = {}
    for mkey in mkeys:
        tm0 = time.time()
        repo_id = PB.MODEL_REGISTRY[mkey]
        model, tok, rev_sha = PB._load_model_bf16(repo_id, hf_token=hf_token)
        try:
            res = _audit_one_model(model, tok, segs_200, mkey, args.batch_size, args.max_len)
            res["repo_id"] = repo_id
            res["hf_revision_sha"] = rev_sha
            res["elapsed_sec"] = round(time.time() - tm0, 1)
            models_out[mkey] = res
        finally:
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()
            if args.clean_hf_cache:
                hf_hub = Path(os.environ.get("HF_HOME", "/root/.cache/huggingface")) / "hub"
                if hf_hub.exists():
                    for d in hf_hub.glob("models--*"):
                        shutil.rmtree(d, ignore_errors=True)

    any_outlier = any(v["native_raw"]["pos0_is_outlier_ge_3x"] for v in models_out.values())
    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 155 — Position-0 Outlier Audit on BOS-less Models (200 Sec. 4.1 Passages, 6 Depths, BF16 CUDA)",
        "zero_passage_text_stored": True,
        "code_audit_word_mean_excludes_pos0_already": True,
        "code_audit_details": (
            "Verified across extract_partb_108_109_110_111_113b_cuda.py (_word_end_token_indices: min_tok=1; "
            "_boundary_token_indices: max(1, ...)) and run_exploratory_item129a_130_whole_story_read_mlx_cpu.py "
            "(min_tok=1): registered word_mean and clause_end reads ALREADY exclude position 0 on all models."
        ),
        "n_passages": len(segs_200),
        "any_bosless_model_pos0_outlier_ge_3x": any_outlier,
        "models": models_out,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out_json)
    print(f"[ITEM155] ALL_DONE any_outlier={any_outlier} saved -> {args.out_json} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
