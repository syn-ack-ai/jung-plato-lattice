#!/usr/bin/env python3
"""
Exploratory Item 150 (Working-Out Direction Step 1 + Standing Rule 4, 2026-11-30 22:57 PT) —
Locate the Comparison Stage on Base Models (Anchor Swap at Option Block, Offset-Aligned, Native BF16 on G4 `partb1`).

STATUS: EXPLORATORY_UNREGISTERED (Pre-committed BEFORE running; base models ONLY per Standing Rule 4;
zero ARN text stored in repo/JSON/logs; stdout emits allow-listed `[ITEM150 ...]` lines only;
`84f/85` native BOS verified; `"\n"` newline-prefix variant run alongside native raw on BOS-less models per Step 0a).

Protocol (Step 1 + Referee Point 5a-5e):
  - Models (default = 4 base models, plus optional `llama31_8b_base` if accessible via read-only check):
      `gemma4_31b_base`, `gemma4_e4b_base`, `qwen3_06b_base`, `qwen35_9b_base` (+ `llama31_8b_base` if on disk/accessible).
  - Item selection: When `--both-cd-json` is omitted (Step 1 default), scores all `near_vs_far` ARN items
    (`294` items) first and selects EVERY item that qualifies as content-driven (`(m_ab > 0) != (m_ba > 0)`)
    for that model, reporting the exact count. (Also supports `--both-cd-json` if a fixed index list is passed.)
  - Anchor-swap donor = same item with identical two candidates in identical order (`AB` with `AB`, `BA` with `BA`),
    with the reference passage replaced by another distinct item's reference passage (deterministic derangement).
  - Offset-aligned option-block patching (`Option A: <c1>\n\nOption B: <c2>`, asserting exact token-id equality
    between donor & recipient option blocks) across coarse layers covering full depth UNION dense layers across
    `10-65%` depth. NEVER touches tail tokens or final position.
  - Controls: (1) Same-reference zero-effect guard (`donor == recipient`, max abs diff <= 1e-3);
    (2) Opposite-order `block1` control curve at coarse layers.
  - Output per model: localized comparison layer window `[onset_layer, plateau_layer]` where candidate-token
    states become reference-specific; if no localized window (`clear_rise == False`), records
    `"no localized comparison stage at the option block"` and sets fallback window = `20-50%` depth for Steps 2-3.
"""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import zlib

import numpy as np
import torch
from huggingface_hub import HfApi

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB

DEFAULT_BASE_MODELS_4 = ("gemma4_31b_base", "gemma4_e4b_base", "qwen3_06b_base", "qwen35_9b_base")
OPTIONAL_LLAMA_BASE = "llama31_8b_base"


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _paired_boot_mean_ci(vals: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    v = np.asarray(vals, dtype=np.float64)
    n = len(v)
    if n == 0:
        return {"n": 0, "mean": None, "ci95": [None, None], "sig_gt_0": False, "sig_lt_0": False}
    obs = float(v.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bs = v[idx].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {
        "n": int(n),
        "mean": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
    }


CAT_MAP = {
    ("far", "high"): "far_vs_near",
    ("far", "low"): "far_vs_far",
    ("near", "high"): "near_vs_near",
    ("near", "low"): "near_vs_far",
}


def _load_arn_rows(arn_csv: Path) -> list[dict]:
    """Load CC-BY-4.0 ARN CSV matching load_arn_csv verbatim, with fail-fast non-empty assertions."""
    rows = []
    with arn_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for idx, r in enumerate(csv.DictReader(f)):
            al = r["analogy_level"].strip().lower()
            ds = r["distractor_similarity"].strip().lower()
            cat = CAT_MAP[(al, ds)]
            ans = r["correct_answer"].strip()
            assert ans in ("1", "2"), f"Unexpected correct_answer={ans!r} at row {idx}"
            c1 = r["first_choice"].strip()
            c2 = r["second_choice"].strip()
            q = r["query_narrative"].strip()
            a = c1 if ans == "1" else c2
            d = c2 if ans == "1" else c1
            assert len(q) > 20 and len(a) > 20 and len(d) > 20, f"Empty ARN text at row {idx}"
            rows.append({"idx": idx, "id": str(r["id"]).strip(), "query": q, "analogy": a, "distractor": d, "category": cat})
    assert len(rows) == 1095, f"Expected 1095 ARN rows, got {len(rows)}"
    cats = [x["category"] for x in rows]
    for p in ("far_vs_near", "near_vs_far", "far_vs_far", "near_vs_near"):
        assert cats.count(p) > 200, f"ARN partition {p} unexpectedly small: {cats.count(p)}"
    return rows


def _build_prompt_and_opt_span(anchor: str, cand_1: str, cand_2: str, prefix: str = "") -> tuple[str, tuple[int, int], tuple[int, int]]:
    p0 = (
        prefix
        + "Read the reference passage and the two candidate passages below. "
        + "Which candidate shares the same underlying structure or pattern as the reference passage, "
        + "Option A or Option B?\n\nReference: "
    )
    p1_sep = "\n\n"
    p1_hdr = "Option A: "
    p2 = "\n\nOption B: "
    p3 = "\n\nAnswer: Option"
    ref_s = len(p0)
    ref_e = ref_s + len(anchor)
    opt_s = ref_e + len(p1_sep)
    txt = p0 + anchor + p1_sep + p1_hdr + cand_1 + p2 + cand_2 + p3
    opt_e = len(txt) - len(p3)
    return txt, (ref_s, ref_e), (opt_s, opt_e)


def _locate_token_span(offsets: list, char_s: int, char_e: int, shift: int) -> tuple[int, int]:
    first_t, last_t = -1, -1
    for ti, (ts, te) in enumerate(offsets):
        if te > char_s and ts < char_e:
            if first_t < 0:
                first_t = ti
            last_t = ti
    assert 0 <= first_t <= last_t, f"Empty token span for chars ({char_s}, {char_e})"
    return first_t + shift, last_t + shift


def _tokenize_with_native_bos(tok, text: str, opt_span: tuple[int, int], native_req: bool, bos_id: int | None) -> tuple[list[int], int, int]:
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    ids = [int(x) for x in enc["input_ids"]]
    offs = list(enc["offset_mapping"])
    shift = 0
    if native_req:
        assert bos_id is not None
        if not ids or ids[0] != int(bos_id):
            ids = [int(bos_id)] + ids
            shift = 1
    t0, t1 = _locate_token_span(offs, opt_span[0], opt_span[1], shift)
    return ids, t0, t1


def _make_deterministic_derangement(cd_idxs: list[int], rows: list[dict], seed: int = 150001) -> list[int]:
    rng = np.random.default_rng(seed)
    n = len(cd_idxs)
    for _ in range(2000):
        perm = rng.permutation(n)
        ok = True
        for i in range(n):
            ri, di = cd_idxs[i], cd_idxs[int(perm[i])]
            if ri == di or rows[ri]["query"].strip() == rows[di]["query"].strip():
                ok = False
                break
        if ok:
            return [cd_idxs[int(p)] for p in perm]
    raise RuntimeError("Could not build valid anchor-swap derangement")


@torch.no_grad()
def _capture_all_needed(model, layers, emb_layer, ids: list[int], needed_layers: list[int], dev):
    captured = {}
    handles = []
    if -1 in needed_layers:
        handles.append(emb_layer.register_forward_hook(lambda _m, _i, out: captured.__setitem__(-1, (out[0] if isinstance(out, tuple) else out).detach().clone())))
    for lv in needed_layers:
        if lv >= 0:
            handles.append(layers[lv].register_forward_hook(lambda _m, _i, out, l=lv: captured.__setitem__(l, (out[0] if isinstance(out, tuple) else out).detach().clone())))
    inp = torch.tensor([ids], dtype=torch.long, device=dev)
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=inp, use_cache=False)
        last_logits = out.logits[0, -1, :].detach().float().cpu()
    finally:
        for h in handles:
            h.remove()
        del inp
    return captured, last_logits


@torch.no_grad()
def _run_patched_single(model, layers, emb_layer, ids: list[int], lv: int, r_t0: int, d_slice: torch.Tensor, dev):
    L_opt = d_slice.shape[1]
    def _hook(_m, _i, out):
        if isinstance(out, tuple):
            h = out[0].clone()
            h[:, r_t0 : r_t0 + L_opt, :] = d_slice.to(device=h.device, dtype=h.dtype)
            return (h,) + out[1:]
        h = out.clone()
        h[:, r_t0 : r_t0 + L_opt, :] = d_slice.to(device=h.device, dtype=h.dtype)
        return h
    handle = emb_layer.register_forward_hook(_hook) if lv == -1 else layers[lv].register_forward_hook(_hook)
    inp = torch.tensor([ids], dtype=torch.long, device=dev)
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=inp, use_cache=False)
        last_logits = out.logits[0, -1, :].detach().float().cpu()
    finally:
        handle.remove()
        del inp
    return last_logits


def _atomic_write_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _build_layer_grid(n_layers: int) -> tuple[list[int], list[int], list[int]]:
    step_c = max(2, int(round(n_layers / 15.0)))
    coarse = [-1] + list(range(0, n_layers, step_c))
    if (n_layers - 2) not in coarse and (n_layers - 2) > 0:
        coarse.append(n_layers - 2)
    step_d = max(1, int(round(n_layers / 30.0)))
    d_lo = max(2, int(round(0.10 * n_layers)))
    d_hi = min(n_layers - 1, int(round(0.65 * n_layers)))
    dense = list(range(d_lo, d_hi + 1, step_d))
    grid = sorted(set(coarse) | set(dense))
    sr_check = sorted({-1, int(round(0.15 * n_layers)), int(round(0.35 * n_layers)), int(round(0.60 * n_layers)), int(round(0.85 * n_layers))})
    sr_check = [lv for lv in sr_check if lv < n_layers]
    return coarse, grid, sr_check


def _run_one_condition(model, tok, mkey: str, repo_id: str, rows: list[dict], fixed_cd: list[int] | None, prefix: str, cond_tag: str, ckpt_dir: Path, dev, max_items: int | None):
    ck_json = ckpt_dir / f"item150_{mkey}_{cond_tag}.json"
    if ck_json.exists():
        print(f"[ITEM150] {mkey} ({cond_tag}) [RESUMED]", flush=True)
        return json.loads(ck_json.read_text(encoding="utf-8"))

    tm0 = time.time()
    layers, emb_layer = PB._find_decoder_layers_and_embed(model)
    n_layers = len(layers)
    tcfg = getattr(model.config, "text_config", model.config)
    layer_types_cfg = getattr(tcfg, "layer_types", None)
    sliding_window_cfg = getattr(tcfg, "sliding_window", None)

    def _ltype(lv: int) -> str:
        if lv < 0:
            return "embedding"
        if layer_types_cfg is not None and 0 <= lv < len(layer_types_cfg):
            return str(layer_types_cfg[lv])
        return "standard"

    coarse_layers, layer_grid, same_ref_layers = _build_layer_grid(n_layers)
    native_req, bos_id, _, _, _ = PB._detect_native_bos_85(tok)
    tok_A = tok("Answer: Option A", add_special_tokens=False)["input_ids"][-1]
    tok_B = tok("Answer: Option B", add_special_tokens=False)["input_ids"][-1]
    assert tok_A != tok_B

    # Referee D.2: Token-length distribution of ALL 1,095 x 2 = 2,190 ARN prompts + share > sliding_window
    all_arn_lens = []
    for it in rows:
        for c1, c2 in ((it["analogy"], it["distractor"]), (it["distractor"], it["analogy"])):
            t_all, _, osp_all = _build_prompt_and_opt_span(it["query"], c1, c2, prefix=prefix)
            ids_all, _, _ = _tokenize_with_native_bos(tok, t_all, osp_all, native_req, bos_id)
            all_arn_lens.append(len(ids_all))
    lens_arr = np.asarray(all_arn_lens, dtype=np.int32)
    sw_val = int(sliding_window_cfg) if sliding_window_cfg is not None else None
    n_gt_sw = int((lens_arr > sw_val).sum()) if sw_val is not None else 0
    tok_len_dist = {
        "n_prompts": int(len(lens_arr)),
        "min": int(lens_arr.min()),
        "p10": round(float(np.percentile(lens_arr, 10)), 1),
        "p25": round(float(np.percentile(lens_arr, 25)), 1),
        "median": round(float(np.median(lens_arr)), 1),
        "mean": round(float(lens_arr.mean()), 2),
        "p75": round(float(np.percentile(lens_arr, 75)), 1),
        "p90": round(float(np.percentile(lens_arr, 90)), 1),
        "p95": round(float(np.percentile(lens_arr, 95)), 1),
        "max": int(lens_arr.max()),
        "sliding_window": sw_val,
        "n_gt_sliding_window": n_gt_sw if sw_val is not None else None,
        "share_gt_sliding_window": round(float(n_gt_sw / max(1, len(lens_arr))), 5) if sw_val is not None else None,
    }
    print(
        f"[ITEM150] {mkey:16s} ({cond_tag}) tok_len med={tok_len_dist['median']} p90={tok_len_dist['p90']} "
        f"max={tok_len_dist['max']} sw={sw_val} gt_sw={tok_len_dist['share_gt_sliding_window']}",
        flush=True,
    )

    # Determine content-driven near_vs_far items for this model (if fixed_cd not supplied)
    nvf_idxs = [i for i, r in enumerate(rows) if r["category"] == "near_vs_far"]
    if fixed_cd is not None:
        cd_idxs = list(fixed_cd)
        n_nvf_total = len(nvf_idxs)
    else:
        cd_idxs = []
        n_nvf_total = len(nvf_idxs)
        for gi in nvf_idxs:
            it = rows[gi]
            m_pair = []
            for c1, c2 in ((it["analogy"], it["distractor"]), (it["distractor"], it["analogy"])):
                txt, _, osp = _build_prompt_and_opt_span(it["query"], c1, c2, prefix=prefix)
                ids, _, _ = _tokenize_with_native_bos(tok, txt, osp, native_req, bos_id)
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
                m_pair.append(float((lg[tok_A] - lg[tok_B]).item()))
                del inp
            if (m_pair[0] > 0.0) != (m_pair[1] > 0.0):
                cd_idxs.append(gi)
    if max_items is not None:
        cd_idxs = cd_idxs[:max_items]
    N = len(cd_idxs)
    print(f"[ITEM150] {mkey:16s} ({cond_tag}) n_layers={n_layers} cd_items={N}/{n_nvf_total} grid={len(layer_grid)}", flush=True)

    fallback_win = [int(round(0.20 * n_layers)), int(round(0.50 * n_layers))]
    if N < 10:
        rec = {
            "hf_id": repo_id, "condition": cond_tag, "prefix_repr": repr(prefix),
            "n_layers": n_layers, "n_nvf_total": n_nvf_total, "n_cd_items": N,
            "reading_5e": {"clear_rise": False, "reading": "insufficient content-driven items (<10); using 20-50% fallback", "comparison_window_layers": fallback_win},
            "elapsed_sec": round(time.time() - tm0, 1),
        }
        _atomic_write_json(ck_json, rec)
        return rec

    donor_cd = _make_deterministic_derangement(cd_idxs, rows, seed=_det_seed(f"150|der|{mkey}|{cond_tag}"))
    pairing_sha = hashlib.sha256(json.dumps(list(zip(cd_idxs, donor_cd))).encode("utf-8")).hexdigest()

    items_tok = []
    n_exact_opt_match = 0
    for r_gi, d_gi in zip(cd_idxs, donor_cd):
        r_it, d_it = rows[r_gi], rows[d_gi]
        ord_recs = []
        for c1, c2 in ((r_it["analogy"], r_it["distractor"]), (r_it["distractor"], r_it["analogy"])):
            r_txt, _, r_osp = _build_prompt_and_opt_span(r_it["query"], c1, c2, prefix=prefix)
            d_txt, _, d_osp = _build_prompt_and_opt_span(d_it["query"], c1, c2, prefix=prefix)
            r_ids, r_t0, r_t1 = _tokenize_with_native_bos(tok, r_txt, r_osp, native_req, bos_id)
            d_ids, d_t0, d_t1 = _tokenize_with_native_bos(tok, d_txt, d_osp, native_req, bos_id)
            r_opt = r_ids[r_t0 : r_t1 + 1]
            d_opt = d_ids[d_t0 : d_t1 + 1]
            n_exact_opt_match += int(r_opt == d_opt)
            ord_recs.append({"r_ids": r_ids, "r_t0": r_t0, "d_ids": d_ids, "d_t0": d_t0, "L_opt": min(len(r_opt), len(d_opt))})
        items_tok.append(ord_recs)

    ck_npz = ckpt_dir / f"item150_{mkey}_{cond_tag}_arr.npz"
    done_i = 0
    unp_signed = np.zeros((N, 2), dtype=np.float64)
    pat_signed = np.zeros((len(layer_grid), N, 2), dtype=np.float64)
    opp_b1_flip = np.zeros((len(coarse_layers), N, 2), dtype=np.float64)
    same_ref_max_diff = {lv: 0.0 for lv in same_ref_layers}

    if ck_npz.exists():
        z = np.load(ck_npz)
        done_i = int(z["done_i"])
        unp_signed[:] = z["unp_signed"]
        pat_signed[:] = z["pat_signed"]
        opp_b1_flip[:] = z["opp_b1_flip"]

    for ii in range(done_i, N):
        ord_recs = items_tok[ii]
        r_caps, r_unp_diff = [], []
        for oi in (0, 1):
            rec = ord_recs[oi]
            needed_r = sorted(set(coarse_layers) | set(same_ref_layers))
            rcap, rlog = _capture_all_needed(model, layers, emb_layer, rec["r_ids"], needed_r, dev)
            r_diff = float(rlog[tok_A].item() - rlog[tok_B].item())
            r_caps.append(rcap)
            r_unp_diff.append(r_diff)
            unp_signed[ii, oi] = r_diff if oi == 0 else -r_diff

        for oi in (0, 1):
            rec = ord_recs[oi]
            L_opt = rec["L_opt"]
            dcap, _ = _capture_all_needed(model, layers, emb_layer, rec["d_ids"], layer_grid, dev)
            for li_idx, lv in enumerate(layer_grid):
                d_sl = dcap[lv][:, rec["d_t0"] : rec["d_t0"] + L_opt, :]
                plog = _run_patched_single(model, layers, emb_layer, rec["r_ids"], lv, rec["r_t0"], d_sl, dev)
                p_diff = float(plog[tok_A].item() - plog[tok_B].item())
                pat_signed[li_idx, ii, oi] = p_diff if oi == 0 else -p_diff
            if ii < 12:
                for lv in same_ref_layers:
                    r_sl = r_caps[oi][lv][:, rec["r_t0"] : rec["r_t0"] + L_opt, :]
                    plog = _run_patched_single(model, layers, emb_layer, rec["r_ids"], lv, rec["r_t0"], r_sl, dev)
                    p_diff = float(plog[tok_A].item() - plog[tok_B].item())
                    same_ref_max_diff[lv] = max(same_ref_max_diff[lv], abs(p_diff - r_unp_diff[oi]))
            del dcap

        for ci_i, lv in enumerate(coarse_layers):
            for oi in (0, 1):
                other = 1 - oi
                L_o = min(ord_recs[oi]["L_opt"], ord_recs[other]["L_opt"])
                o_sl = r_caps[other][lv][:, ord_recs[other]["r_t0"] : ord_recs[other]["r_t0"] + L_o, :]
                plog = _run_patched_single(model, layers, emb_layer, ord_recs[oi]["r_ids"], lv, ord_recs[oi]["r_t0"], o_sl, dev)
                p_diff = float(plog[tok_A].item() - plog[tok_B].item())
                opp_b1_flip[ci_i, ii, oi] = 1.0 if ((p_diff > 0.0) != (r_unp_diff[oi] > 0.0)) else 0.0
        del r_caps

        if (ii + 1) % 25 == 0 or (ii + 1) == N:
            tmpz = ck_npz.with_name(ck_npz.stem + ".tmp.npz")
            np.savez(tmpz, done_i=np.array(ii + 1), unp_signed=unp_signed, pat_signed=pat_signed, opp_b1_flip=opp_b1_flip)
            tmpz.replace(ck_npz)
            print(f"[ITEM150] {mkey:16s} ({cond_tag}) progress {ii+1}/{N} elapsed_s={time.time()-tm0:.1f}", flush=True)

    sr_max = max(same_ref_max_diff.values()) if same_ref_max_diff else 0.0
    assert sr_max <= 1e-2, f"Same-ref guard failed: {sr_max}"

    unp_ord_acc = 0.5 * ((unp_signed[:, 0] > 0.0).astype(np.float64) + (unp_signed[:, 1] > 0.0).astype(np.float64))
    unp_ord_margin = 0.5 * (unp_signed[:, 0] + unp_signed[:, 1])
    unp_msign_acc = (unp_ord_margin > 0.0).astype(np.float64)
    coarse_idx_map = {lv: i for i, lv in enumerate(coarse_layers)}

    by_layer = {}
    margin_drops_list = []
    l0_mvec = None
    for li_idx, lv in enumerate(layer_grid):
        lkey = "emb_out" if lv == -1 else f"L{lv}"
        ps = pat_signed[li_idx]
        p_ord_acc = 0.5 * ((ps[:, 0] > 0.0).astype(np.float64) + (ps[:, 1] > 0.0).astype(np.float64))
        p_ord_margin = 0.5 * (ps[:, 0] + ps[:, 1])
        p_msign_acc = (p_ord_margin > 0.0).astype(np.float64)
        acc_drop_v = unp_ord_acc - p_ord_acc
        m_drop_v = unp_ord_margin - p_ord_margin
        if lv == 0:
            l0_mvec = m_drop_v
        rec_l = {
            "layer": lv,
            "layer_type": _ltype(lv),
            "depth_frac": round(lv / float(n_layers), 4) if lv >= 0 else -0.01,
            "patched_order_avg_acc": round(float(p_ord_acc.mean()), 5),
            "patched_order_avg_margin": round(float(p_ord_margin.mean()), 5),
            "acc_drop_unp_minus_pat": _paired_boot_mean_ci(acc_drop_v, _det_seed(f"150|{mkey}|{cond_tag}|{lkey}|acc")),
            "margin_sign_acc_drop": _paired_boot_mean_ci(unp_msign_acc - p_msign_acc, _det_seed(f"150|{mkey}|{cond_tag}|{lkey}|ms")),
            "margin_drop_unp_minus_pat": _paired_boot_mean_ci(m_drop_v, _det_seed(f"150|{mkey}|{cond_tag}|{lkey}|m")),
        }
        if lv in coarse_idx_map:
            rec_l["control_opposite_order_block1_flip_rate"] = _paired_boot_mean_ci(opp_b1_flip[coarse_idx_map[lv]].mean(axis=1), _det_seed(f"150|{mkey}|{cond_tag}|{lkey}|opp"))
        by_layer[lkey] = rec_l
        margin_drops_list.append((lv, lkey, rec_l["margin_drop_unp_minus_pat"]["mean"], m_drop_v))

    late_cut = int(round(0.45 * n_layers))
    late_m = [(lv, lk, val, vec) for lv, lk, val, vec in margin_drops_list if lv >= late_cut]
    pk_lv, pk_lk, pk_mval, pk_mvec = max(late_m, key=lambda x: x[2])
    pk_a_rec = by_layer[pk_lk]["acc_drop_unp_minus_pat"]
    pk_m_rec = by_layer[pk_lk]["margin_drop_unp_minus_pat"]
    rise_vs_l0 = _paired_boot_mean_ci(pk_mvec - l0_mvec, _det_seed(f"150|{mkey}|{cond_tag}|rise"))
    emb_m = by_layer["emb_out"]["margin_drop_unp_minus_pat"]["mean"]
    clear_rise = bool(abs(emb_m) < 0.05 and pk_m_rec["sig_gt_0"] and pk_a_rec["sig_gt_0"] and rise_vs_l0["sig_gt_0"] and (pk_a_rec["mean"] >= 0.08 or pk_mval >= 0.40))
    onset_lv = next((lv for lv, _, val, _ in margin_drops_list if lv >= 0 and val >= 0.20 * pk_mval), None) if clear_rise else None
    plat_lv = next((lv for lv, _, val, _ in margin_drops_list if lv >= 0 and val >= 0.80 * pk_mval), None) if clear_rise else None

    # Referee D.1: Find largest single-step jump layer and annotate layer_type (sliding_attention vs full_attention)
    step_jumps = []
    for k_i in range(1, len(margin_drops_list)):
        lv_prev, _, v_prev, _ = margin_drops_list[k_i - 1]
        lv_cur, lk_cur, v_cur, _ = margin_drops_list[k_i]
        if lv_prev >= 0:
            step_jumps.append((v_cur - v_prev, lv_prev, lv_cur, lk_cur))
    max_jmp = max(step_jumps, key=lambda x: x[0]) if step_jumps else (0.0, 0, 0, "L0")
    jmp_delta, jmp_from, jmp_to, jmp_lk = max_jmp

    comp_win = [int(onset_lv), int(plat_lv)] if (clear_rise and onset_lv is not None and plat_lv is not None and plat_lv >= onset_lv) else fallback_win
    if clear_rise:
        reading_str = (
            f"localized comparison stage at option block: L{onset_lv}({_ltype(onset_lv)})..L{plat_lv}({_ltype(plat_lv)}) "
            f"[peak {pk_lk}({_ltype(pk_lv)}), max_jump L{jmp_from}->L{jmp_to}({_ltype(jmp_to)}) {jmp_delta:+.4f}]"
        )
        steps_2_3_note = "Steps 2-3 target the localized comparison window at candidate tokens."
    else:
        reading_str = (
            f"no localized comparison stage at the option block (fallback 20-50% = L{fallback_win[0]}..L{fallback_win[1]}; "
            "Steps 2-3 then move story descriptions, not a located comparing step)"
        )
        steps_2_3_note = "Steps 2-3 then move story descriptions, not a located comparing step."

    rec = {
        "hf_id": repo_id, "condition": cond_tag, "prefix_repr": repr(prefix),
        "n_layers": n_layers, "sliding_window": sw_val,
        "arn_prompt_token_length_dist_referee_D2": tok_len_dist,
        "n_nvf_total": n_nvf_total, "n_cd_items": N,
        "cd_item_indices": cd_idxs, "pairing_derangement_sha256": pairing_sha,
        "exact_opt_block_tok_match_prompts": f"{n_exact_opt_match}/{2*N}",
        "bf16_unpatched_order_avg_acc": round(float(unp_ord_acc.mean()), 5),
        "bf16_unpatched_order_avg_margin": round(float(unp_ord_margin.mean()), 5),
        "same_ref_zero_effect_guard": {"max_abs_logit_diff": round(sr_max, 6), "passed": bool(sr_max <= 1e-2)},
        "by_layer": by_layer,
        "reading_5e": {
            "peak_late_layer": pk_lk, "peak_late_layer_type": _ltype(pk_lv),
            "peak_margin_drop": pk_m_rec, "peak_acc_drop": pk_a_rec,
            "plateau_minus_L0_margin_drop": rise_vs_l0, "emb_out_margin_drop": emb_m,
            "onset_layer": onset_lv, "onset_layer_type": (_ltype(onset_lv) if onset_lv is not None else None),
            "plateau_layer": plat_lv, "plateau_layer_type": (_ltype(plat_lv) if plat_lv is not None else None),
            "max_step_jump": {
                "from_layer": int(jmp_from), "to_layer": int(jmp_to),
                "to_layer_type": _ltype(jmp_to), "margin_drop_jump": round(float(jmp_delta), 5),
            },
            "clear_rise": clear_rise,
            "comparison_window_layers": comp_win, "used_fallback_20_50": not clear_rise,
            "steps_2_3_interpretation_referee_D3": steps_2_3_note,
            "reading": reading_str,
        },
        "elapsed_sec": round(time.time() - tm0, 1),
    }
    _atomic_write_json(ck_json, rec)
    print(
        f"[ITEM150] DONE {mkey:16s} ({cond_tag}) N={N} win={comp_win} clear={clear_rise} "
        f"onset={onset_lv}({_ltype(onset_lv) if onset_lv is not None else 'none'}) "
        f"plat={plat_lv}({_ltype(plat_lv) if plat_lv is not None else 'none'}) "
        f"jump=L{jmp_from}->L{jmp_to}({_ltype(jmp_to)} {jmp_delta:+.4f}) pk={pk_lk}({_ltype(pk_lv)})",
        flush=True,
    )
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--both-cd-json", type=Path, default=None, help="Optional fixed cd index JSON; omit to self-select all cd items per base model")
    ap.add_argument("--models", type=str, default=",".join(DEFAULT_BASE_MODELS_4))
    ap.add_argument("--include-llama-if-accessible", action="store_true")
    ap.add_argument("--include-newline-bosless", action="store_true", default=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--clean-hf-cache", action="store_true")
    args = ap.parse_args()

    t0_all = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    rows = _load_arn_rows(args.arn_csv)
    fixed_cd = json.loads(args.both_cd_json.read_text(encoding="utf-8"))["both_cd"] if args.both_cd_json else None
    selected = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.include_llama_if_accessible and OPTIONAL_LLAMA_BASE not in selected:
        try:
            HfApi(token=hf_token).get_paths_info(PB.MODEL_REGISTRY[OPTIONAL_LLAMA_BASE], paths=["config.json"])
            selected.append(OPTIONAL_LLAMA_BASE)
        except Exception:
            pass
    print(f"[ITEM150] models={selected} fixed_cd={len(fixed_cd) if fixed_cd else 'per_model_self_cd'}", flush=True)

    models_out = {}
    for mkey in selected:
        repo_id = PB.MODEL_REGISTRY[mkey]
        model, tok, rev_sha = PB._load_model_bf16(repo_id, hf_token=hf_token)
        native_req, _, _, _, _ = PB._detect_native_bos_85(tok)
        try:
            res_nat = _run_one_condition(model, tok, mkey, repo_id, rows, fixed_cd, "", "native", args.ckpt_dir, dev, args.max_items)
            m_entry = {"hf_revision_sha": rev_sha, "native_bos_required": bool(native_req), "native": res_nat}
            if (not native_req) and args.include_newline_bosless:
                m_entry["newline_prefix"] = _run_one_condition(model, tok, mkey, repo_id, rows, fixed_cd, "\n", "newline", args.ckpt_dir, dev, args.max_items)
            models_out[mkey] = m_entry
        finally:
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()
            if args.clean_hf_cache:
                hf_hub = Path(os.environ.get("HF_HOME", "/root/.cache/huggingface")) / "hub"
                if hf_hub.exists():
                    for d in hf_hub.glob("models--*"):
                        shutil.rmtree(d, ignore_errors=True)

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 150 — Locate the Comparison Stage on Base Models (Anchor Swap at Option Block, BF16 CUDA)",
        "zero_arn_text_stored": True,
        "script_sha256": script_sha,
        "models_order": selected,
        "models": models_out,
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    _atomic_write_json(args.out_json, rep)
    print(f"[ITEM150] ALL_DONE out={args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
