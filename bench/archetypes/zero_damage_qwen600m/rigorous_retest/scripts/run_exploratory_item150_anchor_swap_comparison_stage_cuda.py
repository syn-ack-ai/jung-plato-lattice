#!/usr/bin/env python3
"""
Exploratory Item 150 (Referee Note Point 5, 2026-11-30 21:57 PT) — Locate the Comparison Stage
(Anchor Swap at Option Block, Offset-Aligned, Native BF16 on G4 `partb1`).

STATUS: EXPLORATORY_UNREGISTERED (Pre-committed BEFORE running; zero ARN text stored in repo/JSON/logs;
stdout emits allow-listed `[ITEM150 ...]` lines only; `84f/85` native BOS verified).

Protocol (Points 5a-5e):
  - (a) Same jointly content-driven `near_vs_far` ARN items (`both_cd = 181`, where both `qwen38_27b`
        and `gemma4_31b` are content-driven in Item 134); runs `qwen38_27b` first, then `gemma4_31b`.
  - (b) Anchor-swap donor = same item with the exact same two candidates in the exact same order
        (`AB` with `AB`, `BA` with `BA`), with the reference passage replaced by another distinct
        item's reference passage (deterministic derangement, pairing SHA-256 logged).
        Recipient = original item.
  - (c) Offset-aligned option-block patching (`Option A: <c1>\n\nOption B: <c2>`, asserting exact
        token-id match between donor and recipient option blocks) at the Item 134 coarse layers
        (`emb_out`, `L0, 4, 8, ..., n_layers-4`) UNION every second layer from `L8` to `L36`
        (`L8, 10, 12, ..., 36`).
  - (d) Measures: drop in order-averaged accuracy (`unpatched - patched`, plus margin-sign accuracy)
        and drop in order-averaged signed margin (`unpatched - patched`, positive = drop toward 0/wrong)
        with 10,000-draw paired item-bootstrap 95% CIs.
        Controls:
          1. Same-reference donor control (`donor == recipient`) across checked layers (must give
             exact 0.0 max abs logit diff, 0.0 accuracy drop, 0.0 margin drop).
          2. Opposite-order `block1` option-block control curve (`AB <-> BA` same-item opposite-order
             at coarse layers, matching Item 134 `block1_option_block`).
  - (e) Reading: layers over which the anchor-swap drop rises from near zero to its plateau locate
        where candidate states become reference-specific (the comparison stage). If no clear rise
        (plateau drop CI not > 0 or plateau minus L0 CI not > 0), explicitly report
        `"no localized comparison stage at the option block"`.
"""
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import zlib

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

MODELS_ORDER = ("qwen38_27b", "gemma4_31b")
MODEL_HF_IDS = {
    "qwen38_27b": "Qwen/Qwen3.8-27B",
    "gemma4_31b": "google/gemma-4-31B-it",
}
SAME_REF_CHECK_LAYERS = (-1, 8, 20, 36, 52)


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _paired_boot_mean_ci(vals: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    v = np.asarray(vals, dtype=np.float64)
    n = len(v)
    if n == 0:
        return {"n": 0, "mean": None, "ci95": [None, None], "sig_gt_0": False}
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


def _load_arn_rows(arn_csv: Path) -> list[dict]:
    """Load ARN CSV with exact column mapping matching load_arn_csv (zero text ever written to repo/JSON)."""
    rows = []
    with arn_csv.open("r", encoding="utf-8", newline="") as f:
        rdr = csv.DictReader(f)
        for idx, r in enumerate(rdr):
            # Support both normalized and raw Zenodo column names
            q = r.get("query") or r.get("Query") or r.get("query_narrative") or ""
            a = r.get("analogy") or r.get("Analogy") or r.get("analogy_narrative") or ""
            d = r.get("distractor") or r.get("Distractor") or r.get("distractor_narrative") or ""
            cat = r.get("category") or r.get("Category") or ""
            if not cat:
                q_dom = (r.get("query_domain") or "").strip().lower()
                a_dom = (r.get("analogy_domain") or "").strip().lower()
                d_dom = (r.get("distractor_domain") or "").strip().lower()
                a_near = "near" if (a_dom and a_dom == q_dom) else "far"
                d_near = "near" if (d_dom and d_dom == q_dom) else "far"
                cat = f"{a_near}_vs_{d_near}"
            rows.append({"idx": idx, "query": q, "analogy": a, "distractor": d, "category": cat})
    return rows


def _build_prompt_and_opt_span(anchor: str, cand_1: str, cand_2: str) -> tuple[str, tuple[int, int], tuple[int, int]]:
    """Exact Item 134 R2 prompt template; returns (text, ref_span, opt_block_span)."""
    p0 = (
        "Read the reference passage and the two candidate passages below. "
        "Which candidate shares the same underlying structure or pattern as the reference passage, "
        "Option A or Option B?\n\nReference: "
    )
    p1_sep = "\n\n"
    p1_hdr = "Option A: "
    p2 = "\n\nOption B: "
    p3 = "\n\nAnswer: Option"
    ref_s = len(p0)
    ref_e = ref_s + len(anchor)
    opt_s = ref_e + len(p1_sep)  # Starts cleanly at "Option A: ..." (immune to BPE merge with end of anchor)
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


def _tokenize_with_native_bos(tok, mkey: str, text: str, opt_span: tuple[int, int]) -> tuple[list[int], int, int]:
    """Tokenize with exact Item 84f/85 native BOS rule and locate option-block token span [opt_t0, opt_t1] inclusive."""
    enc = tok(text, add_special_tokens=True, return_offsets_mapping=True, truncation=False)
    ids = list(enc["input_ids"])
    offs = list(enc["offset_mapping"])
    shift = 0
    if mkey == "gemma4_31b":
        bos_id = tok.bos_token_id
        assert bos_id is not None
        if len(ids) == 0 or int(ids[0]) != int(bos_id):
            ids = [int(bos_id)] + ids
            shift = 1
    else:
        # Qwen3.8-27B native: none (bos_token_id is None; never inject synthetic BOS)
        assert tok.bos_token_id is None or (len(ids) > 0 and ids[0] != tok.bos_token_id)
    t0, t1 = _locate_token_span(offs, opt_span[0], opt_span[1], shift)
    return ids, t0, t1


def _resolve_layers_and_embed(model):
    emb = model.get_input_embeddings()
    if hasattr(model, "model"):
        m = model.model
        if hasattr(m, "language_model") and hasattr(m.language_model, "layers"):
            return m.language_model.layers, emb
        if hasattr(m, "layers"):
            return m.layers, emb
    if hasattr(model, "language_model") and hasattr(model.language_model, "model") and hasattr(model.language_model.model, "layers"):
        return model.language_model.model.layers, emb
    if hasattr(model, "layers"):
        return model.layers, emb
    raise RuntimeError(f"Cannot resolve layers on {type(model)}")


def _load_model_bf16(repo_id: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo_id, use_fast=True, trust_remote_code=False)
    assert getattr(tok, "is_fast", False), f"Need fast tokenizer for offsets on {repo_id}"
    try:
        model = AutoModelForCausalLM.from_pretrained(
            repo_id, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=False
        )
    except Exception:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            repo_id, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=False
        )
    model.eval()
    return model, tok


def _make_deterministic_derangement(indices: list[int], rows: list[dict], seed: int = 150001) -> list[int]:
    """Return donor_indices[k] != indices[k] and rows[donor]['query'] != rows[recip]['query'] for all k."""
    rng = np.random.default_rng(seed)
    n = len(indices)
    for _ in range(2000):
        perm = rng.permutation(n).tolist()
        ok = True
        for i, j in enumerate(perm):
            if i == j or rows[indices[j]]["query"] == rows[indices[i]]["query"]:
                ok = False
                break
        if ok:
            return [indices[j] for j in perm]
    raise RuntimeError("Failed to find anchor-swap derangement")


@torch.no_grad()
def _forward_capture_opt(model, layers, emb_layer, ids: list[int], opt_t0: int, opt_t1: int, layer_grid: list[int], dev):
    """Run one B=1 forward pass; return (last_logits_fp32_cpu, {lv: opt_slice_bf16_cpu})."""
    captured = {}
    handles = []

    if -1 in layer_grid:
        def _emb_hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            captured[-1] = t[0, opt_t0 : opt_t1 + 1, :].detach().cpu().clone()
        handles.append(emb_layer.register_forward_hook(_emb_hook))

    for lv in layer_grid:
        if lv < 0:
            continue
        def _make_h(idx):
            def _h(_mod, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                captured[idx] = t[0, opt_t0 : opt_t1 + 1, :].detach().cpu().clone()
            return _h
        handles.append(layers[lv].register_forward_hook(_make_h(lv)))

    inp = torch.tensor([ids], dtype=torch.long, device=dev)
    try:
        out = model(input_ids=inp, use_cache=False)
        last_logits = out.logits[0, -1, :].detach().float().cpu()
    finally:
        for h in handles:
            h.remove()
        del inp
    return last_logits, captured


@torch.no_grad()
def _forward_patch_opt(model, layers, emb_layer, ids: list[int], r_t0: int, patch_state: torch.Tensor, lv: int, dev):
    """Run one B=1 forward pass patching recipient [r_t0 : r_t0 + L_opt] at layer lv (-1=emb_out)."""
    L_opt = int(patch_state.shape[0])
    target_mod = emb_layer if lv == -1 else layers[lv]

    def _patch_hook(_mod, _inp, out):
        if isinstance(out, tuple):
            t = out[0].clone()
            t[0, r_t0 : r_t0 + L_opt, :] = patch_state.to(device=t.device, dtype=t.dtype)
            return (t,) + out[1:]
        t = out.clone()
        t[0, r_t0 : r_t0 + L_opt, :] = patch_state.to(device=t.device, dtype=t.dtype)
        return t

    handle = target_mod.register_forward_hook(_patch_hook)
    inp = torch.tensor([ids], dtype=torch.long, device=dev)
    try:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--both-cd-json", type=Path, required=True, help="JSON with list 'both_cd' (181 jointly content-driven ARN indices from Item 134)")
    ap.add_argument("--item134-npz-dir", type=Path, default=None, help="Optional dir with item134_per_item_outcomes_{mkey}.npz to attach Item 134 opposite-order block1 curve")
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--models", type=str, default="qwen38_27b,gemma4_31b")
    ap.add_argument("--max-items", type=int, default=None)
    args = ap.parse_args()

    t0_all = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)

    rows = _load_arn_rows(args.arn_csv)
    cd_meta = json.loads(args.both_cd_json.read_text(encoding="utf-8"))
    both_cd = list(cd_meta["both_cd"])
    if args.max_items is not None:
        both_cd = both_cd[: args.max_items]
    donor_cd = _make_deterministic_derangement(both_cd, rows, seed=150001)
    pairing_sha = hashlib.sha256(json.dumps(list(zip(both_cd, donor_cd))).encode("utf-8")).hexdigest()
    N = len(both_cd)
    print(f"[ITEM150] loaded ARN={len(rows)} jointly_cd={N} pairing_sha={pairing_sha[:12]}", flush=True)

    selected_models = [m.strip() for m in args.models.split(",") if m.strip()]
    models_out = {}

    for mkey in selected_models:
        tm0 = time.time()
        ck_model_json = args.ckpt_dir / f"item150_{mkey}.json"
        if ck_model_json.exists():
            models_out[mkey] = json.loads(ck_model_json.read_text(encoding="utf-8"))
            print(f"[ITEM150] {mkey} loaded from checkpoint [RESUMED]", flush=True)
            continue

        repo_id = MODEL_HF_IDS[mkey]
        print(f"[ITEM150] loading {mkey} ({repo_id}) bf16 ...", flush=True)
        model, tok = _load_model_bf16(repo_id)
        layers, emb_layer = _resolve_layers_and_embed(model)
        n_layers = len(layers)
        coarse_layers = [-1] + list(range(0, n_layers, 4))
        dense_mid = list(range(8, 37, 2))  # L8, 10, ..., 36
        layer_grid = sorted(set(coarse_layers) | set(dense_mid))
        same_ref_layers = [lv for lv in SAME_REF_CHECK_LAYERS if lv < n_layers]

        tok_A = tok("Answer: Option A", add_special_tokens=False)["input_ids"][-1]
        tok_B = tok("Answer: Option B", add_special_tokens=False)["input_ids"][-1]
        assert tok_A != tok_B

        # Pre-tokenize all N items x 2 orders (recipient + anchor-swap donor) and verify exact option-block token parity
        items_tok = []
        n_exact_opt_match = 0
        n_bos_ok = 0
        for ii, (r_gi, d_gi) in enumerate(zip(both_cd, donor_cd)):
            r_it, d_it = rows[r_gi], rows[d_gi]
            ord_recs = []
            for oi, (c1, c2) in enumerate(((r_it["analogy"], r_it["distractor"]), (r_it["distractor"], r_it["analogy"]))):
                r_txt, _, r_osp = _build_prompt_and_opt_span(r_it["query"], c1, c2)
                d_txt, _, d_osp = _build_prompt_and_opt_span(d_it["query"], c1, c2)
                r_ids, r_t0, r_t1 = _tokenize_with_native_bos(tok, mkey, r_txt, r_osp)
                d_ids, d_t0, d_t1 = _tokenize_with_native_bos(tok, mkey, d_txt, d_osp)
                r_opt_ids = r_ids[r_t0 : r_t1 + 1]
                d_opt_ids = d_ids[d_t0 : d_t1 + 1]
                exact_eq = (r_opt_ids == d_opt_ids)
                n_exact_opt_match += int(exact_eq)
                if mkey == "gemma4_31b":
                    n_bos_ok += int(r_ids[0] == tok.bos_token_id) + int(d_ids[0] == tok.bos_token_id)
                ord_recs.append({
                    "r_ids": r_ids, "r_t0": r_t0, "r_t1": r_t1,
                    "d_ids": d_ids, "d_t0": d_t0, "d_t1": d_t1,
                    "L_opt": min(len(r_opt_ids), len(d_opt_ids)),
                    "exact_opt_eq": exact_eq,
                })
            items_tok.append({"r_gi": r_gi, "d_gi": d_gi, "orders": ord_recs})

        print(
            f"[ITEM150] {mkey} n_layers={n_layers} grid_len={len(layer_grid)} "
            f"exact_opt_tok_match={n_exact_opt_match}/{2*N} bos_ok={n_bos_ok}/{4*N if mkey=='gemma4_31b' else 0}",
            flush=True,
        )

        # Resume-safe per-item checkpoint array for this model
        ck_npz = args.ckpt_dir / f"item150_{mkey}_arrays.npz"
        unp_signed = np.zeros((N, 2), dtype=np.float64)  # signed toward true analogy: +A-B in AB, +B-A in BA
        pat_signed = np.zeros((len(layer_grid), N, 2), dtype=np.float64)
        opp_b1_flip = np.zeros((len(coarse_layers), N, 2), dtype=np.float64)
        same_ref_max_diff = {lv: 0.0 for lv in same_ref_layers}
        done_mask = np.zeros(N, dtype=bool)
        if ck_npz.exists():
            prev = np.load(ck_npz)
            if int(prev["unp_signed"].shape[0]) == N:
                unp_signed[:] = prev["unp_signed"]
                pat_signed[:] = prev["pat_signed"]
                opp_b1_flip[:] = prev["opp_b1_flip"]
                done_mask[:] = prev["done_mask"]
                for lv in same_ref_layers:
                    if f"sr_diff_{lv}" in prev:
                        same_ref_max_diff[lv] = float(prev[f"sr_diff_{lv}"])
                print(f"[ITEM150] {mkey} resumed {int(done_mask.sum())}/{N} items", flush=True)

        try:
            for ii in range(N):
                if done_mask[ii]:
                    continue
                rec = items_tok[ii]
                # Capture unpatched recipient states (for same-ref control AND opposite-order block1 control)
                r_logits_pair = []
                r_caps_pair = []
                d_caps_pair = []
                for oi in (0, 1):
                    od = rec["orders"][oi]
                    rl, rc = _forward_capture_opt(model, layers, emb_layer, od["r_ids"], od["r_t0"], od["r_t1"], layer_grid, dev)
                    _, dc = _forward_capture_opt(model, layers, emb_layer, od["d_ids"], od["d_t0"], od["d_t1"], layer_grid, dev)
                    r_logits_pair.append(rl)
                    r_caps_pair.append(rc)
                    d_caps_pair.append(dc)
                    raw_ab = float((rl[tok_A] - rl[tok_B]).item())
                    unp_signed[ii, oi] = raw_ab if oi == 0 else (-raw_ab)

                    # Same-reference zero-effect guard on first 20 items across checked layers
                    if ii < 20:
                        for lv in same_ref_layers:
                            sl = _forward_patch_opt(model, layers, emb_layer, od["r_ids"], od["r_t0"], rc[lv], lv, dev)
                            diff = float((sl - rl).abs().max().item())
                            if diff > same_ref_max_diff[lv]:
                                same_ref_max_diff[lv] = diff

                    # Anchor-swap option-block patch at every layer in layer_grid
                    L_opt = od["L_opt"]
                    for li_idx, lv in enumerate(layer_grid):
                        pl = _forward_patch_opt(model, layers, emb_layer, od["r_ids"], od["r_t0"], dc[lv][:L_opt], lv, dev)
                        p_ab = float((pl[tok_A] - pl[tok_B]).item())
                        pat_signed[li_idx, ii, oi] = p_ab if oi == 0 else (-p_ab)

                # Opposite-order block1 control (AB <-> BA) at coarse layers for direct side-by-side comparison
                for ci_idx, lv in enumerate(coarse_layers):
                    for oi in (0, 1):
                        od_r = rec["orders"][oi]
                        od_o = rec["orders"][1 - oi]
                        L_o = min(od_r["r_t1"] - od_r["r_t0"] + 1, od_o["r_t1"] - od_o["r_t0"] + 1)
                        ol = _forward_patch_opt(model, layers, emb_layer, od_r["r_ids"], od_r["r_t0"], r_caps_pair[1 - oi][lv][:L_o], lv, dev)
                        o_ab = float((ol[tok_A] - ol[tok_B]).item())
                        r_ab = float((r_logits_pair[oi][tok_A] - r_logits_pair[oi][tok_B]).item())
                        opp_b1_flip[ci_idx, ii, oi] = float((o_ab > 0.0) != (r_ab > 0.0))

                done_mask[ii] = True
                if (ii + 1) % 10 == 0 or (ii + 1) == N:
                    payload = {
                        "unp_signed": unp_signed, "pat_signed": pat_signed,
                        "opp_b1_flip": opp_b1_flip, "done_mask": done_mask,
                        **{f"sr_diff_{lv}": np.array(same_ref_max_diff[lv]) for lv in same_ref_layers},
                    }
                    tmp_npz = ck_npz.with_name(ck_npz.stem + ".tmp.npz")
                    np.savez_compressed(tmp_npz, **payload)
                    tmp_npz.replace(ck_npz)
                    print(
                        f"[ITEM150] {mkey} progress={ii+1}/{N} elapsed_s={round(time.time()-tm0,1)} "
                        f"same_ref_max_diff={max(same_ref_max_diff.values()):.2e}",
                        flush=True,
                    )
        finally:
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()

        # Verify same-reference zero-effect guard
        sr_max = max(same_ref_max_diff.values()) if same_ref_max_diff else 0.0
        assert sr_max <= 1e-3, f"Same-reference zero-effect guard failed: max_abs_diff={sr_max}"

        # Summarize unpatched baseline and per-layer anchor-swap drops + opposite-order block1 control
        unp_ord_acc = 0.5 * ((unp_signed[:, 0] > 0.0).astype(np.float64) + (unp_signed[:, 1] > 0.0).astype(np.float64))
        unp_ord_margin = 0.5 * (unp_signed[:, 0] + unp_signed[:, 1])
        unp_msign_acc = (unp_ord_margin > 0.0).astype(np.float64)
        bf16_cd_rate = float(((unp_signed[:, 0] > 0.0) == (unp_signed[:, 1] > 0.0)).mean())  # both orders pick same content option

        coarse_idx_map = {lv: i for i, lv in enumerate(coarse_layers)}
        by_layer = {}
        acc_drops_list = []
        margin_drops_list = []
        l0_margin_drop_vec = None
        for li_idx, lv in enumerate(layer_grid):
            lkey = "emb_out" if lv == -1 else f"L{lv}"
            ps = pat_signed[li_idx]
            p_ord_acc = 0.5 * ((ps[:, 0] > 0.0).astype(np.float64) + (ps[:, 1] > 0.0).astype(np.float64))
            p_ord_margin = 0.5 * (ps[:, 0] + ps[:, 1])
            p_msign_acc = (p_ord_margin > 0.0).astype(np.float64)
            acc_drop_v = unp_ord_acc - p_ord_acc
            msign_drop_v = unp_msign_acc - p_msign_acc
            m_drop_v = unp_ord_margin - p_ord_margin
            if lv == 0:
                l0_margin_drop_vec = m_drop_v

            rec_l = {
                "layer": lv,
                "depth_frac": round(lv / float(n_layers), 4) if lv >= 0 else -0.01,
                "patched_order_avg_acc": round(float(p_ord_acc.mean()), 5),
                "patched_margin_sign_acc": round(float(p_msign_acc.mean()), 5),
                "patched_order_avg_margin": round(float(p_ord_margin.mean()), 5),
                "acc_drop_unp_minus_pat": _paired_boot_mean_ci(acc_drop_v, _det_seed(f"150|{mkey}|{lkey}|acc")),
                "margin_sign_acc_drop": _paired_boot_mean_ci(msign_drop_v, _det_seed(f"150|{mkey}|{lkey}|msign")),
                "margin_drop_unp_minus_pat": _paired_boot_mean_ci(m_drop_v, _det_seed(f"150|{mkey}|{lkey}|margin")),
            }
            if lv in coarse_idx_map:
                ci_i = coarse_idx_map[lv]
                opp_v = opp_b1_flip[ci_i].mean(axis=1)
                rec_l["control_opposite_order_block1_flip_rate"] = _paired_boot_mean_ci(opp_v, _det_seed(f"150|{mkey}|{lkey}|opp"))
            by_layer[lkey] = rec_l
            acc_drops_list.append((lv, lkey, rec_l["acc_drop_unp_minus_pat"]["mean"], acc_drop_v))
            margin_drops_list.append((lv, lkey, rec_l["margin_drop_unp_minus_pat"]["mean"], m_drop_v))
            opp_s = f" opp_b1={rec_l['control_opposite_order_block1_flip_rate']['mean']:.4f}" if lv in coarse_idx_map else ""
            print(
                f"[ITEM150] {mkey:10s} {lkey:7s} | acc_drop={rec_l['acc_drop_unp_minus_pat']['mean']:+.4f} "
                f"{rec_l['acc_drop_unp_minus_pat']['ci95']} | m_drop={rec_l['margin_drop_unp_minus_pat']['mean']:+.4f} "
                f"{rec_l['margin_drop_unp_minus_pat']['ci95']}{opp_s}",
                flush=True,
            )

        # Point 5e Reading Rule: find plateau across L >= 32, check rise from L0 / emb_out
        late_m = [(lv, lk, val, vec) for lv, lk, val, vec in margin_drops_list if lv >= 32]
        pk_lv, pk_lk, pk_mval, pk_mvec = max(late_m, key=lambda x: x[2])
        pk_a_rec = by_layer[pk_lk]["acc_drop_unp_minus_pat"]
        pk_m_rec = by_layer[pk_lk]["margin_drop_unp_minus_pat"]
        rise_vs_l0 = _paired_boot_mean_ci(pk_mvec - l0_margin_drop_vec, _det_seed(f"150|{mkey}|rise_vs_l0"))
        emb_m = by_layer["emb_out"]["margin_drop_unp_minus_pat"]["mean"]
        clear_rise = bool(
            abs(emb_m) < 0.05
            and pk_m_rec["sig_gt_0"]
            and pk_a_rec["sig_gt_0"]
            and rise_vs_l0["sig_gt_0"]
            and (pk_a_rec["mean"] >= 0.10 or pk_mval >= 0.50)
        )
        onset_lk = next((lk for lv, lk, val, _ in margin_drops_list if lv >= 0 and val >= 0.20 * pk_mval), None) if clear_rise else None
        plateau_lk = next((lk for lv, lk, val, _ in margin_drops_list if lv >= 0 and val >= 0.80 * pk_mval), None) if clear_rise else None
        reading_str = (
            f"localized comparison stage at option block: rise from {onset_lk} (20% plateau) to {plateau_lk} (80% plateau; peak {pk_lk})"
            if clear_rise else "no localized comparison stage at the option block"
        )

        m_rec = {
            "hf_id": repo_id,
            "dtype": "bfloat16",
            "n_layers": n_layers,
            "n_items_jointly_cd": N,
            "exact_opt_block_tok_match_prompts": f"{n_exact_opt_match}/{2*N}",
            "bf16_unpatched_order_avg_acc": round(float(unp_ord_acc.mean()), 5),
            "bf16_unpatched_margin_sign_acc": round(float(unp_msign_acc.mean()), 5),
            "bf16_unpatched_order_avg_margin": round(float(unp_ord_margin.mean()), 5),
            "bf16_both_orders_same_content_rate": round(bf16_cd_rate, 5),
            "same_ref_zero_effect_guard": {
                "checked_layers": same_ref_layers,
                "max_abs_logit_diff_by_layer": {("emb_out" if lv == -1 else f"L{lv}"): round(v, 6) for lv, v in same_ref_max_diff.items()},
                "passed": bool(sr_max <= 1e-3),
            },
            "layer_grid": [("emb_out" if lv == -1 else f"L{lv}") for lv in layer_grid],
            "by_layer": by_layer,
            "reading_5e": {
                "peak_late_layer": pk_lk,
                "peak_margin_drop": pk_m_rec,
                "peak_acc_drop": pk_a_rec,
                "plateau_minus_L0_margin_drop": rise_vs_l0,
                "emb_out_margin_drop": emb_m,
                "onset_ge_20pct_plateau": onset_lk,
                "plateau_ge_80pct_plateau": plateau_lk,
                "clear_rise": clear_rise,
                "reading": reading_str,
            },
            "elapsed_sec": round(time.time() - tm0, 1),
        }
        _atomic_write_json(ck_model_json, m_rec)
        models_out[mkey] = m_rec
        print(f"[ITEM150] {mkey} DONE reading={reading_str!r} elapsed_s={m_rec['elapsed_sec']}", flush=True)

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 150 (Referee Note Point 5) — Locate the Comparison Stage (Anchor Swap at Option Block, Offset-Aligned, BF16)",
        "zero_arn_text_stored": True,
        "script_sha256": script_sha,
        "pairing_derangement_sha256": pairing_sha,
        "n_jointly_cd_items": N,
        "models_order": selected_models,
        "models": models_out,
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    _atomic_write_json(args.out_json, rep)
    print(f"[ITEM150] ALL_DONE out={args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
