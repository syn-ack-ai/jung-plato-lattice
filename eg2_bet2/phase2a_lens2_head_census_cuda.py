"""Bet 2 Phase 2a: 96-Head Causal Knockout Census for Toggleable Structural Lens 2.

STRICT ZERO-SEALED-TEST EVALUATION:
  Scores strictly on Mouse's disjoint synthetic Track 2 dev (track2_lens2_dev.jsonl: 400 cross-domain
  analogy triples + 200 cross-surface triples, SHA 78323dff111a) across {raw, band_1, band_8} x
  {768-d, mrl256} using Mouse's Strict OOS spectral axes (eg2_oos_spectral_axes_307.npz, 4c9cb1bb108a).

Purpose:
  1. Establish exact Base x {raw, band_1, band_8} baselines on t2_analogy & t2_cross_surface.
  2. Run exact single-head o_proj KO across ALL 96 heads (24L x 4H) to separate:
     - Surface-Distractor heads (KO IMPROVES t2_dev analogy/margin by suppressing lexical/entity bias,
       explicitly checking L23H0, L14H3, L08H0, L23H1)
     - Structural-Relation carrier heads (KO HURTS t2_dev structural schema matching)
  3. Test targeted multi-head distractor KOs to gauge pure KO headroom before Phase 2b Direct r=16 training.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from eg2_model_utils import (
    EG2_DEFAULT_LOCAL_DIR,
    EG2_OUT_DIM,
    EG2_REVISION,
    EG2_WT_SHA256,
    MRL_DIM,
    PROMPT_STS,
    assert_no_raw_text_or_path_leaks,
    build_length_sorted_batches,
    check_gpu_power_cap,
    clear_cuda_cache_and_assert_vram,
    enforce_tf32_off,
    load_eg2_text_fp32,
    save_json_atomic,
)
from phase0c_multiko_and_kfac_prep_cuda import (
    LENS1_CORE_10,
    PROTECTED_STAYOUT_10,
    _apply_head_scale_hooks,
)
from phase1a_pilot_and_select_cuda import (
    DEFAULT_SEED307_DIR,
    verify_and_load_jsonl,
)
from phase1a_sealed_mteb_grid_cuda import (
    SPECTRAL_MODES,
    load_verified_oos_axes,
    project_embeddings,
)

EXPECTED_TRACK2_SHAS: dict[str, str] = {
    "track2_lens2_analogy_train.jsonl": "bbe88d454325",
    "track2_lens2_cross_surface_train.jsonl": "5039c82f3109",
    "track2_lens2_dev.jsonl": "78323dff111a",
}


def build_t2_dev_cache(
    tokenizer: Any,
    t2_dev_rows: Sequence[dict[str, Any]],
    *,
    max_length: int = 256,
) -> dict[str, Any]:
    """Deduplicate and pre-tokenize Track 2 dev triples once for fast 96-head KO sweeps."""
    ana_rows = [r for r in t2_dev_rows if r["track"] == "track2_analogy"]
    xs_rows = [r for r in t2_dev_rows if r["track"] == "track2_cross_surface"]
    if len(ana_rows) == 0 or len(xs_rows) == 0:
        raise AssertionError(f"Expected non-empty Track 2 dev splits: ana={len(ana_rows)}, xs={len(xs_rows)}")

    all_raw: list[str] = []
    text_to_uid: dict[str, int] = {}

    def _reg(seq: Sequence[str]) -> np.ndarray:
        ids = np.empty(len(seq), dtype=np.int64)
        for i, s in enumerate(seq):
            uid = text_to_uid.get(s)
            if uid is None:
                uid = len(all_raw)
                text_to_uid[s] = uid
                all_raw.append(s)
            ids[i] = uid
        return ids

    idx = {
        "ana_anc": _reg([f"{PROMPT_STS}{r['anchor']}" for r in ana_rows]),
        "ana_pos": _reg([f"{PROMPT_STS}{r['far_pos']}" for r in ana_rows]),
        "ana_neg": _reg([f"{PROMPT_STS}{r['hard_surface_neg']}" for r in ana_rows]),
        "xs_a": _reg([f"{PROMPT_STS}{r['view_a']}" for r in xs_rows]),
        "xs_pos": _reg([f"{PROMPT_STS}{r['view_b_pos']}" for r in xs_rows]),
        "xs_neg": _reg([f"{PROMPT_STS}{r['hard_same_surface_neg']}" for r in xs_rows]),
    }

    enc_all = tokenizer(
        all_raw,
        add_special_tokens=True,
        padding=False,
        truncation=True,
        max_length=max_length,
        return_attention_mask=False,
    )["input_ids"]
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    lengths = [max(1, len(x)) for x in enc_all]
    batch_indices = build_length_sorted_batches(lengths, max_tokens_per_batch=16384, max_batch_size=128)
    cached_batches: list[tuple[list[int], torch.Tensor, torch.Tensor]] = []
    for b_idx in batch_indices:
        bs = len(b_idx)
        max_l = max(len(enc_all[i]) for i in b_idx)
        ids_t = torch.full((bs, max_l), pad_id, dtype=torch.long)
        msk_t = torch.zeros((bs, max_l), dtype=torch.long)
        for r_i, orig_i in enumerate(b_idx):
            seq = enc_all[orig_i]
            ids_t[r_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            msk_t[r_i, : len(seq)] = 1
        cached_batches.append((b_idx, ids_t, msk_t))

    return {
        "n_unique": len(all_raw),
        "n_ana": len(ana_rows),
        "n_xs": len(xs_rows),
        "idx": idx,
        "cached_batches": cached_batches,
    }


@torch.no_grad()
def encode_t2_cache(
    model: Any,
    cache: dict[str, Any],
    device: str | torch.device,
) -> np.ndarray:
    out = np.empty((cache["n_unique"], EG2_OUT_DIM), dtype=np.float32)
    for b_idx, ids_t, msk_t in cache["cached_batches"]:
        ids_d = ids_t.to(device, non_blocking=True)
        msk_d = msk_t.to(device, non_blocking=True)
        res = model(input_ids=ids_d, attention_mask=msk_d)
        h = res.last_hidden_state.to(torch.float32)
        mf = msk_d.to(torch.float32).unsqueeze(-1)
        emb = F.normalize((h * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1e-9), p=2, dim=-1)
        out[b_idx] = emb.cpu().numpy()
    return out


def score_t2_triples(ea: np.ndarray, ep: np.ndarray, en: np.ndarray) -> dict[str, float]:
    c_pos = np.sum(ea.astype(np.float64) * ep.astype(np.float64), axis=-1)
    c_neg = np.sum(ea.astype(np.float64) * en.astype(np.float64), axis=-1)
    margin = c_pos - c_neg
    # Tie-averaged strict accuracy (0.5 on exact tie)
    acc = np.where(margin > 0.0, 1.0, np.where(margin < 0.0, 0.0, 0.5))
    return {
        "pair_acc": float(np.mean(acc)),
        "mean_margin": float(np.mean(margin)),
        "mean_pos_cos": float(np.mean(c_pos)),
        "mean_neg_cos": float(np.mean(c_neg)),
    }


def score_t2_grid(
    E768: np.ndarray,
    cache: dict[str, Any],
    axes: dict[str, np.ndarray],
) -> dict[str, dict[str, Any]]:
    idx = cache["idx"]
    out: dict[str, dict[str, Any]] = {}
    for smode in SPECTRAL_MODES:
        out[smode] = {}
        for dkey, dim in [("d768", EG2_OUT_DIM), ("mrl256", MRL_DIM)]:
            E = project_embeddings(E768, axes, domain="sts", dim=dim, spectral_mode=smode)
            sc_ana = score_t2_triples(E[idx["ana_anc"]], E[idx["ana_pos"]], E[idx["ana_neg"]])
            sc_xs = score_t2_triples(E[idx["xs_a"]], E[idx["xs_pos"]], E[idx["xs_neg"]])
            out[smode][dkey] = {
                "analogy": sc_ana,
                "cross_surface": sc_xs,
                "macro_acc": 0.5 * (sc_ana["pair_acc"] + sc_xs["pair_acc"]),
                "macro_margin": 0.5 * (sc_ana["mean_margin"] + sc_xs["mean_margin"]),
            }
    return out


def run_self_test(model_dir: Path, seed307_dir: Path, device: str) -> dict[str, Any]:
    t0 = time.time()
    gpu_info = check_gpu_power_cap(300.0)
    axes, axes_sha = load_verified_oos_axes(seed307_dir)
    t2_rows, t2_sha = verify_and_load_jsonl(
        seed307_dir / "jsonl" / "track2_lens2_dev.jsonl",
        EXPECTED_TRACK2_SHAS["track2_lens2_dev.jsonl"],
    )
    model, tokenizer, _cfg, _meta = load_eg2_text_fp32(model_dir, device=device, verify_sha=True)
    mini_rows = [r for r in t2_rows if r["track"] == "track2_analogy"][:8] + [
        r for r in t2_rows if r["track"] == "track2_cross_surface"
    ][:8]
    cache = build_t2_dev_cache(tokenizer, mini_rows, max_length=256)
    e_base = encode_t2_cache(model, cache, device)
    hooks = _apply_head_scale_hooks(model, {"L23H0": 0.0})
    try:
        e_ko = encode_t2_cache(model, cache, device)
    finally:
        for hk in hooks:
            hk.remove()
    e_rev = encode_t2_cache(model, cache, device)
    ko_shift = float(np.max(np.abs(e_ko - e_base)))
    rev_diff = float(np.max(np.abs(e_rev - e_base)))
    if ko_shift <= 1e-4 or rev_diff != 0.0:
        raise AssertionError(f"KO self_test failed: ko_shift={ko_shift:.3e}, rev_diff={rev_diff:.3e}")
    sc = score_t2_grid(e_base, cache, axes)
    assert math.isfinite(sc["band_8"]["d768"]["macro_acc"])

    payload = {
        "mode": "self_test",
        "gpu_info": gpu_info,
        "t2_dev_sha_prefix": t2_sha[:12],
        "oos_axes_sha_prefix": axes_sha[:12],
        "parity": {
            "ko_l23h0_max_shift": ko_shift,
            "revert_diff": rev_diff,
            "mini_base_raw_768_macro": sc["raw"]["d768"]["macro_acc"],
            "mini_base_band8_768_macro": sc["band_8"]["d768"]["macro_acc"],
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    payload["leak_check"] = assert_no_raw_text_or_path_leaks(payload)
    del cache, e_base, e_ko, e_rev, model, tokenizer
    post_mb = clear_cuda_cache_and_assert_vram(32.0)
    payload["post_vram_mb"] = post_mb
    payload["self_test_passed"] = True
    return payload


def run_phase2a_census(
    model_dir: Path,
    seed307_dir: Path,
    out_json: Path,
    device: str,
) -> dict[str, Any]:
    t0 = time.time()
    gpu_info = check_gpu_power_cap(300.0)
    print(f"[Phase2a-Census] GPU verified: {gpu_info}", flush=True)
    axes, axes_sha = load_verified_oos_axes(seed307_dir)
    t2_rows, t2_sha = verify_and_load_jsonl(
        seed307_dir / "jsonl" / "track2_lens2_dev.jsonl",
        EXPECTED_TRACK2_SHAS["track2_lens2_dev.jsonl"],
    )
    model, tokenizer, _cfg, _meta = load_eg2_text_fp32(model_dir, device=device, verify_sha=True)
    cache = build_t2_dev_cache(tokenizer, t2_rows, max_length=256)
    print(
        f"[Phase2a-Census] Cached t2_dev: ana={cache['n_ana']}, xs={cache['n_xs']}, "
        f"unique_texts={cache['n_unique']}, batches={len(cache['cached_batches'])}",
        flush=True,
    )

    e_base = encode_t2_cache(model, cache, device)
    base_grid = score_t2_grid(e_base, cache, axes)
    for sm in SPECTRAL_MODES:
        b7, b2 = base_grid[sm]["d768"], base_grid[sm]["mrl256"]
        print(
            f"  [BASE | {sm:6s}] 768: ana={b7['analogy']['pair_acc']:.4f} (m={b7['analogy']['mean_margin']:+.4f}) "
            f"xs={b7['cross_surface']['pair_acc']:.4f} (m={b7['cross_surface']['mean_margin']:+.4f}) "
            f"macro={b7['macro_acc']:.4f} | 256: ana={b2['analogy']['pair_acc']:.4f} xs={b2['cross_surface']['pair_acc']:.4f} "
            f"macro={b2['macro_acc']:.4f}",
            flush=True,
        )

    # 96-head single-head KO census
    n_layers = int(len(model.language_model.layers))
    v64 = e_base.astype(np.float64)
    v64 = v64 / np.maximum(np.linalg.norm(v64, axis=-1, keepdims=True), 1e-12)
    per_head: dict[str, Any] = {}
    for li in range(n_layers):
        n_heads_li = int(model.config.text_config.per_layer_config[li].num_attention_heads)
        for hi in range(n_heads_li):
            hname = f"L{li:02d}H{hi}"
            hooks = _apply_head_scale_hooks(model, {hname: 0.0})
            try:
                e_ko = encode_t2_cache(model, cache, device)
            finally:
                for hk in hooks:
                    hk.remove()
            ko_grid = score_t2_grid(e_ko, cache, axes)
            # Compute deltas vs Base on raw & band_8 (both 768 & 256)
            rec: dict[str, Any] = {
                "in_lens1_core_10": hname in LENS1_CORE_10,
                "in_protected_stayout_10": hname in PROTECTED_STAYOUT_10,
            }
            for sm in ("raw", "band_1", "band_8"):
                for dk in ("d768", "mrl256"):
                    k7 = ko_grid[sm][dk]
                    b7 = base_grid[sm][dk]
                    rec[f"{sm}_{dk}_d_ana_acc"] = float(k7["analogy"]["pair_acc"] - b7["analogy"]["pair_acc"])
                    rec[f"{sm}_{dk}_d_ana_mgn"] = float(k7["analogy"]["mean_margin"] - b7["analogy"]["mean_margin"])
                    rec[f"{sm}_{dk}_d_xs_acc"] = float(k7["cross_surface"]["pair_acc"] - b7["cross_surface"]["pair_acc"])
                    rec[f"{sm}_{dk}_d_xs_mgn"] = float(k7["cross_surface"]["mean_margin"] - b7["cross_surface"]["mean_margin"])
                    rec[f"{sm}_{dk}_d_macro_acc"] = float(k7["macro_acc"] - b7["macro_acc"])
                    rec[f"{sm}_{dk}_d_macro_mgn"] = float(k7["macro_margin"] - b7["macro_margin"])
            # Exact fp64 unit-sphere cosine drift 0.5 * ||u - v||^2
            u64 = e_ko.astype(np.float64)
            u64 = u64 / np.maximum(np.linalg.norm(u64, axis=-1, keepdims=True), 1e-12)
            rec["mean_cos_drift_768"] = float(np.mean(0.5 * np.sum((u64 - v64) ** 2, axis=-1)))
            per_head[hname] = rec
        if (li + 1) % 6 == 0:
            print(f"[Phase2a-Census] Completed KO through layer {li:02d}/{n_layers - 1} ({time.time() - t0:.1f}s)", flush=True)
    assert len(per_head) == 96, f"Expected 96 heads, got {len(per_head)}"

    # Rank Surface-Distractor heads (KO lifts band_8 768d macro_margin / analogy margin) & Structural Carriers (KO hurts)
    ranked_distractors_b8 = sorted(
        per_head.keys(), key=lambda h: per_head[h]["band_8_d768_d_macro_mgn"], reverse=True
    )
    ranked_distractors_raw = sorted(
        per_head.keys(), key=lambda h: per_head[h]["raw_d768_d_macro_mgn"], reverse=True
    )
    ranked_carriers_b8 = sorted(
        per_head.keys(), key=lambda h: per_head[h]["band_8_d768_d_macro_mgn"]
    )
    ranked_leverage = sorted(
        per_head.keys(), key=lambda h: per_head[h]["mean_cos_drift_768"], reverse=True
    )

    print("[Phase2a-Census] Top-10 Surface-Distractor heads (KO IMPROVES band_8 768d macro_margin):", flush=True)
    for h in ranked_distractors_b8[:10]:
        r = per_head[h]
        print(
            f"  {h} (stayout={r['in_protected_stayout_10']}, l1={r['in_lens1_core_10']}): "
            f"raw_d_mgn={r['raw_d768_d_macro_mgn']:+.4f} raw_d_acc={r['raw_d768_d_macro_acc']:+.4f} | "
            f"b8_d_mgn={r['band_8_d768_d_macro_mgn']:+.4f} b8_d_acc={r['band_8_d768_d_macro_acc']:+.4f} | "
            f"b8_d_ana={r['band_8_d768_d_ana_acc']:+.4f} b8_d_xs={r['band_8_d768_d_xs_acc']:+.4f} | drift={r['mean_cos_drift_768']:.5f}",
            flush=True,
        )
    print("[Phase2a-Census] Top-10 Structural-Carrier heads (KO HURTS band_8 768d macro_margin):", flush=True)
    for h in ranked_carriers_b8[:10]:
        r = per_head[h]
        print(
            f"  {h} (stayout={r['in_protected_stayout_10']}, l1={r['in_lens1_core_10']}): "
            f"raw_d_mgn={r['raw_d768_d_macro_mgn']:+.4f} | b8_d_mgn={r['band_8_d768_d_macro_mgn']:+.4f} "
            f"b8_d_acc={r['band_8_d768_d_macro_acc']:+.4f} | drift={r['mean_cos_drift_768']:.5f}",
            flush=True,
        )

    # Targeted multi-head KO stacking probes
    top4_dist_b8 = ranked_distractors_b8[:4]
    top6_dist_b8 = ranked_distractors_b8[:6]
    multi_ko_specs = {
        "KO_L23H0": ["L23H0"],
        "KO_L23H0_L23H1": ["L23H0", "L23H1"],
        "KO_L23H0_L14H3_L08H0": ["L23H0", "L14H3", "L08H0"],
        "KO_TOP4_DIST_B8": top4_dist_b8,
        "KO_TOP6_DIST_B8": top6_dist_b8,
    }
    multi_ko_results: dict[str, Any] = {}
    for mname, hlist in multi_ko_specs.items():
        hooks = _apply_head_scale_hooks(model, {h: 0.0 for h in hlist})
        try:
            e_m = encode_t2_cache(model, cache, device)
        finally:
            for hk in hooks:
                hk.remove()
        mg = score_t2_grid(e_m, cache, axes)
        multi_ko_results[mname] = {"heads": hlist, "grid": mg}
        print(
            f"  [MULTI {mname:22s}] raw768={mg['raw']['d768']['macro_acc']:.4f} (m={mg['raw']['d768']['macro_margin']:+.4f}) | "
            f"b8_768={mg['band_8']['d768']['macro_acc']:.4f} (ana={mg['band_8']['d768']['analogy']['pair_acc']:.4f}, "
            f"xs={mg['band_8']['d768']['cross_surface']['pair_acc']:.4f}, m={mg['band_8']['d768']['macro_margin']:+.4f})",
            flush=True,
        )

    del cache, e_base, model, tokenizer
    post_mb = clear_cuda_cache_and_assert_vram(32.0)

    report = {
        "experiment": "bet2_eg2_phase2a_lens2_head_census",
        "zero_text_stored": True,
        "sealed_test_touched": False,
        "gpu_info": gpu_info,
        "post_vram_mb": post_mb,
        "elapsed_total_sec": round(time.time() - t0, 2),
        "verified_inputs": {
            "weights_sha256": EG2_WT_SHA256,
            "model_revision": EG2_REVISION,
            "t2_dev_sha256": t2_sha,
            "oos_axes_sha256": axes_sha,
        },
        "base_t2_dev_grid": base_grid,
        "ranked_distractors_band8_768": ranked_distractors_b8[:20],
        "ranked_distractors_raw_768": ranked_distractors_raw[:20],
        "ranked_carriers_band8_768": ranked_carriers_b8[:20],
        "ranked_leverage_768": ranked_leverage[:20],
        "per_head_ko_96": per_head,
        "multi_head_ko_stacking": multi_ko_results,
    }
    save_json_atomic(out_json, report)
    print(f"[Phase2a-Census] Saved {out_json.name} (post_vram={post_mb:.2f} MB, elapsed={report['elapsed_total_sec']}s)", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Bet 2 Phase 2a: 96-Head KO Census for Toggleable Lens 2")
    parser.add_argument("--mode", choices=("self_test", "run"), required=True)
    parser.add_argument("--model_dir", type=Path, default=EG2_DEFAULT_LOCAL_DIR)
    parser.add_argument("--seed307_dir", type=Path, default=DEFAULT_SEED307_DIR)
    parser.add_argument(
        "--out_json",
        type=Path,
        default=Path("reports/bet2_eg2_phase2a_lens2_head_census.json"),
    )
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    enforce_tf32_off()
    if args.mode == "self_test":
        res = run_self_test(args.model_dir, args.seed307_dir, args.device)
        print("SELF_TEST_PASSED:", res["self_test_passed"])
        print("PARITY:", res["parity"])
        print("POST_VRAM_MB:", res["post_vram_mb"], "ELAPSED_SEC:", res["elapsed_sec"])
        return

    run_phase2a_census(args.model_dir, args.seed307_dir, args.out_json, args.device)


if __name__ == "__main__":
    main()
