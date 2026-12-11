"""Bet 2 Phase 2b: Toggleable Anti-Surface Structural Lens 2 (Direct Low-Rank r=16 + Live Anchor Replay).

STRICT ZERO-SEALED-TEST EVALUATION:
  Trains strictly on Mouse's audited Track 2 streams:
    - track2_lens2_analogy_train.jsonl (6,000 cross-domain analogy triples, SHA bbe88d454325)
    - track2_lens2_cross_surface_train.jsonl (4,000 cross-surface triples, SHA 5039c82f3109)
  Evaluates & selects strictly on:
    - track2_lens2_dev.jsonl (600 items: 400 analogy + 200 cross-surface, SHA 78323dff111a)
    - 640 strictly disjoint neutral anchor holdouts (128x3 + 256 Mouse replay)
    - 200 train-only SciFact triples (report-only topical-vs-structural trade-off)
  Zero contact with sealed StoryAnalogy, IsoBench, ARN, NevIR test, PAWS test, SciFact test, or HF MTEB!

Architecture (Toggleable Lens 2, separate from Always-On Lens 1):
  - Targets LENS2_STRUCT_10 derived causally from Phase 2a 96-head census (a9e8f06):
      6 top surface-entity distractors: L23H0 (#1), L23H3 (#2), L12H3 (#3), L10H0 (#4), L21H3 (#5), L12H0 (#6)
      + 4 mid/late structural amplifiers/routers: L12H2 (#1 carrier), L11H2 (#3 carrier), L15H1, L23H2
  - Keeps embedding_projection & LENS2_FROZEN_STAYOUT_9 (L00H0-3, L04H0, L05H1/H3, L08H0 [#2 carrier!], L14H3) 100% frozen!
  - Uses DirectLowRankQRowAdapter (r=16, B=0, unit-row-norm orthonormal A, lr=1.5e-3, 25-step warmup,
    lambda_frob=1e-4) + exact live 10-head dual-dim neutral anchor cosine-drift replay (16 disjoint fit texts/step)
    sweeping lambda_anc in {1.0, 3.0, 10.0, 30.0} to find the highest-generalization, non-collapsed structural lens!
  - Exports compact ~557 KB folded r=16 .pt adapter compatible with Mouse's & Stage 2's (U, S, Vh) loader.
"""

from __future__ import annotations

import argparse
import io
import math
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from eg2_model_utils import (
    EG2_DEFAULT_LOCAL_DIR,
    EG2_DEFAULT_PARQUET_DIR,
    EG2_OUT_DIM,
    EG2_REVISION,
    EG2_WT_SHA256,
    MRL_DIM,
    PROMPT_FACT_QUERY,
    PROMPT_DOCUMENT_NONE,
    PROMPT_SEARCH_QUERY,
    PROMPT_STS,
    assert_no_raw_text_or_path_leaks,
    check_gpu_power_cap,
    clear_cuda_cache_and_assert_vram,
    encode_texts_fp32,
    enforce_tf32_off,
    load_eg2_text_fp32,
    save_json_atomic,
    sha256_file,
    truncate_mrl_l2,
)
from phase0_before_mteb_and_wov_census_cuda import (
    build_disjoint_census_slices,
    score_scifact_triples,
)
from phase0c_multiko_and_kfac_prep_cuda import (
    DEFAULT_DOLLY_PARQUET,
    SEED_KFAC,
    build_neutral_kfac_pools,
    parse_head,
)
from phase1a_pilot_and_select_cuda import (
    ANCHOR_REPLAY_MAX_LEN,
    ANCHOR_REPLAY_PER_POOL,
    DEFAULT_ADAPTER_DIR,
    DEFAULT_LAMBDA_FROB_REPLAY,
    DEFAULT_LR_REPLAY,
    DEFAULT_SEED307_DIR,
    DEFAULT_WARMUP_REPLAY,
    EXPECTED_SEED307_SHAS,
    SEED_PILOT,
    DirectLowRankQRowAdapter,
    apply_deltas_temporarily,
    build_live_anchor_replay_bank,
    build_mouse_replay_kfac_pool,
    copy_checkpoint_nonclobber,
    forward_pool_dualdim,
    revert_deltas,
    verify_and_load_jsonl,
)
from phase1a_sealed_mteb_grid_cuda import (
    load_verified_oos_axes,
)
from phase2a_lens2_head_census_cuda import (
    EXPECTED_TRACK2_SHAS,
    build_t2_dev_cache,
    encode_t2_cache,
    score_t2_grid,
)

# Frozen core stay-out heads in Lens 2 (same as PROTECTED_STAYOUT_10 EXCEPT L23H0 is unlocked for Lens 2!)
LENS2_FROZEN_STAYOUT_9: tuple[str, ...] = (
    "L00H0", "L00H1", "L00H2", "L00H3",
    "L04H0", "L05H1", "L05H3",
    "L08H0", "L14H3",
)

# Causal 10-head Toggleable Lens 2 roster from Phase 2a 96-head census (a9e8f06):
#   6 surface distractors (L23H0, L23H3, L12H3, L10H0, L21H3, L12H0) + 4 structural routers/carriers (L12H2, L11H2, L15H1, L23H2)
LENS2_STRUCT_10: tuple[str, ...] = (
    "L10H0", "L11H2", "L12H0", "L12H2", "L12H3",
    "L15H1", "L21H3", "L23H0", "L23H2", "L23H3",
)

LAMBDA_ANC_GRID_LENS2: tuple[float, ...] = (1.0, 3.0, 10.0, 30.0)


def assert_lens2_rosters_disjoint() -> None:
    overlap = set(LENS2_STRUCT_10).intersection(set(LENS2_FROZEN_STAYOUT_9))
    if overlap:
        raise AssertionError(f"LENS2_STRUCT_10 overlaps LENS2_FROZEN_STAYOUT_9: {sorted(overlap)}")
    if "L23H0" not in LENS2_STRUCT_10:
        raise AssertionError("L23H0 must be included in LENS2_STRUCT_10!")


def triplet_margin_ce_loss(
    ea: torch.Tensor,
    ep: torch.Tensor,
    en: torch.Tensor,
    tau: float = 0.05,
) -> torch.Tensor:
    """Pure within-triple InfoNCE/log-sigmoid loss: push cos(a, pos) above cos(a, hard_surface_neg)."""
    c_pos = (ea * ep).sum(dim=-1)
    c_neg = (ea * en).sum(dim=-1)
    return F.softplus((c_neg - c_pos) / tau).mean()


def train_single_lens2_run(
    model: Any,
    tokenizer: Any,
    ana_rows: Sequence[dict[str, Any]],
    xs_rows: Sequence[dict[str, Any]],
    anchor_bank: dict[str, dict[str, Any]],
    target_heads: Sequence[str],
    *,
    lambda_anc: float,
    lambda_frob: float = DEFAULT_LAMBDA_FROB_REPLAY,
    rank: int = 16,
    steps: int = 400,
    lr: float = DEFAULT_LR_REPLAY,
    warmup_steps: int = DEFAULT_WARMUP_REPLAY,
    batch_triples_each: int = 8,
    anchor_per_pool: int = ANCHOR_REPLAY_PER_POOL,
    anchor_max_length: int = ANCHOR_REPLAY_MAX_LEN,
    tau: float = 0.05,
    max_length: int = 192,
    seed: int = SEED_PILOT,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """Train Direct Low-Rank r=16 Toggleable Lens 2 with live multi-head neutral anchor replay."""
    if lambda_anc < 0.0:
        raise ValueError(f"lambda_anc must be >= 0.0, got {lambda_anc}")
    if lambda_anc > 0.0:
        if not anchor_bank:
            raise ValueError("lambda_anc > 0 requires a non-empty anchor_bank!")
        for pn_chk, pi_chk in anchor_bank.items():
            if int(pi_chk["n"]) < int(anchor_per_pool):
                raise ValueError(f"Anchor bank {pn_chk} has n={pi_chk['n']} < {anchor_per_pool}")
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    anc_rng = np.random.default_rng(seed + 7919)

    model.requires_grad_(False)
    model.eval()
    adapter = DirectLowRankQRowAdapter(
        model, target_heads, device=device, rank=rank, init_row_norm=1.0, seed=seed
    )
    adapter.attach(model)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0)

    n_ana, n_xs = len(ana_rows), len(xs_rows)
    ana_order = rng.permutation(n_ana)
    xs_order = rng.permutation(n_xs)
    ana_ptr, xs_ptr = 0, 0

    anc_pool_names = sorted(anchor_bank.keys()) if lambda_anc > 0.0 else []
    anc_orders = {pn: anc_rng.permutation(int(anchor_bank[pn]["n"])) for pn in anc_pool_names}
    anc_ptrs = {pn: 0 for pn in anc_pool_names}

    def _lr_at(step_i: int) -> float:
        if step_i < warmup_steps:
            return lr * float(step_i + 1) / float(max(1, warmup_steps))
        prog = float(step_i - warmup_steps) / float(max(1, steps - warmup_steps))
        return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    trace_log: list[dict[str, float]] = []
    step0_loss_anc = 0.0
    last_loss_anc = 0.0
    try:
        for step_i in range(steps):
            cur_lr = _lr_at(step_i)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            if ana_ptr + batch_triples_each > n_ana:
                ana_order = rng.permutation(n_ana)
                ana_ptr = 0
            if xs_ptr + batch_triples_each > n_xs:
                xs_order = rng.permutation(n_xs)
                xs_ptr = 0
            b_ana = [ana_rows[i] for i in ana_order[ana_ptr : ana_ptr + batch_triples_each]]
            b_xs = [xs_rows[i] for i in xs_order[xs_ptr : xs_ptr + batch_triples_each]]
            ana_ptr += batch_triples_each
            xs_ptr += batch_triples_each

            # Prompt-diverse symmetric formatting (75% STS matching ARN/StoryAnalogy/IsoBench, 25% SearchQuery)
            ana_a, ana_p, ana_n = [], [], []
            for j, r in enumerate(b_ana):
                pref = PROMPT_STS if ((step_i * batch_triples_each + j) % 4) < 3 else PROMPT_SEARCH_QUERY
                ana_a.append(f"{pref}{r['anchor']}")
                ana_p.append(f"{pref}{r['far_pos']}")
                ana_n.append(f"{pref}{r['hard_surface_neg']}")

            xs_a, xs_p, xs_n = [], [], []
            for j, r in enumerate(b_xs):
                pref = PROMPT_STS if ((step_i * batch_triples_each + j) % 4) < 3 else PROMPT_SEARCH_QUERY
                xs_a.append(f"{pref}{r['view_a']}")
                xs_p.append(f"{pref}{r['view_b_pos']}")
                xs_n.append(f"{pref}{r['hard_same_surface_neg']}")

            all_batch = ana_a + ana_p + ana_n + xs_a + xs_p + xs_n
            inp = tokenizer(
                all_batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)

            opt.zero_grad(set_to_none=True)
            e768, e256 = forward_pool_dualdim(model, inp["input_ids"], inp["attention_mask"])
            bn = batch_triples_each
            loss_ana_768 = triplet_margin_ce_loss(e768[0:bn], e768[bn:2*bn], e768[2*bn:3*bn], tau=tau)
            loss_xs_768 = triplet_margin_ce_loss(e768[3*bn:4*bn], e768[4*bn:5*bn], e768[5*bn:6*bn], tau=tau)
            loss_ana_256 = triplet_margin_ce_loss(e256[0:bn], e256[bn:2*bn], e256[2*bn:3*bn], tau=tau)
            loss_xs_256 = triplet_margin_ce_loss(e256[3*bn:4*bn], e256[4*bn:5*bn], e256[5*bn:6*bn], tau=tau)
            loss_task = 0.25 * (loss_ana_768 + loss_xs_768 + loss_ana_256 + loss_xs_256)

            dmap = adapter.delta_map()
            pen_frob = torch.stack([(dW * dW).sum() for dW in dmap.values()]).sum()
            loss_total = loss_task
            if lambda_frob > 0.0:
                loss_total = loss_total + lambda_frob * pen_frob

            loss_anc_val = 0.0
            if lambda_anc > 0.0:
                anc_texts_b: list[str] = []
                anc_b7_list: list[torch.Tensor] = []
                anc_b2_list: list[torch.Tensor] = []
                for pn in anc_pool_names:
                    pinfo = anchor_bank[pn]
                    if anc_ptrs[pn] + anchor_per_pool > int(pinfo["n"]):
                        anc_orders[pn] = anc_rng.permutation(int(pinfo["n"]))
                        anc_ptrs[pn] = 0
                    idx_p = anc_orders[pn][anc_ptrs[pn] : anc_ptrs[pn] + anchor_per_pool]
                    anc_ptrs[pn] += anchor_per_pool
                    for ii in idx_p:
                        anc_texts_b.append(pinfo["texts"][int(ii)])
                    idx_t = torch.as_tensor(idx_p, dtype=torch.long)
                    anc_b7_list.append(pinfo["base_e768"][idx_t])
                    anc_b2_list.append(pinfo["base_e256"][idx_t])
                anc_inp = tokenizer(
                    anc_texts_b,
                    padding=True,
                    truncation=True,
                    max_length=anchor_max_length,
                    return_tensors="pt",
                ).to(device)
                b_e7 = torch.cat(anc_b7_list, dim=0).to(device=device, dtype=torch.float32)
                b_e2 = torch.cat(anc_b2_list, dim=0).to(device=device, dtype=torch.float32)
                e7_anc, e2_anc = forward_pool_dualdim(model, anc_inp["input_ids"], anc_inp["attention_mask"])
                d7_anc = 0.5 * ((e7_anc - b_e7) ** 2).sum(dim=-1).mean()
                d2_anc = 0.5 * ((e2_anc - b_e2) ** 2).sum(dim=-1).mean()
                loss_anc = 0.5 * (d7_anc + d2_anc)
                loss_total = loss_total + lambda_anc * loss_anc
                loss_anc_val = float(loss_anc.detach().item())
                if step_i == 0:
                    step0_loss_anc = loss_anc_val
                last_loss_anc = loss_anc_val

            loss_total.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0).item())
            opt.step()

            if step_i in (0, 49, 199, steps - 1):
                trace_log.append(
                    {
                        "step": float(step_i + 1),
                        "lr": cur_lr,
                        "loss_task": float(loss_task.detach().item()),
                        "loss_ana_768": float(loss_ana_768.detach().item()),
                        "loss_xs_768": float(loss_xs_768.detach().item()),
                        "loss_ana_256": float(loss_ana_256.detach().item()),
                        "loss_xs_256": float(loss_xs_256.detach().item()),
                        "pen_frob": float(pen_frob.detach().item()),
                        "lam_x_frob": float((lambda_frob * pen_frob).detach().item()),
                        "loss_anc": loss_anc_val,
                        "lam_anc_x_loss": float(lambda_anc * loss_anc_val),
                        "gnorm_raw": gnorm,
                    }
                )
    finally:
        adapter.detach()

    full_map, svd_map, head_stats = adapter.export_full_and_svd_r16(rank=rank)
    lm = model.language_model
    rel_frobs_r16: list[float] = []
    for hname in target_heads:
        li, hi = parse_head(hname)
        sa = lm.layers[li].self_attn
        dh = int(sa.head_dim)
        base_f = float(
            torch.linalg.norm(sa.q_proj.weight[hi * dh : (hi + 1) * dh].detach().to(torch.float64)).item()
        )
        rel_f = float(head_stats[hname]["frob_r16"]) / max(base_f, 1e-12)
        head_stats[hname]["base_frob"] = base_f
        head_stats[hname]["rel_frob_r16"] = rel_f
        rel_frobs_r16.append(rel_f)
    head_frobs_r16 = [float(v["frob_r16"]) for v in head_stats.values()]
    max_svd_recon_err = float(max(float(v["svd_recon_max_err"]) for v in head_stats.values()))
    if max_svd_recon_err >= 1e-4:
        raise AssertionError(f"Lens 2 direct r={rank} SVD recon err too high: {max_svd_recon_err:.3e}")

    del adapter, opt
    torch.cuda.empty_cache()

    return {
        "param_mode": "lens2_direct_r16_replay",
        "rank": int(rank),
        "lambda_frob": float(lambda_frob),
        "lambda_anc": float(lambda_anc),
        "mu_kfac": 0.0,
        "lr": float(lr),
        "warmup_steps": int(warmup_steps),
        "steps": int(steps),
        "seed": int(seed),
        "target_heads": list(target_heads),
        "elapsed_sec": round(time.time() - t0, 2),
        "step0_loss_anc": step0_loss_anc,
        "final_loss_anc": last_loss_anc,
        "max_head_frob": float(max(head_frobs_r16)),
        "mean_head_frob": float(np.mean(head_frobs_r16)),
        "max_rel_head_frob": float(max(rel_frobs_r16)),
        "mean_rel_head_frob": float(np.mean(rel_frobs_r16)),
        "total_frob": float(math.sqrt(sum(x * x for x in head_frobs_r16))),
        "max_svd_recon_err": max_svd_recon_err,
        "trace": trace_log,
        "head_stats": head_stats,
        "full_map": full_map,
        "svd_map": svd_map,
    }


@torch.no_grad()
def evaluate_lens2_bundle(
    model: Any,
    tokenizer: Any,
    t2_cache: dict[str, Any],
    axes: dict[str, np.ndarray],
    anchor_texts: Sequence[str],
    anchor_slices: dict[str, tuple[int, int]],
    base_anc_u64_768: np.ndarray,
    base_anc_u64_256: np.ndarray,
    sf_texts: Sequence[str],
    n_sf: int,
    device: str | torch.device,
) -> dict[str, Any]:
    e_t2 = encode_t2_cache(model, t2_cache, device)
    t2_grid = score_t2_grid(e_t2, t2_cache, axes)

    e_an_768 = encode_texts_fp32(model, tokenizer, anchor_texts, device=device, max_length=512)
    e_sf_768 = encode_texts_fp32(model, tokenizer, sf_texts, device=device, max_length=512)

    anc_out: dict[str, Any] = {}
    sf_out: dict[str, Any] = {}
    cone_out: dict[str, Any] = {}
    for dkey, dim, v64 in [
        ("d768", EG2_OUT_DIM, base_anc_u64_768),
        ("mrl256", MRL_DIM, base_anc_u64_256),
    ]:
        e_an = e_an_768 if dim == EG2_OUT_DIM else truncate_mrl_l2(e_an_768, dim)
        e_sf = e_sf_768 if dim == EG2_OUT_DIM else truncate_mrl_l2(e_sf_768, dim)
        u64 = e_an.astype(np.float64)
        u64 = u64 / np.maximum(np.linalg.norm(u64, axis=-1, keepdims=True), 1e-12)
        drifts = 0.5 * np.sum((u64 - v64) ** 2, axis=-1)
        by_pool = {pn: float(np.mean(drifts[st:ed])) for pn, (st, ed) in anchor_slices.items()}
        anc_out[dkey] = {
            "anchor_drift_macro_4pool": float(np.mean(list(by_pool.values()))),
            "anchor_drift_by_pool": by_pool,
        }
        sf_out[dkey] = score_scifact_triples(e_sf[:n_sf], e_sf[n_sf : 2 * n_sf], e_sf[2 * n_sf :])
        # Cone audit on t2_dev embeddings vs frozen OOS V_sts_band1
        et2_d = e_t2 if dim == EG2_OUT_DIM else truncate_mrl_l2(e_t2, dim)
        mu_vec = np.mean(et2_d.astype(np.float64), axis=0)
        mu_norm = float(np.linalg.norm(mu_vec))
        v1 = axes[f"V_sts_{dim}_band1"][0]
        abs_cos = float(abs(np.dot(mu_vec / max(mu_norm, 1e-12), v1 / max(float(np.linalg.norm(v1)), 1e-12))))
        cone_out[dkey] = {"t2_cone_norm": mu_norm, "abs_cos_mu_t2_vs_oos_sts_band1": abs_cos}

    return {"t2_dev_grid": t2_grid, "neutral_anchors": anc_out, "scifact_train_dev": sf_out, "cone_audit": cone_out}


def save_lens2_r16_checkpoint(
    out_path: Path,
    run_res: dict[str, Any],
    eval_r16: dict[str, Any],
    tag: str,
) -> str:
    """Save Toggleable Lens 2 r=16 adapter in exact (U, S, Vh) schema compatible with Mouse & Stage 2 loaders."""
    # Reuse save_r16_adapter_checkpoint's exact BytesIO schema, then annotate lens_type="lens2_toggleable"
    # and protected_stayout_9 (leaving L23H0 explicitly in target_heads!).
    out_path.parent.mkdir(parents=True, exist_ok=True)
    factors = {
        h: {
            "U": run_res["svd_map"][h]["U"].cpu(),
            "S": run_res["svd_map"][h]["S"].cpu(),
            "Vh": run_res["svd_map"][h]["Vh"].cpu(),
        }
        for h in run_res["target_heads"]
    }
    n_eff_params = sum(int(f["U"].numel() + f["S"].numel() + f["Vh"].numel()) for f in factors.values())
    payload = {
        "schema_version": "bet2_eg2_lens2_r16_adapter_v1",
        "lens_type": "lens2_toggleable_structural",
        "tag": tag,
        "param_mode": str(run_res["param_mode"]),
        "lambda_frob": float(run_res["lambda_frob"]),
        "lambda_anc": float(run_res["lambda_anc"]),
        "lr": float(run_res["lr"]),
        "model_id": "google/embeddinggemma-2",
        "model_revision": EG2_REVISION,
        "weights_sha256": EG2_WT_SHA256,
        "rank": int(run_res["rank"]),
        "n_effective_params": n_eff_params,
        "embedding_projection_frozen": True,
        "protected_stayout_9": list(LENS2_FROZEN_STAYOUT_9),
        "target_heads": list(run_res["target_heads"]),
        "steps": int(run_res["steps"]),
        "seed": int(run_res["seed"]),
        "max_head_frob": float(run_res["max_head_frob"]),
        "max_rel_head_frob": float(run_res["max_rel_head_frob"]),
        "total_frob": float(run_res["total_frob"]),
        "head_stats": run_res["head_stats"],
        "stage2_lens2_dev_eval": eval_r16,
        "factors_r16": factors,
    }
    buf = io.BytesIO()
    torch.save(payload, buf)
    tmp = out_path.with_suffix(".pt.tmp")
    tmp.write_bytes(buf.getvalue())
    tmp.replace(out_path)
    return sha256_file(out_path)


def run_self_test(model_dir: Path, seed307_dir: Path, device: str) -> dict[str, Any]:
    t0 = time.time()
    assert_lens2_rosters_disjoint()
    gpu_info = check_gpu_power_cap(300.0)
    jdir = seed307_dir / "jsonl"
    ana_rows, _ = verify_and_load_jsonl(jdir / "track2_lens2_analogy_train.jsonl", EXPECTED_TRACK2_SHAS["track2_lens2_analogy_train.jsonl"])
    xs_rows, _ = verify_and_load_jsonl(jdir / "track2_lens2_cross_surface_train.jsonl", EXPECTED_TRACK2_SHAS["track2_lens2_cross_surface_train.jsonl"])
    rep_rows, _ = verify_and_load_jsonl(jdir / "kfac_stayout_anchor_replay.jsonl", EXPECTED_SEED307_SHAS["kfac_stayout_anchor_replay.jsonl"])

    model, tokenizer, _cfg, _meta = load_eg2_text_fp32(model_dir, device=device, verify_sha=True)
    rep_pool = build_mouse_replay_kfac_pool(rep_rows, n_fit=32, n_holdout=16, seed=SEED_KFAC + 307)
    mini_e7 = encode_texts_fp32(model, tokenizer, rep_pool["fit_texts"][:32], device=device, max_length=ANCHOR_REPLAY_MAX_LEN)
    mini_e2 = truncate_mrl_l2(mini_e7, MRL_DIM)
    mini_bank = {
        "mini_a": {"texts": rep_pool["fit_texts"][:16], "base_e768": torch.from_numpy(mini_e7[:16].copy()), "base_e256": torch.from_numpy(mini_e2[:16].copy()), "n": 16},
        "mini_b": {"texts": rep_pool["fit_texts"][16:32], "base_e768": torch.from_numpy(mini_e7[16:32].copy()), "base_e256": torch.from_numpy(mini_e2[16:32].copy()), "n": 16},
    }

    emb_proj_before = model.language_model.embedding_projection.weight.detach().clone()
    l08_dh = int(model.language_model.layers[8].self_attn.head_dim)
    l08h0_before = model.language_model.layers[8].self_attn.q_proj.weight[:l08_dh].detach().clone()

    mini = train_single_lens2_run(
        model, tokenizer, ana_rows[:32], xs_rows[:32], mini_bank, LENS2_STRUCT_10,
        lambda_anc=10.0, steps=3, warmup_steps=1, batch_triples_each=4, anchor_per_pool=4,
        max_length=128, seed=SEED_PILOT, device=device,
    )
    emb_diff = float((model.language_model.embedding_projection.weight - emb_proj_before).abs().max().item())
    l08h0_diff = float((model.language_model.layers[8].self_attn.q_proj.weight[:l08_dh] - l08h0_before).abs().max().item())
    if emb_diff != 0.0 or l08h0_diff != 0.0:
        raise AssertionError(f"Frozen Lens 2 stay-out mutated: emb={emb_diff}, l08h0={l08h0_diff}")
    if mini["step0_loss_anc"] >= 1e-8 or mini["final_loss_anc"] <= 1e-10:
        raise AssertionError(f"Lens 2 live anchor drift check failed: step0={mini['step0_loss_anc']}, final={mini['final_loss_anc']}")
    if mini["head_stats"]["L23H0"]["frob_r16"] <= 1e-6 or mini["max_svd_recon_err"] >= 1e-5:
        raise AssertionError(f"Lens 2 L23H0 update check failed: {mini['head_stats']['L23H0']}")

    # Checkpoint round-trip + byte-identical copy test
    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "arch.pt"
        p2 = Path(td) / "win.pt"
        s1 = save_lens2_r16_checkpoint(p1, mini, {}, tag="lens2_test")
        s2 = copy_checkpoint_nonclobber(p1, p2)
        assert s1 == s2
        ck = torch.load(p2, map_location="cpu", weights_only=True)
        assert ck["weights_sha256"] == EG2_WT_SHA256 and list(ck["target_heads"]) == list(LENS2_STRUCT_10)
        recon_err = max(
            float((((ck["factors_r16"][h]["U"] * ck["factors_r16"][h]["S"].unsqueeze(0)) @ ck["factors_r16"][h]["Vh"]) - mini["full_map"][h]).abs().max().item())
            for h in LENS2_STRUCT_10
        )
        assert recon_err < 1e-5

    payload = {
        "mode": "self_test",
        "gpu_info": gpu_info,
        "parity": {
            "emb_proj_frozen_diff": emb_diff,
            "l08h0_frozen_diff": l08h0_diff,
            "step0_loss_anc": mini["step0_loss_anc"],
            "final_loss_anc": mini["final_loss_anc"],
            "l23h0_frob_r16": mini["head_stats"]["L23H0"]["frob_r16"],
            "max_rel_head_frob": mini["max_rel_head_frob"],
            "ckpt_roundtrip_err": recon_err,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    payload["leak_check"] = assert_no_raw_text_or_path_leaks(payload)
    del mini, mini_bank, emb_proj_before, l08h0_before, model, tokenizer
    post_mb = clear_cuda_cache_and_assert_vram(32.0)
    payload["post_vram_mb"] = post_mb
    payload["self_test_passed"] = True
    return payload


def run_phase2b_lens2_pilot(
    model_dir: Path,
    parquet_dir: Path,
    dolly_parquet: Path,
    seed307_dir: Path,
    adapter_dir: Path,
    out_json: Path,
    device: str,
    steps: int = 400,
) -> dict[str, Any]:
    t0 = time.time()
    assert_lens2_rosters_disjoint()
    gpu_info = check_gpu_power_cap(300.0)
    print(f"[Phase2b-Lens2] GPU verified: {gpu_info}", flush=True)
    axes, axes_sha = load_verified_oos_axes(seed307_dir)

    jdir = seed307_dir / "jsonl"
    ana_rows, ana_sha = verify_and_load_jsonl(jdir / "track2_lens2_analogy_train.jsonl", EXPECTED_TRACK2_SHAS["track2_lens2_analogy_train.jsonl"])
    xs_rows, xs_sha = verify_and_load_jsonl(jdir / "track2_lens2_cross_surface_train.jsonl", EXPECTED_TRACK2_SHAS["track2_lens2_cross_surface_train.jsonl"])
    dev_rows, dev_sha = verify_and_load_jsonl(jdir / "track2_lens2_dev.jsonl", EXPECTED_TRACK2_SHAS["track2_lens2_dev.jsonl"])
    rep_rows, rep_sha = verify_and_load_jsonl(jdir / "kfac_stayout_anchor_replay.jsonl", EXPECTED_SEED307_SHAS["kfac_stayout_anchor_replay.jsonl"])

    model, tokenizer, _cfg, _meta = load_eg2_text_fp32(model_dir, device=device, verify_sha=True)

    # Build Track 2 dev cache + 640 neutral anchor holdouts + 200 train-only SciFact triples + 4,608 disjoint fit anchor bank
    t2_cache = build_t2_dev_cache(tokenizer, dev_rows, max_length=256)
    pools3 = build_neutral_kfac_pools(
        dolly_parquet, parquet_dir,
        n_dolly=1024, n_scifact_train=512, n_stsb_train=1024, n_val_holdout_per_pool=128, seed=SEED_KFAC,
    )
    replay_pool = build_mouse_replay_kfac_pool(rep_rows, n_fit=2048, n_holdout=256, seed=SEED_KFAC + 307)
    anchor_by_pool = {
        "cal_dolly_1024": list(pools3["cal_dolly_1024"]["holdout_texts"]),
        "cal_scifact_train_512": list(pools3["cal_scifact_train_512"]["holdout_texts"]),
        "cal_stsb_train_1024": list(pools3["cal_stsb_train_1024"]["holdout_texts"]),
        "cal_mouse_replay_2048": list(replay_pool["holdout_texts"]),
    }
    anchor_texts: list[str] = []
    anchor_slices: dict[str, tuple[int, int]] = {}
    for pname in sorted(anchor_by_pool.keys()):
        st = len(anchor_texts)
        anchor_texts.extend(anchor_by_pool[pname])
        anchor_slices[pname] = (st, len(anchor_texts))

    base_anc_768 = encode_texts_fp32(model, tokenizer, anchor_texts, device=device, max_length=512)
    base_anc_256 = truncate_mrl_l2(base_anc_768, MRL_DIM)
    def _u64(arr: np.ndarray) -> np.ndarray:
        x = arr.astype(np.float64)
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    base_anc_u64_768, base_anc_u64_256 = _u64(base_anc_768), _u64(base_anc_256)

    sf_slices = build_disjoint_census_slices(
        parquet_dir, model, tokenizer, device,
        n_nevir_b1=8, n_nevir_ko=8, n_paws_b1=8, n_paws_ko=8, n_sf_b1=200, n_sf_ko=200,
    )["scifact"]
    sf_texts = (
        [f"{PROMPT_FACT_QUERY}{x}" for x in sf_slices["q"]]
        + [f"{PROMPT_DOCUMENT_NONE}{x}" for x in sf_slices["pos"]]
        + [f"{PROMPT_DOCUMENT_NONE}{x}" for x in sf_slices["neg"]]
    )
    n_sf = int(sf_slices["n"])

    base_eval = evaluate_lens2_bundle(
        model, tokenizer, t2_cache, axes, anchor_texts, anchor_slices,
        base_anc_u64_768, base_anc_u64_256, sf_texts, n_sf, device,
    )
    print(
        f"[Phase2b-Lens2] BASE t2_dev: raw768={base_eval['t2_dev_grid']['raw']['d768']['macro_acc']:.4f} "
        f"(ana={base_eval['t2_dev_grid']['raw']['d768']['analogy']['pair_acc']:.4f}, xs={base_eval['t2_dev_grid']['raw']['d768']['cross_surface']['pair_acc']:.4f}) | "
        f"b8_768={base_eval['t2_dev_grid']['band_8']['d768']['macro_acc']:.4f} (ana={base_eval['t2_dev_grid']['band_8']['d768']['analogy']['pair_acc']:.4f}) | "
        f"sf_train768={base_eval['scifact_train_dev']['d768']['pair_acc']:.4f}",
        flush=True,
    )

    anchor_bank = build_live_anchor_replay_bank(
        model, tokenizer, pools3, replay_pool, anchor_texts, device, max_length=ANCHOR_REPLAY_MAX_LEN
    )

    entries: list[dict[str, Any]] = []
    runs_by_anc: dict[float, tuple[dict[str, Any], dict[str, Any]]] = {}
    for lam_anc in LAMBDA_ANC_GRID_LENS2:
        print(f"[Phase2b-Lens2] Training LENS2_STRUCT_10 lam_anc={lam_anc:.1f} ({steps} steps, s{SEED_PILOT})...", flush=True)
        run_res = train_single_lens2_run(
            model, tokenizer, ana_rows, xs_rows, anchor_bank, LENS2_STRUCT_10,
            lambda_anc=lam_anc, lambda_frob=DEFAULT_LAMBDA_FROB_REPLAY, rank=16,
            steps=steps, lr=DEFAULT_LR_REPLAY, warmup_steps=DEFAULT_WARMUP_REPLAY,
            batch_triples_each=8, anchor_per_pool=ANCHOR_REPLAY_PER_POOL,
            anchor_max_length=ANCHOR_REPLAY_MAX_LEN, tau=0.05, max_length=192,
            seed=SEED_PILOT, device=device,
        )
        r16_dense = {h: run_res["svd_map"][h]["dense_r16"] for h in run_res["target_heads"]}
        saved = apply_deltas_temporarily(model, r16_dense)
        try:
            ev = evaluate_lens2_bundle(
                model, tokenizer, t2_cache, axes, anchor_texts, anchor_slices,
                base_anc_u64_768, base_anc_u64_256, sf_texts, n_sf, device,
            )
        finally:
            revert_deltas(model, saved)
            del saved
        runs_by_anc[lam_anc] = (run_res, ev)

        r_raw7 = ev["t2_dev_grid"]["raw"]["d768"]
        r_b8_7 = ev["t2_dev_grid"]["band_8"]["d768"]
        r_b8_2 = ev["t2_dev_grid"]["band_8"]["mrl256"]
        r_raw2 = ev["t2_dev_grid"]["raw"]["mrl256"]
        dr7 = ev["neutral_anchors"]["d768"]["anchor_drift_macro_4pool"]
        dr2 = ev["neutral_anchors"]["mrl256"]["anchor_drift_macro_4pool"]
        sf7 = ev["scifact_train_dev"]["d768"]["pair_acc"]
        # Toggleable Lens 2 gate: massive t2_dev macro (>= 0.90 on raw & band_8, both dims) + non-collapsed neutral geometry (dr <= 0.030, rel_frob <= 0.65)
        passes_lens2_gate = bool(
            r_raw7["macro_acc"] >= 0.90
            and r_raw2["macro_acc"] >= 0.90
            and r_b8_7["macro_acc"] >= 0.90
            and r_b8_2["macro_acc"] >= 0.90
            and dr7 <= 0.030
            and dr2 <= 0.030
            and run_res["max_rel_head_frob"] <= 0.65
        )
        ent = {
            "lambda_anc": float(lam_anc),
            "elapsed_sec": run_res["elapsed_sec"],
            "max_head_frob": run_res["max_head_frob"],
            "max_rel_head_frob": run_res["max_rel_head_frob"],
            "total_frob": run_res["total_frob"],
            "max_svd_recon_err": run_res["max_svd_recon_err"],
            "passes_lens2_gate": passes_lens2_gate,
            "eval_r16": ev,
            "head_stats": run_res["head_stats"],
            "trace": run_res["trace"],
        }
        entries.append(ent)
        print(
            f"  [anc={lam_anc:4.1f}] raw768={r_raw7['macro_acc']:.4f} (ana={r_raw7['analogy']['pair_acc']:.4f}, xs={r_raw7['cross_surface']['pair_acc']:.4f}) | "
            f"b8_768={r_b8_7['macro_acc']:.4f} (ana={r_b8_7['analogy']['pair_acc']:.4f}) | b8_256={r_b8_2['macro_acc']:.4f} | "
            f"dr7={dr7:.5f} dr2={dr2:.5f} | sf7={sf7:.3f} | relF={run_res['max_rel_head_frob']:.3f} | gate={passes_lens2_gate}",
            flush=True,
        )

    # Select TIGHTEST (lowest neutral anchor drift) passing operating point to maximize OOD ARN/StoryAnalogy generalization!
    passing = [e for e in entries if e["passes_lens2_gate"]]
    winner_info: dict[str, Any] | None = None
    if passing:
        best_e = min(
            passing,
            key=lambda e: (
                0.5 * (
                    e["eval_r16"]["neutral_anchors"]["d768"]["anchor_drift_macro_4pool"]
                    + e["eval_r16"]["neutral_anchors"]["mrl256"]["anchor_drift_macro_4pool"]
                ),
                -e["eval_r16"]["t2_dev_grid"]["band_8"]["d768"]["macro_acc"],
            ),
        )
        win_anc = float(best_e["lambda_anc"])
        win_run, win_ev = runs_by_anc[win_anc]
        arch_path = adapter_dir / f"eg2_lens2_struct10_anc{int(win_anc)}_r16_s{SEED_PILOT}.pt"
        arch_sha = save_lens2_r16_checkpoint(arch_path, win_run, win_ev, tag=f"lens2_struct10_anc{int(win_anc)}")
        win_path = adapter_dir / f"eg2_lens2_winner_r16_s{SEED_PILOT}.pt"
        win_sha = copy_checkpoint_nonclobber(arch_path, win_path)
        winner_info = {
            "winner_tag": f"lens2_struct10_anc{int(win_anc)}",
            "locked_lambda_anc": win_anc,
            "target_heads": list(LENS2_STRUCT_10),
            "winner_adapter_filename": win_path.name,
            "archival_adapter_filename": arch_path.name,
            "winner_adapter_sha256": win_sha,
            "winner_adapter_size_mb": round(win_path.stat().st_size / (1024.0 * 1024.0), 3),
            "raw_768_macro": win_ev["t2_dev_grid"]["raw"]["d768"]["macro_acc"],
            "band8_768_macro": win_ev["t2_dev_grid"]["band_8"]["d768"]["macro_acc"],
            "band8_256_macro": win_ev["t2_dev_grid"]["band_8"]["mrl256"]["macro_acc"],
            "anchor_drift_768": win_ev["neutral_anchors"]["d768"]["anchor_drift_macro_4pool"],
            "anchor_drift_256": win_ev["neutral_anchors"]["mrl256"]["anchor_drift_macro_4pool"],
            "scifact_train_768": win_ev["scifact_train_dev"]["d768"]["pair_acc"],
            "max_rel_head_frob": win_run["max_rel_head_frob"],
        }
        print(
            f"[Phase2b-Lens2] WINNER LOCKED: anc={win_anc:.1f} -> {win_path.name} "
            f"(sha={win_sha[:12]}, {winner_info['winner_adapter_size_mb']:.3f} MB)",
            flush=True,
        )
    else:
        print("[Phase2b-Lens2] GATE NOT MET — inspect Pareto table before locking!", flush=True)

    del anchor_bank, t2_cache, runs_by_anc, model, tokenizer
    post_mb = clear_cuda_cache_and_assert_vram(32.0)

    report = {
        "experiment": "bet2_eg2_phase2b_lens2_pilot_and_lock",
        "zero_text_stored": True,
        "sealed_test_touched": False,
        "seed": SEED_PILOT,
        "steps": int(steps),
        "gpu_info": gpu_info,
        "post_vram_mb": post_mb,
        "elapsed_total_sec": round(time.time() - t0, 2),
        "verified_inputs": {
            "weights_sha256": EG2_WT_SHA256,
            "oos_axes_sha256": axes_sha,
            "t2_ana_sha256": ana_sha,
            "t2_xs_sha256": xs_sha,
            "t2_dev_sha256": dev_sha,
            "kfac_replay_sha256": rep_sha,
        },
        "rosters": {
            "lens2_struct_10": list(LENS2_STRUCT_10),
            "lens2_frozen_stayout_9": list(LENS2_FROZEN_STAYOUT_9),
            "embedding_projection_frozen": True,
        },
        "base_eval": base_eval,
        "lens2_pareto": entries,
        "lens2_gate_passed": len(passing) > 0,
        "locked_winner": winner_info,
    }
    save_json_atomic(out_json, report)
    print(f"[Phase2b-Lens2] Saved {out_json.name} (gate={report['lens2_gate_passed']}, post_vram={post_mb:.2f} MB)", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Bet 2 Phase 2b: Toggleable Structural Lens 2 (r=16 + Live Replay)")
    parser.add_argument("--mode", choices=("self_test", "run"), required=True)
    parser.add_argument("--model_dir", type=Path, default=EG2_DEFAULT_LOCAL_DIR)
    parser.add_argument("--parquet_dir", type=Path, default=EG2_DEFAULT_PARQUET_DIR)
    parser.add_argument("--dolly_parquet", type=Path, default=DEFAULT_DOLLY_PARQUET)
    parser.add_argument("--seed307_dir", type=Path, default=DEFAULT_SEED307_DIR)
    parser.add_argument("--adapter_dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument(
        "--out_json",
        type=Path,
        default=Path("reports/bet2_eg2_phase2b_lens2_pilot_and_lock.json"),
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

    run_phase2b_lens2_pilot(
        args.model_dir,
        args.parquet_dir,
        args.dolly_parquet,
        args.seed307_dir,
        args.adapter_dir,
        args.out_json,
        args.device,
        steps=args.steps,
    )


if __name__ == "__main__":
    main()
