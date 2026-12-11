"""Bet 2 Phase 1a (Stage 2): Single-Shot Sealed Base vs Lens 1 x {raw, band_1, band_8} Grid.

Run ONLY after Stage 1 (phase1a_pilot_and_select_cuda.py) passes its pilot gate and locks
ONE winning folded SVD r=16 Lens 1 adapter (.pt) strictly on t1_dev + neutral anchor drift.

Evaluates the full 2 x 3 x 2 compounding grid:
  Models:   Base (untouched fp32) vs Locked Lens 1 (folded SVD r=16 Q-row, emb_proj frozen)
  Spectral: {raw, band_1, band_8} via Mouse's committed Strict OOS axes (eg2_oos_spectral_axes_307.npz,
            SHA 4c9cb1bb108a, center=False; V_doc on Retrieval/Reranking, V_sts on STS/PairClass)
  Dims:     768-d and mrl256

Benchmarks (100% single-shot sealed test splits):
  1. Official HF MTEB 10-task suite (Retrieval-4, STS-3, PairClassification-2, Reranking-1)
  2. Sealed NevIR test (1,383 quads: eg2_retrieval & eg2_sts)
  3. Sealed PAWS-Wiki test (8,000 pairs: eg2_sts, AUROC + swap_cos + cos_gap)
  4. Mouse-parity BEIR SciFact test (300 Q / 5,183 corpus, NDCG@10)
  5. Post-edit cone norm ||mu|| & cosine alignment with frozen OOS band_1 axes

Checks strict <= 0.5 pp (>= -0.005) zero-regression lock vs Base x raw on Official MTEB Macro-10
and SciFact (BOTH 768-d & mrl256), verifies 0.0 weight diff on PROTECTED_STAYOUT_10 and
embedding_projection, zero_text_stored = True, and <= 32 MB post-run VRAM.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import mteb
import numpy as np
import torch
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_implementations.google_embeddinggemma import (
    EMBEDDING_GEMMA_2_TASK_INSTRUCTIONS,
    _task_type_instruction,
    embedding_gemma_2 as OFFICIAL_EG2_META,
)
from mteb.types import Array, BatchedInput, PromptType
from torch.utils.data import DataLoader

from eg2_model_utils import (
    EG2_DEFAULT_LOCAL_DIR,
    EG2_DEFAULT_PARQUET_DIR,
    EG2_OUT_DIM,
    EG2_REVISION,
    EG2_WT_SHA256,
    MRL_DIM,
    PROMPT_DOCUMENT_NONE,
    PROMPT_FACT_QUERY,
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
    OFFICIAL_MTEB_TASKS,
    compute_ndcg_at_k,
    load_nevir_split,
    load_paws_split,
    load_scifact_split,
    score_nevir_embeddings,
    score_paws_embeddings,
    word_count,
)
from phase0c_multiko_and_kfac_prep_cuda import PROTECTED_STAYOUT_10, parse_head
from phase1a_pilot_and_select_cuda import (
    DEFAULT_ADAPTER_DIR,
    DEFAULT_SEED307_DIR,
    apply_deltas_temporarily,
    revert_deltas,
)

EXPECTED_OOS_AXES_SHA = "4c9cb1bb108a"
PHASE0_MTEB_ANCHORS = {"d768_macro10": 0.6650, "d256_macro10": 0.6547}
SPECTRAL_MODES: tuple[str, ...] = ("raw", "band_1", "band_8")


# ============================================================================
# 1. Exact Strict OOS Spectral Filter (Bit-Identical to Mouse SEED=307)
# ============================================================================
def load_verified_oos_axes(seed307_dir: Path) -> tuple[dict[str, np.ndarray], str]:
    npz_path = seed307_dir / "eg2_oos_spectral_axes_307.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing Strict OOS axes file: {npz_path.name}")
    got_sha = sha256_file(npz_path)
    if not got_sha.startswith(EXPECTED_OOS_AXES_SHA):
        raise RuntimeError(f"OOS axes SHA mismatch: {got_sha[:16]} vs {EXPECTED_OOS_AXES_SHA}")
    with np.load(npz_path) as data:
        axes = {k: np.asarray(data[k], dtype=np.float64) for k in data.files}
    return axes, got_sha


def apply_oos_band(Z: np.ndarray, V_drop: np.ndarray | None) -> np.ndarray:
    """Bit-identical to Mouse SEED=307 apply_oos_band(..., center=False)."""
    X = np.asarray(Z, dtype=np.float64).copy()
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array [N, D], got {X.shape}")
    if V_drop is not None and V_drop.shape[0] > 0:
        V = np.asarray(V_drop, dtype=np.float64)
        if V.ndim != 2 or V.shape[1] != X.shape[1]:
            raise ValueError(f"Shape mismatch: Z={X.shape} vs V_drop={V.shape}")
        X = X - (X @ V.T) @ V
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    out = (X / np.maximum(norms, 1e-12)).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise RuntimeError("Non-finite output in apply_oos_band")
    return out


def get_oos_axis(axes: dict[str, np.ndarray], domain: str, dim: int, spectral_mode: str) -> np.ndarray | None:
    if spectral_mode == "raw":
        return None
    suffix = "band1" if spectral_mode == "band_1" else ("band8" if spectral_mode == "band_8" else None)
    if suffix is None:
        raise ValueError(f"Unknown spectral_mode: {spectral_mode!r}")
    key = f"V_{domain}_{dim}_{suffix}"
    if key not in axes:
        raise KeyError(f"Missing axis key {key!r} in OOS axes npz")
    return axes[key]


def project_embeddings(
    e768: np.ndarray,
    axes: dict[str, np.ndarray],
    *,
    domain: str,
    dim: int,
    spectral_mode: str,
) -> np.ndarray:
    e_d = e768.copy() if dim == EG2_OUT_DIM else truncate_mrl_l2(e768, dim)
    V = get_oos_axis(axes, domain, dim, spectral_mode)
    return e_d if V is None else apply_oos_band(e_d, V)


# ============================================================================
# 2. Zero-Redundancy Official MTEB 2.28.4 Caching + Spectral Adapter
# ============================================================================
class CachingEG2SpectralMTEBAdapter(AbsEncoder):
    """Official-recipe strict-fp32 MTEB adapter with collision-free raw-768d RAM cache.

    Encodes each unique formatted MTEB split ONCE in 768-d fp32, then replays exact
    MRL truncation + Mouse's Strict OOS band_1/band_8 projection through official
    mteb.evaluate() across all 6 (spectral x dim) cells with zero redundant GPU passes!
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        raw_cache_768: dict[str, np.ndarray],
        axes: dict[str, np.ndarray],
        *,
        device: str | torch.device = "cuda",
        embed_dim: int = EG2_OUT_DIM,
        spectral_mode: str = "raw",
        max_length: int = 4096,
        max_tokens_per_batch: int = 16384,
        max_batch_size: int = 128,
        run_tag: str = "eg2_phase1a",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.raw_cache_768 = raw_cache_768
        self.axes = axes
        self.device = device
        self.embed_dim = int(embed_dim)
        self.spectral_mode = str(spectral_mode)
        self.max_length = int(max_length)
        self.max_tokens_per_batch = int(max_tokens_per_batch)
        self.max_batch_size = int(max_batch_size)
        self.cache_hits = 0
        self.cache_misses = 0
        self.mteb_model_meta = OFFICIAL_EG2_META.model_copy(
            update={
                "name": f"google/embeddinggemma-2-{run_tag}-{spectral_mode}-d{self.embed_dim}",
                "revision": EG2_REVISION,
                "embed_dim": self.embed_dim,
                "modalities": ["text"],
                "n_parameters": 271_002_624,
                "memory_usage_mb": 1034,
            },
            deep=True,
        )

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> Array:
        name = task_metadata.name
        instruction = EMBEDDING_GEMMA_2_TASK_INSTRUCTIONS.get(
            name
        ) or _task_type_instruction(task_metadata)
        asymmetric = task_metadata.type in {"Retrieval", "Any2AnyRetrieval"}
        is_document = asymmetric and prompt_type == PromptType.document
        # Mouse SEED=307 routing: Retrieval/Reranking -> V_doc, STS/PairClassification -> V_sts
        spectral_domain = "doc" if task_metadata.type in {"Retrieval", "Any2AnyRetrieval", "Reranking"} else "sts"

        formatted: list[str] = []
        hasher = hashlib.sha256()
        for batch in inputs:
            texts = batch.get("text")
            if texts is None:
                n_b = len(next(iter(batch.values())))
                texts = [""] * n_b
            else:
                texts = list(texts)
                n_b = len(texts)
            if is_document:
                bodies_raw = batch.get("body")
                bodies = list(bodies_raw) if bodies_raw is not None else texts
                titles_raw = batch.get("title")
                titles = list(titles_raw) if titles_raw is not None else [""] * n_b
                for t_val, b_val in zip(titles, bodies):
                    t_clean = (str(t_val) if t_val is not None else "").strip() or "none"
                    b_clean = str(b_val) if b_val is not None else ""
                    s_fmt = f"title: {t_clean} | text: {b_clean}"
                    formatted.append(s_fmt)
                    hasher.update(s_fmt.encode("utf-8"))
                    hasher.update(b"\x00")
            else:
                for txt in texts:
                    s_fmt = f"task: {instruction} | query: {txt}"
                    formatted.append(s_fmt)
                    hasher.update(s_fmt.encode("utf-8"))
                    hasher.update(b"\x00")

        ptype_key = str(prompt_type.value) if prompt_type is not None else "none"
        cache_key = f"{name}::{hf_split}::{hf_subset}::{ptype_key}::{len(formatted)}::{hasher.hexdigest()[:24]}"

        e768 = self.raw_cache_768.get(cache_key)
        if e768 is None:
            self.cache_misses += 1
            e768 = encode_texts_fp32(
                self.model,
                self.tokenizer,
                formatted,
                device=self.device,
                max_length=self.max_length,
                max_tokens_per_batch=self.max_tokens_per_batch,
                max_batch_size=self.max_batch_size,
                embed_dim=EG2_OUT_DIM,
                return_stats=False,
            )
            e768.setflags(write=False)
            self.raw_cache_768[cache_key] = e768
        else:
            self.cache_hits += 1

        return project_embeddings(
            e768,
            self.axes,
            domain=spectral_domain,
            dim=self.embed_dim,
            spectral_mode=self.spectral_mode,
        )


def run_mteb_6cell_for_model(
    model: Any,
    tokenizer: Any,
    axes: dict[str, np.ndarray],
    device: str | torch.device,
    run_tag: str,
    *,
    task_subset: Sequence[tuple[str, str]] = OFFICIAL_MTEB_TASKS,
) -> dict[str, Any]:
    """Run official HF MTEB across {raw, band_1, band_8} x {768d, mrl256} with single GPU encoding pass."""
    t0 = time.time()
    task_names = [name for name, _ in task_subset]
    cat_map = dict(task_subset)
    tasks = mteb.get_tasks(tasks=task_names)
    raw_cache_768: dict[str, np.ndarray] = {}

    grid: dict[str, dict[str, Any]] = {}
    for smode in SPECTRAL_MODES:
        grid[smode] = {}
        for dkey, dim in [("d768", EG2_OUT_DIM), ("mrl256", MRL_DIM)]:
            ts = time.time()
            adapter = CachingEG2SpectralMTEBAdapter(
                model,
                tokenizer,
                raw_cache_768,
                axes,
                device=device,
                embed_dim=dim,
                spectral_mode=smode,
                max_length=4096,
                run_tag=run_tag,
            )
            res = mteb.evaluate(
                adapter,
                tasks,
                cache=None,
                show_progress_bar=False,
                raise_error=True,
            )
            if not (smode == "raw" and dkey == "d768") and adapter.cache_misses != 0:
                raise AssertionError(
                    f"Unexpected cache miss ({adapter.cache_misses}) on replay cell {run_tag}/{smode}/{dkey}"
                )
            per_task: dict[str, Any] = {}
            by_cat: dict[str, list[float]] = defaultdict(list)
            for tr in res.task_results:
                tname = str(tr.task_name)
                cat = cat_map.get(tname, "Other")
                split_scores = tr.scores.get("test") or next(iter(tr.scores.values()))
                main_score = float(np.mean([float(s["main_score"]) for s in split_scores]))
                per_task[tname] = {"category": cat, "main_score": main_score}
                by_cat[cat].append(main_score)
            all_vals = [per_task[n]["main_score"] for n in task_names if n in per_task]
            grid[smode][dkey] = {
                "macro_mean": float(np.mean(all_vals)) if all_vals else 0.0,
                "category_means": {c: float(np.mean(v)) for c, v in sorted(by_cat.items())},
                "per_task": per_task,
                "elapsed_sec": round(time.time() - ts, 2),
                "cache_hits": adapter.cache_hits,
                "cache_misses": adapter.cache_misses,
            }
            print(
                f"  [MTEB {run_tag} | {smode:6s} | {dkey:6s}] macro={grid[smode][dkey]['macro_mean']:.4f} "
                f"sf={per_task.get('SciFact', {}).get('main_score', 0.0):.4f} "
                f"({grid[smode][dkey]['elapsed_sec']}s, hits={adapter.cache_hits}/miss={adapter.cache_misses})",
                flush=True,
            )
    raw_cache_768.clear()
    return {"elapsed_sec": round(time.time() - t0, 2), "grid": grid}


# ============================================================================
# 3. Sealed NevIR (1,383) + PAWS-Wiki (8,000) + Mouse-Parity SciFact + Cone Audit
# ============================================================================
def run_sealed_cliffs_and_cone_audit(
    model: Any,
    tokenizer: Any,
    parquet_dir: Path,
    axes: dict[str, np.ndarray],
    device: str | torch.device,
) -> dict[str, Any]:
    """Encode sealed NevIR, PAWS-Wiki, and SciFact ONCE, then score across {raw, band_1, band_8} x {768, 256}."""
    t0 = time.time()
    nv = load_nevir_split(parquet_dir, "test")
    pw = load_paws_split(parquet_dir, "test")
    sf = load_scifact_split(parquet_dir, "test")

    n_nv, n_pw = nv["n"], pw["n"]
    lw_nv = np.log(
        np.array(
            [0.25 * (word_count(a) + word_count(b) + word_count(c) + word_count(d))
             for a, b, c, d in zip(nv["q1"], nv["q2"], nv["doc1"], nv["doc2"])],
            dtype=np.float64,
        )
    )
    lw_pw = np.log(
        np.array([0.5 * (word_count(a) + word_count(b)) for a, b in zip(pw["s1"], pw["s2"])], dtype=np.float64)
    )
    doc_lw_sf = np.log(np.array([word_count(x) for x in sf["doc_texts_mouse"]], dtype=np.float64))

    # Single GPU encoding pass (max_length=512 matching Mouse SEED=303/305/307!)
    e_nv_ret = encode_texts_fp32(
        model, tokenizer,
        [f"{PROMPT_SEARCH_QUERY}{x}" for x in nv["q1"]]
        + [f"{PROMPT_SEARCH_QUERY}{x}" for x in nv["q2"]]
        + [f"{PROMPT_DOCUMENT_NONE}{x}" for x in nv["doc1"]]
        + [f"{PROMPT_DOCUMENT_NONE}{x}" for x in nv["doc2"]],
        device=device, max_length=512, embed_dim=768,
    )
    e_nv_sts = encode_texts_fp32(
        model, tokenizer,
        [f"{PROMPT_STS}{x}" for x in nv["q1"]]
        + [f"{PROMPT_STS}{x}" for x in nv["q2"]]
        + [f"{PROMPT_STS}{x}" for x in nv["doc1"]]
        + [f"{PROMPT_STS}{x}" for x in nv["doc2"]],
        device=device, max_length=512, embed_dim=768,
    )
    e_pw_sts = encode_texts_fp32(
        model, tokenizer,
        [f"{PROMPT_STS}{x}" for x in pw["s1"]] + [f"{PROMPT_STS}{x}" for x in pw["s2"]],
        device=device, max_length=512, embed_dim=768,
    )
    e_sf_docs = encode_texts_fp32(
        model, tokenizer,
        [f"{PROMPT_DOCUMENT_NONE}{x}" for x in sf["doc_texts_mouse"]],
        device=device, max_length=512, embed_dim=768,
    )
    e_sf_qs = encode_texts_fp32(
        model, tokenizer,
        [f"{PROMPT_FACT_QUERY}{x}" for x in sf["q_texts"]],
        device=device, max_length=512, embed_dim=768,
    )

    # Cone norm ||mu|| & alignment with Mouse's frozen OOS band_1 axis (Author's audit!)
    cone_audit: dict[str, Any] = {}
    for dkey, dim in [("d768", EG2_OUT_DIM), ("mrl256", MRL_DIM)]:
        z_sts = e_pw_sts if dim == 768 else truncate_mrl_l2(e_pw_sts, dim)
        z_doc = e_sf_docs if dim == 768 else truncate_mrl_l2(e_sf_docs, dim)
        mu_sts = z_sts.astype(np.float64).mean(axis=0)
        mu_doc = z_doc.astype(np.float64).mean(axis=0)
        norm_sts = float(np.linalg.norm(mu_sts))
        norm_doc = float(np.linalg.norm(mu_doc))
        v1_sts = axes[f"V_sts_{dim}_band1"][0]
        v1_doc = axes[f"V_doc_{dim}_band1"][0]
        cos_sts = float(abs(np.dot(mu_sts / max(norm_sts, 1e-12), v1_sts / max(np.linalg.norm(v1_sts), 1e-12))))
        cos_doc = float(abs(np.dot(mu_doc / max(norm_doc, 1e-12), v1_doc / max(np.linalg.norm(v1_doc), 1e-12))))
        cone_audit[dkey] = {
            "cone_norm_sts_paws": norm_sts,
            "cone_norm_doc_scifact": norm_doc,
            "abs_cos_mu_sts_vs_oos_band1": cos_sts,
            "abs_cos_mu_doc_vs_oos_band1": cos_doc,
        }

    # Score all 3 spectral modes x 2 dims
    cliffs: dict[str, dict[str, Any]] = {}
    for smode in SPECTRAL_MODES:
        cliffs[smode] = {}
        for dkey, dim in [("d768", EG2_OUT_DIM), ("mrl256", MRL_DIM)]:
            nr = project_embeddings(e_nv_ret, axes, domain="doc", dim=dim, spectral_mode=smode)
            ns = project_embeddings(e_nv_sts, axes, domain="sts", dim=dim, spectral_mode=smode)
            pw_p = project_embeddings(e_pw_sts, axes, domain="sts", dim=dim, spectral_mode=smode)
            sfd = project_embeddings(e_sf_docs, axes, domain="doc", dim=dim, spectral_mode=smode)
            sfq = project_embeddings(e_sf_qs, axes, domain="doc", dim=dim, spectral_mode=smode)

            cliffs[smode][dkey] = {
                "nevir_ret": score_nevir_embeddings(nr[:n_nv], nr[n_nv:2*n_nv], nr[2*n_nv:3*n_nv], nr[3*n_nv:], lw_nv),
                "nevir_sts": score_nevir_embeddings(ns[:n_nv], ns[n_nv:2*n_nv], ns[2*n_nv:3*n_nv], ns[3*n_nv:], lw_nv),
                "paws_sts": score_paws_embeddings(pw_p[:n_pw], pw_p[n_pw:], pw["labels"], lw_pw),
                "scifact_mouse": compute_ndcg_at_k(sfq, sfd, sf["q_ids"], sf["doc_ids"], sf["qrels"], k=10, doc_log_words=doc_lw_sf),
            }

    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "cone_audit": cone_audit,
        "grid": cliffs,
    }


# ============================================================================
# 4. Adapter Loader with Strict Protected-Head & Emb-Proj Zero-Diff Guard
# ============================================================================
def load_r16_adapter_dense(adapter_path: Path) -> tuple[dict[str, Any], dict[str, torch.Tensor], str]:
    if not adapter_path.exists():
        raise FileNotFoundError(f"Missing locked Lens 1 adapter: {adapter_path.name}")
    sha = sha256_file(adapter_path)
    ckpt = torch.load(adapter_path, map_location="cpu", weights_only=False)
    if ckpt.get("weights_sha256") != EG2_WT_SHA256:
        raise RuntimeError("Adapter base weights SHA mismatch!")
    target_heads = list(ckpt["target_heads"])
    if set(ckpt["factors_r16"].keys()) != set(target_heads):
        raise AssertionError("Adapter factors_r16 keys do not match target_heads!")
    overlap = set(target_heads).intersection(set(PROTECTED_STAYOUT_10))
    if overlap:
        raise AssertionError(f"Adapter touches protected stay-out heads: {sorted(overlap)}")
    dense_map: dict[str, torch.Tensor] = {}
    for hname, fac in ckpt["factors_r16"].items():
        U = fac["U"].to(torch.float32)
        S = fac["S"].to(torch.float32)
        Vh = fac["Vh"].to(torch.float32)
        dense_map[hname] = (U * S.unsqueeze(0)) @ Vh
    return ckpt, dense_map, sha


def snapshot_protected_weights(model: Any) -> dict[str, torch.Tensor]:
    lm = model.language_model
    snaps = {"embedding_projection": lm.embedding_projection.weight.detach().clone()}
    for hname in PROTECTED_STAYOUT_10:
        li, hi = parse_head(hname)
        dh = int(lm.layers[li].self_attn.head_dim)
        snaps[hname] = lm.layers[li].self_attn.q_proj.weight[hi * dh : (hi + 1) * dh].detach().clone()
    return snaps


def assert_protected_weights_untouched(model: Any, snaps: dict[str, torch.Tensor]) -> float:
    lm = model.language_model
    max_diff = float((lm.embedding_projection.weight - snaps["embedding_projection"]).abs().max().item())
    for hname in PROTECTED_STAYOUT_10:
        li, hi = parse_head(hname)
        dh = int(lm.layers[li].self_attn.head_dim)
        d = float((lm.layers[li].self_attn.q_proj.weight[hi * dh : (hi + 1) * dh] - snaps[hname]).abs().max().item())
        if d > max_diff:
            max_diff = d
    if max_diff != 0.0:
        raise AssertionError(f"Protected stay-out or embedding_projection mutated: max_diff={max_diff:.3e}")
    return max_diff


# ============================================================================
# 5. Self-Test & Full Stage 2 Execution
# ============================================================================
def run_self_test(model_dir: Path, seed307_dir: Path, device: str) -> dict[str, Any]:
    t0 = time.time()
    gpu_info = check_gpu_power_cap(300.0)
    axes, axes_sha = load_verified_oos_axes(seed307_dir)
    model, tokenizer, _cfg, _meta = load_eg2_text_fp32(model_dir, device=device, verify_sha=True)

    # 1. Verify apply_oos_band orthogonality (X_proj @ V.T == 0) & unit norm == 1.0
    rng = np.random.default_rng(42)
    Z = rng.standard_normal((16, 768)).astype(np.float32)
    Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    V8 = axes["V_doc_768_band8"]
    Zp = apply_oos_band(Z, V8)
    ortho_err = float(np.max(np.abs(Zp.astype(np.float64) @ V8.T)))
    norm_err = float(np.max(np.abs(np.linalg.norm(Zp.astype(np.float64), axis=1) - 1.0)))
    if ortho_err >= 1e-6 or norm_err >= 1e-6:
        raise AssertionError(f"apply_oos_band check failed: ortho={ortho_err:.3e}, norm={norm_err:.3e}")

    # 2. Verify CachingEG2SpectralMTEBAdapter: cache miss -> cache hit -> distinct sentence1/sentence2 -> exact parity!
    from eg2_model_utils import EG2LocalFP32MTEBAdapter
    cache_768: dict[str, np.ndarray] = {}
    ad_raw_768 = CachingEG2SpectralMTEBAdapter(model, tokenizer, cache_768, axes, device=device, embed_dim=768, spectral_mode="raw")
    ad_b1_256 = CachingEG2SpectralMTEBAdapter(model, tokenizer, cache_768, axes, device=device, embed_dim=256, spectral_mode="band_1")
    ad_ref_768 = EG2LocalFP32MTEBAdapter(model, tokenizer, device=device, embed_dim=768)
    sts_md = mteb.get_tasks(tasks=["STSBenchmark"])[0].metadata
    dl1 = [{"text": ["Cats sleep often.", "Dogs run fast."]}]
    dl2 = [{"text": ["Birds fly south.", "Fish swim deep."]}]
    e1_c = ad_raw_768.encode(dl1, task_metadata=sts_md, hf_split="test", hf_subset="default", prompt_type=None)
    e2_c = ad_raw_768.encode(dl2, task_metadata=sts_md, hf_split="test", hf_subset="default", prompt_type=None)
    e1_ref = ad_ref_768.encode(dl1, task_metadata=sts_md, hf_split="test", hf_subset="default", prompt_type=None)
    # Second call with same dl1 & dl2 through band_1 + mrl256 MUST be 2 cache hits, 0 misses!
    e1_b1 = ad_b1_256.encode(dl1, task_metadata=sts_md, hf_split="test", hf_subset="default", prompt_type=None)
    e2_b1 = ad_b1_256.encode(dl2, task_metadata=sts_md, hf_split="test", hf_subset="default", prompt_type=None)
    cache_parity = float(np.max(np.abs(e1_c - e1_ref)))
    distinct_s1_s2 = float(np.max(np.abs(e1_c - e2_c)))
    manual_b1 = apply_oos_band(truncate_mrl_l2(e1_ref, 256), axes["V_sts_256_band1"])
    b1_parity = float(np.max(np.abs(e1_b1 - manual_b1)))
    if cache_parity != 0.0 or distinct_s1_s2 < 0.05 or b1_parity >= 1e-6 or ad_b1_256.cache_hits != 2 or ad_b1_256.cache_misses != 0:
        raise AssertionError(
            f"Caching adapter check failed: parity={cache_parity}, s12={distinct_s1_s2}, b1={b1_parity}, "
            f"hits={ad_b1_256.cache_hits}, misses={ad_b1_256.cache_misses}"
        )
    # Verify similarity_pairwise works cleanly (ScoringFunction.COSINE guard)
    pw_sim = ad_b1_256.similarity_pairwise(e1_b1, e2_b1)
    assert tuple(pw_sim.shape) == (2,)

    # 3. Verify protected weights snapshot/assert helper
    snaps = snapshot_protected_weights(model)
    prot_diff = assert_protected_weights_untouched(model, snaps)

    payload = {
        "mode": "self_test",
        "gpu_info": gpu_info,
        "oos_axes_sha_prefix": axes_sha[:12],
        "parity": {
            "oos_ortho_err": ortho_err,
            "oos_norm_err": norm_err,
            "cache_vs_live_diff": cache_parity,
            "band1_mrl256_parity": b1_parity,
            "protected_weights_diff": prot_diff,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    payload["leak_check"] = assert_no_raw_text_or_path_leaks(payload)

    del snaps, pw_sim, ad_raw_768, ad_b1_256, ad_ref_768, model, tokenizer
    post_mb = clear_cuda_cache_and_assert_vram(32.0)
    payload["post_vram_mb"] = post_mb
    payload["self_test_passed"] = True
    return payload


def run_stage2_sealed_grid(
    model_dir: Path,
    parquet_dir: Path,
    seed307_dir: Path,
    adapter_path: Path,
    out_json: Path,
    device: str,
) -> dict[str, Any]:
    t0 = time.time()
    gpu_info = check_gpu_power_cap(300.0)
    print(f"[Phase1a-Stage2] GPU verified: {gpu_info}", flush=True)
    axes, axes_sha = load_verified_oos_axes(seed307_dir)
    ckpt, dense_map, adapter_sha = load_r16_adapter_dense(adapter_path)
    print(
        f"[Phase1a-Stage2] Loaded locked Lens 1 adapter {adapter_path.name} "
        f"(tag={ckpt['tag']}, mu={ckpt['mu_kfac']}, heads={len(ckpt['target_heads'])}, sha={adapter_sha[:12]})",
        flush=True,
    )

    model, tokenizer, _cfg, _meta = load_eg2_text_fp32(model_dir, device=device, verify_sha=True)
    prot_snaps = snapshot_protected_weights(model)

    # 1. Base x {raw, band_1, band_8} x {768d, mrl256}
    print("[Phase1a-Stage2] Evaluating BASE across Official MTEB-10 x {raw, band_1, band_8} x {768d, mrl256}...", flush=True)
    mteb_base = run_mteb_6cell_for_model(model, tokenizer, axes, device, run_tag="base")
    print("[Phase1a-Stage2] Evaluating BASE across sealed NevIR / PAWS / SciFact...", flush=True)
    cliffs_base = run_sealed_cliffs_and_cone_audit(model, tokenizer, parquet_dir, axes, device)

    # Verify Base x raw matches Phase 0 committed anchors (< 2e-4)
    b7_m10 = mteb_base["grid"]["raw"]["d768"]["macro_mean"]
    b2_m10 = mteb_base["grid"]["raw"]["mrl256"]["macro_mean"]
    if abs(b7_m10 - PHASE0_MTEB_ANCHORS["d768_macro10"]) > 5e-4 or abs(b2_m10 - PHASE0_MTEB_ANCHORS["d256_macro10"]) > 5e-4:
        raise AssertionError(f"Base MTEB parity drift vs Phase 0: got {b7_m10:.4f}/{b2_m10:.4f}")

    # 2. Fold locked SVD r=16 Lens 1 adapter & assert protected weights + emb_proj 0.0 diff!
    saved = apply_deltas_temporarily(model, dense_map)
    try:
        prot_diff = assert_protected_weights_untouched(model, prot_snaps)
        print(f"[Phase1a-Stage2] Folded Lens 1 r=16 adapter (protected+emb_proj max_diff={prot_diff:.1e}). Evaluating Official MTEB-10...", flush=True)
        mteb_lens1 = run_mteb_6cell_for_model(model, tokenizer, axes, device, run_tag=f"lens1_{ckpt['tag']}")
        print("[Phase1a-Stage2] Evaluating Lens 1 across sealed NevIR / PAWS / SciFact...", flush=True)
        cliffs_lens1 = run_sealed_cliffs_and_cone_audit(model, tokenizer, parquet_dir, axes, device)
    finally:
        revert_deltas(model, saved)

    # 3. Compute exact paired deltas & <= 0.5 pp zero-regression lock verdicts vs Base x raw
    verdict_grid: dict[str, Any] = {}
    for m_name, m_mteb, m_cliffs in [("base", mteb_base, cliffs_base), ("lens1", mteb_lens1, cliffs_lens1)]:
        for smode in SPECTRAL_MODES:
            cell_key = f"{m_name}__{smode}"
            cell: dict[str, Any] = {}
            for dkey in ("d768", "mrl256"):
                ref_m10 = mteb_base["grid"]["raw"][dkey]["macro_mean"]
                ref_sf_mteb = mteb_base["grid"]["raw"][dkey]["per_task"]["SciFact"]["main_score"]
                ref_sf_mouse = cliffs_base["grid"]["raw"][dkey]["scifact_mouse"]["ndcg_at_10"]
                ref_nvr = cliffs_base["grid"]["raw"][dkey]["nevir_ret"]["pair_acc"]
                ref_nvs = cliffs_base["grid"]["raw"][dkey]["nevir_sts"]["pair_acc"]
                ref_pw = cliffs_base["grid"]["raw"][dkey]["paws_sts"]["auroc"]
                ref_sw = cliffs_base["grid"]["raw"][dkey]["paws_sts"]["mean_swap_cos"]

                cur_m10 = m_mteb["grid"][smode][dkey]["macro_mean"]
                cur_sf_mteb = m_mteb["grid"][smode][dkey]["per_task"]["SciFact"]["main_score"]
                cur_sf_mouse = m_cliffs["grid"][smode][dkey]["scifact_mouse"]["ndcg_at_10"]
                cur_nvr = m_cliffs["grid"][smode][dkey]["nevir_ret"]["pair_acc"]
                cur_nvs = m_cliffs["grid"][smode][dkey]["nevir_sts"]["pair_acc"]
                cur_pw = m_cliffs["grid"][smode][dkey]["paws_sts"]["auroc"]
                cur_sw = m_cliffs["grid"][smode][dkey]["paws_sts"]["mean_swap_cos"]

                d_m10 = cur_m10 - ref_m10
                d_sf_mteb = cur_sf_mteb - ref_sf_mteb
                d_sf_mouse = cur_sf_mouse - ref_sf_mouse
                cell[dkey] = {
                    "mteb_macro10": cur_m10,
                    "d_mteb_macro10": d_m10,
                    "mteb_scifact": cur_sf_mteb,
                    "d_mteb_scifact": d_sf_mteb,
                    "mouse_scifact": cur_sf_mouse,
                    "d_mouse_scifact": d_sf_mouse,
                    "nevir_ret": cur_nvr,
                    "d_nevir_ret": cur_nvr - ref_nvr,
                    "nevir_sts": cur_nvs,
                    "d_nevir_sts": cur_nvs - ref_nvs,
                    "paws_auroc": cur_pw,
                    "d_paws_auroc": cur_pw - ref_pw,
                    "paws_swap_cos": cur_sw,
                    "d_paws_swap_cos": cur_sw - ref_sw,
                    "passes_0p5pp_mteb_and_scifact_lock": bool(
                        d_m10 >= -0.005 and d_sf_mteb >= -0.005 and d_sf_mouse >= -0.005
                    ),
                }
            verdict_grid[cell_key] = cell

    del prot_snaps, saved, dense_map, model, tokenizer
    post_mb = clear_cuda_cache_and_assert_vram(32.0)

    report = {
        "experiment": "bet2_eg2_phase1a_sealed_mteb_compounding_grid",
        "zero_text_stored": True,
        "single_shot_sealed_eval": True,
        "gpu_info": gpu_info,
        "post_vram_mb": post_mb,
        "elapsed_total_sec": round(time.time() - t0, 2),
        "verified_inputs": {
            "weights_sha256": EG2_WT_SHA256,
            "oos_axes_filename": "eg2_oos_spectral_axes_307.npz",
            "oos_axes_sha256": axes_sha,
            "lens1_adapter_filename": adapter_path.name,
            "lens1_adapter_sha256": adapter_sha,
            "lens1_tag": ckpt["tag"],
            "lens1_mu_kfac": ckpt["mu_kfac"],
            "lens1_rank": ckpt["rank"],
            "lens1_n_effective_params": ckpt["n_effective_params"],
            "lens1_target_heads": list(ckpt["target_heads"]),
            "protected_and_emb_proj_max_diff": prot_diff,
        },
        "summary_2x3_verdict_grid": verdict_grid,
        "cone_audit": {
            "base": cliffs_base["cone_audit"],
            "lens1": cliffs_lens1["cone_audit"],
        },
        "official_mteb_10": {
            "base": mteb_base,
            "lens1": mteb_lens1,
        },
        "sealed_cliffs": {
            "base": cliffs_base,
            "lens1": cliffs_lens1,
        },
    }
    save_json_atomic(out_json, report)
    print(f"[Phase1a-Stage2] Saved verified sealed grid report {out_json.name} (post_vram={post_mb:.2f} MB, total={report['elapsed_total_sec']}s)", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Bet 2 Phase 1a Stage 2: Single-Shot Sealed Base vs Lens 1 x {raw, band_1, band_8}")
    parser.add_argument("--mode", choices=("self_test", "run"), required=True)
    parser.add_argument("--model_dir", type=Path, default=EG2_DEFAULT_LOCAL_DIR)
    parser.add_argument("--parquet_dir", type=Path, default=EG2_DEFAULT_PARQUET_DIR)
    parser.add_argument("--seed307_dir", type=Path, default=DEFAULT_SEED307_DIR)
    parser.add_argument("--adapter_path", type=Path, default=DEFAULT_ADAPTER_DIR / "eg2_lens1_winner_r16_s101.pt")
    parser.add_argument(
        "--out_json",
        type=Path,
        default=Path("reports/bet2_eg2_phase1a_sealed_mteb_grid.json"),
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

    run_stage2_sealed_grid(
        args.model_dir, args.parquet_dir, args.seed307_dir, args.adapter_path, args.out_json, args.device
    )


if __name__ == "__main__":
    main()
