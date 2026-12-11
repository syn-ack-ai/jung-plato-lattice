"""Bet 2 Full Official Hugging Face MTEB(eng, v2) (41 Tasks) Before-vs-After Benchmark.

Evaluates pinned google/embeddinggemma-2 (270M text backbone, strict fp32, TF32=False)
Before (Base) vs After (Flagship Lens 1b-Nat r=16 adapter, SHA 398d1b56350c) across ALL 41
official MTEB(eng, v2) tasks (7 task types: Classification, Clustering, PairClassification,
Reranking, Retrieval, STS, Summarization), at BOTH 768-d and mrl256, with raw vs Mouse's
frozen OOS band_1 axis (eg2_oos_spectral_axes_307.npz, SHA 4c9cb1bb).

Design & Official Leaderboard Fidelity:
  - Uses mteb.get_benchmark("MTEB(eng, v2)").tasks directly (41 tasks with official English
    hf_subsets=['en'] / ['en-en'] and eval_splits=['test'] pre-locked by MTEB 2.28.4).
  - Prompt formatting matches Google DeepMind's official EmbeddingGemma2Wrapper.encode()
    100% identically across all 41 tasks (EMBEDDING_GEMMA_2_TASK_INSTRUCTIONS, 41/41 overrides).
  - Exact official per-task aggregation via TaskResult.get_score(), plus official Mean(Task)
    (41-task mean) and Mean(TaskType) (7-category unweighted mean).
  - Deduplicating per-task RAM cache (DedupCachingEG2SpectralMTEBAdapter): maps formatted strings
    to (unique_texts, inverse_idx), encodes & projects ONLY unique strings ONCE in 768-d fp32
    per (model, task), avoiding 63.6x redundant GPU encoding & 50 GB projection RAM spikes on
    MindSmallReranking (2.36M queries -> 37k unique) and SprintDuplicateQuestions (22.6x dup).
  - Preloads each task ONCE (task.load_data()) before Base + Lens 1b-Nat (avoiding 8x disk
    reloads per task) and releases via official task.unload_data() in a finally block.
  - Atomically checkpoints progress after every task (100% crash-resumable), writes official
    MTEB TaskResult JSONs per cell, and runs an exact 41-task zero-contamination audit against
    our Phase 1b training sets (NevIR_train 920 + PAWS_train 48,158 + Track 1 synthetic).

Modes:
  --mode prefetch   CPU-only download of all 41 MTEB(eng, v2) tasks into HF cache + disk
                    check + exact 41-task contamination audit vs Phase 1b training sets.
  --mode self_test  (Run AFTER --mode prefetch when offline!) Fast GPU verification on BIOSSES
                    + SummEvalSummarization.v2 + dedup exactness + Retrieval doc formatting +
                    0.0 protected/emb_proj diff + atomic resume + <= 32 MB post-VRAM.
  --mode run        Full 41-task Before-vs-After MTEB(eng, v2) run (HF_HUB_OFFLINE=1 after
                    prefetch, locked <= 250 W cap, resumable via --progress_json).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import mteb
import numpy as np
import torch
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.models.abs_encoder import AbsEncoder
from mteb.types import Array, BatchedInput, PromptType
from torch.utils.data import DataLoader

from eg2_model_utils import (
    EG2_DEFAULT_LOCAL_DIR,
    EG2_DEFAULT_PARQUET_DIR,
    EG2_OUT_DIM,
    EG2_REVISION,
    EG2_WT_SHA256,
    EMBEDDING_GEMMA_2_TASK_INSTRUCTIONS,
    MRL_DIM,
    OFFICIAL_EG2_META,
    _task_type_instruction,
    assert_no_raw_text_or_path_leaks,
    check_gpu_power_cap,
    clear_cuda_cache_and_assert_vram,
    encode_texts_fp32,
    enforce_tf32_off,
    load_eg2_text_fp32,
    save_json_atomic,
    sha256_file,
)
from phase0c_multiko_and_kfac_prep_cuda import (
    DEFAULT_DOLLY_PARQUET,
    PROTECTED_STAYOUT_10,
    SEED_KFAC,
    _norm_text,
    assert_rosters_disjoint,
    build_neutral_kfac_pools,
)
from phase1a_pilot_and_select_cuda import (
    DEFAULT_ADAPTER_DIR,
    DEFAULT_SEED307_DIR,
    EXPECTED_SEED307_SHAS,
    apply_deltas_temporarily,
    build_mouse_replay_kfac_pool,
    revert_deltas,
    verify_and_load_jsonl,
)
from phase1a_sealed_mteb_grid_cuda import (
    assert_protected_weights_untouched,
    load_r16_adapter_dense,
    load_verified_oos_axes,
    project_embeddings,
    snapshot_protected_weights,
)
from phase1b_lens1_scaleup_cuda import (
    _MTEB_SKIP_KEYS,
    _MTEB_TEXT_KEYS,
    _alnum_norm,
    _extract_t1_dev_texts,
    _flatten_holdout_anchor_texts,
    _word_8grams,
    build_eval_exclusion_firewall,
    filter_natural_train_splits,
)

DEFAULT_FLAGSHIP_ADAPTER = (
    DEFAULT_ADAPTER_DIR
    / "eg2_phase1b_nat_head14_mu100_anc40_frob0p0001_lr0p0025_st1000_tn0p01_nw0p6_nv6_r16_s101.pt"
)
DEFAULT_OFFICIAL_RESULTS_DIR = Path(
    os.environ.get(
        "EG2_OFFICIAL_RESULTS_DIR",
        str(Path.home() / "systemone" / "saved_livesync_ckpts" / "eg2_pinned" / "mteb_eng_v2_official_results"),
    )
)
DEFAULT_PROGRESS_JSON = Path("reports/bet2_eg2_mteb_eng_v2_progress.json")
DEFAULT_OUT_JSON = Path("reports/bet2_eg2_phase1b_full_mteb_eng_v2.json")
DEFAULT_MIND_SMALL_MIRROR_DIR = Path(
    os.environ.get(
        "EG2_MIND_SMALL_TEST_DIR",
        str(Path.home() / "systemone" / "saved_livesync_ckpts" / "eg2_pinned" / "mteb_mind_small_test_only"),
    )
)

BENCHMARK_NAME = "MTEB(eng, v2)"
EVAL_SPECTRAL_MODES: tuple[str, ...] = ("raw", "band_1")
EVAL_DIMS: tuple[tuple[str, int], ...] = (("d768", EG2_OUT_DIM), ("mrl256", MRL_DIM))

# Pinned official MindSmallReranking test-only Parquet mirror constants.
# Upstream mteb/MindSmallReranking packs ~28.3 GB (Arrow) of unused train split alongside the
# ~13.1 GB official test split; HF datasets unpacks all splits by default. Mirroring ONLY the
# exact pinned test split parquets preserves 100.000% official test rows while saving ~30 GB disk.
MIND_SMALL_TASK_NAME = "MindSmallReranking"
MIND_SMALL_REPO_ID = "mteb/MindSmallReranking"
MIND_SMALL_REVISION = "227478e3235572039f4f7661840e059f31ef6eb1"
MIND_SMALL_TEST_ALLOW_PATTERNS: tuple[str, ...] = (
    "corpus/test-*.parquet",
    "data/test-*.parquet",
    "queries/test-*.parquet",
    "top_ranked/test-*.parquet",
)
MIND_SMALL_EXPECTED_COUNTS: dict[str, int] = {
    "corpus": 1,
    "data": 16,
    "queries": 1,
    "top_ranked": 11,
}
MIND_SMALL_EXPECTED_TOTAL_PARQUETS = sum(MIND_SMALL_EXPECTED_COUNTS.values())
MIND_SMALL_TEST_ONLY_README = """---
configs:
- config_name: corpus
  data_files:
  - split: test
    path: corpus/test-*
- config_name: default
  data_files:
  - split: test
    path: data/test-*
- config_name: queries
  data_files:
  - split: test
    path: queries/test-*
- config_name: top_ranked
  data_files:
  - split: test
    path: top_ranked/test-*
---
"""

# Google DeepMind official published EmbeddingGemma-2 MTEB(eng, v2) Mean(Task) anchors
GOOGLE_OFFICIAL_MTEB_ENG_V2: dict[str, float] = {
    "d768": 0.6846,
    "mrl256": 0.6778,
}

# Exact committed Phase 1b flagship training-split SHAs (from 2015dce / 2168976) for audit parity
EXPECTED_PHASE1B_CLEAN_SHAS: dict[str, str] = {
    "nevir_train_clean_sha256": "dfc70a7ede541b41483e6d125b9ce044d1ce37cc8d9ef386715d49a00c627a0d",
    "paws_train_clean_sha256": "d235ddacf6ab14e69b8b273d6cfa15b68ec3c61ff8fe3149b1528aec5e5b472c",
}


def _backup_if_exists(path: Path) -> Path | None:
    if not path.exists():
        return None
    old_sha = sha256_file(path)[:12]
    bak = path.with_name(f"{path.stem}.prev_{old_sha}{path.suffix}")
    if not bak.exists():
        shutil.copy2(path, bak)
    return bak


def _verify_mind_small_mirror(mirror_dir: Path) -> dict[str, Any]:
    """Verify exact pinned 29-parquet test-only MindSmallReranking mirror & README offline."""
    manifest_path = mirror_dir / "mirror_manifest.json"
    readme_path = mirror_dir / "README.md"
    if not manifest_path.exists() or not readme_path.exists():
        raise FileNotFoundError(
            f"MindSmallReranking test-only mirror incomplete in {mirror_dir.name}; run --mode prefetch first."
        )
    if readme_path.read_text(encoding="utf-8") != MIND_SMALL_TEST_ONLY_README:
        raise AssertionError("MindSmallReranking test-only mirror README.md mismatch!")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("repo_id") != MIND_SMALL_REPO_ID or manifest.get("revision") != MIND_SMALL_REVISION:
        raise AssertionError(f"MindSmallReranking mirror provenance mismatch: {manifest.get('repo_id')}@{manifest.get('revision')}")
    files_sha = manifest.get("files_sha256")
    if not isinstance(files_sha, dict) or len(files_sha) != MIND_SMALL_EXPECTED_TOTAL_PARQUETS:
        raise AssertionError(
            f"Expected {MIND_SMALL_EXPECTED_TOTAL_PARQUETS} parquet files in mirror manifest, got {len(files_sha) if isinstance(files_sha, dict) else 'invalid'}"
        )
    on_disk = sorted(
        p.relative_to(mirror_dir).as_posix()
        for p in mirror_dir.rglob("*.parquet")
        if ".cache" not in p.relative_to(mirror_dir).parts
    )
    if on_disk != sorted(files_sha.keys()):
        raise AssertionError(
            f"MindSmallReranking mirror on-disk parquet set ({len(on_disk)}) != manifest ({len(files_sha)})"
        )
    dir_counts: dict[str, int] = defaultdict(int)
    for rel, exp_sha in sorted(files_sha.items()):
        if not Path(rel).name.startswith("test-"):
            raise AssertionError(f"Unexpected non-test parquet in MindSmallReranking mirror: {rel}")
        p = mirror_dir / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing MindSmallReranking mirror parquet: {rel}")
        got_sha = sha256_file(p)
        if got_sha != exp_sha:
            raise AssertionError(f"MindSmallReranking mirror SHA mismatch on {rel}: {got_sha} != {exp_sha}")
        top = Path(rel).parts[0]
        dir_counts[top] += 1
    if dict(dir_counts) != MIND_SMALL_EXPECTED_COUNTS:
        raise AssertionError(f"MindSmallReranking mirror subdir counts {dict(dir_counts)} != {MIND_SMALL_EXPECTED_COUNTS}")
    return {
        "repo_id": MIND_SMALL_REPO_ID,
        "revision": MIND_SMALL_REVISION,
        "n_parquet_files": len(files_sha),
        "total_bytes": int(manifest.get("total_bytes", 0)),
        "manifest_sha256": sha256_file(manifest_path),
    }


def _prepare_mind_small_test_only_mirror(mirror_dir: Path, *, allow_download: bool) -> dict[str, Any]:
    """Ensure the pinned test-only MindSmallReranking Parquet mirror exists and passes SHA verification."""
    if mirror_dir.exists() and (mirror_dir / "mirror_manifest.json").exists():
        try:
            return _verify_mind_small_mirror(mirror_dir)
        except Exception:
            if not allow_download:
                raise
    if not allow_download:
        return _verify_mind_small_mirror(mirror_dir)

    from huggingface_hub import snapshot_download

    mirror_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=MIND_SMALL_REPO_ID,
        repo_type="dataset",
        revision=MIND_SMALL_REVISION,
        allow_patterns=list(MIND_SMALL_TEST_ALLOW_PATTERNS),
        local_dir=str(mirror_dir),
    )
    readme_tmp = mirror_dir / "README.md.tmp"
    readme_tmp.write_text(MIND_SMALL_TEST_ONLY_README, encoding="utf-8")
    os.replace(readme_tmp, mirror_dir / "README.md")

    parquets = sorted(
        p for p in mirror_dir.rglob("*.parquet")
        if ".cache" not in p.relative_to(mirror_dir).parts
    )
    files_sha: dict[str, str] = {}
    dir_counts: dict[str, int] = defaultdict(int)
    total_bytes = 0
    for p in parquets:
        rel = p.relative_to(mirror_dir).as_posix()
        files_sha[rel] = sha256_file(p)
        dir_counts[Path(rel).parts[0]] += 1
        total_bytes += p.stat().st_size
    if dict(dir_counts) != MIND_SMALL_EXPECTED_COUNTS:
        raise AssertionError(
            f"Downloaded MindSmallReranking test-only counts {dict(dir_counts)} != {MIND_SMALL_EXPECTED_COUNTS}"
        )
    save_json_atomic(
        mirror_dir / "mirror_manifest.json",
        {
            "repo_id": MIND_SMALL_REPO_ID,
            "revision": MIND_SMALL_REVISION,
            "n_parquet_files": len(files_sha),
            "total_bytes": total_bytes,
            "files_sha256": files_sha,
        },
    )
    return _verify_mind_small_mirror(mirror_dir)


def _load_task_data_safe(
    task: Any,
    mind_small_mirror_dir: Path,
    *,
    allow_download: bool = False,
) -> None:
    """Load an MTEB task; for MindSmallReranking load its exact pinned 100%-official test split
    from our test-only mirror (skipping ~28 GB unused train Arrow) and restore official metadata."""
    if task.metadata.name != MIND_SMALL_TASK_NAME:
        task.load_data()
        return
    ds_meta = task.metadata.dataset
    if ds_meta.get("path") != MIND_SMALL_REPO_ID or ds_meta.get("revision") != MIND_SMALL_REVISION:
        raise AssertionError(
            f"Unexpected MindSmallReranking metadata: {ds_meta} != ({MIND_SMALL_REPO_ID}, {MIND_SMALL_REVISION})"
        )
    if list(task.eval_splits) != ["test"]:
        raise AssertionError(f"Expected MindSmallReranking eval_splits=['test'], got {task.eval_splits}")
    _prepare_mind_small_test_only_mirror(mind_small_mirror_dir, allow_download=allow_download)
    orig_meta = task.metadata
    task.metadata = orig_meta.model_copy(
        update={"dataset": {"path": str(mind_small_mirror_dir), "revision": None}},
        deep=True,
    )
    try:
        task.load_data()
    finally:
        task.metadata = orig_meta
    if not task.data_loaded or task.metadata.dataset.get("path") != MIND_SMALL_REPO_ID:
        raise AssertionError("MindSmallReranking load_data / metadata restoration failed!")
    ds_test = task.dataset["default"]["test"]
    if (
        len(ds_test["corpus"]) != 5277
        or len(ds_test["queries"]) != 2362514
        or ds_test["top_ranked"] is None
        or len(ds_test["top_ranked"]) != 2362514
        or len(ds_test["relevant_docs"]) != 2362514
    ):
        raise AssertionError(
            f"MindSmallReranking test split count mismatch: "
            f"corpus={len(ds_test['corpus'])}, queries={len(ds_test['queries'])}, "
            f"top_ranked={len(ds_test['top_ranked']) if ds_test['top_ranked'] is not None else None}, "
            f"relevant_docs={len(ds_test['relevant_docs'])}"
        )


def _dedup_strings(texts: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """Map an arbitrary list of strings to (unique_texts, inverse_idx[int32]) preserving first-seen order."""
    uniq: list[str] = []
    idx_map: dict[str, int] = {}
    inv = np.empty(len(texts), dtype=np.int32)
    for i, s in enumerate(texts):
        u = idx_map.get(s)
        if u is None:
            u = len(uniq)
            idx_map[s] = u
            uniq.append(s)
        inv[i] = u
    return uniq, inv


class DedupCachingEG2SpectralMTEBAdapter(AbsEncoder):
    """Deduplicating, collision-free, strict-fp32 official EmbeddingGemma-2 MTEB 2.28.4 adapter.

    Matches Google DeepMind's official EmbeddingGemma2Wrapper.encode() templates 100% identically
    across all 41 MTEB(eng, v2) tasks. Deduplicates formatted strings before GPU encoding AND
    before float64 OOS band_1 projection, preventing 63.6x redundant GPU work & 50 GB RAM spikes
    on MindSmallReranking (2.36M queries -> 37k unique) and SprintDuplicateQuestions (22.6x dup).

    Spectral domain routing (Mouse SEED=307):
      - Retrieval / Any2AnyRetrieval / Reranking -> V_doc (doc/passage cone axis)
      - STS / PairClassification / Classification / Clustering / Summarization -> V_sts
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        raw_cache_768: dict[str, tuple[np.ndarray, np.ndarray]],
        axes: dict[str, np.ndarray],
        *,
        device: str | torch.device = "cuda",
        embed_dim: int = EG2_OUT_DIM,
        spectral_mode: str = "raw",
        max_length: int = 4096,
        max_tokens_per_batch: int = 16384,
        max_batch_size: int = 128,
        run_tag: str = "eg2_phase1b",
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
        self.total_input_rows = 0
        self.total_unique_encoded = 0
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

    @staticmethod
    def format_inputs(
        inputs: DataLoader[BatchedInput],
        task_metadata: TaskMetadata,
        prompt_type: PromptType | None,
    ) -> tuple[list[str], str, str]:
        name = task_metadata.name
        instruction = EMBEDDING_GEMMA_2_TASK_INSTRUCTIONS.get(name) or _task_type_instruction(task_metadata)
        asymmetric = task_metadata.type in {"Retrieval", "Any2AnyRetrieval"}
        is_document = asymmetric and prompt_type == PromptType.document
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
        return formatted, spectral_domain, hasher.hexdigest()[:24]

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
        formatted, spectral_domain, digest = self.format_inputs(inputs, task_metadata, prompt_type)
        self.total_input_rows += len(formatted)
        ptype_key = str(prompt_type.value) if prompt_type is not None else "none"
        cache_key = f"{task_metadata.name}::{hf_split}::{hf_subset}::{ptype_key}::{len(formatted)}::{digest}"

        cached = self.raw_cache_768.get(cache_key)
        if cached is None:
            self.cache_misses += 1
            uniq_texts, inv_idx = _dedup_strings(formatted)
            self.total_unique_encoded += len(uniq_texts)
            e768_uniq = encode_texts_fp32(
                self.model,
                self.tokenizer,
                uniq_texts,
                device=self.device,
                max_length=self.max_length,
                max_tokens_per_batch=self.max_tokens_per_batch,
                max_batch_size=self.max_batch_size,
                embed_dim=EG2_OUT_DIM,
                return_stats=False,
            )
            e768_uniq.setflags(write=False)
            inv_idx.setflags(write=False)
            self.raw_cache_768[cache_key] = (e768_uniq, inv_idx)
        else:
            self.cache_hits += 1
            e768_uniq, inv_idx = cached

        # Project ONLY unique rows in float64, then scatter via inv_idx (zero 50 GB RAM spike!)
        proj_uniq = project_embeddings(
            e768_uniq,
            self.axes,
            domain=spectral_domain,
            dim=self.embed_dim,
            spectral_mode=self.spectral_mode,
        )
        if len(proj_uniq) == len(inv_idx) and np.array_equal(inv_idx, np.arange(len(inv_idx), dtype=np.int32)):
            return proj_uniq
        return np.ascontiguousarray(proj_uniq[inv_idx])


def _extract_task_strings_read_only(task: Any) -> list[str]:
    """Extract all text strings from a loaded MTEB 2.28.4 task for zero-contamination auditing."""
    t_list: list[str] = []

    def _walk(x: Any, allow_bare_str: bool = False) -> None:
        if isinstance(x, str):
            if allow_bare_str and len(x.strip()) >= 4:
                t_list.append(x)
        elif isinstance(x, dict):
            for k, v in x.items():
                ks = str(k)
                if ks in _MTEB_SKIP_KEYS:
                    continue
                if ks in _MTEB_TEXT_KEYS or ks == "queries":
                    _walk(v, allow_bare_str=True)
                elif isinstance(v, str):
                    if allow_bare_str and len(v.strip()) >= 4:
                        t_list.append(v)
                elif isinstance(v, (dict, list, tuple)) or hasattr(v, "column_names"):
                    _walk(v, allow_bare_str=allow_bare_str)
        elif hasattr(x, "column_names"):
            cols = list(x.column_names)
            for col in cols:
                if col in _MTEB_TEXT_KEYS or col in ("sentences", "sentence", "machine_summaries", "human_summaries"):
                    _walk(list(x[col]), allow_bare_str=True)
            body_col = "text" if "text" in cols else ("body" if "body" in cols else None)
            if "title" in cols and body_col is not None:
                for ti, tx in zip(x["title"], x[body_col]):
                    if isinstance(ti, str) and isinstance(tx, str):
                        comb = f"{ti.strip()} {tx.strip()}".strip()
                        if len(comb) >= 4:
                            t_list.append(comb)
        elif isinstance(x, (list, tuple)):
            for it in x:
                _walk(it, allow_bare_str=allow_bare_str)

    for attr in ("corpus", "queries", "dataset"):
        obj = getattr(task, attr, None)
        if obj is not None:
            _walk(obj, allow_bare_str=(attr == "queries"))
    return t_list


def _estimate_task_weight(task: Any) -> int:
    """Rough sample size estimate solely to order smallest tasks first for fast live feedback."""
    ds = task.metadata.descriptive_stats or {}
    sp = ds.get("test") or ds.get("validation") or {}
    n_txt = 0
    if isinstance(sp, dict):
        for k in ("number_of_texts", "num_documents", "num_queries", "num_samples", "number_of_sentences"):
            v = sp.get(k)
            if isinstance(v, (int, float)):
                n_txt += int(v)
        if n_txt == 0:
            for sv in sp.values():
                if isinstance(sv, dict):
                    for k in ("number_of_texts", "num_documents", "num_queries", "num_samples"):
                        v = sv.get(k)
                        if isinstance(v, (int, float)):
                            n_txt += int(v)
    return n_txt


def run_prefetch_and_audit(
    parquet_dir: Path,
    dolly_parquet: Path,
    seed307_dir: Path,
    mind_small_mirror_dir: Path,
    out_audit_json: Path,
) -> dict[str, Any]:
    """Download/load all 41 MTEB(eng, v2) tasks (CPU-only) and audit 41-task overlap vs exact Phase 1b train sets."""
    t0 = time.time()
    bench = mteb.get_benchmark(BENCHMARK_NAME)
    tasks = list(bench.tasks)
    if len(tasks) != 41:
        raise AssertionError(f"Expected 41 tasks in {BENCHMARK_NAME}, got {len(tasks)}")

    # Reconstruct EXACT Phase 1b training sets (with t1_dev + 640 holdout anchors!) & verify exact SHA parity!
    jdir = seed307_dir / "jsonl"
    neg_rows, _ = verify_and_load_jsonl(
        jdir / "track1_lens1_negation_train.jsonl",
        EXPECTED_SEED307_SHAS["track1_lens1_negation_train.jsonl"],
    )
    ord_rows, _ = verify_and_load_jsonl(
        jdir / "track1_lens1_order_train.jsonl",
        EXPECTED_SEED307_SHAS["track1_lens1_order_train.jsonl"],
    )
    dev_rows, _ = verify_and_load_jsonl(
        jdir / "track1_lens1_dev.jsonl",
        EXPECTED_SEED307_SHAS["track1_lens1_dev.jsonl"],
    )
    rep_rows, _ = verify_and_load_jsonl(
        jdir / "kfac_stayout_anchor_replay.jsonl",
        EXPECTED_SEED307_SHAS["kfac_stayout_anchor_replay.jsonl"],
    )
    pools3 = build_neutral_kfac_pools(
        dolly_parquet, parquet_dir,
        n_dolly=1024, n_scifact_train=512, n_stsb_train=1024, n_val_holdout_per_pool=128, seed=SEED_KFAC,
    )
    rep_pool = build_mouse_replay_kfac_pool(rep_rows, n_fit=2048, n_holdout=256, seed=SEED_KFAC + 307)
    holdout_anchor_map = {pn: list(pools3[pn]["holdout_texts"]) for pn in ("cal_dolly_1024", "cal_scifact_train_512", "cal_stsb_train_1024")}
    holdout_anchor_map["cal_mouse_replay_2048"] = list(rep_pool["holdout_texts"])
    extra_eval = {
        "t1_dev": _extract_t1_dev_texts(dev_rows),
        "neutral_holdout_640": _flatten_holdout_anchor_texts(holdout_anchor_map),
    }

    norm_fw10, alnum_fw10, ng8_fw10, _ = build_eval_exclusion_firewall(parquet_dir, extra_eval_texts=extra_eval)
    nv_clean, pw_pos_clean, pw_neg_clean, nat_audit = filter_natural_train_splits(
        parquet_dir, norm_fw10, alnum_fw10, ng8_fw10
    )
    for sk, exp_sha in EXPECTED_PHASE1B_CLEAN_SHAS.items():
        if nat_audit[sk] != exp_sha:
            raise AssertionError(f"Phase 1b train reconstruction SHA mismatch for {sk}: {nat_audit[sk]} vs {exp_sha}")

    # Index all Phase 1b training strings (NevIR_train 920 + PAWS_train 48,158 + Track 1 synthetic)
    tr_norm: set[str] = set()
    tr_alnum: set[str] = set()
    tr_ng8: set[tuple[str, ...]] = set()

    def _index_train(texts: Sequence[str]) -> None:
        for txt in texts:
            nt = _norm_text(txt)
            if nt:
                tr_norm.add(nt)
                an = _alnum_norm(nt)
                if an:
                    tr_alnum.add(an)
                tr_ng8.update(_word_8grams(nt))

    for r in nv_clean:
        _index_train((r["q_a"], r["q_b"], r["d_a"], r["d_b"]))
    for a, b in pw_pos_clean:
        _index_train((a, b))
    for a, b in pw_neg_clean:
        _index_train((a, b))
    for r in neg_rows:
        _index_train((r["q_a"], r["q_b"], r["d_a"], r["d_b"]))
    for r in ord_rows:
        _index_train((r["anchor"], r["paraphrase_pos"], r["hard_swap_neg"], r["swapped_paraphrase"]))

    task_audit: dict[str, Any] = {}
    total_eval_strings = 0
    total_unique_eval_strings = 0
    total_unique_exact_hits = 0
    total_unique_8gram_hits = 0

    mind_small_mirror_info = _prepare_mind_small_test_only_mirror(mind_small_mirror_dir, allow_download=True)
    print(
        f"[Prefetch] MindSmallReranking test-only mirror verified: "
        f"{mind_small_mirror_info['n_parquet_files']} parquets, "
        f"{mind_small_mirror_info['total_bytes']/1e6:.1f} MB, "
        f"manifest_sha={mind_small_mirror_info['manifest_sha256'][:12]}",
        flush=True,
    )

    for idx, task in enumerate(tasks, 1):
        ts = time.time()
        tname = task.metadata.name
        ttype = task.metadata.type
        _load_task_data_safe(task, mind_small_mirror_dir, allow_download=True)
        try:
            strings = _extract_task_strings_read_only(task)
            if len(strings) == 0:
                raise AssertionError(f"Zero strings extracted during prefetch audit for {tname}!")
            uniq_strings = list(dict.fromkeys(strings))
            exact_hits = 0
            ng8_hits = 0
            for s in uniq_strings:
                nt = _norm_text(s)
                if not nt:
                    continue
                an = _alnum_norm(nt)
                if nt in tr_norm or (an and an in tr_alnum):
                    exact_hits += 1
                elif not _word_8grams(nt).isdisjoint(tr_ng8):
                    ng8_hits += 1
        finally:
            task.unload_data()
            gc.collect()

        total_eval_strings += len(strings)
        total_unique_eval_strings += len(uniq_strings)
        total_unique_exact_hits += exact_hits
        total_unique_8gram_hits += ng8_hits
        task_audit[tname] = {
            "category": ttype,
            "n_strings": len(strings),
            "n_unique_strings": len(uniq_strings),
            "unique_exact_hits_vs_phase1b_train": exact_hits,
            "unique_ng8_hits_vs_phase1b_train": ng8_hits,
            "load_sec": round(time.time() - ts, 2),
        }
        print(
            f"[Prefetch {idx:2d}/41] {ttype:18s} {tname:40s} "
            f"n_str={len(strings):7d} uniq={len(uniq_strings):7d} "
            f"exact={exact_hits:4d} ng8={ng8_hits:4d} ({task_audit[tname]['load_sec']}s)",
            flush=True,
        )

    hf_root = Path(os.environ.get("HF_HOME", str(Path.home())))
    st_vfs = shutil.disk_usage(hf_root if hf_root.exists() else Path.home())
    rep = {
        "experiment": "bet2_eg2_mteb_eng_v2_prefetch_and_audit",
        "benchmark": BENCHMARK_NAME,
        "n_tasks": len(tasks),
        "zero_text_stored": True,
        "exact_phase1b_train_sha_parity": True,
        "elapsed_sec": round(time.time() - t0, 2),
        "disk_free_gb_after_prefetch": round(st_vfs.free / (1024.0 ** 3), 2),
        "mind_small_test_only_mirror": mind_small_mirror_info,
        "phase1b_train_audit_sizes": {
            "nevir_train_clean": nat_audit["nevir_train_clean"],
            "nevir_train_clean_sha256": nat_audit["nevir_train_clean_sha256"],
            "paws_train_clean": nat_audit["paws_train_pos_clean"] + nat_audit["paws_train_neg_clean"],
            "paws_train_clean_sha256": nat_audit["paws_train_clean_sha256"],
            "t1_neg_train": len(neg_rows),
            "t1_ord_train": len(ord_rows),
        },
        "total_eval_strings_audited": total_eval_strings,
        "total_unique_eval_strings_audited": total_unique_eval_strings,
        "total_unique_exact_hits_vs_phase1b_train": total_unique_exact_hits,
        "total_unique_8gram_hits_vs_phase1b_train": total_unique_8gram_hits,
        "per_task_audit": task_audit,
    }
    rep["leak_check"] = assert_no_raw_text_or_path_leaks(rep)
    _backup_if_exists(out_audit_json)
    save_json_atomic(out_audit_json, rep)
    print(
        f"[Prefetch DONE] 41/41 tasks cached | total_str={total_eval_strings} uniq={total_unique_eval_strings} | "
        f"uniq_exact={total_unique_exact_hits} | uniq_ng8={total_unique_8gram_hits} | "
        f"disk_free={rep['disk_free_gb_after_prefetch']} GB | elapsed={rep['elapsed_sec']}s",
        flush=True,
    )
    return rep


def _evaluate_single_task_4cell(
    model: Any,
    tokenizer: Any,
    task: Any,
    axes: dict[str, np.ndarray],
    device: str | torch.device,
    *,
    model_tag: str,
    max_length: int = 4096,
    official_results_dir: Path | None = None,
) -> dict[str, Any]:
    """Encode a preloaded MTEB(eng, v2) task ONCE in deduplicated 768-d fp32 & score {raw, band_1} x {d768, mrl256}."""
    t0 = time.time()
    tname = task.metadata.name
    ttype = task.metadata.type
    raw_cache_768: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    scores_out: dict[str, dict[str, float]] = {}
    splits_meta: dict[str, list[str]] = {}
    encode_sec = 0.0
    total_misses = 0
    total_hits = 0
    input_rows = 0
    unique_encoded = 0

    try:
        for smode in EVAL_SPECTRAL_MODES:
            scores_out[smode] = {}
            for dkey, dim in EVAL_DIMS:
                ts = time.time()
                adapter = DedupCachingEG2SpectralMTEBAdapter(
                    model,
                    tokenizer,
                    raw_cache_768,
                    axes,
                    device=device,
                    embed_dim=dim,
                    spectral_mode=smode,
                    max_length=max_length,
                    run_tag=model_tag,
                )
                res = mteb.evaluate(
                    adapter,
                    [task],
                    cache=None,
                    show_progress_bar=False,
                    raise_error=True,
                )
                if smode == "raw" and dkey == "d768":
                    encode_sec = round(time.time() - ts, 2)
                    total_misses = adapter.cache_misses
                    input_rows = adapter.total_input_rows
                    unique_encoded = adapter.total_unique_encoded
                else:
                    if adapter.cache_misses != 0:
                        raise AssertionError(
                            f"Unexpected cache miss ({adapter.cache_misses}) on replay {model_tag}/{tname}/{smode}/{dkey}"
                        )
                    total_hits += adapter.cache_hits
                if len(res.task_results) != 1:
                    raise AssertionError(f"Expected 1 TaskResult for {tname}, got {len(res.task_results)}")
                tr = res.task_results[0]
                official_score = float(tr.get_score())
                if not np.isfinite(official_score):
                    raise RuntimeError(f"Non-finite MTEB score ({official_score}) for {model_tag}/{tname}/{smode}/{dkey}")
                scores_out[smode][dkey] = official_score
                if smode == "raw" and dkey == "d768":
                    splits_meta = {sp: [str(x.get("hf_subset", "default")) for x in lst] for sp, lst in tr.scores.items()}
                if official_results_dir is not None:
                    cell_dir = official_results_dir / f"{model_tag}__{smode}__{dkey}"
                    cell_dir.mkdir(parents=True, exist_ok=True)
                    tr.to_disk(cell_dir / f"{tname}.json")
    finally:
        raw_cache_768.clear()
        gc.collect()

    return {
        "task_name": tname,
        "category": ttype,
        "scores": scores_out,
        "splits": splits_meta,
        "encode_sec": encode_sec,
        "total_sec": round(time.time() - t0, 2),
        "input_rows_first_pass": input_rows,
        "unique_rows_encoded": unique_encoded,
        "cache_misses_first_pass": total_misses,
        "cache_hits_replay": total_hits,
    }


def _load_mind_small_collapsed_index(
    mirror_dir: Path,
    task: Any,
    *,
    max_base_impressions: int | None = None,
) -> dict[str, Any]:
    """Load pinned MindSmallReranking test split directly at base-impression granularity (~70,938 impressions).

    Upstream mteb/MindSmallReranking duplicates identical candidate lists & qrels across ~33 subqueries per
    impression (97,006,943 qrel rows -> ~78 GB Python dict OOM), then max_over_subqueries immediately collapses
    by base_id ('_'.join(qid.split('_')[:-1])) using qrels[query_ids[-1]] and max_{subquery} cos(q, d).
    This loader proves 0 invariance mismatches across all 97M rows via lazy Polars before collapsing to < 2.5 GB RAM.
    """
    import polars as pl

    _verify_mind_small_mirror(mirror_dir)
    if task.metadata.name != MIND_SMALL_TASK_NAME:
        raise AssertionError(f"Expected {MIND_SMALL_TASK_NAME}, got {task.metadata.name}")
    if task.ignore_identical_ids or task.skip_first_result:
        raise AssertionError("Unexpected ignore_identical_ids/skip_first_result on MindSmallReranking")

    corpus_df = pl.read_parquet(str(mirror_dir / "corpus/test-*.parquet"))
    queries_df = pl.read_parquet(str(mirror_dir / "queries/test-*.parquet"))
    top_ranked_df = pl.read_parquet(str(mirror_dir / "top_ranked/test-*.parquet"))

    if corpus_df.height != 5277 or queries_df.height != 2362514 or top_ranked_df.height != 2362514:
        raise AssertionError(
            f"Unexpected MindSmallReranking parquet heights: corpus={corpus_df.height}, "
            f"queries={queries_df.height}, top_ranked={top_ranked_df.height}"
        )
    if int((corpus_df["title"].fill_null("").str.strip_chars() != "").sum()) != 0:
        raise AssertionError("Expected empty corpus titles in MindSmallReranking!")

    q_with_base = queries_df.select(
        pl.col("_id").cast(pl.String).alias("qid"),
        pl.col("text").cast(pl.String).alias("text"),
    ).with_columns(
        pl.col("qid").str.replace(r"_[^_]+$", "").alias("base_id")
    )
    # Guard regex == '_'.join(qid.split('_')[:-1]) on 100% of query IDs
    if int((~q_with_base["qid"].str.contains(r"_[^_]+$")).sum()) != 0:
        raise AssertionError("Found MindSmallReranking query ID without '_<suffix>' pattern!")
    for s_qid, s_bid in zip(q_with_base["qid"][:100].to_list(), q_with_base["base_id"][:100].to_list()):
        if "_".join(s_qid.split("_")[:-1]) != s_bid:
            raise AssertionError(f"base_id split mismatch on {s_qid}: {s_bid}")

    if max_base_impressions is not None:
        keep_bases = q_with_base["base_id"].unique(maintain_order=True).head(int(max_base_impressions))
        keep_df = pl.DataFrame({"base_id": keep_bases})
        q_with_base = q_with_base.join(keep_df, on="base_id", how="inner")
        top_ranked_df = top_ranked_df.join(q_with_base.select(pl.col("qid").alias("query-id")), on="query-id", how="inner")
    else:
        keep_df = None

    # Verify 100% query coverage and exact top_ranked invariance per base_id
    tr_b = top_ranked_df.select(
        pl.col("query-id").cast(pl.String).alias("qid"),
        pl.col("corpus-ids").cast(pl.List(pl.String)).alias("corpus_ids"),
    ).with_columns(
        pl.col("qid").str.replace(r"_[^_]+$", "").alias("base_id")
    )
    if tr_b.height != q_with_base.height:
        raise AssertionError(f"top_ranked height {tr_b.height} != queries height {q_with_base.height}")
    max_tr_len = int(tr_b["corpus_ids"].list.len().max())
    if max_tr_len > int(task._top_k):
        raise AssertionError(f"MindSmallReranking max top_ranked len {max_tr_len} > top_k {task._top_k}")
    tr_inv = tr_b.with_columns(pl.col("corpus_ids").list.join("\x1f").alias("cstr")).group_by("base_id").agg(
        pl.col("cstr").n_unique().alias("nu")
    )
    if int((tr_inv["nu"] > 1).sum()) != 0:
        raise AssertionError("MindSmallReranking top_ranked varies across subqueries of the same base_id!")

    # Collapse top_ranked to 1 representative list per base_id & free multi-GB raw frames BEFORE scanning 97M qrels
    tr_rep = tr_b.group_by("base_id", maintain_order=False).agg(pl.col("corpus_ids").first().alias("corpus_ids"))
    n_total_input_rows = int(q_with_base.height + corpus_df.height)
    del top_ranked_df, tr_b, tr_inv, queries_df
    gc.collect()

    # Stream qrels lazily: verify exact base_id invariance across all rows (NULL-safe), then load 1 rep subquery/base_id
    sub_cnts_df = q_with_base.group_by("base_id").agg(
        pl.len().alias("n_sub"),
        pl.col("qid").last().alias("rep_qid"),
    )
    qr_lazy = pl.scan_parquet(str(mirror_dir / "data/test-*.parquet")).select(
        pl.col("query-id").cast(pl.String).alias("qid"),
        pl.col("corpus-id").cast(pl.String).alias("doc_id"),
        pl.col("score").cast(pl.Int32).alias("score"),
    ).with_columns(
        pl.col("qid").str.replace(r"_[^_]+$", "").alias("base_id")
    )
    if keep_df is not None:
        qr_lazy = qr_lazy.join(keep_df.lazy(), on="base_id", how="inner")
    qr_mismatch = (
        qr_lazy.group_by(["base_id", "doc_id", "score"])
        .len()
        .rename({"len": "cnt"})
        .join(sub_cnts_df.select(["base_id", "n_sub"]).lazy(), on="base_id", how="left")
        .filter((pl.col("cnt") != pl.col("n_sub")) | pl.col("n_sub").is_null())
        .select(pl.len())
        .collect()
        .item()
    )
    if int(qr_mismatch) != 0:
        raise AssertionError(f"MindSmallReranking qrels invariance violated ({qr_mismatch} mismatched rows)!")

    rep_qrels_df = (
        qr_lazy.join(sub_cnts_df.select([pl.col("rep_qid").alias("qid")]).lazy(), on="qid", how="inner")
        .select(["base_id", "doc_id", "score"])
        .collect()
    )
    new_qrels: dict[str, dict[str, int]] = {}
    for (bid,), grp in rep_qrels_df.group_by("base_id", maintain_order=False):
        dmap = dict(zip(grp["doc_id"].to_list(), grp["score"].to_list(), strict=True))
        if len(dmap) > 0:
            new_qrels[str(bid)] = dmap

    # Build corpus mapping
    corpus_ids = corpus_df["_id"].cast(pl.String).to_list()
    corpus_texts = corpus_df["text"].cast(pl.String).to_list()
    doc_id_to_idx = {did: i for i, did in enumerate(corpus_ids)}

    # Build deduplicated unique query text table & per-base_id unique query indices
    q_texts_all = q_with_base["text"].to_list()
    q_bases_all = q_with_base["base_id"].to_list()
    uniq_q_texts, q_inv = _dedup_strings(q_texts_all)
    base_to_qset: dict[str, set[int]] = defaultdict(set)
    for bid, uq in zip(q_bases_all, q_inv.tolist()):
        if bid in new_qrels:
            base_to_qset[bid].add(int(uq))

    # Build per-base_id candidate doc indices from 1 representative row per base_id (fail-closed!)
    base_ids: list[str] = []
    cand_doc_ids: dict[str, list[str]] = {}
    cand_doc_idx: dict[str, np.ndarray] = {}
    sub_q_uniq_idx: dict[str, np.ndarray] = {}
    for bid, cids in zip(tr_rep["base_id"].to_list(), tr_rep["corpus_ids"].to_list()):
        if bid not in new_qrels:
            continue
        if bid not in base_to_qset:
            raise AssertionError(f"MindSmallReranking base_id {bid} missing queries!")
        seen_d: set[str] = set()
        d_ids_clean: list[str] = []
        d_idx_clean: list[int] = []
        for did in cids:
            if did not in doc_id_to_idx:
                raise AssertionError(f"MindSmallReranking candidate doc_id {did} absent from corpus!")
            if did not in seen_d:
                seen_d.add(did)
                d_ids_clean.append(did)
                d_idx_clean.append(doc_id_to_idx[did])
        if not d_ids_clean:
            raise AssertionError(f"MindSmallReranking base_id {bid} has empty top_ranked candidate list!")
        base_ids.append(bid)
        cand_doc_ids[bid] = d_ids_clean
        cand_doc_idx[bid] = np.asarray(d_idx_clean, dtype=np.int32)
        sub_q_uniq_idx[bid] = np.asarray(sorted(base_to_qset[bid]), dtype=np.int32)

    if len(base_ids) != len(new_qrels):
        raise AssertionError(f"MindSmallReranking base_ids ({len(base_ids)}) != new_qrels ({len(new_qrels)})")
    if max_base_impressions is None and len(base_ids) != 70938:
        raise AssertionError(f"Expected 70938 MindSmallReranking base impressions, got {len(base_ids)}")

    instruction = EMBEDDING_GEMMA_2_TASK_INSTRUCTIONS.get(task.metadata.name) or _task_type_instruction(task.metadata)
    fmt_queries = [f"task: {instruction} | query: {txt}" for txt in uniq_q_texts]
    # MTEB _corpus_to_dict applies .strip() on corpus text (not queries)
    fmt_docs = [f"task: {instruction} | query: {txt.strip()}" for txt in corpus_texts]
    return {
        "base_ids": base_ids,
        "new_qrels": {bid: new_qrels[bid] for bid in base_ids},
        "cand_doc_ids": cand_doc_ids,
        "cand_doc_idx": cand_doc_idx,
        "sub_q_uniq_idx": sub_q_uniq_idx,
        "fmt_queries": fmt_queries,
        "fmt_docs": fmt_docs,
        "n_total_input_rows": n_total_input_rows,
    }


def _score_mind_small_from_embeddings(
    task: Any,
    q_proj: np.ndarray,
    d_proj: np.ndarray,
    ms_index: dict[str, Any],
    *,
    device: str | torch.device = "cuda",
) -> tuple[Any, float]:
    """Compute exact official MindSmallReranking max_over_subqueries scores from unique query & corpus embeddings."""
    import torch.nn.functional as F
    from mteb._evaluators.retrieval_metrics import calculate_retrieval_scores, make_score_dict
    from mteb.results import TaskResult

    ts = time.time()
    with torch.no_grad():
        q_t = F.normalize(torch.from_numpy(np.ascontiguousarray(q_proj, dtype=np.float32)).to(device), p=2, dim=-1)
        d_t = F.normalize(torch.from_numpy(np.ascontiguousarray(d_proj, dtype=np.float32)).to(device), p=2, dim=-1)
        sim_mat = torch.matmul(q_t, d_t.T).cpu().numpy()
        del q_t, d_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_ids = ms_index["base_ids"]
    sub_q_uniq_idx = ms_index["sub_q_uniq_idx"]
    cand_doc_idx = ms_index["cand_doc_idx"]
    cand_doc_ids = ms_index["cand_doc_ids"]
    new_qrels = ms_index["new_qrels"]

    new_results: dict[str, dict[str, float]] = {}
    for bid in base_ids:
        q_idx = sub_q_uniq_idx[bid]
        d_idx = cand_doc_idx[bid]
        # Exact max over all subqueries of this impression for each top_ranked candidate doc
        sub_scores = sim_mat[q_idx][:, d_idx].max(axis=0)
        new_results[bid] = dict(zip(cand_doc_ids[bid], sub_scores.tolist(), strict=True))
    del sim_mat

    (
        _,
        ndcg,
        _map,
        recall,
        precision,
        naucs,
        mrr,
        naucs_mrr,
        hit_rate,
        classification,
    ) = calculate_retrieval_scores(new_results, new_qrels, task.k_values)
    base_sd = make_score_dict(
        ndcg=ndcg,
        _map=_map,
        recall=recall,
        precision=precision,
        naucs=naucs,
        mrr=mrr,
        naucs_mrr=naucs_mrr,
        hit_rate=hit_rate,
        task_scores={},
        classification=classification,
    )
    prefixed_sd = {"max_over_subqueries_" + k: v for k, v in base_sd.items()}
    prefixed_sd["main_score"] = prefixed_sd[task.metadata.main_score]
    tr = TaskResult.from_task_results(
        task=task,
        scores={"test": {"default": prefixed_sd}},
        evaluation_time=round(time.time() - ts, 4),
    )
    official_score = float(tr.get_score())
    if not np.isfinite(official_score):
        raise RuntimeError(f"Non-finite MindSmallReranking score: {official_score}")
    return tr, official_score


def _evaluate_mind_small_exact_4cell(
    model: Any,
    tokenizer: Any,
    task: Any,
    ms_index: dict[str, Any],
    axes: dict[str, np.ndarray],
    device: str | torch.device,
    *,
    model_tag: str,
    max_length: int = 4096,
    official_results_dir: Path | None = None,
) -> dict[str, Any]:
    """Encode unique MindSmallReranking queries + docs ONCE in 768-d fp32 & score all 4 cells in < 3 GB RAM."""
    t0 = time.time()
    tname = task.metadata.name
    ttype = task.metadata.type

    # Deduplicate jointly across queries + docs so shared headlines encode only ONCE
    all_fmt = ms_index["fmt_queries"] + ms_index["fmt_docs"]
    n_q = len(ms_index["fmt_queries"])
    uniq_all, inv_all = _dedup_strings(all_fmt)
    ts_enc = time.time()
    e768_all = encode_texts_fp32(
        model,
        tokenizer,
        uniq_all,
        device=device,
        max_length=max_length,
        max_tokens_per_batch=16384,
        max_batch_size=128,
        embed_dim=EG2_OUT_DIM,
        return_stats=False,
    )
    encode_sec = round(time.time() - ts_enc, 2)
    q_inv = inv_all[:n_q]
    d_inv = inv_all[n_q:]

    scores_out: dict[str, dict[str, float]] = {}
    try:
        for smode in EVAL_SPECTRAL_MODES:
            scores_out[smode] = {}
            for dkey, dim in EVAL_DIMS:
                proj_all = project_embeddings(
                    e768_all,
                    axes,
                    domain="doc",
                    dim=dim,
                    spectral_mode=smode,
                )
                q_proj = proj_all[q_inv]
                d_proj = proj_all[d_inv]
                tr, official_score = _score_mind_small_from_embeddings(
                    task, q_proj, d_proj, ms_index, device=device
                )
                scores_out[smode][dkey] = official_score
                if official_results_dir is not None:
                    cell_dir = official_results_dir / f"{model_tag}__{smode}__{dkey}"
                    cell_dir.mkdir(parents=True, exist_ok=True)
                    tr.to_disk(cell_dir / f"{tname}.json")
                del proj_all, q_proj, d_proj
                gc.collect()
    finally:
        del e768_all
        gc.collect()

    return {
        "task_name": tname,
        "category": ttype,
        "scores": scores_out,
        "splits": {"test": ["default"]},
        "encode_sec": encode_sec,
        "total_sec": round(time.time() - t0, 2),
        "input_rows_first_pass": int(ms_index["n_total_input_rows"]),
        "unique_rows_encoded": len(uniq_all),
        "cache_misses_first_pass": 1,
        "cache_hits_replay": 3,
        "exact_base_impression_streaming": True,
    }


def _task_record_is_complete(rec: Any) -> bool:
    if not isinstance(rec, dict):
        return False
    for mkey in ("base", "lens1b"):
        mrec = rec.get(mkey)
        if not isinstance(mrec, dict):
            return False
        sc = mrec.get("scores")
        if not isinstance(sc, dict):
            return False
        for smode in EVAL_SPECTRAL_MODES:
            sdict = sc.get(smode)
            if not isinstance(sdict, dict):
                return False
            for dkey, _ in EVAL_DIMS:
                val = sdict.get(dkey)
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not np.isfinite(float(val)):
                    return False
    return True


def aggregate_mteb_eng_v2(
    per_task_records: dict[str, dict[str, Any]],
    expected_tasks: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """Compute exact official MTEB(eng, v2) Mean(Task), Mean(TaskType), 7 category means, and hybrid band_1 views."""
    expected_names = [n for n, _ in expected_tasks]
    missing = [n for n in expected_names if not _task_record_is_complete(per_task_records.get(n))]
    if missing:
        raise AssertionError(f"Cannot aggregate incomplete MTEB(eng, v2): missing {len(missing)} tasks ({missing[:5]})")

    cells = (
        ("base", "raw"),
        ("base", "band_1"),
        ("lens1b", "raw"),
        ("lens1b", "band_1"),
        ("lens1b", "band_1_ret_rerank_only"),
        ("lens1b", "band_1_ret_rerank_clust"),
    )
    summary: dict[str, dict[str, Any]] = {}
    for mkey, smode in cells:
        ckey = f"{mkey}__{smode}"
        summary[ckey] = {}
        for dkey, _ in EVAL_DIMS:
            by_cat: dict[str, list[float]] = defaultdict(list)
            all_scores: list[float] = []
            per_task_flat: dict[str, float] = {}
            for tname, cat in expected_tasks:
                rec = per_task_records[tname][mkey]
                if smode == "band_1_ret_rerank_only":
                    use_s = "band_1" if cat in ("Retrieval", "Reranking") else "raw"
                elif smode == "band_1_ret_rerank_clust":
                    use_s = "band_1" if cat in ("Retrieval", "Reranking", "Clustering") else "raw"
                else:
                    use_s = smode
                sc = float(rec["scores"][use_s][dkey])
                by_cat[cat].append(sc)
                all_scores.append(sc)
                per_task_flat[tname] = sc
            cat_means = {cat: float(np.mean(vals)) for cat, vals in sorted(by_cat.items())}
            mean_task = float(np.mean(all_scores))
            mean_task_type = float(np.mean(list(cat_means.values())))
            summary[ckey][dkey] = {
                "mean_task": mean_task,
                "mean_task_type": mean_task_type,
                "category_means": cat_means,
                "per_task": per_task_flat,
            }

    deltas_vs_base: dict[str, dict[str, Any]] = {}
    for ckey in summary:
        if ckey == "base__raw":
            continue
        deltas_vs_base[ckey] = {}
        for dkey, _ in EVAL_DIMS:
            b = summary["base__raw"][dkey]
            c = summary[ckey][dkey]
            cat_d = {cat: c["category_means"][cat] - b["category_means"][cat] for cat in sorted(b["category_means"])}
            task_d = {t: c["per_task"][t] - b["per_task"][t] for t in expected_names}
            n_up = sum(1 for v in task_d.values() if v > 0.0)
            n_down = sum(1 for v in task_d.values() if v < 0.0)
            worst_5 = sorted(task_d.items(), key=lambda kv: kv[1])[:5]
            best_5 = sorted(task_d.items(), key=lambda kv: -kv[1])[:5]
            deltas_vs_base[ckey][dkey] = {
                "d_mean_task": c["mean_task"] - b["mean_task"],
                "d_mean_task_type": c["mean_task_type"] - b["mean_task_type"],
                "d_category_means": cat_d,
                "n_tasks_improved": n_up,
                "n_tasks_regressed": n_down,
                "best_5_tasks": [[t, float(v)] for t, v in best_5],
                "worst_5_tasks": [[t, float(v)] for t, v in worst_5],
            }

    return {"cells": summary, "deltas_vs_base_raw": deltas_vs_base}


def run_self_test(
    model_dir: Path,
    seed307_dir: Path,
    adapter_path: Path,
    mind_small_mirror_dir: Path,
    device: str,
    max_length: int = 4096,
) -> dict[str, Any]:
    """Fast GPU verification (run AFTER --mode prefetch when offline!) on BIOSSES + SummEval + dedup/doc checks."""
    t0 = time.time()
    assert_rosters_disjoint()
    gpu_info = check_gpu_power_cap(300.0)

    # 1. Verify _dedup_strings exactness & order preservation
    sample_dups = ["alpha", "beta", "alpha", "gamma", "beta", "alpha"]
    u_txt, inv = _dedup_strings(sample_dups)
    assert u_txt == ["alpha", "beta", "gamma"]
    assert [u_txt[int(i)] for i in inv] == sample_dups

    axes, axes_sha = load_verified_oos_axes(seed307_dir)
    _ckpt, dense_map, adapter_sha = load_r16_adapter_dense(adapter_path)
    ck_wo = torch.load(adapter_path, map_location="cpu", weights_only=True)
    assert ck_wo["schema_version"] == "bet2_eg2_lens1_r16_adapter_v1"
    del ck_wo

    bench = mteb.get_benchmark(BENCHMARK_NAME)
    assert len(bench.tasks) == 41, f"Expected 41 tasks, got {len(bench.tasks)}"
    tiny_tasks = [t for t in bench.tasks if t.metadata.name in ("BIOSSES", "SummEvalSummarization.v2")]
    assert len(tiny_tasks) == 2

    # 1b. Verify offline MindSmallReranking test-only mirror SHA manifest & corpus/test offline loading
    mind_mirror_info = _verify_mind_small_mirror(mind_small_mirror_dir)
    from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset
    ms_cfgs = set(get_dataset_config_names(str(mind_small_mirror_dir), None))
    assert ms_cfgs == {"corpus", "default", "queries", "top_ranked"}, f"Unexpected mirror configs: {ms_cfgs}"
    for cfg in sorted(ms_cfgs):
        assert get_dataset_split_names(str(mind_small_mirror_dir), revision=None, config_name=cfg) == ["test"]
    ms_corpus = load_dataset(str(mind_small_mirror_dir), "corpus", split="test", revision=None)
    assert len(ms_corpus) == 5277, f"Expected 5277 MindSmallReranking corpus rows, got {len(ms_corpus)}"
    del ms_corpus

    # 2. Verify Retrieval document vs query prompt formatting matches Google EmbeddingGemma2Wrapper
    ret_task = next(t for t in bench.tasks if t.metadata.name == "ArguAna")
    dummy_doc_loader = [{"text": ["x", "y"], "title": ["My Title", ""], "body": ["Doc body 1", "Doc body 2"]}]
    fmt_docs, dom_doc, _ = DedupCachingEG2SpectralMTEBAdapter.format_inputs(
        dummy_doc_loader, ret_task.metadata, PromptType.document  # type: ignore[arg-type]
    )
    assert dom_doc == "doc" and fmt_docs == ["title: My Title | text: Doc body 1", "title: none | text: Doc body 2"]
    dummy_q_loader = [{"text": ["Claim 1"]}]
    fmt_qs, dom_q, _ = DedupCachingEG2SpectralMTEBAdapter.format_inputs(
        dummy_q_loader, ret_task.metadata, PromptType.query  # type: ignore[arg-type]
    )
    assert dom_q == "doc" and fmt_qs == ["task: fact checking | query: Claim 1"]

    model, tokenizer, _cfg, _meta = load_eg2_text_fp32(model_dir, device=device, verify_sha=True)
    prot_snaps = snapshot_protected_weights(model)

    # 3. Verify deduplicating adapter yields exact match against un-deduplicated encode on duplicated batch
    dup_loader = [{"text": ["The cat sat on the mat.", "A quick brown fox.", "The cat sat on the mat."]}]
    biosses_task = next(t for t in tiny_tasks if t.metadata.name == "BIOSSES")
    cache_dup: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    ad_raw = DedupCachingEG2SpectralMTEBAdapter(
        model, tokenizer, cache_dup, axes, device=device, embed_dim=768, spectral_mode="raw", max_length=max_length
    )
    e_dup = ad_raw.encode(dup_loader, task_metadata=biosses_task.metadata, hf_split="test", hf_subset="default")  # type: ignore[arg-type]
    assert ad_raw.total_input_rows == 3 and ad_raw.total_unique_encoded == 2
    assert float(np.max(np.abs(e_dup[0] - e_dup[2]))) == 0.0
    ad_b1 = DedupCachingEG2SpectralMTEBAdapter(
        model, tokenizer, cache_dup, axes, device=device, embed_dim=256, spectral_mode="band_1", max_length=max_length
    )
    e_dup_b1 = ad_b1.encode(dup_loader, task_metadata=biosses_task.metadata, hf_split="test", hf_subset="default")  # type: ignore[arg-type]
    assert ad_b1.cache_hits == 1 and ad_b1.cache_misses == 0
    assert float(np.max(np.abs(e_dup_b1[0] - e_dup_b1[2]))) == 0.0
    del ad_raw, ad_b1
    cache_dup.clear()

    # 4. Run full 2-task end-to-end Base vs Lens 1b preload -> evaluate -> unload -> resume round-trip
    per_task: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for task in tiny_tasks:
            tname = task.metadata.name
            task.load_data()
            try:
                b_rec = _evaluate_single_task_4cell(
                    model, tokenizer, task, axes, device,
                    model_tag="base", max_length=max_length, official_results_dir=td_p,
                )
                saved = apply_deltas_temporarily(model, dense_map)
                try:
                    prot_diff = assert_protected_weights_untouched(model, prot_snaps)
                    l_rec = _evaluate_single_task_4cell(
                        model, tokenizer, task, axes, device,
                        model_tag="lens1b", max_length=max_length, official_results_dir=td_p,
                    )
                finally:
                    revert_deltas(model, saved)
                    del saved
            finally:
                task.unload_data()
                gc.collect()
            assert prot_diff == 0.0
            per_task[tname] = {"base": b_rec, "lens1b": l_rec}
            assert _task_record_is_complete(per_task[tname])
            assert (td_p / "lens1b__band_1__d768" / f"{tname}.json").exists()

        agg = aggregate_mteb_eng_v2(per_task, [(t.metadata.name, t.metadata.type) for t in tiny_tasks])
        prog_p = td_p / "progress.json"
        save_json_atomic(prog_p, {"per_task": per_task})
        reloaded = json.loads(prog_p.read_text(encoding="utf-8"))
        assert set(reloaded["per_task"].keys()) == {"BIOSSES", "SummEvalSummarization.v2"}

    # 5. End-to-end exact parity proof: unmodified mteb.evaluate() vs _evaluate_mind_small_exact_4cell on 30 impressions!
    import polars as pl
    from datasets import Dataset
    from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
    from mteb.tasks.reranking.eng.mind_small_reranking import MindSmallReranking

    ms_task_ref = MindSmallReranking()
    ms_sub_idx = _load_mind_small_collapsed_index(mind_small_mirror_dir, ms_task_ref, max_base_impressions=30)
    keep_base_set = set(ms_sub_idx["base_ids"])
    c_df = pl.read_parquet(str(mind_small_mirror_dir / "corpus/test-*.parquet"))
    q_df = pl.read_parquet(str(mind_small_mirror_dir / "queries/test-*.parquet")).with_columns(
        pl.col("_id").cast(pl.String).str.replace(r"_[^_]+$", "").alias("base_id")
    ).filter(pl.col("base_id").is_in(list(keep_base_set)))
    tr_df = pl.read_parquet(str(mind_small_mirror_dir / "top_ranked/test-*.parquet")).join(
        q_df.select(pl.col("_id").cast(pl.String).alias("query-id")), on="query-id", how="inner"
    )
    q_ids_sub = q_df["_id"].cast(pl.String).to_list()
    q_bases_sub = q_df["base_id"].to_list()
    # Expand exact base qrels back to every subquery to feed unmodified mteb.evaluate()
    sub_qrels_raw = {qid: dict(ms_sub_idx["new_qrels"][bid]) for qid, bid in zip(q_ids_sub, q_bases_sub)}
    sub_tr_raw = dict(zip(tr_df["query-id"].cast(pl.String).to_list(), tr_df["corpus-ids"].to_list(), strict=True))
    ms_task_ref.dataset = {
        "default": {
            "test": RetrievalSplitData(
                corpus=Dataset.from_dict({
                    "id": c_df["_id"].cast(pl.String).to_list(),
                    "text": c_df["text"].cast(pl.String).to_list(),
                    "title": c_df["title"].fill_null("").cast(pl.String).to_list(),
                }),
                queries=Dataset.from_dict({
                    "id": q_ids_sub,
                    "text": q_df["text"].cast(pl.String).to_list(),
                }),
                relevant_docs=sub_qrels_raw,
                top_ranked=sub_tr_raw,
            )
        }
    }
    ms_task_ref.data_loaded = True
    ms_official_rec = _evaluate_single_task_4cell(
        model, tokenizer, ms_task_ref, axes, device, model_tag="base", max_length=max_length, official_results_dir=None
    )
    ms_task_ref.unload_data()
    ms_stream_rec = _evaluate_mind_small_exact_4cell(
        model, tokenizer, ms_task_ref, ms_sub_idx, axes, device, model_tag="base", max_length=max_length, official_results_dir=None
    )
    ms_max_parity_diff = 0.0
    for smode in EVAL_SPECTRAL_MODES:
        for dkey, _ in EVAL_DIMS:
            diff_v = abs(ms_official_rec["scores"][smode][dkey] - ms_stream_rec["scores"][smode][dkey])
            ms_max_parity_diff = max(ms_max_parity_diff, diff_v)
            if diff_v >= 1e-6:
                raise AssertionError(
                    f"MindSmallReranking exact streaming parity FAILED on {smode}/{dkey}: "
                    f"official={ms_official_rec['scores'][smode][dkey]} vs stream={ms_stream_rec['scores'][smode][dkey]} (diff={diff_v})"
                )
    del ms_sub_idx, c_df, q_df, tr_df, sub_qrels_raw, sub_tr_raw, ms_task_ref

    payload = {
        "mode": "self_test",
        "gpu_info": gpu_info,
        "adapter_sha256": adapter_sha,
        "oos_axes_sha256": axes_sha,
        "mind_small_mirror_manifest_sha256": mind_mirror_info["manifest_sha256"],
        "mind_small_offline_corpus_ok": True,
        "mind_small_30imp_4cell_max_parity_diff": ms_max_parity_diff,
        "max_length": max_length,
        "protected_and_emb_proj_max_diff": 0.0,
        "dedup_exact_zero_diff": True,
        "retrieval_prompt_parity_ok": True,
        "tiny_2task_base_d768": agg["cells"]["base__raw"]["d768"]["mean_task"],
        "tiny_2task_lens1b_b1_d768": agg["cells"]["lens1b__band_1"]["d768"]["mean_task"],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    payload["leak_check"] = assert_no_raw_text_or_path_leaks(payload)
    del dense_map, prot_snaps, model, tokenizer
    gc.collect()
    post_mb = clear_cuda_cache_and_assert_vram(32.0)
    payload["post_vram_mb"] = post_mb
    payload["self_test_passed"] = True
    return payload


def run_full_mteb_eng_v2(
    model_dir: Path,
    seed307_dir: Path,
    adapter_path: Path,
    mind_small_mirror_dir: Path,
    progress_json: Path,
    out_json: Path,
    official_results_dir: Path,
    device: str,
    max_length: int = 4096,
) -> dict[str, Any]:
    t0 = time.time()
    assert_rosters_disjoint()
    gpu_info = check_gpu_power_cap(300.0)
    print(f"[Full-MTEB-eng-v2] GPU verified: {gpu_info}", flush=True)

    axes, axes_sha = load_verified_oos_axes(seed307_dir)
    ckpt, dense_map, adapter_sha = load_r16_adapter_dense(adapter_path)
    mind_small_mirror_info = _verify_mind_small_mirror(mind_small_mirror_dir)
    ck_wo = torch.load(adapter_path, map_location="cpu", weights_only=True)
    assert ck_wo["schema_version"] == "bet2_eg2_lens1_r16_adapter_v1"
    del ck_wo

    bench = mteb.get_benchmark(BENCHMARK_NAME)
    tasks_orig = list(bench.tasks)
    if len(tasks_orig) != 41:
        raise AssertionError(f"Expected 41 tasks in {BENCHMARK_NAME}, got {len(tasks_orig)}")
    expected_tasks = [(t.metadata.name, t.metadata.type) for t in tasks_orig]
    tasks_ordered = sorted(tasks_orig, key=lambda t: (_estimate_task_weight(t), t.metadata.name))

    # Load resumable progress strictly matching benchmark + weights + adapter + axes + max_length
    per_task: dict[str, dict[str, Any]] = {}
    if progress_json.exists():
        prev = json.loads(progress_json.read_text(encoding="utf-8"))
        if (
            prev.get("benchmark") == BENCHMARK_NAME
            and prev.get("weights_sha256") == EG2_WT_SHA256
            and prev.get("adapter_sha256") == adapter_sha
            and prev.get("oos_axes_sha256") == axes_sha
            and prev.get("max_length") == max_length
        ):
            for k, v in prev.get("per_task", {}).items():
                if _task_record_is_complete(v):
                    per_task[k] = v
            print(f"[Full-MTEB-eng-v2] Resuming from {len(per_task)}/41 completed tasks in {progress_json.name}", flush=True)
        else:
            _backup_if_exists(progress_json)

    model, tokenizer, _cfg, _meta = load_eg2_text_fp32(model_dir, device=device, verify_sha=True)
    prot_snaps = snapshot_protected_weights(model)

    # Always verify 0.0 protected/emb_proj diff upfront (even on a 41/41 resume!)
    saved0 = apply_deltas_temporarily(model, dense_map)
    try:
        max_prot_diff = assert_protected_weights_untouched(model, prot_snaps)
    finally:
        revert_deltas(model, saved0)
        del saved0

    for idx, task in enumerate(tasks_ordered, 1):
        tname = task.metadata.name
        ttype = task.metadata.type
        if _task_record_is_complete(per_task.get(tname)):
            print(f"[{idx:2d}/41 SKIP-DONE] {ttype:18s} {tname}", flush=True)
            continue

        if tname == MIND_SMALL_TASK_NAME:
            # Exact base-impression streaming evaluator (< 3 GB RAM, proven < 1e-6 vs official mteb.evaluate in self_test)
            ms_index = _load_mind_small_collapsed_index(mind_small_mirror_dir, task)
            try:
                b_rec = _evaluate_mind_small_exact_4cell(
                    model,
                    tokenizer,
                    task,
                    ms_index,
                    axes,
                    device,
                    model_tag="base",
                    max_length=max_length,
                    official_results_dir=official_results_dir,
                )
                saved = apply_deltas_temporarily(model, dense_map)
                try:
                    pdiff = assert_protected_weights_untouched(model, prot_snaps)
                    max_prot_diff = max(max_prot_diff, pdiff)
                    l_rec = _evaluate_mind_small_exact_4cell(
                        model,
                        tokenizer,
                        task,
                        ms_index,
                        axes,
                        device,
                        model_tag="lens1b",
                        max_length=max_length,
                        official_results_dir=official_results_dir,
                    )
                finally:
                    revert_deltas(model, saved)
                    del saved
            finally:
                del ms_index
                gc.collect()
                torch.cuda.empty_cache()
        else:
            # Preload task ONCE for both Base and Lens 1b-Nat (avoids 8x redundant disk/Polars reloads!)
            _load_task_data_safe(task, mind_small_mirror_dir, allow_download=False)
            try:
                b_rec = _evaluate_single_task_4cell(
                    model,
                    tokenizer,
                    task,
                    axes,
                    device,
                    model_tag="base",
                    max_length=max_length,
                    official_results_dir=official_results_dir,
                )
                saved = apply_deltas_temporarily(model, dense_map)
                try:
                    pdiff = assert_protected_weights_untouched(model, prot_snaps)
                    max_prot_diff = max(max_prot_diff, pdiff)
                    l_rec = _evaluate_single_task_4cell(
                        model,
                        tokenizer,
                        task,
                        axes,
                        device,
                        model_tag="lens1b",
                        max_length=max_length,
                        official_results_dir=official_results_dir,
                    )
                finally:
                    revert_deltas(model, saved)
                    del saved
            finally:
                task.unload_data()
                gc.collect()
                torch.cuda.empty_cache()

        per_task[tname] = {"base": b_rec, "lens1b": l_rec}
        save_json_atomic(
            progress_json,
            {
                "benchmark": BENCHMARK_NAME,
                "weights_sha256": EG2_WT_SHA256,
                "adapter_sha256": adapter_sha,
                "oos_axes_sha256": axes_sha,
                "max_length": max_length,
                "zero_text_stored": True,
                "completed_count": len(per_task),
                "per_task": per_task,
            },
        )
        b7 = b_rec["scores"]["raw"]["d768"]
        l7_raw = l_rec["scores"]["raw"]["d768"]
        l7_b1 = l_rec["scores"]["band_1"]["d768"]
        b2 = b_rec["scores"]["raw"]["mrl256"]
        l2_b1 = l_rec["scores"]["band_1"]["mrl256"]
        print(
            f"[{idx:2d}/41] {ttype:18s} {tname:40s} | "
            f"d768: base={b7:.4f} raw={l7_raw:.4f}({(l7_raw-b7)*100:+.2f}) b1={l7_b1:.4f}({(l7_b1-b7)*100:+.2f}) | "
            f"mrl256: base={b2:.4f} b1={l2_b1:.4f}({(l2_b1-b2)*100:+.2f}) | "
            f"uniq={b_rec['unique_rows_encoded']}/{b_rec['input_rows_first_pass']} t={b_rec['total_sec']+l_rec['total_sec']:.1f}s",
            flush=True,
        )

    agg = aggregate_mteb_eng_v2(per_task, expected_tasks)
    del dense_map, prot_snaps, model, tokenizer
    gc.collect()
    post_mb = clear_cuda_cache_and_assert_vram(32.0)

    rep = {
        "experiment": "bet2_eg2_phase1b_full_mteb_eng_v2",
        "benchmark": BENCHMARK_NAME,
        "n_tasks": 41,
        "zero_text_stored": True,
        "gpu_info": gpu_info,
        "post_vram_mb": post_mb,
        "elapsed_total_sec": round(time.time() - t0, 2),
        "verified_inputs": {
            "weights_sha256": EG2_WT_SHA256,
            "model_revision": EG2_REVISION,
            "adapter_filename": adapter_path.name,
            "adapter_sha256": adapter_sha,
            "adapter_tag": ckpt.get("tag"),
            "adapter_n_heads": len(ckpt["target_heads"]),
            "adapter_target_heads": list(ckpt["target_heads"]),
            "protected_stayout_10": list(PROTECTED_STAYOUT_10),
            "protected_and_emb_proj_max_diff": max_prot_diff,
            "oos_axes_sha256": axes_sha,
            "mind_small_test_only_mirror": mind_small_mirror_info,
            "spectral_domain_routing": {
                "V_doc": ["Retrieval", "Any2AnyRetrieval", "Reranking"],
                "V_sts": ["STS", "PairClassification", "Classification", "Clustering", "Summarization"],
            },
            "max_length": max_length,
            "dtype": "float32_tf32_off",
        },
        "google_official_published_anchors": GOOGLE_OFFICIAL_MTEB_ENG_V2,
        "leaderboard_summary": agg,
        "per_task_records": per_task,
    }
    rep["leak_check"] = assert_no_raw_text_or_path_leaks(rep)
    _backup_if_exists(out_json)
    save_json_atomic(out_json, rep)

    for dkey in ("d768", "mrl256"):
        b_mt = agg["cells"]["base__raw"][dkey]["mean_task"]
        b_mtt = agg["cells"]["base__raw"][dkey]["mean_task_type"]
        l1_mt = agg["cells"]["lens1b__band_1"][dkey]["mean_task"]
        l1_mtt = agg["cells"]["lens1b__band_1"][dkey]["mean_task_type"]
        lr_mt = agg["cells"]["lens1b__raw"][dkey]["mean_task"]
        lh_mt = agg["cells"]["lens1b__band_1_ret_rerank_only"][dkey]["mean_task"]
        print(
            f"[FINAL {BENCHMARK_NAME} {dkey}] "
            f"Base={b_mt*100:.2f} (Type={b_mtt*100:.2f}, Google={GOOGLE_OFFICIAL_MTEB_ENG_V2[dkey]*100:.2f}) | "
            f"Lens1b_raw={lr_mt*100:.2f} ({(lr_mt-b_mt)*100:+.2f}) | "
            f"Lens1b+b1={l1_mt*100:.2f} ({(l1_mt-b_mt)*100:+.2f}, Type={l1_mtt*100:.2f} {(l1_mtt-b_mtt)*100:+.2f}) | "
            f"Lens1b+b1_retOnly={lh_mt*100:.2f} ({(lh_mt-b_mt)*100:+.2f})",
            flush=True,
        )
    return rep


def main() -> None:
    parser = argparse.ArgumentParser(description="Bet 2 Full Official HF MTEB(eng, v2) 41-Task Before-vs-After")
    parser.add_argument("--mode", choices=("prefetch", "self_test", "run"), required=True)
    parser.add_argument("--model_dir", type=Path, default=EG2_DEFAULT_LOCAL_DIR)
    parser.add_argument("--parquet_dir", type=Path, default=EG2_DEFAULT_PARQUET_DIR)
    parser.add_argument("--dolly_parquet", type=Path, default=DEFAULT_DOLLY_PARQUET)
    parser.add_argument("--seed307_dir", type=Path, default=DEFAULT_SEED307_DIR)
    parser.add_argument("--adapter_path", type=Path, default=DEFAULT_FLAGSHIP_ADAPTER)
    parser.add_argument("--mind_small_mirror_dir", type=Path, default=DEFAULT_MIND_SMALL_MIRROR_DIR)
    parser.add_argument("--progress_json", type=Path, default=DEFAULT_PROGRESS_JSON)
    parser.add_argument("--out_json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--audit_json", type=Path, default=Path("reports/bet2_eg2_mteb_eng_v2_prefetch_audit.json"))
    parser.add_argument("--official_results_dir", type=Path, default=DEFAULT_OFFICIAL_RESULTS_DIR)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    enforce_tf32_off()
    if args.mode == "prefetch":
        run_prefetch_and_audit(
            args.parquet_dir,
            args.dolly_parquet,
            args.seed307_dir,
            args.mind_small_mirror_dir,
            args.audit_json,
        )
        return
    if args.mode == "self_test":
        res = run_self_test(
            args.model_dir,
            args.seed307_dir,
            args.adapter_path,
            args.mind_small_mirror_dir,
            args.device,
            max_length=args.max_length,
        )
        print("SELF_TEST_PASSED:", res["self_test_passed"])
        print("PARITY:", {k: v for k, v in res.items() if k not in ("gpu_info", "leak_check")})
        return
    run_full_mteb_eng_v2(
        args.model_dir,
        args.seed307_dir,
        args.adapter_path,
        args.mind_small_mirror_dir,
        args.progress_json,
        args.out_json,
        args.official_results_dir,
        args.device,
        max_length=args.max_length,
    )


if __name__ == "__main__":
    main()
