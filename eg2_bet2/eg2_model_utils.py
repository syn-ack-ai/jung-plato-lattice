"""Shared verified utilities for Bet 2: google/embeddinggemma-2 (270M text backbone).

Enforces:
- Exact pinned SHA-256 verification of embeddinggemma-2/model.safetensors
- Text-only AutoModel loader (vision_config=None, audio_config=None) in strict fp32
- TF32 disabled globally (torch.backends.cuda.matmul.allow_tf32 = False)
- Dynamic token-budget length-sorted batching with exact order restoration
- Official Google EmbeddingGemma-2 MTEB 2.28.4 per-task prompt adapter (768-d & mrl256)
- Hardware safety guards (<= 300 W GPU cap check, <= 32 MB post-run VRAM assertion)
- Zero raw text stored in any output structure (zero_text_stored = True)
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_implementations.google_embeddinggemma import (
    EMBEDDING_GEMMA_2_TASK_INSTRUCTIONS,
    _task_type_instruction,
    embedding_gemma_2 as OFFICIAL_EG2_META,
)
from mteb.types import Array, BatchedInput, PromptType
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer

EG2_MODEL_ID = "google/embeddinggemma-2"
EG2_REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
EG2_WT_SHA256 = "197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79"
EG2_DEFAULT_LOCAL_DIR = Path(
    os.environ.get(
        "EG2_PINNED_DIR",
        str(Path.home() / "systemone" / "saved_livesync_ckpts" / "eg2_pinned" / "embeddinggemma-2"),
    )
)
EG2_DEFAULT_PARQUET_DIR = Path(
    os.environ.get(
        "EG2_PARQUET_DIR",
        str(Path.home() / "systemone" / "saved_livesync_ckpts" / "eg2_pinned" / "eval_parquets"),
    )
)

PROMPT_SEARCH_QUERY = "task: search result | query: "
PROMPT_FACT_QUERY = "task: fact checking | query: "
PROMPT_QA_QUERY = "task: question answering | query: "
PROMPT_STS = "task: sentence similarity | query: "
PROMPT_DOCUMENT_NONE = "title: none | text: "

EG2_OUT_DIM = 768
MRL_DIM = 256


def enforce_tf32_off() -> None:
    """Disable TF32 on CUDA matmul and cuDNN for strict fp32 reproducibility."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def check_gpu_power_cap(max_watts: float = 300.0) -> dict[str, Any]:
    """Refuse GPU work if nvidia-smi power.limit exceeds max_watts."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,power.limit,power.draw,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    first = out.splitlines()[0]
    parts = [x.strip() for x in first.split(",")]
    name = parts[0]
    power_limit_w = float(parts[1])
    power_draw_w = float(parts[2])
    mem_used_mib = float(parts[3])
    if power_limit_w > max_watts + 1e-3:
        raise RuntimeError(
            f"REFUSED: GPU power.limit={power_limit_w:.2f} W exceeds cap {max_watts:.2f} W"
        )
    return {
        "gpu_name": name,
        "power_limit_w": power_limit_w,
        "power_draw_w": power_draw_w,
        "mem_used_mib": mem_used_mib,
    }


def clear_cuda_cache_and_assert_vram(max_post_mb: float = 32.0) -> float:
    """Release CUDA allocs + cuBLAS workspaces and verify allocated VRAM <= max_post_mb."""
    gc.collect()
    if not torch.cuda.is_available():
        return 0.0
    torch.cuda.synchronize()
    if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
        torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    alloc_mb = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
    if alloc_mb > max_post_mb:
        raise RuntimeError(
            f"Post-run CUDA allocated VRAM {alloc_mb:.2f} MB exceeds {max_post_mb:.2f} MB"
        )
    return float(alloc_mb)


def verify_eg2_weights_sha(model_dir: Path = EG2_DEFAULT_LOCAL_DIR) -> str:
    wt_path = model_dir / "model.safetensors"
    if not wt_path.exists():
        raise FileNotFoundError(f"Missing pinned weights file: {wt_path}")
    got = sha256_file(wt_path)
    if got != EG2_WT_SHA256:
        raise RuntimeError(
            f"SHA-256 mismatch for {wt_path.name}: got {got}, expected {EG2_WT_SHA256}"
        )
    return got


def load_eg2_text_fp32(
    model_dir: Path = EG2_DEFAULT_LOCAL_DIR,
    device: str | torch.device = "cuda",
    verify_sha: bool = True,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Load pinned google/embeddinggemma-2 text backbone in strict fp32."""
    enforce_tf32_off()
    wt_sha = verify_eg2_weights_sha(model_dir) if verify_sha else EG2_WT_SHA256

    cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    cfg.vision_config = None
    cfg.audio_config = None
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tokenizer.padding_side != "right":
        tokenizer.padding_side = "right"

    model = AutoModel.from_pretrained(
        model_dir,
        config=cfg,
        dtype=torch.float32,
        local_files_only=True,
    )
    model.requires_grad_(False)
    model.eval()
    model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    tc = cfg.text_config
    layer_meta = []
    for i, lay in enumerate(model.language_model.layers):
        plc = tc.per_layer_config[i]
        layer_meta.append(
            {
                "layer": i,
                "layer_type": str(tc.layer_types[i]),
                "num_heads": int(plc.num_attention_heads),
                "num_kv_heads": int(plc.num_key_value_heads),
                "head_dim": int(lay.self_attn.head_dim),
                "layer_scalar": float(lay.layer_scalar.detach().cpu().item()),
            }
        )
    meta = {
        "model_id": EG2_MODEL_ID,
        "revision": EG2_REVISION,
        "weights_sha256": wt_sha,
        "dtype": "float32",
        "tf32_enabled": bool(torch.backends.cuda.matmul.allow_tf32),
        "n_params_text_only": int(n_params),
        "n_layers": len(layer_meta),
        "n_total_heads": sum(x["num_heads"] for x in layer_meta),
        "hidden_size": int(tc.hidden_size),
        "embedding_dim": int(model.language_model.embedding_projection.out_features),
        "layers": layer_meta,
    }
    return model, tokenizer, cfg, meta


def truncate_mrl_l2(emb: np.ndarray | torch.Tensor, dim: int) -> np.ndarray:
    """Slice first `dim` coordinates (Matryoshka MRL) and L2-normalize in fp32."""
    if isinstance(emb, torch.Tensor):
        x = emb.detach().to(torch.float32)
        if dim < x.shape[-1]:
            x = x[..., :dim]
        x = F.normalize(x, p=2, dim=-1)
        return x.cpu().numpy()
    arr = np.asarray(emb, dtype=np.float32)
    if dim < arr.shape[-1]:
        arr = arr[..., :dim]
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / np.maximum(norms, 1e-12)).astype(np.float32, copy=False)


def mean_pool_l2(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    embed_dim: int | None = None,
) -> torch.Tensor:
    """Mask-aware mean pool in fp32, optional MRL truncation, and L2 normalize."""
    h = last_hidden_state.to(torch.float32)
    mask = attention_mask.to(torch.float32).unsqueeze(-1)
    denom = mask.sum(dim=1).clamp(min=1e-9)
    pooled = (h * mask).sum(dim=1) / denom
    if embed_dim is not None and embed_dim < pooled.shape[-1]:
        pooled = pooled[:, :embed_dim]
    return F.normalize(pooled, p=2, dim=-1)


def build_length_sorted_batches(
    lengths: Sequence[int],
    max_tokens_per_batch: int = 16384,
    max_batch_size: int = 128,
) -> list[list[int]]:
    """Group indices sorted by descending length into bounded-token batches."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_max_len = 0
    for idx in order:
        l_i = max(1, int(lengths[idx]))
        cand_max = max(cur_max_len, l_i)
        if cur and (
            len(cur) >= max_batch_size or cand_max * (len(cur) + 1) > max_tokens_per_batch
        ):
            batches.append(cur)
            cur = [idx]
            cur_max_len = l_i
        else:
            cur.append(idx)
            cur_max_len = cand_max
    if cur:
        batches.append(cur)
    return batches


@torch.no_grad()
def encode_texts_fp32(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    device: str | torch.device = "cuda",
    max_length: int = 2048,
    max_tokens_per_batch: int = 16384,
    max_batch_size: int = 128,
    embed_dim: int = EG2_OUT_DIM,
    return_stats: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, int]]:
    """Encode strings in strict fp32 using dynamic token-budget length-sorted batches."""
    n = len(texts)
    if n == 0:
        empty = np.zeros((0, embed_dim), dtype=np.float32)
        return (
            (empty, {"n_texts": 0, "n_truncated": 0, "max_tok_len": 0, "max_raw_tok_len": 0})
            if return_stats
            else empty
        )

    # Tokenize with truncation=True so special-token templates (e.g. trailing <eos>)
    # match SentenceTransformer and Part B bit-for-bit even on sequences > max_length.
    trunc_ids_raw: list[list[int]] = tokenizer(
        list(texts),
        add_special_tokens=True,
        padding=False,
        truncation=True,
        max_length=max_length,
        return_attention_mask=False,
    )["input_ids"]
    trunc_ids: list[list[int]] = [
        ids if len(ids) > 0 else [int(tokenizer.bos_token_id or 2)]
        for ids in trunc_ids_raw
    ]
    n_truncated = 0
    max_raw_len = max(len(ids) for ids in trunc_ids)
    if return_stats:
        raw_ids: list[list[int]] = tokenizer(
            list(texts),
            add_special_tokens=True,
            padding=False,
            truncation=False,
            return_attention_mask=False,
        )["input_ids"]
        for ids in raw_ids:
            l_raw = len(ids)
            if l_raw > max_raw_len:
                max_raw_len = l_raw
            if l_raw > max_length:
                n_truncated += 1

    lengths = [len(ids) for ids in trunc_ids]
    batches = build_length_sorted_batches(
        lengths,
        max_tokens_per_batch=max_tokens_per_batch,
        max_batch_size=max_batch_size,
    )

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    out = np.empty((n, embed_dim), dtype=np.float32)
    for b_idx in batches:
        max_l = max(len(trunc_ids[i]) for i in b_idx)
        bs = len(b_idx)
        input_ids = torch.full((bs, max_l), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((bs, max_l), dtype=torch.long)
        for row_i, orig_i in enumerate(b_idx):
            seq = trunc_ids[orig_i]
            L = len(seq)
            input_ids[row_i, :L] = torch.tensor(seq, dtype=torch.long)
            attn_mask[row_i, :L] = 1
        input_ids = input_ids.to(device, non_blocking=True)
        attn_mask = attn_mask.to(device, non_blocking=True)
        res = model(input_ids=input_ids, attention_mask=attn_mask)
        emb = mean_pool_l2(res.last_hidden_state, attn_mask, embed_dim=embed_dim)
        out[b_idx] = emb.cpu().numpy()

    if return_stats:
        return out, {
            "n_texts": int(n),
            "n_truncated": int(n_truncated),
            "max_tok_len": int(min(max_raw_len, max_length)),
            "max_raw_tok_len": int(max_raw_len),
        }
    return out


class EG2LocalFP32MTEBAdapter(AbsEncoder):
    """Official-recipe strict-fp32 MTEB 2.28.4 adapter over our local EG2 AutoModel.

    Reproduces mteb's official google_embeddinggemma.EmbeddingGemma2Wrapper task
    instructions and title/body formatting verbatim, while running directly on the
    in-memory fp32 AutoModel so Before and After Q-row edits share an identical path.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        device: str | torch.device = "cuda",
        embed_dim: int = EG2_OUT_DIM,
        max_length: int = 4096,
        max_tokens_per_batch: int = 16384,
        max_batch_size: int = 128,
        run_tag: str = "eg2_base_fp32",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.embed_dim = int(embed_dim)
        self.max_length = int(max_length)
        self.max_tokens_per_batch = int(max_tokens_per_batch)
        self.max_batch_size = int(max_batch_size)
        self.prompt_audit: dict[str, dict[str, Any]] = {}
        self.mteb_model_meta = OFFICIAL_EG2_META.model_copy(
            update={
                "name": f"google/embeddinggemma-2-{run_tag}-d{self.embed_dim}",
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

        formatted: list[str] = []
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
                    formatted.append(f"title: {t_clean} | text: {b_clean}")
            else:
                for txt in texts:
                    formatted.append(f"task: {instruction} | query: {txt}")

        embs, stats = encode_texts_fp32(
            self.model,
            self.tokenizer,
            formatted,
            device=self.device,
            max_length=self.max_length,
            max_tokens_per_batch=self.max_tokens_per_batch,
            max_batch_size=self.max_batch_size,
            embed_dim=self.embed_dim,
            return_stats=True,
        )
        ptype_key = str(prompt_type.value) if prompt_type is not None else "none"
        audit_key = f"{name}::{hf_subset}::{ptype_key}"
        prev = self.prompt_audit.get(audit_key)
        if prev is None:
            self.prompt_audit[audit_key] = {
                "task": name,
                "task_type": str(task_metadata.type),
                "hf_split": str(hf_split),
                "hf_subset": str(hf_subset),
                "prompt_type": ptype_key,
                "is_document": bool(is_document),
                "instruction": str(instruction),
                "n_calls": 1,
                **stats,
            }
        else:
            prev["n_calls"] = int(prev["n_calls"]) + 1
            prev["n_texts"] = int(prev["n_texts"]) + int(stats["n_texts"])
            prev["n_truncated"] = int(prev["n_truncated"]) + int(stats["n_truncated"])
            prev["max_tok_len"] = max(int(prev["max_tok_len"]), int(stats["max_tok_len"]))
            prev["max_raw_tok_len"] = max(
                int(prev["max_raw_tok_len"]), int(stats["max_raw_tok_len"])
            )
        return embs


def assert_no_raw_text_or_path_leaks(obj: Any) -> dict[str, Any]:
    """Recursively verify zero raw text fields and zero forbidden path leaks."""
    forbidden_keys = {
        "sentence", "sentence1", "sentence2", "text", "query", "doc",
        "doc1", "doc2", "q1", "q2", "body", "prompt", "raw_text",
    }
    home_path_re = re.compile(r"(?:/Users/|/home/|/Volumes/)[A-Za-z0-9._-]+")
    bad_keys: list[str] = []
    bad_vals: list[str] = []

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                kl = str(k).lower()
                if kl in forbidden_keys:
                    bad_keys.append(f"{path}.{k}")
                _walk(v, f"{path}.{k}")
        elif isinstance(node, list):
            for idx, v in enumerate(node):
                _walk(v, f"{path}[{idx}]")
        elif isinstance(node, str):
            if home_path_re.search(node):
                bad_vals.append(f"{path}: contains local home/volume path")

    _walk(obj, "$")
    if bad_keys or bad_vals:
        raise RuntimeError(
            f"Leak audit FAILED! bad_keys={bad_keys[:5]}, bad_vals={bad_vals[:5]}"
        )
    return {"zero_text_stored": True, "zero_path_leaks": True}


def save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Validate leak-free payload and atomically write sorted JSON."""
    assert_no_raw_text_or_path_leaks(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)
