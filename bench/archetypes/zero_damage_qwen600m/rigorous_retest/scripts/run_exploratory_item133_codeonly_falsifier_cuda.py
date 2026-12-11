#!/usr/bin/env python3
"""
Exploratory Pre-Commit — Section 8.1 Second Falsifier: Code-Only / Non-Social-Text Models
on Locked Item 133 B3 (Role Figures) & B1 (Classic Mythic Motifs).

Authority:
  - Author approval (2026-12-04 ~15:06 PT) — initial pre-commit (55a8832).
  - Author's Reply (2026-12-04 ~15:25 PT) on 55a8832 — scoring-only additions logged strictly
    BEFORE any scored number is seen (locked falsifier rule and extraction unchanged):
      1. Deciding read: falsifier judged on each benchmark's registered primary read
         (B1: `word_mean`; B3: `clause_end`); the other read is reported as secondary.
      2. Reading competence (`--mode nll_competence`): report each model's mean per-token
         cross-entropy loss (nats/token, ppl, and tokenizer-invariant bits/byte) on the locked
         B3 stories, B1 stories, and neutral prose (`sec41`) passages beside its gains.
      3. Within-model & group secondary contrasts (stated strictly before any scored number):
         (a) Per code model: B1 `technical_mechanisms` vs `myth`, and B3 `office_workplace` vs
             `jung_figures`; `"social geometry specifically missing"` iff a code model's
             `technical_mechanisms` (B1) or `office_workplace` (B3) gain clears its `rand_init_2`
             control with CI > 0 while its B1 `myth` and B3 `jung_figures` gains do not.
         (b) `"Code-vocabulary leakage"` iff `pure_code_3` B3 gains concentrate in
             `office_workplace` and `belbin_team` (each clearing `rand_init_2` with CI > 0)
             while `jung_figures` does not.
      4. HF Spend: when `6b133e91...` (r2) finishes, report combined actual HF spend for
         `6b133354...`, `r2`, and this code-only run against the $22 cap.
Pre-committed STRICTLY BEFORE any scored number is seen. Zero training. Zero Mac jobs. Zero paper/ edits.

Scientific Scope & Honest Logic:
  Tests the Section 8.1 second falsifier ("if the same role geometry appeared in models trained
  on text with no human social life in it, the crystal image would lose its footing").
  - If strictly from-scratch pure-code models STILL reproduce B3 role geometry (or B1 myth plot
    geometry) well above untrained random-init transformers, that falsifies the Section 8.1
    crystal image (pointing to generic transformer contextual smoothing or code-comment cues).
  - If pure-code models drop near zero / random-init while size-matched prose base models remain
    clearly positive, the Jungian reading survives its second falsifier — while noting explicitly
    that the plain cultural-statistics skeptic also predicts a null without human social text
    (so a null rules out a generic-transformer artifact without splitting Jung from plain cultural
    statistics).
  - Caveat logged upfront: even pure source-code repositories contain English docstrings, comments,
    and identifier names; per-family (B3) and per-control-kind (B1: technical_mechanisms vs. myth)
    breakdowns are reported alongside the headline means to check for technical-register leakage.

Locked 7-Model Battery (all ungated, trust_remote_code=False, native transformers 5.18.0,
bf16, TF32 OFF, exact Item 84f/85 native BOS + PAD_GUARD):
  Pure from-scratch source-code-only (ZERO general web prose, ZERO Wikipedia, ZERO GitHub issues):
    1. codeparrot_1p5b          : codeparrot/codeparrot (1.5B, GPT-2, Python .py files only)
    2. santacoder_1p1b          : bigcode/gpt_bigcode-santacoder (1.1B, native GPTBigCode conversion
                                  of bigcode/santacoder, The Stack v1 Python/Java/JS source only)
    3. polycoder_2p7b           : NinedayWang/PolyCoder-2.7B (2.7B, GPT-NeoX, 12 prog. languages only)
  Larger from-scratch code-dominant companion (87% code + 13% tech markdown/SE, ZERO fiction/Wikipedia):
    4. deepseek_coder_6p7b_base : deepseek-ai/deepseek-coder-6.7b-base (6.7B, Llama; flagged for 13% tech docs)
  Untrained random-init negative controls (ZERO training tokens; contextual random-projection floor):
    5. polycoder_2p7b_randinit  : NinedayWang/PolyCoder-2.7B config + tokenizer, random init (seed=133810)
    6. qwen3_1p7b_randinit      : Qwen/Qwen3-1.7B-Base config + tokenizer, random init (seed=133811)
  Size-matched prose base positive control (controls for 1.1B-2.7B scale alongside qwen3_06b_base):
    7. qwen3_1p7b_base          : Qwen/Qwen3-1.7B-Base (1.7B, Qwen3, general web/prose base)

Locked Extraction Protocol (identical to Item 133 B3/B1):
  - Neutral-prose PCA-256 frame (`sec41_states_<mkey>.npz`): extracted on exact 3,598 passages of
    `bench/archetypes/fluent/plato/passages.jsonl` (SHA-256 `bddc080b...`) across all 6 registered
    depths (15/30/50/70/85/90%), both `clause_end` and `word_mean`.
  - B3 states (`item133_b3_states_<mkey>.npz`): exact 6,848 locked stories (`af130a9b`).
  - B1 states (`item133_b1_states_<mkey>.npz`): exact 2,615 locked stories (`e30722fe`).
  - Scoring (`--mode score`, CPU only): calls the exact committed `score_prereg_item133_b3_neural_cpu.py`
    (`817f951e`) and `score_prereg_item133_b1_neural_cpu.py` (`ea33acfb`) scoring functions with
    identical locked splits, 25-member word/char/static baselines, neutral PCA-256 projections,
    and 10,000-draw clustered bootstrap 95% & Bonferroni-4 98.75% CIs (including exact paired
    group-difference CIs for `pure_code_3 - rand_init_2` and `prose_1p7b - pure_code_3`).
  - Privacy Firewall: ZERO story text written to JSON, stdout, or logs.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

EXPECTED_PASSAGES_SHA256 = "bddc080b0e4c9084f34924135c3af6877584f178f1e6c2c4d33af74a6d160c60"
EXPECTED_B1_SHA256_PREFIX = "e30722fe"
EXPECTED_B3_SHA256_PREFIX = "af130a9b"
DEPTHS_6 = (15, 30, 50, 70, 85, 90)
MAX_LEN_CAP = 1024  # Covers 100% of B1/B3 stories (~100-250 tok) and passages (~70-300 tok); fits GPT-2 1024 ctx.

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "codeparrot_1p5b": {
        "hf_id": "codeparrot/codeparrot",
        "group": "pure_code_from_scratch",
        "trust_remote_code": False,
        "random_init_seed": None,
        "corpus_note": "Python .py source files only (zero web prose, zero Wikipedia, zero GitHub issues; contains inline Python comments/docstrings)",
    },
    "santacoder_1p1b": {
        "hf_id": "bigcode/gpt_bigcode-santacoder",
        "group": "pure_code_from_scratch",
        "trust_remote_code": False,
        "random_init_seed": None,
        "corpus_note": "Official native GPTBigCode conversion of bigcode/santacoder; The Stack v1 Python/Java/JS source files only (zero web prose, zero Wikipedia, zero GitHub issues; contains code comments/docstrings)",
    },
    "polycoder_2p7b": {
        "hf_id": "NinedayWang/PolyCoder-2.7B",
        "group": "pure_code_from_scratch",
        "trust_remote_code": False,
        "random_init_seed": None,
        "corpus_note": "12 programming languages from GitHub source files only (zero web prose, zero Wikipedia, zero GitHub issues; contains code comments)",
    },
    "deepseek_coder_6p7b_base": {
        "hf_id": "deepseek-ai/deepseek-coder-6.7b-base",
        "group": "code_dominant_companion",
        "trust_remote_code": False,
        "random_init_seed": None,
        "corpus_note": "From scratch 87% source code + 13% technical markdown/StackExchange (zero fiction/Wikipedia; flagged for 13% tech docs)",
    },
    "polycoder_2p7b_randinit": {
        "hf_id": "NinedayWang/PolyCoder-2.7B",
        "group": "random_init_control",
        "trust_remote_code": False,
        "random_init_seed": 133810,
        "corpus_note": "Untrained random initialization of PolyCoder-2.7B architecture + tokenizer (0 training tokens)",
    },
    "qwen3_1p7b_randinit": {
        "hf_id": "Qwen/Qwen3-1.7B-Base",
        "group": "random_init_control",
        "trust_remote_code": False,
        "random_init_seed": 133811,
        "corpus_note": "Untrained random initialization of Qwen3-1.7B-Base architecture + tokenizer (0 training tokens)",
    },
    "qwen3_1p7b_base": {
        "hf_id": "Qwen/Qwen3-1.7B-Base",
        "group": "prose_base_positive_control",
        "trust_remote_code": False,
        "random_init_seed": None,
        "corpus_note": "General web/prose base model (1.7B size-matched positive control for 1.1B-2.7B code-only models)",
    },
}

ALL_7_MODELS = tuple(MODEL_SPECS.keys())
PURE_CODE_3 = ("codeparrot_1p5b", "santacoder_1p1b", "polycoder_2p7b")
CODE_MODELS_4 = PURE_CODE_3 + ("deepseek_coder_6p7b_base",)
RAND_INIT_2 = ("polycoder_2p7b_randinit", "qwen3_1p7b_randinit")

DECIDING_PRIMARY_READS = {
    "b3_role_figures": "registered_clause_end",
    "b1_classic_myth": "registered_word_mean_primary",
}
SECONDARY_READS = {
    "b3_role_figures": "exploratory_companion_word_mean",
    "b1_classic_myth": "legacy_companion_clause_end",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def find_decoder_layers_and_embed_any(model: Any) -> tuple[Any, Any]:
    """Locate transformer decoder layer ModuleList and token embedding module across
    Llama/Qwen/Gemma/Mistral/OLMo, GPT-2/GPTBigCode (CodeParrot/SantaCoder), and GPT-NeoX (PolyCoder)."""
    # 1. Standard HF Llama/Qwen/Mistral/OLMo/Gemma3-4 text
    if hasattr(model, "model") and hasattr(model.model, "layers") and hasattr(model.model, "embed_tokens"):
        return model.model.layers, model.model.embed_tokens
    # 2. Multimodal wrapper (e.g. Gemma 4)
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        lm = model.model.language_model
        if hasattr(lm, "layers") and hasattr(lm, "embed_tokens"):
            return lm.layers, lm.embed_tokens
    # 3. GPT-2 / GPTBigCode (CodeParrot / SantaCoder)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h") and hasattr(model.transformer, "wte"):
        return model.transformer.h, model.transformer.wte
    # 4. GPT-NeoX (PolyCoder)
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers") and hasattr(model.gpt_neox, "embed_in"):
        return model.gpt_neox.layers, model.gpt_neox.embed_in
    raise RuntimeError(f"Unsupported architecture for layer/embed discovery: {type(model).__name__}")


def _load_model_bf16_any(spec: dict[str, Any], hf_token: str | None) -> tuple[Any, Any, str]:
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    repo_id = spec["hf_id"]
    trc = bool(spec["trust_remote_code"])
    rand_seed = spec["random_init_seed"]

    tok = AutoTokenizer.from_pretrained(repo_id, token=hf_token, trust_remote_code=trc)
    if tok.pad_token_id is None:
        eos = tok.eos_token_id
        tok.pad_token_id = int(eos) if isinstance(eos, int) else (int(eos[0]) if eos else 0)

    if rand_seed is not None:
        torch.manual_seed(int(rand_seed))
        np.random.seed(int(rand_seed))
        cfg = AutoConfig.from_pretrained(repo_id, token=hf_token, trust_remote_code=trc)
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=trc)
        model = model.to(device="cuda", dtype=torch.bfloat16)
        rev_sha = f"random_init_seed_{rand_seed}"
    else:
        try:
            rev_sha = str(HfApi(token=hf_token).model_info(repo_id).sha)
        except Exception:
            rev_sha = "unknown"
        model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            dtype=torch.bfloat16,
            device_map={"": 0},
            token=hf_token,
            trust_remote_code=trc,
        )
        if rev_sha == "unknown":
            rev_sha = str(getattr(model.config, "_commit_hash", "unknown"))
    model.eval()
    return model, tok, rev_sha


def _clear_hf_cache_repo(repo_id: str) -> None:
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    repo_dir = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}"
    if repo_dir.exists():
        shutil.rmtree(repo_dir, ignore_errors=True)
        print(f"[CACHE] Cleared {repo_dir.name}", flush=True)


def _sync_file(src: Path, dst_dir: Path | None) -> None:
    if dst_dir is None:
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst_dir / src.name)
    print(f"[SYNC] {src.name} ({src.stat().st_size/1e6:.2f} MB) -> {dst_dir / src.name}", flush=True)


def extract_battery(args: argparse.Namespace) -> None:
    import torch
    import extract_partb_108_109_110_111_113b_cuda as PB
    import extract_prereg_item133_b1_b3_cuda as EXT133

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    pass_sha = sha256_file(args.passages_jsonl)
    assert pass_sha == EXPECTED_PASSAGES_SHA256, f"passages.jsonl SHA mismatch: {pass_sha}"
    b1_sha = sha256_file(args.b1_jsonl)
    b3_sha = sha256_file(args.b3_jsonl)
    assert b1_sha.startswith(EXPECTED_B1_SHA256_PREFIX), f"B1 SHA mismatch: {b1_sha}"
    assert b3_sha.startswith(EXPECTED_B3_SHA256_PREFIX), f"B3 SHA mismatch: {b3_sha}"

    pass_rows = [json.loads(line) for line in args.passages_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(pass_rows) == 3598
    pass_texts = [str(r["text"]) for r in pass_rows]
    b1_texts, _ = EXT133._load_verified_stories(args.b1_jsonl, "b1")
    b3_texts, _ = EXT133._load_verified_stories(args.b3_jsonl, "b3")

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    out_root: Path = args.out_dir
    out_s41 = out_root / "sec41_states"
    out_b1 = out_root / "out_b1"
    out_b3 = out_root / "out_b3"
    for d in (out_s41, out_b1, out_b3):
        d.mkdir(parents=True, exist_ok=True)

    sync_root: Path | None = args.sync_dir
    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    for mk in model_keys:
        assert mk in MODEL_SPECS, f"Unknown model: {mk}"

    t0_all = time.time()
    summary_p = out_root / "codeonly_extract_summary.json"
    if sync_root is not None and (sync_root / summary_p.name).exists():
        summary = json.loads((sync_root / summary_p.name).read_text(encoding="utf-8"))
    else:
        summary = {
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "gpu_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "tf32_matmul": False,
            "tf32_cudnn": False,
            "passages_sha256": pass_sha,
            "b1_sha256": b1_sha,
            "b3_sha256": b3_sha,
            "models": {},
        }

    # Pre-check which repos are shared across multiple model keys (avoid re-downloading config/tok)
    for idx_m, mk in enumerate(model_keys):
        spec = MODEL_SPECS[mk]
        f_s41 = out_s41 / f"sec41_states_{mk}.npz"
        f_b1 = out_b1 / f"item133_b1_states_{mk}.npz"
        f_b3 = out_b3 / f"item133_b3_states_{mk}.npz"
        if sync_root is not None:
            done_in_sync = (
                (sync_root / "sec41_states" / f_s41.name).exists()
                and (sync_root / "out_b1" / f_b1.name).exists()
                and (sync_root / "out_b3" / f_b3.name).exists()
                and mk in summary.get("models", {})
            )
            if done_in_sync:
                print(f"[SKIP] {mk} already complete in sync dir", flush=True)
                continue

        tm0 = time.time()
        print(f"\n=== [{mk}] Loading {spec['hf_id']} (group={spec['group']}, rand_seed={spec['random_init_seed']}) ===", flush=True)
        model = tok = layers = emb_layer = None
        try:
            model, tok, rev_sha = _load_model_bf16_any(spec, hf_token)
            layers, emb_layer = find_decoder_layers_and_embed_any(model)
            max_pos = int(
                getattr(model.config, "max_position_embeddings", None)
                or getattr(model.config, "n_positions", None)
                or MAX_LEN_CAP
            )
            eff_max_len = min(MAX_LEN_CAP, max_pos)
            print(
                f"  [{mk}] cls={type(model).__name__} L={len(layers)} d={int(emb_layer.weight.shape[1])} "
                f"eff_max_len={eff_max_len} pad_id={tok.pad_token_id} rev={rev_sha[:16]}",
                flush=True,
            )

            # 1. Neutral prose sec41 frame (3,598 passages)
            t_s = time.time()
            seqs_s, tok_lens_s, emb_s, mean_s, last_s, word_s, clause_s, d2li = PB._extract_corpus_6depth(
                model, tok, layers, emb_layer, pass_texts, DEPTHS_6, batch_size=args.batch_size, max_len=eff_max_len,
            )
            bos_audit = PB._check_native_bos_84f_85(mk, tok, seqs_s)
            pack_s41: dict[str, Any] = {
                "tr_ok": np.ones(len(pass_texts), dtype=bool),
                "tr_emb_mean": emb_s.astype(np.float16),
                "tr_tok_lens": tok_lens_s,
            }
            for d in DEPTHS_6:
                pack_s41[f"tr_word_mean_{d}"] = word_s[d].astype(np.float16)
                pack_s41[f"tr_clause_end_{d}"] = clause_s[d].astype(np.float16)
                pack_s41[f"tr_story_{d}"] = mean_s[d].astype(np.float16)
            np.savez(f_s41, **pack_s41)
            print(
                f"  [{mk}] sec41 DONE ({time.time() - t_s:.1f}s, {f_s41.stat().st_size/1e6:.1f} MB, "
                f"bos={bos_audit['native_bos_status']})",
                flush=True,
            )

            # 2. B1 (2,615 stories)
            t_1 = time.time()
            seqs_1, tok_lens_1, emb_1, mean_1, last_1, word_1, clause_1, _ = PB._extract_corpus_6depth(
                model, tok, layers, emb_layer, b1_texts, DEPTHS_6, batch_size=args.batch_size, max_len=eff_max_len,
            )
            PB._check_native_bos_84f_85(mk, tok, seqs_1)
            pack_b1: dict[str, Any] = {"emb_mean": emb_1.astype(np.float16), "tok_lens": tok_lens_1}
            for d in DEPTHS_6:
                pack_b1[f"word_mean_d{d}"] = word_1[d].astype(np.float16)
                pack_b1[f"clause_end_d{d}"] = clause_1[d].astype(np.float16)
                pack_b1[f"mean_excl_tok0_d{d}"] = mean_1[d].astype(np.float16)
                pack_b1[f"last_token_d{d}"] = last_1[d].astype(np.float16)
            np.savez(f_b1, **pack_b1)
            print(f"  [{mk}] B1 DONE ({time.time() - t_1:.1f}s, {f_b1.stat().st_size/1e6:.1f} MB)", flush=True)

            # 3. B3 (6,848 stories)
            t_3 = time.time()
            seqs_3, tok_lens_3, emb_3, mean_3, last_3, word_3, clause_3, _ = PB._extract_corpus_6depth(
                model, tok, layers, emb_layer, b3_texts, DEPTHS_6, batch_size=args.batch_size, max_len=eff_max_len,
            )
            PB._check_native_bos_84f_85(mk, tok, seqs_3)
            pack_b3: dict[str, Any] = {"emb_mean": emb_3.astype(np.float16), "tok_lens": tok_lens_3}
            for d in DEPTHS_6:
                pack_b3[f"word_mean_d{d}"] = word_3[d].astype(np.float16)
                pack_b3[f"clause_end_d{d}"] = clause_3[d].astype(np.float16)
                pack_b3[f"mean_excl_tok0_d{d}"] = mean_3[d].astype(np.float16)
                pack_b3[f"last_token_d{d}"] = last_3[d].astype(np.float16)
            np.savez(f_b3, **pack_b3)
            print(f"  [{mk}] B3 DONE ({time.time() - t_3:.1f}s, {f_b3.stat().st_size/1e6:.1f} MB)", flush=True)

            rec = {
                "model_key": mk,
                "hf_id": spec["hf_id"],
                "model_class": type(model).__name__,
                "group": spec["group"],
                "corpus_note": spec["corpus_note"],
                "hf_revision_sha": rev_sha,
                "bos_audit": bos_audit,
                "n_layers": len(layers),
                "d_model": int(emb_layer.weight.shape[1]),
                "eff_max_len": eff_max_len,
                "depth_to_layer_idx": {str(k): int(v) for k, v in d2li.items()},
                "sec41_sha256": sha256_file(f_s41),
                "b1_sha256": sha256_file(f_b1),
                "b3_sha256": sha256_file(f_b3),
                "elapsed_sec": round(time.time() - tm0, 2),
            }
            summary["models"][mk] = rec
            if sync_root is not None:
                _sync_file(f_s41, sync_root / "sec41_states")
                _sync_file(f_b1, sync_root / "out_b1")
                _sync_file(f_b3, sync_root / "out_b3")
                f_s41.unlink(missing_ok=True)
                f_b1.unlink(missing_ok=True)
                f_b3.unlink(missing_ok=True)
        finally:
            model = None
            tok = None
            layers = None
            emb_layer = None
            gc.collect()
            torch.cuda.empty_cache()
            print(f"  [{mk}] VRAM allocated_gb={torch.cuda.memory_allocated()/1e9:.2f}", flush=True)
            if args.clear_cache and spec["random_init_seed"] is None:
                # Only clear if no remaining model uses this same repo_id
                rem_repos = {MODEL_SPECS[rm]["hf_id"] for rm in model_keys[idx_m + 1 :]}
                if spec["hf_id"] not in rem_repos:
                    _clear_hf_cache_repo(spec["hf_id"])

        summary["total_elapsed_sec"] = round(time.time() - t0_all, 2)
        summary["total_gpu_hours"] = round(summary["total_elapsed_sec"] / 3600.0, 4)
        summary_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if sync_root is not None:
            _sync_file(summary_p, sync_root)

    flag_p = out_root / "CODEONLY_EXTRACT_COMPLETE.flag"
    flag_p.write_text("OK\n", encoding="utf-8")
    if sync_root is not None:
        _sync_file(flag_p, sync_root)
    print(f"\n[CODEONLY_DONE] total_gpu_hours={summary['total_gpu_hours']:.4f}", flush=True)


def _aggregate_nll_subset(
    nll_sums: np.ndarray,
    tok_counts: np.ndarray,
    utf8_bytes: np.ndarray,
    indices: list[int] | np.ndarray | None = None,
) -> dict[str, Any]:
    if indices is None:
        ns, tc, nb = nll_sums, tok_counts, utf8_bytes
    else:
        idx = np.asarray(indices, dtype=np.int64)
        ns, tc, nb = nll_sums[idx], tok_counts[idx], utf8_bytes[idx]
    tot_nll = float(np.sum(ns))
    tot_tok = int(np.sum(tc))
    tot_bytes = int(np.sum(nb))
    valid = tc > 0
    per_text = ns[valid] / tc[valid]
    tok_mean = tot_nll / max(1, tot_tok)
    bpb = tot_nll / max(1e-12, float(np.log(2.0)) * float(max(1, tot_bytes)))
    return {
        "n_texts": int(len(ns)),
        "total_target_tokens": tot_tok,
        "mean_target_tokens_per_text": round(float(np.mean(tc)) if len(tc) else 0.0, 2),
        "token_weighted_mean_nll_nats": round(tok_mean, 6),
        "ppl": round(float(np.exp(min(50.0, tok_mean))), 4),
        "story_mean_per_token_nll_nats": round(float(np.mean(per_text)) if len(per_text) else 0.0, 6),
        "story_std_per_token_nll_nats": round(float(np.std(per_text)) if len(per_text) else 0.0, 6),
        "bits_per_byte": round(bpb, 6),
    }


def _eval_corpus_nll_bf16(
    model: Any,
    tok: Any,
    texts: list[str],
    max_len: int,
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute exact per-text next-token NLL sums (float32 cross-entropy over bf16 logits,
    TF32 OFF) using exact PB._encode_native_raw tokenization and automatic PAD_GUARD."""
    import torch
    import torch.nn.functional as F
    import extract_partb_108_109_110_111_113b_cuda as PB

    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id)
    seqs = [PB._encode_native_raw(tok, t, max_len=max_len) for t in texts]
    utf8_bytes = np.array([len(t.strip().encode("utf-8")) for t in texts], dtype=np.int64)
    N = len(seqs)
    nll_sums = np.zeros(N, dtype=np.float64)
    tok_counts = np.zeros(N, dtype=np.int64)

    def _run_batch(batch_seqs: list[list[int]]) -> tuple[list[float], list[int]]:
        ml = max(len(s) for s in batch_seqs)
        B = len(batch_seqs)
        inp = torch.full((B, ml), pad_id, dtype=torch.long, device=dev)
        att = torch.zeros((B, ml), dtype=torch.long, device=dev)
        lab = torch.full((B, ml), -100, dtype=torch.long, device=dev)
        for bi, s in enumerate(batch_seqs):
            L = len(s)
            t_ids = torch.tensor(s, dtype=torch.long, device=dev)
            inp[bi, :L] = t_ids
            att[bi, :L] = 1
            lab[bi, :L] = t_ids
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = lab[:, 1:]
        tok_loss = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).reshape(B, ml - 1)
        valid_m = (shift_labels != -100)
        sums = tok_loss.sum(dim=1).cpu().tolist()
        cnts = valid_m.sum(dim=1).cpu().tolist()
        return [float(x) for x in sums], [int(c) for c in cnts]

    # Automatic PAD_GUARD on 1 short/long pair
    eff_bs = int(batch_size)
    if eff_bs > 1 and N >= 2:
        s0, s1 = seqs[0], seqs[1]
        if len(s0) == len(s1):
            for k in range(2, min(N, 20)):
                if len(seqs[k]) != len(s0):
                    s1 = seqs[k]
                    break
        if len(s0) != len(s1):
            short_s, long_s = (s0, s1) if len(s0) < len(s1) else (s1, s0)
            sum1, cnt1 = _run_batch([short_s])
            sum2, cnt2 = _run_batch([short_s, long_s])
            nll1 = sum1[0] / max(1, cnt1[0])
            nll2 = sum2[0] / max(1, cnt2[0])
            if abs(nll1 - nll2) > 1e-3:
                print(f"  [NLL:PAD_GUARD] padded abs_diff={abs(nll1 - nll2):.5f} > 1e-3 -> falling back to batch_size=1", flush=True)
                eff_bs = 1

    order = sorted(range(N), key=lambda i: len(seqs[i]))
    for i0 in range(0, N, eff_bs):
        b_idx = order[i0 : i0 + eff_bs]
        b_seqs = [seqs[i] for i in b_idx]
        if max(len(s) for s in b_seqs) < 2:
            continue
        sums, cnts = _run_batch(b_seqs)
        for bi, orig_i in enumerate(b_idx):
            nll_sums[orig_i] = sums[bi]
            tok_counts[orig_i] = cnts[bi]
    return nll_sums, tok_counts, utf8_bytes, eff_bs


def nll_competence_battery(args: argparse.Namespace) -> None:
    """Author's Reply Point 2 (2026-12-04 ~15:25 PT): Compute exact mean per-token NLL
    (nats/token, ppl, bits/byte) on locked neutral prose (sec41), B1 stories, and B3 stories
    for all 7 models (bf16, TF32 OFF, exact native BOS + PAD_GUARD; ZERO story text stored)."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    pass_sha = sha256_file(args.passages_jsonl)
    assert pass_sha == EXPECTED_PASSAGES_SHA256, f"passages.jsonl SHA mismatch: {pass_sha}"
    b1_sha = sha256_file(args.b1_jsonl)
    b3_sha = sha256_file(args.b3_jsonl)
    assert b1_sha.startswith(EXPECTED_B1_SHA256_PREFIX), f"B1 SHA mismatch: {b1_sha}"
    assert b3_sha.startswith(EXPECTED_B3_SHA256_PREFIX), f"B3 SHA mismatch: {b3_sha}"

    pass_rows = [json.loads(l) for l in args.passages_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    b1_rows = [json.loads(l) for l in args.b1_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    b3_rows = [json.loads(l) for l in args.b3_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(pass_rows) == 3598 and len(b1_rows) == 2615 and len(b3_rows) == 6848
    pass_texts = [str(r["text"]) for r in pass_rows]
    b1_texts = [str(r["text"]) for r in b1_rows]
    b3_texts = [str(r["text"]) for r in b3_rows]

    # Group indices for per-kind (B1) and per-family (B3)
    b1_kind_idx: dict[str, list[int]] = {}
    for i, r in enumerate(b1_rows):
        k = "myth" if (r.get("class_label") == "myth" or r.get("half") == "myth") else str(r.get("control_kind") or "unknown")
        b1_kind_idx.setdefault(k, []).append(i)
    b3_fam_idx: dict[str, list[int]] = {}
    for i, r in enumerate(b3_rows):
        f = str(r.get("role_family") or r.get("family") or "unknown")
        b3_fam_idx.setdefault(f, []).append(i)

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    out_root: Path = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)
    sync_root: Path | None = args.sync_dir
    out_p = out_root / "codeonly_nll_competence.json"
    if sync_root is not None and (sync_root / out_p.name).exists():
        report = json.loads((sync_root / out_p.name).read_text(encoding="utf-8"))
    else:
        report = {
            "status": "CODEONLY_NLL_COMPETENCE_IN_PROGRESS",
            "authority_ref": "Author's Reply (2026-12-04 ~15:25 PT) Point 2 — Reading Competence",
            "zero_story_text_stored": True,
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "gpu_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "tf32_matmul": False,
            "tf32_cudnn": False,
            "passages_sha256": pass_sha,
            "b1_sha256": b1_sha,
            "b3_sha256": b3_sha,
            "models": {},
        }

    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    t0_all = time.time()
    for idx_m, mk in enumerate(model_keys):
        assert mk in MODEL_SPECS
        if mk in report.get("models", {}):
            print(f"[NLL_SKIP] {mk} already computed", flush=True)
            continue
        spec = MODEL_SPECS[mk]
        tm0 = time.time()
        print(f"\n=== [NLL:{mk}] Loading {spec['hf_id']} (group={spec['group']}, rand_seed={spec['random_init_seed']}) ===", flush=True)
        model = tok = None
        try:
            model, tok, rev_sha = _load_model_bf16_any(spec, hf_token)
            max_pos = int(
                getattr(model.config, "max_position_embeddings", None)
                or getattr(model.config, "n_positions", None)
                or MAX_LEN_CAP
            )
            eff_max_len = min(MAX_LEN_CAP, max_pos)
            s_ns, s_tc, s_nb, bs_s = _eval_corpus_nll_bf16(model, tok, pass_texts, eff_max_len, batch_size=args.batch_size)
            b1_ns, b1_tc, b1_nb, bs_1 = _eval_corpus_nll_bf16(model, tok, b1_texts, eff_max_len, batch_size=args.batch_size)
            b3_ns, b3_tc, b3_nb, bs_3 = _eval_corpus_nll_bf16(model, tok, b3_texts, eff_max_len, batch_size=args.batch_size)

            s_agg = _aggregate_nll_subset(s_ns, s_tc, s_nb)
            b1_agg = _aggregate_nll_subset(b1_ns, b1_tc, b1_nb)
            b3_agg = _aggregate_nll_subset(b3_ns, b3_tc, b3_nb)
            rec = {
                "model_key": mk,
                "hf_id": spec["hf_id"],
                "group": spec["group"],
                "hf_revision_sha": rev_sha,
                "vocab_size": int(getattr(model.config, "vocab_size", len(tok))),
                "eff_max_len": eff_max_len,
                "eff_batch_sizes": {"sec41": bs_s, "b1": bs_1, "b3": bs_3},
                "sec41_neutral_prose_3598": s_agg,
                "b1_all_2615": b1_agg,
                "b1_by_kind": {k: _aggregate_nll_subset(b1_ns, b1_tc, b1_nb, idxs) for k, idxs in sorted(b1_kind_idx.items())},
                "b3_all_6848": b3_agg,
                "b3_by_family": {f: _aggregate_nll_subset(b3_ns, b3_tc, b3_nb, idxs) for f, idxs in sorted(b3_fam_idx.items())},
                "elapsed_sec": round(time.time() - tm0, 2),
            }
            report["models"][mk] = rec
            print(
                f"  [NLL:{mk:24s}] sec41={s_agg['token_weighted_mean_nll_nats']:.4f} ({s_agg['bits_per_byte']:.3f} bpb) | "
                f"B1={b1_agg['token_weighted_mean_nll_nats']:.4f} ({b1_agg['bits_per_byte']:.3f} bpb) | "
                f"B3={b3_agg['token_weighted_mean_nll_nats']:.4f} ({b3_agg['bits_per_byte']:.3f} bpb) ({rec['elapsed_sec']}s)",
                flush=True,
            )
        finally:
            model = None
            tok = None
            gc.collect()
            torch.cuda.empty_cache()
            if args.clear_cache and spec["random_init_seed"] is None:
                rem_repos = {MODEL_SPECS[rm]["hf_id"] for rm in model_keys[idx_m + 1 :]}
                if spec["hf_id"] not in rem_repos:
                    _clear_hf_cache_repo(spec["hf_id"])

        report["total_elapsed_sec"] = round(time.time() - t0_all, 2)
        report["total_gpu_hours"] = round(report["total_elapsed_sec"] / 3600.0, 4)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if sync_root is not None:
            _sync_file(out_p, sync_root)

    report["status"] = "CODEONLY_NLL_COMPETENCE_COMPLETE"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if sync_root is not None:
        _sync_file(out_p, sync_root)
        flag_p = out_root / "CODEONLY_NLL_COMPLETE.flag"
        flag_p.write_text("OK\n", encoding="utf-8")
        _sync_file(flag_p, sync_root)
    print(f"\n[CODEONLY_NLL_DONE] total_gpu_hours={report['total_gpu_hours']:.4f}", flush=True)


def _evaluate_secondary_contrasts(
    b3_per_m_raw: dict[str, Any],
    b1_per_m_p1: dict[str, Any],
    b1_per_m_exp: dict[str, Any],
    ci95_fn: Any,
    ci9875_fn: Any,
) -> dict[str, Any]:
    """Author's Reply Point 3 (2026-12-04 ~15:25 PT) — Secondary Within-Model & Group Contrasts
    (pre-committed strictly before any scored number is seen):
      (3a) Per code model: B1 technical_mechanisms vs myth gain, and B3 office_workplace vs
           jung_figures gain; 'social geometry specifically missing' iff the code model's
           technical_mechanisms (B1) or office_workplace (B3) gain clears rand_init_2 with
           CI > 0 while BOTH its B1 myth and B3 jung_figures gains do NOT clear rand_init_2.
      (3b) Group-level 'Code-vocabulary leakage' iff pure_code_3 B3 gains on BOTH
           office_workplace and belbin_team each clear rand_init_2 with CI > 0 while
           pure_code_3 jung_figures does NOT clear rand_init_2 with CI > 0.
    Reports both 98.75% (Bonferroni-4) and 95% CIs side by side."""
    def _pair_vs_rand(m_pt: float, m_boot: np.ndarray, r_pts: list[float], r_boots: list[np.ndarray]) -> dict[str, Any]:
        r_mean = float(np.mean(r_pts))
        r_boot = np.mean(np.stack(r_boots, axis=0), axis=0)
        d_boot = m_boot - r_boot
        c95 = ci95_fn(d_boot)
        c9875 = ci9875_fn(d_boot)
        return {
            "model_gain": round(float(m_pt), 6),
            "model_ci95": ci95_fn(m_boot),
            "model_ci9875": ci9875_fn(m_boot),
            "rand_init_2_mean": round(r_mean, 6),
            "diff_minus_rand_init_2": round(float(m_pt - r_mean), 6),
            "diff_ci95": c95,
            "diff_ci9875": c9875,
            "clears_rand_init_ci95": bool(c95[0] > 0.0),
            "clears_rand_init_ci9875": bool(c9875[0] > 0.0),
        }

    # Rand-init reference vectors on B3 families & B1 myth/tech
    b3_ri_pts = {
        fam: [float(b3_per_m_raw[m]["selected_depth_d7"]["d7_within_family"]["by_family"][fam]["fusion_gain"]) for m in RAND_INIT_2]
        for fam in ("jung_figures", "benne_sheats_group", "belbin_team", "office_workplace")
    }
    b3_ri_boots = {
        fam: [b3_per_m_raw[m]["selected_depth_d7"]["_boot_gains_by_fam"][fam] for m in RAND_INIT_2]
        for fam in ("jung_figures", "benne_sheats_group", "belbin_team", "office_workplace")
    }
    b1_ri_myth_pts = [float(b1_per_m_p1[m]["primary1_at_d_star"]["d2a_fusion_gain"]) for m in RAND_INIT_2]
    b1_ri_myth_boots = [b1_per_m_p1[m]["primary1_at_d_star"]["_gain_boot"] for m in RAND_INIT_2]
    b1_ri_tech_pts = [float(b1_per_m_exp[m]["per_control_kind"]["technical_mechanisms"]["d2a_fusion_gain"]) for m in RAND_INIT_2]
    b1_ri_tech_boots = [b1_per_m_exp[m]["per_control_kind"]["technical_mechanisms"]["_gain_boot"] for m in RAND_INIT_2]

    # (3a) Per-model within-model contrasts (all 4 code models + prose reference)
    per_model_3a: dict[str, Any] = {}
    for mk in CODE_MODELS_4 + ("qwen3_1p7b_base",):
        if mk not in b3_per_m_raw or mk not in b1_per_m_p1:
            continue
        b1_tech_rec = b1_per_m_exp[mk]["per_control_kind"]["technical_mechanisms"]
        b1_myth_rec = b1_per_m_p1[mk]["primary1_at_d_star"]
        b1_m124_rec = b1_per_m_exp[mk]["matched_F124_myth"]
        b3_byf = b3_per_m_raw[mk]["selected_depth_d7"]["d7_within_family"]["by_family"]
        b3_boots = b3_per_m_raw[mk]["selected_depth_d7"]["_boot_gains_by_fam"]

        c_tech = _pair_vs_rand(b1_tech_rec["d2a_fusion_gain"], b1_tech_rec["_gain_boot"], b1_ri_tech_pts, b1_ri_tech_boots)
        c_myth = _pair_vs_rand(b1_myth_rec["d2a_fusion_gain"], b1_myth_rec["_gain_boot"], b1_ri_myth_pts, b1_ri_myth_boots)
        c_off = _pair_vs_rand(b3_byf["office_workplace"]["fusion_gain"], b3_boots["office_workplace"], b3_ri_pts["office_workplace"], b3_ri_boots["office_workplace"])
        c_bel = _pair_vs_rand(b3_byf["belbin_team"]["fusion_gain"], b3_boots["belbin_team"], b3_ri_pts["belbin_team"], b3_ri_boots["belbin_team"])
        c_ben = _pair_vs_rand(b3_byf["benne_sheats_group"]["fusion_gain"], b3_boots["benne_sheats_group"], b3_ri_pts["benne_sheats_group"], b3_ri_boots["benne_sheats_group"])
        c_jung = _pair_vs_rand(b3_byf["jung_figures"]["fusion_gain"], b3_boots["jung_figures"], b3_ri_pts["jung_figures"], b3_ri_boots["jung_figures"])

        soc_miss_9875 = bool(
            (c_tech["clears_rand_init_ci9875"] or c_off["clears_rand_init_ci9875"])
            and (not c_myth["clears_rand_init_ci9875"])
            and (not c_jung["clears_rand_init_ci9875"])
        )
        soc_miss_95 = bool(
            (c_tech["clears_rand_init_ci95"] or c_off["clears_rand_init_ci95"])
            and (not c_myth["clears_rand_init_ci95"])
            and (not c_jung["clears_rand_init_ci95"])
        )
        per_model_3a[mk] = {
            "group": MODEL_SPECS[mk]["group"],
            "b1_technical_mechanisms_vs_rand_init_2": c_tech,
            "b1_myth323_vs_rand_init_2": c_myth,
            "b1_matched_F124_myth_gain": round(float(b1_m124_rec["d2a_fusion_gain"]), 6),
            "b1_technical_minus_myth323_point": round(float(b1_tech_rec["d2a_fusion_gain"] - b1_myth_rec["d2a_fusion_gain"]), 6),
            "b1_technical_minus_m124_point": round(float(b1_tech_rec["d2a_fusion_gain"] - b1_m124_rec["d2a_fusion_gain"]), 6),
            "b3_office_workplace_vs_rand_init_2": c_off,
            "b3_belbin_team_vs_rand_init_2": c_bel,
            "b3_benne_sheats_group_vs_rand_init_2": c_ben,
            "b3_jung_figures_vs_rand_init_2": c_jung,
            "b3_office_minus_jung_point": round(float(b3_byf["office_workplace"]["fusion_gain"] - b3_byf["jung_figures"]["fusion_gain"]), 6),
            "social_geometry_specifically_missing_ci9875": soc_miss_9875,
            "social_geometry_specifically_missing_ci95": soc_miss_95,
        }

    # (3b) Group-level Code-vocabulary leakage on pure_code_3 (and deepseek_coder_6p7b_base beside it)
    leakage_3b: dict[str, Any] = {}
    for gname, mlist in (("pure_code_3", list(PURE_CODE_3)), ("code_dominant_deepseek_6p7b", ["deepseek_coder_6p7b_base"])):
        if not all(m in b3_per_m_raw for m in mlist):
            continue
        fam_diffs: dict[str, Any] = {}
        for fam in ("office_workplace", "belbin_team", "benne_sheats_group", "jung_figures"):
            g_pt = float(np.mean([float(b3_per_m_raw[m]["selected_depth_d7"]["d7_within_family"]["by_family"][fam]["fusion_gain"]) for m in mlist]))
            g_boot = np.mean(np.stack([b3_per_m_raw[m]["selected_depth_d7"]["_boot_gains_by_fam"][fam] for m in mlist], axis=0), axis=0)
            fam_diffs[fam] = _pair_vs_rand(g_pt, g_boot, b3_ri_pts[fam], b3_ri_boots[fam])
        leak_9875 = bool(
            fam_diffs["office_workplace"]["clears_rand_init_ci9875"]
            and fam_diffs["belbin_team"]["clears_rand_init_ci9875"]
            and (not fam_diffs["jung_figures"]["clears_rand_init_ci9875"])
        )
        leak_95 = bool(
            fam_diffs["office_workplace"]["clears_rand_init_ci95"]
            and fam_diffs["belbin_team"]["clears_rand_init_ci95"]
            and (not fam_diffs["jung_figures"]["clears_rand_init_ci95"])
        )
        leakage_3b[gname] = {
            "by_family_vs_rand_init_2": fam_diffs,
            "code_vocabulary_leakage_ci9875": leak_9875,
            "code_vocabulary_leakage_ci95": leak_95,
            "reading_ci9875": "CODE_VOCABULARY_LEAKAGE" if leak_9875 else "NO_CODE_VOCABULARY_LEAKAGE",
            "reading_ci95": "CODE_VOCABULARY_LEAKAGE" if leak_95 else "NO_CODE_VOCABULARY_LEAKAGE",
        }

    return {
        "secondary_3a_within_model_contrasts": per_model_3a,
        "secondary_3b_code_vocabulary_leakage": leakage_3b,
    }


def _evaluate_falsifier_verdict(
    pure_code_boots: list[np.ndarray],
    rand_init_boots: list[np.ndarray],
    prose_boots: list[np.ndarray],
    pure_code_pts: list[float],
    rand_init_pts: list[float],
    prose_pts: list[float],
    ci95_fn: Any,
    ci9875_fn: Any,
) -> dict[str, Any]:
    """Locked Section 8.1 Second Falsifier decision rule (pre-committed before any capture).
    Triggered iff pure_code_3 mean gain exceeds rand_init_2 by >= +0.02 with paired 98.75% CI > 0,
    AND pure_code_3 mean gain has 98.75% CI > 0 AND reaches >= 50% of size-matched prose base."""
    pc_mean = float(np.mean(pure_code_pts))
    ri_mean = float(np.mean(rand_init_pts))
    pr_mean = float(np.mean(prose_pts))

    pc_boot = np.mean(np.stack(pure_code_boots, axis=0), axis=0)
    ri_boot = np.mean(np.stack(rand_init_boots, axis=0), axis=0)
    pr_boot = np.mean(np.stack(prose_boots, axis=0), axis=0)

    diff_pc_ri_boot = pc_boot - ri_boot
    diff_pr_pc_boot = pr_boot - pc_boot

    pc_ci9875 = ci9875_fn(pc_boot)
    ri_ci9875 = ci9875_fn(ri_boot)
    pr_ci9875 = ci9875_fn(pr_boot)
    diff_pc_ri_ci95 = ci95_fn(diff_pc_ri_boot)
    diff_pc_ri_ci9875 = ci9875_fn(diff_pc_ri_boot)
    diff_pr_pc_ci95 = ci95_fn(diff_pr_pc_boot)
    diff_pr_pc_ci9875 = ci9875_fn(diff_pr_pc_boot)

    diff_pc_ri = pc_mean - ri_mean
    diff_pr_pc = pr_mean - pc_mean

    clears_002 = diff_pc_ri >= 0.02
    clears_rand_ci = bool(diff_pc_ri_ci9875[0] > 0.0 and pc_ci9875[0] > 0.0)
    reaches_half_prose = pc_mean >= 0.5 * max(pr_mean, 1e-6)
    triggered = bool(clears_002 and clears_rand_ci and reaches_half_prose)

    return {
        "pure_code_3_mean_gain": round(pc_mean, 6),
        "pure_code_3_ci9875": pc_ci9875,
        "rand_init_2_mean_gain": round(ri_mean, 6),
        "rand_init_2_ci9875": ri_ci9875,
        "prose_1p7b_mean_gain": round(pr_mean, 6),
        "prose_1p7b_ci9875": pr_ci9875,
        "pure_code_minus_rand_init": round(diff_pc_ri, 6),
        "pure_code_minus_rand_init_ci95": diff_pc_ri_ci95,
        "pure_code_minus_rand_init_ci9875": diff_pc_ri_ci9875,
        "prose_minus_pure_code": round(diff_pr_pc, 6),
        "prose_minus_pure_code_ci95": diff_pr_pc_ci95,
        "prose_minus_pure_code_ci9875": diff_pr_pc_ci9875,
        "falsifier_triggered": triggered,
        "reading": (
            "FALSIFIER_TRIGGERED_CODE_ONLY_REPRODUCES_ROLE_GEOMETRY"
            if triggered
            else "FALSIFIER_NOT_TRIGGERED_ROLE_GEOMETRY_REQUIRES_SOCIAL_PROSE_NOTE_DOES_NOT_SPLIT_JUNG_VS_CULTURAL_STATS"
        ),
    }


def score_battery_cpu(args: argparse.Namespace) -> None:
    """Score ALL 7 code-only / control models on locked B3 and B1 strictly via the exact committed
    Item 133 B3 (`817f951e`) and B1 (`ea33acfb`) scoring functions (zero re-implementation)."""
    import archetype_probe_v1 as AP
    import score_prereg_item133_b1_neural_cpu as SB1
    import score_prereg_item133_b3_neural_cpu as SB3

    t0 = time.time()
    out_root = args.states_root
    s41_dir = out_root / "sec41_states"
    b1_dir = out_root / "out_b1"
    b3_dir = out_root / "out_b3"
    ext_meta = json.loads((out_root / "codeonly_extract_summary.json").read_text(encoding="utf-8"))
    model_keys = [
        m for m in ALL_7_MODELS
        if (b3_dir / f"item133_b3_states_{m}.npz").exists()
        and (b1_dir / f"item133_b1_states_{m}.npz").exists()
        and (s41_dir / f"sec41_states_{m}.npz").exists()
    ]
    assert model_keys, f"No extracted models found under {out_root}"
    print(f"[CODEONLY_SCORE] Scoring {len(model_keys)} models on CPU (n_boot={args.n_boot}): {model_keys}", flush=True)

    # =========================================================================
    # 1. B3 ROLE FIGURES SCORING (exact committed SB3 pipeline)
    # =========================================================================
    manifest_b3 = json.loads(args.b3_manifest.read_text(encoding="utf-8"))
    split_rule = manifest_b3["setting_selection_and_split_rule"]
    sel_list = [int(x) for x in split_rule["selection_107_setting_indices"]]
    test_list = [int(x) for x in split_rule["test_107_setting_indices"]]
    used_list = [int(x) for x in split_rule["used_214_setting_indices"]]
    assert SB3._sha256_int_list(used_list) == split_rule["used_214_sha256"]
    assert SB3._sha256_int_list(sel_list) == split_rule["selection_107_sha256"]
    assert SB3._sha256_int_list(test_list) == split_rule["test_107_sha256"]
    stories_b3_sha = sha256_file(args.b3_jsonl)
    assert stories_b3_sha == split_rule["locked_extract_6848_jsonl_sha256"]

    b3_rows = [json.loads(l) for l in args.b3_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(b3_rows) == 6848
    b3_texts = [str(r["text"]) for r in b3_rows]
    b3_static = SB3._compute_or_load_static_embs(b3_texts, stories_b3_sha, args.b3_static_cache)
    ctx_b3 = SB3._build_split_word_baselines(
        rows=b3_rows,
        static_embs_all=b3_static,
        sel_settings=set(sel_list),
        test_settings=set(test_list),
        n_boot=args.n_boot,
    )
    print(f"[CODEONLY_SCORE] Built B3 25-member word baselines ({time.time() - t0:.1f}s)", flush=True)

    b3_results: dict[str, Any] = {}
    b3_falsifier: dict[str, Any] = {}
    b3_raw_by_sec: dict[str, dict[str, Any]] = {}
    for rspec in SB3.READ_SPECS:
        rkey = rspec["read_key"]
        rsec = rspec["report_section"]
        is_deciding = (rsec == DECIDING_PRIMARY_READS["b3_role_figures"])
        print(f"\n[CODEONLY_SCORE] === B3 READ: {rsec} ({rkey}, role={'DECIDING_PRIMARY' if is_deciding else 'secondary'}) ===", flush=True)
        per_m_raw: dict[str, Any] = {}
        per_m_clean: dict[str, Any] = {}

        for m_i, mk in enumerate(model_keys):
            tm = time.time()
            p_b3 = b3_dir / f"item133_b3_states_{mk}.npz"
            p_s41 = s41_dir / f"sec41_states_{mk}.npz"
            with np.load(p_b3, allow_pickle=False) as db3, np.load(p_s41, allow_pickle=False) as ds41:
                ok_s41 = ds41["tr_ok"].astype(bool)
                depth_grid_clean: dict[str, Any] = {}
                depth_sel_means: dict[int, float] = {}
                pca_cache: dict[int, Any] = {}
                X_cache: dict[int, np.ndarray] = {}

                for d in SB3.DEPTHS_6:
                    X_tr_n = ds41[f"{rspec['sec41_prefix']}_{d}"][ok_s41].astype(np.float64)
                    X_b3 = db3[f"{rspec['b3_prefix']}{d}"].astype(np.float64)
                    assert X_b3.shape[0] == 6848
                    pca_t = SB3._fit_neutral_pca_from_matrix(X_tr_n, d_out=256)
                    pca_cache[d] = pca_t
                    X_cache[d] = X_b3
                    res_d = SB3._score_model_at_depth(
                        mkey=mk, X_all=X_b3, pca_tuple=pca_t, ctx=ctx_b3,
                        run_full_d7=False, seed=SB3.SEED_D7_BASE + m_i * 100 + d,
                    )
                    depth_sel_means[d] = res_d["sel_standalone_mean_4fam"]
                    depth_grid_clean[f"d{d}"] = SB1._strip_private(res_d)

                d_star = max(SB3.DEPTHS_6, key=lambda dd: (depth_sel_means[dd], -dd))
                res_dstar = SB3._score_model_at_depth(
                    mkey=mk, X_all=X_cache[d_star], pca_tuple=pca_cache[d_star], ctx=ctx_b3,
                    run_full_d7=True, seed=SB3.SEED_D7_BASE + m_i * 100 + d_star,
                )
                res_dstar["depth"] = int(d_star)

                res_d30 = (
                    res_dstar if d_star == 30 else SB3._score_model_at_depth(
                        mkey=mk, X_all=X_cache[30], pca_tuple=pca_cache[30], ctx=ctx_b3,
                        run_full_d7=True, seed=SB3.SEED_D7_BASE + m_i * 100 + 30,
                    )
                )
                res_d30["depth"] = 30

                res_native = SB3._score_model_at_depth(
                    mkey=mk, X_all=X_cache[d_star], pca_tuple=None, ctx=ctx_b3,
                    run_full_d7=True, seed=SB3.SEED_D7_BASE + m_i * 100 + d_star,
                )
                res_native["depth"] = int(d_star)

            per_m_raw[mk] = {"selected_depth_d7": res_dstar, "d30_depth_d7": res_d30}
            per_m_clean[mk] = {
                "model_key": mk,
                "group": MODEL_SPECS[mk]["group"],
                "hf_id": MODEL_SPECS[mk]["hf_id"],
                "selected_depth_d_star": int(d_star),
                "selected_depth_d7": SB1._strip_private(res_dstar),
                "d30_depth_d7": SB1._strip_private(res_d30),
                "native_full_width_at_d_star": SB1._strip_private(res_native),
                "full_6depth_standalone_grid": depth_grid_clean,
            }
            byf = res_dstar["d7_within_family"]["by_family"]
            print(
                f"  [B3:{rkey}:{mk:24s}] d*={d_star:2d} | "
                f"jung={byf['jung_figures']['fusion_gain']:+.4f} "
                f"benne={byf['benne_sheats_group']['fusion_gain']:+.4f} "
                f"belbin={byf['belbin_team']['fusion_gain']:+.4f} "
                f"office={byf['office_workplace']['fusion_gain']:+.4f} ({time.time() - tm:.1f}s)",
                flush=True,
            )

        # Group summaries with exact clustered bootstrap CIs across shared boot draws
        grp_summary: dict[str, Any] = {}
        for gname, mlist in (
            ("pure_code_3", [m for m in PURE_CODE_3 if m in per_m_raw]),
            ("rand_init_2", [m for m in RAND_INIT_2 if m in per_m_raw]),
            ("code_dominant_deepseek_6p7b", [m for m in ("deepseek_coder_6p7b_base",) if m in per_m_raw]),
            ("prose_base_qwen3_1p7b", [m for m in ("qwen3_1p7b_base",) if m in per_m_raw]),
        ):
            if not mlist:
                continue
            grp_summary[gname] = {}
            for fam in SB3.B3_FAMILIES:
                pts = [float(per_m_raw[m]["selected_depth_d7"]["d7_within_family"]["by_family"][fam]["fusion_gain"]) for m in mlist]
                boots = [per_m_raw[m]["selected_depth_d7"]["_boot_gains_by_fam"][fam] for m in mlist]
                mean_boot = np.mean(np.stack(boots, axis=0), axis=0)
                grp_summary[gname][fam] = {
                    "n_models": len(mlist),
                    "mean_gain": round(float(np.mean(pts)), 6),
                    "ci95": AP.ci_95(mean_boot),
                    "ci9875": AP.ci_9875(mean_boot),
                    "per_model_gains": {m: round(float(per_m_raw[m]["selected_depth_d7"]["d7_within_family"]["by_family"][fam]["fusion_gain"]), 6) for m in mlist},
                }

        # Locked falsifier verdict per family (leading with jung_figures + all 4 families)
        if all(m in per_m_raw for m in PURE_CODE_3 + RAND_INIT_2 + ("qwen3_1p7b_base",)):
            verdicts_by_fam = {}
            for fam in SB3.B3_FAMILIES:
                verdicts_by_fam[fam] = _evaluate_falsifier_verdict(
                    pure_code_boots=[per_m_raw[m]["selected_depth_d7"]["_boot_gains_by_fam"][fam] for m in PURE_CODE_3],
                    rand_init_boots=[per_m_raw[m]["selected_depth_d7"]["_boot_gains_by_fam"][fam] for m in RAND_INIT_2],
                    prose_boots=[per_m_raw["qwen3_1p7b_base"]["selected_depth_d7"]["_boot_gains_by_fam"][fam]],
                    pure_code_pts=[float(per_m_raw[m]["selected_depth_d7"]["d7_within_family"]["by_family"][fam]["fusion_gain"]) for m in PURE_CODE_3],
                    rand_init_pts=[float(per_m_raw[m]["selected_depth_d7"]["d7_within_family"]["by_family"][fam]["fusion_gain"]) for m in RAND_INIT_2],
                    prose_pts=[float(per_m_raw["qwen3_1p7b_base"]["selected_depth_d7"]["d7_within_family"]["by_family"][fam]["fusion_gain"])],
                    ci95_fn=AP.ci_95,
                    ci9875_fn=AP.ci_9875,
                )
            b3_falsifier[rsec] = verdicts_by_fam

        b3_raw_by_sec[rsec] = per_m_raw
        b3_results[rsec] = {
            "read_key": rkey,
            "falsifier_role": "deciding_primary" if is_deciding else "secondary",
            "group_summary": grp_summary,
            "per_model": per_m_clean,
        }

    # =========================================================================
    # 2. B1 CLASSIC MYTHS SCORING (exact committed SB1 pipeline)
    # =========================================================================
    manifest_b1 = json.loads(args.b1_manifest.read_text(encoding="utf-8"))
    assert manifest_b1["primary2_myth_vs_control_verdict"] == SB1.PRIMARY2_STOPPED_VERDICT
    stories_b1_sha = sha256_file(args.b1_jsonl)
    assert stories_b1_sha == manifest_b1["input_hashes"]["locked_extract_2615_jsonl_sha256"]
    b1_rows = [json.loads(l) for l in args.b1_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(b1_rows) == 2615
    b1_texts = [str(r["text"]) for r in b1_rows]
    b1_static = SB1._compute_or_load_static_embs(b1_texts, stories_b1_sha, args.b1_static_cache)

    p1 = manifest_b1["primary1_registered_myth_split_323"]
    ctx_p1 = SB1._build_split_group_ctx(
        b1_rows, b1_static, p1["selection_fids"], p1["test_fids"],
        boot_seed=SB1.SEED_BOOT_BASE, d2a_seed=SB1.SEED_D2A_BASE, n_boot=args.n_boot,
    )
    exp_sp = manifest_b1["exploratory_only_splits"]
    ctx_eq4 = SB1._build_split_group_ctx(
        b1_rows, b1_static, exp_sp["equal4x31_control_124"]["selection_fids"],
        exp_sp["equal4x31_control_124"]["test_fids"],
        boot_seed=SB1.SEED_BOOT_BASE + 100, d2a_seed=SB1.SEED_D2A_BASE + 100, n_boot=args.n_boot,
    )
    ctx_m124 = SB1._build_split_group_ctx(
        b1_rows, b1_static, exp_sp["matched_F124_myth_124"]["selection_fids"],
        exp_sp["matched_F124_myth_124"]["test_fids"],
        boot_seed=SB1.SEED_BOOT_BASE + 200, d2a_seed=SB1.SEED_D2A_BASE + 200, n_boot=args.n_boot,
    )
    ctx_kinds = {}
    for ci, ck in enumerate(SB1.CONTROL_KINDS):
        ksp = exp_sp["per_control_kind"][ck]
        ctx_kinds[ck] = SB1._build_split_group_ctx(
            b1_rows, b1_static, ksp["selection_fids"], ksp["test_fids"],
            boot_seed=SB1.SEED_BOOT_BASE + 300 + ci * 20, d2a_seed=SB1.SEED_D2A_BASE + 300 + ci * 20, n_boot=args.n_boot,
        )
    print(f"\n[CODEONLY_SCORE] Built B1 25-member word baselines ({time.time() - t0:.1f}s)", flush=True)

    b1_results: dict[str, Any] = {}
    b1_falsifier: dict[str, Any] = {}
    b1_p1_raw_by_sec: dict[str, dict[str, Any]] = {}
    b1_exp_raw_by_sec: dict[str, dict[str, Any]] = {}
    for rspec in SB1.READ_SPECS:
        rkey = rspec["read_key"]
        rsec = rspec["report_section"]
        is_deciding = (rsec == DECIDING_PRIMARY_READS["b1_classic_myth"])
        print(f"\n[CODEONLY_SCORE] === B1 READ: {rsec} ({rkey}, role={'DECIDING_PRIMARY' if is_deciding else 'secondary'}) ===", flush=True)
        per_m_p1: dict[str, Any] = {}
        per_m_exp: dict[str, Any] = {}

        for mk in model_keys:
            b1_npz = b1_dir / f"item133_b1_states_{mk}.npz"
            sec_npz = s41_dir / f"sec41_states_{mk}.npz"
            with np.load(b1_npz, allow_pickle=False) as db1, np.load(sec_npz, allow_pickle=False) as dsec:
                tr_ok = dsec["tr_ok"].astype(bool)
                grid_p1: dict[str, Any] = {}
                Z_by_d: dict[int, np.ndarray] = {}
                for d in SB1.DEPTHS_6:
                    X_tr = dsec[f"{rspec['sec41_prefix']}_{d}"][tr_ok].astype(np.float64)
                    pca_t = SB1._fit_neutral_pca_from_matrix(X_tr, d_out=256)
                    X_b1 = db1[f"{rspec['b1_prefix']}{d}"].astype(np.float64)
                    Z_b1 = AP.project_neutral_pca(X_b1, pca_t)
                    Z_by_d[d] = Z_b1
                    grid_p1[f"d{d}"] = SB1._score_model_d2a_on_group(Z_b1, ctx_p1, mk, run_fusion=True)

            d_star = max(SB1.DEPTHS_6, key=lambda d: grid_p1[f"d{d}"]["selection_standalone_top1"])
            per_m_p1[mk] = {
                "group": MODEL_SPECS[mk]["group"],
                "hf_id": MODEL_SPECS[mk]["hf_id"],
                "selected_depth_d_star_on_sel162": int(d_star),
                "primary1_at_d_star": grid_p1[f"d{d_star}"],
                "primary1_at_d30": grid_p1["d30"],
                "full_6depth_grid": grid_p1,
            }
            Z_star = Z_by_d[d_star]
            r_m124 = SB1._score_model_d2a_on_group(Z_star, ctx_m124, mk, run_fusion=True)
            r_c124 = SB1._score_model_d2a_on_group(Z_star, ctx_eq4, mk, run_fusion=True)
            diff_boot = r_m124["_gain_boot"] - r_c124["_gain_boot"]
            diff_pt = float(r_m124["d2a_fusion_gain"] - r_c124["d2a_fusion_gain"])
            per_kind_res = {ck: SB1._score_model_d2a_on_group(Z_star, ctx_kinds[ck], mk, run_fusion=True) for ck in SB1.CONTROL_KINDS}
            per_m_exp[mk] = {
                "exploratory_only": True,
                "primary2_stopped": True,
                "depth_used_d_star": int(d_star),
                "matched_F124_myth": r_m124,
                "equal4x31_control_124": r_c124,
                "exploratory_diff_myth124_minus_ctrl124_gain": {
                    "point": round(diff_pt, 6),
                    "ci95": AP.ci_95(diff_boot),
                    "ci9875": AP.ci_9875(diff_boot),
                },
                "per_control_kind": per_kind_res,
            }
            g = grid_p1[f"d{d_star}"]["d2a_fusion_gain"]
            ci = grid_p1[f"d{d_star}"]["d2a_fusion_gain_ci9875"]
            tech_g = per_kind_res["technical_mechanisms"]["d2a_fusion_gain"]
            print(
                f"  [B1:{rkey}:{mk:24s}] d*={d_star:2d} | P1 myth323 gain={g:+.4f} ci9875={ci} "
                f"(st={grid_p1[f'd{d_star}']['test_standalone_top1']:.4f}) | tech_mech={tech_g:+.4f}",
                flush=True,
            )

        grp_summary = {
            "pure_code_3": SB1._aggregate_models(per_m_p1, PURE_CODE_3, "primary1_at_d_star"),
            "rand_init_2": SB1._aggregate_models(per_m_p1, RAND_INIT_2, "primary1_at_d_star"),
            "code_dominant_deepseek_6p7b": SB1._aggregate_models(per_m_p1, ("deepseek_coder_6p7b_base",), "primary1_at_d_star"),
            "prose_base_qwen3_1p7b": SB1._aggregate_models(per_m_p1, ("qwen3_1p7b_base",), "primary1_at_d_star"),
        }
        if all(m in per_m_p1 for m in PURE_CODE_3 + RAND_INIT_2 + ("qwen3_1p7b_base",)):
            b1_falsifier[rsec] = _evaluate_falsifier_verdict(
                pure_code_boots=[per_m_p1[m]["primary1_at_d_star"]["_gain_boot"] for m in PURE_CODE_3],
                rand_init_boots=[per_m_p1[m]["primary1_at_d_star"]["_gain_boot"] for m in RAND_INIT_2],
                prose_boots=[per_m_p1["qwen3_1p7b_base"]["primary1_at_d_star"]["_gain_boot"]],
                pure_code_pts=[float(per_m_p1[m]["primary1_at_d_star"]["d2a_fusion_gain"]) for m in PURE_CODE_3],
                rand_init_pts=[float(per_m_p1[m]["primary1_at_d_star"]["d2a_fusion_gain"]) for m in RAND_INIT_2],
                prose_pts=[float(per_m_p1["qwen3_1p7b_base"]["primary1_at_d_star"]["d2a_fusion_gain"])],
                ci95_fn=AP.ci_95,
                ci9875_fn=AP.ci_9875,
            )

        b1_p1_raw_by_sec[rsec] = per_m_p1
        b1_exp_raw_by_sec[rsec] = per_m_exp
        b1_results[rsec] = {
            "read_key": rkey,
            "falsifier_role": "deciding_primary" if is_deciding else "secondary",
            "primary1_word25_baseline_myth_test161": ctx_p1["word25_summary"],
            "group_summary": grp_summary,
            "primary1_per_model": SB1._strip_private(per_m_p1),
            "exploratory_only_per_kind": {
                "exploratory_only": True,
                "primary2_stopped": True,
                "word25_baselines_by_group": {
                    "matched_F124_myth_test62": ctx_m124["word25_summary"],
                    "equal4x31_control_test62": ctx_eq4["word25_summary"],
                    "per_control_kind": {ck: ctx_kinds[ck]["word25_summary"] for ck in SB1.CONTROL_KINDS},
                },
                "per_model": SB1._strip_private(per_m_exp),
            },
        }

    # =========================================================================
    # 3. POINT 2 (READING COMPETENCE BESIDE GAINS) & POINT 3 (SECONDARY CONTRASTS)
    # =========================================================================
    nll_path = args.nll_json if args.nll_json is not None else (out_root / "codeonly_nll_competence.json")
    nll_data = json.loads(nll_path.read_text(encoding="utf-8")) if nll_path.exists() else None
    nll_models = nll_data.get("models", {}) if isinstance(nll_data, dict) else {}

    dec_b3 = DECIDING_PRIMARY_READS["b3_role_figures"]
    sec_b3 = SECONDARY_READS["b3_role_figures"]
    dec_b1 = DECIDING_PRIMARY_READS["b1_classic_myth"]
    sec_b1 = SECONDARY_READS["b1_classic_myth"]

    # Build compact per-model table placing reading competence right beside deciding-read gains
    reading_competence_beside_gains: dict[str, Any] = {}
    for mk in model_keys:
        b3_byf = b3_raw_by_sec[dec_b3][mk]["selected_depth_d7"]["d7_within_family"]["by_family"]
        b1_p1_r = b1_p1_raw_by_sec[dec_b1][mk]["primary1_at_d_star"]
        b1_tech_r = b1_exp_raw_by_sec[dec_b1][mk]["per_control_kind"]["technical_mechanisms"]
        nm = nll_models.get(mk)
        reading_competence_beside_gains[mk] = {
            "group": MODEL_SPECS[mk]["group"],
            "hf_id": MODEL_SPECS[mk]["hf_id"],
            "nll_sec41_neutral_prose_nats": nm["sec41_neutral_prose_3598"]["token_weighted_mean_nll_nats"] if nm else None,
            "bpb_sec41_neutral_prose": nm["sec41_neutral_prose_3598"]["bits_per_byte"] if nm else None,
            "nll_b3_all_6848_nats": nm["b3_all_6848"]["token_weighted_mean_nll_nats"] if nm else None,
            "bpb_b3_all_6848": nm["b3_all_6848"]["bits_per_byte"] if nm else None,
            "nll_b1_all_2615_nats": nm["b1_all_2615"]["token_weighted_mean_nll_nats"] if nm else None,
            "bpb_b1_all_2615": nm["b1_all_2615"]["bits_per_byte"] if nm else None,
            "b3_deciding_clause_end_gains": {
                fam: round(float(b3_byf[fam]["fusion_gain"]), 6) for fam in SB3.B3_FAMILIES
            },
            "b1_deciding_word_mean_myth323_gain": round(float(b1_p1_r["d2a_fusion_gain"]), 6),
            "b1_deciding_word_mean_tech_mech_gain": round(float(b1_tech_r["d2a_fusion_gain"]), 6),
        }

    secondary_contrasts: dict[str, Any] = {}
    if all(m in b3_raw_by_sec[dec_b3] for m in PURE_CODE_3 + RAND_INIT_2):
        secondary_contrasts["deciding_primary_reads"] = _evaluate_secondary_contrasts(
            b3_raw_by_sec[dec_b3], b1_p1_raw_by_sec[dec_b1], b1_exp_raw_by_sec[dec_b1], AP.ci_95, AP.ci_9875,
        )
        secondary_contrasts["secondary_companion_reads"] = _evaluate_secondary_contrasts(
            b3_raw_by_sec[sec_b3], b1_p1_raw_by_sec[sec_b1], b1_exp_raw_by_sec[sec_b1], AP.ci_95, AP.ci_9875,
        )

    report = {
        "status": "EXPLORATORY_ITEM133_CODEONLY_FALSIFIER_COMPLETE",
        "authority_ref": "Author approval (2026-12-04 ~15:06 PT, 55a8832) + Author's Reply (2026-12-04 ~15:25 PT) Points 1-4",
        "zero_story_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "extraction_provenance": ext_meta,
        "nll_competence_provenance": {
            "included": nll_data is not None,
            "nll_json_sha256": sha256_file(nll_path) if nll_path.exists() else None,
            "total_gpu_hours": nll_data.get("total_gpu_hours") if isinstance(nll_data, dict) else None,
        },
        "model_specs": MODEL_SPECS,
        "deciding_primary_reads": DECIDING_PRIMARY_READS,
        "locked_falsifier_readings": {
            "deciding_primary_reads": {
                "b3_registered_clause_end_jung_figures": b3_falsifier.get(dec_b3, {}).get("jung_figures"),
                "b3_registered_clause_end_all_4_families": b3_falsifier.get(dec_b3),
                "b1_registered_word_mean_myth323": b1_falsifier.get(dec_b1),
            },
            "secondary_companion_reads": {
                "b3_exploratory_word_mean_all_4_families": b3_falsifier.get(sec_b3),
                "b1_legacy_clause_end_myth323": b1_falsifier.get(sec_b1),
            },
            "b3_by_read_and_family": b3_falsifier,
            "b1_myth323_by_read": b1_falsifier,
        },
        "reading_competence_beside_gains": reading_competence_beside_gains,
        "reading_competence_full_nll": nll_models if nll_data is not None else None,
        "secondary_contrasts_point3": secondary_contrasts,
        "b3_role_figures": b3_results,
        "b1_classic_myth": b1_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[CODEONLY_SCORE_DONE] {args.out_json.name} sha={sha256_file(args.out_json)[:12]} elapsed={report['elapsed_sec']}s", flush=True)
    print("LOCKED FALSIFIER READINGS (DECIDING PRIMARY READS — B3 clause_end + B1 word_mean):", flush=True)
    if dec_b3 in b3_falsifier:
        print(f"  DECIDING B3[{dec_b3}][jung_figures]: {b3_falsifier[dec_b3]['jung_figures']}", flush=True)
    if dec_b1 in b1_falsifier:
        print(f"  DECIDING B1[{dec_b1}][myth323]: {b1_falsifier[dec_b1]}", flush=True)
    if "deciding_primary_reads" in secondary_contrasts:
        sc = secondary_contrasts["deciding_primary_reads"]
        print("SECONDARY POINT 3B (CODE-VOCABULARY LEAKAGE on deciding B3 clause_end):", flush=True)
        for gname, lrec in sc["secondary_3b_code_vocabulary_leakage"].items():
            print(f"  {gname}: ci9875={lrec['reading_ci9875']} | ci95={lrec['reading_ci95']}", flush=True)


def run_self_test() -> None:
    print("=== Running --mode self_test (CPU only, zero GPU) ===")
    try:
        import archetype_probe_v1 as AP
        ci95_fn, ci9875_fn = AP.ci_95, AP.ci_9875
    except ImportError:
        ci95_fn = lambda a: [round(float(np.quantile(a, 0.025)), 6), round(float(np.quantile(a, 0.975)), 6)]
        ci9875_fn = lambda a: [round(float(np.quantile(a, 0.00625)), 6), round(float(np.quantile(a, 0.99375)), 6)]

    class DummyMod:
        pass

    # 1. Test Llama/Qwen3 layout
    m1 = DummyMod(); m1.model = DummyMod(); m1.model.layers = [1, 2]; m1.model.embed_tokens = "emb1"
    assert find_decoder_layers_and_embed_any(m1) == ([1, 2], "emb1")
    # 2. Test GPT-2 / GPTBigCode (CodeParrot / SantaCoder) layout
    m2 = DummyMod(); m2.transformer = DummyMod(); m2.transformer.h = [1, 2, 3]; m2.transformer.wte = "emb2"
    assert find_decoder_layers_and_embed_any(m2) == ([1, 2, 3], "emb2")
    # 3. Test GPT-NeoX (PolyCoder) layout
    m3 = DummyMod(); m3.gpt_neox = DummyMod(); m3.gpt_neox.layers = [1, 2, 3, 4]; m3.gpt_neox.embed_in = "emb3"
    assert find_decoder_layers_and_embed_any(m3) == ([1, 2, 3, 4], "emb3")
    assert len(ALL_7_MODELS) == 7 and len(PURE_CODE_3) == 3 and len(RAND_INIT_2) == 2
    assert all(not spec["trust_remote_code"] for spec in MODEL_SPECS.values())
    assert DECIDING_PRIMARY_READS["b3_role_figures"] == "registered_clause_end"
    assert DECIDING_PRIMARY_READS["b1_classic_myth"] == "registered_word_mean_primary"

    # 4. Test locked falsifier verdict rule (unchanged: null, hit, sub-half)
    rng = np.random.default_rng(133819)
    ri_b = [rng.normal(0.002, 0.005, 2000), rng.normal(0.003, 0.005, 2000)]
    pr_b = [rng.normal(0.080, 0.006, 2000)]
    pc_null_b = [rng.normal(0.005, 0.005, 2000) for _ in range(3)]
    v_null = _evaluate_falsifier_verdict(pc_null_b, ri_b, pr_b, [0.005, 0.005, 0.005], [0.002, 0.003], [0.080], ci95_fn, ci9875_fn)
    assert v_null["falsifier_triggered"] is False
    pc_hit_b = [rng.normal(0.060, 0.005, 2000) for _ in range(3)]
    v_hit = _evaluate_falsifier_verdict(pc_hit_b, ri_b, pr_b, [0.060, 0.060, 0.060], [0.002, 0.003], [0.080], ci95_fn, ci9875_fn)
    assert v_hit["falsifier_triggered"] is True
    pc_mid_b = [rng.normal(0.028, 0.005, 2000) for _ in range(3)]
    v_mid = _evaluate_falsifier_verdict(pc_mid_b, ri_b, pr_b, [0.028, 0.028, 0.028], [0.002, 0.003], [0.080], ci95_fn, ci9875_fn)
    assert v_mid["falsifier_triggered"] is False

    # 5. Test Point 2 NLL aggregation math (token-weighted vs story-mean & bits-per-byte)
    ns = np.array([20.0, 60.0], dtype=np.float64)
    tc = np.array([10, 20], dtype=np.int64)
    nb = np.array([40, 80], dtype=np.int64)
    agg = _aggregate_nll_subset(ns, tc, nb)
    assert abs(agg["token_weighted_mean_nll_nats"] - (80.0 / 30.0)) < 1e-5
    assert abs(agg["story_mean_per_token_nll_nats"] - 2.5) < 1e-5
    assert abs(agg["bits_per_byte"] - (80.0 / (np.log(2.0) * 120.0))) < 1e-5

    # 6. Test Point 3a (social_geometry_specifically_missing) & Point 3b (code_vocabulary_leakage)
    def _mk_mock(b3_map: dict[str, dict[str, float]], b1_myth: dict[str, float], b1_tech: dict[str, float]):
        b3_r, b1_p, b1_e = {}, {}, {}
        for m in ALL_7_MODELS:
            b3_r[m] = {
                "selected_depth_d7": {
                    "d7_within_family": {"by_family": {f: {"fusion_gain": b3_map[m][f]} for f in b3_map[m]}},
                    "_boot_gains_by_fam": {f: rng.normal(b3_map[m][f], 0.004, 2000) for f in b3_map[m]},
                }
            }
            b1_p[m] = {"primary1_at_d_star": {"d2a_fusion_gain": b1_myth[m], "_gain_boot": rng.normal(b1_myth[m], 0.005, 2000)}}
            b1_e[m] = {
                "matched_F124_myth": {"d2a_fusion_gain": b1_myth[m]},
                "per_control_kind": {"technical_mechanisms": {"d2a_fusion_gain": b1_tech[m], "_gain_boot": rng.normal(b1_tech[m], 0.005, 2000)}},
            }
        return _evaluate_secondary_contrasts(b3_r, b1_p, b1_e, ci95_fn, ci9875_fn)

    # Synthetic scenario: pure_code_3 has office=0.05, belbin=0.04, tech=0.10, but jung=0.002 & myth=0.003 (near rand_init 0.001)
    b3_leak = {m: {"jung_figures": 0.001, "benne_sheats_group": 0.002, "belbin_team": 0.001, "office_workplace": 0.001} for m in ALL_7_MODELS}
    b1_m = {m: 0.002 for m in ALL_7_MODELS}
    b1_t = {m: 0.002 for m in ALL_7_MODELS}
    for m in PURE_CODE_3:
        b3_leak[m].update({"office_workplace": 0.050, "belbin_team": 0.045, "jung_figures": 0.002})
        b1_t[m] = 0.120
    b3_leak["qwen3_1p7b_base"] = {"jung_figures": 0.080, "benne_sheats_group": 0.075, "belbin_team": 0.070, "office_workplace": 0.040}
    b1_m["qwen3_1p7b_base"] = 0.250
    b1_t["qwen3_1p7b_base"] = 0.220
    sc_leak = _mk_mock(b3_leak, b1_m, b1_t)
    assert sc_leak["secondary_3b_code_vocabulary_leakage"]["pure_code_3"]["code_vocabulary_leakage_ci9875"] is True
    assert all(sc_leak["secondary_3a_within_model_contrasts"][m]["social_geometry_specifically_missing_ci9875"] for m in PURE_CODE_3)
    assert sc_leak["secondary_3a_within_model_contrasts"]["qwen3_1p7b_base"]["social_geometry_specifically_missing_ci9875"] is False

    # Now make jung_figures also strong on pure_code_3 -> neither leakage nor social_missing should trigger!
    for m in PURE_CODE_3:
        b3_leak[m]["jung_figures"] = 0.060
    sc_noleak = _mk_mock(b3_leak, b1_m, b1_t)
    assert sc_noleak["secondary_3b_code_vocabulary_leakage"]["pure_code_3"]["code_vocabulary_leakage_ci9875"] is False
    assert all(not sc_noleak["secondary_3a_within_model_contrasts"][m]["social_geometry_specifically_missing_ci9875"] for m in PURE_CODE_3)

    print("  [PASS] Multi-architecture discovery verified (Llama/Qwen3, GPT-2/GPTBigCode, GPT-NeoX)")
    print("  [PASS] Locked falsifier decision rule verified (null=False, hit=True, sub-half=False)")
    print("  [PASS] Point 2 NLL/bpb aggregation & Point 3a/3b secondary contrast branches verified")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Exploratory Item 133 Section 8.1 Second Falsifier (Code-Only vs. Random-Init vs. Prose)")
    ap.add_argument("--mode", required=True, choices=("self_test", "extract", "nll_competence", "score"))
    ap.add_argument("--models", type=str, default=",".join(ALL_7_MODELS))
    ap.add_argument("--passages-jsonl", type=Path, default=Path("/tmp/g4_dec04/data/passages.jsonl"))
    ap.add_argument("--b1-jsonl", type=Path, default=Path("/tmp/g4_dec04/data/b1_523_locked_for_extract.jsonl"))
    ap.add_argument("--b3-jsonl", type=Path, default=Path("/tmp/g4_dec04/data/b3_214_locked_for_extract.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/codeonly_out"))
    ap.add_argument("--sync-dir", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--clear-cache", action="store_true")
    # Score args (zero hardcoded home usernames)
    ap.add_argument("--states-root", type=Path, default=Path.home() / "systemone" / "partb1_backup_2026_12_01" / "item133_codeonly_states")
    ap.add_argument("--nll-json", type=Path, default=None, help="Optional path to codeonly_nll_competence.json (defaults to <states-root>/codeonly_nll_competence.json)")
    ap.add_argument("--b3-manifest", type=Path, default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "prereg_item133_b3_locked_214_split_manifest.json")
    ap.add_argument("--b1-manifest", type=Path, default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "prereg_item133_b1_locked_523_split_manifest.json")
    ap.add_argument("--b3-static-cache", type=Path, default=Path.home() / "systemone" / "item133_probe_v1_data" / "part_b3_role_figures" / "b3_214_static_embs_cache.npz")
    ap.add_argument("--b1-static-cache", type=Path, default=Path.home() / "systemone" / "item133_probe_v1_data" / "part_b1_disguised_stories" / "b1_523_static_embs_cache.npz")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out-json", type=Path, default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_item133_codeonly_falsifier_report.json")
    args = ap.parse_args()

    if args.mode == "self_test":
        run_self_test()
    elif args.mode == "extract":
        extract_battery(args)
    elif args.mode == "nll_competence":
        nll_competence_battery(args)
    else:
        score_battery_cpu(args)


if __name__ == "__main__":
    main()
