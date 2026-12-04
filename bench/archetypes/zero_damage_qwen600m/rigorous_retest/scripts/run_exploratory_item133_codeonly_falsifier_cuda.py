#!/usr/bin/env python3
"""
Exploratory Pre-Commit — Section 8.1 Second Falsifier: Code-Only / Non-Social-Text Models
on Locked Item 133 B3 (Role Figures) & B1 (Classic Mythic Motifs).

Authority: Author approval (2026-12-04 ~15:06 PT).
Pre-committed STRICTLY BEFORE any GPU capture. Zero training. Zero Mac jobs. Zero paper/ edits.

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
RAND_INIT_2 = ("polycoder_2p7b_randinit", "qwen3_1p7b_randinit")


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
    for rspec in SB3.READ_SPECS:
        rkey = rspec["read_key"]
        rsec = rspec["report_section"]
        print(f"\n[CODEONLY_SCORE] === B3 READ: {rsec} ({rkey}) ===", flush=True)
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

        b3_results[rsec] = {
            "read_key": rkey,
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
    for rspec in SB1.READ_SPECS:
        rkey = rspec["read_key"]
        rsec = rspec["report_section"]
        print(f"\n[CODEONLY_SCORE] === B1 READ: {rsec} ({rkey}) ===", flush=True)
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

        b1_results[rsec] = {
            "read_key": rkey,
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

    report = {
        "status": "EXPLORATORY_ITEM133_CODEONLY_FALSIFIER_COMPLETE",
        "authority_ref": "Author approval (2026-12-04 ~15:06 PT) — Section 8.1 Second Falsifier",
        "zero_story_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "extraction_provenance": ext_meta,
        "model_specs": MODEL_SPECS,
        "locked_falsifier_readings": {
            "b3_by_read_and_family": b3_falsifier,
            "b1_myth323_by_read": b1_falsifier,
        },
        "b3_role_figures": b3_results,
        "b1_classic_myth": b1_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[CODEONLY_SCORE_DONE] {args.out_json.name} sha={sha256_file(args.out_json)[:12]} elapsed={report['elapsed_sec']}s", flush=True)
    print("LOCKED FALSIFIER READINGS (B3 jung_figures + B1 myth323):", flush=True)
    for rk, vf in b3_falsifier.items():
        print(f"  B3[{rk}][jung_figures]: {vf['jung_figures']}", flush=True)
    for rk, vf in b1_falsifier.items():
        print(f"  B1[{rk}][myth323]: {vf}", flush=True)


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

    # 4. Test locked falsifier verdict rule (both triggered and not-triggered branches)
    rng = np.random.default_rng(133819)
    ri_b = [rng.normal(0.002, 0.005, 2000), rng.normal(0.003, 0.005, 2000)]
    pr_b = [rng.normal(0.080, 0.006, 2000)]
    # Branch A: pure_code stays near random-init -> NOT triggered
    pc_null_b = [rng.normal(0.005, 0.005, 2000) for _ in range(3)]
    v_null = _evaluate_falsifier_verdict(pc_null_b, ri_b, pr_b, [0.005, 0.005, 0.005], [0.002, 0.003], [0.080], ci95_fn, ci9875_fn)
    assert v_null["falsifier_triggered"] is False
    # Branch B: pure_code matches >50% of prose and clears rand_init by >0.02 -> TRIGGERED
    pc_hit_b = [rng.normal(0.060, 0.005, 2000) for _ in range(3)]
    v_hit = _evaluate_falsifier_verdict(pc_hit_b, ri_b, pr_b, [0.060, 0.060, 0.060], [0.002, 0.003], [0.080], ci95_fn, ci9875_fn)
    assert v_hit["falsifier_triggered"] is True
    # Branch C: pure_code clears rand_init by +0.025 but < 50% of prose (0.028 < 0.040) -> NOT triggered
    pc_mid_b = [rng.normal(0.028, 0.005, 2000) for _ in range(3)]
    v_mid = _evaluate_falsifier_verdict(pc_mid_b, ri_b, pr_b, [0.028, 0.028, 0.028], [0.002, 0.003], [0.080], ci95_fn, ci9875_fn)
    assert v_mid["falsifier_triggered"] is False

    print("  [PASS] Multi-architecture discovery verified (Llama/Qwen3, GPT-2/GPTBigCode, GPT-NeoX)")
    print("  [PASS] Locked falsifier decision rule verified (null=False, hit=True, sub-half=False)")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Exploratory Item 133 Section 8.1 Second Falsifier (Code-Only vs. Random-Init vs. Prose)")
    ap.add_argument("--mode", required=True, choices=("self_test", "extract", "score"))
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
    else:
        score_battery_cpu(args)


if __name__ == "__main__":
    main()
