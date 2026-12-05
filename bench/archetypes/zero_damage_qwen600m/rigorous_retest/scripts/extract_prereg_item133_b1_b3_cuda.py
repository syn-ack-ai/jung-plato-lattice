#!/usr/bin/env python3
"""
Pre-Registered Item 133 (B1 Classic & B3 Role Figures) — Dual-Read BF16 GPU Extractor on Colab G4.

AUTHOR'S AMENDMENT TO THE B1/B3 HOLD (2026-11-30, 0d34160):
  - Runs on `partb1` G4 as soon as each build's verifier pass rules are met
    (B1 Classic: full verification complete; B3: every family >= 0.90 & 214-setting build verified).
  - Extracts BOTH registered reads (`word_mean` primary, `clause_end` legacy) plus `emb_mean`,
    `mean_excl_tok0`, and `last_token` across all 6 registered depths (`15, 30, 50, 70, 85, 90%`),
    reusing `extract_partb_108_109_110_111_113b_cuda.py` verbatim for exact native-BOS (`84f/85`)
    and `PAD_GUARD` parity with Wave B1/B2.
  - SCORING STAYS STRICTLY HELD until pre-scoring report review and author reply.
  - ZERO story text printed to stdout or saved in metadata JSON; stdout emits allow-listed
    `[ITEM133_EXT ...]` lines only.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB

DEPTHS_6 = PB.DEPTHS_6

# Section D.2 (Author Reorientation Direction 2026-11-30 22:35 PT):
# Mandatory 12-model lineup = the 6 base models of Item 133z-1 AND their 6 chat twins.
REQUIRED_12_BASE_AND_CHAT_D2 = (
    "gemma4_31b_base", "gemma4_e4b_base", "qwen35_9b_base", "qwen3_06b_base", "mistral7b_base", "olmo3_7b_base",
    "gemma4_31b",      "gemma4_e4b",      "qwen35_9b",      "qwen3_06b",      "mistral7b",      "olmo3_7b",
)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _load_verified_stories(stories_jsonl: Path, dataset_kind: str) -> tuple[list[str], list[dict]]:
    rows = [json.loads(ln) for ln in stories_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    texts = []
    meta_no_text = []
    for i, r in enumerate(rows):
        txt = r.get("story") or r.get("text")
        assert isinstance(txt, str) and len(txt.strip()) > 20, f"Missing story text at row {i}"
        texts.append(txt)
        if dataset_kind == "b1":
            meta_no_text.append({
                "idx": i,
                "story_id": str(r.get("story_id") or r.get("id") or i),
                "family_id": str(r.get("family_id", "")),
                "class_label": str(r.get("class_label") or r.get("kind_class") or ""),
                "control_kind": str(r.get("control_kind") or r.get("subtype") or ""),
                "setting": str(r.get("setting", "")),
                "slot": int(r.get("slot", -1)),
            })
        else:
            meta_no_text.append({
                "idx": i,
                "story_id": str(r.get("story_id") or r.get("id") or i),
                "family": str(r.get("family", "")),
                "role": str(r.get("role", "")),
                "setting_id": str(r.get("setting_id") or r.get("setting") or ""),
            })
    return texts, meta_no_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-kind", type=str, required=True, choices=("b1", "b3"))
    ap.add_argument("--stories-jsonl", type=Path, required=True)
    ap.add_argument(
        "--models",
        type=str,
        default=",".join(REQUIRED_12_BASE_AND_CHAT_D2),
        help="Comma-separated model keys from MODEL_REGISTRY (default = Section D.2 6 base + 6 chat twins)",
    )
    ap.add_argument("--allow-subset", action="store_true", help="Allow running a subset without all 12 D.2 base+chat models")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=2048)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    in_sha = _sha256_file(args.stories_jsonl)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    texts, meta_rows = _load_verified_stories(args.stories_jsonl, args.dataset_kind)
    print(f"[ITEM133_EXT] kind={args.dataset_kind} n_stories={len(texts)} input_sha={in_sha[:12]}", flush=True)

    # Save index/label manifest (ZERO story text!) once
    manifest_p = args.out_dir / f"item133_{args.dataset_kind}_manifest_no_text.json"
    manifest_p.write_text(json.dumps({
        "dataset_kind": args.dataset_kind,
        "n_stories": len(texts),
        "input_jsonl_sha256": in_sha,
        "script_sha256": script_sha,
        "rows_no_text": meta_rows,
    }, indent=2) + "\n", encoding="utf-8")

    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    if not args.allow_subset:
        missing_d2 = [m for m in REQUIRED_12_BASE_AND_CHAT_D2 if m not in model_keys]
        assert not missing_d2, f"Section D.2 requires all 6 base models of 133z-1 and their 6 chat twins; missing={missing_d2}"
    summary = {"dataset_kind": args.dataset_kind, "n_stories": len(texts), "input_sha256": in_sha, "models": {}}

    for mkey in model_keys:
        assert mkey in PB.MODEL_REGISTRY, f"Unknown model key: {mkey}"
        repo_id = PB.MODEL_REGISTRY[mkey]
        tm0 = time.time()
        print(f"[ITEM133_EXT] loading model={mkey} repo={repo_id}", flush=True)
        model, tok, rev_sha = PB._load_model_bf16(repo_id, hf_token=hf_token)
        try:
            layers, emb_layer = PB._find_decoder_layers_and_embed(model)
            seqs, tok_lens, emb_out, mean_out, last_out, word_out, clause_out, d2li = PB._extract_corpus_6depth(
                model, tok, layers, emb_layer, texts, DEPTHS_6,
                batch_size=args.batch_size, max_len=args.max_len,
            )
            bos_audit = PB._check_native_bos_84f_85(mkey, tok, seqs)
            out_npz = args.out_dir / f"item133_{args.dataset_kind}_states_{mkey}.npz"
            pack = {
                "emb_mean": emb_out.astype(np.float16),
                "tok_lens": tok_lens,
            }
            for d in DEPTHS_6:
                pack[f"word_mean_d{d}"] = word_out[d].astype(np.float16)
                pack[f"clause_end_d{d}"] = clause_out[d].astype(np.float16)
                pack[f"mean_excl_tok0_d{d}"] = mean_out[d].astype(np.float16)
                pack[f"last_token_d{d}"] = last_out[d].astype(np.float16)
            np.savez(out_npz, **pack)
            out_sha = _sha256_file(out_npz)
            rec = {
                "repo_id": repo_id,
                "hf_revision_sha": rev_sha,
                "n_layers": len(layers),
                "d_model": int(emb_layer.weight.shape[1]),
                "depth_to_layer_idx": {str(k): int(v) for k, v in d2li.items()},
                "bos_audit": bos_audit,
                "npz_file": out_npz.name,
                "npz_sha256": out_sha,
                "npz_bytes": int(out_npz.stat().st_size),
                "elapsed_sec": round(time.time() - tm0, 1),
            }
            summary["models"][mkey] = rec
            print(
                f"[ITEM133_EXT] DONE kind={args.dataset_kind} model={mkey} bos_ok={rec['bos_audit'].get('bos_84f_gate_passed')} "
                f"mb={rec['npz_bytes']/1e6:.1f} elapsed_s={rec['elapsed_sec']}",
                flush=True,
            )
        finally:
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()

    meta_p = args.out_dir / f"item133_{args.dataset_kind}_extract_meta.json"
    summary["elapsed_sec"] = round(time.time() - t0, 1)
    meta_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM133_EXT] ALL_DONE kind={args.dataset_kind} n_models={len(model_keys)} elapsed_s={summary['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
