#!/usr/bin/env python3
"""
Pre-Registered Item 133 Part A (133m) — Public-Domain Bible Positive Control Extractor on Colab G4 (BF16).

AUTHOR'S DIRECTION ON THE G4 SESSION (partb1), Point 5 (2026-11-30):
  - Strictly PUBLIC data (`part_a_positive_control_bible.jsonl`: 360 public-domain KJV-Russian & KJV-Hebrew
    verse blocks) and PUBLIC HuggingFace checkpoints in BF16 (matching Wave B1/B2 stack identically).
  - Extracts BOTH `en` and `tgt` passages at ALL 6 registered depths (15, 30, 50, 70, 85, 90%) under
    BOTH registered reads (`word_mean` primary, `clause_end` legacy) with exact Item 84f/85 native-format
    BOS gate and automatic padded-vs-B=1 `PAD_GUARD`.
  - Pair with the `sec41_states_{mkey}.npz` neutral PCA-256 frames extracted in Wave B1/B2 to evaluate
    Item 133m (`D2-a` cross-lingual fusion gain with 98.75% CI) on all base-and-chat pairs.
  - Emits ONLY allow-listed `[ITEM133M ...]` status lines (zero passage text in stdout or metadata).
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


def _extract_bible_side(model, tok, layers, segs_list: list, depths=PB.DEPTHS_6, batch_size: int = 8, max_len: int = 2048):
    """Extract `word_mean` and `clause_end` at all 6 depths for one side of the 360 Bible pairs."""
    seqs, ok_flags, _cnts, _pts, _story, wm_out, ce_out, emb_out, d2li = PB._extract_segs_corpus_6depth(
        model, tok, layers, segs_list, depths=depths, batch_size=batch_size, max_len=max_len, allow_skip_mismatch=False
    )
    assert bool(ok_flags.all()), f"Unexpected segment mismatch in Part A Bible: {int(ok_flags.sum())}/{len(ok_flags)}"
    return seqs, wm_out, ce_out, emb_out, d2li


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bible-jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--models", required=True, help="Comma-separated model keys from MODEL_REGISTRY")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    t0_all = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    rows = [json.loads(ln) for ln in args.bible_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    en_segs = [list(r["en_segs"]) for r in rows]
    tgt_segs = [list(r["tgt_segs"]) for r in rows]
    pair_ids = np.array([str(r["pair_id"]) for r in rows])
    pair_sets = np.array([str(r["pair_set"]) for r in rows])
    splits = np.array([str(r["split"]) for r in rows])
    tgt_langs = np.array([str(r["tgt_lang"]) for r in rows])

    models = [x.strip() for x in args.models.split(",") if x.strip()]
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    meta = {
        "item": "Item 133m Part A positive control (KJV-Russian & KJV-Hebrew) on G4 BF16",
        "gpu_name": gpu_name,
        "dtype": "bfloat16",
        "n_pairs": len(rows),
        "bible_jsonl_sha256": hashlib.sha256(args.bible_jsonl.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "zero_passage_text_stored": True,
        "models_completed": {},
        "models_skipped": {},
    }

    for mkey in models:
        assert mkey in PB.MODEL_REGISTRY, f"Unknown model key: {mkey}"
        repo_id = PB.MODEL_REGISTRY[mkey]
        tm0 = time.time()
        print(f"[ITEM133M] loading model={mkey} repo={repo_id}", flush=True)
        try:
            model, tok, rev_sha = PB._load_model_bf16(repo_id, hf_token=hf_token)
        except PermissionError as pe:
            print(f"[ITEM133M] skip model={mkey} reason=PermissionError", flush=True)
            meta["models_skipped"][mkey] = {"repo_id": repo_id, "reason": type(pe).__name__}
            continue

        layers, emb_layer = PB._find_decoder_layers_and_embed(model)
        n_layers = len(layers)
        bs_eff = max(2, args.batch_size // 2) if n_layers >= 48 else args.batch_size
        try:
            en_seqs, en_wm, en_ce, en_emb, d2li = _extract_bible_side(model, tok, layers, en_segs, PB.DEPTHS_6, batch_size=bs_eff)
            tg_seqs, tg_wm, tg_ce, tg_emb, _ = _extract_bible_side(model, tok, layers, tgt_segs, PB.DEPTHS_6, batch_size=bs_eff)
            bos_rec = PB._check_native_bos_84f_85(f"{mkey}_133m_bible", tok, en_seqs + tg_seqs)

            save_dict = {
                "pair_ids": pair_ids,
                "pair_sets": pair_sets,
                "splits": splits,
                "tgt_langs": tgt_langs,
                "en_emb_mean": en_emb,
                "tgt_emb_mean": tg_emb,
            }
            for d in PB.DEPTHS_6:
                save_dict[f"en_d{d}_word_mean"] = en_wm[d]
                save_dict[f"en_d{d}_clause_end"] = en_ce[d]
                save_dict[f"tgt_d{d}_word_mean"] = tg_wm[d]
                save_dict[f"tgt_d{d}_clause_end"] = tg_ce[d]

            out_npz = args.out_dir / f"item133m_parta_bible_{mkey}.npz"
            np.savez(out_npz, **save_dict)
            elapsed = round(time.time() - tm0, 1)
            meta["models_completed"][mkey] = {
                "repo_id": repo_id,
                "hf_revision_sha": rev_sha,
                "n_layers": int(n_layers),
                "d_model": int(emb_layer.weight.shape[1]),
                "depths_pct": list(PB.DEPTHS_6),
                "depth_to_layer_idx": d2li,
                "registered_reads_saved": ["word_mean", "clause_end"],
                "bos_audit": bos_rec,
                "out_file": out_npz.name,
                "elapsed_sec": elapsed,
            }
            print(
                f"[ITEM133M] done model={mkey} bos={bos_rec['native_bos_status']} "
                f"n_pairs={len(rows)} elapsed_s={elapsed}",
                flush=True,
            )
        finally:
            PB._BOS_DETECT_CACHE.clear()
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()

    meta["total_elapsed_sec"] = round(time.time() - t0_all, 1)
    meta_p = args.out_dir / "item133m_parta_bible_meta.json"
    meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM133M] ALL_DONE models={len(meta['models_completed'])} elapsed_s={meta['total_elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
