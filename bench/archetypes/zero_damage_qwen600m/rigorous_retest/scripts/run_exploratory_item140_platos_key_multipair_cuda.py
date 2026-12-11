#!/usr/bin/env python3
"""
Exploratory Item 140 — Multi-Pair Plato's Key Causal Fact Transfer Across Wave B1/B2 Base & Chat Models (Colab G4 BF16).

STATUS: EXPLORATORY_UNREGISTERED (AUTHOR'S DIRECTION ON THE G4 SESSION (partb1), Point 6; pre-registered BEFORE running;
public data `evandez/relations` MIT factual relations & public weights ONLY; forward passes ONLY; zero training;
ZERO fact text stored in repo, reports, or logs; stdout emits allow-listed `[ITEM140 ...]` lines only).

Protocol:
  - Dataset: MIT `evandez/relations/data/factual/` (26 factual relations, 9,696 facts, kept outside git).
  - Precision & stack: ONE stack (`PyTorch + Transformers`), ONE precision (`bfloat16`), strictly ONE model
    loaded in VRAM at a time across two phases:
      * Phase 1 (per model): Exact Item 84f/85 native-format BOS gate; exact-length zero-padding batched
        greedy decode on all 9,696 facts (`max_new_tokens=12`, word-boundary prefix match); exclude any fact
        where `last_subj_tok == 0`; extract `last_subj_tok` keys at the 7-depth grid
        `GRID_PCTS = (15, 25, 35, 45, 55, 70, 85)` in a single pass and cache `(N_known, 7, d_model)` fp16.
      * Phase 2 (grouped by recipient model — each recipient loaded ONCE):
        - Compute recipient self-swap ceiling at every grid depth `d_r` on held-out test swap pairs.
        - For every ordered pair `(donor -> recipient)` with `>= 300` shared known facts:
            1. Stratified 70/15/15 train/val/test split by relation (train strictly capped at <= 4,500 facts).
            2. Fit centered orthogonal Procrustes + global spread scale at every `(d_d, d_r)` in the 7x7 grid.
            3. Evaluate full 7x7 causal swap grid on `val` (up to `MAX_VAL_SWAPS=150` pairs) and `7x7` MNN matrix.
            4. Compute the best monotone layer path across `d_d = 15..85%` (dynamic programming: `d_r(t) >= d_r(t-1)`
               maximizing sum of val transfer along the path) and the single best val cell `(d_d*, d_r*)`.
            5. On held-out `test` (up to `MAX_TEST_SWAPS=400` pairs):
               - Score `rotation_transfer` at `(d_d*, d_r*)` AND at `mnn_selected` `(d_d_mnn, d_r_mnn)` AND
                 mean/peak along the best monotone layer path.
               - Score `self_swap` ceiling at `d_r*` and `ratio = rotation_transfer / self_swap` (10k bootstrap 95% CI).
               - Score all three Item 71d controls at `(d_d*, d_r*)`:
                 `random_rotation`, `shuffled_pairs_rotation`, `recipient_mean_key`.
               - Apply Item 71f bar: `rotation_transfer >= 0.50 * self_swap` AND every control `<= 0.10`.
  - Pair-type summary: reports `base-base`, `chat-chat`, and `mixed` (`base->chat`, `chat->base`), both overall
    and split by `same_family` vs `cross_family`.
"""
import argparse
from collections import defaultdict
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
import run_exploratory_item71_platos_key_replication_cuda as I71

GRID_PCTS = (15, 25, 35, 45, 55, 70, 85)
MIN_SHARED_FACTS = 300
MAX_VAL_SWAPS = 150
MAX_TEST_SWAPS = 400

DEFAULT_MODELS = (
    "gemma4_31b", "gemma4_31b_base",
    "qwen38_27b",
    "gemma4_e4b", "gemma4_e4b_base",
    "qwen35_9b", "qwen35_9b_base",
    "mistral7b", "mistral7b_base",
    "olmo3_7b", "olmo3_7b_base",
    "qwen3_06b", "qwen3_06b_base",
    "llama31_8b", "llama31_8b_base",
)

MODEL_FAMILY_AND_ROLE = {
    "gemma4_31b":       ("gemma4_31b", "chat"),
    "gemma4_31b_base":  ("gemma4_31b", "base"),
    "qwen38_27b":       ("qwen38_27b", "chat"),
    "gemma4_e4b":       ("gemma4_e4b", "chat"),
    "gemma4_e4b_base":  ("gemma4_e4b", "base"),
    "qwen35_9b":        ("qwen35_9b", "chat"),
    "qwen35_9b_base":   ("qwen35_9b", "base"),
    "mistral7b":        ("mistral7b", "chat"),
    "mistral7b_base":   ("mistral7b", "base"),
    "olmo3_7b":         ("olmo3_7b", "chat"),
    "olmo3_7b_base":    ("olmo3_7b", "base"),
    "qwen3_06b":        ("qwen3_06b", "chat"),
    "qwen3_06b_base":   ("qwen3_06b", "base"),
    "llama31_8b":       ("llama31_8b", "chat"),
    "llama31_8b_base":  ("llama31_8b", "base"),
    "phi4_mini":        ("phi4_mini", "chat"),
}


def _tokenize_native_bos_and_locate_subject(records: list, tok, model_key: str) -> tuple:
    """Enforce exact Item 84f/85 native-format BOS rule and locate exact last_subj_tok via fast offsets."""
    native_req, bos_id, _, _, _ = PB._detect_native_bos_85(tok)
    ids_list = []
    subj_pos = np.full(len(records), -1, dtype=np.int32)
    n_tok0 = 0
    for i, rec in enumerate(records):
        enc = tok(rec["prompt"], add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        offs = list(enc["offset_mapping"])
        if native_req and bos_id is not None and (not ids or int(ids[0]) != int(bos_id)):
            ids = [int(bos_id)] + ids
            offs = [(0, 0)] + offs
        s0, s1 = rec["subj_start"], rec["subj_end"]
        pos = -1
        for ti, (a, b) in enumerate(offs):
            if int(b) > s0 and int(a) < s1:
                pos = ti
        ids_list.append([int(x) for x in ids])
        subj_pos[i] = pos
        if pos == 0:
            n_tok0 += 1
    bos_rec = PB._check_native_bos_84f_85(f"{model_key}_item140", tok, ids_list)
    tok_meta = {
        "bos_audit": bos_rec,
        "n_prompts_last_subj_is_tok0": int(n_tok0),
        "n_prompts_missing_subj_span": int(np.sum(subj_pos < 0)),
    }
    return ids_list, subj_pos, tok_meta


@torch.no_grad()
def _extract_grid_layer_keys(model, layers, ids_list: list, subj_pos: np.ndarray, keep_idxs: np.ndarray, grid_lidxs: list, batch_size: int = 64) -> np.ndarray:
    """Extract `last_subj_tok` hidden states at `grid_lidxs` only -> `(N_keep, G, D)` float16."""
    n_keep = len(keep_idxs)
    G = len(grid_lidxs)
    d_model = int(model.get_input_embeddings().weight.shape[1])
    keys = np.empty((n_keep, G, d_model), dtype=np.float16)

    cur_pos = [None]
    cur_slot = [None]
    hooks = []

    def _mk_hook(gi: int):
        def _hk(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            b_idx = torch.arange(h.shape[0], device=h.device)
            sel = h[b_idx, cur_pos[0], :].detach().to(torch.float16).cpu().numpy()
            keys[cur_slot[0], gi, :] = sel
        return _hk

    for gi, li in enumerate(grid_lidxs):
        hooks.append(layers[li].register_forward_hook(_mk_hook(gi)))

    try:
        lens = [len(ids_list[int(keep_idxs[k])]) for k in range(n_keep)]
        for _sl, chunk in I71._iter_exact_length_batches(list(range(n_keep)), lens, batch_size):
            seqs = [ids_list[int(keep_idxs[k])] for k in chunk]
            inp = torch.tensor(seqs, dtype=torch.long, device="cuda")
            am = torch.ones_like(inp)
            pos_exact = [int(subj_pos[int(keep_idxs[k])]) for k in chunk]
            cur_pos[0] = torch.tensor(pos_exact, dtype=torch.long, device="cuda")
            cur_slot[0] = np.array(chunk, dtype=np.int64)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                PB._forward_hidden_only(model, inp, am)
    finally:
        for h in hooks:
            h.remove()
    return keys


def _best_monotone_path(grid_2d: np.ndarray, grid_pcts: tuple) -> dict:
    """Dynamic programming: choose weakly monotone recipient depth index r[0] <= r[1] <= ... <= r[G-1]
    for donor grid depths d = 0..G-1 maximizing sum_d grid_2d[d, r[d]]."""
    G = grid_2d.shape[0]
    dp = np.full((G, G), -1e9, dtype=np.float64)
    parent = np.full((G, G), -1, dtype=np.int32)
    for r in range(G):
        dp[0, r] = float(grid_2d[0, r])
    for d in range(1, G):
        for r in range(G):
            best_prev = int(np.argmax(dp[d - 1, : r + 1]))
            dp[d, r] = float(dp[d - 1, best_prev]) + float(grid_2d[d, r])
            parent[d, r] = best_prev
    end_r = int(np.argmax(dp[G - 1]))
    path_r = [0] * G
    cur = end_r
    for d in range(G - 1, -1, -1):
        path_r[d] = cur
        cur = int(parent[d, cur])
    steps = [
        {"donor_depth_pct": int(grid_pcts[d]), "recip_depth_pct": int(grid_pcts[path_r[d]]), "val_transfer": round(float(grid_2d[d, path_r[d]]), 5)}
        for d in range(G)
    ]
    vals = [float(grid_2d[d, path_r[d]]) for d in range(G)]
    return {
        "steps": steps,
        "mean_val_transfer": round(float(np.mean(vals)), 5),
        "peak_val_transfer": round(float(np.max(vals)), 5),
        "recip_grid_indices": path_r,
    }


def _pair_type(donor: str, recip: str) -> tuple:
    fd, rd = MODEL_FAMILY_AND_ROLE.get(donor, (donor, "chat"))
    fr, rr = MODEL_FAMILY_AND_ROLE.get(recip, (recip, "chat"))
    if rd == "base" and rr == "base":
        ptype = "base_to_base"
    elif rd == "chat" and rr == "chat":
        ptype = "chat_to_chat"
    elif rd == "base" and rr == "chat":
        ptype = "mixed_base_to_chat"
    else:
        ptype = "mixed_chat_to_base"
    return ptype, ("same_family" if fd == fr else "cross_family")


def _sample_swap_pairs(records: list, fact_idxs: np.ndarray, max_pairs: int, seed: int) -> tuple:
    """Build deterministic same-relation swap pairs (A, B) with obj_norm[A] != obj_norm[B]."""
    by_rel = defaultdict(list)
    for fi in fact_idxs.tolist():
        by_rel[records[fi]["relation"]].append(fi)
    rng = np.random.default_rng(seed)
    a_list, b_list = [], []
    for rname in sorted(by_rel.keys()):
        pool = list(by_rel[rname])
        if len(pool) < 2:
            continue
        rng.shuffle(pool)
        for bi in pool:
            b_obj = records[bi]["obj_norm"]
            cands = [ai for ai in pool if records[ai]["obj_norm"] != b_obj]
            if cands:
                ai = int(cands[int(rng.integers(0, len(cands)))])
                a_list.append(ai)
                b_list.append(bi)
    if len(a_list) > max_pairs:
        sel = rng.choice(len(a_list), size=max_pairs, replace=False)
        sel.sort()
        a_list = [a_list[i] for i in sel]
        b_list = [b_list[i] for i in sel]
    return np.array(a_list, dtype=np.int32), np.array(b_list, dtype=np.int32)


def _split_shared_facts(records: list, shared_idxs: np.ndarray, pair_tag: str) -> dict:
    """70/15/15 relation-stratified split (train <= 4,500) + val/test swap pairs."""
    by_rel = defaultdict(list)
    for fi in shared_idxs.tolist():
        by_rel[records[fi]["relation"]].append(fi)
    rng = np.random.default_rng(I71._det_seed(f"item140|split|{pair_tag}"))
    tr, va, te = [], [], []
    for rname in sorted(by_rel.keys()):
        pool = list(by_rel[rname])
        rng.shuffle(pool)
        n = len(pool)
        if n < 3:
            tr.extend(pool)
            continue
        n_te = max(1, int(round(0.15 * n)))
        n_va = max(1, int(round(0.15 * n)))
        n_tr = max(1, n - n_te - n_va)
        tr.extend(pool[:n_tr])
        va.extend(pool[n_tr : n_tr + n_va])
        te.extend(pool[n_tr + n_va :])
    if len(tr) > I71.MAX_TRAIN_FACTS:
        sel = rng.choice(len(tr), size=I71.MAX_TRAIN_FACTS, replace=False)
        tr = [tr[i] for i in sorted(sel.tolist())]
    tr_arr = np.array(sorted(tr), dtype=np.int32)
    va_arr = np.array(sorted(va), dtype=np.int32)
    te_arr = np.array(sorted(te), dtype=np.int32)
    va_a, va_b = _sample_swap_pairs(records, va_arr, MAX_VAL_SWAPS, I71._det_seed(f"item140|va|{pair_tag}"))
    te_a, te_b = _sample_swap_pairs(records, te_arr, MAX_TEST_SWAPS, I71._det_seed(f"item140|te|{pair_tag}"))
    return {
        "train": tr_arr, "val": va_arr, "test": te_arr,
        "val_a": va_a, "val_b": va_b,
        "test_a": te_a, "test_b": te_b,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--relations-data-dir", type=Path, required=True, help="Path to evandez/relations/data")
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--models", type=str, default=",".join(DEFAULT_MODELS))
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    t0_all = time.time()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    records, data_meta = I71.load_mit_factual_relations(args.relations_data_dir)
    n_facts = len(records)
    req_models = [x.strip() for x in args.models.split(",") if x.strip()]
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    # ---------------- PHASE 1: Per-Model Screening & 7-Depth Key Extraction ----------------
    models_meta = {}
    models_skipped = {}
    active_models = []

    for mkey in req_models:
        assert mkey in PB.MODEL_REGISTRY, f"Unknown model key: {mkey}"
        repo_id = PB.MODEL_REGISTRY[mkey]
        cache_npz = args.cache_dir / f"item140_keys_{mkey}.npz"
        cache_meta = args.cache_dir / f"item140_meta_{mkey}.json"
        if cache_npz.exists() and cache_meta.exists():
            models_meta[mkey] = json.loads(cache_meta.read_text(encoding="utf-8"))
            active_models.append(mkey)
            print(f"[ITEM140] phase1 cached model={mkey} n_known={models_meta[mkey]['n_known_valid']}", flush=True)
            continue

        tm0 = time.time()
        print(f"[ITEM140] phase1 loading model={mkey} repo={repo_id}", flush=True)
        try:
            model, tok, rev_sha = PB._load_model_bf16(repo_id, hf_token=hf_token)
        except PermissionError as pe:
            print(f"[ITEM140] phase1 skip model={mkey} reason=PermissionError", flush=True)
            models_skipped[mkey] = {"repo_id": repo_id, "reason": type(pe).__name__}
            continue

        try:
            assert getattr(tok, "is_fast", False), f"Fast tokenizer required for {mkey}"
            layers, emb_layer = PB._find_decoder_layers_and_embed(model)
            n_layers = len(layers)
            d_model = int(emb_layer.weight.shape[1])
            grid_lidxs = [PB._depth_to_layer_idx(n_layers, p) for p in GRID_PCTS]
            bs_eff = max(16, args.batch_size // 2) if n_layers >= 48 else args.batch_size

            ids_list, subj_pos, tok_meta = _tokenize_native_bos_and_locate_subject(records, tok, mkey)
            valid_pos = subj_pos > 0
            valid_idxs = np.where(valid_pos)[0].tolist()
            gens = I71._batch_greedy_decode(model, tok, ids_list, valid_idxs, batch_size=bs_eff, max_new_tokens=I71.MAX_NEW_TOKENS)
            known_mask = np.zeros(n_facts, dtype=bool)
            for vi, gt in zip(valid_idxs, gens):
                if I71._greedy_matches_object(gt, records[vi]["object"]):
                    known_mask[vi] = True
            keep_idxs = np.where(known_mask)[0].astype(np.int32)
            keys_fp16 = _extract_grid_layer_keys(model, layers, ids_list, subj_pos, keep_idxs, grid_lidxs, batch_size=bs_eff)

            np.savez(cache_npz, keep_idxs=keep_idxs, known_mask=known_mask, keys_fp16=keys_fp16, subj_pos=subj_pos)
            mrec = {
                "model_key": mkey,
                "repo_id": repo_id,
                "hf_revision_sha": rev_sha,
                "family": MODEL_FAMILY_AND_ROLE.get(mkey, (mkey, "chat"))[0],
                "role": MODEL_FAMILY_AND_ROLE.get(mkey, (mkey, "chat"))[1],
                "n_layers": int(n_layers),
                "d_model": int(d_model),
                "grid_pcts": list(GRID_PCTS),
                "grid_layer_idxs": grid_lidxs,
                "n_known_valid": int(len(keep_idxs)),
                "known_rate": round(float(len(keep_idxs) / n_facts), 5),
                "tok_meta": tok_meta,
                "phase1_elapsed_sec": round(time.time() - tm0, 1),
            }
            cache_meta.write_text(json.dumps(mrec, indent=2) + "\n", encoding="utf-8")
            models_meta[mkey] = mrec
            active_models.append(mkey)
            print(
                f"[ITEM140] phase1 done model={mkey} known={len(keep_idxs)}/{n_facts} "
                f"bos={tok_meta['bos_audit']['native_bos_status']} elapsed_s={mrec['phase1_elapsed_sec']}",
                flush=True,
            )
        finally:
            PB._BOS_DETECT_CACHE.clear()
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()

    # Load all cached known masks & keys metadata (keys loaded on-demand per pair to keep RAM tiny)
    known_masks = {m: np.load(args.cache_dir / f"item140_keys_{m}.npz")["known_mask"] for m in active_models}

    # ---------------- PHASE 2: Pairwise Transfer Grouped by Recipient ----------------
    pair_results = {}
    self_swap_by_model = {}

    for r_idx, rkey in enumerate(active_models):
        tr0 = time.time()
        r_npz = np.load(args.cache_dir / f"item140_keys_{rkey}.npz")
        r_keep = r_npz["keep_idxs"]
        r_keys = r_npz["keys_fp16"]  # (N_r, G, D_r)
        r_f2row = {int(fi): row for row, fi in enumerate(r_keep.tolist())}
        r_grid_lidxs = models_meta[rkey]["grid_layer_idxs"]

        donors_for_r = [
            dkey for dkey in active_models
            if dkey != rkey and int(np.sum(known_masks[dkey] & known_masks[rkey])) >= MIN_SHARED_FACTS
        ]
        if not donors_for_r:
            continue

        print(f"[ITEM140] phase2 loading recipient={rkey} ({r_idx+1}/{len(active_models)}) donors={len(donors_for_r)}", flush=True)
        model_r, tok_r, _ = PB._load_model_bf16(PB.MODEL_REGISTRY[rkey], hf_token=hf_token)
        layers_r, _ = PB._find_decoder_layers_and_embed(model_r)
        n_layers_r = len(layers_r)
        bs_r = max(16, args.batch_size // 2) if n_layers_r >= 48 else args.batch_size
        ids_r, subj_pos_r, _ = _tokenize_native_bos_and_locate_subject(records, tok_r, rkey)

        try:
            # Self-swap baseline curve across all 7 depths for this recipient (on a 400-pair own-known sample)
            own_a, own_b = _sample_swap_pairs(records, r_keep, MAX_TEST_SWAPS, I71._det_seed(f"item140|self|{rkey}"))
            own_a_rows = np.array([r_f2row[int(fi)] for fi in own_a.tolist()], dtype=np.int32)
            self_curve = {}
            for gi, dpct in enumerate(GRID_PCTS):
                li = r_grid_lidxs[gi]
                h_self = I71._batch_swapped_greedy_eval(
                    model_r, layers_r, tok_r, ids_r, subj_pos_r, records, own_b, own_a,
                    li, r_keys[own_a_rows, gi, :].astype(np.float32), batch_size=bs_r,
                )
                self_curve[str(dpct)] = I71._boot_rate_ci(h_self, I71._det_seed(f"item140|selfci|{rkey}|{dpct}"))
            self_swap_by_model[rkey] = self_curve

            for d_i, dkey in enumerate(donors_for_r):
                pair_tag = f"{dkey}__to__{rkey}"
                shared_idxs = np.where(known_masks[dkey] & known_masks[rkey])[0].astype(np.int32)
                sp = _split_shared_facts(records, shared_idxs, pair_tag)
                if len(sp["val_a"]) < 20 or len(sp["test_a"]) < 20:
                    continue

                d_npz = np.load(args.cache_dir / f"item140_keys_{dkey}.npz")
                d_keep = d_npz["keep_idxs"]
                d_keys = d_npz["keys_fp16"]
                d_f2row = {int(fi): row for row, fi in enumerate(d_keep.tolist())}

                tr_d = np.array([d_f2row[int(fi)] for fi in sp["train"].tolist()], dtype=np.int32)
                tr_r = np.array([r_f2row[int(fi)] for fi in sp["train"].tolist()], dtype=np.int32)
                va_a_d = np.array([d_f2row[int(fi)] for fi in sp["val_a"].tolist()], dtype=np.int32)
                te_a_d = np.array([d_f2row[int(fi)] for fi in sp["test_a"].tolist()], dtype=np.int32)
                te_a_r = np.array([r_f2row[int(fi)] for fi in sp["test_a"].tolist()], dtype=np.int32)
                va_d_rows = np.array([d_f2row[int(fi)] for fi in sp["val"].tolist()], dtype=np.int32)
                va_r_rows = np.array([r_f2row[int(fi)] for fi in sp["val"].tolist()], dtype=np.int32)

                # Cache centered thin SVDs for all 7 depths of donor & recipient on train split
                G = len(GRID_PCTS)
                svds_d = [I71._compute_centered_svd(d_keys[tr_d, gd, :].astype(np.float64)) for gd in range(G)]
                svds_r = [I71._compute_centered_svd(r_keys[tr_r, gr, :].astype(np.float64)) for gr in range(G)]

                # 7x7 MNN matrix on validation keys
                mnn_mat = I71._compute_mnn_matrix(
                    d_keys[va_d_rows].astype(np.float32),
                    r_keys[va_r_rows].astype(np.float32),
                    k_nn=10,
                )
                mnn_flat = int(np.argmax(mnn_mat))
                mnn_gd, mnn_gr = divmod(mnn_flat, G)

                # Full 7x7 causal transfer grid on validation swap pairs
                val_grid = np.zeros((G, G), dtype=np.float64)
                for gd in range(G):
                    X_tr_gd = d_keys[tr_d, gd, :].astype(np.float64)
                    X_va_a = d_keys[va_a_d, gd, :].astype(np.float64)
                    for gr in range(G):
                        Y_tr_gr = r_keys[tr_r, gr, :].astype(np.float64)
                        fmap = I71._fit_platos_key_map(X_tr_gd, Y_tr_gr, rank_cap=None, svd_x=svds_d[gd], svd_y=svds_r[gr])
                        patch_va = I71._apply_map(X_va_a, fmap)
                        h_va = I71._batch_swapped_greedy_eval(
                            model_r, layers_r, tok_r, ids_r, subj_pos_r, records,
                            sp["val_b"], sp["val_a"], r_grid_lidxs[gr], patch_va, batch_size=bs_r,
                        )
                        val_grid[gd, gr] = float(h_va.mean())

                best_flat = int(np.argmax(val_grid))
                best_gd, best_gr = divmod(best_flat, G)
                mono_path = _best_monotone_path(val_grid, GRID_PCTS)

                # Evaluate held-out TEST at val-selected (best_gd, best_gr) + self-swap + 3 controls + MNN-selected
                fmap_best = I71._fit_platos_key_map(
                    d_keys[tr_d, best_gd, :].astype(np.float64),
                    r_keys[tr_r, best_gr, :].astype(np.float64),
                    rank_cap=None, svd_x=svds_d[best_gd], svd_y=svds_r[best_gr],
                )
                li_best = r_grid_lidxs[best_gr]
                patch_rot = I71._apply_map(d_keys[te_a_d, best_gd, :].astype(np.float64), fmap_best)
                h_rot = I71._batch_swapped_greedy_eval(
                    model_r, layers_r, tok_r, ids_r, subj_pos_r, records,
                    sp["test_b"], sp["test_a"], li_best, patch_rot, batch_size=bs_r,
                )
                h_self_te = I71._batch_swapped_greedy_eval(
                    model_r, layers_r, tok_r, ids_r, subj_pos_r, records,
                    sp["test_b"], sp["test_a"], li_best, r_keys[te_a_r, best_gr, :].astype(np.float32), batch_size=bs_r,
                )

                # Control 1: Haar-random orthogonal rotation at matched spread
                fmap_rand = I71._fit_random_rotation_map(
                    d_keys[tr_d, best_gd, :].astype(np.float64),
                    r_keys[tr_r, best_gr, :].astype(np.float64),
                    seed=I71._det_seed(f"item140|rand|{pair_tag}"),
                    svd_x=svds_d[best_gd], svd_y=svds_r[best_gr],
                )
                h_rand = I71._batch_swapped_greedy_eval(
                    model_r, layers_r, tok_r, ids_r, subj_pos_r, records,
                    sp["test_b"], sp["test_a"], li_best,
                    I71._apply_map(d_keys[te_a_d, best_gd, :].astype(np.float64), fmap_rand), batch_size=bs_r,
                )

                # Control 2: Shuffled-pairs Procrustes rotation
                rng_sh = np.random.default_rng(I71._det_seed(f"item140|shuf|{pair_tag}"))
                perm_tr = rng_sh.permutation(len(tr_r))
                fmap_shuf = I71._fit_platos_key_map(
                    d_keys[tr_d, best_gd, :].astype(np.float64),
                    r_keys[tr_r[perm_tr], best_gr, :].astype(np.float64),
                    rank_cap=None, svd_x=svds_d[best_gd], svd_y=None,
                )
                h_shuf = I71._batch_swapped_greedy_eval(
                    model_r, layers_r, tok_r, ids_r, subj_pos_r, records,
                    sp["test_b"], sp["test_a"], li_best,
                    I71._apply_map(d_keys[te_a_d, best_gd, :].astype(np.float64), fmap_shuf), batch_size=bs_r,
                )

                # Control 3: Recipient train mean key
                mean_vec = np.repeat(fmap_best["my"].astype(np.float32), len(sp["test_a"]), axis=0)
                h_mean = I71._batch_swapped_greedy_eval(
                    model_r, layers_r, tok_r, ids_r, subj_pos_r, records,
                    sp["test_b"], sp["test_a"], li_best, mean_vec, batch_size=bs_r,
                )

                # MNN-selected held-out test transfer
                fmap_mnn = I71._fit_platos_key_map(
                    d_keys[tr_d, mnn_gd, :].astype(np.float64),
                    r_keys[tr_r, mnn_gr, :].astype(np.float64),
                    rank_cap=None, svd_x=svds_d[mnn_gd], svd_y=svds_r[mnn_gr],
                )
                h_mnn = I71._batch_swapped_greedy_eval(
                    model_r, layers_r, tok_r, ids_r, subj_pos_r, records,
                    sp["test_b"], sp["test_a"], r_grid_lidxs[mnn_gr],
                    I71._apply_map(d_keys[te_a_d, mnn_gd, :].astype(np.float64), fmap_mnn), batch_size=bs_r,
                )

                # Evaluate test transfer along all 7 steps of the best monotone path
                mono_test_steps = []
                for gd, gr in enumerate(mono_path["recip_grid_indices"]):
                    fm_s = I71._fit_platos_key_map(
                        d_keys[tr_d, gd, :].astype(np.float64),
                        r_keys[tr_r, gr, :].astype(np.float64),
                        rank_cap=None, svd_x=svds_d[gd], svd_y=svds_r[gr],
                    )
                    h_s = I71._batch_swapped_greedy_eval(
                        model_r, layers_r, tok_r, ids_r, subj_pos_r, records,
                        sp["test_b"], sp["test_a"], r_grid_lidxs[gr],
                        I71._apply_map(d_keys[te_a_d, gd, :].astype(np.float64), fm_s), batch_size=bs_r,
                    )
                    mono_test_steps.append({
                        "donor_depth_pct": int(GRID_PCTS[gd]),
                        "recip_depth_pct": int(GRID_PCTS[gr]),
                        "val_transfer": round(float(val_grid[gd, gr]), 5),
                        "test_transfer": round(float(h_s.mean()), 5),
                    })

                rot_ci = I71._boot_rate_ci(h_rot, I71._det_seed(f"140|rot|{pair_tag}"))
                self_ci = I71._boot_rate_ci(h_self_te, I71._det_seed(f"140|self|{pair_tag}"))
                ratio_ci = I71._boot_ratio_ci(h_rot, h_self_te, I71._det_seed(f"140|rat|{pair_tag}"))
                rand_ci = I71._boot_rate_ci(h_rand, I71._det_seed(f"140|rand|{pair_tag}"))
                shuf_ci = I71._boot_rate_ci(h_shuf, I71._det_seed(f"140|shuf|{pair_tag}"))
                mean_ci = I71._boot_rate_ci(h_mean, I71._det_seed(f"140|mean|{pair_tag}"))
                mnn_ci = I71._boot_rate_ci(h_mnn, I71._det_seed(f"140|mnn|{pair_tag}"))

                ctrls_ok = all((c["rate"] is not None and c["rate"] <= 0.10) for c in (rand_ci, shuf_ci, mean_ci))
                bar_71f = bool(
                    rot_ci["rate"] is not None and self_ci["rate"] is not None
                    and self_ci["rate"] > 0 and (rot_ci["rate"] >= 0.50 * self_ci["rate"]) and ctrls_ok
                )
                ptype, fam_rel = _pair_type(dkey, rkey)

                pair_results[pair_tag] = {
                    "donor": dkey,
                    "recipient": rkey,
                    "pair_type": ptype,
                    "family_relation": fam_rel,
                    "n_shared_known": int(len(shared_idxs)),
                    "n_train": int(len(sp["train"])),
                    "n_val_swaps": int(len(sp["val_a"])),
                    "n_test_swaps": int(len(sp["test_a"])),
                    "best_val_cell": {
                        "donor_depth_pct": int(GRID_PCTS[best_gd]),
                        "recip_depth_pct": int(GRID_PCTS[best_gr]),
                        "donor_layer_idx": int(models_meta[dkey]["grid_layer_idxs"][best_gd]),
                        "recip_layer_idx": int(li_best),
                        "val_transfer": round(float(val_grid[best_gd, best_gr]), 5),
                        "rank_r": int(fmap_best["rank_r"]),
                        "scale": fmap_best["scale"],
                    },
                    "mnn_selected_cell": {
                        "donor_depth_pct": int(GRID_PCTS[mnn_gd]),
                        "recip_depth_pct": int(GRID_PCTS[mnn_gr]),
                        "mnn_overlap": round(float(mnn_mat[mnn_gd, mnn_gr]), 5),
                        "test_transfer": mnn_ci,
                    },
                    "test_at_best_val_cell": {
                        "rotation_transfer": rot_ci,
                        "self_swap": self_ci,
                        "ratio_vs_self_swap": ratio_ci,
                        "controls": {
                            "random_rotation": rand_ci,
                            "shuffled_pairs_rotation": shuf_ci,
                            "recipient_mean_key": mean_ci,
                        },
                        "reproduces_71f_bar": bar_71f,
                    },
                    "val_layer_grid_7x7": [[round(float(x), 4) for x in row] for row in val_grid.tolist()],
                    "mnn_layer_grid_7x7": [[round(float(x), 4) for x in row] for row in mnn_mat.tolist()],
                    "best_monotone_layer_path": {
                        "mean_val_transfer": mono_path["mean_val_transfer"],
                        "mean_test_transfer": round(float(np.mean([s["test_transfer"] for s in mono_test_steps])), 5),
                        "peak_test_transfer": round(float(np.max([s["test_transfer"] for s in mono_test_steps])), 5),
                        "steps": mono_test_steps,
                    },
                }
                print(
                    f"[ITEM140] pair={pair_tag} ({ptype}/{fam_rel}) shared={len(shared_idxs)} "
                    f"rot={rot_ci['rate']:.3f} self={self_ci['rate']:.3f} ratio={ratio_ci['ratio']} "
                    f"ctrl_max={max(rand_ci['rate'], shuf_ci['rate'], mean_ci['rate']):.3f} bar71f={bar_71f}",
                    flush=True,
                )
        finally:
            PB._BOS_DETECT_CACHE.clear()
            del model_r, tok_r
            gc.collect()
            torch.cuda.empty_cache()

        # Incremental checkpoint after every recipient completes
        _write_report(args.out_json, data_meta, models_meta, models_skipped, self_swap_by_model, pair_results, script_sha, t0_all, status=f"IN_PROGRESS_recip_{r_idx+1}_of_{len(active_models)}")

    _write_report(args.out_json, data_meta, models_meta, models_skipped, self_swap_by_model, pair_results, script_sha, t0_all, status="COMPLETE")
    print(f"[ITEM140] ALL_DONE pairs={len(pair_results)} elapsed_s={time.time()-t0_all:.1f}", flush=True)


def _summarize_group(rows: list) -> dict:
    if not rows:
        return {"n_pairs": 0}
    rots = [r["test_at_best_val_cell"]["rotation_transfer"]["rate"] for r in rows]
    selfs = [r["test_at_best_val_cell"]["self_swap"]["rate"] for r in rows]
    rats = [r["test_at_best_val_cell"]["ratio_vs_self_swap"]["ratio"] for r in rows if r["test_at_best_val_cell"]["ratio_vs_self_swap"]["ratio"] is not None]
    bars = [1.0 if r["test_at_best_val_cell"]["reproduces_71f_bar"] else 0.0 for r in rows]
    return {
        "n_pairs": len(rows),
        "mean_rotation_transfer": round(float(np.mean(rots)), 5),
        "median_rotation_transfer": round(float(np.median(rots)), 5),
        "mean_self_swap": round(float(np.mean(selfs)), 5),
        "mean_ratio_vs_self": round(float(np.mean(rats)), 5) if rats else None,
        "median_ratio_vs_self": round(float(np.median(rats)), 5) if rats else None,
        "iqr_ratio_vs_self": [round(float(np.percentile(rats, 25)), 5), round(float(np.percentile(rats, 75)), 5)] if rats else [None, None],
        "n_pass_71f_bar": int(sum(bars)),
        "frac_pass_71f_bar": round(float(np.mean(bars)), 5),
    }


def _write_report(out_json, data_meta, models_meta, models_skipped, self_swap_by_model, pair_results, script_sha, t0_all, status):
    rows = list(pair_results.values())
    by_type = {}
    for pt in ("base_to_base", "chat_to_chat", "mixed_base_to_chat", "mixed_chat_to_base"):
        sub = [r for r in rows if r["pair_type"] == pt]
        by_type[pt] = {
            "all": _summarize_group(sub),
            "cross_family": _summarize_group([r for r in sub if r["family_relation"] == "cross_family"]),
            "same_family": _summarize_group([r for r in sub if r["family_relation"] == "same_family"]),
        }
    mixed_all = [r for r in rows if r["pair_type"].startswith("mixed_")]
    by_type["mixed_all"] = {
        "all": _summarize_group(mixed_all),
        "cross_family": _summarize_group([r for r in mixed_all if r["family_relation"] == "cross_family"]),
        "same_family": _summarize_group([r for r in mixed_all if r["family_relation"] == "same_family"]),
    }

    rep = {
        "status": status,
        "exploratory_only": True,
        "item": "Item 140 — Multi-Pair Plato's Key Fact Transfer Across Wave B1/B2 Models (Base & Chat, Layer-Pair Grid)",
        "zero_fact_text_stored": True,
        "precision": "bfloat16",
        "grid_pcts": list(GRID_PCTS),
        "dataset_meta": data_meta,
        "script_sha256": script_sha,
        "models_meta": models_meta,
        "models_skipped": models_skipped,
        "self_swap_by_model": self_swap_by_model,
        "summary_by_pair_type": by_type,
        "pairs": pair_results,
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    tmp = out_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_json)


if __name__ == "__main__":
    main()
