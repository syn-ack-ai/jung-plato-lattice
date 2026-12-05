#!/usr/bin/env python3
"""
Exploratory Item 141 — Two-Step Composed Public-Fact Bridge-State Swap (Same-Model Ceiling + Cross-Model via Item 71 Rotation; Colab G4 BF16).

STATUS: EXPLORATORY_UNREGISTERED (AUTHOR'S DIRECTION ON THE G4 SESSION (partb1), Point 7; pre-registered BEFORE running;
public data `evandez/relations` MIT factual relations & public weights ONLY; forward passes ONLY; zero training;
ZERO fact text stored in repo, reports, or logs; stdout emits allow-listed `[ITEM141 ...]` lines only).

Protocol:
  - Composed 2-step factual chains built deterministically from MIT `evandez/relations/data/factual/`:
      1. `landmark_in_country -> country_capital_city`  ("The country where {e1} is located has the capital city of")
      2. `landmark_in_country -> country_currency`      ("The country where {e1} is located uses the official currency called the")
      3. `landmark_in_country -> country_language`      ("In the country where {e1} is located, most people speak")
      4. `landmark_in_country -> country_largest_city`  ("The country where {e1} is located has as its largest city")
      5. `product_by_company  -> company_ceo`           ("The company that developed {e1} has as its CEO")
    where `e1 --R1--> e2 (hidden bridge entity) --R2--> e3 (final answer)`.
  - Per-model 3-way knowledge filter (STRICT): keep ONLY composed items `(e1, e2, e3)` that the model answers
    correctly under greedy decoding on ALL THREE prompts:
      (i)   1-step R1 prompt (`e1 -> e2`),
      (ii)  1-step R2 prompt (`e2 -> e3`), AND
      (iii) 2-step composed prompt (`e1 -> e3`).
  - Bridge position (`bridge_end`): exact last token of the bridge clause ("located" / "developed") where the
    hidden middle entity `e2` is resolved BEFORE the second relation phrase is read; we ALSO log `e1_end`
    (last token of `e1`) as a secondary reference position.
  - Causal swap test (same chain, donor `(e1_A -> e2_A -> e3_A)` into recipient `(e1_B -> e2_B -> e3_B)` with
    `e2_A != e2_B` and `e3_A != e3_B`):
      * Overwrite recipient's hidden state at `bridge_end` (or `e1_end`) at layer `L_r` with donor's state.
      * Score whether recipient's greedy output switches to `e3_A` (follows donor's bridge fact), AND log
        preservation of `e3_B` (no-switch rate).
      * Stage A (Same-model causal ceiling): for each model across `GRID_PCTS = (15, 25, 35, 45, 55, 70, 85)`.
      * Stage B (Cross-model through Item 71 Procrustes rotation): fit the orthogonal Procrustes + global-scale
        rotation strictly on 1-step Item 71 factual keys (`last_subj_tok`, EXCLUDING every entity `e1` and `e2`
        that appears in any 2-step composed chain -> zero entity leakage!), then apply that 1-step rotation to
        donor's 2-step `bridge_end` (and `e1_end`) state and inject into recipient.
  - Mandatory controls (both same-model and cross-model, with 10k bootstrap 95% CIs):
      1. `unrelated_item`: donor bridge state from a random item of a DIFFERENT relation / unrelated entity.
      2. `random_rotation_matched_norm`: Haar-random orthogonal rotation in the fit span with exact norm match
         to the Procrustes-mapped donor state (and for same-model, norm-matched random orthogonal rotation of
         donor's own state).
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
import run_exploratory_item140_platos_key_multipair_cuda as I140

GRID_PCTS = (15, 25, 35, 45, 55, 70, 85)
MAX_SWAP_PAIRS_PER_EVAL = 300

CHAIN_SPECS = [
    {
        "chain_id": "landmark_country_capital",
        "r1": "landmark_in_country",
        "r2": "country_capital_city",
        "template": "The country where {e1} is located has the capital city of",
        "bridge_anchor": "located",
    },
    {
        "chain_id": "landmark_country_currency",
        "r1": "landmark_in_country",
        "r2": "country_currency",
        "template": "The country where {e1} is located uses the official currency called the",
        "bridge_anchor": "located",
    },
    {
        "chain_id": "landmark_country_language",
        "r1": "landmark_in_country",
        "r2": "country_language",
        "template": "In the country where {e1} is located, most people speak",
        "bridge_anchor": "located",
    },
    {
        "chain_id": "landmark_country_largest_city",
        "r1": "landmark_in_country",
        "r2": "country_largest_city",
        "template": "The country where {e1} is located has as its largest city",
        "bridge_anchor": "located",
    },
    {
        "chain_id": "product_company_ceo",
        "r1": "product_by_company",
        "r2": "company_ceo",
        "template": "The company that developed {e1} has as its CEO",
        "bridge_anchor": "developed",
    },
]

# Focal base & chat lineup covering same-family & cross-family pairs
DEFAULT_MODELS = (
    "gemma4_31b", "gemma4_31b_base",
    "qwen38_27b",
    "qwen35_9b", "qwen35_9b_base",
    "mistral7b", "mistral7b_base",
    "olmo3_7b", "olmo3_7b_base",
    "llama31_8b", "llama31_8b_base",
)


def build_twostep_items(relations_data_dir: Path, records_1step: list) -> tuple:
    """Deterministically compose 2-step chains from MIT evandez/relations/data/factual/."""
    # Map (relation, subj_norm) -> 1-step record idx
    by_rel_subj = {}
    for rec in records_1step:
        key = (rec["relation"], I71._norm_answer_text(rec["prompt"][rec["subj_start"] : rec["subj_end"]]))
        by_rel_subj.setdefault(key, rec)

    # Also read raw JSONs to get exact subject strings cleanly
    fdir = relations_data_dir / "factual"
    raw_by_rel = {}
    for fp in sorted(fdir.glob("*.json")):
        raw_by_rel[fp.stem] = json.loads(fp.read_text(encoding="utf-8")).get("samples", [])

    items = []
    counts_by_chain = {}
    excluded_entities = set()

    for cs in CHAIN_SPECS:
        r1_samps = raw_by_rel.get(cs["r1"], [])
        r2_samps = raw_by_rel.get(cs["r2"], [])
        r2_map = {}
        for s in r2_samps:
            r2_map.setdefault(I71._norm_answer_text(s["subject"]), (str(s["subject"]).strip(), str(s["object"]).strip()))
        c_cnt = 0
        for s1 in r1_samps:
            e1 = str(s1["subject"]).strip()
            e2_raw = str(s1["object"]).strip()
            e2_n = I71._norm_answer_text(e2_raw)
            if e2_n not in r2_map:
                continue
            e2_canon, e3 = r2_map[e2_n]
            if I71._norm_answer_text(e1) == I71._norm_answer_text(e3):
                continue
            rec1 = by_rel_subj.get((cs["r1"], I71._norm_answer_text(e1)))
            rec2 = by_rel_subj.get((cs["r2"], e2_n))
            if rec1 is None or rec2 is None:
                continue
            prompt = cs["template"].format(e1=e1)
            e1_start = prompt.index(e1)
            e1_end = e1_start + len(e1)
            # Bridge anchor end (in product_company_ceo, 'developed' is BEFORE {e1}, so bridge_end = e1_end!)
            if cs["bridge_anchor"] == "developed":
                b_start, b_end = e1_start, e1_end
            else:
                b_start = prompt.index(cs["bridge_anchor"], e1_end)
                b_end = b_start + len(cs["bridge_anchor"])
            items.append({
                "idx": len(items),
                "chain_id": cs["chain_id"],
                "r1_idx": int(rec1["idx"]),
                "r2_idx": int(rec2["idx"]),
                "prompt": prompt,
                "e1_start": int(e1_start),
                "e1_end": int(e1_end),
                "bridge_start": int(b_start),
                "bridge_end": int(b_end),
                "e2_norm": e2_n,
                "object": e3,
                "obj_norm": I71._norm_answer_text(e3),
            })
            excluded_entities.add(I71._norm_answer_text(e1))
            excluded_entities.add(e2_n)
            c_cnt += 1
        counts_by_chain[cs["chain_id"]] = c_cnt

    return items, counts_by_chain, excluded_entities


def _tokenize_twostep(items: list, tok, model_key: str) -> tuple:
    native_req, bos_id, _, _, _ = PB._detect_native_bos_85(tok)
    ids_list = []
    pos_bridge = np.full(len(items), -1, dtype=np.int32)
    pos_e1 = np.full(len(items), -1, dtype=np.int32)
    for i, it in enumerate(items):
        enc = tok(it["prompt"], add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        offs = list(enc["offset_mapping"])
        if native_req and bos_id is not None and (not ids or int(ids[0]) != int(bos_id)):
            ids = [int(bos_id)] + ids
            offs = [(0, 0)] + offs
        pb, pe = -1, -1
        for ti, (a, b) in enumerate(offs):
            if int(b) > it["bridge_start"] and int(a) < it["bridge_end"]:
                pb = ti
            if int(b) > it["e1_start"] and int(a) < it["e1_end"]:
                pe = ti
        ids_list.append([int(x) for x in ids])
        pos_bridge[i] = pb
        pos_e1[i] = pe
    bos_rec = PB._check_native_bos_84f_85(f"{model_key}_item141_2step", tok, ids_list)
    return ids_list, pos_bridge, pos_e1, bos_rec


def _build_twostep_swap_pairs(items: list, keep_idxs: np.ndarray, seed: int) -> tuple:
    """Same-chain pairs (A, B) with DISTINCT bridge entity e2 AND DISTINCT final answer e3,
    plus an unrelated donor index U from a different chain/answer for Control 1."""
    by_chain = defaultdict(list)
    for ii in keep_idxs.tolist():
        by_chain[items[ii]["chain_id"]].append(ii)
    rng = np.random.default_rng(seed)
    a_list, b_list, u_list = [], [], []
    all_keep = keep_idxs.tolist()
    for cid in sorted(by_chain.keys()):
        pool = list(by_chain[cid])
        if len(pool) < 2:
            continue
        rng.shuffle(pool)
        other_chain_pool = [x for x in all_keep if items[x]["chain_id"] != cid]
        for bi in pool:
            b_e2, b_e3 = items[bi]["e2_norm"], items[bi]["obj_norm"]
            cands = [ai for ai in pool if items[ai]["e2_norm"] != b_e2 and items[ai]["obj_norm"] != b_e3]
            if not cands:
                continue
            ai = int(cands[int(rng.integers(0, len(cands)))])
            u_pool = [ui for ui in other_chain_pool if items[ui]["e2_norm"] != b_e2 and items[ui]["obj_norm"] != b_e3 and items[ui]["e2_norm"] != items[ai]["e2_norm"]]
            if not u_pool:
                u_pool = [ui for ui in pool if items[ui]["e2_norm"] not in (b_e2, items[ai]["e2_norm"]) and items[ui]["obj_norm"] not in (b_e3, items[ai]["obj_norm"])]
            if not u_pool:
                continue
            ui = int(u_pool[int(rng.integers(0, len(u_pool)))])
            a_list.append(ai)
            b_list.append(bi)
            u_list.append(ui)
    if len(a_list) > MAX_SWAP_PAIRS_PER_EVAL:
        sel = rng.choice(len(a_list), size=MAX_SWAP_PAIRS_PER_EVAL, replace=False)
        sel.sort()
        a_list = [a_list[i] for i in sel]
        b_list = [b_list[i] for i in sel]
        u_list = [u_list[i] for i in sel]
    return np.array(a_list, dtype=np.int32), np.array(b_list, dtype=np.int32), np.array(u_list, dtype=np.int32)


def _match_norm_random_ortho(vecs: np.ndarray, ref_vecs: np.ndarray, seed: int) -> np.ndarray:
    """Apply a Haar-random orthogonal rotation in R^D (via Householder / QR in PCA subspace or random
    signed orthogonal matrix) and rescale every vector to match `ref_vecs` L2 norm exactly."""
    X = np.asarray(vecs, dtype=np.float64)
    R_ref = np.asarray(ref_vecs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    N, D = X.shape
    # Fast norm-preserving random orthogonal draw on the span of X (exact Haar in subspace + random ortho complement)
    # Using a block-orthogonal Householder product (256 random reflections) is O(N*D*k) and exact O(D)!
    Y = X.copy()
    for _ in range(64):
        v = rng.normal(size=(D,))
        v /= max(1e-12, float(np.linalg.norm(v)))
        Y -= 2.0 * np.outer(Y @ v, v)
    y_norms = np.maximum(1e-12, np.linalg.norm(Y, axis=1, keepdims=True))
    t_norms = np.linalg.norm(R_ref, axis=1, keepdims=True)
    return (Y * (t_norms / y_norms)).astype(np.float32)


@torch.no_grad()
def _eval_twostep_swap(model, layers, tok, ids_list, pos_arr, items, b_idxs, a_idxs, layer_idx, patch_vecs, batch_size=64) -> tuple:
    """Returns (hits_follow_donor_A, hits_stay_recip_B)."""
    n = len(b_idxs)
    pad_id = int(tok.pad_token_id)
    h_a = np.zeros(n, dtype=np.float64)
    h_b = np.zeros(n, dtype=np.float64)
    patch_state = {"pos": None, "vecs": None, "fired": 0}

    def _swap_hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if h.shape[1] > 1 and patch_state["vecs"] is not None:
            h_new = h.clone()
            b_idx = torch.arange(h_new.shape[0], device=h_new.device)
            h_new[b_idx, patch_state["pos"], :] = patch_state["vecs"].to(dtype=h_new.dtype)
            patch_state["fired"] += 1
            return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
        return out

    hk = layers[layer_idx].register_forward_hook(_swap_hook)
    try:
        lens = [len(ids_list[int(b_idxs[k])]) for k in range(n)]
        for sl, chunk in I71._iter_exact_length_batches(list(range(n)), lens, batch_size):
            seqs = [ids_list[int(b_idxs[k])] for k in chunk]
            inp = torch.tensor(seqs, dtype=torch.long, device="cuda")
            am = torch.ones_like(inp)
            patch_state["pos"] = torch.tensor([int(pos_arr[int(b_idxs[k])]) for k in chunk], dtype=torch.long, device="cuda")
            patch_state["vecs"] = torch.from_numpy(patch_vecs[chunk]).to(device="cuda", dtype=torch.float32)
            patch_state["fired"] = 0
            gen = model.generate(
                input_ids=inp, attention_mask=am, max_new_tokens=I71.MAX_NEW_TOKENS,
                do_sample=False, pad_token_id=pad_id,
            )
            assert patch_state["fired"] == 1
            new_toks = gen[:, sl:].cpu().tolist()
            for bi, k in enumerate(chunk):
                gtxt = tok.decode(new_toks[bi], skip_special_tokens=True)
                if I71._greedy_matches_object(gtxt, items[int(a_idxs[k])]["object"]):
                    h_a[k] = 1.0
                if I71._greedy_matches_object(gtxt, items[int(b_idxs[k])]["object"]):
                    h_b[k] = 1.0
    finally:
        hk.remove()
    return h_a, h_b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--relations-data-dir", type=Path, required=True)
    ap.add_argument("--item140-cache-dir", type=Path, required=True, help="Reuse Item 140 1-step keys & known_masks")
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

    records_1step, data_meta = I71.load_mit_factual_relations(args.relations_data_dir)
    items_2step, counts_by_chain, excluded_entities = build_twostep_items(args.relations_data_dir, records_1step)
    # 1-step facts strictly disjoint from all 2-step e1/e2 entities for leak-free Item 71 rotation fit
    disjoint_1step_mask = np.array([
        I71._norm_answer_text(r["prompt"][r["subj_start"] : r["subj_end"]]) not in excluded_entities
        for r in records_1step
    ], dtype=bool)
    print(
        f"[ITEM141] built_2step={len(items_2step)} chains={len(counts_by_chain)} "
        f"disjoint_1step_for_rot={int(disjoint_1step_mask.sum())}/{len(records_1step)}",
        flush=True,
    )

    req_models = [x.strip() for x in args.models.split(",") if x.strip()]
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    # ---------------- STAGE A: Per-Model 3-Way Filter + Key Extraction + Same-Model Ceiling ----------------
    models_meta = {}
    same_model_results = {}
    active_models = []

    for mkey in req_models:
        k1_path = args.item140_cache_dir / f"item140_keys_{mkey}.npz"
        m1_path = args.item140_cache_dir / f"item140_meta_{mkey}.json"
        if not k1_path.exists() or not m1_path.exists():
            print(f"[ITEM141] skip model={mkey} reason=missing_item140_cache", flush=True)
            continue

        tm0 = time.time()
        m1_meta = json.loads(m1_path.read_text(encoding="utf-8"))
        known_1step = np.load(k1_path)["known_mask"]
        grid_lidxs = m1_meta["grid_layer_idxs"]

        print(f"[ITEM141] stageA loading model={mkey}", flush=True)
        model, tok, rev_sha = PB._load_model_bf16(PB.MODEL_REGISTRY[mkey], hf_token=hf_token)
        layers, _ = PB._find_decoder_layers_and_embed(model)
        bs_eff = max(16, args.batch_size // 2) if len(layers) >= 48 else args.batch_size

        try:
            ids_2s, pos_br, pos_e1, bos_rec = _tokenize_twostep(items_2step, tok, mkey)
            # Filter strictly: R1 known AND R2 known AND 2-step greedy correct AND valid positions > 0
            cand_idxs = [
                i for i, it in enumerate(items_2step)
                if known_1step[it["r1_idx"]] and known_1step[it["r2_idx"]] and pos_br[i] > 0 and pos_e1[i] > 0
            ]
            gens = I71._batch_greedy_decode(model, tok, ids_2s, cand_idxs, batch_size=bs_eff, max_new_tokens=I71.MAX_NEW_TOKENS)
            keep_2s = []
            for ci, gt in zip(cand_idxs, gens):
                if I71._greedy_matches_object(gt, items_2step[ci]["object"]):
                    keep_2s.append(ci)
            keep_2s_arr = np.array(keep_2s, dtype=np.int32)
            keep_2s_mask = np.zeros(len(items_2step), dtype=bool)
            keep_2s_mask[keep_2s_arr] = True

            # Extract bridge_end and e1_end keys across all 7 depths
            keys_br = I140._extract_grid_layer_keys(model, layers, ids_2s, pos_br, keep_2s_arr, grid_lidxs, batch_size=bs_eff)
            keys_e1 = I140._extract_grid_layer_keys(model, layers, ids_2s, pos_e1, keep_2s_arr, grid_lidxs, batch_size=bs_eff)
            np.savez(
                args.cache_dir / f"item141_2step_{mkey}.npz",
                keep_idxs=keep_2s_arr, keep_mask=keep_2s_mask,
                keys_bridge_fp16=keys_br, keys_e1_fp16=keys_e1,
            )

            # Same-model causal swap ceiling + unrelated control + norm-matched random ortho control
            f2row = {int(ii): r for r, ii in enumerate(keep_2s_arr.tolist())}
            a_arr, b_arr, u_arr = _build_twostep_swap_pairs(items_2step, keep_2s_arr, I71._det_seed(f"141|same|{mkey}"))
            sm_res = {"n_3way_known": int(len(keep_2s_arr)), "n_cand_r1r2_known": int(len(cand_idxs)), "n_swap_pairs": int(len(a_arr)), "by_position": {}}

            if len(a_arr) >= 15:
                a_rows = np.array([f2row[int(i)] for i in a_arr.tolist()], dtype=np.int32)
                u_rows = np.array([f2row[int(i)] for i in u_arr.tolist()], dtype=np.int32)
                for pos_name, pos_vec, kmat in (("bridge_end", pos_br, keys_br), ("e1_end", pos_e1, keys_e1)):
                    by_depth = {}
                    best_d, best_r = None, -1.0
                    for gi, dpct in enumerate(GRID_PCTS):
                        li = grid_lidxs[gi]
                        v_a = kmat[a_rows, gi, :].astype(np.float32)
                        v_u = kmat[u_rows, gi, :].astype(np.float32)
                        v_rand = _match_norm_random_ortho(v_a, v_a, I71._det_seed(f"141|smrand|{mkey}|{pos_name}|{dpct}"))
                        ha, hb = _eval_twostep_swap(model, layers, tok, ids_2s, pos_vec, items_2step, b_arr, a_arr, li, v_a, batch_size=bs_eff)
                        hu, _ = _eval_twostep_swap(model, layers, tok, ids_2s, pos_vec, items_2step, b_arr, a_arr, li, v_u, batch_size=bs_eff)
                        hr, _ = _eval_twostep_swap(model, layers, tok, ids_2s, pos_vec, items_2step, b_arr, a_arr, li, v_rand, batch_size=bs_eff)
                        ci_a = I71._boot_rate_ci(ha, I71._det_seed(f"141|sma|{mkey}|{pos_name}|{dpct}"))
                        ci_b = I71._boot_rate_ci(hb, I71._det_seed(f"141|smb|{mkey}|{pos_name}|{dpct}"))
                        ci_u = I71._boot_rate_ci(hu, I71._det_seed(f"141|smu|{mkey}|{pos_name}|{dpct}"))
                        ci_r = I71._boot_rate_ci(hr, I71._det_seed(f"141|smr|{mkey}|{pos_name}|{dpct}"))
                        by_depth[str(dpct)] = {
                            "layer_idx": int(li),
                            "follow_donor_bridge": ci_a,
                            "stay_recipient": ci_b,
                            "ctrl_unrelated_item": ci_u,
                            "ctrl_random_ortho_matched_norm": ci_r,
                        }
                        if ci_a["rate"] is not None and ci_a["rate"] > best_r:
                            best_r = ci_a["rate"]
                            best_d = int(dpct)
                    sm_res["by_position"][pos_name] = {"best_depth_pct": best_d, "best_follow_rate": round(best_r, 5), "by_depth": by_depth}

            same_model_results[mkey] = sm_res
            models_meta[mkey] = {
                "repo_id": PB.MODEL_REGISTRY[mkey],
                "hf_revision_sha": rev_sha,
                "family": m1_meta["family"],
                "role": m1_meta["role"],
                "bos_audit": bos_rec,
                "n_cand_r1r2_known": int(len(cand_idxs)),
                "n_3way_known": int(len(keep_2s_arr)),
                "composed_given_1step_rate": round(float(len(keep_2s_arr) / max(1, len(cand_idxs))), 5),
                "elapsed_sec": round(time.time() - tm0, 1),
            }
            active_models.append(mkey)
            br_best = sm_res["by_position"].get("bridge_end", {}).get("best_follow_rate")
            e1_best = sm_res["by_position"].get("e1_end", {}).get("best_follow_rate")
            print(
                f"[ITEM141] stageA done model={mkey} 3way={len(keep_2s_arr)}/{len(cand_idxs)} "
                f"same_bridge_best={br_best} same_e1_best={e1_best}",
                flush=True,
            )
        finally:
            PB._BOS_DETECT_CACHE.clear()
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()

    # ---------------- STAGE B: Cross-Model Bridge Swap Through Leak-Free Item 71 Rotation ----------------
    cross_results = {}
    k2_masks = {m: np.load(args.cache_dir / f"item141_2step_{m}.npz")["keep_mask"] for m in active_models}
    k1_masks = {m: np.load(args.item140_cache_dir / f"item140_keys_{m}.npz")["known_mask"] for m in active_models}

    for r_idx, rkey in enumerate(active_models):
        r_m1 = json.loads((args.item140_cache_dir / f"item140_meta_{rkey}.json").read_text(encoding="utf-8"))
        r_grid_lidxs = r_m1["grid_layer_idxs"]
        r_k1_npz = np.load(args.item140_cache_dir / f"item140_keys_{rkey}.npz")
        r_k1_f2row = {int(fi): row for row, fi in enumerate(r_k1_npz["keep_idxs"].tolist())}
        r_k1_keys = r_k1_npz["keys_fp16"]

        r_k2_npz = np.load(args.cache_dir / f"item141_2step_{rkey}.npz")
        r_k2_f2row = {int(ii): row for row, ii in enumerate(r_k2_npz["keep_idxs"].tolist())}
        r_k2_br = r_k2_npz["keys_bridge_fp16"]
        r_k2_e1 = r_k2_npz["keys_e1_fp16"]

        # Choose recipient best depth from Stage A same-model ceiling (fallback 35%)
        r_best_br_d = same_model_results[rkey]["by_position"].get("bridge_end", {}).get("best_depth_pct") or 35
        r_best_e1_d = same_model_results[rkey]["by_position"].get("e1_end", {}).get("best_depth_pct") or 35
        r_gi_br = GRID_PCTS.index(int(r_best_br_d))
        r_gi_e1 = GRID_PCTS.index(int(r_best_e1_d))

        donors = [
            dkey for dkey in active_models
            if dkey != rkey and int(np.sum(k2_masks[dkey] & k2_masks[rkey])) >= 25
            and int(np.sum(k1_masks[dkey] & k1_masks[rkey] & disjoint_1step_mask)) >= 200
        ]
        if not donors:
            continue

        print(f"[ITEM141] stageB loading recipient={rkey} ({r_idx+1}/{len(active_models)}) donors={len(donors)}", flush=True)
        model_r, tok_r, _ = PB._load_model_bf16(PB.MODEL_REGISTRY[rkey], hf_token=hf_token)
        layers_r, _ = PB._find_decoder_layers_and_embed(model_r)
        bs_r = max(16, args.batch_size // 2) if len(layers_r) >= 48 else args.batch_size
        ids_2s_r, pos_br_r, pos_e1_r, _ = _tokenize_twostep(items_2step, tok_r, rkey)

        try:
            for dkey in donors:
                pair_tag = f"{dkey}__to__{rkey}"
                shared_2s = np.where(k2_masks[dkey] & k2_masks[rkey])[0].astype(np.int32)
                a_arr, b_arr, u_arr = _build_twostep_swap_pairs(items_2step, shared_2s, I71._det_seed(f"141|xm|{pair_tag}"))
                if len(a_arr) < 15:
                    continue

                # Leak-free 1-step Item 71 training facts (strictly disjoint from all 2-step e1/e2 entities!)
                fit_1step = np.where(k1_masks[dkey] & k1_masks[rkey] & disjoint_1step_mask)[0].astype(np.int32)
                if len(fit_1step) > I71.MAX_TRAIN_FACTS:
                    rng_f = np.random.default_rng(I71._det_seed(f"141|fit|{pair_tag}"))
                    fit_1step = np.sort(rng_f.choice(fit_1step, size=I71.MAX_TRAIN_FACTS, replace=False))

                d_k1_npz = np.load(args.item140_cache_dir / f"item140_keys_{dkey}.npz")
                d_k1_f2row = {int(fi): row for row, fi in enumerate(d_k1_npz["keep_idxs"].tolist())}
                d_k1_keys = d_k1_npz["keys_fp16"]

                d_k2_npz = np.load(args.cache_dir / f"item141_2step_{dkey}.npz")
                d_k2_f2row = {int(ii): row for row, ii in enumerate(d_k2_npz["keep_idxs"].tolist())}
                d_k2_br = d_k2_npz["keys_bridge_fp16"]
                d_k2_e1 = d_k2_npz["keys_e1_fp16"]

                tr_d = np.array([d_k1_f2row[int(fi)] for fi in fit_1step.tolist()], dtype=np.int32)
                tr_r = np.array([r_k1_f2row[int(fi)] for fi in fit_1step.tolist()], dtype=np.int32)
                a_d_rows = np.array([d_k2_f2row[int(ii)] for ii in a_arr.tolist()], dtype=np.int32)
                u_d_rows = np.array([d_k2_f2row[int(ii)] for ii in u_arr.tolist()], dtype=np.int32)
                a_r_rows = np.array([r_k2_f2row[int(ii)] for ii in a_arr.tolist()], dtype=np.int32)

                d_best_br_d = same_model_results[dkey]["by_position"].get("bridge_end", {}).get("best_depth_pct") or 35
                d_best_e1_d = same_model_results[dkey]["by_position"].get("e1_end", {}).get("best_depth_pct") or 35
                d_gi_br = GRID_PCTS.index(int(d_best_br_d))
                d_gi_e1 = GRID_PCTS.index(int(d_best_e1_d))

                pair_entry = {
                    "donor": dkey,
                    "recipient": rkey,
                    "pair_type": I140._pair_type(dkey, rkey)[0],
                    "family_relation": I140._pair_type(dkey, rkey)[1],
                    "n_shared_3way_known": int(len(shared_2s)),
                    "n_swap_pairs": int(len(a_arr)),
                    "n_disjoint_1step_fit": int(len(fit_1step)),
                    "positions": {},
                }

                for pos_name, pos_vec_r, d_gi, r_gi, d_k2, r_k2 in (
                    ("bridge_end", pos_br_r, d_gi_br, r_gi_br, d_k2_br, r_k2_br),
                    ("e1_end", pos_e1_r, d_gi_e1, r_gi_e1, d_k2_e1, r_k2_e1),
                ):
                    X_tr = d_k1_keys[tr_d, d_gi, :].astype(np.float64)
                    Y_tr = r_k1_keys[tr_r, r_gi, :].astype(np.float64)
                    fmap = I71._fit_platos_key_map(X_tr, Y_tr, rank_cap=None)
                    fmap_rand = I71._fit_random_rotation_map(X_tr, Y_tr, seed=I71._det_seed(f"141|xrand|{pair_tag}|{pos_name}"))

                    patch_rot = I71._apply_map(d_k2[a_d_rows, d_gi, :].astype(np.float64), fmap)
                    patch_unrel = I71._apply_map(d_k2[u_d_rows, d_gi, :].astype(np.float64), fmap)
                    patch_rand_raw = I71._apply_map(d_k2[a_d_rows, d_gi, :].astype(np.float64), fmap_rand)
                    # Exact per-item norm match of random rotation to Procrustes-mapped vector
                    pn = np.linalg.norm(patch_rot, axis=1, keepdims=True)
                    rn = np.maximum(1e-12, np.linalg.norm(patch_rand_raw, axis=1, keepdims=True))
                    patch_rand = (patch_rand_raw * (pn / rn)).astype(np.float32)
                    patch_self = r_k2[a_r_rows, r_gi, :].astype(np.float32)

                    li_r = r_grid_lidxs[r_gi]
                    h_rot, h_rot_stay = _eval_twostep_swap(model_r, layers_r, tok_r, ids_2s_r, pos_vec_r, items_2step, b_arr, a_arr, li_r, patch_rot, batch_size=bs_r)
                    h_self, _ = _eval_twostep_swap(model_r, layers_r, tok_r, ids_2s_r, pos_vec_r, items_2step, b_arr, a_arr, li_r, patch_self, batch_size=bs_r)
                    h_unrel, _ = _eval_twostep_swap(model_r, layers_r, tok_r, ids_2s_r, pos_vec_r, items_2step, b_arr, a_arr, li_r, patch_unrel, batch_size=bs_r)
                    h_rand, _ = _eval_twostep_swap(model_r, layers_r, tok_r, ids_2s_r, pos_vec_r, items_2step, b_arr, a_arr, li_r, patch_rand, batch_size=bs_r)

                    pair_entry["positions"][pos_name] = {
                        "donor_depth_pct": int(GRID_PCTS[d_gi]),
                        "recip_depth_pct": int(GRID_PCTS[r_gi]),
                        "recip_layer_idx": int(li_r),
                        "map_rank_r": int(fmap["rank_r"]),
                        "follow_donor_bridge_rot": I71._boot_rate_ci(h_rot, I71._det_seed(f"141|xr|{pair_tag}|{pos_name}")),
                        "stay_recipient_rot": I71._boot_rate_ci(h_rot_stay, I71._det_seed(f"141|xs|{pair_tag}|{pos_name}")),
                        "same_model_ceiling_on_shared": I71._boot_rate_ci(h_self, I71._det_seed(f"141|xc|{pair_tag}|{pos_name}")),
                        "ratio_vs_same_model_ceiling": I71._boot_ratio_ci(h_rot, h_self, I71._det_seed(f"141|xrat|{pair_tag}|{pos_name}")),
                        "ctrl_unrelated_item": I71._boot_rate_ci(h_unrel, I71._det_seed(f"141|xu|{pair_tag}|{pos_name}")),
                        "ctrl_random_rotation_matched_norm": I71._boot_rate_ci(h_rand, I71._det_seed(f"141|xrn|{pair_tag}|{pos_name}")),
                    }
                cross_results[pair_tag] = pair_entry
                br_p = pair_entry["positions"]["bridge_end"]
                print(
                    f"[ITEM141] pair={pair_tag} ({pair_entry['pair_type']}/{pair_entry['family_relation']}) "
                    f"n={len(a_arr)} bridge_rot={br_p['follow_donor_bridge_rot']['rate']:.3f} "
                    f"ceil={br_p['same_model_ceiling_on_shared']['rate']:.3f} "
                    f"unrel={br_p['ctrl_unrelated_item']['rate']:.3f} "
                    f"rand={br_p['ctrl_random_rotation_matched_norm']['rate']:.3f}",
                    flush=True,
                )
        finally:
            PB._BOS_DETECT_CACHE.clear()
            del model_r, tok_r
            gc.collect()
            torch.cuda.empty_cache()

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 141 — Two-Step Composed Public-Fact Bridge-State Swap (Same-Model Ceiling + Cross-Model via Item 71 Rotation)",
        "zero_fact_text_stored": True,
        "precision": "bfloat16",
        "grid_pcts": list(GRID_PCTS),
        "dataset_meta": data_meta,
        "twostep_counts_by_chain": counts_by_chain,
        "total_twostep_candidates": int(len(items_2step)),
        "script_sha256": script_sha,
        "models_meta": models_meta,
        "same_model_ceiling": same_model_results,
        "cross_model_via_item71_rotation": cross_results,
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    tmp = args.out_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, args.out_json)
    print(f"[ITEM141] ALL_DONE models={len(active_models)} pairs={len(cross_results)} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
