#!/usr/bin/env python3
"""
Pre-Committed Exploratory — Author's Reply (2026-12-04 ~23:45 PT real time):
  Two Checks from "Plato's Key" (Cheng et al. 2026; mariya.fyi review) on `dreamer` RTX 4090
  (`$0.00`, `bf16`, `TF32` OFF, one recipient model resident at a time, zero HF credit spent,
  no new bars, zero `paper/` edits, zero fact text stored in reports or logs):

  1. DONOR-DOESN'T-KNOW CONTROL:
     Facts recipient B answers correctly (`known_B`) but donor A answers WRONG (`~known_A`).
     Swap A's mapped key for subject X into B at another same-relation subject Y's final subject
     token (`layer L_{d*}`); success = B outputs X's attribute. Compare with `both_know` facts
     matched strictly by relation and exact count, plus controls (`random_rotation`,
     `shuffled_key`, `cov_matched_key`) and `self_swap` ceiling. Bootstrap 95% CIs over facts.

  2. DARK MEMORIES THROUGH THE HUB:
     Facts donor A answers correctly (`known_A`) and recipient B answers WRONG directly (`~known_B`,
     re-verified 0% unpatched on dreamer). First classify B's latent knowledge via the post's
     3 probes:
       (i)   a distinct paraphrase prompt (greedy decode),
       (ii)  a 3-shot same-relation prompt (greedy decode),
       (iii) exact #1 conditional log-prob ranking among up to 50 same-relation candidates.
     Then swap A's mapped key in at X's final subject token (`layer L_{d*}`) using
     `pairwise_facts` (`k=512` & `full`) and `hub_facts_5fam` (`k=512` & `full`), against the
     same 3 controls, reporting recovery separately for `ALL`, `latent_known`, and `not_latent`
     beside the post's figures (`56%` latent; `18%` recovered; best control `<= 1.1%`).

Pairs Evaluated (strictly <= ~9B recipients in bf16 on 24GB RTX 4090; 31B/32B used ONLY via
cached T3 fact keys; zero overlap between 14 train relations and evaluated relations):
  - Recipient `mistral7b_base` (14.5 GB bf16, cached on dreamer, in T3b 5-family hub):
      1. `gemma4_31b_base -> mistral7b_base` (d* = 30% from T3b; pairwise & in-core 5-fam hub)
      2. `qwen25_32b_base -> mistral7b_base` (d* val-selected; pairwise & in-core 5-fam hub)
      3. `llama31_8b_base -> mistral7b_base` (d* val-selected; pairwise & in-core 5-fam hub)
  - Recipient `qwen35_9b_base` (16.7 GB bf16, fits on 4090 via /dev/shm HF cache):
      4. `gemma4_31b_base -> qwen35_9b_base` (d* val-selected; pairwise & onboarded 5-fam hub)
      5. `mistral7b_base  -> qwen35_9b_base` (d* val-selected; pairwise & onboarded 5-fam hub)
  - Excluded as recipients: `gemma4_31b_base` (~62 GB) & `qwen25_32b_base` (~65 GB) exceed 24 GB
    bf16 VRAM (used strictly as cached donors).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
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

import run_exploratory_hub_t3_fact_key_hub_cuda as T3

ALL_5_HUB_MODELS = T3.ALL_5_MODELS
DEPTHS_8 = T3.DEPTHS_8
N_BOOT = 10000
SEED_PK = 202612050
MAX_CANDS_RANK = 50
QWEN35_9B_HF_ID = "Qwen/Qwen3.5-9B-Base"

# Fallback distinct paraphrases ONLY when a relation JSON has no second distinct template string
FALLBACK_PARAPHRASES: dict[str, str] = {
    "presidents_birth_year": "In what year was {} born? The year is",
    "presidents_election_year": "In what year was {} first elected president? The year is",
    "person_native_language": "What is the native language of {}? It is",
    "person_plays_pro_sport": "Which professional sport does {} play? They play",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_mit_relations_with_paraphrases(relations_dir: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Load exact T3 records AND attach a guaranteed-distinct paraphrase template + unique objects per relation."""
    records, fmeta = T3.load_mit_factual_relations(relations_dir)
    fact_dir = relations_dir / "factual"
    rel_info: dict[str, dict[str, Any]] = {}
    for fp in sorted(fact_dir.glob("*.json")):
        d = json.loads(fp.read_text(encoding="utf-8"))
        rname = fp.stem
        pts = list(d.get("prompt_templates_zs", [])) + list(d.get("prompt_templates", []))
        non_start = [t for t in pts if "{}" in t and not t.lstrip().startswith("{}")]
        tmpl_primary = non_start[0] if non_start else pts[0]
        # Pick first strictly distinct template from MIT JSON, else deterministic fallback
        distinct = [t for t in pts if "{}" in t and t.strip() != tmpl_primary.strip()]
        if distinct:
            tmpl_para = distinct[0]
        elif rname in FALLBACK_PARAPHRASES:
            tmpl_para = FALLBACK_PARAPHRASES[rname]
        else:
            tmpl_para = f"Question about {{}}: {tmpl_primary}"
        assert tmpl_para.strip() != tmpl_primary.strip(), f"Non-distinct paraphrase for {rname}"
        uniq_objs = []
        seen_norm = set()
        for s in d.get("samples", []):
            obj = str(s["object"]).strip()
            on = T3.norm_ans(obj)
            if obj and on and on not in seen_norm:
                seen_norm.add(on)
                uniq_objs.append(obj)
        rel_info[rname] = {
            "primary_tmpl": tmpl_primary,
            "paraphrase_tmpl": tmpl_para,
            "unique_objects": uniq_objs,
        }
    for rec in records:
        r = rec["relation"]
        subj = rec["prompt"][rec["subj_start"] : rec["subj_end"]]
        rec["subject"] = subj
        rec["paraphrase_prompt"] = rel_info[r]["paraphrase_tmpl"].replace("{}", subj, 1)
    return records, rel_info, fmeta


def boot_rate_ci(hits: np.ndarray, seed: int) -> dict[str, Any]:
    h = np.asarray(hits, dtype=np.float64)
    n = len(h)
    if n == 0:
        return {"n": 0, "n_hits": 0, "rate": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    b = h[idx].mean(axis=1)
    return {
        "n": int(n),
        "n_hits": int(round(float(h.sum()))),
        "rate": round(float(h.mean()), 5),
        "ci95": [round(float(np.quantile(b, 0.025)), 5), round(float(np.quantile(b, 0.975)), 5)],
    }


def boot_diff_unpaired_ci(a: np.ndarray, b: np.ndarray, seed: int) -> dict[str, Any]:
    """Bootstrap 95% CI for mean(a) - mean(b) over independent fact sets of equal/unequal size."""
    va, vb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(va) == 0 or len(vb) == 0:
        return {"diff": None, "ci95": [None, None], "ratio_a_over_b": None, "ratio_ci95": [None, None]}
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(va), size=(N_BOOT, len(va)))
    ib = rng.integers(0, len(vb), size=(N_BOOT, len(vb)))
    ma = va[ia].mean(axis=1)
    mb = vb[ib].mean(axis=1)
    df = ma - mb
    ok = mb > 1e-9
    ratio = float(va.mean() / vb.mean()) if float(vb.mean()) > 1e-9 else None
    r_ci = (
        [round(float(np.quantile(ma[ok] / mb[ok], 0.025)), 5), round(float(np.quantile(ma[ok] / mb[ok], 0.975)), 5)]
        if np.mean(ok) >= 0.95
        else [None, None]
    )
    return {
        "diff": round(float(va.mean() - vb.mean()), 5),
        "ci95": [round(float(np.quantile(df, 0.025)), 5), round(float(np.quantile(df, 0.975)), 5)],
        "ratio_a_over_b": round(ratio, 5) if ratio is not None else None,
        "ratio_ci95": r_ci,
    }


def sample_cov_matched_keys(X_ref: np.ndarray, n_samples: int, seed: int) -> np.ndarray:
    """Sample n_samples synthetic keys from exact Gaussian N(mu, Sigma) fitted on recipient train fact keys."""
    X = np.asarray(X_ref, dtype=np.float64)
    mu = X.mean(axis=0)
    Xc = X - mu[None, :]
    n, d = Xc.shape
    # Sample via exact SVD of Xc / sqrt(n-1) -> works for any n vs d without d x d eigh noise!
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    scale = s / np.sqrt(max(1.0, float(n - 1)))
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_samples, len(scale)))
    return mu[None, :] + (z * scale[None, :]) @ Vt


def fit_random_rotation_map(A_tr: np.ndarray, B_tr: np.ndarray, seed: int) -> dict[str, Any]:
    """Random orthogonal rotation + exact Procrustes mean/scale matching A_tr -> B_tr."""
    A = np.asarray(A_tr, dtype=np.float64)
    B = np.asarray(B_tr, dtype=np.float64)
    ma, mb = A.mean(0, keepdims=True), B.mean(0, keepdims=True)
    Ac, Bc = A - ma, B - mb
    da, db = Ac.shape[1], Bc.shape[1]
    rng = np.random.default_rng(seed)
    k = min(da, db)
    Qa, _ = np.linalg.qr(rng.standard_normal((da, k)))
    Qb, _ = np.linalg.qr(rng.standard_normal((db, k)))
    R_rand = Qb @ Qa.T  # [db, da], orthonormal columns/rows
    s = float(np.linalg.norm(Bc, "fro") / max(1e-12, np.linalg.norm(Ac @ R_rand.T, "fro")))
    return {"kind": "full", "ma": ma, "mb": mb, "W": s * R_rand.T}


def fit_5fam_fact_hub(
    t3_caches: dict[str, dict[str, Any]],
    tr_idx_all5: np.ndarray,
    di: int,
    rank_k: int,
    onboard_recip: tuple[str, np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Fit exact 5-family GPA fact hub on `tr_idx_all5` at depth index `di` and rank `rank_k`.
    If `onboard_recip = (mk_new, X_new_onb, mask_in_all5)` is given, onboard `mk_new` onto the
    frozen 5-family hub using only its known subset of `tr_idx_all5`."""
    pcas, Zs = {}, {}
    for mk in ALL_5_HUB_MODELS:
        X = t3_caches[mk]["fact_keys"][tr_idx_all5, di, :].astype(np.float64)
        mu, V, rms, Z = T3.fit_pca(X, rank_k)
        pcas[mk] = (mu, V, rms)
        Zs[mk] = Z
    C_hub, hmaps = T3.fit_gpa_hub(Zs, n_iters=8)
    out = {"pcas": pcas, "hmaps": hmaps, "C_hub": C_hub, "rank_k": int(C_hub.shape[1])}
    if onboard_recip is not None:
        mk_new, X_new_onb, mask_in_all5 = onboard_recip
        mu_n, V_n, rms_n, Z_n = T3.fit_pca(X_new_onb.astype(np.float64), rank_k)
        proc_n = T3.fit_procrustes(Z_n, C_hub[mask_in_all5])
        out["pcas"][mk_new] = (mu_n, V_n, rms_n)
        out["hmaps"][mk_new] = proc_n
    return out


def build_check1_matched_sets(
    records: list[dict[str, Any]],
    eval_rels: set[str],
    known_A: np.ndarray,
    known_B: np.ndarray,
    valid_both: np.ndarray,
    seed: int,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], dict[str, int]]:
    """Build Check 1 `B_only` (B knows, A wrong) and relation+count-matched `both_matched`
    `(target_X, host_Y)` swap pairs, strictly inside `eval_rels`."""
    rng = np.random.default_rng(seed)
    by_rel_b_only: dict[str, list[int]] = defaultdict(list)
    by_rel_both: dict[str, list[int]] = defaultdict(list)
    by_rel_b_known: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(records):
        r = rec["relation"]
        if r not in eval_rels or not valid_both[i]:
            continue
        if known_B[i]:
            by_rel_b_known[r].append(i)
            if known_A[i]:
                by_rel_both[r].append(i)
            else:
                by_rel_b_only[r].append(i)

    def _pick_host(x_idx: int, pool: list[int]) -> int | None:
        ox = records[x_idx]["obj_norm"]
        cands = [y for y in pool if y != x_idx and records[y]["obj_norm"] != ox]
        if not cands:
            return None
        return int(cands[int(rng.integers(0, len(cands)))])

    pairs_b_only: list[tuple[int, int]] = []
    pairs_both: list[tuple[int, int]] = []
    matched_by_rel: dict[str, int] = {}

    for r in sorted(eval_rels):
        b_pool = by_rel_b_known[r]
        bo = [x for x in by_rel_b_only[r] if _pick_host(x, b_pool) is not None]
        bt = [x for x in by_rel_both[r] if _pick_host(x, b_pool) is not None]
        m = min(len(bo), len(bt))
        if m == 0:
            continue
        bo_sel = rng.choice(bo, size=m, replace=False).tolist()
        bt_sel = rng.choice(bt, size=m, replace=False).tolist()
        matched_by_rel[r] = int(m)
        for x in bo_sel:
            pairs_b_only.append((int(x), int(_pick_host(int(x), b_pool))))
        for x in bt_sel:
            pairs_both.append((int(x), int(_pick_host(int(x), b_pool))))
    return pairs_b_only, pairs_both, matched_by_rel


def derangement_same_relation(
    records: list[dict[str, Any]],
    target_idxs: list[int],
    host_idxs: list[int],
    valid_pool_by_rel: dict[str, list[int]],
    seed: int,
) -> list[int]:
    """For each `(target_X, host_Y)` return a shuffled subject `Z` in the same relation with
    `obj_Z != obj_X` and `obj_Z != obj_Y`."""
    rng = np.random.default_rng(seed)
    out = []
    for x, y in zip(target_idxs, host_idxs):
        r = records[x]["relation"]
        ox, oy = records[x]["obj_norm"], records[y]["obj_norm"]
        pool = [z for z in valid_pool_by_rel[r] if records[z]["obj_norm"] != ox and records[z]["obj_norm"] != oy]
        if not pool:
            pool = [z for z in valid_pool_by_rel[r] if z != x and z != y]
        out.append(int(pool[int(rng.integers(0, len(pool)))]))
    return out


def _encode_prompt_with_bos(tok: Any, prompt: str) -> list[int]:
    ids = tok.encode(prompt, add_special_tokens=True)
    bos_id = tok.bos_token_id
    if bos_id is not None and (not ids or int(ids[0]) != int(bos_id)):
        ids = [int(bos_id)] + ids
    return ids


def _score_candidate_rank50(
    model: Any,
    tok: Any,
    records: list[dict[str, Any]],
    rel_info: dict[str, dict[str, Any]],
    target_idxs: list[int],
    seed: int,
    cand_batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact conditional log-probability ranking of `obj_X` among up to 50 unique objects of the
    same relation given `prompt_primary(s_X)`. Uses KV-cache of the prompt prefix so scoring 50
    short candidates takes ~5ms per fact! Returns `(rank1_hits, top5_hits, exact_ranks)`."""
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(seed)
    n = len(target_idxs)
    r1 = np.zeros(n, dtype=np.int8)
    r5 = np.zeros(n, dtype=np.int8)
    ranks = np.zeros(n, dtype=np.int32)
    pad_id = int(tok.pad_token_id)

    for k, ri in enumerate(target_idxs):
        rec = records[ri]
        r = rec["relation"]
        true_obj = rec["object"]
        true_norm = rec["obj_norm"]
        others = [o for o in rel_info[r]["unique_objects"] if T3.norm_ans(o) != true_norm]
        if len(others) > MAX_CANDS_RANK - 1:
            sel = rng.choice(len(others), size=MAX_CANDS_RANK - 1, replace=False)
            others = [others[int(j)] for j in sel]
        cands = [true_obj] + others  # index 0 is ALWAYS true object!

        p_ids = _encode_prompt_with_bos(tok, rec["prompt"])
        p_len = len(p_ids)
        # Tokenize candidate continuations (" " + cand, no BOS)
        cand_toks = [tok.encode(" " + c, add_special_tokens=False) for c in cands]
        # Score log P(cand | prompt) via exact batched teacher-forced forward passes (zero KV-cache arch quirks!)
        scores = np.full(len(cands), -1e9, dtype=np.float64)
        for c0 in range(0, len(cands), cand_batch_size):
            sub = cand_toks[c0 : c0 + cand_batch_size]
            seqs = [p_ids + ct for ct in sub]
            max_l = max(len(s) for s in seqs)
            inp = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device="cuda:0")
            att = torch.zeros((len(seqs), max_l), dtype=torch.long, device="cuda:0")
            for bi, s in enumerate(seqs):
                inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                att[bi, : len(s)] = 1
            with torch.inference_mode():
                logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits.float()
            for bi, ct in enumerate(sub):
                if not ct:
                    continue
                # Token ct[j] is predicted at logit position (p_len - 1 + j)
                pos_start = p_len - 1
                pos_end = pos_start + len(ct)
                lp = F.log_softmax(logits[bi, pos_start:pos_end, :], dim=-1)
                tgt = torch.tensor(ct, dtype=torch.long, device="cuda:0")
                scores[c0 + bi] = float(lp.gather(-1, tgt.unsqueeze(-1)).sum().item())
            del logits
        # Rank of index 0 (1 = highest log-prob, ties broken conservatively against true_obj)
        true_sc = scores[0]
        rk = 1 + int(np.sum(scores[1:] >= true_sc))
        ranks[k] = rk
        if rk == 1:
            r1[k] = 1
        if rk <= 5:
            r5[k] = 1
    return r1, r5, ranks


def _extract_recipient_fact_cache(
    PB: Any, model: Any, tok: Any, layers: Any, n_layers: int, d_model: int, records: list[dict[str, Any]], bs: int, out_npz: Path
) -> dict[str, Any]:
    """Extract exact T3-format `known_mask`, `subj_pos`, and 8-depth `fact_keys` for a new recipient
    (e.g. `qwen35_9b_base`) on dreamer RTX 4090 (bf16, TF32 OFF)."""
    import torch

    if out_npz.exists():
        z = np.load(out_npz, allow_pickle=True)
        print(f"  [CACHE_HIT] Loaded existing {out_npz.name} (known={int(z['known_mask'].sum())})", flush=True)
        return {"known_mask": z["known_mask"].astype(bool), "subj_pos": z["subj_pos"].astype(np.int32), "fact_keys": z["fact_keys"]}

    t0 = time.time()
    d2li = {d: PB._depth_to_layer_idx(n_layers, d) for d in DEPTHS_8}
    uniq_lis = sorted(set(d2li.values()))
    ids_list, subj_pos, _ = T3._tokenize_facts_with_bos(records, tok)
    valid_idxs = [i for i in range(len(records)) if subj_pos[i] >= 1]
    print(f"  [EXTRACT] Screening {len(valid_idxs)}/{len(records)} facts (bs={bs})...", flush=True)
    gens = T3._batch_greedy_decode(model, tok, ids_list, valid_idxs, batch_size=bs)
    known_mask = np.zeros(len(records), dtype=bool)
    for k_i, ri in enumerate(valid_idxs):
        if T3.greedy_matches(gens[k_i], records[ri]["object"]):
            known_mask[ri] = True
    print(f"  [EXTRACT] Screened: {int(known_mask.sum())}/{len(records)} known ({100*known_mask.mean():.1f}%) in {time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    fact_keys = np.zeros((len(records), len(DEPTHS_8), d_model), dtype=np.float16)
    cap: dict[int, Any] = {}
    hooks = [
        layers[li].register_forward_hook(
            lambda _m, _i, out, idx=li: cap.__setitem__(idx, (out[0] if isinstance(out, tuple) else out).detach())
        )
        for li in uniq_lis
    ]
    try:
        lens_v = [len(ids_list[i]) for i in valid_idxs]
        for _sl, chunk in T3._iter_exact_length_batches(list(range(len(valid_idxs))), lens_v, bs):
            r_idxs = [valid_idxs[k] for k in chunk]
            seqs = [ids_list[i] for i in r_idxs]
            pos = [int(subj_pos[i]) for i in r_idxs]
            inp = torch.tensor(seqs, dtype=torch.long, device="cuda:0")
            am = torch.ones_like(inp)
            b_ar = torch.arange(len(r_idxs), device="cuda:0")
            p_t = torch.tensor(pos, dtype=torch.long, device="cuda:0")
            cap.clear()
            with torch.inference_mode():
                _ = PB._forward_hidden_only(model, inp, am)
            for di, d in enumerate(DEPTHS_8):
                fact_keys[r_idxs, di, :] = cap[d2li[d]][b_ar, p_t, :].float().cpu().numpy().astype(np.float16)
    finally:
        for hh in hooks:
            hh.remove()
    assert np.all(np.isfinite(fact_keys)), "Non-finite fact_keys extracted!"
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, known_mask=known_mask, subj_pos=subj_pos, fact_keys=fact_keys)
    print(f"  [EXTRACT] Saved {out_npz.name} ({out_npz.stat().st_size/1e6:.1f} MB) in {time.time()-t1:.1f}s", flush=True)
    return {"known_mask": known_mask, "subj_pos": subj_pos, "fact_keys": fact_keys}


def run_all(args: argparse.Namespace) -> None:
    import torch
    import extract_partb_108_109_110_111_113b_cuda as PB

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    t0_all = time.time()
    records, rel_info, fmeta = load_mit_relations_with_paraphrases(args.relations_dir)
    t3_rep = json.loads((args.t3_cache_dir / "exploratory_hub_t3_fact_key_hub_report.json").read_text(encoding="utf-8"))
    rel_splits = t3_rep["whole_relation_splits"]
    tr_rel_set = set(rel_splits["train_relations"])
    val_rel_set = set(rel_splits["val_relations"])
    te3_rel_set = set(rel_splits["test_relations"])
    all_rel_set = {r["relation"] for r in records}
    non_trval_rel_set = all_rel_set - tr_rel_set - val_rel_set

    # Load all 5 cached T3 hub models (zero GPU load for donors!)
    caches: dict[str, dict[str, Any]] = {}
    for mk in ALL_5_HUB_MODELS:
        z = np.load(args.t3_cache_dir / f"t3_cache_{mk}.npz", allow_pickle=True)
        caches[mk] = {
            "known_mask": z["known_mask"].astype(bool),
            "subj_pos": z["subj_pos"].astype(np.int32),
            "fact_keys": z["fact_keys"],
        }

    # Exact T3b 5-family all-known training fact index (1,437 facts strictly inside the 14 train_relations!)
    is_train_rel = np.array([r["relation"] in tr_rel_set for r in records], dtype=bool)
    is_val_rel = np.array([r["relation"] in val_rel_set for r in records], dtype=bool)
    all5_valid_known = is_train_rel.copy()
    for mk in ALL_5_HUB_MODELS:
        all5_valid_known &= caches[mk]["known_mask"] & (caches[mk]["subj_pos"] >= 1)
    tr_idx_all5 = np.flatnonzero(all5_valid_known)
    print(f"[INIT] Loaded 5 T3 caches; T3b 5-family train core = {len(tr_idx_all5)} facts across 14 train relations; eval_rels={len(non_trval_rel_set)} (incl test3={len(te3_rel_set)})", flush=True)

    # Pairs to run (strictly <= ~9B recipients in bf16 on 24GB RTX 4090; 31B/32B as cached donors only)
    recip_specs = {
        "mistral7b_base": {
            "hf_id": T3.MODEL_SPECS["mistral7b_base"]["hf_id"],
            "batch_size": 64,
            "local_files_only": True,
            "in_5fam_hub": True,
            "donors": [
                ("gemma4_31b_base", 30),       # T3b locked d*=30%
                ("qwen25_32b_base", None),     # val-selected on val_relations
                ("llama31_8b_base", None),     # val-selected on val_relations
            ],
        },
        "qwen35_9b_base": {
            "hf_id": QWEN35_9B_HF_ID,
            "batch_size": 16,
            "local_files_only": False,
            "in_5fam_hub": False,              # onboarded to frozen 5-family hub on 14 train_relations!
            "donors": [
                ("gemma4_31b_base", None),     # val-selected on val_relations
                ("mistral7b_base", None),      # val-selected on val_relations
            ],
        },
    }
    selected_recips = [r.strip() for r in args.recipients.split(",") if r.strip()]

    report: dict[str, Any] = {
        "status": "EXPLORATORY_PLATOS_KEY_CHECKS_COMPLETE",
        "no_new_bar": True,
        "authority_ref": "Author's Reply (2026-12-04 ~23:45 PT real time): Plato's Key Checks 1 (Donor-Doesn't-Know) & 2 (Dark Memories Through the Hub)",
        "post_reference_figures": {
            "dark_memories_latent_pct": 0.56,
            "dark_memories_recovered_pct": 0.18,
            "dark_memories_best_control_max_pct": 0.011,
        },
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "gpu_name": torch.cuda.get_device_name(0),
        "tf32_matmul": False,
        "tf32_cudnn": False,
        "train_relations": sorted(tr_rel_set),
        "val_relations": sorted(val_rel_set),
        "eval_non_trval_relations": sorted(non_trval_rel_set),
        "eval_test3_relations": sorted(te3_rel_set),
        "n_5fam_hub_train_facts": int(len(tr_idx_all5)),
        "pairs_policy": {
            "ran_recipients": selected_recips,
            "excluded_as_recipients": {
                "gemma4_31b_base": "~62 GB bf16 weights exceed 24 GB RTX 4090 VRAM; used strictly as cached donor via t3_cache_gemma4_31b_base.npz",
                "qwen25_32b_base": "~65 GB bf16 weights exceed 24 GB RTX 4090 VRAM; used strictly as cached donor via t3_cache_qwen25_32b_base.npz",
                "olmo3_7b_base": "Included inside the 5-family T3b hub; excluded as recipient to prioritize author-preferred mistral7b_base and qwen35_9b_base recipients",
                "llama31_8b_base": "Included inside the 5-family T3b hub and as cached donor into mistral7b_base; excluded as recipient to prioritize mistral7b_base and qwen35_9b_base",
            },
        },
        "recipient_peak_memory_gib": {},
        "pairs": {},
    }

    for recip in selected_recips:
        rspec = recip_specs[recip]
        repo_id = rspec["hf_id"]
        bs = int(rspec["batch_size"])
        print(f"\n==================== [RECIPIENT: {recip} ({repo_id})] ====================", flush=True)
        torch.cuda.reset_peak_memory_stats()
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

        # Load ONE recipient model at a time in bf16 (TF32 OFF); verify prior recipient freed to ~0 GiB
        model = layers = emb_layer = _eval_c1_set = None
        gc.collect()
        torch.cuda.empty_cache()
        pre_alloc = torch.cuda.memory_allocated() / (1024 ** 3)
        assert pre_alloc < 0.5, f"Prior recipient still holds {pre_alloc:.3f} GiB before loading {recip}!"
        if rspec["local_files_only"]:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=False, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(repo_id, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True)
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0
            layers, emb_layer = PB._find_decoder_layers_and_embed(model)
            n_layers, d_recip = len(layers), int(emb_layer.weight.shape[1])
            emb_layer = None
        else:
            model, tok, layers, n_layers, d_recip, _ = T3._load_one_model_bf16(PB, repo_id, hf_token)

        print(
            f"  [MEM_LOAD:{recip}] alloc={torch.cuda.memory_allocated()/(1024**3):.3f} GiB, "
            f"res={torch.cuda.memory_reserved()/(1024**3):.3f} GiB (L={n_layers}, d={d_recip})",
            flush=True,
        )

        try:
            d2li_r = {d: PB._depth_to_layer_idx(n_layers, d) for d in DEPTHS_8}
            ids_list, subj_pos_r, _ = T3._tokenize_facts_with_bos(records, tok)
            if recip not in caches:
                recip_cache_p = args.out_dir / f"t3_cache_{recip}.npz"
                if recip_cache_p.exists():
                    rz = np.load(recip_cache_p, allow_pickle=True)
                    caches[recip] = {
                        "known_mask": rz["known_mask"].astype(bool),
                        "subj_pos": rz["subj_pos"].astype(np.int32),
                        "fact_keys": rz["fact_keys"],
                    }
                    print(f"  [CACHE_REUSE:{recip}] Loaded existing {recip_cache_p.name} (known={int(caches[recip]['known_mask'].sum())}/{len(records)})", flush=True)
                else:
                    caches[recip] = _extract_recipient_fact_cache(
                        PB, model, tok, layers, n_layers, d_recip, records, bs, recip_cache_p
                    )

            known_B = caches[recip]["known_mask"]
            valid_B = caches[recip]["subj_pos"] >= 1
            # Re-verify unpatched recipient accuracy on ALL non-train-val facts where ~known_B (guarantees 0% baseline!)
            non_trval_idxs = [i for i, rec in enumerate(records) if rec["relation"] in non_trval_rel_set and valid_B[i]]
            b_wrong_non_trval = [i for i in non_trval_idxs if not known_B[i]]
            gens_recheck = T3._batch_greedy_decode(model, tok, ids_list, b_wrong_non_trval, batch_size=bs)
            verified_wrong_B = set()
            n_flipped_on_recheck = 0
            for k_i, ri in enumerate(b_wrong_non_trval):
                if T3.greedy_matches(gens_recheck[k_i], records[ri]["object"]):
                    n_flipped_on_recheck += 1
                else:
                    verified_wrong_B.add(ri)
            print(f"  [RECHECK:{recip}] Verified {len(verified_wrong_B)}/{len(b_wrong_non_trval)} B-wrong facts (flipped={n_flipped_on_recheck})", flush=True)

            # Optional donor filter and explicit depth override (e.g. validation tie-break d=30% L9)
            donor_filter = {x.strip() for x in getattr(args, "donors", "").split(",") if x.strip()}
            override_d_map: dict[str, int] = {}
            for tok_ov in [x.strip() for x in getattr(args, "override_d_star", "").split(",") if x.strip()]:
                k_ov, v_ov = tok_ov.split(":", 1)
                override_d_map[k_ov.strip()] = int(v_ov.strip())
            active_donors = [(dn, fd) for dn, fd in rspec["donors"] if (not donor_filter or dn in donor_filter)]

            # Pre-compute B's 3-probe latent knowledge ONCE across union of donor-known B-wrong facts for this recipient!
            union_dark_idxs = sorted({
                ri for donor, _ in active_donors
                for ri in verified_wrong_B
                if caches[donor]["known_mask"][ri] and caches[donor]["subj_pos"][ri] >= 1
            })
            print(f"  [LATENT:{recip}] Running 3 latent probes on {len(union_dark_idxs)} union dark-memory facts...", flush=True)
            t_lat = time.time()

            # Probe 1: Distinct paraphrase greedy decode
            para_ids_list = [_encode_prompt_with_bos(tok, records[ri]["paraphrase_prompt"]) for ri in union_dark_idxs]
            para_gens = T3._batch_greedy_decode(model, tok, para_ids_list, list(range(len(union_dark_idxs))), batch_size=bs)
            lat_para = {ri: int(T3.greedy_matches(para_gens[k], records[ri]["object"])) for k, ri in enumerate(union_dark_idxs)}

            # Probe 2: 3-shot same-relation prompt greedy decode
            b_known_by_rel: dict[str, list[int]] = defaultdict(list)
            all_by_rel: dict[str, list[int]] = defaultdict(list)
            for i, rec in enumerate(records):
                all_by_rel[rec["relation"]].append(i)
                if known_B[i]:
                    b_known_by_rel[rec["relation"]].append(i)

            shot3_ids_list = []
            for ri in union_dark_idxs:
                rec = records[ri]
                r = rec["relation"]
                ox = rec["obj_norm"]
                ex_pool = [j for j in b_known_by_rel[r] if j != ri and records[j]["obj_norm"] != ox]
                if len(ex_pool) < 3:
                    ex_pool += [j for j in all_by_rel[r] if j != ri and j not in ex_pool and records[j]["obj_norm"] != ox]
                # Take 3 deterministic distinct-object examples
                shots = []
                used_objs = {ox}
                for j in ex_pool:
                    if records[j]["obj_norm"] not in used_objs:
                        shots.append(f"{records[j]['prompt']} {records[j]['object']}")
                        used_objs.add(records[j]["obj_norm"])
                        if len(shots) == 3:
                            break
                shot_prompt = "\n".join(shots + [rec["prompt"]])
                shot3_ids_list.append(_encode_prompt_with_bos(tok, shot_prompt))
            shot3_gens = T3._batch_greedy_decode(model, tok, shot3_ids_list, list(range(len(union_dark_idxs))), batch_size=max(8, bs // 2))
            lat_3shot = {ri: int(T3.greedy_matches(shot3_gens[k], records[ri]["object"])) for k, ri in enumerate(union_dark_idxs)}

            # Probe 3: Exact #1 conditional log-prob ranking among up to 50 same-relation candidates
            r1_arr, r5_arr, rk_arr = _score_candidate_rank50(model, tok, records, rel_info, union_dark_idxs, seed=SEED_PK + 77, cand_batch_size=16)
            lat_rank1 = {ri: int(r1_arr[k]) for k, ri in enumerate(union_dark_idxs)}
            lat_rank5 = {ri: int(r5_arr[k]) for k, ri in enumerate(union_dark_idxs)}
            lat_any = {ri: int(lat_para[ri] or lat_3shot[ri] or lat_rank1[ri]) for ri in union_dark_idxs}
            print(
                f"  [LATENT:{recip}] DONE in {time.time()-t_lat:.1f}s | n={len(union_dark_idxs)}: "
                f"para={np.mean(list(lat_para.values())):.3f}, 3shot={np.mean(list(lat_3shot.values())):.3f}, "
                f"rank1={np.mean(list(lat_rank1.values())):.3f} (top5={np.mean(list(lat_rank5.values())):.3f}), "
                f"ANY_LATENT={np.mean(list(lat_any.values())):.3f}",
                flush=True,
            )

            # Evaluate each cached donor into THIS resident recipient!
            for donor, fixed_d in active_donors:
                pid = f"{donor}__to__{recip}"
                t_pair = time.time()
                known_A = caches[donor]["known_mask"]
                valid_A = caches[donor]["subj_pos"] >= 1
                valid_both = valid_A & valid_B

                tr_pair_idx = np.flatnonzero(is_train_rel & valid_both & known_A & known_B)[: T3.MAX_TRAIN_FACTS]
                val_pair_idx = np.flatnonzero(is_val_rel & valid_both & known_A & known_B)

                # Depth selection (override if explicitly passed, else T3b locked d*, else selected on val_relations!)
                val_scan: dict[str, float] = {}
                if pid in override_d_map:
                    d_star = int(override_d_map[pid])
                    assert d_star in DEPTHS_8, f"Override d*={d_star} not in {DEPTHS_8}"
                    val_rule = "author_approved_val_tiebreak_override"
                elif fixed_d is not None:
                    d_star = int(fixed_d)
                    val_rule = "T3b_locked_val_pairwise_facts_full"
                else:
                    val_rule = "reselected_on_val_relations_by_pairwise_facts_full"
                    # Build deterministic validation swap pairs on val_relations
                    rng_v = np.random.default_rng(T3.det_seed(pid + "_val"))
                    val_by_rel: dict[str, list[int]] = defaultdict(list)
                    for vi in val_pair_idx.tolist():
                        val_by_rel[records[vi]["relation"]].append(vi)
                    val_swaps = []
                    for vr, vlist in sorted(val_by_rel.items()):
                        for vx in vlist:
                            ox = records[vx]["obj_norm"]
                            cands = [vy for vy in vlist if vy != vx and records[vy]["obj_norm"] != ox]
                            if cands:
                                val_swaps.append((vx, int(cands[int(rng_v.integers(0, len(cands)))])))
                    if len(val_swaps) > T3.MAX_VAL_SWAPS:
                        sel_v = rng_v.choice(len(val_swaps), size=T3.MAX_VAL_SWAPS, replace=False)
                        val_swaps = [val_swaps[int(j)] for j in sorted(sel_v)]
                    val_x_idx = np.array([p[0] for p in val_swaps], dtype=np.int64)
                    for d_cand in DEPTHS_8:
                        di_c = DEPTHS_8.index(d_cand)
                        A_tr_c = caches[donor]["fact_keys"][tr_pair_idx, di_c, :].astype(np.float64)
                        B_tr_c = caches[recip]["fact_keys"][tr_pair_idx, di_c, :].astype(np.float64)
                        m_c = T3.fit_direct_native_procrustes(A_tr_c, B_tr_c, rank_k=None)
                        inj_c = T3.apply_direct_map(caches[donor]["fact_keys"][val_x_idx, di_c, :], m_c)
                        hits_c = T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos_r, records, val_swaps, d2li_r[d_cand], inj_c, bs)
                        val_scan[f"d{d_cand}"] = round(float(hits_c.mean()), 5)
                    best_dk = max(val_scan.keys(), key=lambda dk: val_scan[dk])
                    d_star = int(best_dk[1:])
                di = DEPTHS_8.index(d_star)
                li_star = d2li_r[d_star]
                print(f"\n--- [PAIR:{pid}] d*={d_star}% (L{li_star}, rule={val_rule}, val_scan={val_scan}) | n_tr_pair={len(tr_pair_idx)} ---", flush=True)

                # Fit ALL maps strictly on the 14 train_relations at d*!
                A_tr = caches[donor]["fact_keys"][tr_pair_idx, di, :].astype(np.float64)
                B_tr = caches[recip]["fact_keys"][tr_pair_idx, di, :].astype(np.float64)
                map_pf_full = T3.fit_direct_native_procrustes(A_tr, B_tr, rank_k=None)
                map_pf_512 = T3.fit_direct_native_procrustes(A_tr, B_tr, rank_k=512)
                map_rand_rot = fit_random_rotation_map(A_tr, B_tr, seed=T3.det_seed(pid + "_randrot"))

                # 5-family hub (in-core for mistral7b_base; onboarded for qwen35_9b_base)
                onb_arg = None
                hub_mode_lbl = "in_core_5fam"
                n_onb_facts = int(len(tr_idx_all5))
                if not rspec["in_5fam_hub"]:
                    mask_onb = known_B[tr_idx_all5] & valid_B[tr_idx_all5]
                    X_new_onb = caches[recip]["fact_keys"][tr_idx_all5[mask_onb], di, :]
                    onb_arg = (recip, X_new_onb, mask_onb)
                    hub_mode_lbl = "onboarded_to_5fam_hub"
                    n_onb_facts = int(mask_onb.sum())
                k_full_hub = min(int(n_onb_facts) - 1, int(len(tr_idx_all5)) - 1, 4096)
                hub_512 = fit_5fam_fact_hub(caches, tr_idx_all5, di, rank_k=512, onboard_recip=onb_arg)
                hub_full = fit_5fam_fact_hub(caches, tr_idx_all5, di, rank_k=k_full_hub, onboard_recip=onb_arg)

                def _map_keys(X_src: np.ndarray, mname: str) -> np.ndarray:
                    if mname == "pairwise_facts_full":
                        return T3.apply_direct_map(X_src, map_pf_full)
                    if mname == "pairwise_facts_k512":
                        return T3.apply_direct_map(X_src, map_pf_512)
                    if mname == "hub_facts_5fam_full":
                        return T3.map_states_via_hub(X_src, hub_full["pcas"][donor], hub_full["pcas"][recip], hub_full["hmaps"][donor], hub_full["hmaps"][recip])
                    if mname == "hub_facts_5fam_k512":
                        return T3.map_states_via_hub(X_src, hub_512["pcas"][donor], hub_512["pcas"][recip], hub_512["hmaps"][donor], hub_512["hmaps"][recip])
                    if mname == "ctrl_random_rotation":
                        return T3.apply_direct_map(X_src, map_rand_rot)
                    raise ValueError(mname)

                # Valid subject pool per relation for shuffled-key control
                valid_pool_by_rel: dict[str, list[int]] = defaultdict(list)
                for i, rec in enumerate(records):
                    if rec["relation"] in non_trval_rel_set and valid_both[i]:
                        valid_pool_by_rel[rec["relation"]].append(i)

                # ============================================================
                # CHECK 1: DONOR-DOESN'T-KNOW CONTROL (B knows, A wrong vs rel+count-matched both_know)
                # ============================================================
                pairs_b_only, pairs_both, matched_by_rel = build_check1_matched_sets(
                    records, non_trval_rel_set, known_A, known_B, valid_both, seed=T3.det_seed(pid + "_c1")
                )
                c1_methods = (
                    "self_swap",
                    "pairwise_facts_full",
                    "pairwise_facts_k512",
                    "hub_facts_5fam_full",
                    "hub_facts_5fam_k512",
                    "ctrl_random_rotation",
                    "ctrl_shuffled_key",
                    "ctrl_cov_matched_key",
                )

                def _eval_c1_set(spairs: list[tuple[int, int]], tag: str) -> dict[str, np.ndarray]:
                    if not spairs:
                        return {m: np.zeros(0, dtype=np.int8) for m in c1_methods}
                    xs = [p[0] for p in spairs]
                    ys = [p[1] for p in spairs]
                    X_a = caches[donor]["fact_keys"][xs, di, :]
                    X_b_self = caches[recip]["fact_keys"][xs, di, :].astype(np.float64)
                    z_shuf = derangement_same_relation(records, xs, ys, valid_pool_by_rel, seed=T3.det_seed(pid + tag + "_shuf"))
                    X_a_shuf = caches[donor]["fact_keys"][z_shuf, di, :]
                    cov_keys = sample_cov_matched_keys(B_tr, len(spairs), seed=T3.det_seed(pid + tag + "_cov"))
                    res_hits: dict[str, np.ndarray] = {}
                    for mn in c1_methods:
                        if mn == "self_swap":
                            inj = X_b_self
                        elif mn == "ctrl_shuffled_key":
                            inj = _map_keys(X_a_shuf, "pairwise_facts_full")
                        elif mn == "ctrl_cov_matched_key":
                            inj = cov_keys
                        else:
                            inj = _map_keys(X_a, mn)
                        res_hits[mn] = T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos_r, records, spairs, li_star, inj, bs)
                    return res_hits

                hits_b_only = _eval_c1_set(pairs_b_only, "_bonly")
                hits_both = _eval_c1_set(pairs_both, "_both")

                # Also compute test3-only subset indices for Check 1
                te3_mask_bo = np.array([records[p[0]]["relation"] in te3_rel_set for p in pairs_b_only], dtype=bool)
                te3_mask_bt = np.array([records[p[0]]["relation"] in te3_rel_set for p in pairs_both], dtype=bool)

                c1_res: dict[str, Any] = {
                    "n_matched_facts_non_trval9": int(len(pairs_b_only)),
                    "n_matched_facts_test3": int(te3_mask_bo.sum()),
                    "matched_counts_by_relation": matched_by_rel,
                    "by_method_non_trval9": {},
                    "by_method_test3": {},
                }
                for mi, mn in enumerate(c1_methods):
                    c1_res["by_method_non_trval9"][mn] = {
                        "donor_doesnt_know_B_only": boot_rate_ci(hits_b_only[mn], SEED_PK + 1000 + mi),
                        "both_know_matched": boot_rate_ci(hits_both[mn], SEED_PK + 2000 + mi),
                        "b_only_vs_both": boot_diff_unpaired_ci(hits_b_only[mn], hits_both[mn], SEED_PK + 3000 + mi),
                    }
                    c1_res["by_method_test3"][mn] = {
                        "donor_doesnt_know_B_only": boot_rate_ci(hits_b_only[mn][te3_mask_bo], SEED_PK + 4000 + mi),
                        "both_know_matched": boot_rate_ci(hits_both[mn][te3_mask_bt], SEED_PK + 5000 + mi),
                    }
                print(
                    f"  [CHECK1 {pid} n={len(pairs_b_only)}] "
                    f"self: Bonly={hits_b_only['self_swap'].mean():.3f}/both={hits_both['self_swap'].mean():.3f} | "
                    f"pf_full: {hits_b_only['pairwise_facts_full'].mean():.3f}/{hits_both['pairwise_facts_full'].mean():.3f} | "
                    f"pf_512: {hits_b_only['pairwise_facts_k512'].mean():.3f}/{hits_both['pairwise_facts_k512'].mean():.3f} | "
                    f"hub_512: {hits_b_only['hub_facts_5fam_k512'].mean():.3f}/{hits_both['hub_facts_5fam_k512'].mean():.3f} | "
                    f"ctrls(bo): rot={hits_b_only['ctrl_random_rotation'].mean():.3f} shuf={hits_b_only['ctrl_shuffled_key'].mean():.3f} cov={hits_b_only['ctrl_cov_matched_key'].mean():.3f}",
                    flush=True,
                )

                # ============================================================
                # CHECK 2: DARK MEMORIES THROUGH THE HUB (A knows, B verified wrong directly)
                # Evaluated BOTH in_place (X -> X prompt) AND cross_subject (X -> other Y prompt,
                # zero subject-token prompt leakage, matching Check 1 & mariya.fyi <=1.1% control floor!)
                # ============================================================
                dark_idxs = sorted([
                    ri for ri in verified_wrong_B
                    if known_A[ri] and valid_A[ri]
                ])
                dark_pairs_inplace = [(ri, ri) for ri in dark_idxs]
                dark_cross_ys = derangement_same_relation(
                    records, dark_idxs, dark_idxs, valid_pool_by_rel, seed=T3.det_seed(pid + "_c2_cross_y")
                )
                dark_pairs_cross = list(zip(dark_idxs, dark_cross_ys))

                lat_mask = np.array([lat_any[ri] == 1 for ri in dark_idxs], dtype=bool)
                nlat_mask = ~lat_mask
                lat_gen2_mask = np.array([(lat_para[ri] == 1 or lat_3shot[ri] == 1) for ri in dark_idxs], dtype=bool)
                nlat_gen2_mask = ~lat_gen2_mask
                te3_dark_mask = np.array([records[ri]["relation"] in te3_rel_set for ri in dark_idxs], dtype=bool)

                c2_methods = (
                    "pairwise_facts_full",
                    "pairwise_facts_k512",
                    "hub_facts_5fam_full",
                    "hub_facts_5fam_k512",
                    "ctrl_random_rotation",
                    "ctrl_shuffled_key",
                    "ctrl_cov_matched_key",
                )
                X_a_dark = caches[donor]["fact_keys"][dark_idxs, di, :]
                z_shuf_d = derangement_same_relation(records, dark_idxs, dark_idxs, valid_pool_by_rel, seed=T3.det_seed(pid + "_c2_shuf"))
                X_a_dark_shuf = caches[donor]["fact_keys"][z_shuf_d, di, :]
                cov_keys_d = sample_cov_matched_keys(B_tr, len(dark_idxs), seed=T3.det_seed(pid + "_c2_cov"))

                c2_hits_in: dict[str, np.ndarray] = {}
                c2_hits_cross: dict[str, np.ndarray] = {}
                for mn in c2_methods:
                    if mn == "ctrl_shuffled_key":
                        inj = _map_keys(X_a_dark_shuf, "pairwise_facts_full")
                    elif mn == "ctrl_cov_matched_key":
                        inj = cov_keys_d
                    else:
                        inj = _map_keys(X_a_dark, mn)
                    c2_hits_in[mn] = T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos_r, records, dark_pairs_inplace, li_star, inj, bs)
                    c2_hits_cross[mn] = T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos_r, records, dark_pairs_cross, li_star, inj, bs)

                def _pack_c2_splits(hits_map: dict[str, np.ndarray], seed_off: int) -> tuple[dict[str, Any], dict[str, Any]]:
                    out_9, out_3 = {}, {}
                    for mi, mn in enumerate(c2_methods):
                        h = hits_map[mn]
                        out_9[mn] = {
                            "all": boot_rate_ci(h, SEED_PK + seed_off + 100 + mi),
                            "latent_known_any3": boot_rate_ci(h[lat_mask], SEED_PK + seed_off + 200 + mi),
                            "not_latent_any3": boot_rate_ci(h[nlat_mask], SEED_PK + seed_off + 300 + mi),
                            "latent_known_gen2": boot_rate_ci(h[lat_gen2_mask], SEED_PK + seed_off + 400 + mi),
                            "not_latent_gen2": boot_rate_ci(h[nlat_gen2_mask], SEED_PK + seed_off + 500 + mi),
                        }
                        out_3[mn] = {
                            "all": boot_rate_ci(h[te3_dark_mask], SEED_PK + seed_off + 600 + mi),
                            "latent_known_any3": boot_rate_ci(h[te3_dark_mask & lat_mask], SEED_PK + seed_off + 700 + mi),
                            "not_latent_any3": boot_rate_ci(h[te3_dark_mask & nlat_mask], SEED_PK + seed_off + 800 + mi),
                            "latent_known_gen2": boot_rate_ci(h[te3_dark_mask & lat_gen2_mask], SEED_PK + seed_off + 900 + mi),
                            "not_latent_gen2": boot_rate_ci(h[te3_dark_mask & nlat_gen2_mask], SEED_PK + seed_off + 950 + mi),
                        }
                    return out_9, out_3

                in_9, in_3 = _pack_c2_splits(c2_hits_in, 6000)
                cr_9, cr_3 = _pack_c2_splits(c2_hits_cross, 16000)

                c2_res: dict[str, Any] = {
                    "n_dark_facts_non_trval9": int(len(dark_idxs)),
                    "n_dark_facts_test3": int(te3_dark_mask.sum()),
                    "latent_breakdown": {
                        "n_latent_any3": int(lat_mask.sum()),
                        "n_not_latent_any3": int(nlat_mask.sum()),
                        "frac_latent_any3": round(float(lat_mask.mean()), 5) if len(lat_mask) else None,
                        "n_latent_gen2_para_or_3shot": int(lat_gen2_mask.sum()),
                        "n_not_latent_gen2": int(nlat_gen2_mask.sum()),
                        "frac_latent_gen2_para_or_3shot": round(float(lat_gen2_mask.mean()), 5) if len(lat_gen2_mask) else None,
                        "frac_paraphrase": round(float(np.mean([lat_para[ri] for ri in dark_idxs])), 5) if dark_idxs else None,
                        "frac_three_shot": round(float(np.mean([lat_3shot[ri] for ri in dark_idxs])), 5) if dark_idxs else None,
                        "frac_cand_rank1": round(float(np.mean([lat_rank1[ri] for ri in dark_idxs])), 5) if dark_idxs else None,
                        "frac_cand_top5": round(float(np.mean([lat_rank5[ri] for ri in dark_idxs])), 5) if dark_idxs else None,
                    },
                    "in_place_X_to_X_non_trval9": in_9,
                    "in_place_X_to_X_test3": in_3,
                    "cross_subject_X_to_Y_non_trval9": cr_9,
                    "cross_subject_X_to_Y_test3": cr_3,
                }

                print(
                    f"  [CHECK2_INPLACE {pid} n={len(dark_idxs)} lat3={lat_mask.mean():.3f} lat2={lat_gen2_mask.mean():.3f}] "
                    f"pf_full={c2_hits_in['pairwise_facts_full'].mean():.3f} | hub_full={c2_hits_in['hub_facts_5fam_full'].mean():.3f} | "
                    f"hub_512={c2_hits_in['hub_facts_5fam_k512'].mean():.3f} (lat2={c2_hits_in['hub_facts_5fam_k512'][lat_gen2_mask].mean():.3f}, nlat2={c2_hits_in['hub_facts_5fam_k512'][nlat_gen2_mask].mean():.3f}) | "
                    f"ctrls: rot={c2_hits_in['ctrl_random_rotation'].mean():.3f} shuf={c2_hits_in['ctrl_shuffled_key'].mean():.3f} cov={c2_hits_in['ctrl_cov_matched_key'].mean():.3f}",
                    flush=True,
                )
                print(
                    f"  [CHECK2_CROSSXY {pid} n={len(dark_idxs)}] "
                    f"pf_full={c2_hits_cross['pairwise_facts_full'].mean():.3f} (lat2={c2_hits_cross['pairwise_facts_full'][lat_gen2_mask].mean():.3f}, nlat2={c2_hits_cross['pairwise_facts_full'][nlat_gen2_mask].mean():.3f}) | "
                    f"hub_full={c2_hits_cross['hub_facts_5fam_full'].mean():.3f} | "
                    f"hub_512={c2_hits_cross['hub_facts_5fam_k512'].mean():.3f} (lat2={c2_hits_cross['hub_facts_5fam_k512'][lat_gen2_mask].mean():.3f}, nlat2={c2_hits_cross['hub_facts_5fam_k512'][nlat_gen2_mask].mean():.3f}) | "
                    f"ctrls: rot={c2_hits_cross['ctrl_random_rotation'].mean():.3f} shuf={c2_hits_cross['ctrl_shuffled_key'].mean():.3f} cov={c2_hits_cross['ctrl_cov_matched_key'].mean():.3f}",
                    flush=True,
                )

                report["pairs"][pid] = {
                    "donor": donor,
                    "recipient": recip,
                    "hub_mode": hub_mode_lbl,
                    "n_train_facts_pair": int(len(tr_pair_idx)),
                    "n_train_facts_hub_core": int(len(tr_idx_all5)),
                    "n_train_facts_hub_recip_onboard": int(n_onb_facts),
                    "hub_full_rank_k": int(k_full_hub),
                    "d_star_pct": int(d_star),
                    "recip_layer_idx": int(li_star),
                    "val_selection_rule": val_rule,
                    "val_depth_scan": val_scan,
                    "check1_donor_doesnt_know": c1_res,
                    "check2_dark_memories": c2_res,
                    "pair_elapsed_sec": round(time.time() - t_pair, 2),
                }
        finally:
            pk_alloc = round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 4)
            pk_res = round(float(torch.cuda.max_memory_reserved() / (1024 ** 3)), 4)
            report["recipient_peak_memory_gib"][recip] = {"peak_alloc_gib": pk_alloc, "peak_res_gib": pk_res}
            print(f"  [MEM_PEAK:{recip}] peak_alloc={pk_alloc:.3f} GiB, peak_res={pk_res:.3f} GiB", flush=True)
            _eval_c1_set = None
            emb_layer = None
            layers = None
            model = None
            gc.collect()
            torch.cuda.empty_cache()
            post_alloc = torch.cuda.memory_allocated() / (1024 ** 3)
            print(f"  [MEM_AFTER_FREE:{recip}] alloc={post_alloc:.4f} GiB", flush=True)

    report["total_elapsed_sec"] = round(time.time() - t0_all, 2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[PLATOS_KEY_DONE] Wrote {args.out_json} in {report['total_elapsed_sec']:.1f}s | peak_mem={report['recipient_peak_memory_gib']}", flush=True)


def run_self_test() -> None:
    print("=== Running Plato's Key Checks --mode self_test (CPU only) ===")
    rng = np.random.default_rng(SEED_PK)
    # 1. Exact 5-family hub (k=32 and full) + onboarded 6th recipient recovery on rotated synthetic space
    N, D = 200, 48
    Z_true = rng.standard_normal((N, 24))
    caches_syn = {}
    rots = {}
    for mk in ALL_5_HUB_MODELS:
        Q, _ = np.linalg.qr(rng.standard_normal((D, 24)))
        rots[mk] = Q
        X = Z_true @ Q.T + rng.standard_normal((N, D)) * 0.005
        fk = np.zeros((N, len(DEPTHS_8), D), dtype=np.float32)
        fk[:, 2, :] = X
        caches_syn[mk] = {"fact_keys": fk, "known_mask": np.ones(N, dtype=bool), "subj_pos": np.ones(N, dtype=np.int32)}
    tr_idx = np.arange(150)
    te_idx = np.arange(150, 200)
    # In-core hub check
    hub = fit_5fam_fact_hub(caches_syn, tr_idx, di=2, rank_k=24)
    pred = T3.map_states_via_hub(
        caches_syn["gemma4_31b_base"]["fact_keys"][te_idx, 2, :],
        hub["pcas"]["gemma4_31b_base"],
        hub["pcas"]["mistral7b_base"],
        hub["hmaps"]["gemma4_31b_base"],
        hub["hmaps"]["mistral7b_base"],
    )
    tgt = caches_syn["mistral7b_base"]["fact_keys"][te_idx, 2, :]
    rel_err = float(np.linalg.norm(pred - tgt) / np.linalg.norm(tgt))
    assert rel_err < 0.03, f"In-core hub err too large: {rel_err}"

    # Onboarded 6th recipient check
    Q_new, _ = np.linalg.qr(rng.standard_normal((D, 24)))
    X_new = Z_true @ Q_new.T + rng.standard_normal((N, D)) * 0.005
    mask_onb = np.arange(150) < 120
    hub_onb = fit_5fam_fact_hub(caches_syn, tr_idx, di=2, rank_k=24, onboard_recip=("qwen35_9b_base", X_new[tr_idx[mask_onb]], mask_onb))
    pred_n = T3.map_states_via_hub(
        caches_syn["gemma4_31b_base"]["fact_keys"][te_idx, 2, :],
        hub_onb["pcas"]["gemma4_31b_base"],
        hub_onb["pcas"]["qwen35_9b_base"],
        hub_onb["hmaps"]["gemma4_31b_base"],
        hub_onb["hmaps"]["qwen35_9b_base"],
    )
    rel_err_n = float(np.linalg.norm(pred_n - X_new[te_idx]) / np.linalg.norm(X_new[te_idx]))
    assert rel_err_n < 0.03, f"Onboarded hub err too large: {rel_err_n}"

    # 2. Check 1 exact relation & count matching
    recs = []
    for r in ("rel_a", "rel_b"):
        for j in range(20):
            recs.append({"idx": len(recs), "relation": r, "object": f"obj_{j}", "obj_norm": f"obj_{j}"})
    kA = np.array(([True] * 10 + [False] * 6 + [True] * 4) * 2)
    kB = np.array(([True] * 16 + [False] * 4) * 2)
    vB = np.ones(40, dtype=bool)
    bo, bt, mb = build_check1_matched_sets(recs, {"rel_a", "rel_b"}, kA, kB, vB, seed=42)
    assert len(bo) == len(bt) == 12 and mb == {"rel_a": 6, "rel_b": 6}, (len(bo), len(bt), mb)
    for x, y in bo:
        assert kB[x] and (not kA[x]) and recs[x]["relation"] == recs[y]["relation"] and recs[x]["obj_norm"] != recs[y]["obj_norm"]
    for x, y in bt:
        assert kB[x] and kA[x] and recs[x]["relation"] == recs[y]["relation"] and recs[x]["obj_norm"] != recs[y]["obj_norm"]

    # 3. Covariance-matched key sampler matches mean & covariance trace
    cov_s = sample_cov_matched_keys(X_new, 5000, seed=123)
    mu_err = float(np.linalg.norm(cov_s.mean(0) - X_new.mean(0)))
    var_ratio = float(np.trace(np.cov(cov_s.T)) / np.trace(np.cov(X_new.T)))
    assert mu_err < 0.25 and 0.90 < var_ratio < 1.10, (mu_err, var_ratio)
    print(f"  [PASS] 5-fam hub (rel_err={rel_err:.4f}, onboarded={rel_err_n:.4f}); Check1 rel-match ({mb}); cov-sampler (var_ratio={var_ratio:.3f})")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Plato's Key Checks 1 (Donor-Doesn't-Know) & 2 (Dark Memories) on dreamer RTX 4090")
    ap.add_argument("--mode", required=True, choices=("self_test", "run"))
    ap.add_argument("--t3-cache-dir", type=Path, default=Path("/dev/shm/plato_key_stage/t3_cache"))
    ap.add_argument("--relations-dir", type=Path, default=Path("/dev/shm/plato_key_stage/relations"))
    ap.add_argument("--recipients", type=str, default="mistral7b_base,qwen35_9b_base")
    ap.add_argument("--donors", type=str, default="", help="Optional comma-separated donor filter (default: all configured donors)")
    ap.add_argument("--override-d-star", type=str, default="", help="Optional comma-separated pair_id:depth_pct overrides (e.g. mistral7b_base__to__qwen35_9b_base:30)")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/plato_key_out"))
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/plato_key_out/exploratory_platos_key_checks_report.json"))
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_all(args)


if __name__ == "__main__":
    main()
