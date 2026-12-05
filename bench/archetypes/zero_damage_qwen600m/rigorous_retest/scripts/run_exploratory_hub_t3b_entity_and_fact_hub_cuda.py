#!/usr/bin/env python3
"""
Pre-Committed Exploratory — Universal Edit Hub `T3b`:
  (a) Label-Free Entity-Position Calibration (Final Token of Capitalized Multi-Token Name Spans
      in Unlabeled Neutral Prose, Same Token Budget as `tok4`, Pairwise & Frozen Hub)
  (b) Fact-Fitted GPA Hub (Fitted on the 14 Training Relations' Fact Keys) vs. `pairwise_facts`
  (c) Validation Depth Selection Strictly by `pairwise_facts` (Never by an Arm at Chance)

Authority: Author's Reply (2026-12-04 ~18:15 PT) on T3 (`f66bf69`).
STATUS: EXPLORATORY_PRECOMMITTED_STRICTLY_BEFORE_RUN.
Reuses all 5 models' cached fact keys from `/bucket/outputs_hub/t3/t3_cache_<mk>.npz` (zero
redundant fact-key extraction). Forward passes only (`bf16`, TF32 OFF, native BOS, zero training,
zero `paper/` edits). Privacy Firewall: ZERO fact/passage text or absolute paths stored.

Locked Readings (Author's Reply 2026-12-04 ~18:15 PT, verbatim):
  - Reading 1 ("label-free calibration can work"): iff (a) entity-position calibration (pairwise or hub)
    reaches `>= 50%` of the self-swap ceiling on held-out whole relations for ANY pair, with all
    negative controls `<= 10%`.
  - Reading 2 ("the hub is free in the right domain"): iff (b) fact-fitted hub keeps `>= 80%` of
    rank-matched `pairwise_facts` on held-out whole relations.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_hub_t3_fact_key_hub_cuda as T3

DEPTHS_8 = T3.DEPTHS_8
ALL_5_MODELS = T3.ALL_5_MODELS
MODEL_SPECS = T3.MODEL_SPECS
NEUTRAL_DOMAINS = T3.NEUTRAL_DOMAINS
WIDTHS_K = (256, 512)
MAX_PASSAGE_LEN_ENT = 512
TARGET_HUB_TOKENS = 2400   # exact match to tok4's 600 passages * 4 tokens = 2,400!
TARGET_ONB_TOKENS = 1600   # exact match to tok4's 400 passages * 4 tokens = 1,600!
SEED_T3B = 202612046

# Fixed deterministic label-free regex for capitalized multi-token name spans (2+ capitalized words,
# optionally joined by lowercase name particles of/the/de/van/von/la/le/da/del/and/&).
# Strictly zero relation or answer labels!
MULTI_CAP_SPAN_RE = re.compile(
    r"\b[A-Z][a-z]{1,}(?:(?:\s+(?:of|the|de|van|von|la|le|da|del|and|&))?\s+[A-Z][a-z]{1,})+\b"
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _sync_file(src: Path, dst_dir: Path | None) -> None:
    if dst_dir is None:
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst_dir / src.name)
    print(f"[SYNC] {src.name} -> {dst_dir / src.name}", flush=True)


def _clear_hf_cache_repo(repo_id: str) -> None:
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    repo_dir = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}"
    if repo_dir.exists():
        shutil.rmtree(repo_dir, ignore_errors=True)
        print(f"[CACHE] Cleared {repo_dir.name}", flush=True)


def extract_label_free_entity_spans(passages_jsonl: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically find capitalized multi-token name spans in unlabeled neutral passages
    (`gut+proc+chat`), returning passage list with char-end offsets (strictly excluding char_start==0)
    and disjoint passage-level `hub` vs `onboard` assignments matching tok4's 2,400 / 1,600 token budget."""
    rows = [json.loads(l) for l in passages_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    neut_texts = [str(r["text"]).strip() for r in rows if str(r.get("domain", "")) in NEUTRAL_DOMAINS]
    rng = np.random.default_rng(SEED_T3B)
    perm = rng.permutation(len(neut_texts))

    selected: list[dict[str, Any]] = []
    hub_toks = 0
    onb_toks = 0
    for idx in perm.tolist():
        txt = neut_texts[idx]
        ends = []
        for m in MULTI_CAP_SPAN_RE.finditer(txt):
            # Exclude start-of-passage matches so final token is strictly after token 0 & non-BOS
            if m.start() > 0:
                ends.append(int(m.end()))
        if not ends:
            continue
        if hub_toks < TARGET_HUB_TOKENS:
            split = "hub"
            hub_toks += len(ends)
        elif onb_toks < TARGET_ONB_TOKENS:
            split = "onboard"
            onb_toks += len(ends)
        else:
            break
        selected.append({"neut_idx": int(idx), "split": split, "text": txt, "char_ends": ends})

    meta = {
        "passages_sha256": sha256_file(passages_jsonl),
        "n_neutral_pool": len(neut_texts),
        "n_passages_selected": len(selected),
        "n_passages_hub": sum(1 for r in selected if r["split"] == "hub"),
        "n_passages_onboard": sum(1 for r in selected if r["split"] == "onboard"),
        "n_spans_hub_raw": int(hub_toks),
        "n_spans_onboard_raw": int(onb_toks),
        "regex": MULTI_CAP_SPAN_RE.pattern,
    }
    return selected, meta


def _extract_entity_states_one_model(
    PB: Any, model, tok, layers, n_layers: int, d_model: int, span_passages: list[dict[str, Any]], bs: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract hidden states strictly at the final token of each capitalized multi-token name span
    across all 8 depths. Returns `(states [N_spans, 8, d_model], valid_mask [N_spans], split_is_hub [N_spans])`."""
    import torch

    d2li = {d: PB._depth_to_layer_idx(n_layers, d) for d in DEPTHS_8}
    uniq_li = sorted(set(d2li.values()))
    li_to_dis: dict[int, list[int]] = defaultdict(list)
    for di, d in enumerate(DEPTHS_8):
        li_to_dis[d2li[d]].append(di)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id if tok.eos_token_id is not None else 0)

    # Map every span char_end -> exact final token index via char-prefix tokenization (matching Item 71 & T3!)
    total_spans = sum(len(r["char_ends"]) for r in span_passages)
    out_states = np.zeros((total_spans, len(DEPTHS_8), d_model), dtype=np.float16)
    valid_mask = np.zeros(total_spans, dtype=bool)
    split_is_hub = np.zeros(total_spans, dtype=bool)

    encoded_pass = []
    span_records = []  # (p_local_idx, global_span_idx, tok_pos)
    g_idx = 0
    for pi, rec in enumerate(span_passages):
        txt = rec["text"]
        full_ids = PB._encode_native_raw(tok, txt, max_len=MAX_PASSAGE_LEN_ENT)
        encoded_pass.append(full_ids)
        is_hub = rec["split"] == "hub"
        for ce in rec["char_ends"]:
            split_is_hub[g_idx] = is_hub
            pref_ids = PB._encode_native_raw(tok, txt[:ce], max_len=MAX_PASSAGE_LEN_ENT + 8)
            tpos = len(pref_ids) - 1
            if 1 <= tpos < len(full_ids):
                valid_mask[g_idx] = True
                span_records.append((pi, g_idx, tpos))
            g_idx += 1

    spans_by_p: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for pi, gi, tp in span_records:
        spans_by_p[pi].append((gi, tp))

    cap: dict[int, Any] = {}
    hooks = []
    for li in uniq_li:
        def _mk(idx: int):
            def _hk(_m, _i, out):
                cap[idx] = (out[0] if isinstance(out, tuple) else out).detach()
            return _hk
        hooks.append(layers[li].register_forward_hook(_mk(li)))

    active_ps = sorted(spans_by_p.keys(), key=lambda i: len(encoded_pass[i]), reverse=True)
    bs_use = min(bs, 16)
    try:
        with torch.inference_mode():
            for st in range(0, len(active_ps), bs_use):
                b_ps = active_ps[st : st + bs_use]
                mb = max(len(encoded_pass[i]) for i in b_ps)
                inp = torch.full((len(b_ps), mb), int(pad_id), dtype=torch.long, device="cuda:0")
                attn = torch.zeros((len(b_ps), mb), dtype=torch.long, device="cuda:0")
                for bi, pi in enumerate(b_ps):
                    s = encoded_pass[pi]
                    inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device="cuda:0")
                    attn[bi, : len(s)] = 1
                cap.clear()
                _ = model(input_ids=inp, attention_mask=attn, use_cache=False)
                for li in uniq_li:
                    H = cap[li].float().cpu().numpy()
                    for bi, pi in enumerate(b_ps):
                        for gi, tp in spans_by_p[pi]:
                            vec = np.clip(H[bi, tp, :], -65000.0, 65000.0).astype(np.float16)
                            for di in li_to_dis[li]:
                                out_states[gi, di] = vec
    finally:
        for h in hooks:
            h.remove()

    assert np.isfinite(out_states[valid_mask]).all(), "Non-finite entity-position state detected!"
    return out_states, valid_mask, split_is_hub


def run_all(args: argparse.Namespace) -> None:
    import torch
    import extract_partb_108_109_110_111_113b_cuda as PB

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    t3_dir: Path = args.t3_cache_dir
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir: Path | None = args.sync_dir
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    records, fmeta = T3.load_mit_factual_relations(args.relations_dir)
    t3_rep = json.loads((t3_dir / "exploratory_hub_t3_fact_key_hub_report.json").read_text(encoding="utf-8"))
    rel_splits = t3_rep["whole_relation_splits"]
    tr_rel_set = set(rel_splits["train_relations"])
    te_rel_set = set(rel_splits["test_relations"])

    span_passages, span_meta = extract_label_free_entity_spans(args.passages_jsonl)
    print(f"[T3b] Label-free entity spans: {span_meta}", flush=True)

    # Load all 5 existing T3 fact caches (zero redundant fact extraction!)
    t3_caches, t3_metas = {}, {}
    for mk in ALL_5_MODELS:
        z = np.load(t3_dir / f"t3_cache_{mk}.npz", allow_pickle=True)
        t3_caches[mk] = {
            "known_mask": z["known_mask"].astype(bool),
            "subj_pos": z["subj_pos"].astype(np.int32),
            "fact_keys": z["fact_keys"],
        }
        t3_metas[mk] = json.loads(str(z["meta_json"]))

    # Stage 1: Extract entity-position states across all 5 models (one model loaded at a time!)
    t0_all = time.time()
    ent_caches: dict[str, dict[str, np.ndarray]] = {}
    for mk in ALL_5_MODELS:
        cp = out_dir / f"t3b_entity_pos_{mk}.npz"
        if sync_dir is not None and not cp.exists() and (sync_dir / cp.name).exists():
            shutil.copyfile(sync_dir / cp.name, cp)
        if not cp.exists():
            repo_id = MODEL_SPECS[mk]["hf_id"]
            bs = int(MODEL_SPECS[mk]["batch_size"])
            t0_m = time.time()
            print(f"\n=== [T3b_ENT_EXTRACT:{mk}] Loading {repo_id} (bf16, TF32 OFF) ===", flush=True)
            model = tok = layers = None
            try:
                model, tok, layers, n_layers, d_model, rev = T3._load_one_model_bf16(PB, repo_id, hf_token)
                st_arr, vmask, s_hub = _extract_entity_states_one_model(PB, model, tok, layers, n_layers, d_model, span_passages, bs)
                np.savez_compressed(
                    cp,
                    entity_states=st_arr,
                    valid_mask=vmask,
                    split_is_hub=s_hub,
                    meta_json=json.dumps({"model_key": mk, "hf_id": repo_id, "rev": rev, "n_valid": int(vmask.sum())}),
                )
                _sync_file(cp, sync_dir)
                print(f"  [DONE:{mk}] valid_spans={int(vmask.sum())}/{len(vmask)} in {time.time()-t0_m:.1f}s", flush=True)
            finally:
                model = tok = layers = None
                gc.collect()
                torch.cuda.empty_cache()
                if args.clear_cache:
                    _clear_hf_cache_repo(repo_id)
        ze = np.load(cp, allow_pickle=True)
        ent_caches[mk] = {
            "entity_states": ze["entity_states"],
            "valid_mask": ze["valid_mask"].astype(bool),
            "split_is_hub": ze["split_is_hub"].astype(bool),
        }

    # Common valid entity spans across ALL 5 models (strictly aligned `(passage, char_end)` rows!)
    common_valid = np.ones_like(ent_caches[ALL_5_MODELS[0]]["valid_mask"], dtype=bool)
    for mk in ALL_5_MODELS:
        common_valid &= ent_caches[mk]["valid_mask"]
    is_hub_arr = ent_caches[ALL_5_MODELS[0]]["split_is_hub"]
    ent_hub_idx = np.flatnonzero(common_valid & is_hub_arr)[:TARGET_HUB_TOKENS]
    ent_onb_idx = np.flatnonzero(common_valid & (~is_hub_arr))[:TARGET_ONB_TOKENS]
    print(f"[T3b] Common valid entity spans across 5 models: hub={len(ent_hub_idx)}, onboard={len(ent_onb_idx)}", flush=True)

    # Stage 2: Causal evaluation on the 3 exact T3 pairs, with d* chosen STRICTLY by validation `pairwise_facts_full`!
    pair_specs = [
        {
            "pair_id": "gemma4_31b_base__to__qwen25_32b_base",
            "donor": "gemma4_31b_base",
            "recip": "qwen25_32b_base",
            "core4_in_core": ("gemma4_31b_base", "qwen25_32b_base", "llama31_8b_base", "olmo3_7b_base"),
            "core4_heldout_donor": ("qwen25_32b_base", "llama31_8b_base", "mistral7b_base", "olmo3_7b_base"),
            "core4_heldout_recip": ("gemma4_31b_base", "llama31_8b_base", "mistral7b_base", "olmo3_7b_base"),
        },
        {
            "pair_id": "mistral7b_base__to__qwen25_32b_base",
            "donor": "mistral7b_base",
            "recip": "qwen25_32b_base",
            "core4_in_core": None,
            "core4_heldout_donor": ("gemma4_31b_base", "qwen25_32b_base", "llama31_8b_base", "olmo3_7b_base"),
            "core4_heldout_recip": None,
        },
        {
            "pair_id": "gemma4_31b_base__to__mistral7b_base",
            "donor": "gemma4_31b_base",
            "recip": "mistral7b_base",
            "core4_in_core": None,
            "core4_heldout_donor": None,
            "core4_heldout_recip": ("gemma4_31b_base", "qwen25_32b_base", "llama31_8b_base", "olmo3_7b_base"),
        },
    ]

    report: dict[str, Any] = {
        "status": "EXPLORATORY_HUB_T3B_IN_PROGRESS",
        "authority_ref": "Author's Reply (2026-12-04 ~18:15 PT) — T3b Entity-Position Calibration & Fact-Fitted Hub",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "gpu_name": torch.cuda.get_device_name(0),
        "tf32_matmul": False,
        "tf32_cudnn": False,
        "entity_span_meta": {**span_meta, "n_common_hub_spans": int(len(ent_hub_idx)), "n_common_onb_spans": int(len(ent_onb_idx))},
        "whole_relation_splits": rel_splits,
        "locked_t3b_readings": {
            "reading_a_label_free_can_work": "entity-position calibration (pairwise or hub) reaches >= 50% of self_swap on held-out relations for any pair, with controls <= 10%",
            "reading_b_hub_free_in_right_domain": "fact-fitted GPA hub keeps >= 80% of rank-matched pairwise_facts on held-out relations",
            "depth_selection_rule": "d* chosen strictly on validation relations by pairwise_facts_full (never by an arm at chance)",
        },
        "pairs": {},
    }
    out_json = out_dir / "exploratory_hub_t3b_entity_and_fact_hub_report.json"

    by_recip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ps in pair_specs:
        by_recip[ps["recip"]].append(ps)

    for recip, p_list in by_recip.items():
        repo_id = MODEL_SPECS[recip]["hf_id"]
        bs = int(MODEL_SPECS[recip]["batch_size"])
        print(f"\n=== [T3b_EVAL:{recip}] Loading {repo_id} (bf16, TF32 OFF) ===", flush=True)
        model = tok = layers = None
        try:
            model, tok, layers, n_layers, d_recip, _ = T3._load_one_model_bf16(PB, repo_id, hf_token)
            ids_list, subj_pos, _ = T3._tokenize_facts_with_bos(records, tok)
            d2li_r = {d: PB._depth_to_layer_idx(n_layers, d) for d in DEPTHS_8}

            for ps in p_list:
                pid = ps["pair_id"]
                donor = ps["donor"]

                # T3b(c): Depth chosen STRICTLY on validation by `val_pairwise_facts_full` from T3's val_depth_scan!
                vscan = t3_rep["pairs"][pid]["val_depth_scan"]
                best_d_str = max(vscan.keys(), key=lambda dk: (vscan[dk]["val_pairwise_facts_full"], vscan[dk]["val_self_swap"]))
                d_star = int(best_d_str[1:])
                di = DEPTHS_8.index(d_star)
                li_star = d2li_r[d_star]
                print(
                    f"\n--- [T3b:{pid}] val_pairwise_facts_full selected d*={d_star}% (L{li_star}, "
                    f"val_pf={vscan[best_d_str]['val_pairwise_facts_full']:.3f}, val_self={vscan[best_d_str]['val_self_swap']:.3f}) ---",
                    flush=True,
                )

                shared_pair = (
                    t3_caches[donor]["known_mask"] & t3_caches[recip]["known_mask"]
                    & (t3_caches[donor]["subj_pos"] >= 1) & (t3_caches[recip]["subj_pos"] >= 1)
                )
                tr_idxs = [i for i in range(len(records)) if shared_pair[i] and records[i]["relation"] in tr_rel_set]
                te_idxs = [i for i in range(len(records)) if shared_pair[i] and records[i]["relation"] in te_rel_set]
                test_swaps = T3.make_swap_pairs(records, te_idxs, T3.MAX_EVAL_SWAPS, T3.det_seed(f"test_{pid}"))
                a_test_idxs = [p[0] for p in test_swaps]

                X_d_te = t3_caches[donor]["fact_keys"][a_test_idxs, di, :].astype(np.float64)
                X_r_te = t3_caches[recip]["fact_keys"][a_test_idxs, di, :].astype(np.float64)
                Xf_d_tr = t3_caches[donor]["fact_keys"][tr_idxs, di, :].astype(np.float64)
                Xf_r_tr = t3_caches[recip]["fact_keys"][tr_idxs, di, :].astype(np.float64)

                # Ceiling & controls
                hits_map: dict[str, np.ndarray] = {}
                h_self = T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, X_r_te, bs)
                hits_map["self_swap"] = h_self
                mean_key = np.repeat(Xf_r_tr.mean(axis=0, keepdims=True), len(test_swaps), axis=0)
                h_mean = T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, mean_key, bs)
                hits_map["recipient_mean_key"] = h_mean

                # Full-rank pairwise_facts baseline at validation-chosen d*!
                m_pf_full = T3.fit_direct_native_procrustes(Xf_d_tr, Xf_r_tr, rank_k=None)
                h_pf_full = T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, T3.apply_direct_map(X_d_te, m_pf_full), bs)
                hits_map["pairwise_facts_full"] = h_pf_full

                # Helper for 5-family / 4-family training-fact intersection
                def _shared_tr_facts(models_subset: tuple[str, ...]) -> list[int]:
                    m_ok = np.ones(len(records), dtype=bool)
                    for m in models_subset:
                        m_ok &= t3_caches[m]["known_mask"] & (t3_caches[m]["subj_pos"] >= 1)
                    return [i for i in range(len(records)) if m_ok[i] and records[i]["relation"] in tr_rel_set]

                all5_tr_facts = _shared_tr_facts(ALL_5_MODELS)
                # Deterministic 65% hub / 35% disjoint onboarding split of training facts for held-out family onboarding!
                rng_f = np.random.default_rng(T3.det_seed(f"fhub_{pid}"))
                f_perm = rng_f.permutation(len(all5_tr_facts))
                n_f_hub = int(round(0.65 * len(all5_tr_facts)))
                f_hub_idxs = [all5_tr_facts[int(j)] for j in f_perm[:n_f_hub]]
                f_onb_idxs = [all5_tr_facts[int(j)] for j in f_perm[n_f_hub:]]

                by_k_out: dict[str, Any] = {}
                for k in WIDTHS_K:
                    # 0. Rank-k pairwise_facts (baseline at d*)
                    m_pf_k = T3.fit_direct_native_procrustes(Xf_d_tr, Xf_r_tr, rank_k=k)
                    h_pf_k = T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, T3.apply_direct_map(X_d_te, m_pf_k), bs)
                    hits_map[f"pairwise_facts_k{k}"] = h_pf_k

                    # ── PART (a): Label-Free Entity-Position Calibration (`pairwise` + `hub`) ──
                    pca_ent, Z_ent = {}, {}
                    for m in ALL_5_MODELS:
                        Xh = ent_caches[m]["entity_states"][ent_hub_idx, di, :].astype(np.float64)
                        mu, V, rms, Z = T3.fit_pca(Xh, k)
                        pca_ent[m] = (mu, V, rms)
                        Z_ent[m] = Z

                    proc_ep = T3.fit_procrustes(Z_ent[donor], Z_ent[recip])
                    K_ep = T3.unproject_pca(T3.apply_procrustes(T3.apply_pca(X_d_te, *pca_ent[donor]), proc_ep), *pca_ent[recip])
                    h_ep = T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, K_ep, bs)
                    hits_map[f"pairwise_entity_pos_k{k}"] = h_ep

                    # Negative controls matched to entity-pos calibration
                    rng_c = np.random.default_rng(T3.det_seed(f"ep_ctrl_{pid}_k{k}"))
                    Q_rand, _ = np.linalg.qr(rng_c.standard_normal((k, k)))
                    ma_d, mb_r, _, s_ep = proc_ep
                    K_rand = T3.unproject_pca(T3.apply_procrustes(T3.apply_pca(X_d_te, *pca_ent[donor]), (ma_d, mb_r, Q_rand, s_ep)), *pca_ent[recip])
                    h_rand = T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, K_rand, bs)
                    sh_perm = rng_c.permutation(len(Z_ent[donor]))
                    proc_sh = T3.fit_procrustes(Z_ent[donor][sh_perm], Z_ent[recip])
                    K_sh = T3.unproject_pca(T3.apply_procrustes(T3.apply_pca(X_d_te, *pca_ent[donor]), proc_sh), *pca_ent[recip])
                    h_sh = T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, K_sh, bs)
                    hits_map[f"random_rotation_k{k}"] = h_rand
                    hits_map[f"shuffled_pairs_rotation_k{k}"] = h_sh

                    def _eval_ent_hub(core4: tuple[str, ...], heldout_mk: str | None) -> np.ndarray:
                        _, hmaps = T3.fit_gpa_hub({m: Z_ent[m] for m in core4})
                        pca_u, map_u = dict(pca_ent), dict(hmaps)
                        if heldout_mk is not None:
                            C_onb = np.mean([
                                T3.apply_procrustes(T3.apply_pca(ent_caches[m]["entity_states"][ent_onb_idx, di, :].astype(np.float64), *pca_ent[m]), hmaps[m])
                                for m in core4
                            ], axis=0)
                            Xo = ent_caches[heldout_mk]["entity_states"][ent_onb_idx, di, :].astype(np.float64)
                            mu_o, V_o, rms_o, Z_o = T3.fit_pca(Xo, k)
                            pca_u[heldout_mk] = (mu_o, V_o, rms_o)
                            map_u[heldout_mk] = T3.fit_procrustes(Z_o, C_onb)
                        K_h = T3.map_states_via_hub(X_d_te, pca_u[donor], pca_u[recip], map_u[donor], map_u[recip])
                        return T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, K_h, bs)

                    # ── PART (b): Fact-Fitted GPA Hub (5-family full & 4-family + held-out joiner, 14 train relations ONLY!) ──
                    # 5-family fact-fitted hub on ALL shared 5-family training facts (`all5_tr_facts`)
                    pca_f5, Z_f5 = {}, {}
                    for m in ALL_5_MODELS:
                        Xm = t3_caches[m]["fact_keys"][all5_tr_facts, di, :].astype(np.float64)
                        mu, V, rms, Z = T3.fit_pca(Xm, k)
                        pca_f5[m] = (mu, V, rms)
                        Z_f5[m] = Z
                    _, hmaps_f5 = T3.fit_gpa_hub(Z_f5)
                    K_fh5 = T3.map_states_via_hub(X_d_te, pca_f5[donor], pca_f5[recip], hmaps_f5[donor], hmaps_f5[recip])
                    h_fh5 = T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, K_fh5, bs)
                    hits_map[f"hub_facts_5fam_k{k}"] = h_fh5

                    # Also evaluate pairwise_facts fitted on the EXACT same `all5_tr_facts` subset so comparison has zero sample-size confound!
                    m_pf_same = T3.fit_direct_native_procrustes(
                        t3_caches[donor]["fact_keys"][all5_tr_facts, di, :].astype(np.float64),
                        t3_caches[recip]["fact_keys"][all5_tr_facts, di, :].astype(np.float64),
                        rank_k=k,
                    )
                    h_pf_same = T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, T3.apply_direct_map(X_d_te, m_pf_same), bs)
                    hits_map[f"pairwise_facts_same5_k{k}"] = h_pf_same

                    def _eval_fact_hub_ho(core4: tuple[str, ...], heldout_mk: str) -> np.ndarray:
                        pca_fc, Z_fc = {}, {}
                        for m in core4:
                            Xm = t3_caches[m]["fact_keys"][f_hub_idxs, di, :].astype(np.float64)
                            mu, V, rms, Z = T3.fit_pca(Xm, k)
                            pca_fc[m] = (mu, V, rms)
                            Z_fc[m] = Z
                        _, hmaps_fc = T3.fit_gpa_hub(Z_fc)
                        C_onb = np.mean([
                            T3.apply_procrustes(T3.apply_pca(t3_caches[m]["fact_keys"][f_onb_idxs, di, :].astype(np.float64), *pca_fc[m]), hmaps_fc[m])
                            for m in core4
                        ], axis=0)
                        Xo = t3_caches[heldout_mk]["fact_keys"][f_onb_idxs, di, :].astype(np.float64)
                        mu_o, V_o, rms_o, Z_o = T3.fit_pca(Xo, k)
                        pca_fc[heldout_mk] = (mu_o, V_o, rms_o)
                        hmaps_fc[heldout_mk] = T3.fit_procrustes(Z_o, C_onb)
                        K_h = T3.map_states_via_hub(X_d_te, pca_fc[donor], pca_fc[recip], hmaps_fc[donor], hmaps_fc[recip])
                        return T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, K_h, bs)

                    arm_hits: dict[str, np.ndarray] = {
                        "self_swap": h_self,
                        "pairwise_facts": h_pf_k,
                        "pairwise_facts_same5": h_pf_same,
                        "pairwise_entity_pos": h_ep,
                        "hub_facts_5fam": h_fh5,
                        "random_rotation": h_rand,
                        "shuffled_pairs_rotation": h_sh,
                        "recipient_mean_key": h_mean,
                    }
                    if ps["core4_in_core"] is not None:
                        arm_hits["hub_entity_pos_in_core"] = _eval_ent_hub(ps["core4_in_core"], None)
                    if ps["core4_heldout_donor"] is not None:
                        arm_hits["hub_entity_pos_heldout_donor"] = _eval_ent_hub(ps["core4_heldout_donor"], donor)
                        arm_hits["hub_facts_heldout_donor"] = _eval_fact_hub_ho(ps["core4_heldout_donor"], donor)
                    if ps["core4_heldout_recip"] is not None:
                        arm_hits["hub_entity_pos_heldout_recip"] = _eval_ent_hub(ps["core4_heldout_recip"], recip)
                        arm_hits["hub_facts_heldout_recip"] = _eval_fact_hub_ho(ps["core4_heldout_recip"], recip)

                    max_ctrl = max(float(h_rand.mean()), float(h_sh.mean()), float(h_mean.mean()))
                    ctrls_ok = bool(max_ctrl <= 0.10)
                    k_arms: dict[str, Any] = {}
                    for aname, hvec in arm_hits.items():
                        rc = T3.boot_rate_ci(hvec, T3.det_seed(f"t3b_{pid}_{k}_{aname}"))
                        entry: dict[str, Any] = dict(rc)
                        if aname not in ("self_swap", "random_rotation", "shuffled_pairs_rotation", "recipient_mean_key"):
                            rs = T3.boot_ratio_ci(hvec, h_self, T3.det_seed(f"rs_{pid}_{k}_{aname}"))
                            entry["ratio_vs_self_swap"] = rs
                            entry["passes_50pct_self_and_ctrls"] = bool(rs["ratio"] is not None and rs["ratio"] >= 0.50 and ctrls_ok)
                        if aname.startswith("hub_facts"):
                            rpf = T3.boot_ratio_ci(hvec, h_pf_k, T3.det_seed(f"rpf_{pid}_{k}_{aname}"))
                            rpfs = T3.boot_ratio_ci(hvec, h_pf_same, T3.det_seed(f"rpfs_{pid}_{k}_{aname}"))
                            entry["retention_vs_pairwise_facts"] = rpf
                            entry["retention_vs_pairwise_facts_same5"] = rpfs
                            entry["passes_80pct_of_pairwise_facts"] = bool(rpf["ratio"] is not None and rpf["ratio"] >= 0.80)
                        k_arms[aname] = entry
                        hits_map[f"{aname}_k{k}"] = hvec

                    by_k_out[f"k{k}"] = {
                        "controls_max_rate": round(max_ctrl, 5),
                        "controls_pass_le_010": ctrls_ok,
                        "n_shared_5fam_train_facts": len(all5_tr_facts),
                        "arms": k_arms,
                    }
                    print(
                        f"  [T3b:{pid}:d{d_star}:k{k}] self={h_self.mean():.3f} | pf={h_pf_k.mean():.3f} (same5={h_pf_same.mean():.3f}) | "
                        f"hub_facts_5fam={h_fh5.mean():.3f} (ret={k_arms['hub_facts_5fam']['retention_vs_pairwise_facts']['ratio']}) | "
                        f"ent_pw={h_ep.mean():.3f} | maxCtrl={max_ctrl:.3f}",
                        flush=True,
                    )

                cache_p = out_dir / f"t3b_{pid}_per_item_hits.npz"
                np.savez_compressed(cache_p, **hits_map)
                _sync_file(cache_p, sync_dir)

                report["pairs"][pid] = {
                    "donor": donor,
                    "recip": recip,
                    "selected_d_star_pct": d_star,
                    "selected_recip_layer_idx": li_star,
                    "val_selection_criterion": "val_pairwise_facts_full",
                    "n_train_facts_pair": len(tr_idxs),
                    "n_train_facts_all5": len(all5_tr_facts),
                    "n_test_swaps": len(test_swaps),
                    "self_swap_test": T3.boot_rate_ci(h_self, T3.det_seed(f"t3b_ss_{pid}")),
                    "pairwise_facts_full_test": T3.boot_rate_ci(h_pf_full, T3.det_seed(f"t3b_pff_{pid}")),
                    "by_k": by_k_out,
                }
                out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                _sync_file(out_json, sync_dir)
        finally:
            model = tok = layers = None
            gc.collect()
            torch.cuda.empty_cache()
            if args.clear_cache:
                _clear_hf_cache_repo(repo_id)

    # Compute headline locked readings across all 3 pairs!
    r_a = any(
        pv["by_k"][kk]["arms"][an].get("passes_50pct_self_and_ctrls", False)
        for pv in report["pairs"].values()
        for kk in ("k256", "k512")
        for an in pv["by_k"][kk]["arms"]
        if "entity_pos" in an
    )
    r_b = any(
        pv["by_k"][kk]["arms"]["hub_facts_5fam"].get("passes_80pct_of_pairwise_facts", False)
        for pv in report["pairs"].values()
        for kk in ("k256", "k512")
    )
    report["headline_verdicts"] = {
        "reading_a_label_free_calibration_can_work": "MET" if r_a else "NOT_MET",
        "reading_b_hub_is_free_in_right_domain": "MET" if r_b else "NOT_MET",
    }
    report["status"] = "EXPLORATORY_HUB_T3B_COMPLETE"
    report["total_elapsed_sec"] = round(time.time() - t0_all, 2)
    report["total_gpu_hours"] = round(report["total_elapsed_sec"] / 3600.0, 4)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _sync_file(out_json, sync_dir)
    flag = out_dir / "HUB_T3B_COMPLETE.flag"
    flag.write_text("OK\n", encoding="utf-8")
    _sync_file(flag, sync_dir)
    print(f"\n[T3b_DONE] verdicts={report['headline_verdicts']} hours={report['total_gpu_hours']:.4f}", flush=True)


def run_self_test(args: argparse.Namespace) -> None:
    print("=== Running T3b Entity-Position & Fact-Fitted Hub --mode self_test (CPU only) ===")
    # 1. Regex check on synthetic prose
    s = "In 1903, Marie Curie visited New York and the University of Paris before returning home."
    matches = [m.group(0) for m in MULTI_CAP_SPAN_RE.finditer(s) if m.start() > 0]
    assert matches == ["Marie Curie", "New York", "University of Paris"], matches
    print(f"  [PASS] Fixed label-free multi-cap span regex verified: {matches}")

    # 2. Synthetic 5-family fact-fitted hub vs pairwise recovery check
    rng = np.random.default_rng(SEED_T3B)
    N, D, k = 300, 64, 24
    Z_true = rng.standard_normal((N, k))
    Xs, Qs = {}, {}
    for m in ("m1", "m2", "m3", "m4", "m5"):
        Q, _ = np.linalg.qr(rng.standard_normal((D, k)))
        Qs[m] = Q
        Xs[m] = Z_true @ Q.T + rng.standard_normal((N, D)) * 0.05
    pcas, Zs = {}, {}
    for m in Xs:
        mu, V, rms, Z = T3.fit_pca(Xs[m], k)
        pcas[m] = (mu, V, rms)
        Zs[m] = Z
    _, hmaps = T3.fit_gpa_hub(Zs)
    Z_te = rng.standard_normal((40, k))
    K_hat = T3.map_states_via_hub(Z_te @ Qs["m1"].T, pcas["m1"], pcas["m2"], hmaps["m1"], hmaps["m2"])
    K_true = Z_te @ Qs["m2"].T
    cos = float(np.mean([np.dot(K_hat[i], K_true[i]) / (np.linalg.norm(K_hat[i]) * np.linalg.norm(K_true[i])) for i in range(40)]))
    assert cos > 0.99, cos
    print(f"  [PASS] 5-family fact-fitted GPA hub recovery verified (mean_cos={cos:.5f})")

    if args.passages_jsonl.exists():
        sp, sm = extract_label_free_entity_spans(args.passages_jsonl)
        assert sm["n_spans_hub_raw"] >= 2000 and sm["n_spans_onboard_raw"] >= 1000, sm
        print(f"  [PASS] Real passages.jsonl span extraction verified: hub={sm['n_spans_hub_raw']}, onb={sm['n_spans_onboard_raw']}")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Universal Edit Hub T3b: Entity-Position Calibration & Fact-Fitted Hub")
    ap.add_argument("--mode", required=True, choices=("self_test", "all"))
    ap.add_argument("--t3-cache-dir", type=Path, default=Path("/bucket/outputs_hub/t3"))
    ap.add_argument("--relations-dir", type=Path, default=Path("/tmp/mit_relations"))
    ap.add_argument("--passages-jsonl", type=Path, default=Path("/tmp/passages.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/hub_t3b_out"))
    ap.add_argument("--sync-dir", type=Path, default=None)
    ap.add_argument("--clear-cache", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test(args)
    else:
        run_all(args)


if __name__ == "__main__":
    main()
