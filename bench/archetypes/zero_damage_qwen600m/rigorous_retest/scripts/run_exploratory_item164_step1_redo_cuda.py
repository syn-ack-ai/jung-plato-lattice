#!/usr/bin/env python3
"""
Exploratory Item 164 Step 1 — REDONE (Referee Note 2026-12-02 06:40 PT Section 2 / 07:25 PT):
Base Gemma-31B Teacher Labels by Way of the Moral (R0, R1, R2, R3; Inference Only, NO Training).

STATUS: EXPLORATORY_UNREGISTERED (Referee's design; author can strike it; pre-committed BEFORE running;
base model `google/gemma-4-31B` bf16 CUDA ONLY; ZERO ARN/moral/story text stored in git, JSON, NPZ, or stdout!).

Exact Changes ONLY vs. `run_exploratory_item164_teacher_moral_and_swap_cuda.py` (`04833a8c`):
  1. Each moral prompt (`R1` and `R2`) is preceded by TWO demonstration stories from `fit_idx` items with a
     one-sentence moral taken from the ARN release's proverb for that fit item (ZERO test-item proverbs
     anywhere; for the 2 fit items in the default demo pair, a 3rd distinct `fit_idx` item substitutes so no
     item/story ever sees its own story or proverb in its demonstration).
  2. Generation skips leading whitespace and newlines, then stops at the first newline AFTER non-whitespace
     text or 40 new tokens; a line with no ASCII letters (`[A-Za-z]`) after cleaning counts as empty.
  3. Empty-line rate is reported FIRST. If empty-line rate > 0.20 on ANY route (`R1`, `R2`, `R3`), the run
     stops immediately and reports `status="STOPPED_EMPTY_RATE_GT_20PCT"` (Step 2 stays OFF).
  4. Reports routes `R0..R3` and locked readings verbatim per `18:15 PT` (amended by `19:10 PT Pt 1d`), PLUS
     `right-minus-wrong` per route and exact-tie share beside `P(A)` (`05:40 PT Pt 1c`) + `tie=0.5` scores.
  5. Supports optional `preloaded=(model, tok, rev_sha)` so `partb1` can share the single `Gemma-31B` bf16
     load with Item 165 Stage A Second Pass (`07:25 PT` Section 5).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB
import run_exploratory_item142_stageBC_cuda as SBC
import run_exploratory_item156_working_out_relay_cuda as I156
import run_exploratory_item162_copy_base_teacher_answers_cuda as I162
import run_exploratory_item162c_gold_shortcut_and_armf_b7_qwen06b_cuda as I162C
import run_exploratory_item164_teacher_moral_and_swap_cuda as I164

TEACHER_HF_ID = I164.TEACHER_HF_ID
PARTITIONS = I164.PARTITIONS
ROUTES = I164.ROUTES
MAX_NEW_TOKENS = I164.MAX_NEW_TOKENS
ANCHOR_SWAP_SEED = I164.ANCHOR_SWAP_SEED
EXPECTED_SWAP_PERM_SHA = I164.EXPECTED_SWAP_PERM_SHA
EMPTY_STOP_THRESHOLD = 0.20

LETTER_RE = re.compile(r"[A-Za-z]")
WORD_RE = I164.WORD_RE

MORAL_DEMO_BLOCK_TEMPLATE = (
    "Examples of stating a passage's underlying moral in one short line:\n\n"
    "Passage: {d1_story}\n"
    "Moral: {d1_proverb}\n\n"
    "Passage: {d2_story}\n"
    "Moral: {d2_proverb}\n\n"
)


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _det_seed(tag: str) -> int:
    return I164._det_seed(tag)


def clean_first_nonempty_line(raw: str) -> str:
    """Skip leading whitespace and newlines, then stop strictly at the first newline after content."""
    s = raw.replace("\r\n", "\n").replace("\r", "\n").lstrip(" \t\n")
    if "\n" in s:
        s = s.split("\n", 1)[0]
    return s.strip()


def is_empty_line_redo(cleaned: str) -> bool:
    """Section 2 rule: a line with no letters after cleaning counts as empty."""
    return LETTER_RE.search(cleaned) is None


def summarize_text_quality_redo(gen_story_pairs: list[tuple[str, str]]) -> dict:
    """Counts and rates ONLY — zero text ever returned or stored."""
    n = len(gen_story_pairs)
    n_empty = 0
    n_copy8 = 0
    word_lens = []
    for gen_s, story_s in gen_story_pairs:
        c = clean_first_nonempty_line(gen_s)
        if is_empty_line_redo(c):
            n_empty += 1
        if I164.has_k_word_copy(c, story_s, k=8):
            n_copy8 += 1
        word_lens.append(len(WORD_RE.findall(c)))
    return {
        "n_lines": int(n),
        "n_empty": int(n_empty),
        "empty_rate": round(float(n_empty / max(1, n)), 5),
        "n_copy_8plus_words": int(n_copy8),
        "copy_8plus_rate": round(float(n_copy8 / max(1, n)), 5),
        "mean_words": round(float(np.mean(word_lens)) if word_lens else 0.0, 2),
        "median_words": round(float(np.median(word_lens)) if word_lens else 0.0, 2),
    }


def select_fit_moral_demos(rows: list[dict], fit_idx: np.ndarray, test_idx: np.ndarray) -> tuple[list[dict], dict]:
    """Deterministically pick 3 fit items (2 default + 1 fallback for self-exclusion) with distinct
    release proverbs and ZERO overlap with ANY test item's proverb or story."""
    test_provs = {rows[int(i)]["proverb"].strip().lower() for i in test_idx if rows[int(i)].get("proverb")}
    test_stories = set()
    for i in test_idx:
        r = rows[int(i)]
        for k in ("query", "analogy", "distractor"):
            test_stories.add(r[k].strip())

    pool: list[dict] = []
    used_provs: set[str] = set()
    used_stories: set[str] = set()
    for fi in sorted(int(x) for x in fit_idx):
        r = rows[fi]
        prov = str(r.get("proverb") or "").strip()
        q = str(r.get("query") or "").strip()
        if is_empty_line_redo(prov) or is_empty_line_redo(q):
            continue
        pl = prov.lower()
        if pl in test_provs or pl in used_provs:
            continue
        if q in test_stories or q in used_stories:
            continue
        # Ensure clean single-line proverb
        prov_1line = " ".join(prov.split())
        pool.append({"row_idx": fi, "story": q, "proverb": prov_1line, "proverb_lower": pl})
        used_provs.add(pl)
        used_stories.add(q)
        if len(pool) == 3:
            break

    assert len(pool) == 3, f"Could not find 3 leak-free fit demo stories with proverbs (found {len(pool)})"
    for d in pool:
        assert d["proverb_lower"] not in test_provs, "LEAK: demo proverb in test_provs!"
        assert d["story"] not in test_stories, "LEAK: demo story in test_stories!"
    meta = {
        "n_default_demos": 2,
        "n_pool_with_self_excl_fallback": 3,
        "demo_fit_row_indices": [int(d["row_idx"]) for d in pool],
        "zero_test_proverb_overlap_verified": True,
        "zero_test_story_overlap_verified": True,
        "demo_proverb_sha256s": [_sha256_str(d["proverb"]) for d in pool],
        "demo_story_sha256s": [_sha256_str(d["story"]) for d in pool],
    }
    return pool, meta


def format_demo_prefix(demo_pool: list[dict], exclude_stories: set[str] | None = None, exclude_provs: set[str] | None = None) -> str:
    """Return the 2-demonstration header, substituting pool[2] if a target item overlaps pool[0] or pool[1]."""
    ex_s = exclude_stories or set()
    ex_p = exclude_provs or set()
    chosen = []
    for d in demo_pool:
        if d["story"] in ex_s or d["proverb_lower"] in ex_p:
            continue
        chosen.append(d)
        if len(chosen) == 2:
            break
    assert len(chosen) == 2, "Failed to choose 2 non-overlapping fit demonstrations"
    return MORAL_DEMO_BLOCK_TEMPLATE.format(
        d1_story=chosen[0]["story"],
        d1_proverb=chosen[0]["proverb"],
        d2_story=chosen[1]["story"],
        d2_proverb=chosen[1]["proverb"],
    )


def get_template_hashes_redo() -> dict:
    parts = {
        "MORAL_DEMO_BLOCK_TEMPLATE": MORAL_DEMO_BLOCK_TEMPLATE,
        "R0_TEMPLATE": I164.R0_TEMPLATE,
        "R1_FULL_SCHEMA": I164.R1_PREFIX_TEMPLATE + "|" + I164.R1_CONT_A + "|" + I164.R1_CONT_B + "|" + I164.R1_CONT_ANS,
        "R2_MORAL_TEMPLATE": I164.R2_MORAL_TEMPLATE,
        "R2_ANSWER_TEMPLATE": I164.R2_ANSWER_TEMPLATE,
        "R3_FULL_SCHEMA": I164.R3_PREFIX_TEMPLATE + "|" + I164.R3_CONT_A + "|" + I164.R3_CONT_B + "|" + I164.R3_CONT_ANS,
    }
    hashes = {k: _sha256_str(v) for k, v in parts.items()}
    hashes["bundle_sha256"] = _sha256_str(json.dumps(hashes, sort_keys=True))
    return hashes


def summarize_scored_split_with_ties(sc: dict, cats: np.ndarray, tag: str) -> dict:
    """Summarize strict + tie=0.5 order-avg/per-prompt acc, P(A), exact-tie share beside P(A), and content share."""
    def _one(m: np.ndarray, ptag: str) -> dict:
        if int(m.sum()) == 0:
            return {"n": 0}
        dab = sc["diff_ab"][m]
        dba = sc["diff_ba"][m]
        hit = sc["hit"][m]
        pp = sc["per_prompt_hit"][m]
        ss = sc["same_story"][m]

        # Exact tie shares (05:40 PT Pt 1c) and tie=0.5 rescoring
        tie_ab = (dab == 0.0)
        tie_ba = (dba == 0.0)
        tie_share_pp = 0.5 * (tie_ab.mean() + tie_ba.mean())
        oa_margin = 0.5 * (dab - dba)
        tie_share_oa = (oa_margin == 0.0).mean()

        pp_t05 = 0.5 * (
            np.where(dab > 0.0, 1.0, np.where(tie_ab, 0.5, 0.0))
            + np.where(dba < 0.0, 1.0, np.where(tie_ba, 0.5, 0.0))
        )
        oa_t05 = np.where(oa_margin > 0.0, 1.0, np.where(oa_margin == 0.0, 0.5, 0.0))

        pA = 0.5 * ((dab > 0.0).mean() + (dba > 0.0).mean())
        return {
            "n": int(m.sum()),
            "order_avg_hit": round(float(hit.mean()), 5),
            "order_avg_ci95": I164._boot_mean_ci(hit, _det_seed(f"{tag}:{ptag}:oa")),
            "tie05_order_avg_hit": round(float(oa_t05.mean()), 5),
            "tie05_order_avg_ci95": I164._boot_mean_ci(oa_t05, _det_seed(f"{tag}:{ptag}:oa_t05")),
            "pA": round(float(pA), 5),
            "exact_tie_share_pp": round(float(tie_share_pp), 5),
            "exact_tie_share_oa": round(float(tie_share_oa), 5),
            "content_answered_share": round(float(ss.mean()), 5),
            "per_prompt_acc": round(float(pp.mean()), 5),
            "tie05_per_prompt_acc": round(float(pp_t05.mean()), 5),
            "both_orders_correct_rate": round(float(sc["cd"][m].mean()), 5),
        }

    out = {"total": _one(np.ones(len(cats), dtype=bool), "total")}
    for p in PARTITIONS:
        out[p] = _one(cats == p, p)
    return out


def _tie05_hit_vec(sc: dict) -> np.ndarray:
    m = 0.5 * (sc["diff_ab"] - sc["diff_ba"])
    return np.where(m > 0.0, 1.0, np.where(m == 0.0, 0.5, 0.0))


@torch.no_grad()
def _greedy_generate_batch_lines_skip_leading(
    model,
    tok,
    prompts: list[str],
    dev,
    max_new_tokens: int = MAX_NEW_TOKENS,
    batch_size: int = 16,
) -> list[str]:
    """Greedy generation (do_sample=False, bf16) that skips leading whitespace/newlines and stops
    at the first newline AFTER non-whitespace content, EOS, or `max_new_tokens` tokens."""
    model.eval()
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (eos_id if eos_id is not None else 0)
    encoded = [SBC._encode_native(tok, p) for p in prompts]
    n = len(encoded)
    results = [""] * n

    order = sorted(range(n), key=lambda i: len(encoded[i]))
    for start in range(0, n, batch_size):
        chunk_idx = order[start : start + batch_size]
        seqs = [encoded[i] for i in chunk_idx]
        bsz = len(seqs)
        max_len = max(len(s) for s in seqs)

        inp = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=dev)
        attn = torch.zeros((bsz, max_len), dtype=torch.long, device=dev)
        for bi, s in enumerate(seqs):
            L = len(s)
            inp[bi, max_len - L :] = torch.tensor(s, dtype=torch.long, device=dev)
            attn[bi, max_len - L :] = 1

        gen_ids = [[] for _ in range(bsz)]
        finished = [False] * bsz

        with torch.autocast("cuda", dtype=torch.bfloat16):
            pos = (attn.cumsum(dim=-1) - 1).clamp(min=0)
            out = model(input_ids=inp, attention_mask=attn, position_ids=pos, use_cache=True)
            past = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1)
            cur_attn = attn

            for step in range(max_new_tokens):
                nxt_list = next_tok.tolist()
                all_done = True
                for bi in range(bsz):
                    if not finished[bi]:
                        tid = int(nxt_list[bi])
                        gen_ids[bi].append(tid)
                        if eos_id is not None and tid == int(eos_id):
                            finished[bi] = True
                        else:
                            dec = tok.decode(gen_ids[bi], skip_special_tokens=True)
                            norm = dec.replace("\r\n", "\n").replace("\r", "\n").lstrip(" \t\n")
                            if norm and ("\n" in norm):
                                finished[bi] = True
                            else:
                                all_done = False
                if all_done or step + 1 >= max_new_tokens:
                    break
                cur_attn = torch.cat([cur_attn, torch.ones((bsz, 1), dtype=torch.long, device=dev)], dim=1)
                cur_pos = (cur_attn.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                out = model(
                    input_ids=next_tok.unsqueeze(1),
                    attention_mask=cur_attn,
                    position_ids=cur_pos,
                    past_key_values=past,
                    use_cache=True,
                )
                past = out.past_key_values
                next_tok = out.logits[:, -1, :].argmax(dim=-1)

        del inp, attn, cur_attn, out, past
        for bi, orig_i in enumerate(chunk_idx):
            raw = tok.decode(gen_ids[bi], skip_special_tokens=True)
            results[orig_i] = clean_first_nonempty_line(raw)
    return results


@torch.no_grad()
def verify_batched_gen_matches_b1_redo(model, tok, dev, requested_bs: int) -> tuple[int, dict]:
    if requested_bs <= 1:
        return 1, {"requested_bs": int(requested_bs), "used_bs": 1, "b2_matches_b1": None}
    probes = [
        "Passage: A carpenter measured twice before cutting the oak beam.\nMoral: Careful preparation prevents costly mistakes.\n\nPassage: A farmer saved half his harvest for winter.\nMoral:",
        "Passage: A carpenter measured twice before cutting the oak beam.\nMoral: Careful preparation prevents costly mistakes.\n\nPassage: A merchant traded all his warm winter coats in July for brightly painted glass beads, then froze when the first October frost arrived across the valley.\nMoral:",
    ]
    out_b1 = _greedy_generate_batch_lines_skip_leading(model, tok, probes, dev, max_new_tokens=24, batch_size=1)
    out_b2 = _greedy_generate_batch_lines_skip_leading(model, tok, probes, dev, max_new_tokens=24, batch_size=2)
    ok = (out_b1 == out_b2)
    used_bs = int(requested_bs) if ok else 1
    print(f"[ITEM164_REDO] BATCH_GEN_PARITY_CHECK requested_bs={requested_bs} b2_matches_b1={ok} -> used_bs={used_bs}", flush=True)
    return used_bs, {"requested_bs": int(requested_bs), "used_bs": int(used_bs), "b2_matches_b1": bool(ok)}


def _run_contextual_route_redo(
    model,
    tok,
    dev,
    tok_A: int,
    tok_B: int,
    item_specs: list[dict],
    prefix_tmpl: str,
    cont_a: str,
    cont_b: str,
    cont_ans: str,
    gen_bs: int,
    route_tag: str,
    demo_pool: list[dict] | None = None,
) -> tuple[dict, dict]:
    """Run R1 (with 2 fit moral demos) or R3 (unchanged template, skip-leading stop rule)."""
    t0 = time.time()
    n = len(item_specs)
    anchors, cands_a, cands_b = [], [], []
    p1_list = []
    for it in item_specs:
        q, a, d = it["query"], it["analogy"], it["distractor"]
        if demo_pool is not None:
            ex_s = {q.strip(), a.strip(), d.strip()}
            ex_p = {str(it.get("proverb") or "").strip().lower()}
            pref_demo = format_demo_prefix(demo_pool, exclude_stories=ex_s, exclude_provs=ex_p)
        else:
            pref_demo = ""
        for ca, cb in ((a, d), (d, a)):
            anchors.append(q)
            cands_a.append(ca)
            cands_b.append(cb)
            p1_list.append(pref_demo + prefix_tmpl.format(anchor=q, cand_a=ca, cand_b=cb))

    g_ref = _greedy_generate_batch_lines_skip_leading(model, tok, p1_list, dev, MAX_NEW_TOKENS, gen_bs)
    p2_list = [f"{p1} {m1}{cont_a}" for p1, m1 in zip(p1_list, g_ref)]
    g_a = _greedy_generate_batch_lines_skip_leading(model, tok, p2_list, dev, MAX_NEW_TOKENS, gen_bs)
    p3_list = [f"{p2} {ma}{cont_b}" for p2, ma in zip(p2_list, g_a)]
    g_b = _greedy_generate_batch_lines_skip_leading(model, tok, p3_list, dev, MAX_NEW_TOKENS, gen_bs)
    p4_list = [f"{p3} {mb}{cont_ans}" for p3, mb in zip(p3_list, g_b)]

    pairs = []
    for i in range(n):
        ids_ab = SBC._encode_native(tok, p4_list[2 * i])
        ids_ba = SBC._encode_native(tok, p4_list[2 * i + 1])
        pairs.append((ids_ab, ids_ba))

    sc = I162._score_pairs_exact_b1_with_orders(model, pairs, tok_A, tok_B, dev, use_bf16=True)

    qual = {
        "all_lines": summarize_text_quality_redo(
            list(zip(g_ref, anchors)) + list(zip(g_a, cands_a)) + list(zip(g_b, cands_b))
        ),
        "reference_slot": summarize_text_quality_redo(list(zip(g_ref, anchors))),
        "option_a_slot": summarize_text_quality_redo(list(zip(g_a, cands_a))),
        "option_b_slot": summarize_text_quality_redo(list(zip(g_b, cands_b))),
    }
    tie_pp = 0.5 * ((sc["diff_ab"] == 0.0).mean() + (sc["diff_ba"] == 0.0).mean())
    print(
        f"[ITEM164_REDO] {route_tag} n={n} oa={sc['hit'].mean():.4f} pp={sc['per_prompt_hit'].mean():.4f} "
        f"pA={sc['pA_mean']:.4f} tie_pp={tie_pp:.4f} cd={sc['same_story'].mean():.4f} | "
        f"empty={qual['all_lines']['n_empty']}/{qual['all_lines']['n_lines']} ({100*qual['all_lines']['empty_rate']:.2f}%) "
        f"copy8={qual['all_lines']['n_copy_8plus_words']}/{qual['all_lines']['n_lines']} "
        f"elapsed_s={time.time()-t0:.1f}",
        flush=True,
    )
    return sc, qual


def _make_item_specs_with_prov(rows: list[dict], indices: np.ndarray, swap_perm: np.ndarray | None = None) -> list[dict]:
    out = []
    for pos, r_idx in enumerate(indices.tolist()):
        r = rows[int(r_idx)]
        q = rows[int(indices[int(swap_perm[pos])])]["query"] if swap_perm is not None else r["query"]
        out.append({
            "query": q,
            "analogy": r["analogy"],
            "distractor": r["distractor"],
            "category": r["category"],
            "proverb": r.get("proverb", ""),
        })
    return out


def run_self_test():
    th = get_template_hashes_redo()
    assert len(th["bundle_sha256"]) == 64
    assert clean_first_nonempty_line("\n\n   \t Pride goes before a fall.\nSecond line") == "Pride goes before a fall."
    assert clean_first_nonempty_line("\n\n   --- !!! 123\nSecond line") == "--- !!! 123"
    assert is_empty_line_redo(clean_first_nonempty_line("\n\n   --- !!! 123\nSecond line")) is True
    assert is_empty_line_redo(clean_first_nonempty_line("\n\n   Pride goes before a fall.\nSecond line")) is False
    assert is_empty_line_redo("") is True

    # Test demo self-exclusion & zero test-proverb overlap
    fake_rows = [
        {"query": f"Story Q{i}", "analogy": f"Story A{i}", "distractor": f"Story D{i}", "proverb": f"Moral proverb {i}", "category": "far_vs_near"}
        for i in range(6)
    ]
    pool, meta = select_fit_moral_demos(fake_rows, np.array([0, 1, 2, 3]), np.array([4, 5]))
    assert meta["demo_fit_row_indices"] == [0, 1, 2]
    p_def = format_demo_prefix(pool)
    assert "Moral proverb 0" in p_def and "Moral proverb 1" in p_def and "Moral proverb 2" not in p_def
    p_ex0 = format_demo_prefix(pool, exclude_stories={"Story Q0"})
    assert "Moral proverb 0" not in p_ex0 and "Moral proverb 1" in p_ex0 and "Moral proverb 2" in p_ex0

    # Test tie summary
    sc_fake = {
        "diff_ab": np.array([1.0, 0.0, -1.0, 0.0]),
        "diff_ba": np.array([-1.0, 0.0, 1.0, -1.0]),
        "hit": np.array([1.0, 0.0, 0.0, 1.0]),
        "per_prompt_hit": np.array([1.0, 0.0, 0.0, 0.5]),
        "same_story": np.array([1.0, 0.0, 1.0, 0.0]),
        "cd": np.array([1.0, 0.0, 0.0, 0.0]),
    }
    summ = summarize_scored_split_with_ties(sc_fake, np.array(["far_vs_near"] * 4), "test")
    assert abs(summ["total"]["exact_tie_share_pp"] - 0.375) < 1e-6
    assert abs(summ["total"]["exact_tie_share_oa"] - 0.25) < 1e-6
    assert abs(summ["total"]["tie05_order_avg_hit"] - 0.625) < 1e-6
    print("ITEM164_REDO_CPU_SELF_TEST_OK")


def run_redo_core(
    arn_csv: Path,
    out_npz: Path,
    out_json: Path,
    gen_batch_size: int = 16,
    preloaded: tuple | None = None,
) -> dict:
    """Execute Item 164 Step 1 Redo; accepts optional preloaded `(model, tok, rev_sha)` to share Gemma-31B."""
    t_all = time.time()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    gpu_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0
    print(f"[ITEM164_REDO] GPU={gpu_name} VRAM={gpu_vram_gb:.2f}GB | script_sha={_sha256_file(Path(__file__))[:12]}", flush=True)

    rows = I162._load_arn_rows_with_proverb(arn_csv)
    fit_idx, test_idx, split_meta = I156.build_strict_3story_disjoint_arn_split(rows)
    fit_cats = np.array([rows[int(i)]["category"] for i in fit_idx])
    test_cats = np.array([rows[int(i)]["category"] for i in test_idx])
    pool_cats = np.concatenate([fit_cats, test_cats], axis=0)

    demo_pool, demo_meta = select_fit_moral_demos(rows, fit_idx, test_idx)
    print(f"[ITEM164_REDO] Selected leak-free fit demo row indices: {demo_meta['demo_fit_row_indices']}", flush=True)

    test_provs = [rows[int(i)]["proverb"].strip().lower() for i in test_idx]
    test_queries = [rows[int(i)]["query"].strip() for i in test_idx]
    swap_perm = I162C.build_diff_proverb_derangement(test_provs, test_queries, seed=ANCHOR_SWAP_SEED)
    swap_perm_sha = hashlib.sha256(swap_perm.tobytes()).hexdigest()
    assert swap_perm_sha == EXPECTED_SWAP_PERM_SHA, f"Swap perm SHA mismatch: {swap_perm_sha}"

    fit_specs = _make_item_specs_with_prov(rows, fit_idx, swap_perm=None)
    test_right_specs = _make_item_specs_with_prov(rows, test_idx, swap_perm=None)
    test_wrong_specs = _make_item_specs_with_prov(rows, test_idx, swap_perm=swap_perm)

    owns_model = preloaded is None
    if owns_model:
        print(f"[ITEM164_REDO] Loading BASE {TEACHER_HF_ID} (bf16)...", flush=True)
        model, tok, rev_sha = PB._load_model_bf16(TEACHER_HF_ID, hf_token=hf_token)
    else:
        model, tok, rev_sha = preloaded
        print(f"[ITEM164_REDO] Reusing preloaded BASE {TEACHER_HF_ID} (rev={rev_sha[:12]})...", flush=True)

    dev = next(model.parameters()).device
    native_bos, bos_id, _, _, _ = PB._detect_native_bos_85(tok)
    tok_A = tok.encode("Answer: Option A", add_special_tokens=False)[-1]
    tok_B = tok.encode("Answer: Option B", add_special_tokens=False)[-1]
    gen_bs, gen_parity = verify_batched_gen_matches_b1_redo(model, tok, dev, gen_batch_size)

    empty_rates_first: dict = {
        "threshold_stop_if_above": EMPTY_STOP_THRESHOLD,
        "routes_checked": {},
        "any_route_above_20pct": False,
        "stopped_early_on_route": None,
    }

    def _check_empty_and_maybe_stop(route_key: str, rate: float, details: dict) -> bool:
        empty_rates_first["routes_checked"][route_key] = {
            "empty_rate": round(float(rate), 5),
            "above_20pct": bool(rate > EMPTY_STOP_THRESHOLD),
            "details": details,
        }
        if rate > EMPTY_STOP_THRESHOLD:
            empty_rates_first["any_route_above_20pct"] = True
            empty_rates_first["stopped_early_on_route"] = route_key
            print(f"[ITEM164_REDO] STOP_GATE_TRIGGERED route={route_key} empty_rate={rate:.5f} > {EMPTY_STOP_THRESHOLD}", flush=True)
            return True
        return False

    # Map story -> lowercased proverb for self-exclusion on R2 fit demo stories
    story_to_prov_fit: dict[str, str] = {}
    for fi in fit_idx.tolist():
        r = rows[int(fi)]
        story_to_prov_fit[r["query"].strip()] = str(r.get("proverb") or "").strip().lower()
        story_to_prov_fit[r["analogy"].strip()] = str(r.get("proverb") or "").strip().lower()

    # --- 1) R2 (morals only, with 2 fit demonstrations + skip-leading stop rule) ---
    t0 = time.time()
    uniq_stories = []
    seen_s = set()
    for sp_list in (fit_specs, test_right_specs):
        for it in sp_list:
            for k in ("query", "analogy", "distractor"):
                st = it[k]
                if st not in seen_s:
                    seen_s.add(st)
                    uniq_stories.append(st)
    r2_prompts = []
    for st in uniq_stories:
        ex_s = {st.strip()}
        ex_p = {story_to_prov_fit[st.strip()]} if st.strip() in story_to_prov_fit else set()
        pref_d = format_demo_prefix(demo_pool, exclude_stories=ex_s, exclude_provs=ex_p)
        r2_prompts.append(pref_d + I164.R2_MORAL_TEMPLATE.format(story=st))
    r2_morals = _greedy_generate_batch_lines_skip_leading(model, tok, r2_prompts, dev, MAX_NEW_TOKENS, gen_bs)
    moral_map = dict(zip(uniq_stories, r2_morals))

    def _r2_qual(specs):
        pairs_gs = []
        for it in specs:
            for k in ("query", "analogy", "distractor"):
                pairs_gs.append((moral_map[it[k]], it[k]))
        return summarize_text_quality_redo(pairs_gs)

    r2_qual = {
        "unique_stories": summarize_text_quality_redo(list(zip(r2_morals, uniq_stories))),
        "fit_268_story_slots": _r2_qual(fit_specs),
        "test_596_right_story_slots": _r2_qual(test_right_specs),
        "test_596_wrong_story_slots": _r2_qual(test_wrong_specs),
    }
    print(
        f"[ITEM164_REDO] R2 generated n_uniq={len(uniq_stories)} "
        f"empty={r2_qual['unique_stories']['n_empty']}/{len(uniq_stories)} ({100*r2_qual['unique_stories']['empty_rate']:.2f}%) "
        f"copy8={r2_qual['unique_stories']['n_copy_8plus_words']}/{len(uniq_stories)} elapsed_s={time.time()-t0:.1f}",
        flush=True,
    )

    stopped = _check_empty_and_maybe_stop("R2", r2_qual["unique_stories"]["empty_rate"], r2_qual)

    sc_r2_fit = sc_r2_test_r = sc_r2_test_w = None
    sc_r1_fit = sc_r1_test_r = sc_r1_test_w = None
    q_r1_fit = q_r1_test_r = q_r1_test_w = None
    sc_r3_fit = sc_r3_test_r = sc_r3_test_w = None
    q_r3_fit = q_r3_test_r = q_r3_test_w = None
    sc_r0_fit = sc_r0_test_r = sc_r0_test_w = None

    if not stopped:
        sc_r2_fit = I164._score_r2_specs(model, tok, dev, tok_A, tok_B, fit_specs, moral_map)
        sc_r2_test_r = I164._score_r2_specs(model, tok, dev, tok_A, tok_B, test_right_specs, moral_map)
        sc_r2_test_w = I164._score_r2_specs(model, tok, dev, tok_A, tok_B, test_wrong_specs, moral_map)
        print(f"[ITEM164_REDO] R2 scored | fit={sc_r2_fit['hit'].mean():.4f} test_R={sc_r2_test_r['hit'].mean():.4f} test_W={sc_r2_test_w['hit'].mean():.4f}", flush=True)

        # --- 2) R1 (moral in context, with 2 fit demos + skip-leading stop rule) ---
        sc_r1_fit, q_r1_fit = _run_contextual_route_redo(
            model, tok, dev, tok_A, tok_B, fit_specs,
            I164.R1_PREFIX_TEMPLATE, I164.R1_CONT_A, I164.R1_CONT_B, I164.R1_CONT_ANS,
            gen_bs, "R1_fit", demo_pool=demo_pool,
        )
        r1_fit_emp = q_r1_fit["all_lines"]["empty_rate"]
        if r1_fit_emp > EMPTY_STOP_THRESHOLD:
            stopped = _check_empty_and_maybe_stop("R1", r1_fit_emp, {"fit": q_r1_fit})
        else:
            sc_r1_test_r, q_r1_test_r = _run_contextual_route_redo(
                model, tok, dev, tok_A, tok_B, test_right_specs,
                I164.R1_PREFIX_TEMPLATE, I164.R1_CONT_A, I164.R1_CONT_B, I164.R1_CONT_ANS,
                gen_bs, "R1_test_R", demo_pool=demo_pool,
            )
            sc_r1_test_w, q_r1_test_w = _run_contextual_route_redo(
                model, tok, dev, tok_A, tok_B, test_wrong_specs,
                I164.R1_PREFIX_TEMPLATE, I164.R1_CONT_A, I164.R1_CONT_B, I164.R1_CONT_ANS,
                gen_bs, "R1_test_W", demo_pool=demo_pool,
            )
            r1_max_emp = max(q_r1_fit["all_lines"]["empty_rate"], q_r1_test_r["all_lines"]["empty_rate"], q_r1_test_w["all_lines"]["empty_rate"])
            stopped = _check_empty_and_maybe_stop("R1", r1_max_emp, {"fit": q_r1_fit, "test_right": q_r1_test_r, "test_wrong": q_r1_test_w})

    if not stopped:
        # --- 3) R3 (plain one-sentence summary twin of R1, skip-leading stop rule) ---
        sc_r3_fit, q_r3_fit = _run_contextual_route_redo(
            model, tok, dev, tok_A, tok_B, fit_specs,
            I164.R3_PREFIX_TEMPLATE, I164.R3_CONT_A, I164.R3_CONT_B, I164.R3_CONT_ANS,
            gen_bs, "R3_fit", demo_pool=None,
        )
        r3_fit_emp = q_r3_fit["all_lines"]["empty_rate"]
        if r3_fit_emp > EMPTY_STOP_THRESHOLD:
            stopped = _check_empty_and_maybe_stop("R3", r3_fit_emp, {"fit": q_r3_fit})
        else:
            sc_r3_test_r, q_r3_test_r = _run_contextual_route_redo(
                model, tok, dev, tok_A, tok_B, test_right_specs,
                I164.R3_PREFIX_TEMPLATE, I164.R3_CONT_A, I164.R3_CONT_B, I164.R3_CONT_ANS,
                gen_bs, "R3_test_R", demo_pool=None,
            )
            sc_r3_test_w, q_r3_test_w = _run_contextual_route_redo(
                model, tok, dev, tok_A, tok_B, test_wrong_specs,
                I164.R3_PREFIX_TEMPLATE, I164.R3_CONT_A, I164.R3_CONT_B, I164.R3_CONT_ANS,
                gen_bs, "R3_test_W", demo_pool=None,
            )
            r3_max_emp = max(q_r3_fit["all_lines"]["empty_rate"], q_r3_test_r["all_lines"]["empty_rate"], q_r3_test_w["all_lines"]["empty_rate"])
            stopped = _check_empty_and_maybe_stop("R3", r3_max_emp, {"fit": q_r3_fit, "test_right": q_r3_test_r, "test_wrong": q_r3_test_w})

    if not stopped:
        # --- 4) R0 (direct k=0 baseline) ---
        t0 = time.time()
        sc_r0_fit = I164._score_r0_specs(model, tok, dev, tok_A, tok_B, fit_specs, pref="")
        sc_r0_test_r = I164._score_r0_specs(model, tok, dev, tok_A, tok_B, test_right_specs, pref="")
        sc_r0_test_w = I164._score_r0_specs(model, tok, dev, tok_A, tok_B, test_wrong_specs, pref="")
        print(f"[ITEM164_REDO] R0 done | fit={sc_r0_fit['hit'].mean():.4f} test_R={sc_r0_test_r['hit'].mean():.4f} test_W={sc_r0_test_w['hit'].mean():.4f} elapsed_s={time.time()-t0:.1f}", flush=True)

    if owns_model:
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

    if stopped:
        report = {
            "status": "STOPPED_EMPTY_RATE_GT_20PCT",
            "exploratory_only": True,
            "inference_only_no_training": True,
            "item": "Item 164 Step 1 REDONE (06:40 PT Section 2 / 07:25 PT) — STOPPED BY >20% EMPTY-LINE GATE",
            "empty_line_rates_first": empty_rates_first,
            "model_hf_id": TEACHER_HF_ID,
            "model_hf_revision_sha": rev_sha,
            "precision": "bfloat16",
            "native_bos": bool(native_bos),
            "bos_token_id": int(bos_id) if bos_id is not None else None,
            "newline_prefix": False,
            "gpu_name": gpu_name,
            "gpu_vram_gb": gpu_vram_gb,
            "script_sha256": _sha256_file(Path(__file__)),
            "split_mask_sha256": split_meta["split_sha256"],
            "fit_moral_demos_meta": demo_meta,
            "template_hashes": get_template_hashes_redo(),
            "batched_generation_parity": gen_parity,
            "zero_arn_or_moral_text_stored": True,
            "locked_reading_item164_step1": {
                "locked_reading_item164_step1": "STOPPED: empty-line rate > 20% on at least one route (not a test)",
                "step2_teacher_moral_triggered": False,
            },
            "elapsed_s": round(float(time.time() - t_all), 2),
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[ITEM164_REDO] STOPPED & SAVED {out_json.name} sha={_sha256_file(out_json)[:12]}", flush=True)
        return report

    # --- Assemble exact paired summaries & locked readings ---
    sc_by_route = {
        "R0": {"fit": sc_r0_fit, "test_right": sc_r0_test_r, "test_wrong": sc_r0_test_w, "pooled": I164.concat_scored(sc_r0_fit, sc_r0_test_r)},
        "R1": {"fit": sc_r1_fit, "test_right": sc_r1_test_r, "test_wrong": sc_r1_test_w, "pooled": I164.concat_scored(sc_r1_fit, sc_r1_test_r)},
        "R2": {"fit": sc_r2_fit, "test_right": sc_r2_test_r, "test_wrong": sc_r2_test_w, "pooled": I164.concat_scored(sc_r2_fit, sc_r2_test_r)},
        "R3": {"fit": sc_r3_fit, "test_right": sc_r3_test_r, "test_wrong": sc_r3_test_w, "pooled": I164.concat_scored(sc_r3_fit, sc_r3_test_r)},
    }

    routes_summary = {}
    for rk in ROUTES:
        entry = {}
        for sk, cats_arr in (("fit", fit_cats), ("test_right", test_cats), ("pooled", pool_cats), ("test_wrong", test_cats)):
            entry[sk] = summarize_scored_split_with_ties(sc_by_route[rk][sk], cats_arr, f"redo:{rk}:{sk}")
        if rk != "R0":
            entry["paired_vs_R0"] = {}
            for sk, cats_arr in (("fit", fit_cats), ("test_right", test_cats), ("pooled", pool_cats)):
                d_part = {"total": I164._paired_boot_ci(sc_by_route[rk][sk]["hit"], sc_by_route["R0"][sk]["hit"], _det_seed(f"redo:{rk}_vs_R0:{sk}:total"))}
                for p in PARTITIONS:
                    m = cats_arr == p
                    d_part[p] = I164._paired_boot_ci(sc_by_route[rk][sk]["hit"][m], sc_by_route["R0"][sk]["hit"][m], _det_seed(f"redo:{rk}_vs_R0:{sk}:{p}"))
                entry["paired_vs_R0"][sk] = d_part
        rmw_part = {}
        for p in ("total",) + PARTITIONS:
            m = np.ones(len(test_cats), dtype=bool) if p == "total" else (test_cats == p)
            r_t05 = _tie05_hit_vec(sc_by_route[rk]["test_right"])[m]
            w_t05 = _tie05_hit_vec(sc_by_route[rk]["test_wrong"])[m]
            rmw_part[p] = {
                "n": int(m.sum()),
                "right_order_avg": round(float(sc_by_route[rk]["test_right"]["hit"][m].mean()), 5),
                "wrong_order_avg": round(float(sc_by_route[rk]["test_wrong"]["hit"][m].mean()), 5),
                "right_minus_wrong_order_avg": I164._paired_boot_ci(
                    sc_by_route[rk]["test_right"]["hit"][m],
                    sc_by_route[rk]["test_wrong"]["hit"][m],
                    _det_seed(f"redo:{rk}:rmw:{p}"),
                ),
                "tie05_right_minus_wrong_order_avg": I164._paired_boot_ci(
                    r_t05, w_t05, _det_seed(f"redo:{rk}:rmw_t05:{p}"),
                ),
                "right_minus_wrong_per_prompt": I164._paired_boot_ci(
                    sc_by_route[rk]["test_right"]["per_prompt_hit"][m],
                    sc_by_route[rk]["test_wrong"]["per_prompt_hit"][m],
                    _det_seed(f"redo:{rk}:rmw_pp:{p}"),
                ),
            }
        entry["test_596_right_minus_wrong"] = rmw_part
        routes_summary[rk] = entry

    moral_vs_summary = {}
    for rk in ("R1", "R2"):
        moral_vs_summary[f"{rk}_vs_R3"] = {}
        for sk, cats_arr in (("fit", fit_cats), ("test_right", test_cats), ("pooled", pool_cats)):
            d_part = {"total": I164._paired_boot_ci(sc_by_route[rk][sk]["hit"], sc_by_route["R3"][sk]["hit"], _det_seed(f"redo:{rk}_vs_R3:{sk}:total"))}
            for p in PARTITIONS:
                m = cats_arr == p
                d_part[p] = I164._paired_boot_ci(sc_by_route[rk][sk]["hit"][m], sc_by_route["R3"][sk]["hit"][m], _det_seed(f"redo:{rk}_vs_R3:{sk}:{p}"))
            moral_vs_summary[f"{rk}_vs_R3"][sk] = d_part

    reading_164 = I164.classify_item164_step1_reading(
        r1_vs_r0_fvn_pooled=routes_summary["R1"]["paired_vs_R0"]["pooled"]["far_vs_near"],
        r2_vs_r0_fvn_pooled=routes_summary["R2"]["paired_vs_R0"]["pooled"]["far_vs_near"],
        r3_vs_r0_fvn_pooled=routes_summary["R3"]["paired_vs_R0"]["pooled"]["far_vs_near"],
        r1_vs_r3_fvn_pooled=moral_vs_summary["R1_vs_R3"]["pooled"]["far_vs_near"],
        r2_vs_r3_fvn_pooled=moral_vs_summary["R2_vs_R3"]["pooled"]["far_vs_near"],
        r1_fit_fvn=routes_summary["R1"]["fit"]["far_vs_near"]["order_avg_hit"],
        r2_fit_fvn=routes_summary["R2"]["fit"]["far_vs_near"]["order_avg_hit"],
    )
    # 19:10 PT Point 1d note: also verify right-minus-wrong on test_596 far_vs_near
    win_rt = reading_164["step2_winner_on_73_fit_far_vs_near"]
    reading_164["point1d_winner_test_fvn_right_minus_wrong"] = routes_summary[win_rt]["test_596_right_minus_wrong"]["far_vs_near"]["right_minus_wrong_order_avg"]

    def _sigmoid(x):
        x64 = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-x64))).astype(np.float32)

    npz_dict = {
        "fit_idx": fit_idx.astype(np.int32),
        "test_idx": test_idx.astype(np.int32),
        "swap_perm_test": swap_perm.astype(np.int32),
        "fit_p_R1": _sigmoid(sc_r1_fit["margin"]),
        "fit_p_R2": _sigmoid(sc_r2_fit["margin"]),
        "fit_p_R3": _sigmoid(sc_r3_fit["margin"]),
        "fit_p_R0": _sigmoid(sc_r0_fit["margin"]),
    }
    for rk in ROUTES:
        for sk in ("fit", "test_right", "test_wrong"):
            for fk in ("diff_ab", "diff_ba", "margin", "hit", "same_story", "per_prompt_hit", "cd"):
                npz_dict[f"{rk}_{sk}_{fk}"] = sc_by_route[rk][sk][fk].astype(np.float32)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **npz_dict)
    out_npz_sha = _sha256_file(out_npz)

    report = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "inference_only_no_training": True,
        "item": "Item 164 Step 1 REDONE (06:40 PT Section 2 / 07:25 PT): Teacher Labels by Way of the Moral (R0..R3)",
        "empty_line_rates_first": empty_rates_first,
        "model_hf_id": TEACHER_HF_ID,
        "model_hf_revision_sha": rev_sha,
        "precision": "bfloat16",
        "native_bos": bool(native_bos),
        "bos_token_id": int(bos_id) if bos_id is not None else None,
        "newline_prefix": False,
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "script_sha256": _sha256_file(Path(__file__)),
        "split_mask_sha256": split_meta["split_sha256"],
        "n_fit": int(len(fit_idx)),
        "n_test": int(len(test_idx)),
        "n_pooled": int(len(fit_idx) + len(test_idx)),
        "n_far_vs_near_pooled": int((pool_cats == "far_vs_near").sum()),
        "swap_seed": int(ANCHOR_SWAP_SEED),
        "swap_perm_sha256": swap_perm_sha,
        "fit_moral_demos_meta": demo_meta,
        "template_hashes": get_template_hashes_redo(),
        "max_new_tokens_per_line": int(MAX_NEW_TOKENS),
        "skip_leading_whitespace_newlines_then_stop_first_newline": True,
        "batched_generation_parity": gen_parity,
        "zero_arn_or_moral_text_stored": True,
        "out_npz_filename": out_npz.name,
        "out_npz_sha256": out_npz_sha,
        "locked_reading_item164_step1": reading_164,
        "routes_R0_to_R3": routes_summary,
        "moral_vs_summary_contrasts": moral_vs_summary,
        "generated_line_quality_counts": {
            "R1": {"fit": q_r1_fit, "test_right": q_r1_test_r, "test_wrong": q_r1_test_w},
            "R2": r2_qual,
            "R3": {"fit": q_r3_fit, "test_right": q_r3_test_r, "test_wrong": q_r3_test_w},
        },
        "elapsed_s": round(float(time.time() - t_all), 2),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM164_REDO] SAVED {out_json.name} sha={_sha256_file(out_json)[:12]} | npz_sha={out_npz_sha[:12]}", flush=True)
    print(f"[ITEM164_REDO] READING_STEP1: {reading_164['locked_reading_item164_step1']}", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arn-csv", type=Path, default=None)
    ap.add_argument("--out-npz", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--gen-batch-size", type=int, default=16)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert args.arn_csv is not None and args.out_npz is not None and args.out_json is not None
    run_redo_core(args.arn_csv, args.out_npz, args.out_json, gen_batch_size=args.gen_batch_size)


if __name__ == "__main__":
    main()
