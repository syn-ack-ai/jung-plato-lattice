#!/usr/bin/env python3
"""
Exploratory Item 164 Step 1 + Referee 2026-12-01 19:10 PT Point 3:
Base Gemma-31B Teacher Labels by Way of the Moral (R0, R1, R2, R3) +
Base Gemma-31B k=0 & Item 159 k=4 Query-Swap Check (Inference Only, NO Training).

STATUS: EXPLORATORY_UNREGISTERED (Referee Notes 2026-12-01 18:15 PT Point 3,
18:50 PT Point 1d, & 19:10 PT Point 3; pre-committed BEFORE running;
base model `google/gemma-4-31B` bf16 CUDA ONLY; ZERO moral/story/ARN text
stored in git, JSON, NPZ, or stdout!).

Exact Specification:
  - Model: `google/gemma-4-31B` (base, bf16 CUDA, native BOS, newline_prefix=False,
    matching Item 162 teacher prompts verbatim). Single model load on 80GB+ GPU.
  - Items: exact Item 156 strict 3-story-disjoint ARN split (`1af9f98a1d34...`):
      * `268` fit items (right query, both orders AB & BA)
      * `596` test items (right query AND wrong query `seed=1622026`, `0e103d8eaef8`,
        both orders AB & BA)
  - Routes (R5 not applicable: ARN release carries 1 item-level proverb shared by
    query & analogy, 724/1,095 distractors have no release proverb):
      * `R0`: direct answer (`SBC.R2_PROMPT_TEMPLATE`, identical to Item 162/159 k=0)
      * `R1`: moral in context — after the 3 stories, model greedily writes one moral
              line (<= 40 new tokens, stop at first newline) for Reference, Option A,
              and Option B, then reads the usual `Answer: Option` slot (B=1 exact).
      * `R2`: morals only — each unique story's moral is greedily written with THAT
              story alone in context (<= 40 new tokens, stop at first newline); then
              the `Answer: Option` slot is read from the 3 morals alone (no stories).
      * `R3`: twin of R1 — one-sentence plain summary of what happens in place of moral.
      * `k4_direct`: exact Item 159 `k=4` few-shot direct (`seed=159001`, label order
                     `A, B, B, A`, zero overlap with test) on `596` test items, right
                     query AND wrong query, both orders.
  - Locked Reading 1 (Item 164 Step 1, `far_vs_near` pooled = 73 fit + 124 test = 197):
      * "the moral step gives better hard-item labels" if (R1 > R0 & R1 > R3) OR
        (R2 > R0 & R2 > R3), paired 95% CIs strictly > 0;
      * "extra text helps, the moral does not matter" if R1 > R0 & R3 > R0 (both > 0)
        and R1 vs R3 CI includes 0;
      * "no gain shown" otherwise.
      * Always notes alongside: two routes (R1, R2) tested without multiple-testing
        correction.
  - Locked Reading 2 (19:10 PT Point 3, `far_vs_far` test n=168):
      * "the few-shot gain needs the query" if
        (k4_right - k4_wrong) - (k0_right - k0_wrong) paired 95% CI strictly > 0;
      * otherwise "the few-shot gain may be a candidates-only cue".
"""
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
import run_exploratory_item159_fewshot_base_models_cuda as I159
import run_exploratory_item162_copy_base_teacher_answers_cuda as I162
import run_exploratory_item162c_gold_shortcut_and_armf_b7_qwen06b_cuda as I162C

TEACHER_HF_ID = "google/gemma-4-31B"
PARTITIONS = ("far_vs_near", "near_vs_far", "far_vs_far", "near_vs_near")
ROUTES = ("R0", "R1", "R2", "R3")
MAX_NEW_TOKENS = 40
ANCHOR_SWAP_SEED = 1622026
EXPECTED_SWAP_PERM_SHA = "0e103d8eaef80ae86599ea2e11c4ef65c59833eeaf4a76ec33da448f862bb889"

# ---------------------------------------------------------------------------
# Pre-Committed Document-Style Prompt Templates (base model, NO chat tags)
# ---------------------------------------------------------------------------
R0_TEMPLATE = SBC.R2_PROMPT_TEMPLATE

R1_PREFIX_TEMPLATE = (
    "Read the reference passage and the two candidate passages below. "
    "Write one short line stating the underlying moral for each passage, then choose which "
    "candidate shares the same underlying structure or pattern as the reference passage, "
    "Option A or Option B.\n\n"
    "Reference: {anchor}\n\n"
    "Option A: {cand_a}\n\n"
    "Option B: {cand_b}\n\n"
    "Reference moral:"
)
R1_CONT_A = "\nOption A moral:"
R1_CONT_B = "\nOption B moral:"
R1_CONT_ANS = "\n\nAnswer: Option"

R2_MORAL_TEMPLATE = (
    "Read the passage below and state its underlying moral or proverb in one short line.\n\n"
    "Passage: {story}\n\n"
    "Moral:"
)
R2_ANSWER_TEMPLATE = (
    "Read the reference moral and the two candidate morals below. "
    "Which candidate shares the same underlying structure or pattern as the reference moral, "
    "Option A or Option B?\n\n"
    "Reference moral: {m_anchor}\n\n"
    "Option A moral: {m_cand_a}\n\n"
    "Option B moral: {m_cand_b}\n\n"
    "Answer: Option"
)

R3_PREFIX_TEMPLATE = (
    "Read the reference passage and the two candidate passages below. "
    "Write one short plain sentence summarizing what happens in each passage, then choose which "
    "candidate shares the same underlying structure or pattern as the reference passage, "
    "Option A or Option B.\n\n"
    "Reference: {anchor}\n\n"
    "Option A: {cand_a}\n\n"
    "Option B: {cand_b}\n\n"
    "Reference summary:"
)
R3_CONT_A = "\nOption A summary:"
R3_CONT_B = "\nOption B summary:"
R3_CONT_ANS = "\n\nAnswer: Option"

WORD_RE = re.compile(r"[a-z0-9']+")


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)


def get_template_hashes() -> dict:
    parts = {
        "R0_TEMPLATE": R0_TEMPLATE,
        "R1_FULL_SCHEMA": R1_PREFIX_TEMPLATE + "|" + R1_CONT_A + "|" + R1_CONT_B + "|" + R1_CONT_ANS,
        "R2_MORAL_TEMPLATE": R2_MORAL_TEMPLATE,
        "R2_ANSWER_TEMPLATE": R2_ANSWER_TEMPLATE,
        "R3_FULL_SCHEMA": R3_PREFIX_TEMPLATE + "|" + R3_CONT_A + "|" + R3_CONT_B + "|" + R3_CONT_ANS,
    }
    hashes = {k: _sha256_str(v) for k, v in parts.items()}
    hashes["bundle_sha256"] = _sha256_str(json.dumps(hashes, sort_keys=True))
    return hashes


def clean_first_line(raw: str) -> str:
    """Stop strictly at the first newline character and trim outer whitespace."""
    s = raw.replace("\r\n", "\n").replace("\r", "\n")
    if "\n" in s:
        s = s.split("\n", 1)[0]
    return s.strip()


def has_k_word_copy(gen_text: str, story_text: str, k: int = 8) -> bool:
    """Return True iff `gen_text` copies `k` or more consecutive alphanumeric words from `story_text`."""
    g_words = WORD_RE.findall(gen_text.lower())
    if len(g_words) < k:
        return False
    s_words = WORD_RE.findall(story_text.lower())
    if len(s_words) < k:
        return False
    s_ngrams = {tuple(s_words[i : i + k]) for i in range(len(s_words) - k + 1)}
    for i in range(len(g_words) - k + 1):
        if tuple(g_words[i : i + k]) in s_ngrams:
            return True
    return False


def summarize_text_quality(gen_story_pairs: list[tuple[str, str]]) -> dict:
    """Counts and rates ONLY — zero text ever returned or stored."""
    n = len(gen_story_pairs)
    n_empty = 0
    n_copy8 = 0
    word_lens = []
    for gen_s, story_s in gen_story_pairs:
        c = clean_first_line(gen_s)
        if not c:
            n_empty += 1
        if has_k_word_copy(c, story_s, k=8):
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


def _boot_mean_ci(vec: np.ndarray, seed: int, n_boot: int = 10000) -> list[float]:
    arr = np.asarray(vec, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 5), round(float(hi), 5)]


def _paired_boot_ci(a: np.ndarray, b: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = d[idx].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    se = float(bm.std(ddof=1))
    return {
        "n_items": int(n),
        "obs": round(obs, 5),
        "se_boot": round(se, 5),
        "mde_80pct_alpha05": round(2.8 * se, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def summarize_scored_split(sc: dict, cats: np.ndarray, tag: str) -> dict:
    """Summarize order-avg hit, P(A), content-answered share (same_story), and per-prompt acc per partition."""
    def _one(m: np.ndarray, ptag: str) -> dict:
        hit = sc["hit"][m]
        pp = sc["per_prompt_hit"][m]
        ss = sc["same_story"][m]
        pA = 0.5 * ((sc["diff_ab"][m] > 0.0).mean() + (sc["diff_ba"][m] > 0.0).mean())
        return {
            "n": int(m.sum()),
            "order_avg_hit": round(float(hit.mean()), 5),
            "order_avg_ci95": _boot_mean_ci(hit, _det_seed(f"{tag}:{ptag}:oa")),
            "pA": round(float(pA), 5),
            "content_answered_share": round(float(ss.mean()), 5),
            "per_prompt_acc": round(float(pp.mean()), 5),
            "both_orders_correct_rate": round(float(sc["cd"][m].mean()), 5),
        }
    out = {"total": _one(np.ones(len(cats), dtype=bool), "total")}
    for p in PARTITIONS:
        out[p] = _one(cats == p, p)
    return out


def concat_scored(sc1: dict, sc2: dict) -> dict:
    keys = ("hit", "margin", "diff_ab", "diff_ba", "cd", "same_story", "same_story_correct", "per_prompt_hit")
    return {k: np.concatenate([sc1[k], sc2[k]], axis=0) for k in keys}


def classify_item164_step1_reading(
    r1_vs_r0_fvn_pooled: dict,
    r2_vs_r0_fvn_pooled: dict,
    r3_vs_r0_fvn_pooled: dict,
    r1_vs_r3_fvn_pooled: dict,
    r2_vs_r3_fvn_pooled: dict,
    r1_fit_fvn: float,
    r2_fit_fvn: float,
) -> dict:
    """Locked Reading (2026-12-01 18:15 PT Point 3) on far_vs_near pooled (73 fit + 124 test = 197)."""
    r1_wins = bool(r1_vs_r0_fvn_pooled["sig_gt_0"] and r1_vs_r3_fvn_pooled["sig_gt_0"])
    r2_wins = bool(r2_vs_r0_fvn_pooled["sig_gt_0"] and r2_vs_r3_fvn_pooled["sig_gt_0"])
    extra_only = bool(
        r1_vs_r0_fvn_pooled["sig_gt_0"]
        and r3_vs_r0_fvn_pooled["sig_gt_0"]
        and (not r1_vs_r3_fvn_pooled["excludes_zero"])
    )
    if r1_wins or r2_wins:
        label = "the moral step gives better hard-item labels"
        trigger = True
    elif extra_only:
        label = "extra text helps, the moral does not matter"
        trigger = False
    else:
        label = "no gain shown"
        trigger = False
    winner_fit = "R1" if float(r1_fit_fvn) >= float(r2_fit_fvn) else "R2"
    return {
        "locked_reading_item164_step1": label,
        "multiple_testing_note": "Two routes (R1 and R2) are tested and the intervals are not corrected for multiple testing.",
        "r1_gt_r0_and_r3": r1_wins,
        "r2_gt_r0_and_r3": r2_wins,
        "extra_text_only_condition": extra_only,
        "step2_teacher_moral_triggered": trigger,
        "step2_winner_on_73_fit_far_vs_near": winner_fit,
        "r1_fit_far_vs_near_oa": round(float(r1_fit_fvn), 5),
        "r2_fit_far_vs_near_oa": round(float(r2_fit_fvn), 5),
    }


def classify_1910_point3_teacher_fewshot_reading(interaction_fvf: dict) -> dict:
    """Locked Reading (2026-12-01 19:10 PT Point 3) on far_vs_far test (n=168)."""
    if bool(interaction_fvf["sig_gt_0"]):
        lbl = "the few-shot gain needs the query"
    else:
        lbl = "the few-shot gain may be a candidates-only cue"
    return {
        "locked_reading_teacher_fewshot_swap": lbl,
        "far_vs_far_interaction_k4_rmw_minus_k0_rmw": interaction_fvf,
    }


# ---------------------------------------------------------------------------
# Fast & Verified Greedy Line Generation (<= 40 new tokens, stop at first '\n')
# ---------------------------------------------------------------------------
def _newline_token_ids(tok) -> set[int]:
    """Identify token IDs whose decoded string contains a newline character."""
    out = set()
    for s in ("\n", "\n\n", "\r\n", " \n", ".\n"):
        ids = tok.encode(s, add_special_tokens=False)
        for tid in ids:
            if "\n" in tok.decode([tid], skip_special_tokens=False):
                out.add(int(tid))
    if tok.eos_token_id is not None:
        out.add(int(tok.eos_token_id))
    return out


@torch.no_grad()
def _greedy_generate_batch_lines(
    model,
    tok,
    prompts: list[str],
    dev,
    max_new_tokens: int = MAX_NEW_TOKENS,
    batch_size: int = 16,
    stop_tids: set[int] | None = None,
) -> list[str]:
    """Greedy generation (do_sample=False, bf16) stopping as soon as every sequence in a batch
    emits a newline or EOS token (or hits `max_new_tokens`). Uses exact left-padding with
    explicit `attention_mask` and `position_ids` (verified at startup against B=1!)."""
    model.eval()
    if stop_tids is None:
        stop_tids = _newline_token_ids(tok)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id if tok.eos_token_id is not None else 0)
    encoded = [SBC._encode_native(tok, p) for p in prompts]
    n = len(encoded)
    results = [""] * n

    # Sort by length to minimize padding overhead while preserving original indices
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
            # Initial prefill with KV cache
            pos = (attn.cumsum(dim=-1) - 1).clamp(min=0)
            out = model(input_ids=inp, attention_mask=attn, position_ids=pos, use_cache=True)
            past = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1)  # [bsz]
            cur_attn = attn

            for step in range(max_new_tokens):
                nxt_list = next_tok.tolist()
                all_done = True
                for bi in range(bsz):
                    if not finished[bi]:
                        tid = int(nxt_list[bi])
                        gen_ids[bi].append(tid)
                        if tid in stop_tids:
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
            results[orig_i] = clean_first_line(raw)
    return results


@torch.no_grad()
def verify_batched_gen_matches_b1(model, tok, dev, requested_bs: int) -> tuple[int, dict]:
    """Startup guard: verify left-padded batched greedy decoding matches B=1 bit-for-bit on
    two non-ARN synthetic prompts of different lengths; fall back to B=1 if any difference."""
    if requested_bs <= 1:
        return 1, {"requested_bs": int(requested_bs), "used_bs": 1, "b2_matches_b1": None}
    probes = [
        "Read the passage below and state its underlying moral or proverb in one short line.\n\nPassage: A carpenter measured twice before cutting the oak beam.\n\nMoral:",
        "Read the passage below and state its underlying moral or proverb in one short line.\n\nPassage: A merchant traded all his warm winter coats in July for brightly painted glass beads, then froze when the first October frost arrived across the valley.\n\nMoral:",
    ]
    out_b1 = _greedy_generate_batch_lines(model, tok, probes, dev, max_new_tokens=24, batch_size=1)
    out_b2 = _greedy_generate_batch_lines(model, tok, probes, dev, max_new_tokens=24, batch_size=2)
    ok = (out_b1 == out_b2)
    used_bs = int(requested_bs) if ok else 1
    print(f"[ITEM164] BATCH_GEN_PARITY_CHECK requested_bs={requested_bs} b2_matches_b1={ok} -> used_bs={used_bs}", flush=True)
    return used_bs, {"requested_bs": int(requested_bs), "used_bs": int(used_bs), "b2_matches_b1": bool(ok)}


def _run_contextual_route(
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
) -> tuple[dict, dict]:
    """Run R1 or R3 across a list of `(anchor, analogy, distractor)` items in BOTH orders (AB and BA):
      Step 1: generate Reference line (<= 40 tok, stop at '\n')
      Step 2: generate Option A line (<= 40 tok, stop at '\n')
      Step 3: generate Option B line (<= 40 tok, stop at '\n')
      Step 4: score `Answer: Option` slot strictly at B=1 (`use_cache=False`)!
    Returns `(scored_dict, quality_stats_dict)` with ZERO text stored."""
    t0 = time.time()
    n = len(item_specs)
    # Build 2*n prompt records: even = AB (analogy=A, distractor=B), odd = BA (distractor=A, analogy=B)
    anchors, cands_a, cands_b = [], [], []
    p1_list = []
    for it in item_specs:
        q, a, d = it["query"], it["analogy"], it["distractor"]
        for ca, cb in ((a, d), (d, a)):
            anchors.append(q)
            cands_a.append(ca)
            cands_b.append(cb)
            p1_list.append(prefix_tmpl.format(anchor=q, cand_a=ca, cand_b=cb))

    stop_tids = _newline_token_ids(tok)
    g_ref = _greedy_generate_batch_lines(model, tok, p1_list, dev, MAX_NEW_TOKENS, gen_bs, stop_tids)
    p2_list = [f"{p1} {m1}{cont_a}" for p1, m1 in zip(p1_list, g_ref)]
    g_a = _greedy_generate_batch_lines(model, tok, p2_list, dev, MAX_NEW_TOKENS, gen_bs, stop_tids)
    p3_list = [f"{p2} {ma}{cont_b}" for p2, ma in zip(p2_list, g_a)]
    g_b = _greedy_generate_batch_lines(model, tok, p3_list, dev, MAX_NEW_TOKENS, gen_bs, stop_tids)
    p4_list = [f"{p3} {mb}{cont_ans}" for p3, mb in zip(p3_list, g_b)]

    pairs = []
    for i in range(n):
        ids_ab = SBC._encode_native(tok, p4_list[2 * i])
        ids_ba = SBC._encode_native(tok, p4_list[2 * i + 1])
        pairs.append((ids_ab, ids_ba))

    sc = I162._score_pairs_exact_b1_with_orders(model, pairs, tok_A, tok_B, dev, use_bf16=True)

    qual = {
        "all_lines": summarize_text_quality(
            list(zip(g_ref, anchors)) + list(zip(g_a, cands_a)) + list(zip(g_b, cands_b))
        ),
        "reference_slot": summarize_text_quality(list(zip(g_ref, anchors))),
        "option_a_slot": summarize_text_quality(list(zip(g_a, cands_a))),
        "option_b_slot": summarize_text_quality(list(zip(g_b, cands_b))),
    }
    print(
        f"[ITEM164] {route_tag} n={n} oa={sc['hit'].mean():.4f} pp={sc['per_prompt_hit'].mean():.4f} "
        f"pA={sc['pA_mean']:.4f} cd={sc['same_story'].mean():.4f} | "
        f"empty={qual['all_lines']['n_empty']}/{qual['all_lines']['n_lines']} "
        f"copy8={qual['all_lines']['n_copy_8plus_words']}/{qual['all_lines']['n_lines']} "
        f"elapsed_s={time.time()-t0:.1f}",
        flush=True,
    )
    return sc, qual


def _make_item_specs(rows: list[dict], indices: np.ndarray, swap_perm: np.ndarray | None = None) -> list[dict]:
    out = []
    for pos, r_idx in enumerate(indices.tolist()):
        r = rows[int(r_idx)]
        q = rows[int(indices[int(swap_perm[pos])])]["query"] if swap_perm is not None else r["query"]
        out.append({"query": q, "analogy": r["analogy"], "distractor": r["distractor"], "category": r["category"]})
    return out


def _score_r0_specs(model, tok, dev, tok_A: int, tok_B: int, specs: list[dict], pref: str = "") -> dict:
    pairs = []
    for it in specs:
        p_ab = pref + R0_TEMPLATE.format(anchor=it["query"], cand_a=it["analogy"], cand_b=it["distractor"])
        p_ba = pref + R0_TEMPLATE.format(anchor=it["query"], cand_a=it["distractor"], cand_b=it["analogy"])
        pairs.append((SBC._encode_native(tok, p_ab), SBC._encode_native(tok, p_ba)))
    return I162._score_pairs_exact_b1_with_orders(model, pairs, tok_A, tok_B, dev, use_bf16=True)


def _score_r2_specs(model, tok, dev, tok_A: int, tok_B: int, specs: list[dict], moral_map: dict[str, str]) -> dict:
    pairs = []
    for it in specs:
        mq = moral_map[it["query"]]
        ma = moral_map[it["analogy"]]
        md = moral_map[it["distractor"]]
        p_ab = R2_ANSWER_TEMPLATE.format(m_anchor=mq, m_cand_a=ma, m_cand_b=md)
        p_ba = R2_ANSWER_TEMPLATE.format(m_anchor=mq, m_cand_a=md, m_cand_b=ma)
        pairs.append((SBC._encode_native(tok, p_ab), SBC._encode_native(tok, p_ba)))
    return I162._score_pairs_exact_b1_with_orders(model, pairs, tok_A, tok_B, dev, use_bf16=True)


def run_self_test():
    th = get_template_hashes()
    assert len(th["bundle_sha256"]) == 64
    assert clean_first_line("  Pride goes before a fall.\nExtra second line  ") == "Pride goes before a fall."
    assert clean_first_line("\nSecond line") == ""
    story = "The cautious fox waited patiently beside the frozen river until the ice cracked."
    assert has_k_word_copy("The cautious fox waited patiently beside the frozen river.", story, k=8) is True
    assert has_k_word_copy("Patience beats haste when crossing thin ice.", story, k=8) is False

    # Test locked reading classifiers
    sig_pos = {"obs": 0.12, "ci95": [0.05, 0.19], "sig_gt_0": True, "sig_lt_0": False, "excludes_zero": True}
    ns_zero = {"obs": 0.01, "ci95": [-0.04, 0.06], "sig_gt_0": False, "sig_lt_0": False, "excludes_zero": False}
    r_win = classify_item164_step1_reading(sig_pos, ns_zero, ns_zero, sig_pos, ns_zero, 0.65, 0.55)
    assert r_win["locked_reading_item164_step1"] == "the moral step gives better hard-item labels"
    assert r_win["step2_teacher_moral_triggered"] is True and r_win["step2_winner_on_73_fit_far_vs_near"] == "R1"
    r_ext = classify_item164_step1_reading(sig_pos, ns_zero, sig_pos, ns_zero, ns_zero, 0.50, 0.60)
    assert r_ext["locked_reading_item164_step1"] == "extra text helps, the moral does not matter"
    assert r_ext["step2_teacher_moral_triggered"] is False
    r_null = classify_item164_step1_reading(ns_zero, ns_zero, ns_zero, ns_zero, ns_zero, 0.50, 0.51)
    assert r_null["locked_reading_item164_step1"] == "no gain shown"

    t_yes = classify_1910_point3_teacher_fewshot_reading(sig_pos)
    assert t_yes["locked_reading_teacher_fewshot_swap"] == "the few-shot gain needs the query"
    t_no = classify_1910_point3_teacher_fewshot_reading(ns_zero)
    assert t_no["locked_reading_teacher_fewshot_swap"] == "the few-shot gain may be a candidates-only cue"

    print(f"ITEM164_TEMPLATE_HASHES={json.dumps(th, indent=2)}")
    print("ITEM164_CPU_SELF_TEST_OK")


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
    t_all = time.time()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    gpu_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0
    print(f"[ITEM164] GPU={gpu_name} VRAM={gpu_vram_gb:.2f}GB | script_sha={_sha256_file(Path(__file__))[:12]}", flush=True)

    rows = I162._load_arn_rows_with_proverb(args.arn_csv)
    fit_idx, test_idx, split_meta = I156.build_strict_3story_disjoint_arn_split(rows)
    fit_cats = np.array([rows[int(i)]["category"] for i in fit_idx])
    test_cats = np.array([rows[int(i)]["category"] for i in test_idx])
    pool_cats = np.concatenate([fit_cats, test_cats], axis=0)

    # Exact wrong-query derangement on test_idx matching Item 162c (seed=1622026)
    test_provs = [rows[int(i)]["proverb"].strip().lower() for i in test_idx]
    test_queries = [rows[int(i)]["query"].strip() for i in test_idx]
    swap_perm = I162C.build_diff_proverb_derangement(test_provs, test_queries, seed=ANCHOR_SWAP_SEED)
    swap_perm_sha = hashlib.sha256(swap_perm.tobytes()).hexdigest()
    assert swap_perm_sha == EXPECTED_SWAP_PERM_SHA, f"Swap perm SHA mismatch: {swap_perm_sha}"

    fit_specs = _make_item_specs(rows, fit_idx, swap_perm=None)
    test_right_specs = _make_item_specs(rows, test_idx, swap_perm=None)
    test_wrong_specs = _make_item_specs(rows, test_idx, swap_perm=swap_perm)

    # Exact Item 159 k=4 few-shot prefix
    exs_k8, k4_meta = I159._select_arn_fewshot_examples(rows, fit_idx, test_idx, seed=159001)
    k4_prefix = "".join(I159._format_example(e["query"], e["cand_a"], e["cand_b"], e["ans"]) for e in exs_k8[:4])

    print(f"[ITEM164] Loading BASE {TEACHER_HF_ID} (bf16)...", flush=True)
    model, tok, rev_sha = PB._load_model_bf16(TEACHER_HF_ID, hf_token=hf_token)
    dev = next(model.parameters()).device
    native_bos, bos_id, _, _, _ = PB._detect_native_bos_85(tok)
    tok_A = tok.encode("Answer: Option A", add_special_tokens=False)[-1]
    tok_B = tok.encode("Answer: Option B", add_special_tokens=False)[-1]
    gen_bs, gen_parity = verify_batched_gen_matches_b1(model, tok, dev, args.gen_batch_size)

    # --- 1) R0 (direct k=0) ---
    t0 = time.time()
    sc_r0_fit = _score_r0_specs(model, tok, dev, tok_A, tok_B, fit_specs, pref="")
    sc_r0_test_r = _score_r0_specs(model, tok, dev, tok_A, tok_B, test_right_specs, pref="")
    sc_r0_test_w = _score_r0_specs(model, tok, dev, tok_A, tok_B, test_wrong_specs, pref="")
    print(f"[ITEM164] R0 done | fit={sc_r0_fit['hit'].mean():.4f} test_R={sc_r0_test_r['hit'].mean():.4f} test_W={sc_r0_test_w['hit'].mean():.4f} elapsed_s={time.time()-t0:.1f}", flush=True)

    # --- 2) Item 159 k=4 direct (19:10 PT Point 3) ---
    t0 = time.time()
    sc_k4_test_r = _score_r0_specs(model, tok, dev, tok_A, tok_B, test_right_specs, pref=k4_prefix)
    sc_k4_test_w = _score_r0_specs(model, tok, dev, tok_A, tok_B, test_wrong_specs, pref=k4_prefix)
    print(f"[ITEM164] k4_direct done | test_R={sc_k4_test_r['hit'].mean():.4f} test_W={sc_k4_test_w['hit'].mean():.4f} elapsed_s={time.time()-t0:.1f}", flush=True)

    # --- 3) R2 (morals only, generated per unique story alone in context) ---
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
    r2_prompts = [R2_MORAL_TEMPLATE.format(story=st) for st in uniq_stories]
    r2_morals = _greedy_generate_batch_lines(model, tok, r2_prompts, dev, MAX_NEW_TOKENS, gen_bs)
    moral_map = dict(zip(uniq_stories, r2_morals))
    sc_r2_fit = _score_r2_specs(model, tok, dev, tok_A, tok_B, fit_specs, moral_map)
    sc_r2_test_r = _score_r2_specs(model, tok, dev, tok_A, tok_B, test_right_specs, moral_map)
    sc_r2_test_w = _score_r2_specs(model, tok, dev, tok_A, tok_B, test_wrong_specs, moral_map)

    def _r2_qual(specs):
        pairs_gs = []
        for it in specs:
            for k in ("query", "analogy", "distractor"):
                pairs_gs.append((moral_map[it[k]], it[k]))
        return summarize_text_quality(pairs_gs)

    r2_qual = {
        "unique_stories": summarize_text_quality(list(zip(r2_morals, uniq_stories))),
        "fit_268_story_slots": _r2_qual(fit_specs),
        "test_596_right_story_slots": _r2_qual(test_right_specs),
        "test_596_wrong_story_slots": _r2_qual(test_wrong_specs),
    }
    print(
        f"[ITEM164] R2 done | n_uniq={len(uniq_stories)} fit={sc_r2_fit['hit'].mean():.4f} "
        f"test_R={sc_r2_test_r['hit'].mean():.4f} test_W={sc_r2_test_w['hit'].mean():.4f} "
        f"empty={r2_qual['unique_stories']['n_empty']}/{len(uniq_stories)} "
        f"copy8={r2_qual['unique_stories']['n_copy_8plus_words']}/{len(uniq_stories)} "
        f"elapsed_s={time.time()-t0:.1f}",
        flush=True,
    )

    # --- 4) R1 (moral in context) ---
    sc_r1_fit, q_r1_fit = _run_contextual_route(
        model, tok, dev, tok_A, tok_B, fit_specs, R1_PREFIX_TEMPLATE, R1_CONT_A, R1_CONT_B, R1_CONT_ANS, gen_bs, "R1_fit"
    )
    sc_r1_test_r, q_r1_test_r = _run_contextual_route(
        model, tok, dev, tok_A, tok_B, test_right_specs, R1_PREFIX_TEMPLATE, R1_CONT_A, R1_CONT_B, R1_CONT_ANS, gen_bs, "R1_test_R"
    )
    sc_r1_test_w, q_r1_test_w = _run_contextual_route(
        model, tok, dev, tok_A, tok_B, test_wrong_specs, R1_PREFIX_TEMPLATE, R1_CONT_A, R1_CONT_B, R1_CONT_ANS, gen_bs, "R1_test_W"
    )

    # --- 5) R3 (plain one-sentence summary twin of R1) ---
    sc_r3_fit, q_r3_fit = _run_contextual_route(
        model, tok, dev, tok_A, tok_B, fit_specs, R3_PREFIX_TEMPLATE, R3_CONT_A, R3_CONT_B, R3_CONT_ANS, gen_bs, "R3_fit"
    )
    sc_r3_test_r, q_r3_test_r = _run_contextual_route(
        model, tok, dev, tok_A, tok_B, test_right_specs, R3_PREFIX_TEMPLATE, R3_CONT_A, R3_CONT_B, R3_CONT_ANS, gen_bs, "R3_test_R"
    )
    sc_r3_test_w, q_r3_test_w = _run_contextual_route(
        model, tok, dev, tok_A, tok_B, test_wrong_specs, R3_PREFIX_TEMPLATE, R3_CONT_A, R3_CONT_B, R3_CONT_ANS, gen_bs, "R3_test_W"
    )

    # Free GPU memory
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

    # --- Assemble exact paired summaries & locked readings ---
    sc_by_route = {
        "R0": {"fit": sc_r0_fit, "test_right": sc_r0_test_r, "test_wrong": sc_r0_test_w, "pooled": concat_scored(sc_r0_fit, sc_r0_test_r)},
        "R1": {"fit": sc_r1_fit, "test_right": sc_r1_test_r, "test_wrong": sc_r1_test_w, "pooled": concat_scored(sc_r1_fit, sc_r1_test_r)},
        "R2": {"fit": sc_r2_fit, "test_right": sc_r2_test_r, "test_wrong": sc_r2_test_w, "pooled": concat_scored(sc_r2_fit, sc_r2_test_r)},
        "R3": {"fit": sc_r3_fit, "test_right": sc_r3_test_r, "test_wrong": sc_r3_test_w, "pooled": concat_scored(sc_r3_fit, sc_r3_test_r)},
    }

    routes_summary = {}
    for rk in ROUTES:
        entry = {}
        for sk, cats_arr in (("fit", fit_cats), ("test_right", test_cats), ("pooled", pool_cats), ("test_wrong", test_cats)):
            entry[sk] = summarize_scored_split(sc_by_route[rk][sk], cats_arr, f"{rk}:{sk}")
        # Paired diffs vs R0 on fit, test_right, pooled
        if rk != "R0":
            entry["paired_vs_R0"] = {}
            for sk, cats_arr in (("fit", fit_cats), ("test_right", test_cats), ("pooled", pool_cats)):
                d_part = {"total": _paired_boot_ci(sc_by_route[rk][sk]["hit"], sc_by_route["R0"][sk]["hit"], _det_seed(f"{rk}_vs_R0:{sk}:total"))}
                for p in PARTITIONS:
                    m = cats_arr == p
                    d_part[p] = _paired_boot_ci(sc_by_route[rk][sk]["hit"][m], sc_by_route["R0"][sk]["hit"][m], _det_seed(f"{rk}_vs_R0:{sk}:{p}"))
                entry["paired_vs_R0"][sk] = d_part
        # Right minus wrong on test_596
        rmw_part = {}
        for p in ("total",) + PARTITIONS:
            m = np.ones(len(test_cats), dtype=bool) if p == "total" else (test_cats == p)
            rmw_part[p] = {
                "n": int(m.sum()),
                "right_order_avg": round(float(sc_by_route[rk]["test_right"]["hit"][m].mean()), 5),
                "wrong_order_avg": round(float(sc_by_route[rk]["test_wrong"]["hit"][m].mean()), 5),
                "right_minus_wrong_order_avg": _paired_boot_ci(
                    sc_by_route[rk]["test_right"]["hit"][m],
                    sc_by_route[rk]["test_wrong"]["hit"][m],
                    _det_seed(f"{rk}:rmw:{p}"),
                ),
                "right_minus_wrong_per_prompt": _paired_boot_ci(
                    sc_by_route[rk]["test_right"]["per_prompt_hit"][m],
                    sc_by_route[rk]["test_wrong"]["per_prompt_hit"][m],
                    _det_seed(f"{rk}:rmw_pp:{p}"),
                ),
            }
        entry["test_596_right_minus_wrong"] = rmw_part
        routes_summary[rk] = entry

    # Paired R1 vs R3 and R2 vs R3 (fit, test_right, pooled)
    moral_vs_summary = {}
    for rk in ("R1", "R2"):
        moral_vs_summary[f"{rk}_vs_R3"] = {}
        for sk, cats_arr in (("fit", fit_cats), ("test_right", test_cats), ("pooled", pool_cats)):
            d_part = {"total": _paired_boot_ci(sc_by_route[rk][sk]["hit"], sc_by_route["R3"][sk]["hit"], _det_seed(f"{rk}_vs_R3:{sk}:total"))}
            for p in PARTITIONS:
                m = cats_arr == p
                d_part[p] = _paired_boot_ci(sc_by_route[rk][sk]["hit"][m], sc_by_route["R3"][sk]["hit"][m], _det_seed(f"{rk}_vs_R3:{sk}:{p}"))
            moral_vs_summary[f"{rk}_vs_R3"][sk] = d_part

    # Locked Reading 1 (Item 164 Step 1)
    reading_164 = classify_item164_step1_reading(
        r1_vs_r0_fvn_pooled=routes_summary["R1"]["paired_vs_R0"]["pooled"]["far_vs_near"],
        r2_vs_r0_fvn_pooled=routes_summary["R2"]["paired_vs_R0"]["pooled"]["far_vs_near"],
        r3_vs_r0_fvn_pooled=routes_summary["R3"]["paired_vs_R0"]["pooled"]["far_vs_near"],
        r1_vs_r3_fvn_pooled=moral_vs_summary["R1_vs_R3"]["pooled"]["far_vs_near"],
        r2_vs_r3_fvn_pooled=moral_vs_summary["R2_vs_R3"]["pooled"]["far_vs_near"],
        r1_fit_fvn=routes_summary["R1"]["fit"]["far_vs_near"]["order_avg_hit"],
        r2_fit_fvn=routes_summary["R2"]["fit"]["far_vs_near"]["order_avg_hit"],
    )

    # 19:10 PT Point 3: k=4 vs k=0 query-swap interaction on test_596
    k4_summary = {
        "fewshot_meta": k4_meta,
        "test_right": summarize_scored_split(sc_k4_test_r, test_cats, "k4:test_right"),
        "test_wrong": summarize_scored_split(sc_k4_test_w, test_cats, "k4:test_wrong"),
        "test_596_right_minus_wrong": {},
        "interaction_k4_rmw_minus_k0_rmw": {},
    }
    for p in ("total",) + PARTITIONS:
        m = np.ones(len(test_cats), dtype=bool) if p == "total" else (test_cats == p)
        k4_rmw_vec = sc_k4_test_r["hit"][m] - sc_k4_test_w["hit"][m]
        k0_rmw_vec = sc_r0_test_r["hit"][m] - sc_r0_test_w["hit"][m]
        k4_summary["test_596_right_minus_wrong"][p] = {
            "n": int(m.sum()),
            "right_order_avg": round(float(sc_k4_test_r["hit"][m].mean()), 5),
            "wrong_order_avg": round(float(sc_k4_test_w["hit"][m].mean()), 5),
            "right_minus_wrong_order_avg": _paired_boot_ci(
                sc_k4_test_r["hit"][m], sc_k4_test_w["hit"][m], _det_seed(f"k4:rmw:{p}")
            ),
            "right_minus_wrong_per_prompt": _paired_boot_ci(
                sc_k4_test_r["per_prompt_hit"][m], sc_k4_test_w["per_prompt_hit"][m], _det_seed(f"k4:rmw_pp:{p}")
            ),
        }
        k4_summary["interaction_k4_rmw_minus_k0_rmw"][p] = _paired_boot_ci(
            k4_rmw_vec, k0_rmw_vec, _det_seed(f"k4_vs_k0_inter:{p}")
        )
    reading_pt3 = classify_1910_point3_teacher_fewshot_reading(k4_summary["interaction_k4_rmw_minus_k0_rmw"]["far_vs_far"])

    # Save strictly numerical NPZ outside git (incl. fit soft labels for optional Step 2 teacher_moral)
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
    for sk, sc_obj in (("test_right", sc_k4_test_r), ("test_wrong", sc_k4_test_w)):
        for fk in ("diff_ab", "diff_ba", "margin", "hit", "same_story", "per_prompt_hit", "cd"):
            npz_dict[f"k4_direct_{sk}_{fk}"] = sc_obj[fk].astype(np.float32)

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, **npz_dict)
    out_npz_sha = _sha256_file(args.out_npz)

    report = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "inference_only_no_training": True,
        "item": "Item 164 Step 1 (Teacher Labels by Way of the Moral, R0..R3) + 19:10 PT Point 3 (Gemma-31B k=0 & Item 159 k=4 Query-Swap)",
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
        "template_hashes": get_template_hashes(),
        "max_new_tokens_per_line": int(MAX_NEW_TOKENS),
        "greedy_stop_at_first_newline": True,
        "batched_generation_parity": gen_parity,
        "r5_applicable": False,
        "r5_reason": "ARN release carries one item-level proverb shared by query and analogy (175 unique across 1,095 rows); 724/1,095 distractors have no release proverb.",
        "zero_arn_or_moral_text_stored": True,
        "out_npz_filename": args.out_npz.name,
        "out_npz_sha256": out_npz_sha,
        "locked_reading_item164_step1": reading_164,
        "locked_reading_1910_point3_teacher_fewshot_swap": reading_pt3,
        "routes_R0_to_R3": routes_summary,
        "moral_vs_summary_contrasts": moral_vs_summary,
        "teacher_k4_vs_k0_query_swap": k4_summary,
        "generated_line_quality_counts": {
            "R1": {"fit": q_r1_fit, "test_right": q_r1_test_r, "test_wrong": q_r1_test_w},
            "R2": r2_qual,
            "R3": {"fit": q_r3_fit, "test_right": q_r3_test_r, "test_wrong": q_r3_test_w},
        },
        "elapsed_s": round(float(time.time() - t_all), 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM164] SAVED {args.out_json.name} sha={_sha256_file(args.out_json)[:12]} | npz_sha={out_npz_sha[:12]}", flush=True)
    print(f"[ITEM164] READING_STEP1: {reading_164['locked_reading_item164_step1']}", flush=True)
    print(f"[ITEM164] READING_PT3  : {reading_pt3['locked_reading_teacher_fewshot_swap']}", flush=True)


if __name__ == "__main__":
    main()
