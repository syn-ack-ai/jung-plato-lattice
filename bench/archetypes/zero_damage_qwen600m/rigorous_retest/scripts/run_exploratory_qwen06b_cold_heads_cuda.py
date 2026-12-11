#!/usr/bin/env python3
"""
Exploratory Descriptive Probe: "COLD HEADS IN QWEN" (Qwen/Qwen3-0.6B-Base).
Authority: Author's Note (2026-12-05 ~18:30 PT) (PR agent).

1. Deterministic synthetic entity-value look-up generator (no external/tinyarch files):
   - N = 320 items (4 surface layouts x 2 recency conditions x 40 items/cell), seed = 20261205.
   - 3 distinct 1-token entities per item; K in {5, 6, 7} statements with pairwise-distinct
     single-digit values from {1..9}; queried entity ALWAYS updated at least once (stale value
     always present); no consecutive identical entities.
   - Half (160) `not_recent` (queried entity's latest value is NOT the most recent value in prompt;
     lag in {1, 2, 3}); half (160) `most_recent` (queried entity's latest value IS last statement).
   - Zero raw prompt text is written into the output JSON (`zero_text_stored = true`).

2. On untouched cached Qwen/Qwen3-0.6B-Base (bf16, TF32 OFF, attn_implementation="eager"):
   - Lookup accuracy (full-vocab top-1, 10-way digit argmax, in-prompt K-value argmax) overall,
     by recency condition, by lag, and by surface layout, plus recency & stale error rates.
   - For every query head (L in 0..27, h in 0..15; 448 heads total, 2:1 GQA kv = h // 2) at the
     answer read point t_i = len(ids_i) - 1:
       * attention entropy H_with_tok0 and H_no_tok0 (renormalized on 1..t_i), in nats, fp32
       * p_prev (correct latest value token), p_rec (most recent value token), p_stale_last,
         p_stale_sum, p_other_val_sum, p_prev_ent, p_q_ent, p_prev_pre, p_tok0, p_self, plus _no0
       * matched-position reference entropy on distinct `fresh_code_vault_1000.jsonl` passages
         at exact same causal index t_i (primary reference), and disjoint `wikitext2_raw_test.json`
         chunks at exact same causal index t_i (secondary prose sensitivity reference).

3. Selector-like heads (pre-registered descriptive criteria on `not_recent`, n = 160, 10k item boot):
   - Significantly colder than `vault` (without token 0): dH_no0 95% CI upper bound < 0
   - Substantial attention on correct earlier value: p_prev_nr 95% CI lower bound >= 0.05
   - Beats recency shortcut: (p_prev_nr - p_rec_nr) 95% CI lower bound > 0
   - Reports full selector-like list (plus GQA sibling kv = h // 2, strong tier p_prev >= 0.10,
     4-layout consistency, top-15 coldest, top-15 highest p_prev_nr, and full 448-head table).

4. Descriptive checkpoint comparison on the 6 saved `a_kl_distill` / `b_prime_distill` (s101-103)
   checkpoints (primary), plus optional decoupling reference checkpoints already cached on dreamer
   (`a_kl` s101-103 to separate KD from code-FT+KL, `b_prime_lam01` s101-103, `a` s101, `b_prime` s101).

Inference only. Zero downloads (--local-files-only). Zero training. Zero paper/ edits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

MODEL_ID = "Qwen/Qwen3-0.6B-Base"
DATASET_SEED = 20261205
BOOT_SEED = 20261205
N_BOOT = 10000
N_PER_CELL = 40  # 4 layouts x 2 conditions x 40 = 320 items

LAYOUTS = ("prose_ledger", "kv_log", "python_assign", "table_rows")
DAY_LABELS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")

# 24 entity names verified as exact 1-token in Qwen3 tokenizer (both bare and space-prefixed)
ENTITY_POOL = (
    "Alpha", "Beta", "Delta", "Gamma", "Nova", "Echo", "Atlas", "Ruby",
    "Alice", "Bob", "Carol", "David", "Frank", "Grace", "Henry", "Jack",
    "Kate", "Paul", "Peter", "Sarah", "Sigma", "Omega", "Wolf", "Fox",
)

N_LAYERS = 28
N_HEADS = 16
N_KV_HEADS = 8
SYNCED_LAYERS = (5, 15, 22)

# Pre-registered descriptive selector-like thresholds (locked before running)
THRESH_P_PREV_CI_LO = 0.05
THRESH_P_PREV_STRONG = 0.10
THRESH_DH_STRONG = -0.50


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def render_item_with_spans(
    layout: str,
    stmts: list[tuple[str, int]],
    query_ent: str,
) -> tuple[str, list[dict[str, int]], tuple[int, int]]:
    """Build exact prompt string and exact character (start, end) spans for every
    statement's entity and digit value, plus the query entity span."""
    parts: list[str] = []
    spans: list[dict[str, int]] = []
    cur = 0

    def emit(s: str) -> tuple[int, int]:
        nonlocal cur
        parts.append(s)
        st = cur
        cur += len(s)
        return st, cur

    seen: set[str] = set()
    if layout == "prose_ledger":
        for idx, (ent, val) in enumerate(stmts):
            if idx > 0:
                emit(" ")
            if ent not in seen:
                emit("Initially ")
                es = emit(ent)
                emit(" is ")
            else:
                emit("Later ")
                es = emit(ent)
                emit(" changes to ")
            vs = emit(str(val))
            emit(".")
            seen.add(ent)
            spans.append({"ent_s": es[0], "ent_e": es[1], "val_s": vs[0], "val_e": vs[1]})
        emit(" Now the value of ")
        qes = emit(query_ent)
        emit(" is ")
    elif layout == "kv_log":
        emit("Log:\n")
        for ent, val in stmts:
            es = emit(ent)
            emit(": ")
            vs = emit(str(val))
            emit("\n")
            spans.append({"ent_s": es[0], "ent_e": es[1], "val_s": vs[0], "val_e": vs[1]})
        emit("Query ")
        qes = emit(query_ent)
        emit(": ")
    elif layout == "python_assign":
        for ent, val in stmts:
            es = emit(ent)
            emit(" = ")
            vs = emit(str(val))
            emit("\n")
            spans.append({"ent_s": es[0], "ent_e": es[1], "val_s": vs[0], "val_e": vs[1]})
        emit("assert ")
        qes = emit(query_ent)
        emit(" == ")
    elif layout == "table_rows":
        emit("day | entity | value\n")
        for idx, (ent, val) in enumerate(stmts):
            emit(f"{DAY_LABELS[idx]} | ")
            es = emit(ent)
            emit(" | ")
            vs = emit(str(val))
            emit("\n")
            spans.append({"ent_s": es[0], "ent_e": es[1], "val_s": vs[0], "val_e": vs[1]})
        emit("now | ")
        qes = emit(query_ent)
        emit(" | ")
    else:
        raise ValueError(f"Unknown layout: {layout}")

    prompt = "".join(parts)
    for (ent, val), sp in zip(stmts, spans):
        assert prompt[sp["ent_s"]:sp["ent_e"]] == ent
        assert prompt[sp["val_s"]:sp["val_e"]] == str(val)
    assert prompt[qes[0]:qes[1]] == query_ent
    return prompt, spans, qes


def generate_lookup_dataset(seed: int = DATASET_SEED, n_per_cell: int = N_PER_CELL) -> list[dict[str, Any]]:
    """Generate deterministic balanced entity-value look-up items."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    item_id = 0

    for layout in LAYOUTS:
        for is_recent in (False, True):
            for c_idx in range(n_per_cell):
                k_stmts = (5, 6, 7)[c_idx % 3]
                if is_recent:
                    lag = 0
                else:
                    lag = (1, 2)[c_idx % 2] if k_stmts == 5 else (1, 2, 3)[c_idx % 3]
                k_ans = k_stmts - 1 - lag
                assert k_ans >= 2, f"Need k_ans>=2 for stale separation, got k={k_stmts} lag={lag}"

                ents3 = rng.sample(ENTITY_POOL, 3)
                q_ent, d1, d2 = ents3[0], ents3[1], ents3[2]

                seq_ents: list[str] | None = None
                for _ in range(500):
                    arr: list[str | None] = [None] * k_stmts
                    arr[k_ans] = q_ent
                    k_stale = rng.randrange(0, k_ans - 1)
                    arr[k_stale] = q_ent
                    ok = True
                    for t in range(k_ans + 1, k_stmts):
                        opts = [e for e in (d1, d2) if e != arr[t - 1]]
                        arr[t] = rng.choice(opts)
                    for t in range(k_ans):
                        if arr[t] is not None:
                            if t > 0 and arr[t] == arr[t - 1]:
                                ok = False
                                break
                            continue
                        prev_e = arr[t - 1] if t > 0 else None
                        next_e = arr[t + 1] if arr[t + 1] is not None else None
                        pool = [d1, d2]
                        if rng.random() < 0.15:
                            pool.append(q_ent)
                        opts = [e for e in pool if e != prev_e and e != next_e]
                        if not opts:
                            opts = [e for e in (d1, d2, q_ent) if e != prev_e and e != next_e]
                        if not opts:
                            ok = False
                            break
                        arr[t] = rng.choice(opts)
                    if not ok or any(x is None for x in arr):
                        continue
                    final_arr = [str(x) for x in arr]
                    if any(final_arr[t] == final_arr[t - 1] for t in range(1, k_stmts)):
                        continue
                    if set(final_arr) != {q_ent, d1, d2}:
                        continue
                    if sum(x == q_ent for x in final_arr) < 2:
                        continue
                    if final_arr[k_ans] != q_ent:
                        continue
                    if any(final_arr[t] == q_ent for t in range(k_ans + 1, k_stmts)):
                        continue
                    seq_ents = final_arr
                    break
                assert seq_ents is not None, f"Failed to construct entity sequence at item {item_id}"

                vals = rng.sample(range(1, 10), k_stmts)
                stmts = list(zip(seq_ents, vals))
                prompt, spans, qes = render_item_with_spans(layout, stmts, q_ent)

                stale_stmt_idxs = [t for t in range(k_ans) if seq_ents[t] == q_ent]
                other_stmt_idxs = [
                    t for t in range(k_stmts)
                    if t != k_ans and t != (k_stmts - 1) and t not in stale_stmt_idxs
                ]
                assert len(stale_stmt_idxs) >= 1
                ans_val = vals[k_ans]
                rec_val = vals[-1]
                stale_vals = [int(vals[t]) for t in stale_stmt_idxs]
                if is_recent:
                    assert ans_val == rec_val and k_ans == k_stmts - 1
                else:
                    assert ans_val != rec_val and k_ans < k_stmts - 1

                items.append({
                    "item_id": item_id,
                    "layout": layout,
                    "is_recent": bool(is_recent),
                    "k_stmts": int(k_stmts),
                    "lag": int(lag),
                    "k_ans": int(k_ans),
                    "stale_stmt_idxs": stale_stmt_idxs,
                    "other_stmt_idxs": other_stmt_idxs,
                    "query_ent": q_ent,
                    "ans_val": int(ans_val),
                    "rec_val": int(rec_val),
                    "stale_vals": stale_vals,
                    "all_vals": [int(v) for v in vals],
                    "stmts": [(e, int(v)) for e, v in stmts],
                    "prompt": prompt,
                    "spans": spans,
                    "q_ent_span": qes,
                })
                item_id += 1

    return items


def tokenize_and_locate(items: list[dict[str, Any]], tok: Any) -> tuple[list[dict[str, Any]], list[int]]:
    """Tokenize full prompts with offset mapping and assert exact 1-token entity & digit indices."""
    digit_ids = [tok.encode(str(d), add_special_tokens=False) for d in range(10)]
    for d, ids in enumerate(digit_ids):
        assert len(ids) == 1, f"Digit {d} not 1 token: {ids}"
    digit_id_list = [ids[0] for ids in digit_ids]
    digit_id_set = set(digit_id_list)

    out: list[dict[str, Any]] = []
    for it in items:
        enc = tok(it["prompt"], add_special_tokens=False, return_offsets_mapping=True)
        ids: list[int] = list(enc["input_ids"])
        offs: list[tuple[int, int]] = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
        n_tok = len(ids)

        def find_single_tok(cs: int, ce: int, expected_strip: str) -> int:
            hits = [ti for ti, (a, b) in enumerate(offs) if a < ce and b > cs]
            assert len(hits) == 1, (
                f"Span ({cs},{ce})={expected_strip!r} mapped to {hits} "
                f"({[(ids[h], tok.decode([ids[h]]), offs[h]) for h in hits]}) in layout={it['layout']}"
            )
            ti = hits[0]
            dec = tok.decode([ids[ti]]).strip()
            assert dec == expected_strip, f"Decoded {dec!r} != {expected_strip!r}"
            return ti

        val_pos: list[int] = []
        ent_pos: list[int] = []
        for (ent, val), sp in zip(it["stmts"], it["spans"]):
            ep = find_single_tok(sp["ent_s"], sp["ent_e"], ent)
            vp = find_single_tok(sp["val_s"], sp["val_e"], str(val))
            assert ids[vp] == digit_id_list[val], f"Val token mismatch at {vp}"
            assert vp >= 1, "Value token cannot be at position 0"
            ent_pos.append(ep)
            val_pos.append(vp)

        found_digits = [ti for ti, tid in enumerate(ids) if tid in digit_id_set]
        assert found_digits == val_pos, f"Stray digit tokens: {found_digits} vs {val_pos} ({it['layout']})"

        q_ep = find_single_tok(it["q_ent_span"][0], it["q_ent_span"][1], it["query_ent"])
        assert q_ep not in ent_pos and q_ep < n_tok - 1

        k_ans = it["k_ans"]
        pos_prev = val_pos[k_ans]
        pos_rec = val_pos[-1]
        pos_stale = [val_pos[k] for k in it["stale_stmt_idxs"]]
        pos_other_val = [val_pos[k] for k in it["other_stmt_idxs"]]
        pos_prev_ent = ent_pos[k_ans]

        out.append({
            "item_id": it["item_id"],
            "layout": it["layout"],
            "is_recent": it["is_recent"],
            "k_stmts": it["k_stmts"],
            "lag": it["lag"],
            "ans_val": it["ans_val"],
            "rec_val": it["rec_val"],
            "stale_vals": it["stale_vals"],
            "all_vals": it["all_vals"],
            "input_ids": ids,
            "t_read": n_tok - 1,
            "pos_prev": pos_prev,
            "pos_rec": pos_rec,
            "pos_stale": pos_stale,
            "pos_stale_last": pos_stale[-1],
            "pos_other_val": pos_other_val,
            "pos_prev_ent": pos_prev_ent,
            "pos_q_ent": q_ep,
            "pos_prev_pre": pos_prev - 1,
        })
    return out, digit_id_list


def compute_entropy_with_and_without_tok0_np(p: np.ndarray) -> tuple[float, float, float]:
    """Exact fp64 reference entropy (nats) with & without token 0, plus p_tok0."""
    p = np.asarray(p, dtype=np.float64)
    p = p / p.sum()
    p0 = float(p[0])
    h_with = float(-np.sum(np.where(p > 1e-15, p * np.log(np.maximum(p, 1e-15)), 0.0)))
    tail = p[1:]
    s_tail = float(tail.sum())
    if s_tail <= 1e-15:
        h_no0 = 0.0
    else:
        q = tail / s_tail
        h_no0 = float(-np.sum(np.where(q > 1e-15, q * np.log(np.maximum(q, 1e-15)), 0.0)))
    return h_with, h_no0, p0


def item_bootstrap_ci(
    vals: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Deterministic percentile item-bootstrap 95% CI."""
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.shape[0])
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = arr[idx].mean(axis=1)
    lo = float(np.quantile(bmeans, 0.025))
    hi = float(np.quantile(bmeans, 0.975))
    return {
        "n": n,
        "mean": round(mean, 6),
        "sd": round(sd, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "ci95_gt_0": bool(lo > 0.0),
        "ci95_lt_0": bool(hi < 0.0),
    }


def batch_bootstrap_ci_matrix(
    mat: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
    chunk: int = 1000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized percentile bootstrap 95% CI across columns.
    mat: [N_items, M_heads] float64 -> (mean[M], lo[M], hi[M])."""
    n, m = mat.shape
    mean = mat.mean(axis=0)
    rng = np.random.default_rng(seed)
    bmeans = np.empty((n_boot, m), dtype=np.float32)
    mat32 = mat.astype(np.float32)
    for s0 in range(0, n_boot, chunk):
        s1 = min(n_boot, s0 + chunk)
        bs = s1 - s0
        idx = rng.integers(0, n, size=(bs, n))
        w = np.zeros((bs, n), dtype=np.float32)
        rows = np.repeat(np.arange(bs), n)
        np.add.at(w, (rows, idx.ravel()), 1.0 / float(n))
        bmeans[s0:s1] = w @ mat32
    lo = np.quantile(bmeans, 0.025, axis=0).astype(np.float64)
    hi = np.quantile(bmeans, 0.975, axis=0).astype(np.float64)
    return mean, lo, hi


def build_matched_reference_seqs(
    t_reads: list[int],
    vault_jsonl: Path,
    wt2_json: Path | None,
    tok: Any,
) -> tuple[list[list[int]], list[int], list[list[int]] | None]:
    """For each lookup item i with read index t_i, pick a distinct vault passage (and disjoint
    WikiText-2 chunk if provided) sliced to exact length t_i + 1 so causal index t_i matches."""
    vault_toks: list[tuple[int, list[int]]] = []
    with vault_jsonl.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if not line.strip():
                continue
            obj = json.loads(line)
            txt = obj.get("text") or obj.get("code") or ""
            ids = tok.encode(txt, add_special_tokens=False)
            vault_toks.append((line_idx, ids))

    used: set[int] = set()
    vault_seqs: list[list[int]] = []
    vault_idxs: list[int] = []
    for t_i in t_reads:
        need = t_i + 1
        picked = None
        for v_idx, ids in vault_toks:
            if v_idx not in used and len(ids) >= need:
                picked = (v_idx, ids[:need])
                used.add(v_idx)
                break
        assert picked is not None, f"Could not find distinct vault passage of length >= {need}"
        vault_idxs.append(picked[0])
        vault_seqs.append(picked[1])

    wt2_seqs: list[list[int]] | None = None
    if wt2_json is not None and wt2_json.exists():
        raw = json.loads(wt2_json.read_text(encoding="utf-8"))
        lines = [s for s in raw if isinstance(s, str) and s.strip()]
        joined = "\n\n".join(lines)
        all_ids = tok.encode(joined, add_special_tokens=False)
        stride = max(t_reads) + 32
        assert len(all_ids) >= stride * len(t_reads), "WikiText-2 too short for disjoint chunks"
        wt2_seqs = [all_ids[i * stride : i * stride + t_i + 1] for i, t_i in enumerate(t_reads)]

    return vault_seqs, vault_idxs, wt2_seqs


def score_model_lookup(
    model: Any,
    tok_items: list[dict[str, Any]],
    digit_id_list: list[int],
    pad_id: int,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    """Run right-padded eager-attention inference extracting exact causal read-point row t_i."""
    import torch

    n = len(tok_items)
    h_with = np.empty((n, N_LAYERS, N_HEADS), dtype=np.float32)
    h_no0 = np.empty((n, N_LAYERS, N_HEADS), dtype=np.float32)
    p_tok0 = np.empty((n, N_LAYERS, N_HEADS), dtype=np.float32)
    p_prev = np.empty((n, N_LAYERS, N_HEADS), dtype=np.float32)
    p_rec = np.empty((n, N_LAYERS, N_HEADS), dtype=np.float32)
    p_stale_last = np.empty((n, N_LAYERS, N_HEADS), dtype=np.float32)
    p_stale_sum = np.empty((n, N_LAYERS, N_HEADS), dtype=np.float32)
    p_other_val_sum = np.empty((n, N_LAYERS, N_HEADS), dtype=np.float32)
    p_prev_ent = np.empty((n, N_LAYERS, N_HEADS), dtype=np.float32)
    p_q_ent = np.empty((n, N_LAYERS, N_HEADS), dtype=np.float32)
    p_prev_pre = np.empty((n, N_LAYERS, N_HEADS), dtype=np.float32)
    p_self = np.empty((n, N_LAYERS, N_HEADS), dtype=np.float32)
    p_prev_no0 = np.empty((n, N_LAYERS, N_HEADS), dtype=np.float32)
    p_rec_no0 = np.empty((n, N_LAYERS, N_HEADS), dtype=np.float32)

    hit_vocab = np.zeros(n, dtype=np.int8)
    hit_digit = np.zeros(n, dtype=np.int8)
    hit_present = np.zeros(n, dtype=np.int8)
    hit_rec_err = np.zeros(n, dtype=np.int8)
    hit_stale_err = np.zeros(n, dtype=np.int8)
    digit_prob_ans = np.zeros(n, dtype=np.float32)
    logit_margin_ans_rec = np.zeros(n, dtype=np.float32)
    vocab_prob_digits_sum = np.zeros(n, dtype=np.float32)

    digit_ids_t = torch.tensor(digit_id_list, dtype=torch.long, device="cuda:0")
    eps = 1e-12

    with torch.inference_mode():
        for s0 in range(0, n, batch_size):
            batch = tok_items[s0 : s0 + batch_size]
            bs = len(batch)
            max_l = max(len(it["input_ids"]) for it in batch)
            inp = torch.full((bs, max_l), pad_id, dtype=torch.long, device="cuda:0")
            att = torch.zeros((bs, max_l), dtype=torch.long, device="cuda:0")
            for bi, it in enumerate(batch):
                L = len(it["input_ids"])
                inp[bi, :L] = torch.tensor(it["input_ids"], dtype=torch.long)
                att[bi, :L] = 1

            out = model(
                input_ids=inp,
                attention_mask=att,
                use_cache=False,
                output_attentions=True,
            )
            logits = out.logits
            attns = out.attentions
            assert len(attns) == N_LAYERS

            for bi, it in enumerate(batch):
                gi = s0 + bi
                ti = it["t_read"]
                lg = logits[bi, ti, :].float()
                top1_id = int(lg.argmax().item())
                ans_v = it["ans_val"]
                rec_v = it["rec_val"]
                hit_vocab[gi] = int(top1_id == digit_id_list[ans_v])

                probs_full = torch.softmax(lg, dim=-1)
                d_probs = probs_full[digit_ids_t]
                vocab_prob_digits_sum[gi] = float(d_probs.sum().item())
                digit_prob_ans[gi] = float(probs_full[digit_id_list[ans_v]].item())
                d_pred = int(lg[digit_ids_t].argmax().item())
                hit_digit[gi] = int(d_pred == ans_v)
                if not it["is_recent"]:
                    hit_rec_err[gi] = int(d_pred == rec_v)
                hit_stale_err[gi] = int(d_pred in it["stale_vals"])

                pres_vals = it["all_vals"]
                pres_lg = [float(lg[digit_id_list[v]].item()) for v in pres_vals]
                p_pred = pres_vals[int(np.argmax(pres_lg))]
                hit_present[gi] = int(p_pred == ans_v)
                logit_margin_ans_rec[gi] = float(lg[digit_id_list[ans_v]].item() - lg[digit_id_list[rec_v]].item())

            for li in range(N_LAYERS):
                al = attns[li]
                for bi, it in enumerate(batch):
                    gi = s0 + bi
                    ti = it["t_read"]
                    row = al[bi, :, ti, : ti + 1].float()
                    rsum = row.sum(dim=-1, keepdim=True)
                    if li == 0 and gi == 0:
                        assert float((rsum - 1.0).abs().max().item()) < 5e-3, f"Bad attn sum: {rsum.min()}..{rsum.max()}"
                    row = row / rsum.clamp_min(eps)
                    hw = -(row * torch.log(row.clamp_min(eps))).sum(dim=-1)
                    p0 = row[:, 0]
                    tail = row[:, 1:]
                    tsum = tail.sum(dim=-1, keepdim=True).clamp_min(eps)
                    q = tail / tsum
                    hn = -(q * torch.log(q.clamp_min(eps))).sum(dim=-1)

                    pp = it["pos_prev"]
                    pr = it["pos_rec"]
                    ps_last = it["pos_stale_last"]

                    h_with[gi, li] = hw.cpu().numpy()
                    h_no0[gi, li] = hn.cpu().numpy()
                    p_tok0[gi, li] = p0.cpu().numpy()
                    p_prev[gi, li] = row[:, pp].cpu().numpy()
                    p_rec[gi, li] = row[:, pr].cpu().numpy()
                    p_stale_last[gi, li] = row[:, ps_last].cpu().numpy()
                    p_stale_sum[gi, li] = row[:, it["pos_stale"]].sum(dim=-1).cpu().numpy()
                    if it["pos_other_val"]:
                        p_other_val_sum[gi, li] = row[:, it["pos_other_val"]].sum(dim=-1).cpu().numpy()
                    else:
                        p_other_val_sum[gi, li] = 0.0
                    p_prev_ent[gi, li] = row[:, it["pos_prev_ent"]].cpu().numpy()
                    p_q_ent[gi, li] = row[:, it["pos_q_ent"]].cpu().numpy()
                    p_prev_pre[gi, li] = row[:, it["pos_prev_pre"]].cpu().numpy()
                    p_self[gi, li] = row[:, ti].cpu().numpy()
                    p_prev_no0[gi, li] = q[:, pp - 1].cpu().numpy()
                    p_rec_no0[gi, li] = q[:, pr - 1].cpu().numpy()

            del out, logits, attns

    return {
        "h_with": h_with,
        "h_no0": h_no0,
        "p_tok0": p_tok0,
        "p_prev": p_prev,
        "p_rec": p_rec,
        "p_stale_last": p_stale_last,
        "p_stale_sum": p_stale_sum,
        "p_other_val_sum": p_other_val_sum,
        "p_prev_ent": p_prev_ent,
        "p_q_ent": p_q_ent,
        "p_prev_pre": p_prev_pre,
        "p_self": p_self,
        "p_prev_no0": p_prev_no0,
        "p_rec_no0": p_rec_no0,
        "hit_vocab": hit_vocab,
        "hit_digit": hit_digit,
        "hit_present": hit_present,
        "hit_rec_err": hit_rec_err,
        "hit_stale_err": hit_stale_err,
        "digit_prob_ans": digit_prob_ans,
        "logit_margin_ans_rec": logit_margin_ans_rec,
        "vocab_prob_digits_sum": vocab_prob_digits_sum,
    }


def score_model_ref_entropy(
    model: Any,
    ref_seqs: list[list[int]],
    pad_id: int,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    """Compute exact read-point attention entropy at the final token t_i = len(seq)-1 of each matched reference seq."""
    import torch

    n = len(ref_seqs)
    h_with = np.empty((n, N_LAYERS, N_HEADS), dtype=np.float32)
    h_no0 = np.empty((n, N_LAYERS, N_HEADS), dtype=np.float32)
    p_tok0 = np.empty((n, N_LAYERS, N_HEADS), dtype=np.float32)
    eps = 1e-12

    with torch.inference_mode():
        for s0 in range(0, n, batch_size):
            batch = ref_seqs[s0 : s0 + batch_size]
            bs = len(batch)
            max_l = max(len(seq) for seq in batch)
            inp = torch.full((bs, max_l), pad_id, dtype=torch.long, device="cuda:0")
            att = torch.zeros((bs, max_l), dtype=torch.long, device="cuda:0")
            for bi, seq in enumerate(batch):
                L = len(seq)
                inp[bi, :L] = torch.tensor(seq, dtype=torch.long)
                att[bi, :L] = 1

            out = model(
                input_ids=inp,
                attention_mask=att,
                use_cache=False,
                output_attentions=True,
            )
            attns = out.attentions
            for li in range(N_LAYERS):
                al = attns[li]
                for bi, seq in enumerate(batch):
                    gi = s0 + bi
                    ti = len(seq) - 1
                    row = al[bi, :, ti, : ti + 1].float()
                    row = row / row.sum(dim=-1, keepdim=True).clamp_min(eps)
                    hw = -(row * torch.log(row.clamp_min(eps))).sum(dim=-1)
                    p0 = row[:, 0]
                    tail = row[:, 1:]
                    q = tail / tail.sum(dim=-1, keepdim=True).clamp_min(eps)
                    hn = -(q * torch.log(q.clamp_min(eps))).sum(dim=-1)
                    h_with[gi, li] = hw.cpu().numpy()
                    h_no0[gi, li] = hn.cpu().numpy()
                    p_tok0[gi, li] = p0.cpu().numpy()
            del out, attns

    return {"h_with": h_with, "h_no0": h_no0, "p_tok0": p_tok0}


def summarize_accuracy(res: dict[str, np.ndarray], tok_items: list[dict[str, Any]]) -> dict[str, Any]:
    is_rec = np.array([it["is_recent"] for it in tok_items], dtype=bool)
    is_nr = ~is_rec
    lags = np.array([it["lag"] for it in tok_items], dtype=np.int32)
    layouts = np.array([it["layout"] for it in tok_items])

    def pack(mask: np.ndarray, tag_seed: int) -> dict[str, Any]:
        return {
            "n": int(mask.sum()),
            "vocab_top1": item_bootstrap_ci(res["hit_vocab"][mask].astype(np.float64), seed=BOOT_SEED + tag_seed),
            "digit_10way": item_bootstrap_ci(res["hit_digit"][mask].astype(np.float64), seed=BOOT_SEED + tag_seed + 1),
            "present_kway": item_bootstrap_ci(res["hit_present"][mask].astype(np.float64), seed=BOOT_SEED + tag_seed + 2),
            "mean_digit_prob_mass": round(float(res["vocab_prob_digits_sum"][mask].mean()), 5),
            "mean_ans_prob": round(float(res["digit_prob_ans"][mask].mean()), 5),
        }

    by_layout = {}
    for idx, ly in enumerate(LAYOUTS):
        ml = layouts == ly
        by_layout[ly] = {
            "all": pack(ml, 100 + idx * 10),
            "not_recent": pack(ml & is_nr, 200 + idx * 10),
            "most_recent": pack(ml & is_rec, 300 + idx * 10),
        }

    by_lag = {}
    for lg in sorted(set(lags.tolist())):
        ml = lags == lg
        by_lag[f"lag_{lg}"] = pack(ml, 400 + lg * 10)

    nr_rec_err = float(res["hit_rec_err"][is_nr].mean())
    nr_stale_err = float(res["hit_stale_err"][is_nr].mean())
    mr_stale_err = float(res["hit_stale_err"][is_rec].mean())
    nr_margin = item_bootstrap_ci(res["logit_margin_ans_rec"][is_nr].astype(np.float64), seed=BOOT_SEED + 999)
    return {
        "all": pack(np.ones(len(tok_items), dtype=bool), 1),
        "not_recent": pack(is_nr, 10),
        "most_recent": pack(is_rec, 20),
        "not_recent_recency_error_rate_digit10": round(nr_rec_err, 5),
        "not_recent_stale_error_rate_digit10": round(nr_stale_err, 5),
        "most_recent_stale_error_rate_digit10": round(mr_stale_err, 5),
        "not_recent_logit_margin_ans_minus_rec": nr_margin,
        "by_layout": by_layout,
        "by_lag": by_lag,
    }


def mode_self_test() -> None:
    print("=== Running Cold Heads --mode self_test (CPU only) ===", flush=True)
    d1 = generate_lookup_dataset(seed=DATASET_SEED, n_per_cell=N_PER_CELL)
    d2 = generate_lookup_dataset(seed=DATASET_SEED, n_per_cell=N_PER_CELL)
    assert len(d1) == 4 * 2 * N_PER_CELL == 320
    assert d1 == d2, "Generator not deterministic!"
    assert sum(not x["is_recent"] for x in d1) == 160
    assert sum(x["is_recent"] for x in d1) == 160
    for ly in LAYOUTS:
        assert sum(x["layout"] == ly and not x["is_recent"] for x in d1) == N_PER_CELL
        assert sum(x["layout"] == ly and x["is_recent"] for x in d1) == N_PER_CELL
    for it in d1:
        ents = [e for e, _ in it["stmts"]]
        vals = [v for _, v in it["stmts"]]
        assert len(set(vals)) == len(vals) == it["k_stmts"]
        assert all(1 <= v <= 9 for v in vals)
        assert len(set(ents)) == 3
        assert sum(e == it["query_ent"] for e in ents) >= 2
        assert len(it["stale_vals"]) >= 1 and it["ans_val"] not in it["stale_vals"]
        assert all(ents[t] != ents[t - 1] for t in range(1, len(ents)))
        if it["is_recent"]:
            assert ents[-1] == it["query_ent"] and it["ans_val"] == it["rec_val"] and it["lag"] == 0
        else:
            assert ents[-1] != it["query_ent"] and it["ans_val"] != it["rec_val"] and it["lag"] >= 1
            assert ents[it["k_ans"]] == it["query_ent"]
            assert it["query_ent"] not in ents[it["k_ans"] + 1 :]
        assert it["prompt"].endswith(" ")

    L = 50
    u = np.ones(L) / L
    hw, hn, p0 = compute_entropy_with_and_without_tok0_np(u)
    assert abs(hw - math.log(L)) < 1e-12 and abs(hn - math.log(L - 1)) < 1e-12 and abs(p0 - 1.0 / L) < 1e-12
    delta = np.zeros(L)
    delta[7] = 1.0
    hw, hn, p0 = compute_entropy_with_and_without_tok0_np(delta)
    assert abs(hw) < 1e-12 and abs(hn) < 1e-12 and abs(p0) < 1e-12
    sink_u = np.full(L, 0.1 / (L - 1))
    sink_u[0] = 0.9
    hw, hn, p0 = compute_entropy_with_and_without_tok0_np(sink_u)
    assert abs(hn - math.log(L - 1)) < 1e-12 and abs(p0 - 0.9) < 1e-12 and hw < 1.0

    rng = np.random.default_rng(7)
    x = rng.normal(loc=0.3, scale=0.5, size=(160, 4))
    m, lo, hi = batch_bootstrap_ci_matrix(x, n_boot=4000, seed=123)
    for j in range(4):
        assert lo[j] < m[j] < hi[j]
        sc = item_bootstrap_ci(x[:, j], n_boot=4000, seed=123)
        assert abs(sc["mean"] - m[j]) < 1e-6 and abs(sc["ci95"][0] - lo[j]) < 0.02

    digest = hashlib.sha256(json.dumps([x["prompt"] for x in d1]).encode("utf-8")).hexdigest()[:16]
    print(f"  [PASS] 320 synthetic items (160 not_recent, 160 most_recent, 4 layouts, digest={digest}), entropy identities & bootstrap verified", flush=True)
    print("SELF_TEST_ALL_PASSED_OK", flush=True)


def head_record_step0(
    li: int,
    hi: int,
    s0_lk: dict[str, np.ndarray],
    s0_v: dict[str, np.ndarray],
    s0_w: dict[str, np.ndarray] | None,
    tok_items: list[dict[str, Any]],
    ci_pack: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    fid = li * N_HEADS + hi
    is_nr = np.array([not it["is_recent"] for it in tok_items], dtype=bool)
    is_mr = ~is_nr
    layouts = np.array([it["layout"] for it in tok_items])

    def _ci(key: str) -> dict[str, Any]:
        m, lo, hi_v = ci_pack[key]
        return {"mean": round(float(m[fid]), 5), "ci95": [round(float(lo[fid]), 5), round(float(hi_v[fid]), 5)]}

    dh_no0_nr = (s0_lk["h_no0"][:, li, hi] - s0_v["h_no0"][:, li, hi])[is_nr]
    pp_nr = s0_lk["p_prev"][:, li, hi][is_nr]

    ly_stats = {}
    for ly in LAYOUTS:
        ml = is_nr & (layouts == ly)
        ly_stats[ly] = {
            "dH_no0_vault": round(float((s0_lk["h_no0"][ml, li, hi] - s0_v["h_no0"][ml, li, hi]).mean()), 4),
            "p_prev": round(float(s0_lk["p_prev"][ml, li, hi].mean()), 4),
            "p_rec": round(float(s0_lk["p_rec"][ml, li, hi].mean()), 4),
        }

    corr_nr = is_nr & (s0_lk["hit_digit"] == 1)
    wrong_nr = is_nr & (s0_lk["hit_digit"] == 0)

    rec: dict[str, Any] = {
        "head": f"L{li}H{hi}",
        "layer": int(li),
        "head_idx": int(hi),
        "kv_head": int(hi // 2),
        "gqa_sibling": f"L{li}H{hi ^ 1}",
        "is_synced_layer": bool(li in SYNCED_LAYERS),
        "selector_score": round(float(max(0.0, -dh_no0_nr.mean()) * pp_nr.mean()), 5),
        "not_recent": {
            "H_no0_read": _ci("h_no0_read_nr"),
            "H_no0_vault": _ci("h_no0_vault_nr"),
            "dH_no0_vs_vault": _ci("dh_no0_vault_nr"),
            "H_with0_read": _ci("h_with_read_nr"),
            "H_with0_vault": _ci("h_with_vault_nr"),
            "dH_with0_vs_vault": _ci("dh_with_vault_nr"),
            "p_tok0_read": round(float(s0_lk["p_tok0"][is_nr, li, hi].mean()), 5),
            "p_tok0_vault": round(float(s0_v["p_tok0"][is_nr, li, hi].mean()), 5),
            "p_prev": _ci("p_prev_nr"),
            "p_rec": _ci("p_rec_nr"),
            "p_prev_minus_p_rec": _ci("margin_prev_rec_nr"),
            "p_prev_no0": round(float(s0_lk["p_prev_no0"][is_nr, li, hi].mean()), 5),
            "p_rec_no0": round(float(s0_lk["p_rec_no0"][is_nr, li, hi].mean()), 5),
            "p_stale_last": round(float(s0_lk["p_stale_last"][is_nr, li, hi].mean()), 5),
            "p_stale_sum": round(float(s0_lk["p_stale_sum"][is_nr, li, hi].mean()), 5),
            "p_prev_minus_p_stale_last": _ci("margin_prev_stale_nr"),
            "p_other_val_sum": round(float(s0_lk["p_other_val_sum"][is_nr, li, hi].mean()), 5),
            "p_prev_ent": round(float(s0_lk["p_prev_ent"][is_nr, li, hi].mean()), 5),
            "p_q_ent": round(float(s0_lk["p_q_ent"][is_nr, li, hi].mean()), 5),
            "p_prev_pre": round(float(s0_lk["p_prev_pre"][is_nr, li, hi].mean()), 5),
            "p_self": round(float(s0_lk["p_self"][is_nr, li, hi].mean()), 5),
            "p_prev_when_correct": round(float(s0_lk["p_prev"][corr_nr, li, hi].mean()), 5) if corr_nr.any() else None,
            "p_prev_when_wrong": round(float(s0_lk["p_prev"][wrong_nr, li, hi].mean()), 5) if wrong_nr.any() else None,
            "dH_no0_when_correct": round(float((s0_lk["h_no0"][corr_nr, li, hi] - s0_v["h_no0"][corr_nr, li, hi]).mean()), 5) if corr_nr.any() else None,
            "dH_no0_when_wrong": round(float((s0_lk["h_no0"][wrong_nr, li, hi] - s0_v["h_no0"][wrong_nr, li, hi]).mean()), 5) if wrong_nr.any() else None,
            "by_layout": ly_stats,
            "min_layout_p_prev": round(min(v["p_prev"] for v in ly_stats.values()), 4),
            "max_layout_dH_no0": round(max(v["dH_no0_vault"] for v in ly_stats.values()), 4),
        },
        "most_recent": {
            "dH_no0_vs_vault": round(float((s0_lk["h_no0"][is_mr, li, hi] - s0_v["h_no0"][is_mr, li, hi]).mean()), 5),
            "dH_with0_vs_vault": round(float((s0_lk["h_with"][is_mr, li, hi] - s0_v["h_with"][is_mr, li, hi]).mean()), 5),
            "p_prev_eq_rec": round(float(s0_lk["p_prev"][is_mr, li, hi].mean()), 5),
            "p_stale_last": round(float(s0_lk["p_stale_last"][is_mr, li, hi].mean()), 5),
        },
        "all_320": {
            "dH_no0_vs_vault": _ci("dh_no0_vault_all"),
            "dH_with0_vs_vault": _ci("dh_with_vault_all"),
            "p_prev": round(float(s0_lk["p_prev"][:, li, hi].mean()), 5),
            "p_rec": round(float(s0_lk["p_rec"][:, li, hi].mean()), 5),
        },
    }
    if s0_w is not None:
        rec["not_recent"]["H_no0_wt2"] = round(float(s0_w["h_no0"][is_nr, li, hi].mean()), 5)
        rec["not_recent"]["dH_no0_vs_wt2"] = _ci("dh_no0_wt2_nr")
        rec["not_recent"]["dH_with0_vs_wt2"] = round(float((s0_lk["h_with"][is_nr, li, hi] - s0_w["h_with"][is_nr, li, hi]).mean()), 5)
    return rec


def mode_run(args: argparse.Namespace) -> None:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32

    script_sha = sha256_file(Path(__file__).resolve())
    gpu_name = torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats()

    print(
        f"=== COLD HEADS IN QWEN | script_sha={script_sha[:12]} | gpu={gpu_name} "
        f"| torch={torch.__version__} | transformers={transformers.__version__} ===",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=args.local_files_only)
    pad_id = tok.eos_token_id if tok.pad_token_id is None else tok.pad_token_id
    assert pad_id is not None

    raw_items = generate_lookup_dataset(seed=DATASET_SEED, n_per_cell=args.n_per_cell)
    prompt_digest = hashlib.sha256(json.dumps([x["prompt"] for x in raw_items]).encode("utf-8")).hexdigest()
    tok_items, digit_id_list = tokenize_and_locate(raw_items, tok)
    t_reads = [it["t_read"] for it in tok_items]
    is_nr = np.array([not it["is_recent"] for it in tok_items], dtype=bool)
    is_mr = ~is_nr
    print(
        f"  [DATA] N={len(tok_items)} (not_recent={int(is_nr.sum())}, most_recent={int(is_mr.sum())}) "
        f"| t_read min={min(t_reads)} med={int(np.median(t_reads))} max={max(t_reads)} | digest={prompt_digest[:16]}",
        flush=True,
    )

    wt2_path = Path(args.wikitext2_json) if args.wikitext2_json else None
    vault_seqs, vault_idxs, wt2_seqs = build_matched_reference_seqs(t_reads, Path(args.vault_jsonl), wt2_path, tok)
    assert all(len(s) == t + 1 for s, t in zip(vault_seqs, t_reads))
    if wt2_seqs is not None:
        assert all(len(s) == t + 1 for s, t in zip(wt2_seqs, t_reads))
    ref_msg = f"  [REF] Matched {len(vault_seqs)} distinct vault passages"
    if wt2_seqs is not None:
        ref_msg += f" & {len(wt2_seqs)} disjoint WT2 chunks"
    print(ref_msg, flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        local_files_only=args.local_files_only,
    ).to("cuda:0")
    model.eval()
    assert model.config.num_hidden_layers == N_LAYERS
    assert model.config.num_attention_heads == N_HEADS
    assert model.config.num_key_value_heads == N_KV_HEADS

    # Verify right-padding causal mask invariance (L0 exact) & bf16 GEMM batching tolerance (L15 mean)
    with torch.inference_mode():
        sample_idxs = [0, 81, 162]
        unpad_l0, unpad_l15 = [], []
        for si in sample_idxs:
            ids_t = torch.tensor([tok_items[si]["input_ids"]], dtype=torch.long, device="cuda:0")
            o1 = model(input_ids=ids_t, use_cache=False, output_attentions=True)
            unpad_l0.append(o1.attentions[0][0, :, -1, :].float().cpu())
            unpad_l15.append(o1.attentions[15][0, :, -1, :].float().cpu())
            del o1
        # Exact bs=1 causal right-padding check at L0 (no batch GEMM tiling change)
        s_len = len(tok_items[sample_idxs[0]]["input_ids"])
        inp_1p = torch.full((1, s_len + 16), pad_id, dtype=torch.long, device="cuda:0")
        att_1p = torch.zeros((1, s_len + 16), dtype=torch.long, device="cuda:0")
        inp_1p[0, :s_len] = torch.tensor(tok_items[sample_idxs[0]]["input_ids"], dtype=torch.long)
        att_1p[0, :s_len] = 1
        o1p = model(input_ids=inp_1p, attention_mask=att_1p, use_cache=False, output_attentions=True)
        l0_bs1_pad_diff = float((o1p.attentions[0][0, :, s_len - 1, :s_len].float().cpu() - unpad_l0[0]).abs().max().item())
        del o1p
        max_l = max(len(tok_items[si]["input_ids"]) for si in sample_idxs)
        inp_p = torch.full((3, max_l), pad_id, dtype=torch.long, device="cuda:0")
        att_p = torch.zeros((3, max_l), dtype=torch.long, device="cuda:0")
        for bi, si in enumerate(sample_idxs):
            L = len(tok_items[si]["input_ids"])
            inp_p[bi, :L] = torch.tensor(tok_items[si]["input_ids"], dtype=torch.long)
            att_p[bi, :L] = 1
        op = model(input_ids=inp_p, attention_mask=att_p, use_cache=False, output_attentions=True)
        max_pad_diff = 0.0
        mean_pad_diffs = []
        for bi, si in enumerate(sample_idxs):
            ti = tok_items[si]["t_read"]
            pr = op.attentions[15][bi, :, ti, : ti + 1].float().cpu()
            d_abs = (pr - unpad_l15[bi]).abs()
            max_pad_diff = max(max_pad_diff, float(d_abs.max().item()))
            mean_pad_diffs.append(float(d_abs.mean().item()))
        mean_pad_diff = float(np.mean(mean_pad_diffs))
        del op
    print(f"  [PARITY] L0 bs1 pad_max={l0_bs1_pad_diff:.3e} | L15 bs3 vs bs1 mean_abs={mean_pad_diff:.3e} max={max_pad_diff:.3e}", flush=True)
    assert l0_bs1_pad_diff < 1e-2 and mean_pad_diff < 5e-3, f"Padding parity failed: l0={l0_bs1_pad_diff} mean15={mean_pad_diff}"

    base_rev = "unknown"
    hub_ref = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3-0.6B-Base" / "refs" / "main"
    if hub_ref.exists():
        base_rev = hub_ref.read_text(encoding="utf-8").strip()

    # Step 2: Score untouched step0 Qwen3-0.6B-Base
    ts = time.time()
    s0_lk = score_model_lookup(model, tok_items, digit_id_list, pad_id, batch_size=args.batch_size)
    s0_v = score_model_ref_entropy(model, vault_seqs, pad_id, batch_size=args.batch_size)
    s0_w = score_model_ref_entropy(model, wt2_seqs, pad_id, batch_size=args.batch_size) if wt2_seqs else None
    s0_acc = summarize_accuracy(s0_lk, tok_items)
    print(
        f"  [STEP0] {time.time()-ts:.1f}s | vocab_acc all={s0_acc['all']['vocab_top1']['mean']:.4f} "
        f"nr={s0_acc['not_recent']['vocab_top1']['mean']:.4f} mr={s0_acc['most_recent']['vocab_top1']['mean']:.4f} | "
        f"digit10 nr={s0_acc['not_recent']['digit_10way']['mean']:.4f} "
        f"rec_err={s0_acc['not_recent_recency_error_rate_digit10']:.4f} stale_err={s0_acc['not_recent_stale_error_rate_digit10']:.4f}",
        flush=True,
    )

    M = N_LAYERS * N_HEADS
    def flat_nr(a: np.ndarray) -> np.ndarray:
        return a[is_nr].reshape(int(is_nr.sum()), M).astype(np.float64)
    def flat_all(a: np.ndarray) -> np.ndarray:
        return a.reshape(len(tok_items), M).astype(np.float64)

    ci_pack = {
        "h_no0_read_nr": batch_bootstrap_ci_matrix(flat_nr(s0_lk["h_no0"]), N_BOOT, BOOT_SEED + 1),
        "h_no0_vault_nr": batch_bootstrap_ci_matrix(flat_nr(s0_v["h_no0"]), N_BOOT, BOOT_SEED + 2),
        "dh_no0_vault_nr": batch_bootstrap_ci_matrix(flat_nr(s0_lk["h_no0"] - s0_v["h_no0"]), N_BOOT, BOOT_SEED + 3),
        "h_with_read_nr": batch_bootstrap_ci_matrix(flat_nr(s0_lk["h_with"]), N_BOOT, BOOT_SEED + 4),
        "h_with_vault_nr": batch_bootstrap_ci_matrix(flat_nr(s0_v["h_with"]), N_BOOT, BOOT_SEED + 5),
        "dh_with_vault_nr": batch_bootstrap_ci_matrix(flat_nr(s0_lk["h_with"] - s0_v["h_with"]), N_BOOT, BOOT_SEED + 6),
        "p_prev_nr": batch_bootstrap_ci_matrix(flat_nr(s0_lk["p_prev"]), N_BOOT, BOOT_SEED + 7),
        "p_rec_nr": batch_bootstrap_ci_matrix(flat_nr(s0_lk["p_rec"]), N_BOOT, BOOT_SEED + 8),
        "margin_prev_rec_nr": batch_bootstrap_ci_matrix(flat_nr(s0_lk["p_prev"] - s0_lk["p_rec"]), N_BOOT, BOOT_SEED + 9),
        "margin_prev_stale_nr": batch_bootstrap_ci_matrix(flat_nr(s0_lk["p_prev"] - s0_lk["p_stale_last"]), N_BOOT, BOOT_SEED + 10),
        "dh_no0_vault_all": batch_bootstrap_ci_matrix(flat_all(s0_lk["h_no0"] - s0_v["h_no0"]), N_BOOT, BOOT_SEED + 11),
        "dh_with_vault_all": batch_bootstrap_ci_matrix(flat_all(s0_lk["h_with"] - s0_v["h_with"]), N_BOOT, BOOT_SEED + 12),
    }
    if s0_w is not None:
        ci_pack["dh_no0_wt2_nr"] = batch_bootstrap_ci_matrix(flat_nr(s0_lk["h_no0"] - s0_w["h_no0"]), N_BOOT, BOOT_SEED + 13)

    selector_ids: list[tuple[int, int]] = []
    strong_selector_ids: list[tuple[int, int]] = []
    all_head_summary_rows: list[dict[str, Any]] = []
    for li in range(N_LAYERS):
        for hi in range(N_HEADS):
            fid = li * N_HEADS + hi
            dh_m, dh_lo, dh_hi = ci_pack["dh_no0_vault_nr"][0][fid], ci_pack["dh_no0_vault_nr"][1][fid], ci_pack["dh_no0_vault_nr"][2][fid]
            pp_m, pp_lo, pp_hi = ci_pack["p_prev_nr"][0][fid], ci_pack["p_prev_nr"][1][fid], ci_pack["p_prev_nr"][2][fid]
            pr_m = ci_pack["p_rec_nr"][0][fid]
            mg_m, mg_lo, mg_hi = ci_pack["margin_prev_rec_nr"][0][fid], ci_pack["margin_prev_rec_nr"][1][fid], ci_pack["margin_prev_rec_nr"][2][fid]
            dw_m = ci_pack["dh_with_vault_nr"][0][fid]
            is_sel = bool((dh_hi < 0.0) and (pp_lo >= THRESH_P_PREV_CI_LO) and (mg_lo > 0.0))
            is_strong = bool(is_sel and (pp_lo >= THRESH_P_PREV_STRONG) and (dh_m <= THRESH_DH_STRONG))
            if is_sel:
                selector_ids.append((li, hi))
            if is_strong:
                strong_selector_ids.append((li, hi))
            all_head_summary_rows.append({
                "head": f"L{li}H{hi}",
                "L": li,
                "H": hi,
                "kv": hi // 2,
                "H_no0_r": round(float(ci_pack["h_no0_read_nr"][0][fid]), 4),
                "H_no0_v": round(float(ci_pack["h_no0_vault_nr"][0][fid]), 4),
                "dH_no0_nr": round(float(dh_m), 4),
                "dH_no0_nr_ci": [round(float(dh_lo), 4), round(float(dh_hi), 4)],
                "H_w0_r": round(float(ci_pack["h_with_read_nr"][0][fid]), 4),
                "H_w0_v": round(float(ci_pack["h_with_vault_nr"][0][fid]), 4),
                "dH_w0_nr": round(float(dw_m), 4),
                "p_tok0_r": round(float(s0_lk["p_tok0"][is_nr, li, hi].mean()), 4),
                "p_prev_nr": round(float(pp_m), 4),
                "p_prev_nr_ci": [round(float(pp_lo), 4), round(float(pp_hi), 4)],
                "p_rec_nr": round(float(pr_m), 4),
                "margin_nr": round(float(mg_m), 4),
                "margin_nr_ci": [round(float(mg_lo), 4), round(float(mg_hi), 4)],
                "p_stale_nr": round(float(s0_lk["p_stale_last"][is_nr, li, hi].mean()), 4),
                "p_prev_ent_nr": round(float(s0_lk["p_prev_ent"][is_nr, li, hi].mean()), 4),
                "p_prev_pre_nr": round(float(s0_lk["p_prev_pre"][is_nr, li, hi].mean()), 4),
                "sel_score": round(float(max(0.0, -dh_m) * pp_m), 5),
                "selector_like": is_sel,
                "strong_selector": is_strong,
            })

    selector_recs = sorted(
        [head_record_step0(li, hi, s0_lk, s0_v, s0_w, tok_items, ci_pack) for (li, hi) in selector_ids],
        key=lambda r: r["selector_score"],
        reverse=True,
    )
    top15_by_score = sorted(all_head_summary_rows, key=lambda r: r["sel_score"], reverse=True)[:15]
    top15_coldest_no0 = sorted(all_head_summary_rows, key=lambda r: r["dH_no0_nr"])[:15]
    top15_coldest_w0 = sorted(all_head_summary_rows, key=lambda r: r["dH_w0_nr"])[:15]
    top15_highest_p_prev = sorted(all_head_summary_rows, key=lambda r: r["p_prev_nr"], reverse=True)[:15]
    top15_highest_p_rec = sorted(all_head_summary_rows, key=lambda r: r["p_rec_nr"], reverse=True)[:15]
    top15_highest_p_ent = sorted(all_head_summary_rows, key=lambda r: r["p_prev_ent_nr"], reverse=True)[:15]

    cool_vec = -ci_pack["dh_no0_vault_nr"][0]
    pp_vec = ci_pack["p_prev_nr"][0]
    pr_vec = ci_pack["p_rec_nr"][0]
    pearson_cool_pp = float(np.corrcoef(cool_vec, pp_vec)[0, 1])
    pearson_cool_pr = float(np.corrcoef(cool_vec, pr_vec)[0, 1])

    def spearman(a: np.ndarray, b: np.ndarray) -> float:
        ra = np.argsort(np.argsort(a)).astype(np.float64)
        rb = np.argsort(np.argsort(b)).astype(np.float64)
        return float(np.corrcoef(ra, rb)[0, 1])

    top5_names = [r["head"] for r in top15_by_score[:5]]
    print(
        f"  [STEP0 HEADS] selector_like={len(selector_ids)}/448 (strong={len(strong_selector_ids)}) | "
        f"r(-dH_no0, p_prev_nr)={pearson_cool_pp:+.4f} (rho={spearman(cool_vec, pp_vec):+.4f}) | top5={top5_names}",
        flush=True,
    )
    for r in selector_recs[:12]:
        nr = r["not_recent"]
        print(
            f"    {r['head']:6s} (kv={r['kv_head']}, sib={r['gqa_sibling']}) | score={r['selector_score']:.4f} | "
            f"dH_no0={nr['dH_no0_vs_vault']['mean']:+.3f} {nr['dH_no0_vs_vault']['ci95']} | "
            f"p_prev={nr['p_prev']['mean']:.3f} {nr['p_prev']['ci95']} | p_rec={nr['p_rec']['mean']:.3f} | "
            f"p_stale={nr['p_stale_last']:.3f} | p_tok0={nr['p_tok0_read']:.3f}",
            flush=True,
        )

    tracked_pairs: list[tuple[int, int]] = [(r["layer"], r["head_idx"]) for r in selector_recs]
    for r in top15_by_score:
        pair = (r["L"], r["H"])
        if pair not in tracked_pairs and len(tracked_pairs) < max(12, len(selector_recs)):
            tracked_pairs.append(pair)
    gqa_kv_groups = sorted({(li, hi // 2) for (li, hi) in selector_ids})
    gqa_expanded_heads = [f"L{li}H{2 * kv + o}" for (li, kv) in gqa_kv_groups for o in (0, 1)]

    # Step 4: Score saved checkpoints
    ckpt_dir = Path(args.ckpt_dir)
    primary_specs = [
        ("a_kl_distill", 101), ("a_kl_distill", 102), ("a_kl_distill", 103),
        ("b_prime_distill", 101), ("b_prime_distill", 102), ("b_prime_distill", 103),
    ]
    ref_specs = [
        ("a_kl", 101), ("a_kl", 102), ("a_kl", 103),
        ("b_prime_lam01", 101), ("b_prime_lam01", 102), ("b_prime_lam01", 103),
        ("a", 101), ("b_prime", 101),
    ] if args.include_decoupling_refs else []

    raw_ckpt_cache: dict[tuple[str, int], dict[str, Any]] = {}
    per_ckpt_reports: dict[str, Any] = {}

    sel_mask = np.zeros((N_LAYERS, N_HEADS), dtype=bool)
    for li, hi in selector_ids:
        sel_mask[li, hi] = True
    sync_mask = np.zeros((N_LAYERS, N_HEADS), dtype=bool)
    for li in SYNCED_LAYERS:
        sync_mask[li, :] = True

    for arm, sd in primary_specs + ref_specs:
        cp = ckpt_dir / f"live_sync_{arm}_s{sd}_bf16_state_dict.pt"
        if not cp.exists():
            if (arm, sd) in primary_specs:
                raise FileNotFoundError(f"Missing required primary checkpoint: {cp.name}")
            print(f"  [SKIP_REF] {cp.name} not found", flush=True)
            continue
        ts = time.time()
        state = torch.load(cp, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
        model.eval()

        lk = score_model_lookup(model, tok_items, digit_id_list, pad_id, batch_size=args.batch_size)
        vf = score_model_ref_entropy(model, vault_seqs, pad_id, batch_size=args.batch_size)
        wf = score_model_ref_entropy(model, wt2_seqs, pad_id, batch_size=args.batch_size) if wt2_seqs else None
        acc = summarize_accuracy(lk, tok_items)

        dh_no0_nr = lk["h_no0"][is_nr] - vf["h_no0"][is_nr]
        dh_w0_nr = lk["h_with"][is_nr] - vf["h_with"][is_nr]
        raw_ckpt_cache[(arm, sd)] = {
            "h_no0_read_nr": lk["h_no0"][is_nr],
            "h_no0_vault_nr": vf["h_no0"][is_nr],
            "dh_no0_nr": dh_no0_nr,
            "h_w0_read_nr": lk["h_with"][is_nr],
            "dh_w0_nr": dh_w0_nr,
            "p_tok0_nr": lk["p_tok0"][is_nr],
            "p_prev_nr": lk["p_prev"][is_nr],
            "p_rec_nr": lk["p_rec"][is_nr],
            "p_stale_nr": lk["p_stale_last"][is_nr],
            "hit_vocab": lk["hit_vocab"],
            "hit_digit": lk["hit_digit"],
            "hit_present": lk["hit_present"],
            "h_no0_wt2_nr": wf["h_no0"][is_nr] if wf is not None else None,
        }

        sel_summary = {
            "n_heads": len(selector_ids),
            "H_no0_read": round(float(lk["h_no0"][is_nr][:, sel_mask].mean()), 5) if selector_ids else None,
            "H_no0_vault": round(float(vf["h_no0"][is_nr][:, sel_mask].mean()), 5) if selector_ids else None,
            "dH_no0_vs_vault": round(float(dh_no0_nr[:, sel_mask].mean()), 5) if selector_ids else None,
            "dH_with0_vs_vault": round(float(dh_w0_nr[:, sel_mask].mean()), 5) if selector_ids else None,
            "p_tok0_read": round(float(lk["p_tok0"][is_nr][:, sel_mask].mean()), 5) if selector_ids else None,
            "p_prev": round(float(lk["p_prev"][is_nr][:, sel_mask].mean()), 5) if selector_ids else None,
            "p_rec": round(float(lk["p_rec"][is_nr][:, sel_mask].mean()), 5) if selector_ids else None,
            "p_prev_minus_p_rec": round(float((lk["p_prev"][is_nr][:, sel_mask] - lk["p_rec"][is_nr][:, sel_mask]).mean()), 5) if selector_ids else None,
            "p_stale_last": round(float(lk["p_stale_last"][is_nr][:, sel_mask].mean()), 5) if selector_ids else None,
        }
        ck_key = f"{arm}_s{sd}"
        per_ckpt_reports[ck_key] = {
            "arm": arm,
            "seed": sd,
            "is_primary": bool((arm, sd) in primary_specs),
            "ckpt_filename": cp.name,
            "elapsed_sec": round(time.time() - ts, 2),
            "accuracy": acc,
            "mean_over_all_448_heads_nr": {
                "H_no0_read": round(float(lk["h_no0"][is_nr].mean()), 5),
                "H_no0_vault": round(float(vf["h_no0"][is_nr].mean()), 5),
                "dH_no0_vs_vault": round(float(dh_no0_nr.mean()), 5),
                "dH_with0_vs_vault": round(float(dh_w0_nr.mean()), 5),
                "p_prev": round(float(lk["p_prev"][is_nr].mean()), 5),
                "p_rec": round(float(lk["p_rec"][is_nr].mean()), 5),
            },
            "mean_over_synced_layers_L5_L15_L22_nr": {
                "dH_no0_vs_vault": round(float(dh_no0_nr[:, sync_mask].mean()), 5),
                "H_no0_read": round(float(lk["h_no0"][is_nr][:, sync_mask].mean()), 5),
                "H_no0_vault": round(float(vf["h_no0"][is_nr][:, sync_mask].mean()), 5),
            },
            "mean_over_unsynced_layers_nr": {
                "dH_no0_vs_vault": round(float(dh_no0_nr[:, ~sync_mask].mean()), 5),
                "H_no0_read": round(float(lk["h_no0"][is_nr][:, ~sync_mask].mean()), 5),
                "H_no0_vault": round(float(vf["h_no0"][is_nr][:, ~sync_mask].mean()), 5),
            },
            "mean_over_selector_heads_nr": sel_summary,
            "tracked_heads_nr": {
                f"L{li}H{hi}": {
                    "H_no0_read": round(float(lk["h_no0"][is_nr, li, hi].mean()), 5),
                    "H_no0_vault": round(float(vf["h_no0"][is_nr, li, hi].mean()), 5),
                    "dH_no0_vs_vault": round(float(dh_no0_nr[:, li, hi].mean()), 5),
                    "H_w0_read": round(float(lk["h_with"][is_nr, li, hi].mean()), 5),
                    "dH_w0_vs_vault": round(float(dh_w0_nr[:, li, hi].mean()), 5),
                    "p_tok0_read": round(float(lk["p_tok0"][is_nr, li, hi].mean()), 5),
                    "p_prev": round(float(lk["p_prev"][is_nr, li, hi].mean()), 5),
                    "p_rec": round(float(lk["p_rec"][is_nr, li, hi].mean()), 5),
                    "p_stale": round(float(lk["p_stale_last"][is_nr, li, hi].mean()), 5),
                }
                for (li, hi) in tracked_pairs
            },
        }
        sdh = sel_summary["dH_no0_vs_vault"]
        spp = sel_summary["p_prev"]
        print(
            f"  [{arm:15s}:s{sd}] {time.time()-ts:.1f}s | vocab nr={acc['not_recent']['vocab_top1']['mean']:.4f} "
            f"digit10 nr={acc['not_recent']['digit_10way']['mean']:.4f} | sel_dH_no0={sdh} sel_p_prev={spp}",
            flush=True,
        )

    s0_entry = {
        "h_no0_read_nr": s0_lk["h_no0"][is_nr],
        "h_no0_vault_nr": s0_v["h_no0"][is_nr],
        "dh_no0_nr": s0_lk["h_no0"][is_nr] - s0_v["h_no0"][is_nr],
        "h_w0_read_nr": s0_lk["h_with"][is_nr],
        "dh_w0_nr": s0_lk["h_with"][is_nr] - s0_v["h_with"][is_nr],
        "p_tok0_nr": s0_lk["p_tok0"][is_nr],
        "p_prev_nr": s0_lk["p_prev"][is_nr],
        "p_rec_nr": s0_lk["p_rec"][is_nr],
        "p_stale_nr": s0_lk["p_stale_last"][is_nr],
        "hit_vocab": s0_lk["hit_vocab"],
        "hit_digit": s0_lk["hit_digit"],
        "hit_present": s0_lk["hit_present"],
    }

    T_CRIT_2 = 4.302652729911275

    def paired_seed_t(vals: list[float]) -> dict[str, Any]:
        a = np.asarray(vals, dtype=np.float64)
        m = float(a.mean())
        if len(a) < 2:
            return {"n_seeds": len(a), "mean": round(m, 6), "per_seed": [round(float(x), 6) for x in a]}
        sd_v = float(a.std(ddof=1))
        se = sd_v / math.sqrt(len(a))
        t_c = T_CRIT_2 if len(a) == 3 else 12.706204736432095
        return {
            "n_seeds": len(a),
            "mean": round(m, 6),
            "sd": round(sd_v, 6),
            "ci95": [round(m - t_c * se, 6), round(m + t_c * se, 6)],
            "per_seed": [round(float(x), 6) for x in a],
        }

    def build_contrast(arm_a: str, arm_b: str, seeds: tuple[int, ...]) -> dict[str, Any]:
        def get_e(arm: str, s: int) -> dict[str, Any]:
            return s0_entry if arm == "step0" else raw_ckpt_cache[(arm, s)]

        sel_idx = list(selector_ids)

        def sel_mean(arr: np.ndarray) -> np.ndarray:
            return np.mean([arr[:, li, hi] for (li, hi) in sel_idx], axis=0)

        out_c: dict[str, Any] = {"arm_a": arm_a, "arm_b": arm_b, "seeds": list(seeds)}

        acc_d = {}
        all_mask = np.ones(len(tok_items), dtype=bool)
        for mkey in ("hit_vocab", "hit_digit", "hit_present"):
            for scope, mask in (("all", all_mask), ("not_recent", is_nr), ("most_recent", is_mr)):
                per_s_arr = [
                    get_e(arm_a, s)[mkey][mask].astype(np.float64) - get_e(arm_b, s)[mkey][mask].astype(np.float64)
                    for s in seeds
                ]
                acc_d[f"{mkey}_{scope}"] = {
                    "item_boot_clustered": item_bootstrap_ci(np.mean(per_s_arr, axis=0), N_BOOT, BOOT_SEED + 501),
                    "seed_t": paired_seed_t([float(x.mean()) for x in per_s_arr]),
                }
        out_c["accuracy_diff"] = acc_d

        if sel_idx:
            sm = {}
            for mkey in ("h_no0_read_nr", "h_no0_vault_nr", "dh_no0_nr", "h_w0_read_nr", "dh_w0_nr", "p_tok0_nr", "p_prev_nr", "p_rec_nr", "p_stale_nr"):
                per_s_arr = [sel_mean(get_e(arm_a, s)[mkey]) - sel_mean(get_e(arm_b, s)[mkey]) for s in seeds]
                sm[mkey] = {
                    "item_boot_clustered": item_bootstrap_ci(np.mean(per_s_arr, axis=0), N_BOOT, BOOT_SEED + 601),
                    "seed_t": paired_seed_t([float(x.mean()) for x in per_s_arr]),
                }
            per_s_mg = [
                sel_mean(get_e(arm_a, s)["p_prev_nr"] - get_e(arm_a, s)["p_rec_nr"])
                - sel_mean(get_e(arm_b, s)["p_prev_nr"] - get_e(arm_b, s)["p_rec_nr"])
                for s in seeds
            ]
            sm["p_prev_minus_p_rec_nr"] = {
                "item_boot_clustered": item_bootstrap_ci(np.mean(per_s_mg, axis=0), N_BOOT, BOOT_SEED + 602),
                "seed_t": paired_seed_t([float(x.mean()) for x in per_s_mg]),
            }
            out_c["selector_set_mean_diff_nr"] = sm

        grp_d = {}
        for gname, gmask in (
            ("all_448", np.ones((N_LAYERS, N_HEADS), dtype=bool)),
            ("synced_L5_L15_L22", sync_mask),
            ("unsynced_25_layers", ~sync_mask),
        ):
            gd = {}
            for mkey in ("h_no0_read_nr", "h_no0_vault_nr", "dh_no0_nr", "dh_w0_nr", "p_prev_nr"):
                per_s_arr = [
                    get_e(arm_a, s)[mkey][:, gmask].mean(axis=1) - get_e(arm_b, s)[mkey][:, gmask].mean(axis=1)
                    for s in seeds
                ]
                gd[mkey] = {
                    "item_boot_clustered": item_bootstrap_ci(np.mean(per_s_arr, axis=0), N_BOOT, BOOT_SEED + 701),
                    "seed_t": paired_seed_t([float(x.mean()) for x in per_s_arr]),
                }
            grp_d[gname] = gd
        out_c["layer_group_diff_nr"] = grp_d

        per_h = {}
        n_warm_read = n_cool_read = n_warm_dh = n_cool_dh = n_pp_up = n_pp_dn = 0
        for (li, hi) in tracked_pairs:
            hd = {}
            for mkey in ("h_no0_read_nr", "h_no0_vault_nr", "dh_no0_nr", "dh_w0_nr", "p_prev_nr", "p_rec_nr", "p_tok0_nr"):
                per_s_arr = [
                    get_e(arm_a, s)[mkey][:, li, hi].astype(np.float64) - get_e(arm_b, s)[mkey][:, li, hi].astype(np.float64)
                    for s in seeds
                ]
                hd[mkey] = item_bootstrap_ci(np.mean(per_s_arr, axis=0), N_BOOT, BOOT_SEED + 800 + li * 16 + hi)
                if len(seeds) == 3:
                    hd[mkey]["per_seed_means"] = [round(float(x.mean()), 5) for x in per_s_arr]
            per_h[f"L{li}H{hi}"] = hd
            if (li, hi) in selector_ids:
                if hd["h_no0_read_nr"]["ci95_gt_0"]:
                    n_warm_read += 1
                elif hd["h_no0_read_nr"]["ci95_lt_0"]:
                    n_cool_read += 1
                if hd["dh_no0_nr"]["ci95_gt_0"]:
                    n_warm_dh += 1
                elif hd["dh_no0_nr"]["ci95_lt_0"]:
                    n_cool_dh += 1
                if hd["p_prev_nr"]["ci95_gt_0"]:
                    n_pp_up += 1
                elif hd["p_prev_nr"]["ci95_lt_0"]:
                    n_pp_dn += 1

        out_c["selector_head_ci_counts"] = {
            "n_selector_heads": len(selector_ids),
            "H_no0_read_warmed_gt0": n_warm_read,
            "H_no0_read_cooled_lt0": n_cool_read,
            "dH_no0_vs_vault_warmed_gt0": n_warm_dh,
            "dH_no0_vs_vault_cooled_lt0": n_cool_dh,
            "p_prev_nr_increased_gt0": n_pp_up,
            "p_prev_nr_decreased_lt0": n_pp_dn,
        }
        out_c["tracked_heads_diff_nr"] = per_h

        mean_diff_all = np.mean(
            [get_e(arm_a, s)["dh_no0_nr"].mean(axis=0) - get_e(arm_b, s)["dh_no0_nr"].mean(axis=0) for s in seeds],
            axis=0,
        )
        mean_hread_all = np.mean(
            [get_e(arm_a, s)["h_no0_read_nr"].mean(axis=0) - get_e(arm_b, s)["h_no0_read_nr"].mean(axis=0) for s in seeds],
            axis=0,
        )
        mean_pp_all = np.mean(
            [get_e(arm_a, s)["p_prev_nr"].mean(axis=0) - get_e(arm_b, s)["p_prev_nr"].mean(axis=0) for s in seeds],
            axis=0,
        )
        flat_order = np.argsort(np.abs(mean_diff_all.ravel()))[::-1][:10]
        out_c["top10_largest_abs_dH_no0_shift_all448"] = [
            {
                "head": f"L{int(fi // N_HEADS)}H{int(fi % N_HEADS)}",
                "is_synced_layer": bool(int(fi // N_HEADS) in SYNCED_LAYERS),
                "is_selector_like": bool((int(fi // N_HEADS), int(fi % N_HEADS)) in selector_ids),
                "delta_dH_no0_vs_vault": round(float(mean_diff_all.ravel()[fi]), 5),
                "delta_H_no0_read": round(float(mean_hread_all.ravel()[fi]), 5),
                "delta_p_prev_nr": round(float(mean_pp_all.ravel()[fi]), 5),
            }
            for fi in flat_order
        ]
        out_c["per_layer_mean_delta_nr"] = {
            f"L{li}": {
                "delta_H_no0_read": round(float(mean_hread_all[li].mean()), 5),
                "delta_dH_no0_vs_vault": round(float(mean_diff_all[li].mean()), 5),
                "delta_p_prev": round(float(mean_pp_all[li].mean()), 5),
            }
            for li in range(N_LAYERS)
        }
        return out_c

    contrasts: dict[str, Any] = {
        "b_prime_distill_minus_a_kl_distill": build_contrast("b_prime_distill", "a_kl_distill", (101, 102, 103)),
        "a_kl_distill_minus_step0": build_contrast("a_kl_distill", "step0", (101, 102, 103)),
        "b_prime_distill_minus_step0": build_contrast("b_prime_distill", "step0", (101, 102, 103)),
    }
    if all(("a_kl", s) in raw_ckpt_cache for s in (101, 102, 103)):
        contrasts["a_kl_distill_minus_a_kl_kd_effect"] = build_contrast("a_kl_distill", "a_kl", (101, 102, 103))
        contrasts["a_kl_minus_step0_codeft_kl_effect"] = build_contrast("a_kl", "step0", (101, 102, 103))
    if all(("b_prime_lam01", s) in raw_ckpt_cache for s in (101, 102, 103)) and all(("a_kl", s) in raw_ckpt_cache for s in (101, 102, 103)):
        contrasts["b_prime_lam01_minus_a_kl_dose01_effect"] = build_contrast("b_prime_lam01", "a_kl", (101, 102, 103))
    if ("b_prime", 101) in raw_ckpt_cache and ("a_kl", 101) in raw_ckpt_cache:
        contrasts["b_prime_minus_a_kl_s101_ref"] = build_contrast("b_prime", "a_kl", (101,))
    if ("b_prime", 101) in raw_ckpt_cache and ("a", 101) in raw_ckpt_cache:
        contrasts["b_prime_minus_a_s101_ref"] = build_contrast("b_prime", "a", (101,))
    if ("a_kl", 101) in raw_ckpt_cache and ("a", 101) in raw_ckpt_cache:
        contrasts["a_kl_minus_a_s101_ref"] = build_contrast("a_kl", "a", (101,))

    pk_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
    pk_res = torch.cuda.max_memory_reserved() / (1024 ** 3)
    elapsed = time.time() - t0

    report = {
        "status": "EXPLORATORY_QWEN06B_COLD_HEADS_COMPLETE",
        "authority_ref": "Author's Note (2026-12-05 ~18:30 PT) (PR agent): COLD HEADS IN QWEN",
        "descriptive_only": True,
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "runtime_env": {
            "gpu_name": gpu_name,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "dtype": "bfloat16",
            "attn_implementation": "eager",
            "tf32_matmul": False,
            "tf32_cudnn": False,
            "right_pad_L0_bs1_max_attn_diff": round(l0_bs1_pad_diff, 7),
            "right_pad_vs_unpad_L15_mean_attn_diff": round(mean_pad_diff, 7),
            "right_pad_vs_unpad_L15_max_attn_diff": round(max_pad_diff, 7),
            "peak_cuda_mem_allocated_gib": round(pk_alloc, 4),
            "peak_cuda_mem_reserved_gib": round(pk_res, 4),
            "total_elapsed_sec": round(elapsed, 2),
        },
        "base_model": {
            "hf_id": MODEL_ID,
            "snapshot_revision_refs_main": base_rev,
            "n_layers": N_LAYERS,
            "n_query_heads": N_HEADS,
            "n_kv_heads": N_KV_HEADS,
            "total_query_heads": N_LAYERS * N_HEADS,
            "head_dim": int(model.config.head_dim),
            "bos_token_id": tok.bos_token_id,
            "synced_layers_in_livesync": list(SYNCED_LAYERS),
        },
        "dataset_spec": {
            "generator_seed": DATASET_SEED,
            "n_total": len(tok_items),
            "n_not_recent": int(is_nr.sum()),
            "n_most_recent": int(is_mr.sum()),
            "n_per_layout_x_condition": args.n_per_cell,
            "layouts": list(LAYOUTS),
            "entity_pool_size": len(ENTITY_POOL),
            "n_entities_per_item": 3,
            "k_stmts_values": [5, 6, 7],
            "value_digits": "pairwise-distinct 1..9 (1 token each, ids 16..24)",
            "queried_entity_always_updated": True,
            "prompts_sha256": prompt_digest,
            "t_read_min": int(min(t_reads)),
            "t_read_median": int(np.median(t_reads)),
            "t_read_max": int(max(t_reads)),
            "matched_vault_passages_count": len(vault_seqs),
            "matched_vault_distinct": len(set(vault_idxs)) == len(vault_idxs),
            "matched_wt2_disjoint_chunks_count": len(wt2_seqs) if wt2_seqs else 0,
            "bootstrap_n": N_BOOT,
            "bootstrap_seed": BOOT_SEED,
        },
        "preregistered_selector_criteria": {
            "scope": "not_recent items (n=160), untouched Qwen3-0.6B-Base step0, primary ref = matched-position vault",
            "sign_convention": "dH = H_read - H_ref (negative = COLDER at read point than ordinary text); checkpoint diff = arm_a - arm_b (positive delta_H = WARMED, negative delta_H = COOLED)",
            "selector_like_rule": f"dH_no0_vs_vault 95% CI upper < 0 AND p_prev_nr 95% CI lower >= {THRESH_P_PREV_CI_LO} AND (p_prev_nr - p_rec_nr) 95% CI lower > 0",
            "strong_selector_rule": f"selector_like AND p_prev_nr 95% CI lower >= {THRESH_P_PREV_STRONG} AND dH_no0_vs_vault mean <= {THRESH_DH_STRONG}",
            "composite_ranking_score": "max(0, -dH_no0_vs_vault_mean) * p_prev_nr_mean",
        },
        "step0_accuracy": s0_acc,
        "step0_global_head_correlations_nr": {
            "pearson_neg_dH_no0_vs_p_prev": round(pearson_cool_pp, 5),
            "spearman_neg_dH_no0_vs_p_prev": round(spearman(cool_vec, pp_vec), 5),
            "pearson_neg_dH_no0_vs_p_rec": round(pearson_cool_pr, 5),
            "spearman_neg_dH_no0_vs_p_rec": round(spearman(cool_vec, pr_vec), 5),
            "n_heads_colder_no0_ci_lt_0": int((ci_pack["dh_no0_vault_nr"][2] < 0.0).sum()),
            "n_heads_warmer_no0_ci_gt_0": int((ci_pack["dh_no0_vault_nr"][1] > 0.0).sum()),
            "n_heads_colder_with0_ci_lt_0": int((ci_pack["dh_with_vault_nr"][2] < 0.0).sum()),
            "n_heads_p_prev_ci_ge_005": int((ci_pack["p_prev_nr"][1] >= THRESH_P_PREV_CI_LO).sum()),
            "n_heads_p_prev_gt_p_rec_ci": int((ci_pack["margin_prev_rec_nr"][1] > 0.0).sum()),
            "n_selector_like": len(selector_ids),
            "n_strong_selector": len(strong_selector_ids),
        },
        "protected_head_candidates_for_qwen_core_graft": {
            "selector_like_heads_ranked": [r["head"] for r in selector_recs],
            "strong_selector_heads_ranked": [r["head"] for r in selector_recs if (r["layer"], r["head_idx"]) in strong_selector_ids],
            "gqa_shared_kv_groups": [f"L{li}KV{kv}" for (li, kv) in gqa_kv_groups],
            "gqa_sibling_expanded_query_heads": gqa_expanded_heads,
        },
        "step0_selector_like_heads_detailed": selector_recs,
        "step0_top15_rankings_nr": {
            "by_selector_score": top15_by_score,
            "coldest_dH_no0_vs_vault": top15_coldest_no0,
            "coldest_dH_with0_vs_vault": top15_coldest_w0,
            "highest_p_prev": top15_highest_p_prev,
            "highest_p_rec": top15_highest_p_rec,
            "highest_p_prev_ent": top15_highest_p_ent,
        },
        "step0_all_448_heads_nr": all_head_summary_rows,
        "step4_per_checkpoint": per_ckpt_reports,
        "step4_contrasts_descriptive": contrasts,
    }

    out_txt = json.dumps(report, indent=2) + "\n"
    for bad in ("/Users/", "/home/", "skypanther", "benjamin"):
        assert bad not in out_txt, f"Privacy check tripped on {bad!r}"
    assert not re.search(r"hf_[A-Za-z0-9]{16,}", out_txt), "Privacy check tripped on HF token"

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(out_txt, encoding="utf-8")
    out_sha = sha256_file(out_p)
    print(
        f"[COLD_HEADS_DONE] n_sel={len(selector_ids)} (strong={len(strong_selector_ids)}) "
        f"| peak={pk_alloc:.3f}/{pk_res:.3f} GiB | elapsed={elapsed:.1f}s | out_sha={out_sha[:12]} -> {out_p.name}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Cold Heads in Qwen3-0.6B-Base (descriptive inference probe)")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--ckpt-dir", type=str, default="")
    ap.add_argument("--vault-jsonl", type=str, default="")
    ap.add_argument("--wikitext2-json", type=str, default="")
    ap.add_argument("--out-json", type=str, default="exploratory_qwen06b_cold_heads_report.json")
    ap.add_argument("--n-per-cell", type=int, default=N_PER_CELL)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--include-decoupling-refs", action="store_true")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
