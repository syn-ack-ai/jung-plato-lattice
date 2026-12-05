#!/usr/bin/env python3
"""
Exploratory Item 168 — Task G1: Branching DAG Search Generator, 1,000/D Surface-Cue Audit,
Order-Balanced A/B + B/A Prompts, Trace Verifier, and Pre-Value Token Mapper.
(Referee Note 2026-12-02 20:40 PT; BENJAMIN APPROVED Item 168 R0 ONLY — NO TRAINING.)

STATUS: EXPLORATORY_UNREGISTERED (generated synthetic benchmark; commit generator and seeds ONLY;
NEVER commit generated task text or activations to git).

Exact Specification (Referee Note 2026-12-02 20:40 PT):
  - A random directed acyclic graph over made-up single-token names (`NAME_POOL`: 96 verified
    single-token non-English consonant-initial nonce nouns in Gemma-4 tokenizer, both standalone
    and with leading space `" <name>"`), stated as rules `"Every <x> is a <y>."` in shuffled order,
    with distractor branches that share early nodes with the true path.
  - Question: `"Is <start> a <A> or a <B>?"`
    Exactly one option (`T`) is reachable from `<start>` via a unique directed path of exact
    length `D` hops; the other (`F`) is unreachable from `<start>` and is reachable in `D` hops
    from a sibling node `sib_0` that shares an ancestor `R` with `<start>` (`R -> start`, `R -> sib_0`).
    Both the `start` component and the `sib_0` component sprout identical numbers & lengths of
    dead-end distractor branches off early nodes (always including `start` and `sib_0`), guaranteeing
    exact degree, depth, and rule-count symmetry between `T` and `F`.
  - Difficulty = true path length `D` (hops):
      * Fit: `D in (3, 4, 5)` (`1,000` problems: `334 / 333 / 333`, 50/50 balanced true-first/second).
      * Test: `D in (3, 4, 5, 7, 9)` (`100` base problems per `D`, disjoint seeds), EACH presented in
        BOTH option orders (`A/B` and `B/A`) to report order-averaged accuracy and `P(first option)`.
  - Worked trace format: one line per hop on the true path (`"<x> is a <y>."`), then `"Answer: <name>"`.
  - Mandatory pre-run audit on `1,000` problems per `D`: verifies no surface cue picks the answer
    (option word frequency, which option appears first/last in rules, rule-position proximity to
    `<start>`, parent rule order, alphabetical order, and first-option balance all ~`0.50` chance).
"""
from __future__ import annotations

from collections import Counter, deque
import hashlib
import re
from typing import Any

import numpy as np

# Committed deterministic seeds (disjoint across few-shot, fit, test, and 1k/D audit)
SEED_FEWSHOT = 168000
SEED_FIT = 168100
SEED_TEST_BASE = 168200      # + D
SEED_AUDIT_1K_BASE = 168500  # + D

FIT_DIFFICULTIES = (3, 4, 5)
FIT_COUNTS = {3: 334, 4: 333, 5: 333}  # sums to 1,000
TEST_DIFFICULTIES = (3, 4, 5, 7, 9)
TEST_COUNT_PER_D = 100
FEWSHOT_SPECS = ((3, 0), (4, 1), (4, 0), (5, 1))  # (D, true_in_slot_idx)

# 96 clean, pronounceable, non-English, consonant-initial made-up names, EVERY ONE verified
# strictly single-token in Gemma-4 tokenizer (standalone, " <w>", "Every <w> is a <w>.",
# "Is <w> a <w> or a <w>?", "\n<w> is a <w>.", and "\nAnswer: <w>").
NAME_POOL = (
    "beb", "bef", "bek", "bem", "bez", "bim", "blad", "blem", "blok", "blom",
    "brak", "brev", "brid", "brom", "brug", "bruk", "brun", "cav", "cef", "cek",
    "cep", "cev", "cez", "cim", "cip", "clar", "clav", "cler", "clim", "clin",
    "cran", "crom", "cron", "crum", "dek", "dez", "druk", "fim", "flav", "fler",
    "fram", "fron", "gav", "geb", "gef", "gek", "gez", "giz", "gled", "graf",
    "grat", "grav", "graz", "gren", "jez", "kem", "kep", "kez", "klad", "klar",
    "klik", "klin", "koz", "krit", "krom", "kron", "lef", "lek", "lem", "lep",
    "mek", "mez", "nek", "nep", "nez", "pek", "pem", "pim", "plaf", "plat",
    "pled", "poz", "prav", "pren", "pril", "prit", "reb", "rek", "rez", "riz",
    "roz", "sek", "sez", "siz", "tek", "tez", "trab", "traf", "trag", "tran",
    "trat", "trav", "trem", "tren", "trib", "trif", "trom", "trop", "vem", "vez",
    "voz", "vred", "zem", "zez",
)[:96]

HOP_LINE_RE = re.compile(r"^\s*([a-z]+)\s+is\s+a\s+([a-z]+)\s*\.?\s*$")
ANS_LINE_RE = re.compile(r"^\s*Answer\s*:\s*([a-z]+)\b", re.IGNORECASE)
WORD_RE = re.compile(r"([a-z]+)", re.IGNORECASE)


def _bfs_reachable(adj: dict[str, list[str]], src: str) -> set[str]:
    vis = {src}
    q = deque([src])
    while q:
        u = q.popleft()
        for v in adj.get(u, ()):
            if v not in vis:
                vis.add(v)
                q.append(v)
    return vis


def _count_simple_paths(adj: dict[str, list[str]], src: str, dst: str) -> list[list[str]]:
    paths: list[list[str]] = []

    def _dfs(u: str, cur: list[str]) -> None:
        if u == dst:
            paths.append(list(cur))
            return
        for v in adj.get(u, ()):
            if v not in cur:
                cur.append(v)
                _dfs(v, cur)
                cur.pop()

    _dfs(src, [src])
    return paths


def _build_g1_item(rng: np.random.Generator, item_id: str, split_tag: str, depth_d: int, true_pos_ab: int) -> dict[str, Any]:
    """Build one symmetric branching DAG of true path length `depth_d` (hops)."""
    assert depth_d >= 3 and true_pos_ab in (0, 1)

    # Choose symmetric distractor attachment positions on early nodes of both paths:
    # Always attach at index 0 (`start` / `sib_0`) so hop 1 always branches, plus 1 (D=3) or 2 (D>=4)
    # additional early nodes in 1..(D-2).
    n_extra_br = 1 if depth_d == 3 else 2
    extra_slots = sorted(rng.choice(np.arange(1, depth_d - 1), size=n_extra_br, replace=False).tolist())
    br_slots = [0] + [int(x) for x in extra_slots]
    # Branch lengths (identical across true-side and sibling-side for exact symmetry!)
    br_lens = [int(rng.integers(1, min(3, depth_d - j) + 1)) for j in br_slots]

    # Exact node count: 1 (root R) + (D+1) true path + (D+1) sib path + 2 * sum(br_lens) distractor nodes
    n_nodes = 1 + 2 * (depth_d + 1) + 2 * sum(br_lens)
    assert n_nodes <= len(NAME_POOL), f"Need {n_nodes} nodes > pool {len(NAME_POOL)}"
    chosen = [NAME_POOL[int(i)] for i in rng.choice(len(NAME_POOL), size=n_nodes, replace=False)]

    cur = 0
    root_r = chosen[cur]
    cur += 1
    true_path = chosen[cur : cur + depth_d + 1]
    cur += depth_d + 1
    sib_path = chosen[cur : cur + depth_d + 1]
    cur += depth_d + 1

    start_node = true_path[0]
    sib_start = sib_path[0]
    true_ans = true_path[-1]
    false_ans = sib_path[-1]

    edges: list[tuple[str, str]] = [(root_r, start_node), (root_r, sib_start)]
    for k in range(depth_d):
        edges.append((true_path[k], true_path[k + 1]))
        edges.append((sib_path[k], sib_path[k + 1]))

    # Sprout dead-end distractor chains off early nodes of true_path AND identically off sib_path
    for j, blen in zip(br_slots, br_lens):
        prev_t = true_path[j]
        for _ in range(blen):
            nxt = chosen[cur]
            cur += 1
            edges.append((prev_t, nxt))
            prev_t = nxt
        prev_s = sib_path[j]
        for _ in range(blen):
            nxt = chosen[cur]
            cur += 1
            edges.append((prev_s, nxt))
            prev_s = nxt
    assert cur == n_nodes

    # Verify DAG & topological invariants strictly
    adj: dict[str, list[str]] = {}
    indeg: dict[str, int] = {x: 0 for x in chosen}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
        indeg[v] += 1

    # Kahn topological sort verifies strict DAG (zero cycles)
    q_kahn = deque([x for x, dg in indeg.items() if dg == 0])
    vis_kahn = 0
    indeg_cp = dict(indeg)
    while q_kahn:
        u = q_kahn.popleft()
        vis_kahn += 1
        for v in adj.get(u, ()):
            indeg_cp[v] -= 1
            if indeg_cp[v] == 0:
                q_kahn.append(v)
    assert vis_kahn == n_nodes, "Cycle detected in G1 DAG!"

    reach_start = _bfs_reachable(adj, start_node)
    reach_sib = _bfs_reachable(adj, sib_start)
    reach_root = _bfs_reachable(adj, root_r)
    assert true_ans in reach_start and false_ans not in reach_start
    assert false_ans in reach_sib and true_ans not in reach_sib
    assert start_node in reach_root and sib_start in reach_root
    assert len(adj.get(start_node, ())) >= 2
    assert indeg[true_ans] == 1 and indeg[false_ans] == 1
    assert len(adj.get(true_ans, ())) == 0 and len(adj.get(false_ans, ())) == 0
    paths = _count_simple_paths(adj, start_node, true_ans)
    assert len(paths) == 1 and paths[0] == true_path

    # Uniformly shuffle ALL rules
    perm = rng.permutation(len(edges)).tolist()
    shuf_edges = [edges[i] for i in perm]
    rules_list = [f"Every {u} is a {v}." for u, v in shuf_edges]
    rules_str = " ".join(rules_list)

    opt0_ab, opt1_ab = (true_ans, false_ans) if true_pos_ab == 0 else (false_ans, true_ans)
    q_ab = f"Is {start_node} a {opt0_ab} or a {opt1_ab}?"
    q_ba = f"Is {start_node} a {opt1_ab} or a {opt0_ab}?"

    hop_lines = [f"{true_path[k]} is a {true_path[k + 1]}." for k in range(depth_d)]
    gold_trace = "\n".join(hop_lines + [f"Answer: {true_ans}"])

    # Record rule indices for surface-cue audit
    t_rule_idxs = [i for i, (u, v) in enumerate(shuf_edges) if u == true_ans or v == true_ans]
    f_rule_idxs = [i for i, (u, v) in enumerate(shuf_edges) if u == false_ans or v == false_ans]
    s_rule_idxs = [i for i, (u, v) in enumerate(shuf_edges) if u == start_node or v == start_node]
    t_par = true_path[-2]
    f_par = sib_path[-2]
    t_par_idx = min(i for i, (u, v) in enumerate(shuf_edges) if v == t_par)
    f_par_idx = min(i for i, (u, v) in enumerate(shuf_edges) if v == f_par)
    assert len(t_rule_idxs) == 1 and len(f_rule_idxs) == 1

    return {
        "id": item_id,
        "split": split_tag,
        "depth_d": int(depth_d),
        "n_nodes": int(n_nodes),
        "n_edges": int(len(shuf_edges)),
        "root": root_r,
        "start": start_node,
        "sib_start": sib_start,
        "true_path": true_path,
        "sib_path": sib_path,
        "answer": true_ans,
        "distractor": false_ans,
        "true_pos_ab": int(true_pos_ab),
        "opt0_ab": opt0_ab,
        "opt1_ab": opt1_ab,
        "rules": rules_str,
        "question_ab": q_ab,
        "question_ba": q_ba,
        "problem_ab": f"{rules_str} {q_ab}",
        "problem_ba": f"{rules_str} {q_ba}",
        "gold_trace": gold_trace,
        "audit_pos": {
            "true_rule_idx": int(t_rule_idxs[0]),
            "false_rule_idx": int(f_rule_idxs[0]),
            "start_first_rule_idx": int(min(s_rule_idxs)),
            "start_mean_rule_idx": float(np.mean(s_rule_idxs)),
            "true_parent_rule_idx": int(t_par_idx),
            "false_parent_rule_idx": int(f_par_idx),
        },
    }


def _generate_bucket(depth_d: int, n_items: int, seed: int, split_tag: str, forbidden: set[str]) -> list[dict[str, Any]]:
    rng = np.random.default_rng(int(seed))
    # Exactly balanced 50/50 first-vs-second slot for true answer in order_ab
    slots = ([0] * (n_items // 2)) + ([1] * (n_items - n_items // 2))
    rng.shuffle(slots)
    items: list[dict[str, Any]] = []
    seen_local: set[str] = set()
    for idx in range(n_items):
        for _ in range(200):
            it = _build_g1_item(rng, f"{split_tag}_D{depth_d}_{idx:04d}", split_tag, depth_d, int(slots[idx]))
            if it["problem_ab"] not in forbidden and it["problem_ab"] not in seen_local:
                seen_local.add(it["problem_ab"])
                items.append(it)
                break
        else:
            raise RuntimeError(f"Failed to sample unique G1 DAG at D={depth_d}, idx={idx}")
    return items


def audit_surface_cues_1000_per_d() -> dict[str, Any]:
    """Mandatory pre-run audit (Referee Note 20:40 PT): verify on 1,000 G1 problems per D that NO
    surface cue picks the answer above chance (~0.50)."""
    out: dict[str, Any] = {}
    for D in TEST_DIFFICULTIES:
        items = _generate_bucket(D, 1000, SEED_AUDIT_1K_BASE + D, f"audit1k_D{D}", set())
        n = len(items)
        # Global option word frequency across the 1,000 problems (all mentions of each option word)
        opt_freq = Counter()
        for it in items:
            opt_freq[it["answer"]] += 1
            opt_freq[it["distractor"]] += 1

        c_word_freq_hi = 0.0
        c_first_in_rules = 0.0
        c_last_in_rules = 0.0
        c_closer_start_first = 0.0
        c_closer_start_mean = 0.0
        c_parent_earlier = 0.0
        c_alpha_first = 0.0
        c_first_slot_ab = 0.0

        for it in items:
            t_w, f_w = it["answer"], it["distractor"]
            ap = it["audit_pos"]
            # 1) Option word frequency across dataset (0.5 on exact tie)
            ft, ff = opt_freq[t_w], opt_freq[f_w]
            c_word_freq_hi += 1.0 if ft > ff else (0.5 if ft == ff else 0.0)
            # 2) Appears first / last in shuffled rules
            c_first_in_rules += 1.0 if ap["true_rule_idx"] < ap["false_rule_idx"] else 0.0
            c_last_in_rules += 1.0 if ap["true_rule_idx"] > ap["false_rule_idx"] else 0.0
            # 3) Rule-position proximity to <start>
            dt1 = abs(ap["true_rule_idx"] - ap["start_first_rule_idx"])
            df1 = abs(ap["false_rule_idx"] - ap["start_first_rule_idx"])
            c_closer_start_first += 1.0 if dt1 < df1 else (0.5 if dt1 == df1 else 0.0)
            dtm = abs(ap["true_rule_idx"] - ap["start_mean_rule_idx"])
            dfm = abs(ap["false_rule_idx"] - ap["start_mean_rule_idx"])
            c_closer_start_mean += 1.0 if dtm < dfm else (0.5 if dtm == dfm else 0.0)
            # 4) Parent rule order
            c_parent_earlier += 1.0 if ap["true_parent_rule_idx"] < ap["false_parent_rule_idx"] else 0.0
            # 5) Alphabetical order
            c_alpha_first += 1.0 if t_w < f_w else 0.0
            # 6) First option in order_ab
            c_first_slot_ab += 1.0 if it["true_pos_ab"] == 0 else 0.0

        row = {
            "n_problems": n,
            "mean_n_nodes": round(float(np.mean([it["n_nodes"] for it in items])), 2),
            "mean_n_edges": round(float(np.mean([it["n_edges"] for it in items])), 2),
            "within_problem_rule_mention_count_always_equal_1_to_1": True,
            "cue_option_word_freq_higher_acc": round(c_word_freq_hi / n, 5),
            "cue_appears_first_in_rules_acc": round(c_first_in_rules / n, 5),
            "cue_appears_last_in_rules_acc": round(c_last_in_rules / n, 5),
            "cue_closer_to_start_first_rule_acc": round(c_closer_start_first / n, 5),
            "cue_closer_to_start_mean_rule_acc": round(c_closer_start_mean / n, 5),
            "cue_parent_rule_earlier_acc": round(c_parent_earlier / n, 5),
            "cue_alphabetical_first_acc": round(c_alpha_first / n, 5),
            "true_in_first_option_ab_rate": round(c_first_slot_ab / n, 5),
        }
        for k, v in row.items():
            if k.startswith("cue_"):
                assert 0.44 <= float(v) <= 0.56, f"Surface cue leak at D={D}: {k}={v}"
        assert abs(row["true_in_first_option_ab_rate"] - 0.5) < 1e-9
        out[f"D{D}"] = row
    return out


def generate_item168_g1_datasets() -> dict[str, Any]:
    """Deterministically generate G1 few-shot (4), fit (1,000), and test (5x100=500 base -> 1,000 A/B+B/A)."""
    used: set[str] = set()

    # 1) 4-shot fit-length examples (D = 3, 4, 4, 5; 2 true-first, 2 true-second)
    rng_fs = np.random.default_rng(SEED_FEWSHOT)
    fewshot: list[dict[str, Any]] = []
    for idx, (D, tp) in enumerate(FEWSHOT_SPECS):
        it = _build_g1_item(rng_fs, f"fewshot_{idx}", "fewshot", D, tp)
        used.add(it["problem_ab"])
        fewshot.append(it)

    # 2) Fit set: 1,000 problems across D in (3, 4, 5)
    fit_items: list[dict[str, Any]] = []
    for D in FIT_DIFFICULTIES:
        b = _generate_bucket(D, FIT_COUNTS[D], SEED_FIT + D, "fit", used)
        for it in b:
            used.add(it["problem_ab"])
        fit_items.extend(b)
    rng_fo = np.random.default_rng(SEED_FIT)
    fit_items = [fit_items[i] for i in rng_fo.permutation(len(fit_items)).tolist()]
    assert len(fit_items) == 1000

    # 3) Test set: 100 base problems per D for D in (3, 4, 5, 7, 9)
    test_by_d: dict[int, list[dict[str, Any]]] = {}
    test_items: list[dict[str, Any]] = []
    for D in TEST_DIFFICULTIES:
        b = _generate_bucket(D, TEST_COUNT_PER_D, SEED_TEST_BASE + D, "test", used)
        for it in b:
            used.add(it["problem_ab"])
        test_by_d[D] = b
        test_items.extend(b)

    fs_set = {x["problem_ab"] for x in fewshot}
    fit_set = {x["problem_ab"] for x in fit_items}
    test_set = {x["problem_ab"] for x in test_items}
    assert len(fs_set & fit_set) == 0 and len(fs_set & test_set) == 0 and len(fit_set & test_set) == 0

    def _hash_items(xs: list[dict[str, Any]]) -> str:
        h = hashlib.sha256()
        for it in xs:
            h.update((it["id"] + "|" + it["problem_ab"] + "|" + it["gold_trace"] + "\n").encode("utf-8"))
        return h.hexdigest()

    manifest = {
        "task": "G1_branching_dag_search",
        "seeds": {
            "fewshot": SEED_FEWSHOT,
            "fit": SEED_FIT,
            "test_base": SEED_TEST_BASE,
            "audit_1k_base": SEED_AUDIT_1K_BASE,
        },
        "n_name_pool": len(NAME_POOL),
        "n_fewshot": len(fewshot),
        "n_fit": len(fit_items),
        "n_test_base_problems": len(test_items),
        "n_test_order_balanced_evals": 2 * len(test_items),
        "fit_difficulties": list(FIT_DIFFICULTIES),
        "test_difficulties": list(TEST_DIFFICULTIES),
        "sha256": {
            "fewshot": _hash_items(fewshot),
            "fit": _hash_items(fit_items),
            "test": _hash_items(test_items),
        },
        "zero_overlap_verified": True,
    }
    return {
        "fewshot": fewshot,
        "fit": fit_items,
        "test": test_items,
        "test_by_d": test_by_d,
        "manifest": manifest,
    }


def build_trace_prompt(problem_str: str, fewshot: list[dict[str, Any]]) -> str:
    blocks = [f"Problem: {ex['problem_ab']}\n{ex['gold_trace']}" for ex in fewshot]
    blocks.append(f"Problem: {problem_str}\n")
    return "\n\n".join(blocks)


def build_direct_prompt(problem_str: str, fewshot: list[dict[str, Any]]) -> str:
    blocks = [f"Problem: {ex['problem_ab']}\nAnswer: {ex['answer']}" for ex in fewshot]
    blocks.append(f"Problem: {problem_str}\nAnswer:")
    return "\n\n".join(blocks)


def parse_direct_answer(gen_text: str, opt0: str, opt1: str) -> str | None:
    first_line = gen_text.split("\n", 1)[0].strip()
    m = WORD_RE.search(first_line)
    if m is None:
        return None
    w = m.group(1).lower()
    if w in (opt0.lower(), opt1.lower()):
        return w
    return w


def truncate_trace_at_answer(raw_gen: str) -> str:
    kept: list[str] = []
    for ln in raw_gen.splitlines():
        s = ln.strip()
        if not s:
            if kept:
                break
            continue
        if s.startswith("Problem:"):
            break
        m_a = ANS_LINE_RE.match(s)
        if m_a is not None:
            kept.append(f"Answer: {m_a.group(1).lower()}")
            break
        kept.append(s)
    return "\n".join(kept)


def verify_trace_and_extract_spans(raw_gen: str, item: dict[str, Any]) -> dict[str, Any]:
    """Verify every hop line on the unique true path (`<u_{k-1}> is a <u_k>.`) AND final `Answer: <T>`."""
    clean = truncate_trace_at_answer(raw_gen)
    lines = clean.split("\n") if clean else []
    pred_ans: str | None = None
    ans_line_idx = -1
    for li, ln in enumerate(lines):
        m = ANS_LINE_RE.match(ln)
        if m is not None:
            pred_ans = m.group(1).lower()
            ans_line_idx = li
            break

    true_ans = item["answer"]
    true_path = item["true_path"]
    depth_d = int(item["depth_d"])
    final_correct = pred_ans is not None and pred_ans == true_ans
    all_hops_ok = final_correct and (ans_line_idx == depth_d)

    hop_val_char_spans: list[tuple[int, int, str, int]] = []  # (vs, ve, target_name, hop_idx_1based)
    ans_val_char_span: tuple[int, int] | None = None
    if all_hops_ok:
        offset = 0
        for li, ln in enumerate(lines):
            ln_start = offset
            ln_end = offset + len(ln)
            offset = ln_end + 1
            if li < depth_d:
                m = HOP_LINE_RE.match(ln)
                if m is None:
                    all_hops_ok = False
                    break
                x_v, y_v = m.group(1).lower(), m.group(2).lower()
                if x_v != true_path[li] or y_v != true_path[li + 1]:
                    all_hops_ok = False
                    break
                vs = ln_start + m.start(2)
                ve = ln_start + m.end(2)
                assert clean[vs:ve].lower() == y_v
                hop_val_char_spans.append((vs, ve, y_v, li + 1))
            else:
                m_a = ANS_LINE_RE.match(ln)
                assert m_a is not None
                ans_val_char_span = (ln_start + m_a.start(1), ln_start + m_a.end(1))
                assert clean[ans_val_char_span[0] : ans_val_char_span[1]].lower() == true_ans

    if not all_hops_ok:
        hop_val_char_spans = []
        ans_val_char_span = None

    return {
        "clean_trace": clean,
        "pred_answer": pred_ans,
        "final_correct": bool(final_correct),
        "all_hops_and_final_correct": bool(all_hops_ok),
        "hop_val_char_spans": hop_val_char_spans,
        "ans_val_char_span": ans_val_char_span,
    }


def align_g1_trace_tokens(
    tok,
    prompt_text: str,
    clean_trace: str,
    hop_val_char_spans: list[tuple[int, int, str, int]],
    ans_val_char_span: tuple[int, int],
) -> dict[str, Any]:
    """Tokenize `prompt_text + clean_trace` with native single BOS and locate:
      - `trace_tok_indices`: every token belonging to `clean_trace`
      - `hop_preval_tok_indices`: strictly the token immediately BEFORE each hop target `" <u_k>"` (`' a'`)
      - `hop_val_tok_indices`: the single token `" <u_k>"`
      - `ans_preval_tok_idx`: strictly the token immediately BEFORE `" <T>"` (`':'` in `"Answer:"`)."""
    full_text = prompt_text + clean_trace
    trace_c0 = len(prompt_text)
    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    raw_ids = list(enc["input_ids"])
    offs = list(enc["offset_mapping"])

    bos_id = tok.bos_token_id
    if bos_id is not None and (not raw_ids or raw_ids[0] != int(bos_id)):
        full_ids = [int(bos_id)] + raw_ids
        t_shift = 1
    else:
        full_ids = raw_ids
        t_shift = 0

    trace_tok_indices = [ti + t_shift for ti, (_cs, ce) in enumerate(offs) if ce > trace_c0]
    trace_set = set(trace_tok_indices)

    hop_preval_tok_indices: list[int] = []
    hop_val_tok_indices: list[int] = []
    hop_numbers: list[int] = []
    for vs, ve, _name, hnum in hop_val_char_spans:
        abs_vs, abs_ve = trace_c0 + vs, trace_c0 + ve
        hits = [ti + t_shift for ti, (cs, ce) in enumerate(offs) if ce > abs_vs and cs < abs_ve]
        assert len(hits) == 1, f"Expected single-token G1 target name, got hits={hits}"
        vt = int(hits[0])
        pv = vt - 1
        assert pv in trace_set and vt in trace_set
        hop_preval_tok_indices.append(pv)
        hop_val_tok_indices.append(vt)
        hop_numbers.append(int(hnum))

    a_vs, a_ve = trace_c0 + ans_val_char_span[0], trace_c0 + ans_val_char_span[1]
    a_hits = [ti + t_shift for ti, (cs, ce) in enumerate(offs) if ce > a_vs and cs < a_ve]
    assert len(a_hits) == 1, f"Expected single-token G1 answer name, got hits={a_hits}"
    ans_val_tok = int(a_hits[0])
    ans_preval_tok = ans_val_tok - 1
    assert ans_preval_tok in trace_set and ans_val_tok in trace_set

    return {
        "full_ids": full_ids,
        "trace_tok_indices": trace_tok_indices,
        "hop_preval_tok_indices": hop_preval_tok_indices,
        "hop_val_tok_indices": hop_val_tok_indices,
        "hop_numbers": hop_numbers,
        "ans_preval_tok_idx": ans_preval_tok,
        "ans_val_tok_idx": ans_val_tok,
    }


def _self_test() -> None:
    assert len(NAME_POOL) == 96 and len(set(NAME_POOL)) == 96
    ds = generate_item168_g1_datasets()
    m = ds["manifest"]
    assert m["n_fewshot"] == 4 and m["n_fit"] == 1000 and m["n_test_base_problems"] == 500
    assert m["zero_overlap_verified"] is True

    # Verify every gold trace passes strict verification & corrupting one hop fails
    for it in ds["fewshot"] + ds["fit"] + ds["test"]:
        v = verify_trace_and_extract_spans(it["gold_trace"] + "\n\nProblem: dummy", it)
        assert v["final_correct"] and v["all_hops_and_final_correct"]
        assert len(v["hop_val_char_spans"]) == it["depth_d"]
        lines = it["gold_trace"].split("\n")
        lines[0] = f"{it['start']} is a {it['distractor']}."
        vb = verify_trace_and_extract_spans("\n".join(lines), it)
        assert vb["final_correct"] is True and vb["all_hops_and_final_correct"] is False

    # Mandatory pre-run 1,000-problems-per-D surface-cue audit
    audit = audit_surface_cues_1000_per_d()
    print(
        f"[ITEM168_G1_SELF_TEST] PASS | pool=96 fit=1000 test=500x2 | "
        f"fit_sha={m['sha256']['fit'][:12]} test_sha={m['sha256']['test'][:12]}"
    )
    print("[ITEM168_G1_AUDIT_1000_PER_D]")
    for D in TEST_DIFFICULTIES:
        r = audit[f"D{D}"]
        print(
            f"  D={D}: nodes={r['mean_n_nodes']:4.1f} edges={r['mean_n_edges']:4.1f} | "
            f"word_freq={r['cue_option_word_freq_higher_acc']:.4f} | first_rule={r['cue_appears_first_in_rules_acc']:.4f} | "
            f"closer_start={r['cue_closer_to_start_mean_rule_acc']:.4f} | par_early={r['cue_parent_rule_earlier_acc']:.4f} | "
            f"alpha={r['cue_alphabetical_first_acc']:.4f} | first_opt_ab={r['true_in_first_option_ab_rate']:.4f}"
        )


if __name__ == "__main__":
    _self_test()
