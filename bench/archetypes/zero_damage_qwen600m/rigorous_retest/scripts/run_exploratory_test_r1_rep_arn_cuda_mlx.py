"""Exploratory Test R1-rep — Replication of Test R1 (Representation Analogies) on ARN (Sourati et al., TACL 2024).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note on ea895fc, Items 2 & 3; dated pre-run amendment & script committed
STRICTLY BEFORE any leak audit, ARN extraction, or scoring).

External Dataset & License Handling:
  - Source: Sourati, Ilievski, Sommerauer, & Jiang (TACL 2024), "ARN: Analogical Reasoning on Narratives",
    Zenodo record 11044026 (DOI: 10.5281/zenodo.11044026), License: CC-BY-4.0 (open access).
  - Kept strictly OUTSIDE the git repository (`--arn-csv`, e.g. `~/systemone/datasets/arn_zenodo_11044026/arn_dataset.csv`).
  - ZERO narrative text from ARN is written into git, report JSONs, notes, or stdout; committed reports store
    ONLY counts, SHA-256 digests, triple IDs, overlap flags, and numeric metrics.

Order of Execution (Non-Negotiable):
  1. Dated amendment + this script committed first.
  2. `--phase leak-audit` (CPU): 13-word-gram and proper-name overlap against all 4,907 All-4 training passages
     using the exact `run_exploratory_test_r_relational_structure_cuda.py` rules; drops and lists overlapping triple IDs.
  3. `--phase student-gpu` (GPU evaluation only, FP32, runs on FIRST free GPU ahead of unstarted jobs):
     - Arms: `base`, Stage 1 saved adapters (`pure_jpl_all4_mega_4d`, `pure_shuf_all4_mega_4d`,
       `plain_ce_all4_norm054_matched`, `plain_ce_all4_wt2_matched`, seeds `101..105`), plus post hoc switching
       `only_G1_L2_8` for `pure_jpl` & `pure_shuf`. Mandatory `verify_lora_toggle_guard` on every adapter load.
     - Scores exact R1 metric `cos(query, analogy) - cos(query, distractor)` on blocks `8, 14, 19, 23, 27`,
       centered and PC1-removed, across:
         * `last_token` (primary position matching R1),
         * `mean_all_tokens` (secondary position check 2e),
         * `last_word_token` (secondary position check 2e, skipping trailing punctuation).
     - ONE LOCKED PRIMARY ENDPOINT (Item 2d):
         Centered margin at block 19 (`L19`), `last_token` states, on `far_vs_near` (far-analogy vs. near-disanalogy:
         `analogy_level == 'far'` & `distractor_similarity == 'high'`).
         REPLICATED iff `pure_jpl - pure_shuf > 0` AND `pure_jpl - plain_ce_norm054 > 0`, with 10,000-draw paired
         item-bootstrap 95% CIs excluding `0`.
     - Everything else is secondary: other blocks (`L8, L14, L23, L27`), PC1-removed, other ARN categories
       (`far_vs_far`, `near_vs_near`, `near_vs_far`), post hoc `only_G1_L2_8`, secondary position poolings
       (`mean_all_tokens`, `last_word_token`), and secondary forced choice on `far_vs_near` (reporting base rate).
     - R3 is NOT re-run; committed Test R recall contrasts are cited directly.
  4. `--phase teachers-mlx` (Mac MLX, queued behind Spec 4; student result commits without waiting for teachers):
     - Each of the 5 teachers (`gemma4_31b`, `qwen38_27b`, `inkling2_mini`, `llama31_8b`, `mistral7b`) and
       `GPA_5Fam` in their own frozen 256-dim spaces at `30 / 50 / 70 / 85%`, exact same margin.
     - Pre-stated question: Is the teachers' margin above the base student's, and does `pure_jpl` move the
       student toward it?
"""
import argparse
from collections import Counter
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
EXP263_DIR = SCRIPT_DIR if (SCRIPT_DIR / "cache").exists() else SCRIPT_DIR.parent
for p in (str(SCRIPT_DIR), str(EXP263_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_exploratory_test_r_relational_structure_cuda as tr  # noqa: E402

MODEL_ID = "Qwen/Qwen3-0.6B"
SEEDS = (101, 102, 103, 104, 105)
BLOCKS = (8, 14, 19, 23, 27)
TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
DEPTHS_TEACHER = (30, 50, 70, 85)
ARMS_STAGE1 = (
    "pure_jpl_all4_mega_4d",
    "pure_shuf_all4_mega_4d",
    "plain_ce_all4_norm054_matched",
    "plain_ce_all4_wt2_matched",
)
POSTHOC_ARMS = ("pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d")
CAT_MAP = {
    ("far", "high"): "far_vs_near",
    ("far", "low"): "far_vs_far",
    ("near", "high"): "near_vs_near",
    ("near", "low"): "near_vs_far",
}
COMMITTED_TEST_R_R3_CITATION = {
    "source": "exploratory_test_r_relational_structure_report.json (R3 NOT re-run per Item 2g)",
    "base_acc": 0.91,
    "base_mean_logp": -0.72634,
    "pure_jpl_minus_shuf_mean_logp": {"diff": 0.021963, "ci95": [0.002204, 0.041366]},
    "pure_jpl_minus_plain_ce_norm054_mean_logp": {"diff": -0.113336, "ci95": [-0.164184, -0.068759]},
    "pure_jpl_minus_plain_ce_wt2_mean_logp": {"diff": -0.003281, "ci95": [-0.023354, 0.015192]},
}


def load_arn_csv(arn_csv: Path):
    """Load external CC-BY-4.0 ARN CSV (kept strictly outside git)."""
    assert arn_csv.exists(), f"Missing ARN CSV outside git: {arn_csv}"
    raw_bytes = arn_csv.read_bytes()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    md5_hex = hashlib.md5(raw_bytes).hexdigest()

    triples = []
    with open(arn_csv, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            al = row["analogy_level"].strip().lower()
            ds = row["distractor_similarity"].strip().lower()
            cat = CAT_MAP[(al, ds)]
            ans = row["correct_answer"].strip()
            assert ans in ("1", "2"), f"Unexpected correct_answer={ans!r}"
            c1 = row["first_choice"].strip()
            c2 = row["second_choice"].strip()
            analogy = c1 if ans == "1" else c2
            distractor = c2 if ans == "1" else c1
            triples.append({
                "id": str(row["id"]).strip(),
                "category": cat,
                "analogy_level": al,
                "distractor_similarity": ds,
                "query": row["query_narrative"].strip(),
                "analogy": analogy,
                "distractor": distractor,
            })
    return triples, {
        "zenodo_record": "11044026",
        "doi": "10.5281/zenodo.11044026",
        "license": "CC-BY-4.0",
        "arn_csv_sha256": sha256_hex,
        "arn_csv_md5": md5_hex,
        "n_rows_total": len(triples),
    }


def run_arn_leak_audit(arn_csv: Path, all4_texts_jsonl: Path, out_audit_json: Path = None, return_all: bool = False):
    """Item 2a + Referee Note on e26b5a8/7430867 Item 2: Exact 13-word-gram & proper-name leak audit against all
    4,907 All-4 train passages. Emits ZERO ARN narrative text — only counts, SHA-256, dropped triple IDs + flags,
    and the top-20 single-word shared proper-name tokens with drop counts."""
    t0 = time.time()
    triples, arn_meta = load_arn_csv(arn_csv)
    assert all4_texts_jsonl.exists(), f"Missing All-4 training texts bundle: {all4_texts_jsonl}"
    all4_texts = [json.loads(l)["text"] for l in open(all4_texts_jsonl, encoding="utf-8") if l.strip()]

    train_13grams = set()
    train_names = set()
    for txt in all4_texts:
        ws = tr.tokenize_words(txt)
        if len(ws) >= 13:
            for i in range(len(ws) - 12):
                train_13grams.add(tuple(ws[i : i + 13]))
        train_names.update(tr.extract_proper_names(txt))

    clean_by_cat = {c: [] for c in CAT_MAP.values()}
    all_by_cat = {c: [] for c in CAT_MAP.values()}
    name_dropped_by_cat = {c: [] for c in CAT_MAP.values()}
    total_by_cat = {c: 0 for c in CAT_MAP.values()}
    dropped_list = []
    dropped_shared_name_sets = []
    name_tok_counts_all = Counter()
    name_tok_counts_fvn = Counter()
    n_shared_hist = Counter()
    n_hit_13 = 0
    n_hit_name = 0

    for item in triples:
        cat = item["category"]
        total_by_cat[cat] += 1
        comb = f"{item['query']} {item['analogy']} {item['distractor']}"
        ws = tr.tokenize_words(comb)
        hit_13 = False
        if len(ws) >= 13:
            for i in range(len(ws) - 12):
                if tuple(ws[i : i + 13]) in train_13grams:
                    hit_13 = True
                    break
        item_names = (
            tr.extract_proper_names(item["query"])
            | tr.extract_proper_names(item["analogy"])
            | tr.extract_proper_names(item["distractor"])
        )
        shared_names = sorted(item_names & train_names)
        is_overlap = bool(hit_13 or shared_names)
        item_rec = {
            **item,
            "is_clean": not is_overlap,
            "hit_13gram": bool(hit_13),
            "hit_proper_name": bool(shared_names),
            "n_shared_proper_names": len(shared_names),
        }
        all_by_cat[cat].append(item_rec)

        if hit_13:
            n_hit_13 += 1
        if shared_names:
            n_hit_name += 1
            n_shared_hist[len(shared_names)] += 1
            for tok in shared_names:
                name_tok_counts_all[tok] += 1
                if cat == "far_vs_near":
                    name_tok_counts_fvn[tok] += 1
        if is_overlap:
            dropped_list.append({
                "id": item["id"],
                "category": cat,
                "hit_13gram": hit_13,
                "n_shared_proper_names": len(shared_names),
                "shared_proper_names_sha256": hashlib.sha256(",".join(shared_names).encode("utf-8")).hexdigest()[:16] if shared_names else None,
            })
            dropped_shared_name_sets.append((cat, hit_13, set(shared_names)))
            if shared_names and not hit_13:
                name_dropped_by_cat[cat].append(item_rec)
        else:
            clean_by_cat[cat].append(item_rec)

    # Item 2: Top-20 most frequent shared proper-name single-word tokens + share of dropped triples covered ONLY by them
    top20_sorted = sorted(name_tok_counts_all.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
    top20_set = {tok for tok, _ in top20_sorted}
    top20_table = []
    for rank_i, (tok, cnt_all) in enumerate(top20_sorted, start=1):
        assert " " not in tok and "\n" not in tok, f"Expected single word token, got {tok!r}"
        top20_table.append({
            "rank": rank_i,
            "token": tok,
            "n_triples_dropped": int(cnt_all),
            "n_far_vs_near_dropped": int(name_tok_counts_fvn.get(tok, 0)),
        })

    n_dropped_only_top20_all = sum(
        1 for _cat, h13, sset in dropped_shared_name_sets if (not h13 and sset and sset.issubset(top20_set))
    )
    n_dropped_any_top20_all = sum(
        1 for _cat, h13, sset in dropped_shared_name_sets if (not h13 and bool(sset & top20_set))
    )
    n_dropped_only_top20_fvn = sum(
        1 for cat, h13, sset in dropped_shared_name_sets if (cat == "far_vs_near" and not h13 and sset and sset.issubset(top20_set))
    )
    n_dropped_any_top20_fvn = sum(
        1 for cat, h13, sset in dropped_shared_name_sets if (cat == "far_vs_near" and not h13 and bool(sset & top20_set))
    )

    clean_counts = {c: len(v) for c, v in clean_by_cat.items()}
    clean_ids_sha = hashlib.sha256(
        "\n".join(sorted(it["id"] for lst in clean_by_cat.values() for it in lst)).encode("utf-8")
    ).hexdigest()
    primary_ids_sha = hashlib.sha256(
        "\n".join(sorted(it["id"] for it in clean_by_cat["far_vs_near"])).encode("utf-8")
    ).hexdigest()

    audit_summary = {
        **arn_meta,
        "n_all4_train_passages": len(all4_texts),
        "n_dropped_total": len(dropped_list),
        "n_dropped_13gram": int(n_hit_13),
        "n_dropped_proper_name": int(n_hit_name),
        "n_clean_total": sum(clean_counts.values()),
        "total_by_category": total_by_cat,
        "clean_by_category": clean_counts,
        "dropped_by_category": {c: total_by_cat[c] - clean_counts[c] for c in total_by_cat},
        "n_shared_proper_names_histogram": {str(k): int(v) for k, v in sorted(n_shared_hist.items())},
        "n_distinct_shared_proper_name_tokens": len(name_tok_counts_all),
        "top20_shared_proper_name_tokens": top20_table,
        "n_dropped_triples_sharing_only_top20_tokens": int(n_dropped_only_top20_all),
        "frac_dropped_triples_sharing_only_top20_tokens": round(n_dropped_only_top20_all / max(1, len(dropped_list)), 5),
        "n_dropped_triples_sharing_any_top20_token": int(n_dropped_any_top20_all),
        "n_far_vs_near_dropped_sharing_only_top20_tokens": int(n_dropped_only_top20_fvn),
        "n_far_vs_near_dropped_sharing_any_top20_token": int(n_dropped_any_top20_fvn),
        "clean_all_ids_sha256": clean_ids_sha,
        "clean_primary_far_vs_near_ids_sha256": primary_ids_sha,
        "dropped_triples": dropped_list,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(
        f"[R1-REP:LEAK_AUDIT] Checked {arn_meta['n_rows_total']} ARN triples vs {len(all4_texts)} All-4 train passages "
        f"in {audit_summary['elapsed_sec']}s | dropped={len(dropped_list)} (13gram={n_hit_13}, name={n_hit_name}) | "
        f"clean_primary(far_vs_near)={clean_counts['far_vs_near']}/{total_by_cat['far_vs_near']} | "
        f"only_top20={n_dropped_only_top20_all}/{len(dropped_list)} (fvn={n_dropped_only_top20_fvn}/{total_by_cat['far_vs_near'] - clean_counts['far_vs_near']})",
        flush=True,
    )
    if out_audit_json is not None:
        out_audit_json.parent.mkdir(parents=True, exist_ok=True)
        out_audit_json.write_text(json.dumps(audit_summary, indent=2))
        print(f"[R1-REP:LEAK_AUDIT] Saved -> {out_audit_json}", flush=True)
    if return_all:
        return audit_summary, clean_by_cat, all_by_cat, name_dropped_by_cat
    return audit_summary, clean_by_cat


def _find_last_word_token_idx(seq_ids: list, tok) -> int:
    """Return last token index in `seq_ids` whose decoded string contains an alphanumeric character (fallback: L-1)."""
    hf_tok = getattr(tok, "_tokenizer", tok)
    for idx in range(len(seq_ids) - 1, -1, -1):
        try:
            s = hf_tok.decode([int(seq_ids[idx])], clean_up_tokenization_spaces=False)
        except TypeError:
            s = hf_tok.decode([int(seq_ids[idx])])
        if any(ch.isalnum() for ch in s):
            return idx
    return len(seq_ids) - 1


def extract_three_positions_fp32(model, uniq_texts: list, tok, pad_id: int, dev, blocks=BLOCKS, batch_size: int = 8):
    """Exact FP32 forward collecting `last_token`, `mean_all_tokens`, and `last_word_token` at all blocks in ONE pass."""
    import torch

    captured = {b: [] for b in blocks}
    hooks = []
    layers = model.model.layers

    def make_hook(b_idx):
        def _hk(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[b_idx].append(h.detach())
        return _hk

    for b in blocks:
        hooks.append(layers[b].register_forward_hook(make_hook(b)))

    out_pos = {p: {b: [] for b in blocks} for p in ("last_token", "mean_all_tokens", "last_word_token")}
    # Pre-tokenize once
    seqs_all = [tok.encode(t, add_special_tokens=False)[:512] for t in uniq_texts]
    last_word_idx = [_find_last_word_token_idx(s, tok) for s in seqs_all]
    n_word_differs_from_last = sum(1 for s, wi in zip(seqs_all, last_word_idx) if wi != len(s) - 1)

    try:
        with torch.no_grad():
            for i in range(0, len(seqs_all), batch_size):
                b_seqs = seqs_all[i : i + batch_size]
                b_widx = last_word_idx[i : i + batch_size]
                lens = [len(s) for s in b_seqs]
                mx = max(lens)
                B = len(b_seqs)
                inp = torch.full((B, mx), pad_id, dtype=torch.long, device=dev)
                am = torch.zeros((B, mx), dtype=torch.long, device=dev)
                for bi, s in enumerate(b_seqs):
                    inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                    am[bi, : len(s)] = 1
                for b in blocks:
                    captured[b].clear()
                _ = model(input_ids=inp, attention_mask=am, use_cache=False)
                for b in blocks:
                    hb = captured[b][-1]  # (B, T, D)
                    for bi, (L, wi) in enumerate(zip(lens, b_widx)):
                        h_seq = hb[bi, :L].float()
                        out_pos["last_token"][b].append(h_seq[L - 1].cpu().numpy().astype(np.float32))
                        out_pos["mean_all_tokens"][b].append(h_seq.mean(dim=0).cpu().numpy().astype(np.float32))
                        out_pos["last_word_token"][b].append(h_seq[wi].cpu().numpy().astype(np.float32))
    finally:
        for hk in hooks:
            hk.remove()

    packed = {p: {b: np.stack(out_pos[p][b], axis=0) for b in blocks} for p in out_pos}
    return packed, {"n_unique_texts": len(uniq_texts), "n_last_word_differs_from_last_token": int(n_word_differs_from_last)}


def _score_triples_from_state_table(
    H_table: np.ndarray,
    cat_triples: list,
    txt_to_idx: dict,
    matrix_name: str = None,
    svd_fallback_events: list = None,
):
    """Assemble (3*N, D) ordered [q0, a0, d0, q1, ...] and score exact R1 centered & PC1-removed margins + hits."""
    if not np.isfinite(H_table).all():
        n_nan = int(np.isnan(H_table).sum())
        n_inf = int(np.isinf(H_table).sum())
        raise ValueError(
            f"[ITEM41:NON_FINITE] Full state table non-finite before scoring matrix={matrix_name!r} "
            f"shape={H_table.shape} n_nan={n_nan} n_inf={n_inf}"
        )
    idxs = []
    for it in cat_triples:
        idxs.append(txt_to_idx[it["query"]])
        idxs.append(txt_to_idx[it["analogy"]])
        idxs.append(txt_to_idx[it["distractor"]])
    H_all = H_table[idxs]
    mc, hc = tr.score_r1_from_states(
        H_all, len(cat_triples), remove_pc1=False, matrix_name=matrix_name, svd_fallback_events=svd_fallback_events
    )
    mp, hp = tr.score_r1_from_states(
        H_all, len(cat_triples), remove_pc1=True, matrix_name=matrix_name, svd_fallback_events=svd_fallback_events
    )
    return {"centered_margin": mc, "centered_hits": hc, "pc1_removed_margin": mp, "pc1_removed_hits": hp}


def _summarize_arm_contrasts(base_v: np.ndarray, by_arm_seeds: dict, seed_base: int) -> dict:
    """Compute exact 10k paired item-bootstrap CIs and 5-seed t-CIs for all arms & contrasts."""
    out = {
        "base": tr.paired_item_boot_ci(base_v, None, seed=seed_base),
        "minus_base": {},
    }
    arm_means = {}
    for ai, (arm_key, mat) in enumerate(by_arm_seeds.items()):
        # mat shape (5, N_items)
        mean_items = mat.mean(axis=0)
        arm_means[arm_key] = mean_items
        seed_diffs = [float(np.mean(mat[si] - base_v)) for si in range(len(mat))]
        out["minus_base"][arm_key] = {
            "mean_arm": round(float(np.mean(mean_items)), 6),
            "mean_base": round(float(np.mean(base_v)), 6),
            "item_boot": tr.paired_item_boot_ci(mean_items, base_v, seed=seed_base + 10 + ai),
            "seed_t": tr.five_seed_t_ci(seed_diffs),
        }

    def _pair(k_a, k_b, s_off):
        if k_a not in by_arm_seeds or k_b not in by_arm_seeds:
            return None
        ma, mb = arm_means[k_a], arm_means[k_b]
        s_diffs = [float(np.mean(by_arm_seeds[k_a][si] - by_arm_seeds[k_b][si])) for si in range(len(by_arm_seeds[k_a]))]
        return {
            "mean_a": round(float(np.mean(ma)), 6),
            "mean_b": round(float(np.mean(mb)), 6),
            "item_boot": tr.paired_item_boot_ci(ma, mb, seed=seed_base + s_off),
            "seed_t": tr.five_seed_t_ci(s_diffs),
        }

    out["pure_jpl_minus_shuf"] = _pair("pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d", 100)
    out["pure_jpl_minus_plain_ce_norm054"] = _pair("pure_jpl_all4_mega_4d", "plain_ce_all4_norm054_matched", 110)
    out["pure_jpl_minus_plain_ce_wt2"] = _pair("pure_jpl_all4_mega_4d", "plain_ce_all4_wt2_matched", 120)
    out["posthoc_only_G1_jpl_minus_shuf"] = _pair("posthoc_only_G1_pure_jpl", "posthoc_only_G1_pure_shuf", 130)
    out["posthoc_only_G1_jpl_minus_plain_ce_norm054"] = _pair("posthoc_only_G1_pure_jpl", "plain_ce_all4_norm054_matched", 140)
    return out


def _two_sample_stratum_boot_diff(
    a_clean: np.ndarray, b_clean, a_drop: np.ndarray, b_drop, n_boot: int = 10000, seed: int = 91000
) -> dict:
    """Item 1c(iii): 10,000-draw independent-strata bootstrap 95% CI for `(clean_effect - name_dropped_effect)`."""
    dc = np.asarray(a_clean, dtype=np.float64) - (np.asarray(b_clean, dtype=np.float64) if b_clean is not None else 0.0)
    dd = np.asarray(a_drop, dtype=np.float64) - (np.asarray(b_drop, dtype=np.float64) if b_drop is not None else 0.0)
    obs_c = float(dc.mean())
    obs_d = float(dd.mean())
    obs_diff = obs_c - obs_d
    rng = np.random.default_rng(seed)
    idx_c = rng.integers(0, len(dc), size=(n_boot, len(dc)))
    idx_d = rng.integers(0, len(dd), size=(n_boot, len(dd)))
    boots = dc[idx_c].mean(axis=1) - dd[idx_d].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    se = float(boots.std(ddof=1))
    return {
        "n_clean": int(len(dc)),
        "n_name_dropped": int(len(dd)),
        "clean_effect": round(obs_c, 6),
        "name_dropped_effect": round(obs_d, 6),
        "clean_minus_name_dropped": round(obs_diff, 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "boot_se": round(se, 6),
        "ci_includes_zero": bool(lo <= 0.0 <= hi),
        "same_sign": bool((obs_c > 0 and obs_d > 0) or (obs_c < 0 and obs_d < 0)),
    }


def _summarize_stratum_diff_all_contrasts(
    base_c: np.ndarray, arms_c: dict, base_d: np.ndarray, arms_d: dict, seed_base: int
) -> dict:
    """Compute clean (n=98) minus name-dropped (n=156) stratum difference with bootstrap CI for every contrast."""
    mc = {k: v.mean(axis=0) for k, v in arms_c.items()}
    md = {k: v.mean(axis=0) for k, v in arms_d.items()}
    return {
        "base": _two_sample_stratum_boot_diff(base_c, None, base_d, None, seed=seed_base),
        "pure_jpl_minus_base": _two_sample_stratum_boot_diff(
            mc["pure_jpl_all4_mega_4d"], base_c, md["pure_jpl_all4_mega_4d"], base_d, seed=seed_base + 1
        ),
        "pure_jpl_minus_shuf": _two_sample_stratum_boot_diff(
            mc["pure_jpl_all4_mega_4d"], mc["pure_shuf_all4_mega_4d"],
            md["pure_jpl_all4_mega_4d"], md["pure_shuf_all4_mega_4d"],
            seed=seed_base + 2,
        ),
        "pure_jpl_minus_plain_ce_norm054": _two_sample_stratum_boot_diff(
            mc["pure_jpl_all4_mega_4d"], mc["plain_ce_all4_norm054_matched"],
            md["pure_jpl_all4_mega_4d"], md["plain_ce_all4_norm054_matched"],
            seed=seed_base + 3,
        ),
        "pure_jpl_minus_plain_ce_wt2": _two_sample_stratum_boot_diff(
            mc["pure_jpl_all4_mega_4d"], mc["plain_ce_all4_wt2_matched"],
            md["pure_jpl_all4_mega_4d"], md["plain_ce_all4_wt2_matched"],
            seed=seed_base + 4,
        ),
        "posthoc_only_G1_jpl_minus_shuf": _two_sample_stratum_boot_diff(
            mc["posthoc_only_G1_pure_jpl"], mc["posthoc_only_G1_pure_shuf"],
            md["posthoc_only_G1_pure_jpl"], md["posthoc_only_G1_pure_shuf"],
            seed=seed_base + 5,
        ),
    }


def _gather_fvn_triple_states_fp16(H_table: np.ndarray, fvn_items: list, txt_to_idx: dict) -> np.ndarray:
    """Pack `(N_fvn, 3, D)` float16 array `[query, analogy, distractor]` for Item 1 band analysis state dump."""
    n = len(fvn_items)
    D = H_table.shape[1]
    out = np.empty((n, 3, D), dtype=np.float16)
    for i, it in enumerate(fvn_items):
        out[i, 0] = H_table[txt_to_idx[it["query"]]]
        out[i, 1] = H_table[txt_to_idx[it["analogy"]]]
        out[i, 2] = H_table[txt_to_idx[it["distractor"]]]
    return out


def run_student_gpu(
    arn_csv: Path,
    all4_texts_jsonl: Path,
    adapters_dir: Path,
    out_json: Path,
    batch_size: int = 8,
    save_fvn_states_npz: Path = None,
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import run_phase_a_isolation_stage1_cuda as s1

    t0 = time.time()
    audit_summary, clean_by_cat, all_by_cat, name_dropped_by_cat = run_arn_leak_audit(
        arn_csv, all4_texts_jsonl, out_audit_json=None, return_all=True
    )

    # Item 1b (pre-run amendment): extract ALL 1,095 ARN triples' unique narratives in ONE pass, preserving clean flag!
    uniq_texts = sorted({
        t
        for lst in all_by_cat.values()
        for it in lst
        for t in (it["query"], it["analogy"], it["distractor"])
    })
    txt_to_idx = {t: i for i, t in enumerate(uniq_texts)}

    # Verify all 20 saved Stage 1 adapters exist before loading model
    for arm in ARMS_STAGE1:
        for sd in SEEDS:
            ap = adapters_dir / f"{arm}_s{sd}.pt"
            assert ap.exists(), f"Missing Stage 1 saved adapter: {ap}"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(
        f"[R1-REP:GPU] Device={dev} ({gpu_name}) | ALL 1,095 triples ({len(uniq_texts)} unique narratives; "
        f"clean={audit_summary['n_clean_total']}, primary far_vs_near clean={len(clean_by_cat['far_vs_near'])} / "
        f"all={len(all_by_cat['far_vs_near'])} / name_dropped={len(name_dropped_by_cat['far_vs_near'])}) | Loading {MODEL_ID} FP32...",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    guard_seqs = [tok.encode(t, add_special_tokens=False)[:128] for t in uniq_texts[:4]]
    guard_tuple = s1.capture_unwrapped_guard_logits(model, guard_seqs, pad_id, dev)

    # Forced-choice on ALL 254 far_vs_near triples (clean flag preserved for clean [98], all [254], name_dropped [156]!)
    fvn_all_items = all_by_cat["far_vs_near"]
    fvn_clean_mask = np.array([bool(it["is_clean"]) for it in fvn_all_items], dtype=bool)
    fvn_ndrop_mask = np.array([bool(it["hit_proper_name"] and not it["hit_13gram"]) for it in fvn_all_items], dtype=bool)
    fc_items_fvn_all = [
        (it["id"], it["category"], it["query"], it["analogy"], it["distractor"])
        for it in fvn_all_items
    ]

    # Strata dictionary: `clean` (primary 98 fvn + other 3 cats), `all_13gram_only` (254 fvn + all 1,095),
    # and `name_dropped_only` (156 fvn + other 3 cats). Each stratum is centered on its OWN triples so primary is invariant!
    strata_by_cat = {
        "clean": clean_by_cat,
        "all_13gram_only": all_by_cat,
        "name_dropped_only": name_dropped_by_cat,
    }

    # 1. Base model
    base_pos, pos_meta = extract_three_positions_fp32(model, uniq_texts, tok, pad_id, dev, blocks=BLOCKS, batch_size=batch_size)
    base_fc_m_all, base_fc_h_all = tr.eval_r2_forced_choice_fp32(model, fc_items_fvn_all, tok, pad_id, dev, batch_size=max(2, batch_size // 2))
    print(
        f"[R1-REP:BASE] Forced-choice far_vs_near clean(n={int(fvn_clean_mask.sum())}) hits={base_fc_h_all[fvn_clean_mask].mean():.4f} "
        f"margin={base_fc_m_all[fvn_clean_mask].mean():+.5f} | all(n={len(fvn_all_items)}) hits={base_fc_h_all.mean():.4f} | pos_meta={pos_meta}",
        flush=True,
    )

    base_scores = {st_k: {} for st_k in strata_by_cat}
    for st_k, by_cat in strata_by_cat.items():
        for pk in ("last_token", "mean_all_tokens", "last_word_token"):
            base_scores[st_k][pk] = {}
            for cat, lst in by_cat.items():
                base_scores[st_k][pk][cat] = {b: _score_triples_from_state_table(base_pos[pk][b], lst, txt_to_idx) for b in BLOCKS}

    arm_keys_all = list(ARMS_STAGE1) + ["posthoc_only_G1_pure_jpl", "posthoc_only_G1_pure_shuf"]
    arm_scores = {
        st_k: {
            pk: {
                cat: {
                    b: {
                        m: {ak: np.zeros((len(SEEDS), len(lst)), dtype=np.float64) for ak in arm_keys_all}
                        for m in ("centered_margin", "centered_hits", "pc1_removed_margin", "pc1_removed_hits")
                    }
                    for b in BLOCKS
                }
                for cat, lst in by_cat.items()
            }
            for pk in ("last_token", "mean_all_tokens", "last_word_token")
        }
        for st_k, by_cat in strata_by_cat.items()
    }
    arm_fc_m_all = {ak: np.zeros((len(SEEDS), len(fc_items_fvn_all)), dtype=np.float64) for ak in arm_keys_all}
    arm_fc_h_all = {ak: np.zeros((len(SEEDS), len(fc_items_fvn_all)), dtype=np.float64) for ak in arm_keys_all}

    # Pre-run band-analysis state dump (outside git, float16): ALL 254 far_vs_near last_token states at blocks 8/14/19/23/27!
    D_stu = int(base_pos["last_token"][BLOCKS[0]].shape[1])
    fvn_states_pack = None
    if save_fvn_states_npz is not None:
        fvn_states_pack = {
            "triple_ids": np.array([it["id"] for it in fvn_all_items], dtype=object),
            "clean_mask": fvn_clean_mask.astype(bool),
            "name_dropped_mask": fvn_ndrop_mask.astype(bool),
            "blocks": np.array(list(BLOCKS), dtype=np.int32),
            "seeds": np.array(list(SEEDS), dtype=np.int32),
        }
        for b in BLOCKS:
            fvn_states_pack[f"base_L{b}"] = _gather_fvn_triple_states_fp16(base_pos["last_token"][b], fvn_all_items, txt_to_idx)
            for ak in arm_keys_all:
                fvn_states_pack[f"{ak}_L{b}"] = np.zeros((len(SEEDS), len(fvn_all_items), 3, D_stu), dtype=np.float16)

    def _record_pos_all_strata(pos_dict, arm_key: str, si: int):
        if fvn_states_pack is not None:
            for b in BLOCKS:
                fvn_states_pack[f"{arm_key}_L{b}"][si] = _gather_fvn_triple_states_fp16(pos_dict["last_token"][b], fvn_all_items, txt_to_idx)
        for st_k, by_cat in strata_by_cat.items():
            for pk in ("last_token", "mean_all_tokens", "last_word_token"):
                for cat, lst in by_cat.items():
                    for b in BLOCKS:
                        sc = _score_triples_from_state_table(pos_dict[pk][b], lst, txt_to_idx)
                        for m_k, arr in sc.items():
                            arm_scores[st_k][pk][cat][b][m_k][arm_key][si] = arr

    wrappers = s1.attach_lora_wrappers(model, rank=16)
    n_guard_checks = 0
    max_guard_diff = 0.0
    try:
        for arm in ARMS_STAGE1:
            for si, sd in enumerate(SEEDS):
                st = torch.load(adapters_dir / f"{arm}_s{sd}.pt", map_location="cpu", weights_only=True)
                b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"R1REP:{arm}_s{sd}")
                n_guard_checks += 1
                max_guard_diff = max(max_guard_diff, float(tg["all_off_max_abs_diff_vs_unwrapped_fp32"]))

                # All-on
                for tag, _li, _, _, w in wrappers:
                    w.scale = float(b_scales[tag])
                    w.enabled = True
                pos_d, _ = extract_three_positions_fp32(model, uniq_texts, tok, pad_id, dev, blocks=BLOCKS, batch_size=batch_size)
                fcm, fch = tr.eval_r2_forced_choice_fp32(model, fc_items_fvn_all, tok, pad_id, dev, batch_size=max(2, batch_size // 2))
                arm_fc_m_all[arm][si] = fcm
                arm_fc_h_all[arm][si] = fch
                _record_pos_all_strata(pos_d, arm, si)

                # Post hoc only_G1_L2_8 for pure_jpl & pure_shuf
                if arm in POSTHOC_ARMS:
                    ph_key = "posthoc_only_G1_pure_jpl" if arm.startswith("pure_jpl") else "posthoc_only_G1_pure_shuf"
                    for tag, li, _, _, w in wrappers:
                        w.scale = float(b_scales[tag])
                        w.enabled = bool(2 <= int(li) <= 8)
                    pos_g1, _ = extract_three_positions_fp32(model, uniq_texts, tok, pad_id, dev, blocks=BLOCKS, batch_size=batch_size)
                    fcm_g1, fch_g1 = tr.eval_r2_forced_choice_fp32(model, fc_items_fvn_all, tok, pad_id, dev, batch_size=max(2, batch_size // 2))
                    arm_fc_m_all[ph_key][si] = fcm_g1
                    arm_fc_h_all[ph_key][si] = fch_g1
                    _record_pos_all_strata(pos_g1, ph_key, si)
                print(f"  [R1-REP DONE] {arm} s{sd} ({time.time()-t0:.1f}s)", flush=True)
    finally:
        s1.detach_lora_wrappers(wrappers)

    if save_fvn_states_npz is not None and fvn_states_pack is not None:
        save_fvn_states_npz.parent.mkdir(parents=True, exist_ok=True)
        tmp_st = save_fvn_states_npz.with_suffix(".tmp.npz")
        np.savez(tmp_st, **fvn_states_pack)
        tmp_st.replace(save_fvn_states_npz)
        print(
            f"[R1-REP:STATES SAVED] {save_fvn_states_npz} ({save_fvn_states_npz.stat().st_size / 1e6:.1f} MB; "
            f"254 far_vs_near x 3 x {D_stu} float16, blocks={list(BLOCKS)})",
            flush=True,
        )

    def _summarize_stratum(st_k: str, seed_offset: int):
        res = {}
        for pi, pk in enumerate(("last_token", "mean_all_tokens", "last_word_token")):
            res[pk] = {}
            for ci, cat in enumerate(("far_vs_near", "far_vs_far", "near_vs_near", "near_vs_far")):
                res[pk][cat] = {}
                for bi, b in enumerate(BLOCKS):
                    res[pk][cat][f"L{b}"] = {
                        m_k: _summarize_arm_contrasts(
                            base_scores[st_k][pk][cat][b][m_k],
                            arm_scores[st_k][pk][cat][b][m_k],
                            seed_base=seed_offset + pi * 10000 + ci * 2000 + bi * 200 + mi * 40,
                        )
                        for mi, m_k in enumerate(("centered_margin", "centered_hits", "pc1_removed_margin", "pc1_removed_hits"))
                    }
        return res

    # Primary clean stratum (identical seeds 70000+ to original script) + pre-declared all_13gram_only & name_dropped_only strata!
    rep_results_clean = _summarize_stratum("clean", seed_offset=70000)
    rep_results_all = _summarize_stratum("all_13gram_only", seed_offset=170000)
    rep_results_ndrop = _summarize_stratum("name_dropped_only", seed_offset=270000)

    # LOCKED PRIMARY ENDPOINT (Item 2d / Item 1a — UNCHANGED): centered margin at L19, last_token, far_vs_near, 98 clean triples
    prim_cell = rep_results_clean["last_token"]["far_vs_near"]["L19"]["centered_margin"]
    jpl_vs_shuf = prim_cell["pure_jpl_minus_shuf"]["item_boot"]
    jpl_vs_ce = prim_cell["pure_jpl_minus_plain_ce_norm054"]["item_boot"]
    replicated = bool(jpl_vs_shuf["sig_gt_0"] and jpl_vs_ce["sig_gt_0"])

    primary_endpoint = {
        "locked_endpoint": "centered_margin | block L19 | last_token | far_vs_near (far-analogy vs near-disanalogy, 98 clean triples)",
        "n_triples_after_leak_audit": audit_summary["clean_by_category"]["far_vs_near"],
        "n_triples_before_leak_audit": audit_summary["total_by_category"]["far_vs_near"],
        "base_centered_margin": prim_cell["base"],
        "pure_jpl_minus_base": prim_cell["minus_base"]["pure_jpl_all4_mega_4d"],
        "pure_jpl_minus_shuf": prim_cell["pure_jpl_minus_shuf"],
        "pure_jpl_minus_plain_ce_norm054": prim_cell["pure_jpl_minus_plain_ce_norm054"],
        "pure_jpl_minus_plain_ce_wt2": prim_cell["pure_jpl_minus_plain_ce_wt2"],
        "locked_rule": "REPLICATED iff pure_jpl - pure_shuf > 0 AND pure_jpl - plain_ce_norm054 > 0 (item-bootstrap 95% CIs excluding 0)",
        "replicated": replicated,
        "verdict": "REPLICATED" if replicated else "NOT_REPLICATED",
    }

    # Item 1c & 1d (PRE-DECLARED SECONDARY): proper-name sensitivity at L19, last_token, centered_margin, far_vs_near
    cell_all_254 = rep_results_all["last_token"]["far_vs_near"]["L19"]["centered_margin"]
    cell_ndrop_156 = rep_results_ndrop["last_token"]["far_vs_near"]["L19"]["centered_margin"]
    stratum_diff_L19 = _summarize_stratum_diff_all_contrasts(
        base_scores["clean"]["last_token"]["far_vs_near"][19]["centered_margin"],
        arm_scores["clean"]["last_token"]["far_vs_near"][19]["centered_margin"],
        base_scores["name_dropped_only"]["last_token"]["far_vs_near"][19]["centered_margin"],
        arm_scores["name_dropped_only"]["last_token"]["far_vs_near"][19]["centered_margin"],
        seed_base=390000,
    )
    shuf_same_sign = bool(stratum_diff_L19["pure_jpl_minus_shuf"]["same_sign"])
    ce_same_sign = bool(stratum_diff_L19["pure_jpl_minus_plain_ce_norm054"]["same_sign"])
    shuf_ci_zero = bool(stratum_diff_L19["pure_jpl_minus_shuf"]["ci_includes_zero"])
    ce_ci_zero = bool(stratum_diff_L19["pure_jpl_minus_plain_ce_norm054"]["ci_includes_zero"])
    rule_did_not_matter = bool(shuf_same_sign and ce_same_sign and shuf_ci_zero and ce_ci_zero)

    pre_declared_proper_name_sensitivity = {
        "amendment": "Pre-run amendment (Referee note on e26b5a8/7430867, Items 1a-1d); committed BEFORE --phase student-gpu started",
        "primary_verdict_unchanged": primary_endpoint["verdict"],
        "i_all_254_far_vs_near_13gram_only": {
            "n_triples": len(all_by_cat["far_vs_near"]),
            "centered_margin_L19_last_token": cell_all_254,
        },
        "ii_name_dropped_156_far_vs_near": {
            "n_triples": len(name_dropped_by_cat["far_vs_near"]),
            "centered_margin_L19_last_token": cell_ndrop_156,
        },
        "iii_clean_98_minus_name_dropped_156_bootstrap": stratum_diff_L19,
        "pre_stated_reading_1d": {
            "name_dropped_agrees_in_sign_with_primary_both_contrasts": bool(shuf_same_sign and ce_same_sign),
            "clean_minus_dropped_ci_includes_0_both_contrasts": bool(shuf_ci_zero and ce_ci_zero),
            "proper_name_rule_did_not_matter": rule_did_not_matter,
            "note": "Verdict (REPLICATED / NOT_REPLICATED) remains strictly the primary's (98 clean triples).",
        },
    }

    def _slice_fc(mask: np.ndarray, seed_m: int, seed_h: int):
        return {
            "n_triples": int(mask.sum()),
            "margin": _summarize_arm_contrasts(base_fc_m_all[mask], {k: v[:, mask] for k, v in arm_fc_m_all.items()}, seed_base=seed_m),
            "hits": _summarize_arm_contrasts(base_fc_h_all[mask], {k: v[:, mask] for k, v in arm_fc_h_all.items()}, seed_base=seed_h),
        }

    fc_secondary = {
        "category": "far_vs_near",
        "n_triples": int(fvn_clean_mask.sum()),
        "margin": _summarize_arm_contrasts(base_fc_m_all[fvn_clean_mask], {k: v[:, fvn_clean_mask] for k, v in arm_fc_m_all.items()}, seed_base=98000),
        "hits": _summarize_arm_contrasts(base_fc_h_all[fvn_clean_mask], {k: v[:, fvn_clean_mask] for k, v in arm_fc_h_all.items()}, seed_base=99000),
        "all_254_13gram_only": _slice_fc(np.ones(len(fvn_all_items), dtype=bool), 198000, 199000),
        "name_dropped_156": _slice_fc(fvn_ndrop_mask, 298000, 299000),
    }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "TEST_R1_REP_ARN_STUDENT",
        "model_id": MODEL_ID,
        "dtype": "float32",
        "gpu_name": gpu_name,
        "all_1095_triples_extracted_pre_run": True,
        "toggle_guard_verified_on_every_load": True,
        "n_toggle_guard_checks": n_guard_checks,
        "max_abs_toggle_guard_diff": float(f"{max_guard_diff:.3e}"),
        "position_extraction_meta": pos_meta,
        "r3_recall_citation": COMMITTED_TEST_R_R3_CITATION,
        "leak_audit": audit_summary,
        "primary_endpoint_locked": primary_endpoint,
        "pre_declared_secondary_proper_name_sensitivity": pre_declared_proper_name_sensitivity,
        "secondary_forced_choice_far_vs_near": fc_secondary,
        "by_position_category_block": rep_results_clean,
        "by_position_category_block_all_13gram_only": rep_results_all,
        "by_position_category_block_name_dropped_only": rep_results_ndrop,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(report, indent=2)
    if len(txt.encode("utf-8")) > 1_800_000:
        txt = json.dumps(report, separators=(",", ":"))
    out_json.write_text(txt)
    print(
        f"\n[R1-REP PRIMARY VERDICT] {primary_endpoint['verdict']} (clean n={primary_endpoint['n_triples_after_leak_audit']}) | "
        f"jpl-shuf={jpl_vs_shuf['diff']:+.6f} {jpl_vs_shuf['ci95']} | "
        f"jpl-ce_norm054={jpl_vs_ce['diff']:+.6f} {jpl_vs_ce['ci95']} | "
        f"all254 jpl-shuf={cell_all_254['pure_jpl_minus_shuf']['item_boot']['diff']:+.6f} | "
        f"ndrop156 jpl-shuf={cell_ndrop_156['pure_jpl_minus_shuf']['item_boot']['diff']:+.6f} | "
        f"saved -> {out_json} in {report['elapsed_sec']}s",
        flush=True,
    )


def run_teachers_mlx(
    arn_csv: Path,
    all4_texts_jsonl: Path,
    out_json: Path,
    save_teacher_raw_npz: Path = None,
    teacher_cache_dir: Path = None,
):
    """Item 2f (Mac MLX) + Referee Notes (b5f228b Item 1; b1866ff/9df44fa/5277cfd Items 1-2; combined Items 15 & 18):
    5 teachers + GPA_5Fam at 30/50/70/85% PLUS Inkling at rule loop-exit visits (v5, v17, v29, v41, v47),
    across ALL FIVE positions (`last_token`, `mean_all_tokens`, `last_word_token`, `gist_read`, `control_read`),
    evaluated in BOTH frames side by side:
      1. `world_myth_pca256` (World Myth train mean subtracted -> PCA-256 -> GPA_5Fam, then centered on ARN subset mean);
      2. `raw_full_D` (raw full-D hidden states centered directly on the ARN subset text mean, matching base student).
    Also extracts base student `Qwen/Qwen3-0.6B` on `gist_read` and `control_read` (L8/L14/L19/L23/L27) and merges
    with committed `last_token / mean_all_tokens / last_word_token` base student tables."""
    import mlx.core as mx
    from mlx_lm import load as mlx_load

    t0 = time.time()
    sys_root = Path(os.environ.get("SYSTEMONE_ROOT", str(SCRIPT_DIR.parents[4].parent)))
    e258_dir = sys_root / "exp258_code_lattice"
    e264_dir = sys_root / "exp264_world_myth_jung"
    spec7d_cache_dir = sys_root / "exp_spec7d_inkling48_cache"
    for p in (str(e258_dir), str(e264_dir), str(SCRIPT_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import extract_and_align_code_lattice as cl  # noqa: E402
    import extract_world_myth_5fam_mlx as e264  # noqa: E402

    INKLING_RULE_VISITS_ALL = (5, 17, 29, 41, 47)
    INKLING_RULE_BY_DEPTH = {30: 17, 50: 29, 70: 41, 85: 47}
    INKLING_OLD_BY_DEPTH = {30: 14, 50: 24, 70: 33, 85: 40}
    GIST_SUFFIX = "\n\nThe moral of this story is"
    CTRL_SUFFIX = "\n\nThe first word of this story is"
    POS_KEYS = ("last_token", "mean_all_tokens", "last_word_token", "gist_read", "control_read")

    audit_summary, clean_by_cat, all_by_cat, name_dropped_by_cat = run_arn_leak_audit(
        arn_csv, all4_texts_jsonl, out_audit_json=None, return_all=True
    )
    uniq_texts = sorted({
        t
        for lst in all_by_cat.values()
        for it in lst
        for t in (it["query"], it["analogy"], it["distractor"])
    })
    txt_to_idx = {t: i for i, t in enumerate(uniq_texts)}
    strata_t = {"clean": clean_by_cat, "all_13gram_only": all_by_cat, "name_dropped_only": name_dropped_by_cat}

    def _extract_model_5pos_mlx(model_path: str, tag_label: str, is_inkling: bool = False, fixed_blocks=None):
        """Extract all 5 positions for one MLX model in 3 clean unpadded passes per text (raw, gist, control)."""
        print(f"[R1-REP:TEACHER] Loading {tag_label} ({model_path})...", flush=True)
        model, tok = mlx_load(model_path)
        layers = cl._find_layers(model)
        layer_ids = {id(blk) for blk in layers}
        n_visits = 48 if is_inkling else len(layers)

        v_to_tags = {}
        capture_tags = []
        if fixed_blocks is not None:
            for b in fixed_blocks:
                tg = f"L{b}"
                capture_tags.append(tg)
                v_to_tags.setdefault(int(b), []).append(tg)
        else:
            d_to_v = {d: max(1, min(n_visits - 2, int(round((d / 100.0) * (n_visits - 1))))) for d in DEPTHS_TEACHER}
            for d in DEPTHS_TEACHER:
                tg = f"d{d}"
                capture_tags.append(tg)
                v_to_tags.setdefault(d_to_v[d], []).append(tg)
            if is_inkling:
                for rv in INKLING_RULE_VISITS_ALL:
                    tg = f"v{rv}"
                    capture_tags.append(tg)
                    v_to_tags.setdefault(rv, []).append(tg)

        rec_buf = {}
        visit_ctr = [0]
        patched = {}
        for blk in layers:
            cls = type(blk)
            if cls not in patched:
                orig = cls.__call__
                patched[cls] = orig

                def make_hook(orig_fn):
                    def hooked(self, *a, **k):
                        out = orig_fn(self, *a, **k)
                        if id(self) in layer_ids:
                            vi = visit_ctr[0]
                            visit_ctr[0] = vi + 1
                            tags_hit = v_to_tags.get(vi)
                            if tags_hit:
                                h = out[0] if isinstance(out, tuple) else out
                                for tg in tags_hit:
                                    rec_buf[tg] = h[0]
                        return out
                    return hooked

                cls.__call__ = make_hook(orig)

        vecs = {tg: {pk: [] for pk in POS_KEYS} for tg in capture_tags}
        n_word_differs = 0
        hf_tok = getattr(tok, "_tokenizer", tok)
        bos_id = getattr(hf_tok, "bos_token_id", None)
        bos_tok_str = getattr(hf_tok, "bos_token", None)
        first_tok_ids = []
        n_began_with_bos = 0
        tok0_ratios = {tg: [] for tg in capture_tags}
        tok0_norms_rec = {tg: [] for tg in capture_tags}
        non0_med_norms_rec = {tg: [] for tg in capture_tags}
        try:
            for idx_t, txt in enumerate(uniq_texts):
                # Pass 1: bare text -> last_token, mean_all_tokens (excl. token 0, Item 28), last_word_token
                ids = tok.encode(txt)[:512]
                if len(ids) < 2:
                    ids = ids + [ids[-1]]
                first_tok_ids.append(int(ids[0]))
                if bos_id is not None and int(ids[0]) == int(bos_id):
                    n_began_with_bos += 1
                wi = _find_last_word_token_idx(ids, tok)
                if wi != len(ids) - 1:
                    n_word_differs += 1
                rec_buf.clear()
                visit_ctr[0] = 0
                _ = model(mx.array([ids], dtype=mx.int32))
                if idx_t == 0:
                    assert visit_ctr[0] == n_visits, f"Expected {n_visits} visits on {tag_label}, got {visit_ctr[0]}"
                arrs = [rec_buf[tg].astype(mx.float32) for tg in capture_tags]
                mx.eval(*arrs)
                for tg, a_mx in zip(capture_tags, arrs):
                    arr = np.asarray(a_mx, dtype=np.float32)
                    vecs[tg]["last_token"].append(arr[-1])
                    # Item 28: exclude token 0 (exact plato_data.py h[1:].mean(axis=0) rule)
                    vecs[tg]["mean_all_tokens"].append(arr[1:].mean(axis=0) if len(arr) >= 2 else arr.mean(axis=0))
                    vecs[tg]["last_word_token"].append(arr[wi])
                    norms = np.linalg.norm(arr.astype(np.float64), axis=1)
                    n0 = float(norms[0])
                    n_med = float(np.median(norms[1:])) if len(norms) >= 2 else float(norms[0])
                    tok0_norms_rec[tg].append(n0)
                    non0_med_norms_rec[tg].append(n_med)
                    tok0_ratios[tg].append(n0 / max(1e-12, n_med))
                rec_buf.clear()

                # Pass 2 & 3: gist_read and control_read (keep full suffix by trimming base text if > 496 tokens)
                for pk_s, suf in (("gist_read", GIST_SUFFIX), ("control_read", CTRL_SUFFIX)):
                    ids_s = tok.encode(txt + suf)
                    if len(ids_s) > 544:
                        ids_s = ids_s[-544:]
                    if len(ids_s) < 2:
                        ids_s = ids_s + [ids_s[-1]]
                    rec_buf.clear()
                    visit_ctr[0] = 0
                    _ = model(mx.array([ids_s], dtype=mx.int32))
                    arrs_s = [rec_buf[tg][-1].astype(mx.float32) for tg in capture_tags]
                    mx.eval(*arrs_s)
                    for tg, a_mx in zip(capture_tags, arrs_s):
                        vecs[tg][pk_s].append(np.asarray(a_mx, dtype=np.float32))
                    rec_buf.clear()

                if (idx_t + 1) % 300 == 0 or (idx_t + 1) == len(uniq_texts):
                    print(f"  [{tag_label}] {idx_t+1}/{len(uniq_texts)} (5 pos)", flush=True)
        finally:
            for cls, orig in patched.items():
                cls.__call__ = orig

        packed = {tg: {pk: np.stack(vecs[tg][pk], axis=0) for pk in POS_KEYS} for tg in capture_tags}
        # Item 41b: Assert finiteness on every extracted matrix before any saving or scoring
        for tg in capture_tags:
            for pk in POS_KEYS:
                arr_chk = packed[tg][pk]
                if not np.isfinite(arr_chk).all():
                    raise ValueError(
                        f"[ITEM41:NON_FINITE] Extracted matrix non-finite: model={tag_label} tag={tg} pos={pk} "
                        f"shape={arr_chk.shape} nan={int(np.isnan(arr_chk).sum())} inf={int(np.isinf(arr_chk).sum())}"
                    )
        tok0_stats = {}
        for tg in capture_tags:
            rs = np.asarray(tok0_ratios[tg], dtype=np.float64)
            n0s = np.asarray(tok0_norms_rec[tg], dtype=np.float64)
            nms = np.asarray(non0_med_norms_rec[tg], dtype=np.float64)
            tok0_stats[tg] = {
                "median_tok0_norm_over_median_non0_norm": round(float(np.median(rs)), 4),
                "p95_tok0_norm_over_median_non0_norm": round(float(np.percentile(rs, 95)), 4),
                "max_tok0_norm_over_median_non0_norm": round(float(np.max(rs)), 4),
                "median_tok0_norm": round(float(np.median(n0s)), 4),
                "median_non0_norm": round(float(np.median(nms)), 4),
            }
        del model, tok
        mx.clear_cache()
        gc.collect()
        return packed, {
            "n_unique_texts": len(uniq_texts),
            "n_last_word_differs_from_last_token": int(n_word_differs),
            "mean_all_tokens_rule": "arr[1:].mean(axis=0) (excludes token 0, matching plato_data.py)",
            "tokenizer_bos_token_id": int(bos_id) if bos_id is not None else None,
            "tokenizer_bos_token": str(bos_tok_str) if bos_tok_str is not None else None,
            "first_token_id_first5": first_tok_ids[:5],
            "n_unique_first_token_ids": int(len(set(first_tok_ids))),
            "n_texts_began_with_bos": int(n_began_with_bos),
            "began_with_bos": bool(bos_id is not None and n_began_with_bos == len(uniq_texts)),
            "tok0_norm_over_median_norm_by_tag": tok0_stats,
        }

    def _extract_or_load_model_5pos(model_path: str, tag_label: str, is_inkling: bool = False, fixed_blocks=None):
        if teacher_cache_dir is not None:
            teacher_cache_dir.mkdir(parents=True, exist_ok=True)
            c_npz = teacher_cache_dir / f"r1_rep_5pos_{tag_label}.npz"
            c_meta = teacher_cache_dir / f"r1_rep_5pos_{tag_label}_meta.json"
            if c_npz.exists() and c_meta.exists():
                meta_d = json.loads(c_meta.read_text())
                if meta_d.get("n_unique_texts") == len(uniq_texts) and meta_d.get("mean_all_tokens_rule", "").startswith("arr[1:]"):
                    print(f"[R1-REP:TEACHER CACHE HIT] {tag_label} ({c_npz.name})", flush=True)
                    d_arr = np.load(c_npz)
                    pkd_out = {}
                    for k_arr in d_arr.files:
                        tg_k, pk_k = k_arr.split("__", 1)
                        pkd_out.setdefault(tg_k, {})[pk_k] = d_arr[k_arr].astype(np.float32)
                    return pkd_out, meta_d
        pkd_out, meta_d = _extract_model_5pos_mlx(model_path, tag_label, is_inkling=is_inkling, fixed_blocks=fixed_blocks)
        if teacher_cache_dir is not None:
            c_npz = teacher_cache_dir / f"r1_rep_5pos_{tag_label}.npz"
            c_meta = teacher_cache_dir / f"r1_rep_5pos_{tag_label}_meta.json"
            flat = {f"{tg_k}__{pk_k}": arr.astype(np.float32) for tg_k, d_pk in pkd_out.items() for pk_k, arr in d_pk.items()}
            tmp_c = c_npz.with_suffix(".tmp.npz")
            np.savez(tmp_c, **flat)
            tmp_c.replace(c_npz)
            c_meta.write_text(json.dumps(meta_d, indent=2))
            print(f"[R1-REP:TEACHER CACHED] {tag_label} -> {c_npz.name} ({c_npz.stat().st_size / 1e6:.1f} MB)", flush=True)
        return pkd_out, meta_d

    raw_by_t = {tn: {d: {} for d in DEPTHS_TEACHER} for tn in TEACHERS_5}
    ink_rule_raw = {v: {} for v in INKLING_RULE_VISITS_ALL}
    teacher_pos_meta = {}
    for tn in TEACHERS_5:
        pkd, pmeta = _extract_or_load_model_5pos(e264.MODEL_SPECS[tn], tn, is_inkling=(tn == "inkling2_mini"))
        teacher_pos_meta[tn] = pmeta
        for d in DEPTHS_TEACHER:
            raw_by_t[tn][d] = pkd[f"d{d}"]
        if tn == "inkling2_mini":
            for rv in INKLING_RULE_VISITS_ALL:
                ink_rule_raw[rv] = pkd[f"v{rv}"]

    # Base student Qwen3-0.6B gist_read & control_read at blocks 8/14/19/23/27 (Item 15)
    stu_pkd, stu_pmeta = _extract_or_load_model_5pos("Qwen/Qwen3-0.6B", "base_student_qwen06b", is_inkling=False, fixed_blocks=BLOCKS)
    teacher_pos_meta["base_student_qwen06b"] = stu_pmeta

    # Pre-run band-analysis + loop-exit teacher raw state dump (outside git, float16, BEFORE any projection!)
    if save_teacher_raw_npz is not None:
        fvn_all_items = all_by_cat["far_vs_near"]
        t_pack = {
            "triple_ids": np.array([it["id"] for it in fvn_all_items], dtype=object),
            "clean_mask": np.array([bool(it["is_clean"]) for it in fvn_all_items], dtype=bool),
            "name_dropped_mask": np.array([bool(it["hit_proper_name"] and not it["hit_13gram"]) for it in fvn_all_items], dtype=bool),
            "depths": np.array(list(DEPTHS_TEACHER), dtype=np.int32),
            "inkling_rule_visits": np.array(list(INKLING_RULE_VISITS_ALL), dtype=np.int32),
        }
        for tn in TEACHERS_5:
            for d in DEPTHS_TEACHER:
                t_pack[f"{tn}_d{d}"] = _gather_fvn_triple_states_fp16(raw_by_t[tn][d]["last_token"], fvn_all_items, txt_to_idx)
        for rv in INKLING_RULE_VISITS_ALL:
            t_pack[f"inkling2_mini_loop_exit_v{rv}"] = _gather_fvn_triple_states_fp16(
                ink_rule_raw[rv]["last_token"], fvn_all_items, txt_to_idx
            )
        save_teacher_raw_npz.parent.mkdir(parents=True, exist_ok=True)
        tmp_tp = save_teacher_raw_npz.with_suffix(".tmp.npz")
        np.savez(tmp_tp, **t_pack)
        tmp_tp.replace(save_teacher_raw_npz)
        print(f"[R1-REP:TEACHER RAW STATES SAVED] {save_teacher_raw_npz} ({save_teacher_raw_npz.stat().st_size / 1e6:.1f} MB)", flush=True)

    def _fit_pca256(Xtr_64: np.ndarray):
        mu = Xtr_64.mean(axis=0, keepdims=True)
        Xc = Xtr_64 - mu
        cov = (Xc.T @ Xc) / float(len(Xc))
        vals, vecs = np.linalg.eigh(cov)
        V = vecs[:, np.argsort(vals)[::-1][:256]]
        Ztr = Xc @ V
        rms = max(1e-12, float(np.sqrt(np.mean(Ztr ** 2))))
        Ztr /= rms
        return Ztr, (mu, V, rms)

    svd_fallback_events = []
    # Track Item 41c cell-level SVD fallback / >5x-median flags keyed by (frame, depth_or_block, pos, source_or_model)
    cell_svd_flags = {}

    def _score_src_mats(
        src_mats: dict,
        seed_base: int,
        return_per_item: bool = False,
        frame_tag: str = "unspecified",
        depth_or_blk: str = "unspecified",
        pos_tag: str = "unspecified",
        model_override: str = None,
    ):
        by_stratum_out = {}
        per_item = {} if return_per_item else None
        for st_k, by_cat_s in strata_t.items():
            by_cat_out = {}
            for cat in ("far_vs_near", "far_vs_far", "near_vs_near", "near_vs_far"):
                lst = by_cat_s[cat]
                by_src = {}
                for sname, mat in src_mats.items():
                    if model_override is not None:
                        m_lbl, d_lbl = model_override, sname
                    else:
                        m_lbl, d_lbl = sname, depth_or_blk
                    mat_name = f"model={m_lbl}|frame={frame_tag}|pos={pos_tag}|depth_or_block={d_lbl}|stratum={st_k}|cat={cat}"
                    n_ev_before = len(svd_fallback_events)
                    sc = _score_triples_from_state_table(
                        mat, lst, txt_to_idx, matrix_name=mat_name, svd_fallback_events=svd_fallback_events
                    )
                    if len(svd_fallback_events) > n_ev_before:
                        ev_new = svd_fallback_events[-1]
                        ev_new.update({
                            "model": m_lbl,
                            "frame": frame_tag,
                            "position": pos_tag,
                            "depth_or_block": d_lbl,
                            "stratum": st_k,
                            "category": cat,
                        })
                        ck = (frame_tag, d_lbl, pos_tag, m_lbl)
                        prev = cell_svd_flags.get(ck, {"svd_fallback_triggered": False, "not_interpreted_gt5x": False, "events": []})
                        prev["svd_fallback_triggered"] = True
                        if ev_new["not_interpreted_gt5x"]:
                            prev["not_interpreted_gt5x"] = True
                        prev["events"].append(ev_new)
                        cell_svd_flags[ck] = prev
                    by_src[sname] = {
                        "centered_margin": tr.paired_item_boot_ci(sc["centered_margin"], None, seed=seed_base + 1000),
                        "centered_hits": tr.paired_item_boot_ci(sc["centered_hits"], None, seed=seed_base + 2000),
                        "pc1_removed_margin": tr.paired_item_boot_ci(sc["pc1_removed_margin"], None, seed=seed_base + 3000),
                        "pc1_removed_hits": tr.paired_item_boot_ci(sc["pc1_removed_hits"], None, seed=seed_base + 4000),
                    }
                    if return_per_item:
                        per_item[(st_k, cat, sname)] = sc["centered_margin"]
                by_cat_out[cat] = by_src
            by_stratum_out[st_k] = by_cat_out
        return (by_stratum_out, per_item) if return_per_item else by_stratum_out

    # 1. Primary Frame A (`world_myth_pca256`) + Frame B (`raw_full_D`, Item 18) across ALL 5 teachers x 4 depths x 5 positions
    wm_raw = {tn: np.load(e264_dir / "cache" / f"raw_world_myth_{tn}.npz") for tn in TEACHERS_5}
    n_tr_pass = len(wm_raw[TEACHERS_5[0]]["tr_ok"])
    tr_k = np.array(
        [
            all(
                bool(wm_raw[tn]["tr_ok"][i])
                and int(wm_raw[tn]["tr_cnt"][i]) > 0
                and int(wm_raw[tn]["tr_cnt"][i]) == int(wm_raw[TEACHERS_5[0]]["tr_cnt"][i])
                for tn in TEACHERS_5
            )
            for i in range(n_tr_pass)
        ],
        dtype=bool,
    )
    by_depth = {}
    by_depth_raw_fullD = {}
    gist_vs_ctrl_fvf = {"world_myth_pca256": {}, "raw_full_D": {}, "base_student_raw_full_D": {}}
    for d in DEPTHS_TEACHER:
        pca_params = {}
        Z_wm_tr = []
        for tn in TEACHERS_5:
            Xtr = cl._slice_keep(wm_raw[tn][f"tr_pts_{d}"], wm_raw[tn]["tr_cnt"], wm_raw[tn]["tr_ok"], tr_k).astype(np.float64)
            Ztr, params = _fit_pca256(Xtr)
            pca_params[tn] = params
            Z_wm_tr.append(Ztr)
        assert len({z.shape[0] for z in Z_wm_tr}) == 1, f"Teacher train rows misaligned at d={d}: {[z.shape for z in Z_wm_tr]}"

        by_pos_pca, by_pos_raw = {}, {}
        pi_pca_gist, pi_pca_ctrl = {}, {}
        pi_raw_gist, pi_raw_ctrl = {}, {}
        for pk in POS_KEYS:
            Z_arn = []
            raw_mats = {}
            for tn in TEACHERS_5:
                mu, V, rms = pca_params[tn]
                Xr = raw_by_t[tn][d][pk].astype(np.float64)
                raw_mats[tn] = Xr
                Z_arn.append(((Xr - mu) @ V) / rms)
            _, gpa_arn = cl.gpa_consensus(Z_wm_tr, Z_arn, n_iters=10)
            src_pca = {tn: Z_arn[i] for i, tn in enumerate(TEACHERS_5)}
            src_pca["GPA_5Fam"] = gpa_arn
            need_pi = pk in ("gist_read", "control_read")
            res_p = _score_src_mats(
                src_pca, seed_base=80000 + d, return_per_item=need_pi,
                frame_tag="world_myth_pca256", depth_or_blk=f"depth_{d}", pos_tag=pk,
            )
            res_r = _score_src_mats(
                raw_mats, seed_base=85000 + d, return_per_item=need_pi,
                frame_tag="raw_full_D", depth_or_blk=f"depth_{d}", pos_tag=pk,
            )
            if need_pi:
                by_pos_pca[pk], pi_p = res_p
                by_pos_raw[pk], pi_r = res_r
                if pk == "gist_read":
                    pi_pca_gist, pi_raw_gist = pi_p, pi_r
                else:
                    pi_pca_ctrl, pi_raw_ctrl = pi_p, pi_r
            else:
                by_pos_pca[pk] = res_p
                by_pos_raw[pk] = res_r
        by_depth[f"depth_{d}"] = by_pos_pca
        by_depth_raw_fullD[f"depth_{d}"] = by_pos_raw

        # Paired gist_read - control_read on far_vs_far (Item 15 pre-stated question)
        gist_vs_ctrl_fvf["world_myth_pca256"][f"depth_{d}"] = {}
        gist_vs_ctrl_fvf["raw_full_D"][f"depth_{d}"] = {}
        for st_k in ("all_13gram_only", "clean"):
            gist_vs_ctrl_fvf["world_myth_pca256"][f"depth_{d}"][st_k] = {
                sn: tr.paired_item_boot_ci(pi_pca_gist[(st_k, "far_vs_far", sn)], pi_pca_ctrl[(st_k, "far_vs_far", sn)], seed=88000 + d)
                for sn in list(TEACHERS_5) + ["GPA_5Fam"]
            }
            gist_vs_ctrl_fvf["raw_full_D"][f"depth_{d}"][st_k] = {
                sn: tr.paired_item_boot_ci(pi_raw_gist[(st_k, "far_vs_far", sn)], pi_raw_ctrl[(st_k, "far_vs_far", sn)], seed=89000 + d)
                for sn in TEACHERS_5
            }

    # 2. Inkling loop-exit vs. old-mapping comparison on Spec 7d WM-600 PCA-256 AND raw_full_D (all 5 positions)
    ink_loop_exit_section = {"available": False}
    ink48_npz = spec7d_cache_dir / "inkling2_mini_48visits_wm600_ev380.npz"
    if ink48_npz.exists():
        import run_exploratory_spec7d_inkling_48visit_depth_map_mlx_cpu as s7d  # noqa: E402
        tr_rows_s7d, _ev_rows_s7d, chosen_tr, _ev_aligned, s7d_meta = s7d.build_subset_manifest()
        ink_d = np.load(ink48_npz)
        tr_ok_sub = ink_d["tr_ok"].astype(bool)
        tr_keep_600 = np.zeros(len(tr_rows_s7d), dtype=bool)
        for ii, ridx in enumerate(chosen_tr):
            if tr_ok_sub[ii]:
                tr_keep_600[ridx] = True
        ink_tr_48 = ink_d["tr_48"]

        by_depth_sub600 = {}
        for d in DEPTHS_TEACHER:
            rv = INKLING_RULE_BY_DEPTH[d]
            ov = INKLING_OLD_BY_DEPTH[d]
            Z_wm_other, pca_other = {}, {}
            for tn in TEACHERS_5:
                if tn == "inkling2_mini":
                    continue
                Xtr = cl._slice_keep(wm_raw[tn][f"tr_pts_{d}"], wm_raw[tn]["tr_cnt"], wm_raw[tn]["tr_ok"], tr_keep_600).astype(np.float64)
                Ztr, params = _fit_pca256(Xtr)
                Z_wm_other[tn], pca_other[tn] = Ztr, params
            Z_ink_old_tr, pca_ink_old = _fit_pca256(ink_tr_48[ov].astype(np.float64))
            Z_ink_rule_tr, pca_ink_rule = _fit_pca256(ink_tr_48[rv].astype(np.float64))
            assert Z_ink_old_tr.shape[0] == Z_wm_other["llama31_8b"].shape[0]

            by_pos_sub = {}
            for pk in POS_KEYS:
                Z_arn_old, Z_arn_rule, Z_tr_old_list, Z_tr_rule_list = [], [], [], []
                for tn in TEACHERS_5:
                    if tn == "inkling2_mini":
                        mu_o, V_o, r_o = pca_ink_old
                        mu_r, V_r, r_r = pca_ink_rule
                        Z_arn_old.append(((raw_by_t["inkling2_mini"][d][pk].astype(np.float64) - mu_o) @ V_o) / r_o)
                        Z_arn_rule.append(((ink_rule_raw[rv][pk].astype(np.float64) - mu_r) @ V_r) / r_r)
                        Z_tr_old_list.append(Z_ink_old_tr)
                        Z_tr_rule_list.append(Z_ink_rule_tr)
                    else:
                        mu, V, rms = pca_other[tn]
                        za = ((raw_by_t[tn][d][pk].astype(np.float64) - mu) @ V) / rms
                        Z_arn_old.append(za)
                        Z_arn_rule.append(za)
                        Z_tr_old_list.append(Z_wm_other[tn])
                        Z_tr_rule_list.append(Z_wm_other[tn])
                _, gpa_old_600 = cl.gpa_consensus(Z_tr_old_list, Z_arn_old, n_iters=10)
                _, gpa_rule_600 = cl.gpa_consensus(Z_tr_rule_list, Z_arn_rule, n_iters=10)
                idx_ink = TEACHERS_5.index("inkling2_mini")
                src_sub_pca = {
                    "inkling2_mini_old_pca256": Z_arn_old[idx_ink],
                    "inkling2_mini_loop_exit_pca256": Z_arn_rule[idx_ink],
                    "GPA_5Fam_old_wm600": gpa_old_600,
                    "GPA_5Fam_loop_exit_wm600": gpa_rule_600,
                }
                src_sub_raw = {
                    "inkling2_mini_old_raw_fullD": raw_by_t["inkling2_mini"][d][pk].astype(np.float64),
                    "inkling2_mini_loop_exit_raw_fullD": ink_rule_raw[rv][pk].astype(np.float64),
                }
                sc_sub_p = _score_src_mats(
                    src_sub_pca, seed_base=90000 + d,
                    frame_tag="world_myth_pca256", depth_or_blk=f"depth_{d}", pos_tag=pk,
                )
                sc_sub_r = _score_src_mats(
                    src_sub_raw, seed_base=90000 + d,
                    frame_tag="raw_full_D", depth_or_blk=f"depth_{d}", pos_tag=pk,
                )
                by_pos_sub[pk] = {
                    st_k: {
                        cat: {**sc_sub_p[st_k][cat], **sc_sub_r[st_k][cat]}
                        for cat in ("far_vs_near", "far_vs_far", "near_vs_near", "near_vs_far")
                    }
                    for st_k in strata_t
                }
            by_depth_sub600[f"depth_{d}"] = {"old_visit": ov, "rule_visit": rv, "by_position": by_pos_sub}

        _, pca_v5 = _fit_pca256(ink_tr_48[5].astype(np.float64))
        v5_out = {}
        for pk in POS_KEYS:
            mu5, V5, r5 = pca_v5
            z5 = ((ink_rule_raw[5][pk].astype(np.float64) - mu5) @ V5) / r5
            v5_p = _score_src_mats(
                {"inkling2_mini_loop_exit_v5_pca256": z5},
                seed_base=90015, frame_tag="world_myth_pca256", depth_or_blk="depth_15_v5", pos_tag=pk,
            )
            v5_r = _score_src_mats(
                {"inkling2_mini_loop_exit_v5_raw_fullD": ink_rule_raw[5][pk].astype(np.float64)},
                seed_base=90015, frame_tag="raw_full_D", depth_or_blk="depth_15_v5", pos_tag=pk,
            )
            v5_out[pk] = {
                st_k: {
                    cat: {**v5_p[st_k][cat], **v5_r[st_k][cat]}
                    for cat in ("far_vs_near", "far_vs_far", "near_vs_near", "near_vs_far")
                }
                for st_k in strata_t
            }
        ink_loop_exit_section = {
            "available": True,
            "wm600_subset_meta": s7d_meta,
            "rule_mapping": {"15": 5, "30": 17, "50": 29, "70": 41, "85": 47},
            "old_mapping": {"30": 14, "50": 24, "70": 33, "85": 40},
            "by_depth_wm600": by_depth_sub600,
            "prelude_exit_v5_depth_15": v5_out,
        }

    # 3. Base student Qwen3-0.6B reference across ALL 5 positions (committed FP32 for 3 bare pos + MLX for gist/control)
    base_student_ref = {st_k: {pk: {} for pk in POS_KEYS} for st_k in ("clean", "all_13gram_only", "name_dropped_only")}
    stu_rep_path = JPL_V4 / "exploratory_test_r1_rep_arn_student_report.json"
    if stu_rep_path.exists():
        srep = json.loads(stu_rep_path.read_text())
        for st_label, rkey in (
            ("clean", "by_position_category_block"),
            ("all_13gram_only", "by_position_category_block_all_13gram_only"),
            ("name_dropped_only", "by_position_category_block_name_dropped_only"),
        ):
            for pk in ("last_token", "mean_all_tokens", "last_word_token"):
                for cat in ("far_vs_near", "far_vs_far", "near_vs_near", "near_vs_far"):
                    base_student_ref[st_label][pk][cat] = {
                        blk: {
                            "centered_margin": srep[rkey][pk][cat][blk]["centered_margin"]["base"],
                            "centered_hits": srep[rkey][pk][cat][blk]["centered_hits"]["base"],
                        }
                        for blk in ("L8", "L14", "L19", "L23", "L27")
                    }
    # Score newly extracted base student gist_read & control_read (raw full-D, ARN text mean subtracted)
    stu_pi_gist, stu_pi_ctrl = {}, {}
    for pk in ("gist_read", "control_read"):
        stu_mats = {f"L{b}": stu_pkd[f"L{b}"][pk].astype(np.float64) for b in BLOCKS}
        st_scored, st_pi = _score_src_mats(
            stu_mats, seed_base=95000 if pk == "gist_read" else 96000, return_per_item=True,
            frame_tag="raw_full_D", depth_or_blk="block", pos_tag=pk, model_override="base_student_qwen06b",
        )
        if pk == "gist_read":
            stu_pi_gist = st_pi
        else:
            stu_pi_ctrl = st_pi
        for st_label in ("clean", "all_13gram_only", "name_dropped_only"):
            for cat in ("far_vs_near", "far_vs_far", "near_vs_near", "near_vs_far"):
                base_student_ref[st_label][pk][cat] = {
                    f"L{b}": {
                        "centered_margin": st_scored[st_label][cat][f"L{b}"]["centered_margin"],
                        "centered_hits": st_scored[st_label][cat][f"L{b}"]["centered_hits"],
                    }
                    for b in BLOCKS
                }
    for st_k in ("all_13gram_only", "clean"):
        gist_vs_ctrl_fvf["base_student_raw_full_D"][st_k] = {
            f"L{b}": tr.paired_item_boot_ci(stu_pi_gist[(st_k, "far_vs_far", f"L{b}")], stu_pi_ctrl[(st_k, "far_vs_far", f"L{b}")], seed=97000 + b)
            for b in BLOCKS
        }

    # Item 29 (POST HOC): base student Qwen3-0.6B tok0_norm/median_norm + mean_all_tokens EXCLUDING token 0 beside committed mean_all_tokens
    stu_mean_excl0_mats = {f"L{b}": stu_pkd[f"L{b}"]["mean_all_tokens"].astype(np.float64) for b in BLOCKS}
    stu_mean_excl0_scored = _score_src_mats(
        stu_mean_excl0_mats, seed_base=98000, return_per_item=False,
        frame_tag="raw_full_D_posthoc_excl_tok0", depth_or_blk="block", pos_tag="mean_all_tokens", model_override="base_student_qwen06b",
    )
    item29_base_student_posthoc = {
        "label": "POST_HOC (Item 29)",
        "model": "Qwen/Qwen3-0.6B (mlx_bf16_cast_fp32)",
        "tok0_norm_over_median_norm_by_block": stu_pmeta["tok0_norm_over_median_norm_by_tag"],
        "began_with_bos": stu_pmeta["began_with_bos"],
        "tokenizer_bos_token_id": stu_pmeta["tokenizer_bos_token_id"],
        "mean_all_tokens_excl_tok0_vs_committed_incl_tok0": {},
    }
    for st_label in ("clean", "all_13gram_only"):
        item29_base_student_posthoc["mean_all_tokens_excl_tok0_vs_committed_incl_tok0"][st_label] = {}
        for cat in ("far_vs_near", "far_vs_far", "near_vs_near", "near_vs_far"):
            item29_base_student_posthoc["mean_all_tokens_excl_tok0_vs_committed_incl_tok0"][st_label][cat] = {}
            for b in BLOCKS:
                blk = f"L{b}"
                item29_base_student_posthoc["mean_all_tokens_excl_tok0_vs_committed_incl_tok0"][st_label][cat][blk] = {
                    "excl_tok0_posthoc_margin": stu_mean_excl0_scored[st_label][cat][blk]["centered_margin"],
                    "excl_tok0_posthoc_hits": stu_mean_excl0_scored[st_label][cat][blk]["centered_hits"],
                    "committed_incl_tok0_margin": base_student_ref[st_label]["mean_all_tokens"].get(cat, {}).get(blk, {}).get("centered_margin"),
                    "committed_incl_tok0_hits": base_student_ref[st_label]["mean_all_tokens"].get(cat, {}).get(blk, {}).get("centered_hits"),
                }

    # 4. Pre-stated Instrument Check on near_vs_far in BOTH frames (Item 2 + Item 15 + Item 18 + Item 41c)
    def _attach_item41_flags(row: dict, ck: tuple) -> dict:
        fl = cell_svd_flags.get(ck)
        triggered = bool(fl and fl["svd_fallback_triggered"])
        not_interp = bool(fl and fl["not_interpreted_gt5x"])
        row["svd_fallback_triggered"] = triggered
        row["not_interpreted"] = not_interp
        row["interpretation_status"] = "not interpreted" if not_interp else "ok"
        if not_interp:
            row["passes_instrument_check"] = False
            row["not_interpreted_reason"] = (
                "SVD fallback matrix had >0 rows above 5x median norm (applies to both centered margin and PC1-removed margin)"
            )
        return row

    stu_inst_table = []
    for pk in POS_KEYS:
        for blk in ("L8", "L14", "L19", "L23", "L27"):
            m_all = base_student_ref["all_13gram_only"][pk]["near_vs_far"][blk]["centered_margin"]
            h_all = base_student_ref["all_13gram_only"][pk]["near_vs_far"][blk]["centered_hits"]
            m_cln = base_student_ref["clean"][pk]["near_vs_far"][blk]["centered_margin"]
            h_cln = base_student_ref["clean"][pk]["near_vs_far"][blk]["centered_hits"]
            stu_inst_table.append(_attach_item41_flags({
                "model": "base_student_qwen06b",
                "frame": "raw_full_D",
                "block": blk,
                "position": pk,
                "all294_margin": m_all["diff"],
                "all294_ci95": m_all["ci95"],
                "all294_hits": h_all["diff"],
                "clean84_margin": m_cln["diff"],
                "clean84_ci95": m_cln["ci95"],
                "clean84_hits": h_cln["diff"],
                "passes_instrument_check": bool(m_all["sig_gt_0"] and h_all["diff"] >= 0.70),
            }, ("raw_full_D", blk, pk, "base_student_qwen06b")))

    teacher_inst_pca256 = []
    teacher_inst_raw_fullD = []
    for d in DEPTHS_TEACHER:
        for pk in POS_KEYS:
            for sname in list(TEACHERS_5) + ["GPA_5Fam"]:
                m_all = by_depth[f"depth_{d}"][pk]["all_13gram_only"]["near_vs_far"][sname]["centered_margin"]
                h_all = by_depth[f"depth_{d}"][pk]["all_13gram_only"]["near_vs_far"][sname]["centered_hits"]
                m_cln = by_depth[f"depth_{d}"][pk]["clean"]["near_vs_far"][sname]["centered_margin"]
                h_cln = by_depth[f"depth_{d}"][pk]["clean"]["near_vs_far"][sname]["centered_hits"]
                teacher_inst_pca256.append(_attach_item41_flags({
                    "source": sname,
                    "frame": "world_myth_pca256",
                    "mapping": "full_wm_old_linear",
                    "depth_pct": int(d),
                    "position": pk,
                    "all294_margin": m_all["diff"],
                    "all294_ci95": m_all["ci95"],
                    "all294_hits": h_all["diff"],
                    "clean84_margin": m_cln["diff"],
                    "clean84_ci95": m_cln["ci95"],
                    "clean84_hits": h_cln["diff"],
                    "passes_instrument_check": bool(m_all["sig_gt_0"] and h_all["diff"] >= 0.70),
                }, ("world_myth_pca256", f"depth_{d}", pk, sname)))
            for sname in TEACHERS_5:
                m_all = by_depth_raw_fullD[f"depth_{d}"][pk]["all_13gram_only"]["near_vs_far"][sname]["centered_margin"]
                h_all = by_depth_raw_fullD[f"depth_{d}"][pk]["all_13gram_only"]["near_vs_far"][sname]["centered_hits"]
                m_cln = by_depth_raw_fullD[f"depth_{d}"][pk]["clean"]["near_vs_far"][sname]["centered_margin"]
                h_cln = by_depth_raw_fullD[f"depth_{d}"][pk]["clean"]["near_vs_far"][sname]["centered_hits"]
                teacher_inst_raw_fullD.append(_attach_item41_flags({
                    "source": sname,
                    "frame": "raw_full_D",
                    "mapping": "old_linear",
                    "depth_pct": int(d),
                    "position": pk,
                    "all294_margin": m_all["diff"],
                    "all294_ci95": m_all["ci95"],
                    "all294_hits": h_all["diff"],
                    "clean84_margin": m_cln["diff"],
                    "clean84_ci95": m_cln["ci95"],
                    "clean84_hits": h_cln["diff"],
                    "passes_instrument_check": bool(m_all["sig_gt_0"] and h_all["diff"] >= 0.70),
                }, ("raw_full_D", f"depth_{d}", pk, sname)))
            if ink_loop_exit_section.get("available"):
                sub_pos = ink_loop_exit_section["by_depth_wm600"][f"depth_{d}"]["by_position"][pk]
                for sname in ("inkling2_mini_loop_exit_pca256", "GPA_5Fam_loop_exit_wm600"):
                    m_all = sub_pos["all_13gram_only"]["near_vs_far"][sname]["centered_margin"]
                    h_all = sub_pos["all_13gram_only"]["near_vs_far"][sname]["centered_hits"]
                    m_cln = sub_pos["clean"]["near_vs_far"][sname]["centered_margin"]
                    h_cln = sub_pos["clean"]["near_vs_far"][sname]["centered_hits"]
                    teacher_inst_pca256.append(_attach_item41_flags({
                        "source": sname,
                        "frame": "world_myth_pca256",
                        "mapping": f"wm600_rule_v{INKLING_RULE_BY_DEPTH[d]}",
                        "depth_pct": int(d),
                        "position": pk,
                        "all294_margin": m_all["diff"],
                        "all294_ci95": m_all["ci95"],
                        "all294_hits": h_all["diff"],
                        "clean84_margin": m_cln["diff"],
                        "clean84_ci95": m_cln["ci95"],
                        "clean84_hits": h_cln["diff"],
                        "passes_instrument_check": bool(m_all["sig_gt_0"] and h_all["diff"] >= 0.70),
                    }, ("world_myth_pca256", f"depth_{d}", pk, sname)))
                m_all = sub_pos["all_13gram_only"]["near_vs_far"]["inkling2_mini_loop_exit_raw_fullD"]["centered_margin"]
                h_all = sub_pos["all_13gram_only"]["near_vs_far"]["inkling2_mini_loop_exit_raw_fullD"]["centered_hits"]
                m_cln = sub_pos["clean"]["near_vs_far"]["inkling2_mini_loop_exit_raw_fullD"]["centered_margin"]
                h_cln = sub_pos["clean"]["near_vs_far"]["inkling2_mini_loop_exit_raw_fullD"]["centered_hits"]
                teacher_inst_raw_fullD.append(_attach_item41_flags({
                    "source": "inkling2_mini_loop_exit_raw_fullD",
                    "frame": "raw_full_D",
                    "mapping": f"rule_v{INKLING_RULE_BY_DEPTH[d]}",
                    "depth_pct": int(d),
                    "position": pk,
                    "all294_margin": m_all["diff"],
                    "all294_ci95": m_all["ci95"],
                    "all294_hits": h_all["diff"],
                    "clean84_margin": m_cln["diff"],
                    "clean84_ci95": m_cln["ci95"],
                    "clean84_hits": h_cln["diff"],
                    "passes_instrument_check": bool(m_all["sig_gt_0"] and h_all["diff"] >= 0.70),
                }, ("raw_full_D", f"depth_{d}", pk, "inkling2_mini_loop_exit_raw_fullD")))

    pass_pca = [r for r in teacher_inst_pca256 if r["passes_instrument_check"]]
    pass_raw = [r for r in teacher_inst_raw_fullD if r["passes_instrument_check"]]
    pass_stu = [r for r in stu_inst_table if r["passes_instrument_check"]]
    if pass_pca and pass_raw:
        inst_verdict = "PASSES_IN_BOTH_RAW_FULL_D_AND_PCA256"
    elif pass_raw and not pass_pca:
        inst_verdict = "PASSES_IN_RAW_FULL_D_ONLY_TARGET_FRAME_DROPS_ARN_SIGNAL"
    elif pass_pca and not pass_raw:
        inst_verdict = "PASSES_IN_PCA256_ONLY"
    else:
        inst_verdict = "cosine-margin instrument not valid on ARN at these read positions"

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "TEST_R1_REP_ARN_TEACHERS_256D_AND_RAW_FULLD_5POS",
        "projection_frame": "frozen_train_only_world_myth_exp264_pca256_and_gpa5fam_plus_raw_full_D",
        "mean_subtraction_statement": {
            "world_myth_pca256_frame": (
                "Frozen World Myth (exp264) training mean subtracted before projecting onto World Myth top-256 PCs "
                "and RMS-1 scaling (GPA_5Fam fitted on World Myth train); centered cosine then subtracts the ARN "
                "subset mean of the projected 256-dim vectors."
            ),
            "raw_full_D_frame": (
                "Raw unprojected full-D hidden states directly from each teacher (and base student), centered solely "
                "on the ARN subset text mean (exact unique texts of each scored partition/stratum)."
            ),
        },
        "paragraph_reads_suffixes": {
            "gist_read": GIST_SUFFIX,
            "control_read": CTRL_SUFFIX,
        },
        "n_svd_fallback_events": len(svd_fallback_events),
        "svd_fallback_events": svd_fallback_events,
        "instrument_check_near_vs_far": {
            "pre_stated_question": (
                "For which teacher x depth x position cells is the near_vs_far centered margin positive with 95% CI "
                "excluding 0 AND centered hits >= 0.70 on all 294 (clean 84 beside it), evaluated in BOTH "
                "world_myth_pca256 and raw_full_D frames?"
            ),
            "verdict": inst_verdict,
            "n_teacher_pca256_passing": len(pass_pca),
            "n_teacher_pca256_tested": len(teacher_inst_pca256),
            "n_teacher_raw_fullD_passing": len(pass_raw),
            "n_teacher_raw_fullD_tested": len(teacher_inst_raw_fullD),
            "n_base_student_passing": len(pass_stu),
            "n_base_student_tested": len(stu_inst_table),
            "passing_teacher_pca256_cells": pass_pca,
            "passing_teacher_raw_fullD_cells": pass_raw,
            "passing_base_student_cells": pass_stu,
            "teacher_table_pca256": teacher_inst_pca256,
            "teacher_table_raw_fullD": teacher_inst_raw_fullD,
            "base_student_table_raw_fullD": stu_inst_table,
        },
        "item15_gist_vs_control_far_vs_far": gist_vs_ctrl_fvf,
        "pre_stated_question": (
            "At 30 / 50 / 70 / 85%, is each teacher's own far_vs_near centered margin (and GPA_5Fam's) negative "
            "(read ONLY in cells passing the near_vs_far instrument check; both world_myth_pca256 and raw_full_D "
            "frames, across last_token, mean_all_tokens, last_word_token, gist_read, and control_read, with Inkling "
            "at both old linear and rule loop-exit visits v5/v17/v29/v41/v47, beside the base student)?"
        ),
        "teacher_position_meta": teacher_pos_meta,
        "item29_base_student_post_hoc_mean_excl_tok0": item29_base_student_posthoc,
        "leak_audit_counts": {k: v for k, v in audit_summary.items() if k != "dropped_triples"},
        "base_student_qwen06b_reference": base_student_ref,
        "by_depth_world_myth_pca256": by_depth,
        "by_depth_raw_fullD": by_depth_raw_fullD,
        "inkling_loop_exit_comparison_wm600": ink_loop_exit_section,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    print(
        f"[R1-REP:TEACHERS DONE] instrument_check={inst_verdict} "
        f"(pca_pass={len(pass_pca)}/{len(teacher_inst_pca256)}, raw_pass={len(pass_raw)}/{len(teacher_inst_raw_fullD)}, "
        f"stu_pass={len(pass_stu)}/{len(stu_inst_table)}) | saved -> {out_json} in {report['elapsed_sec']}s",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("leak-audit", "student-gpu", "teachers-mlx"), required=True)
    ap.add_argument("--arn-csv", type=Path, required=True, help="External path to ARN CSV (kept strictly outside git)")
    ap.add_argument("--all4-texts-jsonl", type=Path, default=EXP263_DIR / "cache" / "all4_train_texts.jsonl")
    ap.add_argument("--adapters-dir", type=Path, default=EXP263_DIR / "results_phase_a_isolation" / "adapters")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument(
        "--save-fvn-states-npz",
        type=Path,
        default=EXP263_DIR / "cache" / "test_r1_rep_fvn_last_token_states.npz",
        help="Outside-git float16 dump of all 254 far_vs_near last-token states for band analysis",
    )
    ap.add_argument(
        "--save-teacher-raw-npz",
        type=Path,
        default=None,
        help="Outside-git float16 dump of raw 5-teacher far_vs_near last-token states at 30/50/70/85%% before projection",
    )
    ap.add_argument(
        "--teacher-cache-dir",
        type=Path,
        default=None,
        help="Optional outside-git per-model cache directory for teachers-mlx 5-position states",
    )
    args = ap.parse_args()

    if args.phase == "leak-audit":
        out_j = args.out_json or (JPL_V4 / "exploratory_test_r1_rep_arn_leak_audit.json")
        run_arn_leak_audit(args.arn_csv, args.all4_texts_jsonl, out_audit_json=out_j)
    elif args.phase == "student-gpu":
        out_j = args.out_json or (JPL_V4 / "exploratory_test_r1_rep_arn_student_report.json")
        run_student_gpu(
            args.arn_csv,
            args.all4_texts_jsonl,
            args.adapters_dir,
            out_j,
            batch_size=args.batch_size,
            save_fvn_states_npz=args.save_fvn_states_npz,
        )
    else:
        out_j = args.out_json or (JPL_V4 / "exploratory_test_r1_rep_arn_teachers_report.json")
        t_raw = args.save_teacher_raw_npz
        if t_raw is None:
            sys_root = Path(os.environ.get("SYSTEMONE_ROOT", str(SCRIPT_DIR.parents[4].parent)))
            t_raw = sys_root / "exp264_world_myth_jung" / "cache" / "test_r1_rep_fvn_teachers_raw_states.npz"
        run_teachers_mlx(
            args.arn_csv,
            args.all4_texts_jsonl,
            out_j,
            save_teacher_raw_npz=t_raw,
            teacher_cache_dir=args.teacher_cache_dir,
        )


if __name__ == "__main__":
    main()
