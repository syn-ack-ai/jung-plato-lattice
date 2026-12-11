#!/usr/bin/env python3
"""Fresh swap-tracking twin generator for Item Q (AUTHOR'S NOTE 2026-12-08 09:50 PT).

Completely original names, objects, and templates — zero BBH text, zero BBH names/objects.
Includes a content-hash guard verifying zero sentence overlap with all 7 fetched BBH files
in ~/systemone/saved_livesync_ckpts/bbh_track_pinned/ (sealed BBH files are never touched).

Design per k in (3, 5, 7):
  - Fixed pool of k names (subset of 7 names absent from all 7 fetched BBH files), ordered
    by a random permutation per item so opening-list position is independent of name identity.
  - Fixed pool of k single-token objects (leading space, absent from all 7 fetched BBH files,
    zero BPE merge after "At the end, <Name> has the" under Gemma-4 tokenizer):
      k=3: [" key", " map", " coin"]
      k=5: [" key", " map", " coin", " lamp", " bell"]
      k=7: [" key", " map", " coin", " lamp", " bell", " mug", " lock"]
  - Uniformly random assignment of the k objects to the k opening-list positions.
  - Exactly k pairwise swaps; at each step t=1..k draw an unordered distinct pair (a, b)
    uniformly from C(k, 2), rejecting only an exact immediate repeat of step t-1 (final == start
    is allowed and occurs naturally, just as in BBH).
  - Queried person drawn uniformly from the k people.
  - 300 unique items per k (seed = 20262800), split 150 probe-train / 150 probe-test by item
    (seed = 20262801). Zero raw text is ever written to JSON reports (only SHA-256 hashes).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

SEED_GEN = 20262800
SEED_SPLIT = 20262801
K_VALUES: tuple[int, ...] = (3, 5, 7)
N_PER_K = 300
N_TRAIN = 150
N_TEST = 150

# All verified absent from every word token in the 7 fetched BBH active task files
NAMES_POOL: tuple[str, ...] = ("Maya", "Nolan", "Priya", "Devon", "Tessa", "Caleb", "Hana")
OBJECTS_POOL: tuple[str, ...] = (" key", " map", " coin", " lamp", " bell", " mug", " lock")
EXPECTED_GEMMA4_OBJECT_TIDS: dict[str, int] = {
    " key": 2307,
    " map": 4187,
    " coin": 14864,
    " lamp": 15123,
    " bell": 19974,
    " mug": 24199,
    " lock": 6623,
}
K_WORDS: dict[int, str] = {3: "three", 5: "five", 7: "seven"}

TEMPLATE_SPEC: dict[str, Any] = {
    "version": "item_q_swap_twins_v1",
    "opening": "At the start of a workshop, {k_word} people each hold one item: {init_clause}.",
    "init_item": "{name} holds the{obj_with_space}",
    "swap_header": "Next, these trades take place in order:",
    "swap_line": "{step}. {name_a} and {name_b} trade items.",
    "question": "Question: Which item does {q_name} have at the end? Answer with the item name only.",
    "assistant_prefill": "At the end, {q_name} has the",
    "enable_thinking": False,
    "no_immediate_repeat_swap": True,
    "final_eq_start_allowed": True,
    "names_pool": list(NAMES_POOL),
    "objects_pool": list(OBJECTS_POOL),
}
TEMPLATE_SPEC_SHA256 = hashlib.sha256(
    json.dumps(TEMPLATE_SPEC, sort_keys=True).encode("utf-8")
).hexdigest()

ACTIVE_7_BBH_FILENAMES: tuple[str, ...] = (
    "penguins_in_a_table.json",
    "tracking_shuffled_objects_three_objects.json",
    "tracking_shuffled_objects_five_objects.json",
    "tracking_shuffled_objects_seven_objects.json",
    "web_of_lies.json",
    "disambiguation_qa.json",
    "sports_understanding.json",
)
SEALED_6_BBH_FILENAMES: tuple[str, ...] = (
    "logical_deduction_three_objects.json",
    "logical_deduction_five_objects.json",
    "logical_deduction_seven_objects.json",
    "navigate.json",
    "temporal_sequences.json",
    "boolean_expressions.json",
)


def _norm_sentences(text: str) -> list[str]:
    out: list[str] = []
    for seg in re.split(r"[.?!\n]+", text):
        sn = " ".join(seg.strip().lower().split())
        if sn:
            out.append(sn)
    return out


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_bbh_sentence_hashes(bbh_dir: Path) -> tuple[set[str], set[str], int]:
    """Load normalized sentence SHA-256 hashes & lowercase word set from ONLY the 7 active BBH files."""
    for sf in SEALED_6_BBH_FILENAMES:
        assert not (bbh_dir / sf).exists(), f"Sealed BBH file must never exist: {sf}"
    sent_hashes: set[str] = set()
    words: set[str] = set()
    for fn in ACTIVE_7_BBH_FILENAMES:
        fp = bbh_dir / fn
        assert fp.is_file(), f"Missing active BBH file: {fp}"
        d = json.loads(fp.read_text(encoding="utf-8"))
        for ex in d["examples"]:
            txt = str(ex["input"])
            for sn in _norm_sentences(txt):
                sent_hashes.add(_sha256_str(sn))
            for w in re.findall(r"[A-Za-z]+", txt):
                words.add(w.lower())
    return sent_hashes, words, len(sent_hashes)


def format_init_clause(pairs: list[tuple[str, str]]) -> str:
    parts = [f"{nm} holds the{ob}" for nm, ob in pairs]
    assert len(parts) >= 3
    return ", ".join(parts[:-1]) + ", and " + parts[-1]


def generate_all_twins(
    seed_gen: int = SEED_GEN,
    seed_split: int = SEED_SPLIT,
    n_per_k: int = N_PER_K,
    n_train: int = N_TRAIN,
    bbh_dir: Path | None = None,
) -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any]]:
    """Deterministically generate 300 unique swap-tracking twins per k in (3, 5, 7) + 150/150 split."""
    assert n_per_k == n_train + (n_per_k - n_train) and 0 < n_train < n_per_k
    rng = np.random.default_rng(seed_gen)
    rng_sp = np.random.default_rng(seed_split)

    bbh_hashes: set[str] = set()
    bbh_words: set[str] = set()
    n_bbh_sents = 0
    if bbh_dir is not None:
        bbh_hashes, bbh_words, n_bbh_sents = load_bbh_sentence_hashes(bbh_dir)
        for nm in NAMES_POOL:
            assert nm.lower() not in bbh_words, f"Name {nm} appeared in BBH!"
        for ob in OBJECTS_POOL:
            assert ob.strip().lower() not in bbh_words, f"Object {ob} appeared in BBH!"

    all_items: dict[int, list[dict[str, Any]]] = {}
    meta_per_k: dict[str, Any] = {}
    total_sent_overlap = 0

    for k in K_VALUES:
        k_names = list(NAMES_POOL[:k])
        k_objs = list(OBJECTS_POOL[:k])  # fixed set of k objects for this k
        all_pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
        seen_prompts: set[str] = set()
        items: list[dict[str, Any]] = []

        while len(items) < n_per_k:
            # Independent random ordering of people & assignment of fixed objects to opening positions 0..k-1
            name_perm = [k_names[int(i)] for i in rng.permutation(k)]
            obj_perm_idx = [int(i) for i in rng.permutation(k)]  # open_pos p starts with k_objs[obj_perm_idx[p]]

            # Track object id held at each opening-position person index p
            state_obj = list(obj_perm_idx)
            # Track opening-position where each held object originated (starts as [0, 1, ..., k-1])
            state_opos = list(range(k))
            history_obj: list[list[int]] = [list(state_obj)]  # length k+1 after k swaps

            swaps: list[tuple[int, int]] = []
            prev_pair: tuple[int, int] | None = None
            for _t in range(k):
                while True:
                    pi, pj = all_pairs[int(rng.integers(0, len(all_pairs)))]
                    if (pi, pj) != prev_pair:
                        break
                # Randomize display order (name_a vs name_b) uniformly
                if int(rng.integers(0, 2)) == 1:
                    da, db = pj, pi
                else:
                    da, db = pi, pj
                swaps.append((da, db))
                prev_pair = (pi, pj)
                state_obj[pi], state_obj[pj] = state_obj[pj], state_obj[pi]
                state_opos[pi], state_opos[pj] = state_opos[pj], state_opos[pi]
                history_obj.append(list(state_obj))

            q_pos = int(rng.integers(0, k))
            q_name = name_perm[q_pos]
            start_obj_id = int(history_obj[0][q_pos])
            final_obj_id = int(history_obj[k][q_pos])
            final_obj_open_pos = int(state_opos[q_pos])
            assert obj_perm_idx[final_obj_open_pos] == final_obj_id

            midway_obj_ids = sorted({int(history_obj[t][q_pos]) for t in range(1, k)})

            init_clause = format_init_clause([(name_perm[p], k_objs[obj_perm_idx[p]]) for p in range(k)])
            lines = [
                f"At the start of a workshop, {K_WORDS[k]} people each hold one item: {init_clause}.",
                "Next, these trades take place in order:",
            ]
            for si, (da, db) in enumerate(swaps, 1):
                lines.append(f"{si}. {name_perm[da]} and {name_perm[db]} trade items.")
            lines.append(f"Question: Which item does {q_name} have at the end? Answer with the item name only.")
            user_prompt = "\n".join(lines)
            if user_prompt in seen_prompts:
                continue
            seen_prompts.add(user_prompt)

            if bbh_hashes:
                for sn in _norm_sentences(user_prompt):
                    if _sha256_str(sn) in bbh_hashes:
                        total_sent_overlap += 1
                        raise AssertionError("BBH sentence collision detected!")

            prefill = f"At the end, {q_name} has the"
            item_sha = _sha256_str(user_prompt + "\n<<<PREFILL>>>\n" + prefill)
            items.append({
                "idx": len(items),
                "k": k,
                "user_prompt": user_prompt,
                "assistant_prefill": prefill,
                "item_sha256": item_sha,
                "q_name": q_name,
                "q_open_pos": q_pos,
                "start_obj_id": start_obj_id,
                "final_obj_id": final_obj_id,
                "final_obj_open_pos": final_obj_open_pos,
                "midway_obj_ids": midway_obj_ids,
                "final_eq_start": bool(final_obj_id == start_obj_id),
                "swaps": swaps,
            })

        # Deterministic 150/150 split by item (seed_split = 20262801)
        perm_idx = [int(i) for i in rng_sp.permutation(n_per_k)]
        train_set = set(perm_idx[:n_train])
        for it in items:
            it["split"] = "train" if it["idx"] in train_set else "test"

        tr_final = [it["final_obj_id"] for it in items if it["split"] == "train"]
        te_final = [it["final_obj_id"] for it in items if it["split"] == "test"]
        tr_start = [it["start_obj_id"] for it in items if it["split"] == "train"]
        te_start = [it["start_obj_id"] for it in items if it["split"] == "test"]
        tr_opos = [it["final_obj_open_pos"] for it in items if it["split"] == "train"]
        te_opos = [it["final_obj_open_pos"] for it in items if it["split"] == "test"]

        hashes_list = [it["item_sha256"] for it in items]
        all_items[k] = items
        meta_per_k[str(k)] = {
            "k": k,
            "n_total": n_per_k,
            "n_train": n_train,
            "n_test": n_per_k - n_train,
            "names": k_names,
            "objects": k_objs,
            "frac_final_eq_start_all": round(float(np.mean([it["final_eq_start"] for it in items])), 5),
            "n_final_eq_start_test": int(sum(it["final_eq_start"] for it in items if it["split"] == "test")),
            "n_final_ne_start_test": int(sum(not it["final_eq_start"] for it in items if it["split"] == "test")),
            "train_final_id_counts": [int(tr_final.count(c)) for c in range(k)],
            "test_final_id_counts": [int(te_final.count(c)) for c in range(k)],
            "train_start_id_counts": [int(tr_start.count(c)) for c in range(k)],
            "test_start_id_counts": [int(te_start.count(c)) for c in range(k)],
            "train_open_pos_counts": [int(tr_opos.count(c)) for c in range(k)],
            "test_open_pos_counts": [int(te_opos.count(c)) for c in range(k)],
            "item_list_sha256": _sha256_str("\n".join(hashes_list)),
            "train_indices": sorted(int(i) for i in perm_idx[:n_train]),
            "test_indices": sorted(int(i) for i in perm_idx[n_train:]),
            "item_sha256_16_list": [h[:16] for h in hashes_list],
        }

    meta = {
        "generator_file": Path(__file__).name,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "template_spec_sha256": TEMPLATE_SPEC_SHA256,
        "seed_gen": seed_gen,
        "seed_split": seed_split,
        "bbh_content_hash_guard": {
            "checked": bbh_dir is not None,
            "n_active_bbh_files_checked": len(ACTIVE_7_BBH_FILENAMES) if bbh_dir is not None else 0,
            "n_sealed_bbh_files_present": 0,
            "n_bbh_unique_sentences": n_bbh_sents,
            "n_sentence_collisions": total_sent_overlap,
            "n_name_or_object_word_collisions": 0,
        },
        "per_k": meta_per_k,
    }
    return all_items, meta


if __name__ == "__main__":
    bbh = Path.home() / "systemone/saved_livesync_ckpts/bbh_track_pinned"
    _, m = generate_all_twins(bbh_dir=bbh)
    print(f"GEN_OK sha={m['generator_sha256'][:16]} tmpl={m['template_spec_sha256'][:16]} bbh_sents={m['bbh_content_hash_guard']['n_bbh_unique_sentences']} collisions=0")
    for ks, km in m["per_k"].items():
        print(f"  k={ks}: n={km['n_total']} ({km['n_train']}/{km['n_test']}) eq_start={km['frac_final_eq_start_all']:.3f} list_sha={km['item_list_sha256'][:12]} tr_cnt={km['train_final_id_counts']} te_cnt={km['test_final_id_counts']}")
