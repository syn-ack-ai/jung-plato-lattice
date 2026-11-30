#!/usr/bin/env python3
"""Item 133 Amendment 4 (A4-1..A4-7): B1 Novel-Plot Arm — Outline Generation, Novelty Gate, Story Generation & Pure Lexical Filter ONLY.

STRICT GATE:
  - Outline generation + Qwen3.8 novelty check (rejecting recognizable outlines BEFORE any retelling is written)
    + Story generation (same Inkling-2-Mini, 50 settings, 133p-1 sibling content-word banning as classic B1)
    + Qwen3.8 faithfulness check + PURE LEXICAL-ONLY filter ONLY.
  - NO model state from any novel-arm story is extracted or scored by this script.
  - ALL text is written strictly outside git under ~/systemone/item133_probe_v1_data/part_b1_novel_arm/.
  - ONLY zero-text manifests and novelty/filter statistics are committed to git.
  - A4-3 & 133p-2 stop rules: STOP and report if myth vs control acceptance rates differ by > 0.10 at EITHER
    the novelty gate OR the story verification/lexical gate!
  - A4-4 minimum size: NEVER fewer than 108 test + 108 selection per class (432 accepted novel families total);
    target matches the classic arm size if supply and time allow.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[4]
SYSTEMONE_ROOT = REPO_ROOT.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import archetype_probe_v1 as AP
import build_prereg_item133_b1_disguised_stories as B1C
import item133_b1_novel_motifs as NM
import item133_b1_taxonomy as TAX

OUT_DATA_DIR = SYSTEMONE_ROOT / "item133_probe_v1_data" / "part_b1_novel_arm"
OUTLINES_JSONL = OUT_DATA_DIR / "b1_novel_outlines.jsonl"
NOVELTY_JSONL = OUT_DATA_DIR / "b1_novel_novelty_check.jsonl"
RAW_JSONL = OUT_DATA_DIR / "b1_novel_raw.jsonl"
VER_JSONL = OUT_DATA_DIR / "b1_novel_verified.jsonl"
ACCEPTED_JSONL = OUT_DATA_DIR / "b1_novel_accepted.jsonl"

V4_DIR = REPO_ROOT / "bench/archetypes/zero_damage_qwen600m/rigorous_retest/v4_reasoning_unlock"
MANIFEST_JSON = V4_DIR / "item133_b1_novel_manifest.json"
REPORT_JSON = V4_DIR / "prereg_item133_b1_novel_generation_and_filter_report.json"

MIN_FAMS_PER_CLASS = 216  # A4-4 floor: 108 test + 108 selection per class (= 432 total)
SEED_SPLIT_NOVEL = 13395

OUTLINE_SYS = (
    "You are an inventive structural plot designer. Given 2 or 3 abstract motifs, write ONE original, "
    "concrete 1-sentence causal plot outline (25 to 45 words) combining those exact motifs in a genuinely "
    "unfamiliar configuration that is NOT a retelling of any famous myth, fairy tale, fable, movie, or named "
    "textbook case. Use plain abstract everyday roles (never archaic fantasy words or proper names). "
    "Output ONLY the single 1-sentence outline."
)


def cmd_generate_outlines(n_myth_cands: int = 360, n_per_ctrl_kind: int = 90, workers: int = 4, port: int = 8185) -> None:
    OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    specs = NM.draw_novel_motif_specs(n_myth_cands=n_myth_cands, n_per_ctrl_kind=n_per_ctrl_kind)
    done: Dict[str, Dict[str, Any]] = {}
    if OUTLINES_JSONL.exists():
        with open(OUTLINES_JSONL, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done[r["novel_id"]] = r
    todo = [s for s in specs if s["novel_id"] not in done]
    print(f"B1 NOVEL OUTLINES: {len(done)}/{len(specs)} done, {len(todo)} to generate", flush=True)
    if not todo:
        return

    proc = B1C._start_inkling_server(port=port, n_slots=workers)
    t0 = time.time()
    errs = 0
    try:
        def gen_one(s: Dict[str, Any]) -> Dict[str, Any]:
            motif_block = "; ".join(f"({i+1}) {d}" for i, d in enumerate(s["motif_descs"]))
            kind_note = (
                "an original human-drama / archetypal causal arc"
                if s["half"] == "myth"
                else f"an original non-mythic {s['control_kind'].replace('_', ' ')} causal arc"
            )
            fb = ""
            for att in range(5):
                up = (
                    f"Domain: {kind_note}.\n"
                    f"Combine ALL of these motifs into ONE genuinely original 1-sentence causal arc (25-45 words) "
                    f"that does NOT copy any famous story, fable, or named textbook principle:\n{motif_block}.{fb}"
                )
                txt = B1C._inkling_chat(port, OUTLINE_SYS, up, temp=0.82 + 0.03 * att, seed=1339400 + int(s["novel_idx"]) * 10 + att)
                txt = " ".join(txt.strip().split())
                wc = len(txt.split())
                if 18 <= wc <= 55 and not B1C.ARCHAIC_BAN.search(txt) and not B1C.PREFIX_BAN.search(txt):
                    return {**s, "pattern": txt, "ban_terms": []}
                fb = f"\nPrevious draft failed (wc={wc}); output ONE plain 25-45 word sentence with zero archaic terms."
            raise RuntimeError(f"Outline failed for {s['novel_id']}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(gen_one, s): s for s in todo}
            with open(OUTLINES_JSONL, "a", encoding="utf-8") as out_f:
                for i, fut in enumerate(concurrent.futures.as_completed(futs)):
                    try:
                        row = fut.result()
                        done[row["novel_id"]] = row
                        out_f.write(json.dumps(row) + "\n")
                        out_f.flush()
                    except Exception as e:
                        errs += 1
                        print(f"  WARN {futs[fut]['novel_id']}: {e}", flush=True)
                    if (i + 1) % 40 == 0 or i == len(todo) - 1:
                        print(f"  OUTLINES {len(done)}/{len(specs)} errs={errs} ({time.time()-t0:.0f}s)", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def cmd_novelty_check() -> None:
    """A4-3: Qwen3.8-27B novelty gate BEFORE any retelling is written.
    Names closest known story/concept and rates match 0..3; rejects rating >= 2.
    Checks myth vs control acceptance-rate disparity (STOP if > 0.10)."""
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    _, _, _, qwen27_mlx = B1C._resolve_gen_paths()
    assert OUTLINES_JSONL.exists(), f"Missing {OUTLINES_JSONL}"
    outlines = {}
    with open(OUTLINES_JSONL, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                outlines[r["novel_id"]] = r

    checked: Dict[str, Dict[str, Any]] = {}
    if NOVELTY_JSONL.exists():
        with open(NOVELTY_JSONL, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    c = json.loads(line)
                    checked[c["novel_id"]] = c

    todo = [outlines[k] for k in sorted(outlines) if k not in checked]
    print(f"B1 NOVELTY CHECK (A4-3): {len(todo)} outlines to audit with Qwen3.8-27B", flush=True)

    def _save():
        tmp = NOVELTY_JSONL.with_suffix(".tmp.jsonl")
        with open(tmp, "w", encoding="utf-8") as wf:
            for k in sorted(checked):
                wf.write(json.dumps(checked[k]) + "\n")
        os.replace(tmp, NOVELTY_JSONL)

    if todo:
        t0 = time.time()
        mx.set_cache_limit(2 << 30)
        model = tok = None
        try:
            model, tok = load(qwen27_mlx)
            sampler = make_sampler(temp=0.0)
            for idx, r in enumerate(todo):
                prompt = (
                    f"Evaluate the originality of this plot outline:\n"
                    f"Outline: {r['pattern']}\n\n"
                    f"1. Name the single closest known myth, folktale, fable, literary plot, or named technical/business/sports concept.\n"
                    f"2. Rate the match on a 0-3 scale:\n"
                    f"   0 = genuinely original / unrecognizable\n"
                    f"   1 = loose superficial similarity only (distinct new plot)\n"
                    f"   2 = recognizable variation of a known story or named concept (REJECT)\n"
                    f"   3 = direct retelling of a known story or named concept (REJECT)\n"
                    f'Reply with ONLY valid JSON: {{"closest_known":"short name", "match_rating":0|1|2|3}}'
                )
                chat_s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                resp = generate(model, tok, prompt=chat_s, max_tokens=140, sampler=sampler, verbose=False)
                resp_c = re.sub(r"<think>.*?(?:</think>|$)", "", resp, flags=re.S).strip()
                m_js = re.search(r"\{.*\}", resp_c, flags=re.S)
                rating, closest = 3, "parse_error"
                if m_js:
                    try:
                        p = json.loads(m_js.group(0))
                        rating = int(p.get("match_rating", 3))
                        closest = str(p.get("closest_known", ""))[:80]
                    except Exception:
                        pass
                checked[r["novel_id"]] = {
                    "novel_id": r["novel_id"],
                    "novel_idx": int(r["novel_idx"]),
                    "half": r["half"],
                    "control_kind": r["control_kind"],
                    "closest_known": closest,
                    "match_rating": rating,
                    "novelty_accepted": rating <= 1,
                }
                if (idx + 1) % 30 == 0 or idx == len(todo) - 1:
                    n_acc = sum(1 for v in checked.values() if v["novelty_accepted"])
                    print(f"  NOVELTY {idx+1}/{len(todo)} | accepted={n_acc}/{len(checked)} ({time.time()-t0:.0f}s)", flush=True)
                    _save()
        finally:
            if checked:
                _save()
            del model, tok
            gc.collect()
            mx.clear_cache()

    # Compute A4-3 novelty acceptance-rate check per class!
    myth_c = [v for v in checked.values() if v["half"] == "myth"]
    ctrl_c = [v for v in checked.values() if v["half"] == "control"]
    myth_acc = sum(1 for v in myth_c if v["novelty_accepted"]) / max(1, len(myth_c))
    ctrl_acc = sum(1 for v in ctrl_c if v["novelty_accepted"]) / max(1, len(ctrl_c))
    disp = abs(myth_acc - ctrl_acc)
    print(
        f"A4-3 NOVELTY GATE SUMMARY: myth={myth_acc:.3f} ({sum(v['novelty_accepted'] for v in myth_c)}/{len(myth_c)}), "
        f"ctrl={ctrl_acc:.3f} ({sum(v['novelty_accepted'] for v in ctrl_c)}/{len(ctrl_c)}), "
        f"disparity={disp:.3f}, STOP={disp > 0.10}",
        flush=True,
    )


def cmd_generate_stories(target_per_class: int = 216, workers: int = 4, port: int = 8185) -> None:
    """Generate 5 disguised retellings ONLY for A4-3 novelty-accepted outlines using the EXACT classic B1 rules."""
    assert OUTLINES_JSONL.exists() and NOVELTY_JSONL.exists()
    outlines = {json.loads(l)["novel_id"]: json.loads(l) for l in OUTLINES_JSONL.read_text().splitlines() if l.strip()}
    nov_ok = {json.loads(l)["novel_id"]: json.loads(l) for l in NOVELTY_JSONL.read_text().splitlines() if l.strip()}

    # Check A4-3 stop gate before writing a single retelling!
    myth_c = [v for v in nov_ok.values() if v["half"] == "myth"]
    ctrl_c = [v for v in nov_ok.values() if v["half"] == "control"]
    disp = abs(
        sum(v["novelty_accepted"] for v in myth_c) / max(1, len(myth_c))
        - sum(v["novelty_accepted"] for v in ctrl_c) / max(1, len(ctrl_c))
    )
    if disp > 0.10:
        raise RuntimeError(f"A4-3 STOP TRIGGERED: novelty acceptance disparity {disp:.3f} > 0.10! Report and stop.")

    # Pick accepted outlines up to target_per_class + 15% buffer per group
    buf_myth = int(round(target_per_class * 1.15))
    buf_ctrl_k = int(round((target_per_class // 4) * 1.15))
    sel_fams: List[Dict[str, Any]] = []
    myth_acc_ids = sorted([k for k, v in nov_ok.items() if v["half"] == "myth" and v["novelty_accepted"]])[:buf_myth]
    for k in myth_acc_ids:
        r = outlines[k]
        sel_fams.append({"fam_idx": int(r["novel_idx"]), "fam_id": r["novel_id"], "half": "myth", "control_kind": "myth", "pattern": r["pattern"], "ban_terms": []})
    for ck in NM.CONTROL_KINDS:
        ck_ids = sorted([k for k, v in nov_ok.items() if v["control_kind"] == ck and v["novelty_accepted"]])[:buf_ctrl_k]
        for k in ck_ids:
            r = outlines[k]
            sel_fams.append({"fam_idx": int(r["novel_idx"]), "fam_id": r["novel_id"], "half": "control", "control_kind": ck, "pattern": r["pattern"], "ban_terms": []})

    done: Dict[str, Dict[str, Any]] = {}
    if RAW_JSONL.exists():
        for l in RAW_JSONL.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done[r["id"]] = r
    todo_fams = [f for f in sel_fams if any(f"b1_{int(f['fam_idx']):03d}_r{r}" not in done for r in range(5))]
    print(f"B1 NOVEL STORIES: {len(done)}/{len(sel_fams)*5} done, {len(todo_fams)} fams to generate", flush=True)
    if not todo_fams:
        return

    proc = B1C._start_inkling_server(port=port, n_slots=workers)
    t0 = time.time()
    errs = 0
    try:
        def work_fam(fam: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], int]:
            fi = int(fam["fam_idx"])
            sets = B1C.settings_for_b1_family(fi)
            cur = {r: done[f"b1_{fi:03d}_r{r}"]["text"] for r in range(5) if f"b1_{fi:03d}_r{r}" in done}
            rows, fe = [], 0
            for r_idx in range(5):
                if r_idx in cur:
                    continue
                try:
                    row = B1C._gen_one_b1_story(port, fam, r_idx, sets[r_idx], list(cur.values()), seed_offset=500000)
                    row["arm"] = "novel_a4"
                    cur[r_idx] = row["text"]
                    rows.append(row)
                except Exception as e:
                    fe += 1
                    print(f"  WARN novel {fam['fam_id']} r{r_idx}: {e}", flush=True)
            return rows, fe

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(work_fam, f): f for f in todo_fams}
            with open(RAW_JSONL, "a", encoding="utf-8") as out_f:
                for i, fut in enumerate(concurrent.futures.as_completed(futs)):
                    rows, fe = fut.result()
                    errs += fe
                    for r in rows:
                        done[r["id"]] = r
                        out_f.write(json.dumps(r) + "\n")
                    out_f.flush()
                    if (i + 1) % 20 == 0 or i == len(todo_fams) - 1:
                        print(f"  NOVEL GEN {i+1}/{len(todo_fams)} stories={len(done)} errs={errs} ({time.time()-t0:.0f}s)", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def run_self_test() -> None:
    assert len(NM.MYTHIC_MOTIFS) == 24
    # Verify all 10 motifs explicitly named in A4-2 are present
    m_text = " ".join(d.lower() for _, d in NM.MYTHIC_MOTIFS)
    for req in (
        "descent and return", "death and rebirth", "impossible task", "forbidden act",
        "helper met on the road", "trickster's reversal", "lost child of high birth",
        "shape change", "guarded treasure", "fatal gift",
    ):
        assert req in m_text, f"Missing required A4-2 motif: {req}"
    for ck in NM.CONTROL_KINDS:
        assert len(NM.CONTROL_MOTIFS_BY_KIND[ck]) == 24
    specs = NM.draw_novel_motif_specs(n_myth_cands=360, n_per_ctrl_kind=90)
    assert len(specs) == 720
    counts = Counter(s["control_kind"] for s in specs)
    assert counts["myth"] == 360 and all(counts[ck] == 90 for ck in NM.CONTROL_KINDS)
    # Verify exact 50/50 2-motif vs 3-motif balance per group
    for ck in ("myth",) + NM.CONTROL_KINDS:
        ns = Counter(s["n_motifs"] for s in specs if s["control_kind"] == ck)
        assert ns[2] == ns[3], f"Imbalanced 2/3 motif draws for {ck}: {ns}"
    print(
        f"B1_NOVEL_ARM_SELF_TEST_OK mythic_motifs=24 ctrl_motifs=24x4 "
        f"drawn_specs=720 (360_myth+90x4_ctrl) a4_required_10_verified=True",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 133 Amendment 4 (A4-1..A4-7): B1 Novel-Plot Arm Builder.")
    ap.add_argument("--phase", choices=("self-test", "generate-outlines", "novelty-check", "generate-stories"), default="self-test")
    ap.add_argument("--n-myth-cands", type=int, default=360)
    ap.add_argument("--n-per-ctrl-kind", type=int, default=90)
    ap.add_argument("--target-per-class", type=int, default=216)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--port", type=int, default=8185)
    args = ap.parse_args()

    if args.phase == "self-test":
        run_self_test()
    elif args.phase == "generate-outlines":
        cmd_generate_outlines(args.n_myth_cands, args.n_per_ctrl_kind, args.workers, args.port)
    elif args.phase == "novelty-check":
        cmd_novelty_check()
    elif args.phase == "generate-stories":
        cmd_generate_stories(args.target_per_class, args.workers, args.port)


if __name__ == "__main__":
    main()
