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
import openrouter_item133_client as OR_CLI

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


def cmd_generate_outlines(
    n_myth_cands: int = 720,
    n_per_ctrl_kind: int = 180,
    workers: int = 16,
    port: int = 8185,
    writer_backend: str = "openrouter",
    cap_usd: float = OR_CLI.DEFAULT_SPEND_CAP_USD,
) -> None:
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
    print(f"B1 NOVEL OUTLINES ({writer_backend}, cap=${cap_usd:.2f}): {len(done)}/{len(specs)} done, {len(todo)} to generate", flush=True)
    if not todo:
        return

    proc = B1C._start_inkling_server(port=port, n_slots=workers) if writer_backend == "inkling_local" else None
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
                txt = B1C._writer_chat(
                    writer_backend, port, OUTLINE_SYS, up,
                    temp=0.80 + 0.03 * att, seed=1339400 + int(s["novel_idx"]) * 10 + att,
                    max_tokens=220, tag="b1_novel_outline", cap_usd=cap_usd,
                )
                txt = " ".join(txt.strip().split())
                wc = len(txt.split())
                if 18 <= wc <= 55 and not B1C.ARCHAIC_BAN.search(txt) and not B1C.PREFIX_BAN.search(txt):
                    return {**s, "pattern": txt, "ban_terms": [], "outline_attempts": att + 1}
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
                    except OR_CLI.SpendCapReachedError:
                        raise
                    except Exception as e:
                        errs += 1
                        print(f"  WARN {futs[fut]['novel_id']}: {e}", flush=True)
                    if (i + 1) % 40 == 0 or i == len(todo) - 1:
                        sp = OR_CLI.get_spend_summary()["total_cost_usd"] if writer_backend == "openrouter" else 0.0
                        print(f"  OUTLINES {len(done)}/{len(specs)} errs={errs} spend=${sp:.4f} ({time.time()-t0:.0f}s)", flush=True)
    finally:
        if proc is not None:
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
                    f'Reply with ONLY valid JSON (verdict FIRST): {{"match_rating":0|1|2|3, "closest_known":"short name"}}'
                )
                chat_s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                resp = generate(model, tok, prompt=chat_s, max_tokens=300, sampler=sampler, verbose=False)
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


def cmd_generate_stories(
    target_per_class: int = 480,
    workers: int = 16,
    port: int = 8185,
    writer_backend: str = "openrouter",
    exact_per_class: int = 0,
    cap_usd: float = OR_CLI.DEFAULT_SPEND_CAP_USD,
) -> None:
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

    if exact_per_class > 0:
        assert exact_per_class % 4 == 0
        buf_myth = exact_per_class
        buf_ctrl_k = exact_per_class // 4
    else:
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
    print(f"B1 NOVEL STORIES ({writer_backend}, cap=${cap_usd:.2f}): {len(done)}/{len(sel_fams)*5} done, {len(todo_fams)} fams to generate", flush=True)
    if not todo_fams:
        return

    proc = B1C._start_inkling_server(port=port, n_slots=workers) if writer_backend == "inkling_local" else None
    fail_log = OUT_DATA_DIR / "b1_novel_det_fail_log.jsonl"
    t0 = time.time()
    errs = 0
    try:
        def work_fam(fam: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
            fi = int(fam["fam_idx"])
            sets = B1C.settings_for_b1_family(fi)
            cur = {r: done[f"b1_{fi:03d}_r{r}"]["text"] for r in range(5) if f"b1_{fi:03d}_r{r}" in done}
            rows, fails = [], []
            for r_idx in range(5):
                if r_idx in cur:
                    continue
                try:
                    row = B1C._gen_one_b1_story(
                        port, fam, r_idx, sets[r_idx], list(cur.values()),
                        seed_offset=500000, writer_backend=writer_backend, tag="b1_novel_story", cap_usd=cap_usd,
                    )
                    row["arm"] = "novel_a4"
                    cur[r_idx] = row["text"]
                    rows.append(row)
                except OR_CLI.SpendCapReachedError:
                    raise
                except Exception as e:
                    fails.append({"fam_idx": fi, "fam_id": fam["fam_id"], "half": fam["half"], "control_kind": fam["control_kind"], "retelling": r_idx, "error": str(e), "tries": 7})
                    print(f"  WARN novel {fam['fam_id']} r{r_idx}: {e}", flush=True)
            return rows, fails

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(work_fam, f): f for f in todo_fams}
            with open(RAW_JSONL, "a", encoding="utf-8") as out_f, open(fail_log, "a", encoding="utf-8") as ff:
                for i, fut in enumerate(concurrent.futures.as_completed(futs)):
                    rows, fails = fut.result()
                    errs += len(fails)
                    for r in rows:
                        done[r["id"]] = r
                        out_f.write(json.dumps(r) + "\n")
                    for fr in fails:
                        ff.write(json.dumps(fr) + "\n")
                    out_f.flush()
                    ff.flush()
                    if (i + 1) % 20 == 0 or i == len(todo_fams) - 1:
                        sp = OR_CLI.get_spend_summary()["total_cost_usd"] if writer_backend == "openrouter" else 0.0
                        print(f"  NOVEL GEN {i+1}/{len(todo_fams)} stories={len(done)} errs={errs} spend=${sp:.4f} ({time.time()-t0:.0f}s)", flush=True)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()


def cmd_verify(force: bool = False) -> None:
    """Qwen3.8-27B 5-retelling faithfulness + disguise check on novel-arm stories (exact classic B1 rubric)."""
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    _, _, _, qwen27_mlx = B1C._resolve_gen_paths()
    assert RAW_JSONL.exists() and OUTLINES_JSONL.exists(), "Run generate-outlines, novelty-check, and generate-stories first!"
    outlines = {int(json.loads(l)["novel_idx"]): json.loads(l) for l in OUTLINES_JSONL.read_text().splitlines() if l.strip()}
    by_fam: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    with open(RAW_JSONL, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                by_fam[int(r["fam_idx"])].append(r)

    ver_map: Dict[int, Dict[str, Any]] = {}
    if VER_JSONL.exists() and not force:
        with open(VER_JSONL, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    v = json.loads(line)
                    ver_map[int(v["fam_idx"])] = v

    todo = []
    for fi, rows in sorted(by_fam.items()):
        rs = sorted(rows, key=lambda x: int(x["retelling"]))
        if len(rs) != 5:
            continue
        sig = hashlib.sha1("|".join(r["text"] for r in rs).encode("utf-8")).hexdigest()
        if force or fi not in ver_map or ver_map[fi].get("sig") != sig or "note" not in ver_map[fi]:
            todo.append((fi, rs, sig))
    print(f"B1 NOVEL VERIFY: {len(todo)} complete 5-retelling novel families to verify with Qwen3.8-27B", flush=True)
    if not todo:
        return

    def _save():
        tmp = VER_JSONL.with_suffix(".tmp.jsonl")
        with open(tmp, "w", encoding="utf-8") as wf:
            for k in sorted(ver_map):
                wf.write(json.dumps(ver_map[k]) + "\n")
        os.replace(tmp, VER_JSONL)

    t0 = time.time()
    mx.set_cache_limit(2 << 30)
    model = tok = None
    try:
        model, tok = load(qwen27_mlx)
        sampler = make_sampler(temp=0.0)
        for idx, (fi, rs, sig) in enumerate(todo):
            outl = outlines[fi]
            block = "\n".join(f"[{r['retelling']}] (Setting: {r['setting']}):\n{r['text']}" for r in rs)
            prompt = (
                f"Target novel structural pattern ({outl['novel_id']}): {outl['pattern']}\n\n"
                f"{block}\n\n"
                f"For each story 0..4, output 1 ONLY if it: (a) faithfully realizes all causal stages of the target "
                f"pattern, (b) stays strictly disguised in its modern setting with ZERO archaic/mythic/textbook names, "
                f"and (c) tells a concrete independent story. Otherwise output 0.\n"
                f'Reply with ONLY valid JSON (verdict FIRST, brief note last): {{"ok":[0 or 1, 0 or 1, 0 or 1, 0 or 1, 0 or 1], "note":"brief reason if any 0"}}'
            )
            chat_s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            resp = generate(model, tok, prompt=chat_s, max_tokens=600, sampler=sampler, verbose=False)
            resp_c = re.sub(r"<think>.*?(?:</think>|$)", "", resp, flags=re.S).strip()
            m_js = re.search(r"\{.*\}", resp_c, flags=re.S)
            ok_vec = [0] * 5
            note_str = ""
            if m_js:
                try:
                    p = json.loads(m_js.group(0))
                    if isinstance(p.get("ok"), list) and len(p["ok"]) == 5:
                        ok_vec = [int(bool(x)) for x in p["ok"]]
                    if "note" in p:
                        note_str = str(p["note"])
                except Exception:
                    pass
            ver_map[fi] = {
                "fam_idx": fi,
                "fam_id": outl["novel_id"],
                "half": outl["half"],
                "control_kind": outl["control_kind"],
                "sig": sig,
                "ok": ok_vec,
                "all5_pass": all(x == 1 for x in ok_vec),
                "note": note_str,
            }
            if (idx + 1) % 25 == 0 or idx == len(todo) - 1:
                n_all = sum(1 for v in ver_map.values() if v["all5_pass"])
                print(f"  B1 NOVEL VERIFIED {idx+1}/{len(todo)} | all5_pass={n_all}/{len(ver_map)} ({time.time()-t0:.0f}s)", flush=True)
                _save()
    finally:
        if ver_map:
            _save()
        del model, tok
        gc.collect()
        mx.clear_cache()


def cmd_lex_filter(target_per_class: int = 480) -> None:
    """PURE LEXICAL-ONLY filter + 133p-2 / A4-3 stop gates + D3-d length audit + zero-text split manifest."""
    assert RAW_JSONL.exists() and VER_JSONL.exists() and NOVELTY_JSONL.exists(), "Run generate-stories and verify first!"
    by_fam: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    with open(RAW_JSONL, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                by_fam[int(r["fam_idx"])].append(r)

    ver_map: Dict[int, Dict[str, Any]] = {}
    with open(VER_JSONL, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                v = json.loads(line)
                ver_map[int(v["fam_idx"])] = v

    nov_map = {int(json.loads(l)["novel_idx"]): json.loads(l) for l in NOVELTY_JSONL.read_text().splitlines() if l.strip()}
    myth_nov = [v for v in nov_map.values() if v["half"] == "myth"]
    ctrl_nov = [v for v in nov_map.values() if v["half"] == "control"]
    nov_myth_acc = sum(v["novelty_accepted"] for v in myth_nov) / max(1, len(myth_nov))
    nov_ctrl_acc = sum(v["novelty_accepted"] for v in ctrl_nov) / max(1, len(ctrl_nov))
    nov_disp = abs(nov_myth_acc - nov_ctrl_acc)

    groups: Dict[str, List[int]] = {"myth": sorted(fi for fi, rs in by_fam.items() if rs[0]["half"] == "myth")}
    for ck in NM.CONTROL_KINDS:
        groups[ck] = sorted(fi for fi, rs in by_fam.items() if rs[0]["control_kind"] == ck)

    ver_pass: Dict[str, List[int]] = {}
    acc_rates: Dict[str, float] = {}
    for gname, cands in groups.items():
        comp = [fi for fi in cands if len(by_fam.get(fi, [])) == 5]
        passed = [fi for fi in comp if ver_map.get(fi, {}).get("all5_pass", False)]
        ver_pass[gname] = passed
        acc_rates[gname] = len(passed) / max(1, len(cands))

    myth_acc = acc_rates["myth"]
    ctrl_acc = float(np.mean([acc_rates[ck] for ck in NM.CONTROL_KINDS]))
    acc_disparity = abs(myth_acc - ctrl_acc)
    stop_triggered = (nov_disp > 0.10) or (acc_disparity > 0.10)

    myth_ver_rows = [r for fi in ver_pass["myth"] for r in sorted(by_fam[fi], key=lambda x: x["retelling"])]
    ctrl_ver_fams = [fi for ck in NM.CONTROL_KINDS for fi in ver_pass[ck]]
    ctrl_ver_rows = [r for fi in ctrl_ver_fams for r in sorted(by_fam[fi], key=lambda x: x["retelling"])]
    pre_myth_lex = B1C.eval_pure_lexical_family_loo(myth_ver_rows) if myth_ver_rows else {}
    pre_ctrl_lex = B1C.eval_pure_lexical_family_loo(ctrl_ver_rows) if ctrl_ver_rows else {}

    # Size-match myth & pooled controls evenly across 4 control kinds (up to target_per_class, multiple of 8 for clean 50/50 x 4 splits)
    max_per_ck = min(target_per_class // 4, min(len(ver_pass[ck]) for ck in NM.CONTROL_KINDS))
    max_per_ck = (max_per_ck // 2) * 2  # even for exact 50/50 sel/test split
    eff_per_class = min(target_per_class, len(ver_pass["myth"]), 4 * max_per_ck)
    eff_per_ck = eff_per_class // 4
    eff_per_class = 4 * eff_per_ck
    sel_per_class = eff_per_class // 2
    sel_per_ck = eff_per_ck // 2

    myth_ranked = sorted(ver_pass["myth"], key=lambda fi: (pre_myth_lex.get("_fam_mean_leak", {}).get(fi, 1.0), fi))
    chosen_myth = myth_ranked[:eff_per_class]
    chosen_ctrl_by_kind: Dict[str, List[int]] = {}
    for ck in NM.CONTROL_KINDS:
        ck_ranked = sorted(ver_pass[ck], key=lambda fi: (pre_ctrl_lex.get("_fam_mean_leak", {}).get(fi, 1.0), fi))
        chosen_ctrl_by_kind[ck] = ck_ranked[:eff_per_ck]

    rng = np.random.default_rng(SEED_SPLIT_NOVEL)
    pm = rng.permutation(chosen_myth).tolist()
    sel_myth, test_myth = sorted(pm[:sel_per_class]), sorted(pm[sel_per_class:eff_per_class])

    sel_ctrl_by_kind, test_ctrl_by_kind = {}, {}
    for ck in NM.CONTROL_KINDS:
        pc = rng.permutation(chosen_ctrl_by_kind[ck]).tolist()
        sel_ctrl_by_kind[ck] = sorted(pc[:sel_per_ck])
        test_ctrl_by_kind[ck] = sorted(pc[sel_per_ck:eff_per_ck])

    accepted_rows: List[Dict[str, Any]] = []
    for sp, fis in (("selection", sel_myth), ("test", test_myth)):
        for fi in fis:
            for r in sorted(by_fam[fi], key=lambda x: x["retelling"]):
                accepted_rows.append({**r, "split": sp})
    for ck in NM.CONTROL_KINDS:
        for sp, fis in (("selection", sel_ctrl_by_kind[ck]), ("test", test_ctrl_by_kind[ck])):
            for fi in fis:
                for r in sorted(by_fam[fi], key=lambda x: x["retelling"]):
                    accepted_rows.append({**r, "split": sp})

    post_myth_sel = B1C.eval_pure_lexical_family_loo([r for r in accepted_rows if r["half"] == "myth" and r["split"] == "selection"])
    post_myth_test = B1C.eval_pure_lexical_family_loo([r for r in accepted_rows if r["half"] == "myth" and r["split"] == "test"])
    post_ctrl_sel = B1C.eval_pure_lexical_family_loo([r for r in accepted_rows if r["half"] == "control" and r["split"] == "selection"])
    post_ctrl_test = B1C.eval_pure_lexical_family_loo([r for r in accepted_rows if r["half"] == "control" and r["split"] == "test"])

    tmp_acc = ACCEPTED_JSONL.with_suffix(".tmp.jsonl")
    with open(tmp_acc, "w", encoding="utf-8") as wf:
        for r in accepted_rows:
            wf.write(json.dumps(r) + "\n")
    os.replace(tmp_acc, ACCEPTED_JSONL)
    acc_sha = AP.sha256_file(ACCEPTED_JSONL)

    manifest = {
        "item": "133_part_b1_novel_arm_manifest",
        "zero_text_manifest": True,
        "seed": SEED_SPLIT_NOVEL,
        "target_per_class": target_per_class,
        "achieved_per_class": eff_per_class,
        "meets_a4_4_floor_216_per_class": eff_per_class >= MIN_FAMS_PER_CLASS,
        "n_accepted_stories": len(accepted_rows),
        "accepted_jsonl_sha256": acc_sha,
        "splits": {
            "myth": {"selection_fam_indices": sel_myth, "test_fam_indices": test_myth},
            "controls_by_kind": {
                ck: {"selection_fam_indices": sel_ctrl_by_kind[ck], "test_fam_indices": test_ctrl_by_kind[ck]}
                for ck in NM.CONTROL_KINDS
            },
        },
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2) + "\n")

    def _wc_summary(rows_sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        ws = np.array([int(r.get("wc", len(r["text"].split()))) for r in rows_sub], dtype=np.float64)
        if len(ws) == 0:
            return {"n": 0}
        return {
            "n": int(len(ws)),
            "mean": round(float(ws.mean()), 3),
            "std": round(float(ws.std()), 3),
            "median": round(float(np.median(ws)), 2),
            "min": int(ws.min()),
            "max": int(ws.max()),
        }

    strip_priv = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}
    report = {
        "item": "133_part_b1_novel_generation_and_lex_filter",
        "status": "STOP_ACCEPTANCE_DISPARITY_GT_0_10" if stop_triggered else "ACCEPTED_LEXICAL_FILTER_ONLY_NO_MODEL_SCORED",
        "model_states_extracted_or_scored": False,
        "script_sha256": AP.sha256_file(Path(__file__).resolve()),
        "motifs_sha256": AP.sha256_file(SCRIPT_DIR / "item133_b1_novel_motifs.py"),
        "accepted_jsonl_sha256": acc_sha,
        "manifest_sha256": AP.sha256_file(MANIFEST_JSON),
        "achieved_per_class": eff_per_class,
        "meets_a4_4_floor_216_per_class": eff_per_class >= MIN_FAMS_PER_CLASS,
        "length_distribution_d3d_pre_extraction": {
            "myth": _wc_summary([r for r in accepted_rows if r["half"] == "myth"]),
            "control_pooled": _wc_summary([r for r in accepted_rows if r["half"] == "control"]),
            "by_control_kind": {
                ck: _wc_summary([r for r in accepted_rows if r["control_kind"] == ck]) for ck in NM.CONTROL_KINDS
            },
        },
        "novelty_gate_a4_3": {
            "myth_novelty_acceptance_rate": round(nov_myth_acc, 6),
            "control_novelty_acceptance_rate": round(nov_ctrl_acc, 6),
            "abs_disparity": round(nov_disp, 6),
            "stop_rule_triggered": nov_disp > 0.10,
        },
        "acceptance_rate_check_133p2": {
            "myth_acceptance_rate": round(myth_acc, 6),
            "control_pooled_acceptance_rate": round(ctrl_acc, 6),
            "by_control_kind": {ck: round(acc_rates[ck], 6) for ck in NM.CONTROL_KINDS},
            "abs_disparity_myth_vs_control": round(acc_disparity, 6),
            "stop_rule_triggered": acc_disparity > 0.10,
        },
        "pre_filter_lexical_loo": {"myth": strip_priv(pre_myth_lex), "control": strip_priv(pre_ctrl_lex)},
        "post_filter_lexical_loo": {
            "myth_selection": strip_priv(post_myth_sel),
            "myth_test": strip_priv(post_myth_test),
            "control_selection": strip_priv(post_ctrl_sel),
            "control_test": strip_priv(post_ctrl_test),
            "all_splits_le_0_20": all(
                x["strongest_lexical_top1"] <= B1C.LEX_TOP1_TARGET
                for x in (post_myth_sel, post_myth_test, post_ctrl_sel, post_ctrl_test)
            ),
        },
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"B1_NOVEL_LEX_FILTER_DONE accepted={len(accepted_rows)} ({eff_per_class}/class) sha256={acc_sha[:12]} stop={stop_triggered}", flush=True)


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
    # Test full 240+240 size-matched candidate pool (720 mythic + 180x4 control = 1440 unique motif specs!)
    specs = NM.draw_novel_motif_specs(n_myth_cands=720, n_per_ctrl_kind=180)
    assert len(specs) == 1440
    counts = Counter(s["control_kind"] for s in specs)
    assert counts["myth"] == 720 and all(counts[ck] == 180 for ck in NM.CONTROL_KINDS)
    # Verify exact matched 1/3 2-motif and 2/3 3-motif balance per group (myth=240/480, ctrl pooled=240/480)
    for ck in ("myth",) + NM.CONTROL_KINDS:
        ns = Counter(s["n_motifs"] for s in specs if s["control_kind"] == ck)
        assert ns[3] == 2 * ns[2], f"Imbalanced 2/3 motif draws for {ck}: {ns}"
    print(
        f"B1_NOVEL_ARM_SELF_TEST_OK mythic_motifs=24 ctrl_motifs=24x4 "
        f"drawn_specs=1440 (720_myth+180x4_ctrl) motif_ratio_2vs3=1:2 a4_required_10_verified=True",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 133 Amendment 4 (A4-1..A4-7, 240+240 size-matched): B1 Novel-Plot Arm Builder.")
    ap.add_argument("--phase", choices=("self-test", "generate-outlines", "novelty-check", "generate-stories", "verify", "lex-filter"), default="self-test")
    ap.add_argument("--writer", choices=("openrouter", "inkling_local"), default="openrouter")
    ap.add_argument("--n-myth-cands", type=int, default=720)
    ap.add_argument("--n-per-ctrl-kind", type=int, default=180)
    ap.add_argument("--target-per-class", type=int, default=480)
    ap.add_argument("--stage1-per-class", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--port", type=int, default=8185)
    ap.add_argument("--cap-usd", type=float, default=OR_CLI.DEFAULT_SPEND_CAP_USD)
    ap.add_argument("--force-verify", action="store_true")
    args = ap.parse_args()

    if args.phase == "self-test":
        run_self_test()
    elif args.phase == "generate-outlines":
        cmd_generate_outlines(args.n_myth_cands, args.n_per_ctrl_kind, args.workers, args.port, args.writer, args.cap_usd)
    elif args.phase == "novelty-check":
        cmd_novelty_check()
    elif args.phase == "generate-stories":
        cmd_generate_stories(args.target_per_class, args.workers, args.port, args.writer, args.stage1_per_class, args.cap_usd)
    elif args.phase == "verify":
        cmd_verify(force=args.force_verify)
    elif args.phase == "lex-filter":
        cmd_lex_filter(args.target_per_class)


if __name__ == "__main__":
    main()
