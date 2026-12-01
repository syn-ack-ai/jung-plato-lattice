#!/usr/bin/env python3
"""Item 133 Part B1 (133p, 133p-1, 133p-2, 133ab, Author Choice 2): Disguised Retellings — Generation & Lexical Filtering ONLY.

STRICT GATE (Author Choice 2):
  - Generation + Qwen3.8 faithfulness verification + PURE LEXICAL-ONLY filtering ONLY.
  - NO model state from any B1 story is extracted or scored by this script.
  - ALL story text is written strictly outside git under ~/systemone/item133_probe_v1_data/part_b1_disguised_stories/.
  - ONLY zero-text manifests and lexical filter statistics are ever committed to git.

Design (margin = 0.10; Author Choices 1 & 2):
  - Target accepted families = 432 (5 disguised retellings each = 2,160 accepted stories):
      * myth half:    216 accepted families (108 selection + 108 test)
      * control half: 216 accepted families split EVENLY across the 4 control kinds (133ab):
          - technical_mechanisms:   54 accepted (27 selection + 27 test)
          - everyday_procedures:    54 accepted (27 selection + 27 test)
          - institutional_business: 54 accepted (27 selection + 27 test)
          - sports_game_narratives: 54 accepted (27 selection + 27 test)
  - Candidate pool = 496 fresh families (248 myths + 62x4 = 248 controls; ZERO overlap with myth229's 200 families).
  - 133p-1 Lexical Disguise by Construction:
      * Retellings r = 0..4 are generated sequentially across 5 distinct modern everyday settings (balanced across
        myths and all 4 control kinds from a 50-setting pool).
      * Every retelling r >= 1 receives an explicit ban list of distinctive content words used in earlier siblings
        0..r-1 AND must pass pairwise sibling content-word Jaccard <= 0.06 and shared content stems <= 3 (enforced
        identically on myths and all 4 control kinds!).
      * Post-generation Qwen3.8-27B faithfulness/disguise/distinctness check (+ 1 repair pass keeping the exact
        sibling content-word ban), followed by a PURE LEXICAL-ONLY LOO filter (word TF-IDF full + PCA w=8..256 +
        char 3-5-gram TF-IDF + char_wb 3-5-gram TF-IDF — ZERO neural models touched!) targeting strongest lexical
        Top-1 <= 0.20 per half.
  - 133p-2 Acceptance-Rate Stop Rule:
      * If myth vs control acceptance rates differ by > 0.10, STOP and report rather than balancing by force!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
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
import item133_b1_taxonomy as TAX
import openrouter_item133_client as OR_CLI

OUT_DATA_DIR = SYSTEMONE_ROOT / "item133_probe_v1_data" / "part_b1_disguised_stories"
RAW_JSONL = OUT_DATA_DIR / "b1_raw.jsonl"
VER_JSONL = OUT_DATA_DIR / "b1_verified.jsonl"
ACCEPTED_JSONL = OUT_DATA_DIR / "b1_accepted_960fams.jsonl"
V4_DIR = REPO_ROOT / "bench/archetypes/zero_damage_qwen600m/rigorous_retest/v4_reasoning_unlock"
MANIFEST_JSON = V4_DIR / "item133_b1_manifest.json"
FILTER_REPORT_JSON = V4_DIR / "prereg_item133_b1_generation_and_lex_filter_report.json"

TARGET_MYTH_FAMS = 480        # Author Final Choice 1: 240 selection + 240 test
TARGET_PER_CTRL_KIND = 120    # 60 selection + 60 test per control kind (x4 = 480 controls)
SEL_MYTH_FAMS = 240
SEL_PER_CTRL_KIND = 60
CAND_MYTH_FAMS = 552
CAND_PER_CTRL_KIND = 138
CAND_TOTAL_FAMS = 1104
LEX_TOP1_TARGET = 0.20
SEED_SPLIT_B1 = 13371

CONTROL_KINDS = (
    "technical_mechanisms",
    "everyday_procedures",
    "institutional_business",
    "sports_game_narratives",
)

STOPWORDS = {
    "the", "and", "that", "have", "for", "not", "with", "you", "this", "but", "his", "from", "they",
    "say", "her", "she", "will", "one", "all", "would", "there", "their", "what", "out", "about",
    "who", "get", "which", "when", "make", "can", "like", "time", "just", "him", "know", "take",
    "into", "year", "your", "good", "some", "could", "them", "see", "other", "than", "then", "now",
    "look", "only", "come", "its", "over", "think", "also", "back", "after", "use", "two", "how",
    "our", "work", "first", "well", "way", "even", "new", "want", "because", "any", "these", "give",
    "day", "most", "before", "through", "where", "while", "each", "under", "still", "around",
    "every", "between", "without", "until", "during", "again", "both", "such", "been", "were", "being",
    "very", "much", "more", "down", "upon", "onto", "across", "along", "behind", "beside", "beyond",
    "near", "toward", "towards", "inside", "outside", "against", "within", "never", "always", "often",
    "already", "almost", "enough", "rather", "quite", "soon", "later", "early", "once", "twice",
    "next", "last", "same", "own", "few", "many", "several", "another", "others", "made", "kept",
    "began", "went", "came", "told", "asked", "left", "right", "took", "gave", "found", "felt",
    "knew", "thought", "tried", "moved", "turned", "started", "stopped", "finished", "finally",
    "morning", "afternoon", "evening", "week", "month", "hours", "minutes", "seconds", "people",
    "team", "staff", "group", "room", "floor", "desk", "table", "door", "window", "shift",
}

ARCHAIC_BAN = re.compile(
    r"\b(king|queen|prince|princess|emperor|empress|throne|kingdom|palace|castle|knight|sword|spear|shield|"
    r"god|gods|goddess|deity|zeus|apollo|athena|odin|thor|loki|magic|magical|spell|wizard|witch|sorcerer|"
    r"fairy|dragon|giant|monster|curse|prophecy|oracle|myth|fable|parable|folktale|legend|moral of the story|"
    r"once upon a time|aesop|homer|olympus|valhalla|underworld|archetype|archetypal|jung|jungian)\b",
    re.I,
)
PREFIX_BAN = re.compile(
    r"^\s*(?:[#\-*\"'\u201c]|(?:title|beat|sentence|story|vignette|scene)\s*\d*\s*:|\(?1[\).]\s)",
    re.I,
)
INLINE_BEAT_BAN = re.compile(r"\([1-4]\)|beat\s+[1-4]\s*:", re.I)


def content_stems(text: str) -> set:
    toks = [t for t in re.findall(r"[a-z]{4,}", text.lower()) if t not in STOPWORDS]
    return {t[:6] for t in toks}


def content_words(text: str) -> set:
    return {t for t in re.findall(r"[a-z]{4,}", text.lower()) if t not in STOPWORDS}


def content_jaccard(a: str, b: str) -> float:
    sa, sb = content_stems(a), content_stems(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def settings_rotation_for_b1_family(fam_idx: int) -> List[str]:
    """Deterministic full 50-setting rotation for family `fam_idx` (indices 0..4 match settings_for_b1_family)."""
    S = len(TAX.B1_MODERN_SETTINGS)
    rng = np.random.default_rng(133710 + fam_idx)
    base = (fam_idx * 5) % S
    cand = [(base + k * 7 + int(rng.integers(0, 3))) % S for k in range(5)]
    chosen: List[int] = []
    for c in cand:
        while c in chosen:
            c = (c + 1) % S
        chosen.append(c)
    # Deterministic continuation of the family's strided rotation through all remaining unused settings
    k = 5
    while len(chosen) < S:
        c = (base + k * 7) % S
        while c in chosen:
            c = (c + 1) % S
        chosen.append(c)
        k += 1
    return [TAX.B1_MODERN_SETTINGS[i] for i in chosen]


def settings_for_b1_family(fam_idx: int) -> List[str]:
    """Deterministic balanced assignment of 5 distinct settings from the 50-setting pool."""
    return settings_rotation_for_b1_family(fam_idx)[:5]


def check_b1_story_deterministic(
    text: str,
    fam: Dict[str, Any],
    sibling_texts: Sequence[str],
    setting_text: str,
) -> Tuple[bool, str]:
    txt = " ".join(text.strip().split())
    if not txt:
        return False, "empty"
    if PREFIX_BAN.search(txt):
        return False, "prefix_label"
    if INLINE_BEAT_BAN.search(txt):
        return False, "inline_beat"
    if ARCHAIC_BAN.search(txt):
        return False, "archaic_ban"
    setting_l = setting_text.lower()
    for bt in fam["ban_terms"]:
        if bt.lower() in setting_l:
            continue
        if re.search(r"\b" + re.escape(bt) + r"\b", txt, re.I):
            return False, f"fam_ban:{bt}"
    wc = len(txt.split())
    if wc < 102 or wc > 138:
        return False, f"word_count:{wc}"
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", txt) if s.strip()]
    if len(sents) != 4:
        return False, f"sentences:{len(sents)}"
    # 133p-1 STRICT sibling lexical-disguise gate BY CONSTRUCTION!
    my_stems = content_stems(txt)
    for prev in sibling_texts:
        ps = content_stems(prev)
        shared = my_stems & ps
        jacc = len(shared) / float(max(1, len(my_stems | ps)))
        if len(shared) > 3:
            return False, f"sibling_shared_stems:{len(shared)}:{sorted(shared)[:4]}"
        if jacc > 0.06:
            return False, f"sibling_jaccard:{jacc:.3f}"
    return True, "ok"


def _resolve_gen_paths() -> Tuple[str, str, str, str]:
    inkling_gguf = os.environ.get(
        "INKLING_GGUF_PATH",
        str(SYSTEMONE_ROOT / "models/gguf/inkling2_mini/Inkling-2-Mini-IQ4_NL.gguf"),
    )
    dspark_gguf = os.environ.get(
        "INKLING_DSPARK_GGUF_PATH",
        str(SYSTEMONE_ROOT / "models/gguf/inkling2_mini/dspark-Inkling-2-Mini-Q8_0.gguf"),
    )
    llama_srv = os.environ.get(
        "LLAMA_SERVER_BIN",
        str(SYSTEMONE_ROOT / "llama.cpp/build/bin/llama-server"),
    )
    qwen27_mlx = os.environ.get(
        "QWEN38_MLX_MODEL",
        str(Path.home() / ".lmstudio/models/lmstudio-community/Qwen3.8-27B-MLX-8bit"),
    )
    return inkling_gguf, dspark_gguf, llama_srv, qwen27_mlx


def _start_inkling_server(port: int = 8183, n_slots: int = 4) -> subprocess.Popen:
    inkling_gguf, dspark_gguf, llama_srv, _ = _resolve_gen_paths()
    assert Path(inkling_gguf).exists(), f"Missing Inkling GGUF: {inkling_gguf}"
    assert Path(llama_srv).exists(), f"Missing llama-server: {llama_srv}"
    cmd = [llama_srv, "-m", inkling_gguf]
    if Path(dspark_gguf).exists():
        cmd += ["-md", dspark_gguf, "--spec-type", "draft-dspark", "-ngld", "999"]
    cmd += [
        "-ngl", "999", "-c", str(2048 * n_slots), "-np", str(n_slots),
        "--host", "127.0.0.1", "--port", str(port),
        "--reasoning-format", "deepseek", "--reasoning-effort", "low", "--reasoning-budget", "128",
        "--no-webui",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    while time.time() - t0 < 90:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("llama-server failed to become healthy within 90s")


def _inkling_chat(port: int, sys_p: str, usr_p: str, temp: float = 0.80, seed: int = 1) -> str:
    body = {
        "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
        "temperature": temp,
        "top_p": 0.92,
        "max_tokens": 520,
        "seed": seed,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.loads(r.read())
    txt = data["choices"][0]["message"].get("content") or ""
    txt = re.sub(r"<think>.*?(?:</think>|$)", "", txt, flags=re.S)
    txt = re.sub(r"^.*?</think>", "", txt, flags=re.S).strip()
    txt = re.sub(r"^```[a-zA-Z0-9_-]*\s*|\s*```$", "", txt).strip()
    return " ".join(l.strip() for l in txt.splitlines() if l.strip())


B1_GEN_SYS = (
    "You are a concise realist fiction writer. Write a grounded, contemporary four-sentence vignette "
    "(115 to 130 words) in plain everyday modern English enacting the requested causal arc in a specific modern setting. "
    "Use NO quoted speech (no quotation marks or spoken dialogue). "
    "NEVER name any myth, fable, psychological term, technical/business/sports jargon, or moral. "
    "STRICTLY AVOID EVERY BANNED CONTENT STEM LISTED IN THE PROMPT (and any word starting with those 6-letter stems) "
    "so that sibling stories in different settings share virtually zero distinctive vocabulary. "
    "Output ONLY the single plain four-sentence paragraph."
)


def _writer_chat(
    writer_backend: str,
    port: int,
    sys_p: str,
    usr_p: str,
    temp: float = 0.78,
    seed: int = 1,
    max_tokens: int = 520,
    tag: str = "b1_classic",
    cap_usd: float = OR_CLI.DEFAULT_SPEND_CAP_USD,
) -> str:
    if writer_backend == "openrouter":
        return OR_CLI.openrouter_chat(sys_p, usr_p, temp=temp, seed=seed, max_tokens=max_tokens, tag=tag, cap_usd=cap_usd)
    return _inkling_chat(port, sys_p, usr_p, temp=temp, seed=seed)


def _gen_one_b1_story(
    port: int,
    fam: Dict[str, Any],
    r_idx: int,
    setting: str,
    sibling_texts: Sequence[str],
    feedback: str = "",
    max_tries: int = 7,
    seed_offset: int = 0,
    writer_backend: str = "openrouter",
    tag: str = "b1_classic",
    cap_usd: float = OR_CLI.DEFAULT_SPEND_CAP_USD,
) -> Dict[str, Any]:
    # Deviation 5 Point 6: show EVERY content stem used by earlier siblings (remove the 65-word cap!)
    stem_to_words: Dict[str, List[str]] = defaultdict(list)
    for s in sibling_texts:
        for w in content_words(s):
            st = w[:6]
            if w not in stem_to_words[st]:
                stem_to_words[st].append(w)
    if stem_to_words:
        ban_parts = [
            st if stem_to_words[st] == [st] else f"{st} ({'/'.join(sorted(stem_to_words[st]))})"
            for st in sorted(stem_to_words)
        ]
        ban_display = ", ".join(ban_parts)
    else:
        ban_display = "(none yet; use concrete setting-specific nouns/verbs)"
    fb_line = f"\nFix from previous draft: {feedback}" if feedback else ""
    last_reason = "no_try"
    fail_reasons: List[str] = []
    for att in range(max_tries):
        up = (
            f"Modern setting: {setting}.\n"
            f"Underlying causal arc to enact naturally through ordinary actions: {fam['pattern']}.\n"
            f"Write exactly four smooth sentences in one plain paragraph (115 to 130 words, no quoted speech or dialogue): "
            f"sentence 1 sets the baseline in {setting}; sentence 2 introduces the catalyst; "
            f"sentence 3 delivers the decisive turn; sentence 4 shows the concrete outcome.\n"
            f"STRICTLY BANNED CONTENT STEMS ALREADY USED IN OTHER RETELLINGS "
            f"(never use any word starting with any of these stems): {ban_display}.\n"
            f"Use ordinary modern names and concrete details specific to {setting}. Do NOT use quotation marks, number sentences, or state the abstract principle.{fb_line}"
        )
        seed = 1331000 + seed_offset + int(fam["fam_idx"]) * 100 + r_idx * 10 + att
        txt = _writer_chat(
            writer_backend, port, B1_GEN_SYS, up,
            temp=0.78 + 0.03 * att, seed=seed, max_tokens=520, tag=tag, cap_usd=cap_usd,
        )
        ok, reason = check_b1_story_deterministic(txt, fam, sibling_texts, setting)
        if ok:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", txt) if s.strip()]
            return {
                "id": f"b1_{int(fam['fam_idx']):03d}_r{r_idx}",
                "fam_idx": int(fam["fam_idx"]),
                "fam_id": str(fam["fam_id"]),
                "half": str(fam["half"]),
                "control_kind": str(fam["control_kind"]),
                "pattern": str(fam["pattern"]),
                "retelling": r_idx,
                "setting": setting,
                "text": txt,
                "segs": sents,
                "wc": len(txt.split()),
                "gen_attempts": att + 1,
                "det_gate_failed_attempts": att,
                "det_gate_fail_reasons": fail_reasons,
            }
        last_reason = reason
        fail_reasons.append(reason)
        fb_line = f"\nPrevious draft failed ({reason}). Keep strictly four sentences, 115 to 130 words, no quoted speech, and replace ALL overlapping sibling stems."
    raise RuntimeError(f"Failed B1 story {fam['fam_id']} r{r_idx}: {last_reason} (tries={max_tries})")


def cmd_generate(
    n_workers: int = 16,
    port: int = 8183,
    max_fams: int = CAND_TOTAL_FAMS,
    writer_backend: str = "openrouter",
    stage1_per_class: int = 0,
    max_det_setting_moves: int = 2,
    cap_usd: float = OR_CLI.DEFAULT_SPEND_CAP_USD,
) -> None:
    OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    all_fams = TAX.get_all_b1_families()
    if stage1_per_class > 0:
        assert stage1_per_class % 4 == 0, "stage1_per_class must be divisible by 4"
        per_ck = stage1_per_class // 4
        myths = [f for f in all_fams if f["half"] == "myth"][:stage1_per_class]
        ctrls: List[Dict[str, Any]] = []
        for ck in sorted({f["control_kind"] for f in all_fams if f["half"] == "control"}):
            ctrls.extend([f for f in all_fams if f["control_kind"] == ck][:per_ck])
        fams = myths + ctrls
    else:
        fams = all_fams[:max_fams]

    done: Dict[str, Dict[str, Any]] = {}
    if RAW_JSONL.exists():
        with open(RAW_JSONL, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done[r["id"]] = r
    print(
        f"B1 GENERATE ({writer_backend}, cap=${cap_usd:.2f}, det_moves<={max_det_setting_moves}): "
        f"{len(done)}/{len(fams)*5} already complete (target fams={len(fams)})",
        flush=True,
    )
    todo_fams = [f for f in fams if any(f"b1_{int(f['fam_idx']):03d}_r{r}" not in done for r in range(5))]
    if not todo_fams:
        return

    snap = {
        int(f["fam_idx"]): {r: done[f"b1_{int(f['fam_idx']):03d}_r{r}"] for r in range(5) if f"b1_{int(f['fam_idx']):03d}_r{r}" in done}
        for f in todo_fams
    }
    proc = _start_inkling_server(port=port, n_slots=n_workers) if writer_backend == "inkling_local" else None
    fail_log = OUT_DATA_DIR / "b1_classic_det_fail_log.jsonl"
    t0 = time.time()
    errs = 0
    total_det_moves = 0
    try:
        def work_fam(fam: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
            fi = int(fam["fam_idx"])
            rot = settings_rotation_for_b1_family(fi)
            sets = rot[:5]
            cur_rows = dict(snap[fi])
            cur_txts = {r: row["text"] for r, row in cur_rows.items()}
            used_settings = set(sets) | {row["setting"] for row in cur_rows.values()}
            det_moves_used = 0
            new_rows, fail_rows = [], []
            for r_idx in range(5):
                if r_idx in cur_txts:
                    continue
                target_setting = sets[r_idx]
                slot_row = None
                last_exc: Exception | None = None
                slot_moves = 0
                # Try assigned setting first; if deterministic gates fail after all tries, move to next unused
                # setting in the family's deterministic rotation and try again (<= max_det_setting_moves per family).
                while True:
                    try:
                        slot_row = _gen_one_b1_story(
                            port, fam, r_idx, target_setting, list(cur_txts.values()),
                            writer_backend=writer_backend,
                            seed_offset=slot_moves * 500000 + det_moves_used * 100000,
                            tag="b1_classic", cap_usd=cap_usd,
                        )
                        slot_row["det_setting_moves_on_slot"] = slot_moves
                        break
                    except OR_CLI.SpendCapReachedError:
                        raise
                    except Exception as e:
                        last_exc = e
                        if det_moves_used >= max_det_setting_moves:
                            break
                        next_unused = next((st for st in rot if st not in used_settings), None)
                        if next_unused is None:
                            break
                        det_moves_used += 1
                        slot_moves += 1
                        used_settings.add(next_unused)
                        target_setting = next_unused
                if slot_row is not None:
                    cur_txts[r_idx] = slot_row["text"]
                    new_rows.append(slot_row)
                else:
                    fail_rows.append({
                        "fam_idx": fi,
                        "fam_id": fam["fam_id"],
                        "half": fam["half"],
                        "control_kind": fam["control_kind"],
                        "retelling": r_idx,
                        "error": str(last_exc),
                        "tries": 7 * (1 + slot_moves),
                        "det_moves_attempted_on_slot": slot_moves,
                    })
                    print(f"  WARN b1_{fi:03d}_r{r_idx} ({fam['fam_id']}): {last_exc} [det_moves={slot_moves}]", flush=True)
            return new_rows, fail_rows, det_moves_used

        completed = len(fams) - len(todo_fams)
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = {ex.submit(work_fam, fam): fam for fam in todo_fams}
            with open(RAW_JSONL, "a", encoding="utf-8") as out_f, open(fail_log, "a", encoding="utf-8") as ff:
                for fut in concurrent.futures.as_completed(futs):
                    rows, fail_rows, d_moves = fut.result()
                    errs += len(fail_rows)
                    total_det_moves += d_moves
                    for r in rows:
                        done[r["id"]] = r
                        out_f.write(json.dumps(r) + "\n")
                    for fr in fail_rows:
                        ff.write(json.dumps(fr) + "\n")
                    out_f.flush()
                    ff.flush()
                    completed += 1
                    if completed % 20 == 0 or completed == len(fams):
                        sp = OR_CLI.get_spend_summary()["total_cost_usd"] if writer_backend == "openrouter" else 0.0
                        print(f"  B1 GEN fams {completed}/{len(fams)} stories={len(done)} errs={errs} det_moves={total_det_moves} spend=${sp:.4f} ({time.time()-t0:.0f}s)", flush=True)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
    sp = OR_CLI.get_spend_summary()["total_cost_usd"] if writer_backend == "openrouter" else 0.0
    print(f"B1_GENERATE_DONE stories={len(done)}/{len(fams)*5} errs={errs} det_moves={total_det_moves} spend=${sp:.4f} in {time.time()-t0:.0f}s", flush=True)


def cmd_verify(
    writer_backend: str = "openrouter",
    port: int = 8183,
    repair_rounds: int = 2,
    allow_setting_move: bool = True,
    cap_usd: float = OR_CLI.DEFAULT_SPEND_CAP_USD,
) -> None:
    """Sequential Qwen3.8-27B-MLX-8bit verification + Deviation 5 Point 8 per-slot repair
    (at most 2 rounds with verifier note, then re-verify whole family; if a slot still fails,
    move it once to the next unused setting in the family's rotation and re-verify whole family).
    Identical rule applied to every class."""
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    _, _, _, qwen27_mlx = _resolve_gen_paths()
    assert RAW_JSONL.exists(), f"Missing {RAW_JSONL}"
    fam_by_idx = {int(f["fam_idx"]): f for f in TAX.get_all_b1_families()}
    raw_by_id: Dict[str, Dict[str, Any]] = {}
    by_fam: Dict[int, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    with open(RAW_JSONL, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                raw_by_id[r["id"]] = r
                by_fam[int(r["fam_idx"])][int(r["retelling"])] = r

    ver_map: Dict[int, Dict[str, Any]] = {}
    if VER_JSONL.exists():
        with open(VER_JSONL, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    v = json.loads(line)
                    ver_map[int(v["fam_idx"])] = v

    todo = []
    for fi, rdict in sorted(by_fam.items()):
        if len(rdict) != 5:
            continue
        rs = [rdict[k] for k in range(5)]
        sig = hashlib.sha1("|".join(r["text"] for r in rs).encode("utf-8")).hexdigest()
        if fi not in ver_map or ver_map[fi].get("sig") != sig:
            todo.append((fi, rs, sig))
    print(
        f"B1 VERIFY: {len(todo)} complete 5-story families to audit with Qwen3.8-27B "
        f"(repair_rounds={repair_rounds}, allow_setting_move={allow_setting_move}, writer={writer_backend})",
        flush=True,
    )
    if not todo:
        return

    def _save_ver():
        tmp = VER_JSONL.with_suffix(".tmp.jsonl")
        with open(tmp, "w", encoding="utf-8") as wf:
            for k in sorted(ver_map):
                wf.write(json.dumps(ver_map[k]) + "\n")
        os.replace(tmp, VER_JSONL)

    def _save_raw():
        tmp = RAW_JSONL.with_suffix(".tmp.jsonl")
        with open(tmp, "w", encoding="utf-8") as wf:
            for rid in sorted(raw_by_id):
                wf.write(json.dumps(raw_by_id[rid]) + "\n")
        os.replace(tmp, RAW_JSONL)

    def _audit_once(model, tok, sampler, rs_list: List[Dict[str, Any]]) -> Tuple[List[int], Dict[str, str]]:
        pat = rs_list[0]["pattern"]
        fid = rs_list[0]["fam_id"]
        block = "\n".join(f"[{r['retelling']}] ({r['setting']}): {r['text']}" for r in rs_list)
        prompt = (
            f"Audit these 5 modern vignettes against the underlying pattern.\n"
            f"Pattern ({fid}): {pat}\n\n{block}\n\n"
            f"For each vignette 0..4, output 1 ONLY if it: (a) faithfully enacts the core causal pattern, "
            f"(b) stays fully disguised in modern everyday prose without naming the myth/concept/jargon, and "
            f"(c) feels distinct in setting and plot details from the other vignettes. Otherwise output 0.\n"
            f'Reply with ONLY valid JSON (verdict array FIRST, brief notes last): {{"ok":[0 or 1, ... 5 ints], "fix":{{"idx":"short reason"}}}}'
        )
        chat_s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        resp = generate(model, tok, prompt=chat_s, max_tokens=600, sampler=sampler, verbose=False)
        resp_c = re.sub(r"<think>.*?(?:</think>|$)", "", resp, flags=re.S).strip()
        m_js = re.search(r"\{.*\}", resp_c, flags=re.S)
        ok_vec, fix_map = [0] * 5, {}
        if m_js:
            try:
                p = json.loads(m_js.group(0))
                if isinstance(p.get("ok"), list) and len(p["ok"]) == 5:
                    ok_vec = [int(bool(x)) for x in p["ok"]]
                    fix_map = {str(k): str(v) for k, v in (p.get("fix") or {}).items()} if isinstance(p.get("fix"), dict) else {}
            except Exception:
                pass
        return ok_vec, fix_map

    t0 = time.time()
    mx.set_cache_limit(2 << 30)
    model = tok = None
    raw_dirty = False
    try:
        model, tok = load(qwen27_mlx)
        sampler = make_sampler(temp=0.0)
        for idx, (fi, rs, sig) in enumerate(todo):
            fid = rs[0]["fam_id"]
            fam_spec = fam_by_idx[fi]
            ok_vec, fix_map = _audit_once(model, tok, sampler, rs)
            initial_ok = list(ok_vec)
            repair_rounds_used = 0
            setting_moves_used = 0
            repair_attempts_added = 0
            used_settings = {r["setting"] for r in rs}

            # Deviation 5 Point 8: up to 2 repair rounds on failed slots with verifier note, re-verifying whole family
            for rr in range(1, repair_rounds + 1):
                if all(x == 1 for x in ok_vec):
                    break
                bad_slots = [k for k in range(5) if ok_vec[k] == 0]
                any_replaced = False
                for r_idx in bad_slots:
                    note = fix_map.get(str(r_idx), "Did not faithfully enact the core causal pattern or disguise rules.")
                    sibs = [rs[j]["text"] for j in range(5) if j != r_idx]
                    try:
                        new_row = _gen_one_b1_story(
                            port, fam_spec, r_idx, rs[r_idx]["setting"], sibs,
                            feedback=f"Verifier note: {note}",
                            max_tries=7,
                            seed_offset=100000 * rr,
                            writer_backend=writer_backend,
                            tag="b1_classic_repair",
                            cap_usd=cap_usd,
                        )
                        repair_attempts_added += int(new_row["gen_attempts"])
                        new_row["total_gen_attempts_incl_repairs"] = int(rs[r_idx].get("total_gen_attempts_incl_repairs", rs[r_idx]["gen_attempts"])) + int(new_row["gen_attempts"])
                        new_row["repair_round"] = rr
                        rs[r_idx] = new_row
                        raw_by_id[new_row["id"]] = new_row
                        raw_dirty = True
                        any_replaced = True
                    except Exception as exc:
                        print(f"  WARN B1 REPAIR r{rr} {fid} slot {r_idx}: {exc}", flush=True)
                if not any_replaced:
                    break
                repair_rounds_used = rr
                ok_vec, fix_map = _audit_once(model, tok, sampler, rs)

            # Deviation 5 Point 8: if any slot still fails, move it ONCE to the next unused setting in the family's rotation
            if allow_setting_move and not all(x == 1 for x in ok_vec):
                bad_slots = [k for k in range(5) if ok_vec[k] == 0]
                rot = settings_rotation_for_b1_family(fi)
                unused = [s for s in rot if s not in used_settings]
                any_moved = False
                for r_idx in bad_slots:
                    if not unused:
                        break
                    new_setting = unused.pop(0)
                    used_settings.add(new_setting)
                    note = fix_map.get(str(r_idx), "Pattern did not fit the previous setting cleanly.")
                    sibs = [rs[j]["text"] for j in range(5) if j != r_idx]
                    try:
                        new_row = _gen_one_b1_story(
                            port, fam_spec, r_idx, new_setting, sibs,
                            feedback=f"Moved to a fresh setting after previous draft failed verifier ({note}). Enact every causal step cleanly in this setting.",
                            max_tries=7,
                            seed_offset=300000,
                            writer_backend=writer_backend,
                            tag="b1_classic_setting_move",
                            cap_usd=cap_usd,
                        )
                        repair_attempts_added += int(new_row["gen_attempts"])
                        new_row["total_gen_attempts_incl_repairs"] = int(rs[r_idx].get("total_gen_attempts_incl_repairs", rs[r_idx]["gen_attempts"])) + int(new_row["gen_attempts"])
                        new_row["moved_from_setting"] = rs[r_idx]["setting"]
                        new_row["setting_moved_once"] = True
                        rs[r_idx] = new_row
                        raw_by_id[new_row["id"]] = new_row
                        raw_dirty = True
                        any_moved = True
                        setting_moves_used += 1
                    except Exception as exc:
                        print(f"  WARN B1 MOVE {fid} slot {r_idx} -> {new_setting}: {exc}", flush=True)
                if any_moved:
                    ok_vec, fix_map = _audit_once(model, tok, sampler, rs)

            final_sig = hashlib.sha1("|".join(r["text"] for r in rs).encode("utf-8")).hexdigest()
            ver_map[fi] = {
                "fam_idx": fi,
                "fam_id": fid,
                "half": rs[0]["half"],
                "control_kind": rs[0]["control_kind"],
                "sig": final_sig,
                "initial_ok": initial_ok,
                "ok": ok_vec,
                "all5_pass": all(x == 1 for x in ok_vec),
                "repair_rounds_used": repair_rounds_used,
                "setting_moves_used": setting_moves_used,
                "repair_attempts_added": repair_attempts_added,
                "settings_used": [r["setting"] for r in rs],
                "fix": fix_map,
            }
            if (idx + 1) % 10 == 0 or idx == len(todo) - 1:
                n_all = sum(1 for v in ver_map.values() if v["all5_pass"])
                sp_now = OR_CLI.get_spend_summary()["total_cost_usd"] if writer_backend == "openrouter" else 0.0
                print(
                    f"  B1 VERIFIED {idx+1}/{len(todo)} | all5_pass={n_all}/{len(ver_map)} "
                    f"| spend=${sp_now:.4f} ({time.time()-t0:.0f}s)",
                    flush=True,
                )
                _save_ver()
                if raw_dirty:
                    _save_raw()
                    raw_dirty = False
    finally:
        if ver_map:
            _save_ver()
        if raw_dirty:
            _save_raw()
        del model, tok
        gc.collect()
        mx.clear_cache()


def eval_pure_lexical_family_loo(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """PURE LEXICAL-ONLY leave-one-retelling-out family retrieval (ZERO neural model states or embeddings!).
    Evaluates word TF-IDF (full + PCA w=8..256), char 3-5-gram TF-IDF, and char_wb 3-5-gram TF-IDF."""
    texts = [r["text"] for r in rows]
    fids = [int(r["fam_idx"]) for r in rows]
    uniq = sorted(set(fids))
    F = len(uniq)
    f_to_c = {f: i for i, f in enumerate(uniq)}
    fc = np.array([f_to_c[f] for f in fids], dtype=np.int32)

    res: Dict[str, float] = {}
    fam_hit_sum = np.zeros(F, dtype=np.float64)
    n_members = 0

    tf_w = AP.TfidfModel("word")
    Gw = AP.centered_gram(tf_w.fit_transform(texts), center=True)
    ev_w = AP.eval_loro_from_gram(Gw, fc, F)
    res["word_tfidf_full"] = round(ev_w["top1"], 6)
    for fi in range(F):
        fam_hit_sum[fi] += float(ev_w["top1_vec"][fc == fi].mean())
    n_members += 1

    for w, Zw in AP.gram_pca_coords(Gw, AP.PCA_WIDTHS).items():
        ev_p = AP.eval_loro_from_gram(AP.centered_gram(Zw, center=True), fc, F)
        res[f"word_tfidf_pca_w{w}"] = round(ev_p["top1"], 6)
        for fi in range(F):
            fam_hit_sum[fi] += float(ev_p["top1_vec"][fc == fi].mean())
        n_members += 1

    for cname in ("char_3_5", "char_wb_3_5"):
        tf_c = AP.TfidfModel(cname)
        ev_c = AP.eval_loro_from_gram(AP.centered_gram(tf_c.fit_transform(texts), center=True), fc, F)
        res[f"{cname}_tfidf_full"] = round(ev_c["top1"], 6)
        for fi in range(F):
            fam_hit_sum[fi] += float(ev_c["top1_vec"][fc == fi].mean())
        n_members += 1

    best_k = max(res.keys(), key=lambda k: res[k])
    fam_mean_leak = {uniq[fi]: float(fam_hit_sum[fi] / n_members) for fi in range(F)}
    return {
        "n_stories": len(rows),
        "n_fams": F,
        "chance": round(1.0 / max(1, F), 6),
        "lexical_top1_by_member": res,
        "strongest_lexical_member": best_k,
        "strongest_lexical_top1": res[best_k],
        "_fam_mean_leak": fam_mean_leak,
    }


def cmd_lex_filter() -> None:
    """PURE LEXICAL-ONLY filter + 133p-2 acceptance-rate stop gate + zero-text split manifest."""
    assert RAW_JSONL.exists() and VER_JSONL.exists(), "Run generate and verify first!"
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

    fams = TAX.get_all_b1_families()
    # Partition candidates by group
    groups = {"myth": [int(f["fam_idx"]) for f in fams if f["half"] == "myth"]}
    for ck in CONTROL_KINDS:
        groups[ck] = [int(f["fam_idx"]) for f in fams if f["control_kind"] == ck]

    ver_pass: Dict[str, List[int]] = {}
    acc_rates: Dict[str, float] = {}
    for gname, cands in groups.items():
        comp = [fi for fi in cands if len(by_fam.get(fi, [])) == 5]
        passed = [fi for fi in comp if ver_map.get(fi, {}).get("all5_pass", False)]
        ver_pass[gname] = passed
        acc_rates[gname] = len(passed) / max(1, len(cands))

    myth_acc = acc_rates["myth"]
    ctrl_acc = float(np.mean([acc_rates[ck] for ck in CONTROL_KINDS]))
    acc_disparity = abs(myth_acc - ctrl_acc)
    stop_triggered = acc_disparity > 0.10

    # Pure lexical LOO evaluation on verified myth half and verified control half
    myth_ver_rows = [r for fi in ver_pass["myth"] for r in sorted(by_fam[fi], key=lambda x: x["retelling"])]
    ctrl_ver_fams = [fi for ck in CONTROL_KINDS for fi in ver_pass[ck]]
    ctrl_ver_rows = [r for fi in ctrl_ver_fams for r in sorted(by_fam[fi], key=lambda x: x["retelling"])]
    pre_myth_lex = eval_pure_lexical_family_loo(myth_ver_rows) if myth_ver_rows else {}
    pre_ctrl_lex = eval_pure_lexical_family_loo(ctrl_ver_rows) if ctrl_ver_rows else {}

    # Rank families within each group by lowest lexical-leak score (deterministic tie-break by fam_idx)
    myth_ranked = sorted(ver_pass["myth"], key=lambda fi: (pre_myth_lex.get("_fam_mean_leak", {}).get(fi, 1.0), fi))
    chosen_myth = myth_ranked[:TARGET_MYTH_FAMS]
    chosen_ctrl_by_kind: Dict[str, List[int]] = {}
    for ck in CONTROL_KINDS:
        ck_ranked = sorted(ver_pass[ck], key=lambda fi: (pre_ctrl_lex.get("_fam_mean_leak", {}).get(fi, 1.0), fi))
        chosen_ctrl_by_kind[ck] = ck_ranked[:TARGET_PER_CTRL_KIND]

    # Deterministic 50/50 selection/test split stratified by myth and each of the 4 control kinds
    rng = np.random.default_rng(SEED_SPLIT_B1)
    pm = rng.permutation(chosen_myth).tolist()
    sel_myth, test_myth = sorted(pm[:SEL_MYTH_FAMS]), sorted(pm[SEL_MYTH_FAMS:TARGET_MYTH_FAMS])

    sel_ctrl_by_kind, test_ctrl_by_kind = {}, {}
    for ck in CONTROL_KINDS:
        pc = rng.permutation(chosen_ctrl_by_kind[ck]).tolist()
        sel_ctrl_by_kind[ck] = sorted(pc[:SEL_PER_CTRL_KIND])
        test_ctrl_by_kind[ck] = sorted(pc[SEL_PER_CTRL_KIND:TARGET_PER_CTRL_KIND])

    accepted_rows: List[Dict[str, Any]] = []
    for sp, fis in (("selection", sel_myth), ("test", test_myth)):
        for fi in fis:
            for r in sorted(by_fam[fi], key=lambda x: x["retelling"]):
                accepted_rows.append({**r, "split": sp})
    for ck in CONTROL_KINDS:
        for sp, fis in (("selection", sel_ctrl_by_kind[ck]), ("test", test_ctrl_by_kind[ck])):
            for fi in fis:
                for r in sorted(by_fam[fi], key=lambda x: x["retelling"]):
                    accepted_rows.append({**r, "split": sp})

    # Post-filter pure lexical LOO check per half & per split
    post_myth_sel = eval_pure_lexical_family_loo([r for r in accepted_rows if r["half"] == "myth" and r["split"] == "selection"])
    post_myth_test = eval_pure_lexical_family_loo([r for r in accepted_rows if r["half"] == "myth" and r["split"] == "test"])
    post_ctrl_sel = eval_pure_lexical_family_loo([r for r in accepted_rows if r["half"] == "control" and r["split"] == "selection"])
    post_ctrl_test = eval_pure_lexical_family_loo([r for r in accepted_rows if r["half"] == "control" and r["split"] == "test"])

    # Write accepted stories strictly OUTSIDE git
    tmp_acc = ACCEPTED_JSONL.with_suffix(".tmp.jsonl")
    with open(tmp_acc, "w", encoding="utf-8") as wf:
        for r in accepted_rows:
            wf.write(json.dumps(r) + "\n")
    os.replace(tmp_acc, ACCEPTED_JSONL)
    acc_sha = AP.sha256_file(ACCEPTED_JSONL)

    manifest = {
        "item": "133_part_b1_disguised_stories_manifest",
        "zero_text_manifest": True,
        "seed": SEED_SPLIT_B1,
        "target_total_fams": TARGET_MYTH_FAMS + 4 * TARGET_PER_CTRL_KIND,
        "n_accepted_stories": len(accepted_rows),
        "accepted_jsonl_sha256": acc_sha,
        "splits": {
            "myth": {"selection_fam_indices": sel_myth, "test_fam_indices": test_myth},
            "controls_by_kind": {
                ck: {"selection_fam_indices": sel_ctrl_by_kind[ck], "test_fam_indices": test_ctrl_by_kind[ck]}
                for ck in CONTROL_KINDS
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
        "item": "133_part_b1_generation_and_lex_filter",
        "status": "STOP_ACCEPTANCE_DISPARITY_GT_0_10" if stop_triggered else "ACCEPTED_LEXICAL_FILTER_ONLY_NO_MODEL_SCORED",
        "model_states_extracted_or_scored": False,
        "script_sha256": AP.sha256_file(Path(__file__).resolve()),
        "taxonomy_sha256": AP.sha256_file(SCRIPT_DIR / "item133_b1_taxonomy.py"),
        "accepted_jsonl_sha256": acc_sha,
        "manifest_sha256": AP.sha256_file(MANIFEST_JSON),
        "length_distribution_d3d_pre_extraction": {
            "myth": _wc_summary([r for r in accepted_rows if r["half"] == "myth"]),
            "control_pooled": _wc_summary([r for r in accepted_rows if r["half"] == "control"]),
            "by_control_kind": {
                ck: _wc_summary([r for r in accepted_rows if r["control_kind"] == ck]) for ck in CONTROL_KINDS
            },
        },
        "acceptance_rate_check_133p2": {
            "myth_acceptance_rate": round(myth_acc, 6),
            "control_pooled_acceptance_rate": round(ctrl_acc, 6),
            "by_control_kind": {ck: round(acc_rates[ck], 6) for ck in CONTROL_KINDS},
            "abs_disparity_myth_vs_control": round(acc_disparity, 6),
            "stop_rule_triggered": stop_triggered,
        },
        "pre_filter_lexical_loo": {"myth": strip_priv(pre_myth_lex), "control": strip_priv(pre_ctrl_lex)},
        "post_filter_lexical_loo": {
            "myth_selection": strip_priv(post_myth_sel),
            "myth_test": strip_priv(post_myth_test),
            "control_selection": strip_priv(post_ctrl_sel),
            "control_test": strip_priv(post_ctrl_test),
            "all_splits_le_0_20": all(
                x["strongest_lexical_top1"] <= LEX_TOP1_TARGET
                for x in (post_myth_sel, post_myth_test, post_ctrl_sel, post_ctrl_test)
            ),
        },
    }
    FILTER_REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"B1_LEX_FILTER_DONE accepted={len(accepted_rows)} sha256={acc_sha[:12]} stop_133p2={stop_triggered}", flush=True)


def run_self_test() -> None:
    fams = TAX.get_all_b1_families()
    counts = Counter(f["control_kind"] for f in fams)
    assert len(fams) == CAND_TOTAL_FAMS, f"Expected {CAND_TOTAL_FAMS} candidate fams, got {len(fams)}"
    assert counts["myth"] == CAND_MYTH_FAMS, counts
    for ck in CONTROL_KINDS:
        assert counts[ck] == CAND_PER_CTRL_KIND, f"{ck}={counts[ck]} != {CAND_PER_CTRL_KIND}"
    fids = [f["fam_id"] for f in fams]
    assert len(set(fids)) == CAND_TOTAL_FAMS, f"Duplicate fam_id in B1 taxonomy: {CAND_TOTAL_FAMS - len(set(fids))}"

    # Verify ZERO overlap with myth229's 200 families!
    sys.path.insert(0, str(REPO_ROOT / "bench/archetypes/fluent"))
    import myth_proto229 as M229
    old_fids = {x[0] for x in M229.MYTH_FAMILIES} | {x[0] for x in M229.MECH_FAMILIES}
    overlap = old_fids & set(fids)
    assert not overlap, f"B1 overlaps myth229 families: {overlap}"

    # Verify 50 distinct settings, full rotation, & Deviation 5 prompt mechanics
    assert len(TAX.B1_MODERN_SETTINGS) == 50 and len(set(TAX.B1_MODERN_SETTINGS)) == 50
    for fi in range(len(fams)):
        rot = settings_rotation_for_b1_family(fi)
        s5 = settings_for_b1_family(fi)
        assert len(rot) == 50 and len(set(rot)) == 50 and rot[:5] == s5
    assert "115 to 130 words" in B1_GEN_SYS and "no quoted speech" in B1_GEN_SYS.lower()

    # Synthetic pure-lexical LOO test (ZERO real data)
    rng = np.random.default_rng(13371)
    vocab = [f"word{i}" for i in range(600)]
    syn_rows = []
    for fi in range(25):
        for r in range(5):
            syn_rows.append({"fam_idx": fi, "text": " ".join(rng.choice(vocab, size=50, replace=True).tolist())})
    ev = eval_pure_lexical_family_loo(syn_rows)
    assert 0.0 <= ev["strongest_lexical_top1"] <= 1.0
    print(
        f"B1_BUILDER_SELF_TEST_OK fams={CAND_TOTAL_FAMS} ({CAND_MYTH_FAMS}_myth+{CAND_PER_CTRL_KIND}x4_ctrl) "
        f"target_accepted=960 (240+240/class) zero_overlap_myth229=True settings=50 syn_lex_t1={ev['strongest_lexical_top1']:.4f}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 133 Part B1 (133p/133ab, 240+240/class): Generation & Pure Lexical Filtering ONLY.")
    ap.add_argument("--phase", choices=("self-test", "generate", "verify", "lex-filter"), default="self-test")
    ap.add_argument("--writer", choices=("openrouter", "inkling_local"), default="openrouter")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--port", type=int, default=8183)
    ap.add_argument("--max-fams", type=int, default=CAND_TOTAL_FAMS)
    ap.add_argument("--stage1-per-class", type=int, default=0)
    ap.add_argument("--max-det-moves", type=int, default=2)
    ap.add_argument("--repair-rounds", type=int, default=2)
    ap.add_argument("--no-setting-move", action="store_true")
    ap.add_argument("--cap-usd", type=float, default=OR_CLI.DEFAULT_SPEND_CAP_USD)
    args = ap.parse_args()

    if args.phase == "self-test":
        run_self_test()
    elif args.phase == "generate":
        cmd_generate(
            n_workers=args.workers, port=args.port, max_fams=args.max_fams,
            writer_backend=args.writer, stage1_per_class=args.stage1_per_class,
            max_det_setting_moves=args.max_det_moves, cap_usd=args.cap_usd,
        )
    elif args.phase == "verify":
        cmd_verify(
            writer_backend=args.writer, port=args.port,
            repair_rounds=args.repair_rounds, allow_setting_move=not args.no_setting_move,
            cap_usd=args.cap_usd,
        )
    elif args.phase == "lex-filter":
        cmd_lex_filter()


if __name__ == "__main__":
    main()
