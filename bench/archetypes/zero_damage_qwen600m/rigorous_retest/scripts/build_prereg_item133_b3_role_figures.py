#!/usr/bin/env python3
"""Item 133 Part B3 (133ac, Author Choice 2): Figures & Control Role Families — Generation & Lexical Filtering ONLY.

STRICT GATE (Author Choice 2):
  - Generation + Qwen3.8 faithfulness verification + PURE LEXICAL-ONLY filtering ONLY.
  - NO model state from any B3 story is extracted or scored by this script.
  - ALL story text is written strictly outside git under ~/systemone/item133_probe_v1_data/part_b3_role_figures/.
  - ONLY zero-text manifests and lexical filter statistics are ever committed to git.

Design (133ac + Author Choice 2, margin = 0.10 conservative size):
  - 4 role families x 8 fixed roles each = 32 roles total:
      1. jung_figures:     Hero, Shadow, Trickster, Wise_Old_Man, Great_Mother, Persona, Anima_Animus, Threshold_Guardian
      2. office_workplace: Auditor, Negotiator, Scheduler, Trainer, Procurement_Buyer, Compliance_Officer, Data_Archivist, Facilities_Repair
      3. ship_crew:        Navigator, Helmsman, Lookout, Quartermaster, Bosun, Chief_Engineer, Ship_Cook, Radio_Operator
      4. hospital_staff:   Triage_Nurse, Surgeon, Anesthesiologist, Pharmacist, Radiologist, Physical_Therapist, Discharge_Coordinator, Hospital_Orderly
  - 124 pre-registered candidate settings per role family (16-setting buffer above the 108 target = 54 selection + 54 test settings per family = 3,456 target accepted stories).
  - Role nouns, inflections, and direct synonyms are strictly BANNED from all stories.
  - Identical generator (Inkling-2-Mini-IQ4_NL + DSpark via llama-server), identical verifier (Qwen3.8-27B-MLX-8bit, strictly sequential), and identical lexical disguise-by-construction (per-role dynamic top-overused content-word avoidance + lexical-only leave-one-setting-out filter).
  - 133p-2 stop rule: if acceptance rates differ by > 0.10 between jung_figures and any control role family (or pooled controls), STOP and report rather than balancing by force.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import os
import re
import socket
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
import item133_b3_settings as B3_SETS
import openrouter_item133_client as OR_CLI

OUT_DATA_DIR = SYSTEMONE_ROOT / "item133_probe_v1_data" / "part_b3_role_figures"
RAW_JSONL = OUT_DATA_DIR / "b3_raw.jsonl"
VER_JSONL = OUT_DATA_DIR / "b3_verified.jsonl"
ACCEPTED_JSONL = OUT_DATA_DIR / "b3_accepted_6848.jsonl"
V4_DIR = REPO_ROOT / "bench/archetypes/zero_damage_qwen600m/rigorous_retest/v4_reasoning_unlock"
MANIFEST_JSON = V4_DIR / "item133_b3_manifest.json"
FILTER_REPORT_JSON = V4_DIR / "prereg_item133_b3_generation_and_lex_filter_report.json"

TARGET_SETTINGS_PER_FAMILY = 214  # Deviation 7 (2026-11-30): 107 selection + 107 test (family contrast no longer scored)
SEL_SETTINGS_PER_FAMILY = 107
TEST_SETTINGS_PER_FAMILY = 107
CAND_SETTINGS_PER_FAMILY = 250  # Supply Top-Up Deviation (2026-12-01 11:10 PT): raised 230->250 (settings 230..249 from same 460 pool)
SEED_SPLIT_B3 = 13373

STOPWORDS = {
    "the", "and", "that", "have", "for", "not", "with", "you", "this", "but", "his", "from", "they",
    "say", "her", "she", "will", "one", "all", "would", "there", "their", "what", "out", "about",
    "who", "get", "which", "when", "make", "can", "like", "time", "just", "him", "know", "take",
    "into", "year", "your", "good", "some", "could", "them", "see", "other", "than", "then", "now",
    "look", "only", "come", "its", "over", "think", "also", "back", "after", "use", "two", "how",
    "our", "work", "first", "well", "way", "even", "new", "want", "because", "any", "these", "give",
    "day", "most", "before", "through", "where", "while", "each", "under", "still", "around", "while",
    "every", "between", "without", "until", "during", "again", "both", "such", "been", "were", "being",
    "very", "much", "more", "most", "down", "upon", "into", "onto", "across", "along", "behind",
    "beside", "beyond", "near", "toward", "towards", "inside", "outside", "against", "within", "never",
    "always", "often", "already", "almost", "enough", "rather", "quite", "soon", "later", "early",
    "once", "twice", "next", "last", "same", "own", "few", "many", "several", "another", "others",
}

ARCHAIC_AND_META_BAN = re.compile(
    r"\b(archetype|archetypes|archetypal|jung|jungian|myth|myths|mythic|mythical|fable|fables|"
    r"folktale|legend|parable|allegory|king|queen|prince|princess|castle|sword|dragon|wizard|"
    r"witch|spell|magic|magical|god|goddess|oracle|prophecy|role\s+of|embodies|represents)\b",
    re.I,
)
PREFIX_BAN = re.compile(
    r"^\s*(?:[#\-*\"'\u201c]|(?:title|beat|sentence|story|vignette|scene|role|character)\s*\d*\s*:|\(?1[\).]\s)",
    re.I,
)

# ---------------------------------------------------------------------------
# 4 Role Families x 8 Roles each (Deviation 6 B3 v3 redesign, 2026-11-30):
#   - jung_figures:        target (unchanged; Stage 1 v2 stories kept)
#   - office_workplace:    occupational reference ONLY, excluded from headline contrast (Stage 1 v2 kept)
#   - belbin_team:         interpersonal role system replacing ship_crew
#   - benne_sheats_group:  interpersonal role system replacing hospital_staff
# One shared setting pool (jung_figures settings) for all 4 families; role names
# are internal labels only; one uniform ban rule (title + inflections + <= 6
# job-title synonyms per role; ZERO tools, objects, or places; shown to writer).
# ---------------------------------------------------------------------------

ROLE_BAN_SPECS: Dict[str, List[Tuple[str, Tuple[str, ...], Tuple[str, ...]]]] = {
    "jung_figures": [
        ("Hero", ("hero", "heroes", "heroic", "heroism", "heroine", "heroines"), ("champion", "champions", "savior", "saviour")),
        ("Shadow", ("shadow", "shadows", "shadowy", "shadowed"), ("alter ego", "dark side", "nemesis")),
        ("Trickster", ("trickster", "tricksters"), ("prankster", "jester", "joker", "mischief-maker", "rogue")),
        ("Wise_Old_Man", ("wise old man", "wise man", "wise woman", "wise elder"), ("sage", "sages", "mentor", "mentors", "elder", "guru")),
        ("Great_Mother", ("great mother", "mother", "mothers", "motherly", "maternal"), ("matriarch", "caretaker", "caregiver", "nurturer", "protector")),
        ("Persona", ("persona", "personas"), ("impostor", "imposter", "pretender")),
        ("Anima_Animus", ("anima", "animus"), ("muse", "muses", "soulmate", "counterpart")),
        ("Threshold_Guardian", ("threshold guardian", "guardian", "guardians"), ("gatekeeper", "gatekeepers", "sentinel", "watchman", "bouncer", "warden")),
    ],
    "office_workplace": [
        ("Auditor", ("auditor", "auditors", "audit", "audits", "audited", "auditing"), ("accountant", "inspector", "bookkeeper", "examiner", "comptroller")),
        ("Negotiator", ("negotiator", "negotiators", "negotiate", "negotiates", "negotiated", "negotiating", "negotiation"), ("mediator", "broker", "arbitrator", "bargainer", "conciliator")),
        ("Scheduler", ("scheduler", "schedulers", "schedule", "schedules", "scheduled", "scheduling"), ("planner", "dispatcher", "coordinator")),
        ("Trainer", ("trainer", "trainers", "trainee", "trainees", "training"), ("instructor", "coach", "mentor", "tutor", "educator")),
        ("Procurement_Buyer", ("procurement buyer", "procurement officer", "buyer", "buyers", "procurement"), ("purchaser", "purchasers", "purchasing agent", "sourcer", "merchandiser")),
        ("Compliance_Officer", ("compliance officer", "compliance officers", "compliance"), ("regulator", "regulators", "inspector", "lawyer", "attorney", "ombudsman")),
        ("Data_Archivist", ("data archivist", "archivist", "archivists"), ("librarian", "cataloger", "cataloguer", "curator", "records manager")),
        ("Facilities_Repair", ("facilities repair", "facilities manager", "repairman", "repairwoman", "repairperson"), ("technician", "technicians", "mechanic", "handyman", "janitor", "custodian")),
    ],
    "belbin_team": [
        ("Plant", ("plant", "plants"), ("innovator", "inventor", "visionary", "ideator", "brainstormer", "maverick")),
        ("Resource_Investigator", ("resource investigator", "investigator", "investigators"), ("networker", "scout", "liaison", "connector", "prospector", "explorer")),
        ("Coordinator", ("coordinator", "coordinators", "coordinate", "coordinates", "coordinated", "coordinating"), ("chairperson", "chairman", "facilitator", "organizer", "organiser", "orchestrator")),
        ("Shaper", ("shaper", "shapers"), ("taskmaster", "driver", "pusher", "pacemaker", "enforcer", "challenger")),
        ("Monitor_Evaluator", ("monitor evaluator", "monitor", "monitors", "evaluator", "evaluators"), ("analyst", "critic", "judge", "appraiser", "assessor", "skeptic")),
        ("Teamworker", ("teamworker", "teamworkers", "team worker", "team player"), ("peacemaker", "diplomat", "mediator", "conciliator", "harmonizer", "supporter")),
        ("Implementer", ("implementer", "implementers", "implement", "implements", "implemented", "implementing"), ("executor", "organizer", "organiser", "operator", "administrator", "planner")),
        ("Completer_Finisher", ("completer finisher", "completer", "completers", "finisher", "finishers"), ("perfectionist", "proofreader", "inspector", "checker", "polisher", "detailer")),
    ],
    "benne_sheats_group": [
        ("Initiator", ("initiator", "initiators", "initiate", "initiates", "initiated", "initiating"), ("starter", "instigator", "proposer", "catalyst", "pioneer", "sparkplug")),
        ("Information_Seeker", ("information seeker", "seeker", "seekers"), ("questioner", "inquirer", "fact-checker", "researcher", "investigator", "prober")),
        ("Elaborator", ("elaborator", "elaborators", "elaborate", "elaborates", "elaborated", "elaborating"), ("explainer", "expander", "clarifier", "illustrator", "developer", "interpreter")),
        ("Evaluator_Critic", ("evaluator critic", "evaluator", "evaluators", "critic", "critics"), ("judge", "assessor", "appraiser", "skeptic", "reviewer", "auditor")),
        ("Energizer", ("energizer", "energizers", "energize", "energizes", "energized", "energizing"), ("motivator", "cheerleader", "stimulator", "pacemaker", "rallyer", "galvanizer")),
        ("Encourager", ("encourager", "encouragers", "encourage", "encourages", "encouraged", "encouraging"), ("supporter", "booster", "affirmer", "validator", "uplifter", "ally")),
        ("Harmonizer", ("harmonizer", "harmonizers", "harmonize", "harmonizes", "harmonized", "harmonizing"), ("peacemaker", "mediator", "conciliator", "reconciler", "diplomat", "pacifier")),
        ("Gatekeeper_Expediter", ("gatekeeper expediter", "gatekeeper", "gatekeepers", "expediter", "expediters", "expeditor"), ("moderator", "chairperson", "facilitator", "timekeeper", "referee", "host")),
    ],
}


def _flatten_ban_words(fam_key: str) -> Tuple[str, ...]:
    seen: List[str] = []
    for _rname, title_infls, syns in ROLE_BAN_SPECS[fam_key]:
        for w in title_infls + syns:
            if w not in seen:
                seen.append(w)
    return tuple(seen)


ROLE_FAMILIES: Dict[str, Dict[str, Any]] = {
    "jung_figures": {
        "kind": "target_jung",
        "roles": [
            ("Hero", "steps forward willingly into an uncertain personal risk on behalf of the group, persists through a concrete setback, and earns a hard-won breakthrough for everyone"),
            ("Shadow", "carries a disowned resentment or hidden selfish impulse the group prefers to deny, surfacing awkward truths that force others to confront what they swept under the rug"),
            ("Trickster", "upsets a rigid, self-important routine with an unexpected playful reversal that exposes absurdity and opens an unconventional way forward"),
            ("Wise_Old_Man", "listens calmly without rushing to intervene, offers one spare penetrating question or quiet historical parallel, and lets the others discover the decisive insight themselves"),
            ("Great_Mother", "creates an unhurried protective shelter during strain, tends quietly to practical physical needs, and steadies frightened newcomers without demanding credit"),
            ("Persona", "maintains a meticulously polished public face tailored to outsiders' expectations while quietly concealing private exhaustion or doubt underneath"),
            ("Anima_Animus", "draws a guarded colleague out of rigid habit through unexpected emotional attunement, sparking a vivid creative shift that neither could reach alone"),
            ("Threshold_Guardian", "blocks an untested newcomer at an entry boundary with an exacting practical test, stepping aside with quiet respect only after real readiness is proven"),
        ],
        "ban_words": _flatten_ban_words("jung_figures"),
    },
    "office_workplace": {
        "kind": "reference_office_excluded_from_headline",
        "roles": [
            ("Auditor", "traces two figures that do not match back to the original records, calmly flags the overlooked difference, and leaves a clear trail so it can be corrected"),
            ("Negotiator", "hears out two deadlocked parties with competing priorities, uncovers a concession both could accept, and brings them to a firm agreement"),
            ("Scheduler", "rearranges overlapping deadlines, handoffs and shared spaces after a sudden delay spreads across several groups, so that nothing collides"),
            ("Trainer", "walks an unsure newcomer step by step through a tricky procedure, lets them practise safely on a real task, and gives precise corrections"),
            ("Procurement_Buyer", "compares rival outside offers for quality and reliability, spots hidden extra costs in the small print, and secures a dependable agreement"),
            ("Compliance_Officer", "catches a shortcut that would break a mandatory rule, halts the work before it goes ahead, and helps redesign the step properly"),
            ("Data_Archivist", "recovers an important older document scattered across neglected storage, sets a consistent way of labelling versions, and makes it easy for others to find later"),
            ("Facilities_Repair", "diagnoses an intermittent fault in shared equipment, improvises a safe temporary workaround, and restores normal running before the busiest hours"),
        ],
        "ban_words": _flatten_ban_words("office_workplace"),
    },
    "belbin_team": {
        "kind": "control_interpersonal_belbin",
        "roles": [
            ("Plant", "approaches a stuck shared problem from an odd private angle, offers an idea the others first dismiss as impractical, and turns out to be right once someone tries it"),
            ("Resource_Investigator", "wanders outside the group with easy curiosity, comes back with a useful contact or a borrowed idea, and loses interest once the first excitement fades"),
            ("Coordinator", "draws out what each person is best suited to, states the common aim plainly, and shares out the work without keeping the best part for themselves"),
            ("Shaper", "pushes a drifting group hard toward a decision, challenges every excuse to the point of friction, and gets things moving at the cost of a few bruised feelings"),
            ("Monitor_Evaluator", "stands coolly apart from the group's enthusiasm, weighs each option slowly and without favour, and delivers an unwelcome but accurate judgment"),
            ("Teamworker", "senses friction building between two colleagues, eases it with quiet tact and small kindnesses, and declines to take a side when pressed"),
            ("Implementer", "turns a loose agreement into an orderly routine, holds to the plan with stubborn discipline, and resists a late change of direction"),
            ("Completer_Finisher", "frets over small flaws the others have stopped noticing, rechecks the finished work alone, and will not release it until the last detail is right"),
        ],
        "ban_words": _flatten_ban_words("belbin_team"),
    },
    "benne_sheats_group": {
        "kind": "control_interpersonal_benne_sheats",
        "roles": [
            ("Initiator", "breaks a group's hesitation by proposing a first concrete step, suggests a fresh way of going about the effort, and gets the others started"),
            ("Information_Seeker", "interrupts a confident discussion to ask what is actually known, presses for the missing facts, and will not move on until someone checks"),
            ("Elaborator", "takes up another person's half-formed suggestion, spells out how it would work in practice, and shows the others what would follow from it"),
            ("Evaluator_Critic", "holds the group's work against the standard it set for itself, names plainly where it falls short, and questions whether the plan is realistic"),
            ("Energizer", "lifts a tired group's pace with restless enthusiasm, prods them into attempting more than they intended, and keeps things moving when attention sags"),
            ("Encourager", "notices a hesitant person's small contribution, praises it warmly in front of the others, and leaves them feeling their part matters"),
            ("Harmonizer", "steps between two quarrelling people, eases the tension with a light remark, and helps each see the other's point"),
            ("Gatekeeper_Expediter", "notices who has not been heard, opens a space for the quiet person to speak, and gently reins in the one who has been dominating"),
        ],
        "ban_words": _flatten_ban_words("benne_sheats_group"),
    },
}

# ---------------------------------------------------------------------------
# Deviation 5 + Deviation 7: ONE shared setting pool for all 4 families
# (first 230 candidate settings of jung_figures pool -> 214 target = 107 sel + 107 test).
# ---------------------------------------------------------------------------
SHARED_B3_SETTINGS: List[str] = list(B3_SETS.B3_SETTINGS_BY_FAMILY["jung_figures"][:CAND_SETTINGS_PER_FAMILY])
SETTINGS_BY_FAMILY: Dict[str, List[str]] = {fk: SHARED_B3_SETTINGS for fk in ROLE_FAMILIES}


def content_tokens(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z]{4,}", text.lower()) if t not in STOPWORDS]


def content_jaccard(a: str, b: str) -> float:
    sa, sb = set(content_tokens(a)), set(content_tokens(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def build_ban_regex(fam_key: str) -> re.Pattern:
    words = ROLE_FAMILIES[fam_key]["ban_words"]
    return re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b", re.I)


def build_all_slots() -> List[Dict[str, Any]]:
    slots: List[Dict[str, Any]] = []
    for fam_key, cfg in ROLE_FAMILIES.items():
        settings = SETTINGS_BY_FAMILY[fam_key]
        for s_idx, setting in enumerate(settings):
            for r_idx, (role_name, role_desc) in enumerate(cfg["roles"]):
                slots.append({
                    "id": f"b3_{fam_key}_s{s_idx:03d}_r{r_idx}_{role_name}",
                    "role_family": fam_key,
                    "kind": cfg["kind"],
                    "setting_idx": s_idx,
                    "setting": setting,
                    "role_idx": r_idx,
                    "role": role_name,
                    "role_desc": role_desc,
                })
    return slots


def check_b3_story_deterministic(
    text: str,
    fam_key: str,
    ban_re: re.Pattern,
    avoid_words: Sequence[str],
    recent_same_role_texts: Sequence[str],
    setting_text: str = "",
) -> Tuple[bool, str]:
    txt = " ".join(text.strip().split())
    if not txt:
        return False, "empty"
    if PREFIX_BAN.search(txt):
        return False, "prefix_label"
    if ARCHAIC_AND_META_BAN.search(txt):
        return False, "archaic_or_meta_ban"
    setting_l = setting_text.lower()
    for m_ban in ban_re.finditer(txt):
        w_hit = m_ban.group(0).lower()
        if setting_l and re.search(r"\b" + re.escape(w_hit) + r"\b", setting_l):
            continue
        return False, f"role_ban:{w_hit}"
    wc = len(txt.split())
    if wc < 75 or wc > 130:
        return False, f"word_count:{wc}"
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", txt) if s.strip()]
    if len(sents) != 4:
        return False, f"sentences:{len(sents)}"
    toks = set(content_tokens(txt))
    avoid_hits = toks & set(avoid_words)
    if len(avoid_hits) > 2:
        return False, f"overused_role_words:{sorted(avoid_hits)[:4]}"
    if recent_same_role_texts:
        max_j = max(content_jaccard(txt, prev) for prev in recent_same_role_texts[-12:])
        if max_j > 0.14:
            return False, f"same_role_jaccard:{max_j:.3f}"
    return True, "ok"


# ---------------------------------------------------------------------------
# Inkling-2-Mini server helpers (identical to myth_proto229.py)
# ---------------------------------------------------------------------------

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


def _start_inkling_server(port: int = 8184, n_slots: int = 4) -> subprocess.Popen:
    inkling_gguf, dspark_gguf, llama_srv, _ = _resolve_gen_paths()
    assert Path(inkling_gguf).exists(), f"Missing Inkling GGUF: {inkling_gguf}"
    assert Path(llama_srv).exists(), f"Missing llama-server: {llama_srv}"
    cmd = [llama_srv, "-m", inkling_gguf]
    if Path(dspark_gguf).exists():
        cmd += ["-md", dspark_gguf, "--spec-type", "draft-dspark", "-ngld", "999"]
    cmd += [
        "-ngl", "999", "-c", str(2048 * n_slots), "-np", str(n_slots),
        "--host", "127.0.0.1", "--port", str(port),
        "--reasoning-format", "deepseek", "--reasoning-effort", "low", "--reasoning-budget", "96",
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
        "max_tokens": 420,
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


B3_GEN_SYS = (
    "You are a concise realist fiction writer. Write one grounded, contemporary 4-sentence vignette "
    "(85 to 118 words) in plain everyday English portraying a specific functional figure purely through concrete "
    "setting-specific actions, choices, and interactions. NEVER use any job title, role name, archetype label, "
    "myth/psychology jargon, or avoided words. Output ONLY the single plain 4-sentence paragraph."
)


def cmd_generate(
    n_workers: int = 16,
    port: int = 8184,
    max_settings: int = CAND_SETTINGS_PER_FAMILY,
    writer_backend: str = "openrouter",
    families_filter: Sequence[str] | None = None,
    cap_usd: float = OR_CLI.DEFAULT_SPEND_CAP_USD,
) -> None:
    OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    fam_set = set(families_filter) if families_filter else set(ROLE_FAMILIES.keys())
    slots = [s for s in build_all_slots() if s["setting_idx"] < max_settings and s["role_family"] in fam_set]
    done: Dict[str, Dict[str, Any]] = {}
    if RAW_JSONL.exists():
        with open(RAW_JSONL, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done[r["id"]] = r
    done_in_scope = sum(1 for s in slots if s["id"] in done)
    print(f"B3 GENERATE ({writer_backend}, fams={sorted(fam_set)}, cap=${cap_usd:.2f}): {done_in_scope}/{len(slots)} already complete", flush=True)
    if done_in_scope == len(slots):
        return

    # Track per-(role_family, role) content-word counts for dynamic disguise-by-construction!
    role_word_counts: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    role_recent_texts: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for r in done.values():
        key = (r["role_family"], r["role"])
        role_word_counts[key].update(set(content_tokens(r["text"])))
        role_recent_texts[key].append(r["text"])

    ban_res = {fk: build_ban_regex(fk) for fk in ROLE_FAMILIES}
    by_setting: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for s in slots:
        if s["id"] not in done:
            by_setting[(s["role_family"], s["setting_idx"])].append(s)

    todo_groups = sorted(by_setting.items(), key=lambda kv: (kv[0][1], kv[0][0]))
    proc = _start_inkling_server(port=port, n_slots=n_workers) if writer_backend == "inkling_local" else None
    fail_log = OUT_DATA_DIR / "b3_det_fail_log.jsonl"
    t0 = time.time()
    errs = 0
    try:
        def gen_slot(s: Dict[str, Any], avoid_list: List[str], recent_txts: List[str]) -> Dict[str, Any]:
            fk = s["role_family"]
            ban_re = ban_res[fk]
            setting_l = s["setting"].lower()
            # Deviation 5 Point 4: show the family's ban list to the writer in the prompt!
            fam_bans = [
                w for w in ROLE_FAMILIES[fk]["ban_words"]
                if not re.search(r"\b" + re.escape(w.lower()) + r"\b", setting_l)
            ]
            ban_str = ", ".join(fam_bans)
            avoid_str = ", ".join(avoid_list[:25]) if avoid_list else "(none yet)"
            fb = ""
            last_reason = "no_try"
            fail_reasons: List[str] = []
            for att in range(6):
                up = (
                    f"Setting: {s['setting']}.\n"
                    f"Behavioral pattern of the central person to show naturally through concrete actions: {s['role_desc']}.\n"
                    f"Write exactly four smooth sentences in one plain paragraph (85-115 words) using vivid, setting-specific "
                    f"details from {s['setting']} and ordinary modern names.\n"
                    f"STRICTLY BANNED ROLE/TITLE WORDS (never use any of these): {ban_str}.\n"
                    f"STRICTLY AVOID these overused words and ANY role/job titles: {avoid_str}.{fb}"
                )
                seed = 1337000 + s["setting_idx"] * 100 + s["role_idx"] * 10 + att
                if writer_backend == "openrouter":
                    txt = OR_CLI.openrouter_chat(
                        B3_GEN_SYS, up, temp=0.76 + 0.03 * att, seed=seed,
                        max_tokens=420, tag="b3_story", cap_usd=cap_usd,
                    )
                else:
                    txt = _inkling_chat(port, B3_GEN_SYS, up, temp=0.76 + 0.04 * att, seed=seed)
                ok, reason = check_b3_story_deterministic(txt, fk, ban_re, avoid_list[:20], recent_txts, setting_text=s["setting"])
                if ok:
                    return {
                        **s,
                        "text": txt,
                        "wc": len(txt.split()),
                        "gen_attempts": att + 1,
                        "det_gate_failed_attempts": att,
                        "det_gate_fail_reasons": fail_reasons,
                    }
                last_reason = reason
                fail_reasons.append(reason)
                fb = f"\nPrevious draft failed ({reason}). Keep strictly 4 sentences, 85-115 words, ZERO titles/banned/avoided words."
            raise RuntimeError(f"Failed B3 slot {s['id']}: {last_reason} (tries=6)")

        # Parallelize across the 4 independent role families for each setting_idx (32 slots/setting -> full 16w saturation!)
        by_sidx: Dict[int, List[Tuple[str, int, List[Dict[str, Any]]]]] = defaultdict(list)
        for (fk, s_idx), group_slots in todo_groups:
            by_sidx[s_idx].append((fk, s_idx, group_slots))

        with open(RAW_JSONL, "a", encoding="utf-8") as out_f, open(fail_log, "a", encoding="utf-8") as ff:
            sorted_sidxs = sorted(by_sidx.keys())
            for si_pos, s_idx in enumerate(sorted_sidxs):
                work_items = []
                for fk, _, group_slots in by_sidx[s_idx]:
                    for s in group_slots:
                        rkey = (fk, s["role"])
                        avoid = [w for w, c in role_word_counts[rkey].most_common(35) if c >= 2]
                        work_items.append((s, avoid, list(role_recent_texts[rkey])))
                with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
                    futs = {ex.submit(gen_slot, s, av, rec): s for (s, av, rec) in work_items}
                    for fut in concurrent.futures.as_completed(futs):
                        s_meta = futs[fut]
                        try:
                            row = fut.result()
                            done[row["id"]] = row
                            rkey = (row["role_family"], row["role"])
                            role_word_counts[rkey].update(set(content_tokens(row["text"])))
                            role_recent_texts[rkey].append(row["text"])
                            out_f.write(json.dumps(row) + "\n")
                        except OR_CLI.SpendCapReachedError:
                            raise
                        except Exception as e:
                            errs += 1
                            ff.write(json.dumps({"id": s_meta["id"], "role_family": s_meta["role_family"], "role": s_meta["role"], "setting_idx": s_meta["setting_idx"], "error": str(e), "tries": 6}) + "\n")
                            print(f"  WARN {s_meta['id']}: {e}", flush=True)
                out_f.flush()
                ff.flush()
                if (si_pos + 1) % 5 == 0 or si_pos == len(sorted_sidxs) - 1:
                    sp = OR_CLI.get_spend_summary()["total_cost_usd"] if writer_backend == "openrouter" else 0.0
                    print(f"  B3 GEN setting_idx {si_pos+1}/{len(sorted_sidxs)} stories={len(done)}/{len(slots)} errs={errs} spend=${sp:.4f} ({time.time()-t0:.0f}s)", flush=True)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
    sp = OR_CLI.get_spend_summary()["total_cost_usd"] if writer_backend == "openrouter" else 0.0
    print(f"B3_GENERATE_DONE stories={len(done)}/{len(slots)} errs={errs} spend=${sp:.4f} in {time.time()-t0:.0f}s", flush=True)


def cmd_verify() -> None:
    """Sequential Qwen3.8-27B-MLX-8bit verification of faithfulness, disguise, and role distinctness per setting."""
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    _, _, _, qwen27_mlx = _resolve_gen_paths()
    assert RAW_JSONL.exists(), f"Missing {RAW_JSONL}"
    rows_by_group: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    with open(RAW_JSONL, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows_by_group[(r["role_family"], int(r["setting_idx"]))].append(r)

    ver_map: Dict[str, Dict[str, Any]] = {}
    if VER_JSONL.exists():
        with open(VER_JSONL, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    v = json.loads(line)
                    ver_map[v["group_id"]] = v

    todo = []
    for (fk, s_idx), rows in sorted(rows_by_group.items()):
        rows_s = sorted(rows, key=lambda r: int(r["role_idx"]))
        if len(rows_s) != 8:
            continue
        gid = f"{fk}_s{s_idx:03d}"
        sig = hashlib.sha1("|".join(r["text"] for r in rows_s).encode("utf-8")).hexdigest()
        if gid not in ver_map or ver_map[gid].get("sig") != sig:
            todo.append((gid, fk, s_idx, rows_s, sig))
    print(f"B3 VERIFY: {len(todo)} complete 8-role settings to verify with Qwen3.8-27B", flush=True)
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
        for idx, (gid, fk, s_idx, rows_s, sig) in enumerate(todo):
            block = "\n".join(
                f"[{r['role_idx']}] (Target behavioral pattern: {r['role_desc']}):\n{r['text']}"
                for r in rows_s
            )
            prompt = (
                f"Audit these 8 vignettes set in '{rows_s[0]['setting']}'.\n\n{block}\n\n"
                f"For each vignette 0..7, output 1 ONLY if it: (a) faithfully portrays the described behavioral role "
                f"purely through actions, (b) stays strictly disguised with no job titles or archetype labels, and "
                f"(c) is clearly distinct from the other 7 roles in this setting. Otherwise output 0.\n"
                f'Reply with ONLY valid JSON (verdict FIRST, brief note last): {{"ok":[0 or 1, ... 8 ints], "note":"brief reason if any 0"}}'
            )
            chat_s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            resp = generate(model, tok, prompt=chat_s, max_tokens=600, sampler=sampler, verbose=False)
            resp_c = re.sub(r"<think>.*?(?:</think>|$)", "", resp, flags=re.S).strip()
            m_js = re.search(r"\{.*\}", resp_c, flags=re.S)
            ok_vec = [0] * 8
            if m_js:
                try:
                    p = json.loads(m_js.group(0))
                    if isinstance(p.get("ok"), list) and len(p["ok"]) == 8:
                        ok_vec = [int(bool(x)) for x in p["ok"]]
                except Exception:
                    pass
            ver_map[gid] = {"group_id": gid, "role_family": fk, "setting_idx": s_idx, "sig": sig, "ok": ok_vec, "all8_pass": all(x == 1 for x in ok_vec)}
            if (idx + 1) % 20 == 0 or idx == len(todo) - 1:
                n_all = sum(1 for v in ver_map.values() if v["all8_pass"])
                print(f"  B3 VERIFIED {idx+1}/{len(todo)} | all8_pass={n_all}/{len(ver_map)} ({time.time()-t0:.0f}s)", flush=True)
                _save()
    finally:
        if ver_map:
            _save()
        del model, tok
        gc.collect()
        mx.clear_cache()


def eval_pure_lexical_role_loo(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """PURE LEXICAL-ONLY one-shot cross-setting 8-way role matching (Deviation 6 Point 4; ZERO model states!).
    For each query story and each other complete 8-role setting, ranks the 8 role stories by centered
    cosine similarity and scores top-1 for the same role (chance = 0.125), averaged over other settings."""
    texts = [r["text"] for r in rows]
    sids = np.array([int(r["setting_idx"]) for r in rows], dtype=np.int32)
    rids = np.array([int(r["role_idx"]) for r in rows], dtype=np.int32)
    N = len(rows)
    pm = AP.build_b3_oneshot_pairs(sids, rids, n_roles=8)

    def oneshot_from_gram(G: np.ndarray) -> Tuple[float, np.ndarray]:
        pair_s = AP.compute_b3_oneshot_pair_scores(G, pm)
        hits_p = (np.argmax(pair_s, axis=1) == pm["pair_r"]).astype(np.float64)
        pq = pm["pair_q"]
        story_acc = np.bincount(pq, weights=hits_p, minlength=N) / np.maximum(1, np.bincount(pq, minlength=N))
        return float(story_acc.mean()), story_acc

    res: Dict[str, float] = {}
    per_row_max_hits = np.zeros(N, dtype=np.float64)
    tf_w = AP.TfidfModel("word")
    Gw = AP.centered_gram(tf_w.fit_transform(texts), center=True)
    t1_w, h_w = oneshot_from_gram(Gw)
    res["word_tfidf_full"] = round(t1_w, 6)
    per_row_max_hits = np.maximum(per_row_max_hits, h_w)

    for w, Zw in AP.gram_pca_coords(Gw, AP.PCA_WIDTHS).items():
        t1_p, h_p = oneshot_from_gram(AP.centered_gram(Zw, center=True))
        res[f"word_tfidf_pca_w{w}"] = round(t1_p, 6)
        per_row_max_hits = np.maximum(per_row_max_hits, h_p)

    for cname in ("char_3_5", "char_wb_3_5"):
        tf_c = AP.TfidfModel(cname)
        t1_c, h_c = oneshot_from_gram(AP.centered_gram(tf_c.fit_transform(texts), center=True))
        res[f"{cname}_tfidf_full"] = round(t1_c, 6)
        per_row_max_hits = np.maximum(per_row_max_hits, h_c)

    best_k = max(res.keys(), key=lambda k: res[k])
    return {
        "scoring_mode": AP.B3_SCORING_MODE,
        "n_stories": N,
        "n_settings": len(set(sids.tolist())),
        "chance": 0.125,
        "lexical_top1_by_member": res,
        "strongest_lexical_member": best_k,
        "strongest_lexical_top1": res[best_k],
        "_row_hits": per_row_max_hits,
    }


def cmd_lex_filter() -> None:
    """PURE LEXICAL-ONLY filter + acceptance-rate balance check (133p-2) + zero-text split manifest."""
    assert RAW_JSONL.exists() and VER_JSONL.exists(), "Run generate and verify first!"
    rows_by_group: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    with open(RAW_JSONL, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows_by_group[(r["role_family"], int(r["setting_idx"]))].append(r)

    ver_map: Dict[str, Dict[str, Any]] = {}
    with open(VER_JSONL, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                v = json.loads(line)
                ver_map[v["group_id"]] = v

    fam_summary: Dict[str, Any] = {}
    accepted_rows: List[Dict[str, Any]] = []
    manifest_families: Dict[str, Any] = {}

    for fk in ROLE_FAMILIES:
        cand_sids = sorted(s_idx for (rf, s_idx) in rows_by_group if rf == fk and len(rows_by_group[(rf, s_idx)]) == 8)
        ver_pass_sids = [s_idx for s_idx in cand_sids if ver_map.get(f"{fk}_s{s_idx:03d}", {}).get("all8_pass", False)]
        ver_acc_rate = len(ver_pass_sids) / max(1, len(cand_sids))

        # Pure lexical LOSO audit on all verified settings
        ver_rows = [r for s_idx in ver_pass_sids for r in sorted(rows_by_group[(fk, s_idx)], key=lambda x: x["role_idx"])]
        pre_lex = eval_pure_lexical_role_loo(ver_rows) if ver_rows else {"strongest_lexical_top1": 1.0}

        # Rank verified settings by lowest per-setting lexical leak hit rate (tie-break deterministically by setting_idx)
        by_sid_hits: Dict[int, float] = {}
        if ver_rows:
            hits = pre_lex["_row_hits"]
            for idx_s, s_idx in enumerate(ver_pass_sids):
                by_sid_hits[s_idx] = float(hits[idx_s * 8:(idx_s + 1) * 8].mean())
        ranked_sids = sorted(ver_pass_sids, key=lambda s: (by_sid_hits.get(s, 1.0), s))
        chosen_sids = ranked_sids[:TARGET_SETTINGS_PER_FAMILY]

        rng = np.random.default_rng(SEED_SPLIT_B3 + list(ROLE_FAMILIES.keys()).index(fk))
        perm = rng.permutation(chosen_sids).tolist()
        # Shortfall rule (2026-12-01 11:10 PT): if < 214 pass, split all passing into equal sel/test halves
        # (dropping 1 at random by the fixed seed if odd) and flag the reduced count.
        n_usable = len(perm) - (len(perm) % 2)
        n_half = min(SEL_SETTINGS_PER_FAMILY, n_usable // 2)
        sel_sids = sorted(perm[:n_half])
        test_sids = sorted(perm[n_half : 2 * n_half])
        shortfall_dropped_odd = (len(chosen_sids) < TARGET_SETTINGS_PER_FAMILY) and (len(perm) % 2 == 1)

        sel_rows = [r for s_idx in sel_sids for r in sorted(rows_by_group[(fk, s_idx)], key=lambda x: x["role_idx"])]
        test_rows = [r for s_idx in test_sids for r in sorted(rows_by_group[(fk, s_idx)], key=lambda x: x["role_idx"])]
        sel_lex = eval_pure_lexical_role_loo(sel_rows) if sel_rows else {}
        test_lex = eval_pure_lexical_role_loo(test_rows) if test_rows else {}

        for sp_name, sp_rows in (("selection", sel_rows), ("test", test_rows)):
            for r in sp_rows:
                accepted_rows.append({**r, "split": sp_name})

        fam_summary[fk] = {
            "n_candidate_settings": len(cand_sids),
            "n_verified_all8_settings": len(ver_pass_sids),
            "verification_acceptance_rate": round(ver_acc_rate, 6),
            "n_selected_accepted_settings": len(sel_sids) + len(test_sids),
            "n_selection_settings": len(sel_sids),
            "n_test_settings": len(test_sids),
            "meets_target_214": (len(sel_sids) + len(test_sids)) == TARGET_SETTINGS_PER_FAMILY,
            "shortfall_reduced_count_flagged": (len(sel_sids) + len(test_sids)) < TARGET_SETTINGS_PER_FAMILY,
            "shortfall_dropped_odd_setting": bool(shortfall_dropped_odd),
            "pre_filter_lexical_loso": {k: v for k, v in pre_lex.items() if not k.startswith("_")},
            "selection_lexical_loso": {k: v for k, v in sel_lex.items() if not k.startswith("_")},
            "test_lexical_loso": {k: v for k, v in test_lex.items() if not k.startswith("_")},
        }
        manifest_families[fk] = {
            "kind": ROLE_FAMILIES[fk]["kind"],
            "roles": [r[0] for r in ROLE_FAMILIES[fk]["roles"]],
            "selection_setting_indices": sel_sids,
            "test_setting_indices": test_sids,
        }

    # 133p-2 acceptance rate disparity check (> 0.10 -> STOP and report!) against headline interpersonal controls
    jung_acc = fam_summary["jung_figures"]["verification_acceptance_rate"]
    ctrl_accs = [fam_summary[k]["verification_acceptance_rate"] for k in ("belbin_team", "benne_sheats_group")]
    pooled_ctrl_acc = float(np.mean(ctrl_accs))
    max_disparity = max(abs(jung_acc - pooled_ctrl_acc), max(abs(jung_acc - c) for c in ctrl_accs))
    stop_triggered = max_disparity > 0.10

    # Save accepted JSONL strictly OUTSIDE git
    tmp_acc = ACCEPTED_JSONL.with_suffix(".tmp.jsonl")
    with open(tmp_acc, "w", encoding="utf-8") as wf:
        for r in accepted_rows:
            wf.write(json.dumps(r) + "\n")
    os.replace(tmp_acc, ACCEPTED_JSONL)
    acc_sha = AP.sha256_file(ACCEPTED_JSONL)

    manifest = {
        "item": "133_part_b3_role_figures_manifest",
        "zero_text_manifest": True,
        "seed": SEED_SPLIT_B3,
        "target_settings_per_family": TARGET_SETTINGS_PER_FAMILY,
        "selection_settings_per_family": SEL_SETTINGS_PER_FAMILY,
        "test_settings_per_family": TEST_SETTINGS_PER_FAMILY,
        "accepted_jsonl_sha256": acc_sha,
        "n_accepted_stories": len(accepted_rows),
        "families": manifest_families,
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

    report = {
        "item": "133_part_b3_generation_and_lex_filter",
        "status": "STOP_ACCEPTANCE_DISPARITY_GT_0_10" if stop_triggered else "ACCEPTED_LEXICAL_FILTER_ONLY_NO_MODEL_SCORED",
        "model_states_extracted_or_scored": False,
        "script_sha256": AP.sha256_file(Path(__file__).resolve()),
        "accepted_jsonl_sha256": acc_sha,
        "manifest_sha256": AP.sha256_file(MANIFEST_JSON),
        "length_distribution_d3d_pre_extraction": {
            "jung_figures": _wc_summary([r for r in accepted_rows if r["role_family"] == "jung_figures"]),
            "control_pooled": _wc_summary([r for r in accepted_rows if r["role_family"] != "jung_figures"]),
            "by_family": {
                fk: _wc_summary([r for r in accepted_rows if r["role_family"] == fk]) for fk in ROLE_FAMILIES
            },
        },
        "acceptance_rate_check_133p2": {
            "jung_figures": jung_acc,
            "pooled_controls": round(pooled_ctrl_acc, 6),
            "max_disparity_vs_jung": round(max_disparity, 6),
            "stop_rule_triggered": stop_triggered,
        },
        "families": fam_summary,
    }
    FILTER_REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"B3_LEX_FILTER_DONE accepted={len(accepted_rows)} sha256={acc_sha[:12]} stop_133p2={stop_triggered}", flush=True)


def run_self_test() -> None:
    # 1. Verify exact 4 families x 8 roles x 460 shared jung_figures settings (Deviation 5 like-for-like redesign)
    assert len(ROLE_FAMILIES) == 4
    shared_ref = SETTINGS_BY_FAMILY["jung_figures"]
    for fk, cfg in ROLE_FAMILIES.items():
        assert len(cfg["roles"]) == 8, f"{fk} roles != 8"
        sets = SETTINGS_BY_FAMILY[fk]
        assert sets == shared_ref, f"{fk} does not share jung_figures setting pool!"
        assert len(sets) == CAND_SETTINGS_PER_FAMILY, f"{fk} settings={len(sets)} != {CAND_SETTINGS_PER_FAMILY}"
        assert len(set(s.lower().strip() for s in sets)) == CAND_SETTINGS_PER_FAMILY, f"{fk} duplicate settings!"
        # Deviation 5 Point 4: <= 6 job-title synonyms per role across all 4 families
        specs = ROLE_BAN_SPECS[fk]
        assert len(specs) == 8 and [r[0] for r in specs] == [r[0] for r in cfg["roles"]]
        for rname, _t_infl, syns in specs:
            assert len(syns) <= 6, f"{fk}/{rname} has {len(syns)} > 6 synonyms!"
        # Ensure ban words do NOT block setting names themselves (excluding the 2 setting-literal words exempted at check time)
        ban_re = build_ban_regex(fk)
        bad_sets = [(s, [w for w in ban_re.findall(s) if not re.search(r"\b" + re.escape(w.lower()) + r"\b", s.lower())]) for s in sets]
        bad_sets = [(s, ws) for s, ws in bad_sets if ws]
        assert not bad_sets, f"{fk} setting hits own ban regex: {bad_sets[:5]}"

    # 2. Verify ZERO overlap of jung_figures settings with named_arch235 (40) or myth229 (25)
    na_path = REPO_ROOT / "bench/archetypes/selfshape/named_arch235_data.json"
    if na_path.exists():
        old_sets = {r["setting"].strip().lower() for r in json.loads(na_path.read_text())}
        new_j = {s.strip().lower() for s in SETTINGS_BY_FAMILY["jung_figures"]}
        overlap = old_sets & new_j
        assert not overlap, f"B3 jung_figures overlaps named_arch235: {overlap}"

    # 3. Synthetic pure-lexical LOSO test (zero real data)
    rng = np.random.default_rng(13373)
    vocab = [f"tok{i}" for i in range(400)]
    syn_rows = []
    for s_idx in range(12):
        for r_idx in range(8):
            words = rng.choice(vocab, size=40, replace=True).tolist()
            syn_rows.append({"setting_idx": s_idx, "role_idx": r_idx, "text": " ".join(words)})
    ev = eval_pure_lexical_role_loo(syn_rows)
    assert 0.0 <= ev["strongest_lexical_top1"] <= 1.0
    print(
        f"B3_BUILDER_SELF_TEST_OK families=4 roles=8 cand_settings={CAND_SETTINGS_PER_FAMILY}x4 "
        f"target_settings={TARGET_SETTINGS_PER_FAMILY}x4 total_cand_slots={len(build_all_slots())} "
        f"syn_lex_t1={ev['strongest_lexical_top1']:.4f}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 133 Part B3 (133ac + Deviation 7, 107+107 settings): Generation & Pure Lexical Filtering ONLY.")
    ap.add_argument("--phase", choices=("self-test", "generate", "verify", "lex-filter"), default="self-test")
    ap.add_argument("--writer", choices=("openrouter", "inkling_local"), default="openrouter")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--port", type=int, default=8184)
    ap.add_argument("--max-settings", type=int, default=CAND_SETTINGS_PER_FAMILY)
    ap.add_argument("--families", default="", help="Optional comma-separated subset of role families to generate.")
    ap.add_argument("--cap-usd", type=float, default=OR_CLI.DEFAULT_SPEND_CAP_USD)
    args = ap.parse_args()
    fam_filter = [x.strip() for x in args.families.split(",") if x.strip()] or None

    if args.phase == "self-test":
        run_self_test()
    elif args.phase == "generate":
        cmd_generate(
            n_workers=args.workers, port=args.port, max_settings=args.max_settings,
            writer_backend=args.writer, families_filter=fam_filter, cap_usd=args.cap_usd,
        )
    elif args.phase == "verify":
        cmd_verify()
    elif args.phase == "lex-filter":
        cmd_lex_filter()


if __name__ == "__main__":
    main()
