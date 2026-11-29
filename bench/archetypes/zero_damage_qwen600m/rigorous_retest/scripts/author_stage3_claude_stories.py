"""Stage 3(b) Vendor-Independent Story Author: calls Anthropic `claude -p` concurrently across the
10 geography/craft domains (30 stories per domain = 300 raw stories, strictly 250-295 words each
so 100% clear >= 260 Qwen3-0.6B tokens for 3 non-overlapping `same_text` later-in-story foils!).

Strictly vendor-independent from Student (Alibaba Qwen3 / Google Gemma), Teachers (Google Gemma,
Alibaba Qwen3.8, Meta Llama, Mistral, Inkling), and Blind Judges (Microsoft Phi-4, AI2 OLMo 3).
Saves locally to `stage3_build/claude_stories_batch_{00..09}.jsonl` (never committed as text to public repo).
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import time

SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(Path(__file__).resolve().parents[6])))
STAGE3_DIR = SYS_ROOT / "exp266_formal_logic" / "stage3_build"
STAGE3_DIR.mkdir(parents=True, exist_ok=True)

DOMAINS = [
    (0, "coastal_maritime", "Coastal maritime towns, tidal salt-marshes, lighthouse/beacon keepers, rope-walks, kelp/shell harvesters, harbor pilots, and shipwright guilds."),
    (1, "mountain_passes", "High-altitude mountain passes, terraced stone quarries, slate/obsidian carvers, glacier aqueducts, toll-bridges, and highland mule/yak caravan tracks."),
    (2, "desert_oases", "Arid desert oases, underground qanat/cistern water-channels, night astronomer-surveyors, desert glass/enamel kilns, date-palm groves, and salt-flat caravans."),
    (3, "boreal_valleys", "Boreal pine-and-river valleys, spring timber-drives, frozen river crossings, iron bloomeries, winter sled couriers, birch-bark boatbuilders, and rural herbal apothecaries."),
    (4, "river_deltas", "Broad river deltas, flood-dike engineers, reed-skiff wrights, indigo and madder dye-vats, rice/silt terrace wardens, lock-keepers, and river-barge toll-clerks."),
    (5, "volcanic_archipelago", "Volcanic archipelagos, basalt seawalls, thermal bathhouse tenders, outrigger monsoon navigators, pumice and coral-lime masons, spice drying terraces, and island signal-drummers."),
    (6, "steppe_grasslands", "Open steppe grasslands, mobile felt-tent builders, horse-trainers, eagle falconers, boundary-cairn surveyors, wheelwrights, dairy-fermenters, and bone-flute travelers."),
    (7, "walled_cities", "Walled merchant cities, brass clockmakers, spectacle lens-grinders, vellum bookbinders, guild weigh-masters, municipal cistern inspectors, and market-court scribes."),
    (8, "karst_caverns", "Limestone karst valleys and cavern networks, saltpeter and gypsum miners, subterranean ferrymen, cave-mushroom growers, bronze bell-founders, echo-surveyors, and spring-water dowsers."),
    (9, "cloud_forests", "Cloud-forest plateaus, braided-vine suspension-bridge weavers, terraced bark/cocoa/tea growers, highland rain-gauge keepers, loom-tapestry historians, and misty valley runners."),
]

PROMPT_TMPL = """Write {n} completely original, self-contained literary narrative scenes for a language-model evaluation benchmark.

STRICT DOMAIN (Batch {batch:02d} — {dom_key}): {dom_desc}

STRICT REQUIREMENTS (every single story must satisfy ALL of these):
1. Length: EACH story must be **250 to 290 words** (NEVER shorter than 235 words!). Single cohesive narrative paragraph, plain text only, no titles or numbering inside the story text.
2. Style: Clear, concrete, vivid third-person literary narrative prose (physical craft, seasonal test, journey, oath, trade, or local dilemma with a concrete resolution — Exp 262b style).
3. Zero real-world places, historical figures, or classical/biblical/mythic names (no Ulysses, Odysseus, Zeus, Athena, Troy, Rome, Greece, Arthur, Beowulf, Thor, Odin, Moses, David, etc.).
4. Zero reuse of Exp 262b names (no Orlan, Miralda, Karveth, Osvir, Pelmar, Brackenford, Torak, Thornveil, Drevmoor, Nera, Tarek, Saltport, Clara, Coldmere, Mara, Torin, Davin, Corin, Bram, Soren, Veyra).
5. Every one of the {n} stories MUST use completely distinct invented character names and place names (never repeat any proper name across stories) and distinct openings.

Output ONLY a valid JSON array of {n} objects, with NO markdown fences and NO commentary before or after:
[{{"id": "s3_cl_b{batch:02d}_{start:02d}", "text": "..."}}, ...]
Use IDs `s3_cl_b{batch:02d}_{start:02d}` through `s3_cl_b{batch:02d}_{end:02d}`."""


def call_claude_chunk(batch: int, dom_key: str, dom_desc: str, start: int, n: int):
    prompt = PROMPT_TMPL.format(
        n=n, batch=batch, dom_key=dom_key, dom_desc=dom_desc, start=start, end=start + n - 1
    )
    for attempt in range(3):
        proc = subprocess.run(
            ["claude", "-p", "--output-format", "text"],
            input=prompt,
            text=True,
            capture_output=True,
        )
        raw = (proc.stdout or "").strip()
        # Strip accidental markdown fences if present
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw).strip()
        m = re.search(r"\[.*\]", raw, flags=re.DOTALL)
        if m:
            try:
                arr = json.loads(m.group(0))
                if isinstance(arr, list) and len(arr) >= n - 2:
                    cleaned = []
                    for idx, obj in enumerate(arr):
                        txt = re.sub(r"\s+", " ", str(obj.get("text", ""))).strip()
                        if len(txt.split()) >= 200:
                            cleaned.append({
                                "id": f"s3_cl_b{batch:02d}_{start + idx:02d}",
                                "batch": batch,
                                "domain": dom_key,
                                "author_vendor": "anthropic",
                                "author_model": "claude-fable-5-2",
                                "text": txt,
                            })
                    if len(cleaned) >= n - 2:
                        return cleaned
            except Exception:
                pass
        print(f"[CLAUDE b{batch:02d} {start}..{start+n-1}] retry {attempt+1} (rc={proc.returncode} len={len(raw)})", flush=True)
    return []


def run_batch(batch: int, dom_key: str, dom_desc: str):
    out_p = STAGE3_DIR / f"claude_stories_batch_{batch:02d}.jsonl"
    if out_p.exists():
        rows = [json.loads(l) for l in open(out_p) if l.strip()]
        if len(rows) >= 28:
            return batch, len(rows), min(len(r["text"].split()) for r in rows)
    # Two chunks of 15 stories per batch (= 30 stories/domain) to stay comfortably within single-turn output limits!
    c1 = call_claude_chunk(batch, dom_key, dom_desc, 0, 15)
    c2 = call_claude_chunk(batch, dom_key, dom_desc, 15, 15)
    all_rows = c1 + c2
    out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8")
    min_w = min((len(r["text"].split()) for r in all_rows), default=0)
    return batch, len(all_rows), min_w


def main():
    t0 = time.time()
    print("[CLAUDE_STAGE3] Launching 10 parallel Anthropic Claude domain batches (300 target stories)...", flush=True)
    tot = 0
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(run_batch, b, dk, dd) for b, dk, dd in DOMAINS]
        for f in as_completed(futs):
            b, n, mw = f.result()
            tot += n
            print(f"[CLAUDE_STAGE3] batch {b:02d} DONE: n={n} stories (min_words={mw}) | running_total={tot}", flush=True)
    print(f"[CLAUDE_STAGE3] ALL DONE: {tot} Anthropic Claude stories in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
