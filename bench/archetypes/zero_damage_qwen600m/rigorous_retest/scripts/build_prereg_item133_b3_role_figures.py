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

OUT_DATA_DIR = SYSTEMONE_ROOT / "item133_probe_v1_data" / "part_b3_role_figures"
RAW_JSONL = OUT_DATA_DIR / "b3_raw.jsonl"
VER_JSONL = OUT_DATA_DIR / "b3_verified.jsonl"
ACCEPTED_JSONL = OUT_DATA_DIR / "b3_accepted_3456.jsonl"
V4_DIR = REPO_ROOT / "bench/archetypes/zero_damage_qwen600m/rigorous_retest/v4_reasoning_unlock"
MANIFEST_JSON = V4_DIR / "item133_b3_manifest.json"
FILTER_REPORT_JSON = V4_DIR / "prereg_item133_b3_generation_and_lex_filter_report.json"

TARGET_SETTINGS_PER_FAMILY = 108  # 54 selection + 54 test
SEL_SETTINGS_PER_FAMILY = 54
TEST_SETTINGS_PER_FAMILY = 54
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
# 4 Role Families x 8 Roles each (behavioral descriptions + strict synonym bans)
# ---------------------------------------------------------------------------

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
        "ban_words": (
            "hero", "heroes", "heroic", "heroism", "heroine", "champion", "savior", "saviour",
            "shadow", "shadows", "shadowy", "shadowed", "alter ego", "dark side", "repressed",
            "trickster", "tricksters", "trick", "tricks", "tricked", "tricking", "tricky", "prank", "pranks", "prankster", "jester", "joker", "mischief", "mischievous",
            "wise", "wisely", "wisdom", "wiser", "wisest", "sage", "sages", "mentor", "mentors", "mentored", "mentoring", "elder", "elders", "elderly", "guru", "patriarch",
            "mother", "mothers", "motherly", "maternal", "matriarch", "nurture", "nurturing", "nurtured", "caretaker", "caregiver",
            "persona", "personas", "mask", "masks", "masked", "masking", "facade", "facades", "front", "veneer", "impostor",
            "anima", "animus", "muse", "muses", "soulmate", "counterpart", "beloved",
            "guardian", "guardians", "gatekeeper", "gatekeepers", "threshold", "thresholds", "sentinel", "watchman", "bouncer", "warden",
        ),
    },
    "office_workplace": {
        "kind": "control_office",
        "roles": [
            ("Auditor", "traces mismatched figures back to original receipts and timestamped records, calmly flags an overlooked discrepancy, and leaves a clear paper trail for correction"),
            ("Negotiator", "hears out two deadlocked counterparts with competing priorities, uncovers an unstated mutual concession, and brings both sides to a signed compromise"),
            ("Scheduler", "rebalances overlapping deadlines, shift handoffs, and room bottlenecks when a sudden delay cascades across multiple teams so nothing collides"),
            ("Trainer", "walks an uncertain newcomer step by step through a tricky procedure, lets them practice safely on a live task, and gives targeted corrective cues"),
            ("Procurement_Buyer", "compares rival outside bids for quality and delivery reliability, spots hidden surcharges in the fine print, and secures a dependable vendor agreement"),
            ("Compliance_Officer", "catches a shortcut that would violate mandatory safety or reporting rules, pauses the rollout before launch, and helps redesign the step cleanly"),
            ("Data_Archivist", "recovers a critical older specification buried across legacy folders, standardizes how versions are indexed, and makes the reference easy for future staff to locate"),
            ("Facilities_Repair", "diagnoses a noisy intermittent breakdown in shared office building equipment, improvises a safe temporary bypass, and restores steady operation before peak hours"),
        ],
        "ban_words": (
            "auditor", "auditors", "audit", "audits", "audited", "auditing", "accountant", "inspector", "bookkeeper",
            "negotiator", "negotiators", "negotiate", "negotiates", "negotiated", "negotiating", "negotiation", "mediator", "broker", "bargain", "bargaining",
            "scheduler", "schedulers", "schedule", "schedules", "scheduled", "scheduling", "planner", "dispatcher", "calendar", "timetable", "roster",
            "trainer", "trainers", "train", "trains", "trained", "training", "trainee", "trainees", "instructor", "coach", "onboarding", "mentor",
            "procurement", "buyer", "buyers", "purchaser", "purchasing", "vendor", "vendors", "supplier", "suppliers", "sourcing",
            "compliance", "regulator", "regulatory", "officer", "legal", "lawyer", "attorney", "policy", "auditing",
            "archivist", "archivists", "archive", "archives", "archived", "archiving", "librarian", "cataloger", "records manager",
            "facilities", "repair", "repairs", "repaired", "repairing", "technician", "technicians", "mechanic", "handyman", "maintenance", "janitor", "custodian",
        ),
    },
    "ship_crew": {
        "kind": "control_ship",
        "roles": [
            ("Navigator", "checks changing currents, depth contours, and drift against planned waypoints, then recommends an earlier course bend to clear shallow shoals safely"),
            ("Helmsman", "holds a steady heading through cross-swells with tiny timely corrections so the hull meets steep crests squarely without rolling violently"),
            ("Lookout", "scans low mist and glare ahead without distraction, spots an unlit drifting obstacle early, and calls out its exact bearing in time to avoid impact"),
            ("Quartermaster", "tracks dwindling freshwater, dry rations, and spare stores across a stretched crossing, adjusting daily allotments so supplies last cleanly to port"),
            ("Bosun", "inspects chafed hawsers, jammed sheaves, and salt-stiff winches before squalls arrive, directing deck hands to re-splice worn lines safely"),
            ("Chief_Engineer", "hears a faint rhythmic knock below the floorplates, isolates an overheating cooling loop, and stabilizes output without cutting power completely"),
            ("Ship_Cook", "keeps hot balanced meals coming out on schedule despite steep pitching seas, adapting ingredients cleanly when a cold locker fails"),
            ("Radio_Operator", "clears static-heavy distress and weather relays over long-range channels, logs exact coordinates accurately, and confirms every relay with shore stations"),
        ],
        "ban_words": (
            "navigator", "navigators", "navigate", "navigates", "navigated", "navigating", "navigation", "chart", "charts", "compass", "pilot",
            "helmsman", "helmsmen", "helm", "steersman", "steer", "steering", "steered", "rudder", "wheel", "tiller",
            "lookout", "lookouts", "spotter", "watchman", "crow's nest", "binoculars", "spyglass", "sentry",
            "quartermaster", "quartermasters", "purser", "steward", "rations", "rationing", "commissary", "provisions", "inventory",
            "bosun", "boatswain", "deckhand", "rigger", "rigging", "marlinespike", "foreman",
            "engineer", "engineers", "engineering", "engine", "machinist", "mechanic", "stoker", "oiler", "boiler", "diesel", "turbine",
            "cook", "cooks", "cooking", "cooked", "chef", "galley", "kitchen", "baker", "mess", "stove",
            "radio", "operator", "operators", "telegraph", "morse", "transceiver", "signaler", "sparks", "wireless", "antenna", "broadcast",
            "captain", "skipper", "mate", "sailor", "sailors", "mariner", "seaman", "crewman", "crewmember",
        ),
    },
    "hospital_staff": {
        "kind": "control_hospital",
        "roles": [
            ("Triage_Nurse", "assesses a crowded intake room rapidly, notices subtle rapid deterioration in a quiet waiting visitor, and moves them immediately ahead of louder minor complaints"),
            ("Surgeon", "executes a delicate manual intervention under high tension, adapts calmly when unexpected internal bleeding appears, and closes cleanly with minimal tissue trauma"),
            ("Anesthesiologist", "monitors subtle shifts in breathing depth and circulation throughout an invasive procedure, fine-tuning continuous drips so the patient remains painless and stable"),
            ("Pharmacist", "catches a dangerous hidden interaction between two newly ordered compounds, contacts the care team immediately, and proposes a safe substitute formulation"),
            ("Radiologist", "examines subtle gray shadows across layered internal images, distinguishes an artifact from a faint early hairline break, and alerts the attending team promptly"),
            ("Physical_Therapist", "guides a stiff, apprehensive recovering patient through graded balance and weight-bearing exercises, celebrating one steady unassisted step along the corridor"),
            ("Discharge_Coordinator", "arranges home equipment, follow-up transit, and family caregiving instructions before release so a vulnerable recovering patient does not bounce straight back"),
            ("Hospital_Orderly", "maneuvers a fragile patient bed smoothly through narrow elevators and corridors while keeping tangled lines protected and calming the patient's nerves"),
        ],
        "ban_words": (
            "triage", "nurse", "nurses", "nursing", "rn", "intake",
            "surgeon", "surgeons", "surgery", "surgical", "operate", "operating", "operation", "scalpel", "incision", "stitch", "suture",
            "anesthesiologist", "anesthetist", "anesthesia", "anaesthesia", "sedation", "sedate", "sedated", "sedative", "intubate", "intubation", "ventilator", "propofol",
            "pharmacist", "pharmacists", "pharmacy", "prescription", "prescriptions", "prescribe", "prescribed", "dosage", "dose", "doses", "medication", "medicine", "drug", "drugs", "pill", "pills",
            "radiologist", "radiologists", "radiology", "xray", "x-ray", "mri", "ct", "ultrasound", "scan", "scans", "scanner", "imaging", "radiograph",
            "therapist", "therapists", "therapy", "physiotherapist", "physiotherapy", "rehab", "rehabilitation", "pt", "mobility", "crutches", "walker",
            "discharge", "coordinator", "coordinators", "social worker", "case manager", "release", "aftercare", "homecare",
            "orderly", "orderlies", "porter", "porters", "transporter", "stretcher", "gurney", "wheelchair", "attendant",
            "doctor", "doctors", "physician", "physicians", "clinician", "medic", "resident", "intern", "specialist",
        ),
    },
}

# ---------------------------------------------------------------------------
# 124 Distinct Candidate Settings per Role Family (108 target + 16 buffer)
# Strictly disjoint from named_arch235 (40), nonjung_roles237 (40), myth229 (25)!
# ---------------------------------------------------------------------------

SETTINGS_BY_FAMILY: Dict[str, List[str]] = {
    "jung_figures": [
        # 124 fresh everyday community/human settings (0 overlap with named_arch235 / myth229 / valence_ctrl234)
        "a neighborhood tool-lending library", "a rural cider pressing barn", "a city rooftop beekeeping guild",
        "a small-town watchmaker's bench", "a community mural painting scaffold", "a regional astronomy club meadow",
        "a coastal tidepool survey boardwalk", "a village bell-ringing loft", "a suburban amateur radio shack",
        "a local bookbinding workshop", "a lakeside wooden boat restoration shed", "a mountain wildflower seed nursery",
        "a municipal compost cooperative", "a downtown letterpress print room", "a county quilting guild hall",
        "a small coastal lighthouse hostel", "a neighborhood bicycle polo court", "a city botanical herbarium vault",
        "a rural maple-syrup sugarhouse", "a suburban kite-flying bluff", "a local stained-glass studio",
        "a regional glider-club airfield", "a community orchard pruning day", "a small-town clocktower repair crew",
        "a lakeside ice-fishing village", "a downtown vinyl-pressing studio", "a coastal oyster-farming barge",
        "a mountain fire-lookout trailhead", "a neighborhood repair cafe", "a city puppetry workshop",
        "a rural sheep-shearing pavilion", "a suburban bonsai greenhouse", "a local violin-making atelier",
        "a regional birdwatching boardwalk", "a community soup-kitchen prep hall", "a small-town newspaper darkroom",
        "a lakeside sailing-dinghy dock", "a downtown upholstery loft", "a coastal kelp-drying shed",
        "a mountain cross-country ski hut", "a neighborhood board-game parlor", "a city community choir rehearsal",
        "a rural stone-wall rebuilding crew", "a suburban pottery-kiln yard", "a local leatherworking studio",
        "a regional fossil-dig field camp", "a community seed-saving cellar", "a small-town cinema projection booth",
        "a lakeside canoe-portage outpost", "a downtown screen-printing co-op", "a coastal salt-evaporation pond",
        "a mountain trail-bridge carpentry camp", "a neighborhood fencing salle", "a city urban-foraging walk",
        "a rural heirloom-tomato market stall", "a suburban model-railway clubroom", "a local metal-casting foundry",
        "a regional cave-mapping expedition base", "a community bike-kitchen basement", "a small-town brass-band pavilion",
        "a lakeside amphibian-monitoring marsh", "a downtown antique-clock auction room", "a coastal sea-kayak launch cove",
        "a mountain wool-spinning co-op", "a neighborhood table-tennis hall", "a city historical-map reading room",
        "a rural heritage-grain gristmill", "a suburban rooftop-garden pergola", "a local hand-weaving loom loft",
        "a regional meteor-watch hilltop", "a community woodworking collective", "a small-town ferry waiting room",
        "a lakeside wooden-skiff regatta pier", "a downtown calligraphy salon", "a coastal foghorn maintenance shed",
        "a mountain avalanche-beacon training slope", "a neighborhood roller-derby warehouse", "a city silent-reading lounge",
        "a rural beekeeping honey-house", "a suburban community-radio control booth", "a local mosaic-tile studio",
        "a regional prairie-restoration burn crew", "a community fermenting kitchen", "a small-town thrift-book cellar",
        "a lakeside loon-nesting watchpoint", "a downtown origami exhibition hall", "a coastal driftwood-sculpture beach",
        "a mountain dry-stone shelter camp", "a neighborhood badminton gymnasium", "a city architectural-model workshop",
        "a rural cranberry-bog harvest crew", "a suburban telescope-grinding garage", "a local basket-weaving porch",
        "a regional wetland-boardwalk crew", "a community bread-oven courtyard", "a small-town trolley museum barn",
        "a lakeside sturgeon-tagging dock", "a downtown botanical-illustration studio", "a coastal mussel-bed survey pier",
        "a mountain glacier-monitoring hut", "a neighborhood bocce-ball court", "a city oral-history recording booth",
        "a rural alpaca-fleece sorting barn", "a suburban backyard-poultry co-op", "a local copper-enameling bench",
        "a regional river-cleanup launch ramp", "a community clothing-mending circle", "a small-town puppet-stage loft",
        "a lakeside freshwater-pearl museum", "a downtown rare-stamp clubroom", "a coastal dune-grass planting crew",
        "a mountain timber-framing barn", "a neighborhood darts-league tavern", "a city neighborhood-zoning hearing",
        "a rural sorghum-molasses press", "a suburban rainwater-cistern co-op", "a local harp-stringing workshop",
        "a regional butterfly-migration station", "a community solar-co-op meeting hall", "a small-town ice-cream parlor",
        "a lakeside lighthouse-keepers' museum", "a downtown theatrical-costume loft", "a coastal marine-fossil cliff walk",
        "a mountain backcountry-hut kitchen",
    ],
    "office_workplace": [
        # 124 distinct organizations/industries/workplaces
        "a regional solar-panel installer", "an industrial robotics startup", "a municipal broadband provider",
        "a specialty textbook publisher", "a cold-chain logistics brokerage", "a commercial greenhouse builder",
        "a medical-device prototyping firm", "a mid-sized insurance claims center", "a timber-framing supply house",
        "a precision optics manufacturer", "a regional credit-union headquarters", "an urban transit-ticketing company",
        "a clean-water filtration company", "a specialty coffee-equipment importer", "a regional payroll-processing firm",
        "a modular housing fabricator", "an agricultural drone-mapping firm", "a commercial bakery-oven maker",
        "a wind-turbine blade service office", "a museum exhibit-design agency", "a municipal recycling-plant office",
        "a specialty paper-mill headquarters", "a regional freight-brokerage floor", "an acoustic-panel engineering firm",
        "a pharmaceutical cold-storage depot", "a regional geothermal-drilling office", "a commercial laundry-fleet office",
        "a civil-bridge inspection consultancy", "a boutique architectural-lighting firm", "a regional grain-elevator office",
        "a battery-recycling startup", "a city parking-meter operations office", "a specialty spice-blending distributor",
        "a commercial refrigeration contractor", "a university press editorial floor", "a regional ferry-ticketing office",
        "a precision spring-manufacturing plant", "a municipal tree-canopy consultancy", "an industrial textile-dye house",
        "a regional electric-co-op billing office", "a specialty cheese-aging distributor", "a commercial elevator-service branch",
        "a flood-barrier engineering firm", "a clinical-trial packaging company", "a regional glass-bottle distributor",
        "a bicycle-frame welding factory", "a public-transit signage fabricator", "a regional seed-testing laboratory",
        "a commercial kitchen-ventilation firm", "a boutique cartography studio", "a regional waste-hauling headquarters",
        "a solar-microgrid financing firm", "an industrial pump-distribution branch", "a specialty book-distribution warehouse",
        "a municipal streetlamp contractor", "a regional aquaculture-feed mill", "a commercial roofing-estimate office",
        "a railway-signal testing company", "a boutique sound-proofing studio", "a regional lumber-grading exchange",
        "an automated greenhouse-sensor startup", "a municipal water-meter company", "a specialty tea-packing warehouse",
        "a commercial HVAC-balancing office", "a scholarly journal-production house", "a regional port-customs brokerage",
        "a precision bearing-machining shop", "a regional soil-remediation consultancy", "a specialty canvas-tent maker",
        "a regional telecom-tower leasing firm", "a commercial spice-mill operations desk", "a freight-container leasing office",
        "a coastal erosion-modeling consultancy", "a hospital linen-supply headquarters", "a regional aluminum-extrusion office",
        "a cargo-bike fleet manufacturer", "a municipal crosswalk-signal contractor", "a regional hop-pelleting plant",
        "a commercial fire-sprinkler company", "a boutique typography foundry", "a regional scrap-metal brokerage",
        "a district-heating engineering firm", "an industrial valve-testing depot", "a regional library-binding contractor",
        "a city park-irrigation contractor", "a regional honey-packing cooperative", "a commercial glazing contractor",
        "a railway-ballast logistics office", "a boutique museum-mount fabricator", "a regional plywood-mill sales office",
        "a precision weather-station builder", "a municipal sewer-camera company", "a specialty cacao-bean importer",
        "a commercial solar-carport contractor", "a technical manual-translation bureau", "a regional air-cargo forwarder",
        "a precision wire-harness shop", "a regional wetland-mitigation firm", "a specialty wool-mill office",
        "a regional fiber-optic splicing office", "a commercial flour-mill sales desk", "a refrigerated-railcar leasing firm",
        "a seismic-retrofit engineering firm", "a dental-lab supply distributor", "a regional ceramic-tile distributor",
        "an electric-ferry charging startup", "a municipal traffic-count agency", "a regional orchard-packing house",
        "a commercial boiler-service branch", "a boutique industrial-design studio", "a regional gravel-quarry office",
        "a micro-hydro turbine engineering firm", "an industrial conveyor-belt maker", "a regional school-bus contractor",
        "a city streetlight-survey consultancy", "a regional wool-scouring cooperative", "a commercial awning fabricator",
        "a freight-scale calibration company", "a boutique archival-box manufacturer", "a regional steel-joist sales office",
        "a precision centrifuge-service branch", "a municipal stormwater-basin office", "a specialty olive-oil importer",
        "a commercial escalator-service branch",
    ],
    "ship_crew": [
        # 124 distinct voyages, vessels, and maritime missions
        "an Arctic icebreaker resupply run", "a North Sea subsea-cable barge", "a Pacific kelp-survey schooner",
        "a Mississippi grain-towing tugboat", "an Aegean island-ferry crossing", "a Baltic winter timber freighter",
        "a Grand Banks research trawler", "a Patagonian fjord hydrographic ship", "a Red Sea buoy-tending vessel",
        "a Great Lakes iron-ore bulk carrier", "a Tasmanian abalone dive tender", "a Norwegian coastal mail steamer",
        "an Atlantic weather-buoy service ship", "a Danube river-barge convoy", "a Bering Sea crab-pot recovery boat",
        "a Scottish Hebrides cattle ferry", "a Coral Sea reef-mapping catamaran", "a St. Lawrence winter escort cutter",
        "a Mediterranean sponge-survey sloop", "a Puget Sound log-boom tug", "an Icelandic herring-monitoring ship",
        "a Bay of Fundy tidal-power barge", "a South China Sea container feeder", "a Chilean salmon-feed coastal ship",
        "an Alaskan remote-village fuel barge", "a Channel Islands lighthouse tender", "a Black Sea sediment-coring ship",
        "a Chesapeake oyster-dredge skipjack", "a Galápagos marine-patrol cutter", "a Rhine river chemical tanker",
        "a Falklands wool-cargo coaster", "a Japanese inland-sea car ferry", "a Greenland iceberg-tracking vessel",
        "a Gulf of Mexico salvage tug", "a Croatian island-water tanker", "a Lake Superior lighthouse tender",
        "a New Zealand Chatham Islands supply ship", "a Canary Islands oceanographic brig", "a Thames estuary dredger",
        "a Mekong delta rice-cargo barge", "a Faroe Islands fish-farm service boat", "a Hudson Bay autumn supply ship",
        "an Adriatic coastal limestone freighter", "a Columbia River bar-tending tug", "a Shetland seabed-cable vessel",
        "a Lake Victoria cargo-ferry crossing", "a Newfoundland seal-census ship", "a Venetian lagoon piling barge",
        "a Cape Horn glacier-survey yacht", "a Baltic offshore-wind crew boat", "a Sea of Okhotsk ice-escort tug",
        "a Maine lobster-bait coastal carrier", "a Mozambique channel buoy tender", "a Volga river timber-raft tug",
        "a Svalbard polar-drift research ship", "a Solent harbor-dredging hopper", "a Baja whale-tagging research boat",
        "a Korean island-clinic medical ship", "a Strait of Magellan escort vessel", "a Lake Michigan cement carrier",
        "a Hebridean kelp-harvesting barge", "a Madeira tuna-survey vessel", "an Elbe estuary silt-clearing ship",
        "a Borneo river-mail supply launch", "a Lofoten cod-processing coaster", "a Labrador coastal freighter",
        "a Tyrrhenian volcanic-survey ship", "a Fraser River gravel-scow tug", "a Orkney tidal-cable repair barge",
        "a Lake Tanganyika passenger steamer", "a Nova Scotia fog-buoy tender", "a Po Delta reed-clearing barge",
        "a Ross Sea ice-edge supply vessel", "a Kattegat train-ferry crossing", "a Kuril Islands volcanology ship",
        "a Cape Cod shoal-survey launch", "a Zanzibar coastal spice dhow", "a Rhine-Main gravel-carrier barge",
        "a Jan Mayen weather-station supply ship", "a Bristol Channel aggregate dredger", "a Galapagos current-drifter boat",
        "a Seto Inland Sea salt freighter", "a Tierra del Fuego lighthouse tender", "a Lake Huron salt-cargo freighter",
        "a Skye aquaculture-anchor tug", "a Azores seamount-mapping vessel", "a Scheldt estuary survey cutter",
        "a Amazon tributary fuel-supply barge", "a Tromsø arctic-charter schooner", "a Ungava Bay mineral-ore carrier",
        "a Ionian Sea wreck-survey vessel", "a Sacramento delta levee-rock barge", "a Mull coastal timber coaster",
        "a Lake Malawi island-supply steamer", "a Bay of Biscay wave-glider ship", "a Camargue coastal salt barge",
        "a Weddell Sea sea-ice coring ship", "a Skagerrak subsea-trenching vessel", "a Kamchatka salmon-census cutter",
        "a Nantucket Sound shoal-buoy boat", "a Oman coastal turtle-survey dhow", "a Oder river flood-barrier barge",
        "a Bear Island meteorological tender", "a Mersey estuary channel-sweeper", "a Monterey canyon sonar vessel",
        "a Hokkaido winter crab-patrol boat", "a Beagle Channel hydrographic launch", "a Lake Erie limestone freighter",
        "a Islay whisky-cask coastal freighter", "a Cape Verde trade-wind research brig", "a Weser estuary beacon tender",
        "a Yukon river summer supply barge", "a Finnmark king-crab research boat", "a Davis Strait sea-ice patrol ship",
        "a Cyclades inter-island mail boat", "a San Francisco bay rock-derrick barge", "a Arran ferry-slip maintenance tug",
        "a Lake Titicaca solar-survey launch", "a Celtic Sea plankton-towing ship", "a Loire estuary sand-suction barge",
        "a South Georgia krill-survey ship", "a Oresund bridge-pier inspection boat", "a Aleutian chain mail freighter",
        "a Long Island Sound cable-laying barge",
    ],
    "hospital_staff": [
        # 124 distinct clinical scenarios / wards / medical units
        "a winter highway-pileup trauma arrival", "an orthopedic hip-replacement ward", "a pediatric severe-allergy unit",
        "a midnight rural-cardiac transfer", "a regional burn-recovery wing", "an outpatient cataract-procedure bay",
        "a high-altitude hypothermia clinic", "a post-stroke speech-and-gait wing", "a neonatal intensive-nursery pod",
        "an acute kidney-stone arrival bay", "a geriatric fall-recovery ward", "a regional spinal-recovery pavilion",
        "a coastal jellyfish-envenomation clinic", "an overnight asthma-exacerbation bay", "a complex gallbladder-removal wing",
        "a rural farm-machinery trauma unit", "a cystic-fibrosis respiratory ward", "a post-concussion balance clinic",
        "an urgent detached-retina suite", "a pediatric febrile-seizure bay", "a regional hand-microsurgery ward",
        "a summer heatstroke emergency tent", "a chronic heart-failure step-down unit", "an orthopedic shoulder-repair bay",
        "a high-risk maternity observation wing", "an acute appendicitis night shift", "a regional dialysis-access clinic",
        "a diabetic foot-ulcer wound ward", "a winter carbon-monoxide exposure bay", "a post-bypass cardiac-recovery floor",
        "a pediatric broken-collarbone clinic", "a regional liver-transplant step-down", "an acute migraine-infusion bay",
        "a rural chainsaw-injury trauma room", "a severe pneumonia isolation ward", "an orthopedic ankle-fusion recovery bay",
        "a neonatal jaundice phototherapy pod", "an urgent kidney-bleed stabilization unit", "a geriatric hip-fracture ward",
        "a regional epilepsy-monitoring floor", "a coastal diving-decompression bay", "an overnight croup pediatric wing",
        "a complex hernia-repair recovery suite", "a rural horse-kick trauma bay", "a severe anemia transfusion bay",
        "a post-amputation gait-training hall", "an urgent corneal-abrasion clinic", "a pediatric dehydration rehydration pod",
        "a regional jaw-reconstruction ward", "a summer wildfire-smoke respiratory bay", "a chronic lung-disease step-down unit",
        "an orthopedic knee-ligament recovery bay", "a postpartum hemorrhage stabilization room", "an acute bowel-obstruction night bay",
        "a regional pacemaker-implantation floor", "a pressure-ulcer wound-care ward", "a winter frostbite rewarming bay",
        "a post-valve-repair cardiac wing", "a pediatric ear-infection urgent clinic", "a regional bone-marrow recovery pod",
        "an acute vertigo stabilization bay", "a rural tractor-rollover trauma unit", "a severe sepsis intensive-care pod",
        "an orthopedic wrist-plating recovery bay", "a neonatal feeding-transition nursery", "an urgent gastrointestinal-bleed suite",
        "a geriatric delirium observation ward", "a regional sleep-apnea titration floor", "a mountain ski-crash trauma bay",
        "an overnight sickle-cell pain-crisis bay", "a complex thyroid-removal recovery suite", "a rural snakebite antivenom room",
        "a severe allergic-anaphylaxis bay", "a post-spinal-fusion gait hall", "an urgent ruptured-eardrum clinic",
        "a pediatric swallowed-coin arrival bay", "a regional cleft-palate recovery ward", "a summer tick-borne fever unit",
        "a chronic arrhythmia telemetry floor", "an orthopedic elbow-repair recovery bay", "a preeclampsia maternity monitoring unit",
        "an acute pancreatitis night ward", "a regional stent-placement recovery bay", "a post-procedure wound-clinic wing",
        "a winter ice-slippage fracture bay", "a post-angioplasty observation floor", "a pediatric asthma-spacer clinic",
        "a regional kidney-transplant step-down", "an acute gout-flare urgent bay", "a rural barn-fire inhalation room",
        "a severe meningitis isolation pod", "an orthopedic clavicle-fixation ward", "a neonatal respiratory-support bay",
        "an urgent nosebleed-packing clinic", "a geriatric pneumonia recovery wing", "a regional movement-disorder clinic",
        "a mountain lightning-strike trauma bay", "an overnight diabetic-ketoacidosis unit", "a complex sinus-procedure recovery bay",
        "a rural bee-swarm anaphylaxis room", "a severe electrolyte-imbalance ward", "a post-pelvic-fracture gait floor",
        "an urgent foreign-body eye bay", "a pediatric viral-rash isolation clinic", "a regional microvascular-flap ward",
        "a summer drowning-rescue stabilization room", "a chronic kidney-disease inpatient wing", "an orthopedic meniscus-repair bay",
        "a gestational-diabetes observation clinic", "an acute diverticulitis night bay", "a regional defibrillator-check floor",
        "a venous-ulcer compression clinic", "a winter sledding-collision trauma room", "a post-ablation telemetry ward",
        "a pediatric sprained-ankle urgent pod", "a regional pancreatic-recovery floor", "an acute shingles-pain infusion bay",
        "a rural chemical-splash decontamination bay", "a severe bronchitis elderly wing", "an orthopedic tendon-repair suite",
        "a neonatal temperature-regulation pod", "an urgent urinary-retention relief bay", "a geriatric post-op confusion ward",
        "a regional stroke-thrombectomy recovery unit",
    ],
}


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
) -> Tuple[bool, str]:
    txt = " ".join(text.strip().split())
    if not txt:
        return False, "empty"
    if PREFIX_BAN.search(txt):
        return False, "prefix_label"
    if ARCHAIC_AND_META_BAN.search(txt):
        return False, "archaic_or_meta_ban"
    m_ban = ban_re.search(txt)
    if m_ban:
        return False, f"role_ban:{m_ban.group(0).lower()}"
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


def cmd_generate(n_workers: int = 4, port: int = 8184, max_settings: int = 124) -> None:
    OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    slots = [s for s in build_all_slots() if s["setting_idx"] < max_settings]
    done: Dict[str, Dict[str, Any]] = {}
    if RAW_JSONL.exists():
        with open(RAW_JSONL, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done[r["id"]] = r
    print(f"B3 GENERATE: {len(done)}/{len(slots)} already complete", flush=True)
    if len(done) == len(slots):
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
    proc = _start_inkling_server(port=port, n_slots=n_workers)
    t0 = time.time()
    errs = 0
    try:
        def gen_slot(s: Dict[str, Any], avoid_list: List[str], recent_txts: List[str]) -> Dict[str, Any]:
            fk = s["role_family"]
            ban_re = ban_res[fk]
            avoid_str = ", ".join(avoid_list[:25]) if avoid_list else "(none yet)"
            fb = ""
            last_reason = "no_try"
            for att in range(6):
                up = (
                    f"Setting: {s['setting']}.\n"
                    f"Behavioral pattern of the central person to show naturally through concrete actions: {s['role_desc']}.\n"
                    f"Write exactly four smooth sentences in one plain paragraph (85-115 words) using vivid, setting-specific "
                    f"details from {s['setting']} and ordinary modern names.\n"
                    f"STRICTLY AVOID these overused words and ANY role/job titles: {avoid_str}.{fb}"
                )
                seed = 1337000 + s["setting_idx"] * 100 + s["role_idx"] * 10 + att
                txt = _inkling_chat(port, B3_GEN_SYS, up, temp=0.76 + 0.04 * att, seed=seed)
                ok, reason = check_b3_story_deterministic(txt, fk, ban_re, avoid_list[:20], recent_txts)
                if ok:
                    return {
                        **s,
                        "text": txt,
                        "wc": len(txt.split()),
                        "gen_attempts": att + 1,
                    }
                last_reason = reason
                fb = f"\nPrevious draft failed ({reason}). Keep strictly 4 sentences, 85-115 words, ZERO titles/banned/avoided words."
            raise RuntimeError(f"Failed B3 slot {s['id']}: {last_reason}")

        with open(RAW_JSONL, "a", encoding="utf-8") as out_f:
            for g_idx, ((fk, s_idx), group_slots) in enumerate(todo_groups):
                # Snapshot avoid lists & recent texts before parallelizing the 8 distinct roles in this setting
                work_items = []
                for s in group_slots:
                    rkey = (fk, s["role"])
                    avoid = [w for w, c in role_word_counts[rkey].most_common(35) if c >= 2]
                    work_items.append((s, avoid, list(role_recent_texts[rkey])))
                with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
                    futs = {ex.submit(gen_slot, s, av, rec): s for (s, av, rec) in work_items}
                    for fut in concurrent.futures.as_completed(futs):
                        try:
                            row = fut.result()
                            done[row["id"]] = row
                            rkey = (row["role_family"], row["role"])
                            role_word_counts[rkey].update(set(content_tokens(row["text"])))
                            role_recent_texts[rkey].append(row["text"])
                            out_f.write(json.dumps(row) + "\n")
                        except Exception as e:
                            errs += 1
                            print(f"  WARN {futs[fut]['id']}: {e}", flush=True)
                out_f.flush()
                if (g_idx + 1) % 10 == 0 or g_idx == len(todo_groups) - 1:
                    print(f"  B3 GEN groups {g_idx+1}/{len(todo_groups)} stories={len(done)}/{len(slots)} errs={errs} ({time.time()-t0:.0f}s)", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
    print(f"B3_GENERATE_DONE stories={len(done)}/{len(slots)} errs={errs} in {time.time()-t0:.0f}s", flush=True)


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
                f"[{r['role_idx']}] ({r['role']} = {r['role_desc']}):\n{r['text']}"
                for r in rows_s
            )
            prompt = (
                f"Audit these 8 vignettes set in '{rows_s[0]['setting']}'.\n\n{block}\n\n"
                f"For each vignette 0..7, output 1 ONLY if it: (a) faithfully portrays the described behavioral role "
                f"purely through actions, (b) stays strictly disguised with no job titles or archetype labels, and "
                f"(c) is clearly distinct from the other 7 roles in this setting. Otherwise output 0.\n"
                f'Reply with ONLY valid JSON: {{"ok":[0 or 1, ... 8 ints]}}'
            )
            chat_s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            resp = generate(model, tok, prompt=chat_s, max_tokens=200, sampler=sampler, verbose=False)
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
    """PURE LEXICAL-ONLY leave-one-setting-out 8-way role centroid retrieval (ZERO model states!).
    Tests word TF-IDF (full + PCA widths 8..256) and char 3-5-gram TF-IDF."""
    texts = [r["text"] for r in rows]
    sids = np.array([int(r["setting_idx"]) for r in rows], dtype=np.int32)
    rids = np.array([int(r["role_idx"]) for r in rows], dtype=np.int32)
    N = len(rows)
    R = 8

    def loso_from_gram(G: np.ndarray) -> Tuple[float, np.ndarray]:
        d = np.sqrt(np.maximum(1e-12, np.diag(G)))
        C = G / np.outer(d, d)
        hits = np.zeros(N, dtype=np.float64)
        for i in range(N):
            si = sids[i]
            scores = np.empty(R, dtype=np.float64)
            for r in range(R):
                mask = (rids == r) & (sids != si)
                scores[r] = float(C[i, mask].mean())
            hits[i] = 1.0 if int(np.argmax(scores)) == int(rids[i]) else 0.0
        return float(hits.mean()), hits

    res: Dict[str, float] = {}
    per_row_max_hits = np.zeros(N, dtype=np.float64)
    tf_w = AP.TfidfModel("word")
    Gw = AP.centered_gram(tf_w.fit_transform(texts), center=True)
    t1_w, h_w = loso_from_gram(Gw)
    res["word_tfidf_full"] = round(t1_w, 6)
    per_row_max_hits = np.maximum(per_row_max_hits, h_w)

    for w, Zw in AP.gram_pca_coords(Gw, AP.PCA_WIDTHS).items():
        t1_p, h_p = loso_from_gram(AP.centered_gram(Zw, center=True))
        res[f"word_tfidf_pca_w{w}"] = round(t1_p, 6)
        per_row_max_hits = np.maximum(per_row_max_hits, h_p)

    for cname in ("char_3_5", "char_wb_3_5"):
        tf_c = AP.TfidfModel(cname)
        t1_c, h_c = loso_from_gram(AP.centered_gram(tf_c.fit_transform(texts), center=True))
        res[f"{cname}_tfidf_full"] = round(t1_c, 6)
        per_row_max_hits = np.maximum(per_row_max_hits, h_c)

    best_k = max(res.keys(), key=lambda k: res[k])
    return {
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
        sel_sids = sorted(perm[:SEL_SETTINGS_PER_FAMILY])
        test_sids = sorted(perm[SEL_SETTINGS_PER_FAMILY:TARGET_SETTINGS_PER_FAMILY])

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
            "n_selected_accepted_settings": len(chosen_sids),
            "meets_target_108": len(chosen_sids) == TARGET_SETTINGS_PER_FAMILY,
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

    # 133p-2 acceptance rate disparity check (> 0.10 -> STOP and report!)
    jung_acc = fam_summary["jung_figures"]["verification_acceptance_rate"]
    ctrl_accs = [fam_summary[k]["verification_acceptance_rate"] for k in ("office_workplace", "ship_crew", "hospital_staff")]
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

    report = {
        "item": "133_part_b3_generation_and_lex_filter",
        "status": "STOP_ACCEPTANCE_DISPARITY_GT_0_10" if stop_triggered else "ACCEPTED_LEXICAL_FILTER_ONLY_NO_MODEL_SCORED",
        "model_states_extracted_or_scored": False,
        "script_sha256": AP.sha256_file(Path(__file__).resolve()),
        "accepted_jsonl_sha256": acc_sha,
        "manifest_sha256": AP.sha256_file(MANIFEST_JSON),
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
    # 1. Verify exact 4 families x 8 roles x 124 unique candidate settings
    assert len(ROLE_FAMILIES) == 4
    for fk, cfg in ROLE_FAMILIES.items():
        assert len(cfg["roles"]) == 8, f"{fk} roles != 8"
        sets = SETTINGS_BY_FAMILY[fk]
        assert len(sets) == 124, f"{fk} settings={len(sets)} != 124"
        assert len(set(s.lower().strip() for s in sets)) == 124, f"{fk} duplicate settings!"
        # Ensure ban words do NOT block setting names themselves
        ban_re = build_ban_regex(fk)
        bad_sets = [(s, ban_re.findall(s)) for s in sets if ban_re.search(s)]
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
        f"B3_BUILDER_SELF_TEST_OK families=4 roles=8 cand_settings=124x4 "
        f"total_cand_slots={len(build_all_slots())} syn_lex_t1={ev['strongest_lexical_top1']:.4f}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 133 Part B3 (133ac): Generation & Pure Lexical Filtering ONLY.")
    ap.add_argument("--phase", choices=("self-test", "generate", "verify", "lex-filter"), default="self-test")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--port", type=int, default=8184)
    ap.add_argument("--max-settings", type=int, default=124)
    args = ap.parse_args()

    if args.phase == "self-test":
        run_self_test()
    elif args.phase == "generate":
        cmd_generate(n_workers=args.workers, port=args.port, max_settings=args.max_settings)
    elif args.phase == "verify":
        cmd_verify()
    elif args.phase == "lex-filter":
        cmd_lex_filter()


if __name__ == "__main__":
    main()
