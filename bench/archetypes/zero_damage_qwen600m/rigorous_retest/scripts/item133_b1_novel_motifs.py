#!/usr/bin/env python3
"""Item 133 Amendment 4 (A4-2): Pre-Committed Mythic & Control Motif Lists for the Novel-Plot Arm.

Committed STRICTLY BEFORE generating any B1 classic or novel story (ZERO story text).
  - 24 archetypal mythic motifs (including all 10 explicitly named in A4-2)
  - 24 non-mythic process motifs for EACH of the 4 control kinds (technical_mechanisms,
    everyday_procedures, institutional_business, sports_game_narratives)
  - Each candidate novel family draws 2 or 3 motifs at random (deterministic seed = 13394),
    yielding up to C(24,2) + C(24,3) = 2,300 unique motif combinations per class/kind.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

MotifSpec = Tuple[str, str]

# 24 Archetypal Mythic Motifs (first 10 verbatim from A4-2 + 14 classic non-overlapping archetypal motifs)
MYTHIC_MOTIFS: List[MotifSpec] = [
    ("descent_and_return", "descent and return — entering a dark or closed realm beneath the surface and coming back altered"),
    ("death_and_rebirth", "death and rebirth — an apparent complete ending or ruin that clears the ground for renewal"),
    ("impossible_task", "the impossible task — a demand that seems unachievable by ordinary means until approached obliquely"),
    ("forbidden_act", "the forbidden act — crossing one explicit prohibition out of curiosity, loyalty, or temptation"),
    ("helper_on_road", "the helper met on the road — an unassuming passerby whose small kindness or clue unlocks the crisis"),
    ("trickster_reversal", "the trickster's reversal — a playful inversion of rigid rules that turns a trap back on its maker"),
    ("lost_child_high_birth", "the lost child of high birth — an overlooked junior whose hidden lineage or mastery surfaces under pressure"),
    ("shape_change", "the shape change — shifting outer guise or social role to survive an ordeal before reclaiming true form"),
    ("guarded_treasure", "the guarded treasure — a coveted store protected by a watchful barrier that tests worthy intent"),
    ("fatal_gift", "the fatal gift — an alluring present or upgrade whose hidden cost undoes the receiver"),
    ("sacred_vow_tested", "the sacred vow tested — a solemn pledge strained to breaking when honoring it threatens personal loss"),
    ("silent_ordeal", "the silent ordeal — enduring unfair suspicion without speaking until a slow redemptive work completes"),
    ("exile_and_homecoming", "the exile and homecoming — banishment to harsh margins followed by a disguised return to restore order"),
    ("mistaken_double", "the mistaken twin or double — two near-identical counterparts whose swapped identities expose hidden loyalty"),
    ("wounded_healer", "the wounded healer — someone scarred by an old failure who uses that exact scar to rescue another"),
    ("prophetic_warning_inverted", "the prophetic warning inverted — trying desperately to dodge a foretold mishap triggers it directly"),
    ("borrowed_power_time_limit", "the borrowed power with a time limit — an extraordinary aid that expires cleanly at a fixed hour"),
    ("threshold_trial", "the threshold trial — an exacting boundary test that bars premature entry until real readiness is shown"),
    ("sacrificial_substitute", "the sacrificial substitute — stepping voluntarily into another's penalty so a vulnerable ally goes free"),
    ("unasked_question", "the unasked question — polite restraint stops someone from asking the one plain question that would heal the hall"),
    ("stolen_secret_tool", "the stolen secret tool — taking a hoarded vital instrument from elites to place it in ordinary hands"),
    ("false_claimant_unmasked", "the false claimant unmasked — an impostor enjoying stolen credit gets tripped by one unforgeable test"),
    ("hubris_flood_or_drought", "the hubris-triggered flood or drought — arrogant neglect of natural limits provokes sudden scarcity or deluge"),
    ("loyal_outcast_remembers", "the loyal outcast who remembers — an expelled figure alone retains the forgotten key when crisis hits"),
]

# 24 Non-Mythic Process Motifs for EACH of the 4 Control Kinds (133ab)
CONTROL_MOTIFS_BY_KIND: Dict[str, List[MotifSpec]] = {
    "technical_mechanisms": [
        ("feedback_delay", "delayed sensor feedback causing corrective oscillation"),
        ("saturation_ceiling", "hitting a hard physical actuator limit while control error keeps accumulating"),
        ("thermal_drift", "slow temperature rise shifting mechanical clearance or calibration"),
        ("pressure_drop", "narrow constriction lowering side pressure and altering downstream flow"),
        ("synchronized_retry", "multiple units retrying on identical timers and overwhelming a recovering hub"),
        ("lock_contention", "shared resource locking stalling higher-urgency tasks"),
        ("signal_reflection", "abrupt line mismatch bouncing energy back to distort readings"),
        ("cyclic_wear", "repeated modest load cycles slowly extending a microscopic flaw"),
        ("buffer_overflow_lag", "oversized waiting queues hiding delays and hurting responsiveness"),
        ("cache_eviction_loop", "working set barely exceeding fast local storage and forcing constant reloads"),
        ("clock_offset", "slight timer drift between independent stations scrambling event order"),
        ("partition_divergence", "severed link causing two redundant halves to record conflicting updates"),
        ("filter_buildup", "trapped debris steadily raising backpressure across a fine screen"),
        ("viscosity_shift", "ambient cold thickening protective fluid and starving moving bearings"),
        ("crosstalk_bleed", "parallel high-power routing inducing phantom spikes on unshielded lines"),
        ("rounding_accumulation", "coarse step truncation building a steady directional offset over long chains"),
        ("drain_shutdown", "halting new intake while letting active jobs complete cleanly"),
        ("jittered_backoff", "randomized widening intervals breaking synchronized load surges"),
        ("checksum_verification", "compact fingerprint catching silent storage corruption early"),
        ("canary_slice", "routing a tiny traffic fraction to a fresh change to spot faults safely"),
        ("phase_buffering", "absorbing sudden heat bursts inside a melting transition medium"),
        ("standing_wave_node", "hard parallel reflections creating loud hot spots and dead zones"),
        ("zero_offset_bias", "forgetting to re-zero a gauge after changing fixture mass"),
        ("capillary_creep", "porous contact slowly drawing liquid across a barrier lip"),
    ],
    "everyday_procedures": [
        ("temperature_staging", "adjusting ambient warmth and wait time by feel rather than fixed clock"),
        ("cold_rinse_stabilize", "using cold treatment first so heat does not lock a spill permanently"),
        ("thin_layer_curing", "applying ultra-thin successive coats instead of one thick sticky layer"),
        ("grain_alignment", "matching tool stroke direction to natural material fiber slope"),
        ("pre_cure_cleanup", "wiping excess residue cleanly while still damp before hardening"),
        ("opposing_tension_balance", "tightening opposite fasteners in small alternating quarter-turns"),
        ("staged_acclimation", "gradually exposing sensitive plants or pets to outdoor conditions"),
        ("air_pocket_removal", "working dense paste systematically to expel trapped bubbles before heating"),
        ("gradual_emulsion", "adding liquid drop by drop under brisk motion so mixtures bind smoothly"),
        ("off_heat_resting", "pausing briefly off direct heat so internal moisture redistributes evenly"),
        ("thermal_shock_lock", "plunging heated items straight into ice water to lock crispness"),
        ("minimal_folding", "combining wet and dry ingredients lightly to avoid toughening texture"),
        ("heavy_low_load", "packing dense weight low and close to the pivot for balance"),
        ("angled_anchoring", "driving stakes outward under steady cord tension against gusts"),
        ("airflow_layering", "building loose fine fuel underneath heavier pieces for clean ignition"),
        ("star_sequence_seating", "tightening bolts in alternating cross order so parts seat flush"),
        ("feathered_patching", "widening each thin sanded coat to blend repairs seamlessly"),
        ("over_under_coiling", "alternating loop twists so long cables pay out without kinks"),
        ("neutral_reference_check", "calibrating color or pitch against one plain neutral reference"),
        ("fifo_shelf_rotation", "shifting older perishable stock forward whenever fresh goods arrive"),
        ("countdown_transition", "giving calm spaced time warnings before ending an engaging activity"),
        ("single_touch_sorting", "handling incoming paperwork once directly beside filing and recycling"),
        ("smother_cutoff", "sealing a flaring container smoothly to starve oxygen without splashing"),
        ("offsite_redundant_copy", "storing a mirror copy in a separate location against single-device loss"),
    ],
    "institutional_business": [
        ("escrow_holdback", "parking milestone funds with a neutral custodian until independent inspection"),
        ("dual_authorization", "requiring two independent officers to countersign large transfers"),
        ("automatic_sunset", "embedding an expiration date forcing formal renewal review of temporary rules"),
        ("phased_grandfathering", "granting incumbents a bounded upgrade window under stricter new standards"),
        ("sealed_bid_opening", "locking rival quotes until a fixed public timestamp to block peeking"),
        ("conflict_recusal", "voluntarily disclosing a prior tie and stepping out of a selection vote"),
        ("independent_tip_channel", "routing misconduct alerts outside local management reporting lines"),
        ("blameless_timeline_review", "auditing missing guardrails rather than scapegoating frontline operators"),
        ("immutable_adjustment_log", "stamping every inventory change with user identity and reason code"),
        ("staggered_seat_rotation", "replacing only one-third of a governing board per cycle for continuity"),
        ("cure_window_notice", "granting a bounded formal repair period before contract termination"),
        ("dual_supplier_split", "dividing orders between a low-cost primary plant and a local backup shop"),
        ("working_capital_bridge", "bridging the timing gap between upfront material cost and late customer payment"),
        ("proactive_covenant_waiver", "notifying a lender early before a seasonal dip trips a loan ratio"),
        ("vesting_milestone_cliff", "earning ownership slices only after completing a minimum service term"),
        ("cross_sell_entry_pricing", "pricing a basic staple near cost to draw traffic toward specialty lines"),
        ("offpeak_demand_shift", "discounting quiet morning slots to relieve weekend capacity crunches"),
        ("channel_margin_clash", "direct online discounting alienating regional wholesale distributors"),
        ("voluntary_early_recall", "proactively replacing a small batch of defective units before fines hit"),
        ("mutual_cross_license", "two rivals swapping overlapping rights so both can ship cleanly"),
        ("shadow_succession_overlap", "pairing a retiring veteran with a replacement to transfer tacit habits"),
        ("bus_factor_rotation", "drilling rotating backups on critical single-person monthly workflows"),
        ("matched_pilot_control", "testing a workflow change on three branches while holding three matched controls steady"),
        ("portability_exit_drill", "rehearsing full data export annually to prevent provider lock-in"),
    ],
    "sports_game_narratives": [
        ("late_energy_reserve", "conserving stamina behind frontrunners before launching a closing surge"),
        ("negative_pace_split", "holding slightly slower than target early to overtake fading rivals late"),
        ("sideline_angle_trap", "steering a ball-handler toward the boundary to cut passing options in half"),
        ("synchronized_line_step", "stepping forward in unison a beat before a pass to strand attackers offside"),
        ("compact_counter_spring", "packing defenders tight near goal to launch rapid vertical breaks"),
        ("high_post_zone_crack", "placing a calm distributor in the middle gap to collapse perimeter coverage"),
        ("switch_mismatch_hunt", "setting repeated screens until a slow defender is isolated on a nimble handler"),
        ("tempo_clock_drain", "using patient possession late with a slim lead to force reckless lunges"),
        ("pattern_setup_deception", "repeating one conservative play to pull deep defenders forward before striking deep"),
        ("offspeed_timing_break", "pairing fast high sequences with a slow dipping changeup to ruin swing rhythm"),
        ("open_side_placement", "tapping softly into wide vacated space when opponents over-shift heavily"),
        ("net_rush_rhythm_shift", "abruptly charging forward after long baseline rallies to compress reaction time"),
        ("early_sacrifice_initiative", "yielding a minor early asset to seize active lanes while rivals lag behind"),
        ("forced_move_squeeze", "locking all safe replies so the obligation to act forces a fatal concession"),
        ("far_corner_pivot", "abandoning a tiny local skirmish to claim a high-value open quadrant"),
        ("odds_disciplined_fold", "laying down a sunk stake calmly when late odds turn sharply unfavorable"),
        ("wind_shift_split", "breaking away from the pack early to catch an incoming favorable breeze"),
        ("turn_underwater_edge", "maximizing streamlined glide off each wall turn to shave split tenths"),
        ("momentum_redirect_sweep", "pivoting smoothly with a heavier opponent's shove instead of bracing stiffly"),
        ("decoy_feint_opening", "flashing a sharp high threat to trigger a reflex block and strike underneath"),
        ("conservative_hazard_layup", "playing deliberately short of a tight hazard with a safe lead to lock par"),
        ("pit_undercut_jump", "pitting one lap earlier for fresh grip to leapfrog a rival on track"),
        ("split_lane_pressure", "sending one fast threat down an unguarded wing to fracture defensive coverage"),
        ("pre_event_taper_peak", "slashing heavy training volume in the final fortnight to unlock peak race freshness"),
    ],
}

CONTROL_KINDS = tuple(CONTROL_MOTIFS_BY_KIND.keys())
SEED_NOVEL_DRAWS = 13394


def draw_novel_motif_specs(n_myth_cands: int = 300, n_per_ctrl_kind: int = 75, seed: int = SEED_NOVEL_DRAWS) -> List[Dict[str, object]]:
    """Deterministically draw unique 2-or-3-motif combinations for invented mythic & invented control outlines."""
    rng = np.random.default_rng(seed)
    out: List[Dict[str, object]] = []
    fidx = 0

    def _draw_group(half: str, ckind: str, pool: List[MotifSpec], count: int) -> None:
        nonlocal fidx
        seen = set()
        for k in range(count):
            # Strictly balance 1/3 2-motif and 2/3 3-motif draws across every class & kind
            # (keeps unique 2-motif draws <= C(24,2)=276 up to count=828 while keeping motif pools untouched!)
            m_len = 2 if (k % 3 == 0) else 3
            while True:
                idxs = tuple(sorted(int(x) for x in rng.choice(len(pool), size=m_len, replace=False)))
                if idxs not in seen:
                    seen.add(idxs)
                    break
            picked = [pool[i] for i in idxs]
            out.append({
                "novel_idx": fidx,
                "novel_id": f"nov_{ckind[:4]}_{fidx:04d}",
                "half": half,
                "control_kind": ckind,
                "n_motifs": m_len,
                "motif_ids": [p[0] for p in picked],
                "motif_descs": [p[1] for p in picked],
            })
            fidx += 1

    _draw_group("myth", "myth", MYTHIC_MOTIFS, n_myth_cands)
    for ck in CONTROL_KINDS:
        _draw_group("control", ck, CONTROL_MOTIFS_BY_KIND[ck], n_per_ctrl_kind)
    return out


if __name__ == "__main__":
    assert len(MYTHIC_MOTIFS) == 24
    for ck, lst in CONTROL_MOTIFS_BY_KIND.items():
        assert len(lst) == 24, (ck, len(lst))
    specs = draw_novel_motif_specs(300, 75)
    print(f"NOVEL_MOTIFS_OK mythic=24 ctrl=24x4 drawn={len(specs)}")
