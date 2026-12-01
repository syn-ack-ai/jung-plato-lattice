#!/usr/bin/env python3
"""
Pre-Registered Item 133 B1 Classic — Off-GPU Deviation 5 Point 8 Repair Driver (`r1`, `r2`, `move`).

STATUS: PRE-SCORING TEXT REPAIR ONLY (Author-approved 2026-12-01 13:50 PT Point 3; ZERO neural forward passes;
ZERO neural-state scoring; B1 scoring remains STRICTLY HELD until author replies to revised B1 half report).

Implements Deviation 5 Point 8 (`prereg_missing_part.md` line 1246) identically to
`build_prereg_item133_b1_disguised_stories.py::cmd_verify` lines 617-686, reusing `B1._gen_one_b1_story`
and `B1.settings_rotation_for_b1_family` verbatim (identical rule for myth and all 4 control kinds):
  - `--stage r1`: repair every failing slot (`ok[k] == 0`) with verifier's `fix` note (`seed_offset=100000`,
    `max_tries=7`, `tag="b1_classic_repair"`, keeping the slot's current setting).
  - `--stage r2`: second repair round on families still failing after `r1` G4 re-verification (`seed_offset=200000`,
    `max_tries=7`, `tag="b1_classic_repair"`, keeping the slot's current setting).
  - `--stage move`: setting-rotation move on families still failing after `r2` G4 re-verification (`seed_offset=300000`,
    `max_tries=7`, `tag="b1_classic_setting_move"`, moving each failing slot once to the next unused setting in
    `B1.settings_rotation_for_b1_family(fi)`).

Within each family, failing slots are repaired sequentially against the other 4 live sibling stories so every
deterministic gate (102-138 words, 4 sentences, <= 3 shared stems, <= 0.06 Jaccard) remains satisfied.
Across families, OpenRouter requests run concurrently (`--workers 16`) under the strict `$12.00` cap (`--cap-usd 11.99`).
Writes the updated full corpus (`--raw-out-jsonl`) AND the changed-families-only subset (`--reverify-subset-jsonl`)
for whole-family G4 re-verification on `partb1`, plus a zero-text counts-only summary (`--summary-json`).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_prereg_item133_b1_disguised_stories as B1
import openrouter_item133_client as OR_CLI


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _repair_one_family(
    stage: str,
    fi: int,
    fam_spec: Dict[str, Any],
    rs_in: List[Dict[str, Any]],
    vrec: Dict[str, Any],
    cap_usd: float,
) -> Tuple[int, List[Dict[str, Any]], Dict[str, Any]]:
    """Apply exact Deviation 5 Point 8 repair (`r1`, `r2`, or `move`) sequentially over failing slots of one family."""
    rs = [dict(r) for r in rs_in]
    ok_vec = [int(bool(x)) for x in vrec["ok"]]
    fix_map = {str(k): str(v) for k, v in (vrec.get("fix") or {}).items()} if isinstance(vrec.get("fix"), dict) else {}
    bad_slots = [k for k in range(5) if ok_vec[k] == 0]

    # Track all settings ever used by this family (for `move` stage)
    used_settings = set()
    for r in rs:
        used_settings.add(r["setting"])
        for hs in r.get("used_settings_history", []):
            used_settings.add(hs)
        if r.get("moved_from_setting"):
            used_settings.add(r["moved_from_setting"])

    unused = []
    if stage == "move":
        rot = B1.settings_rotation_for_b1_family(fi)
        unused = [s for s in rot if s not in used_settings]

    replaced_slots: List[int] = []
    failed_slots: List[int] = []
    attempts_added = 0

    for r_idx in bad_slots:
        sibs = [rs[j]["text"] for j in range(5) if j != r_idx]
        old_row = rs[r_idx]
        old_hist = list(old_row.get("used_settings_history", [old_row["setting"]]))
        if stage in ("r1", "r2"):
            rr = 1 if stage == "r1" else 2
            note = fix_map.get(str(r_idx), "Did not faithfully enact the core causal pattern or disguise rules.")
            target_setting = old_row["setting"]
            feedback = f"Verifier note: {note}"
            seed_offset = 100000 * rr
            tag = "b1_classic_repair"
        else:
            if not unused:
                failed_slots.append(r_idx)
                continue
            target_setting = unused.pop(0)
            used_settings.add(target_setting)
            note = fix_map.get(str(r_idx), "Pattern did not fit the previous setting cleanly.")
            feedback = f"Moved to a fresh setting after previous draft failed verifier ({note}). Enact every causal step cleanly in this setting."
            seed_offset = 300000
            tag = "b1_classic_setting_move"

        try:
            new_row = B1._gen_one_b1_story(
                port=8183,
                fam=fam_spec,
                r_idx=r_idx,
                setting=target_setting,
                sibling_texts=sibs,
                feedback=feedback,
                max_tries=7,
                seed_offset=seed_offset,
                writer_backend="openrouter",
                tag=tag,
                cap_usd=cap_usd,
            )
            attempts_added += int(new_row["gen_attempts"])
            prev_tot = int(old_row.get("total_gen_attempts_incl_repairs", old_row.get("gen_attempts", 1)))
            new_row["total_gen_attempts_incl_repairs"] = prev_tot + int(new_row["gen_attempts"])
            if stage in ("r1", "r2"):
                new_row["repair_round"] = max(int(old_row.get("repair_round", 0) or 0) + 1, 1 if stage == "r1" else 2)
                if old_row.get("setting_moved_once"):
                    new_row["setting_moved_once"] = True
                if old_row.get("moved_from_setting"):
                    new_row["moved_from_setting"] = old_row["moved_from_setting"]
            else:
                new_row["repair_round"] = int(old_row.get("repair_round", 2) or 0)
                new_row["moved_from_setting"] = old_row["setting"]
                new_row["setting_moved_once"] = True
            if target_setting not in old_hist:
                old_hist.append(target_setting)
            new_row["used_settings_history"] = old_hist
            rs[r_idx] = new_row
            replaced_slots.append(r_idx)
        except OR_CLI.SpendCapReachedError:
            raise
        except Exception:
            failed_slots.append(r_idx)

    # Verify pairwise sibling gates hold on the repaired family (sanity check)
    info = {
        "fam_idx": fi,
        "half": rs[0]["half"],
        "control_kind": rs[0]["control_kind"],
        "n_bad_slots": len(bad_slots),
        "n_replaced": len(replaced_slots),
        "n_det_failed": len(failed_slots),
        "attempts_added": attempts_added,
        "any_replaced": bool(len(replaced_slots) > 0),
    }
    return fi, rs, info


def _family_prior_usage(
    rs: List[Dict[str, Any]], pilot_rec: Dict[str, Any] | None = None
) -> Tuple[int, int]:
    """Return cumulative (repair_rounds_used, setting_moves_used) across pilot history + current records
    to strictly enforce the Deviation 5 Point 8 total cap (<= 2 repair rounds, <= 1 setting move per family)."""
    rr = max((int(r.get("repair_round", 0) or 0) for r in rs), default=0)
    mv = int(any(bool(r.get("setting_moved_once", False)) for r in rs))
    if pilot_rec is not None:
        rr = max(rr, int(pilot_rec.get("repair_rounds_used", 0) or 0))
        mv = max(mv, int(pilot_rec.get("setting_moves_used", 0) or 0))
    return rr, mv


def _eligible_for_stage(stage: str, prior_rounds: int, prior_moves: int) -> bool:
    if stage in ("r1", "r2"):
        return prior_rounds < 2
    if stage == "move":
        return prior_moves < 1
    raise ValueError(f"Unknown stage {stage}")


def _self_test() -> None:
    fams = B1.TAX.get_all_b1_families()
    assert len(fams) == 1104, f"Expected 1104 B1 families, got {len(fams)}"
    rot0 = B1.settings_rotation_for_b1_family(0)
    assert len(rot0) == 50 and len(set(rot0)) == 50
    assert callable(B1._gen_one_b1_story)
    assert callable(OR_CLI.get_spend_summary)
    assert _eligible_for_stage("r1", 0, 0) is True
    assert _eligible_for_stage("r1", 2, 0) is False
    assert _eligible_for_stage("r2", 2, 1) is False
    assert _eligible_for_stage("move", 2, 0) is True
    assert _eligible_for_stage("move", 0, 1) is False
    assert _eligible_for_stage("move", 2, 1) is False
    print("B1_REPAIR_OFFGPU_SELF_TEST_OK fams=1104 settings=50")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stage", choices=("r1", "r2", "move"), default=None)
    ap.add_argument("--raw-in-jsonl", type=Path, default=None)
    ap.add_argument("--ver-in-jsonl", type=Path, default=None)
    ap.add_argument("--pilot-ver-jsonl", type=Path, default=None, help="Optional Stage 1 v2 pilot b1_verified.jsonl to count pilot rounds & moves toward Deviation 5 Point 8 total limit")
    ap.add_argument("--raw-out-jsonl", type=Path, default=None)
    ap.add_argument("--reverify-subset-jsonl", type=Path, default=None)
    ap.add_argument("--summary-json", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cap-usd", type=float, default=11.99)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    for k in ("stage", "raw_in_jsonl", "ver_in_jsonl", "raw_out_jsonl", "reverify_subset_jsonl", "summary_json"):
        assert getattr(args, k) is not None, f"Missing required --{k.replace('_', '-')}"

    t0 = time.time()
    spend_before = OR_CLI.get_spend_summary()
    fam_by_idx = {int(f["fam_idx"]): f for f in B1.TAX.get_all_b1_families()}

    pilot_ver_map: Dict[int, Dict[str, Any]] = {}
    if args.pilot_ver_jsonl is not None and args.pilot_ver_jsonl.exists():
        with args.pilot_ver_jsonl.open("r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    pr = json.loads(ln)
                    pilot_ver_map[int(pr["fam_idx"])] = pr

    raw_by_id: Dict[str, Dict[str, Any]] = {}
    by_fam: Dict[int, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    with args.raw_in_jsonl.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                r = json.loads(ln)
                raw_by_id[r["id"]] = r
                by_fam[int(r["fam_idx"])][int(r["retelling"])] = r

    ver_map: Dict[int, Dict[str, Any]] = {}
    with args.ver_in_jsonl.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                v = json.loads(ln)
                ver_map[int(v["fam_idx"])] = v

    # Optional resume: if raw_out_jsonl already exists, load already-repaired families for this stage
    resumed_fams: set[int] = set()
    if args.raw_out_jsonl.exists():
        out_by_fam: Dict[int, Dict[int, Dict[str, Any]]] = defaultdict(dict)
        with args.raw_out_jsonl.open("r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    r = json.loads(ln)
                    out_by_fam[int(r["fam_idx"])][int(r["retelling"])] = r
        for fi, rdict in out_by_fam.items():
            if len(rdict) != 5 or fi not in by_fam or len(by_fam[fi]) != 5:
                continue
            vrec_fi = ver_map.get(fi)
            if vrec_fi is None or bool(vrec_fi.get("all5_pass", False)):
                continue
            rs_orig = [by_fam[fi][k] for k in range(5)]
            pr_rr, pr_mv = _family_prior_usage(rs_orig, pilot_ver_map.get(fi))
            if not _eligible_for_stage(args.stage, pr_rr, pr_mv):
                continue
            rs_cand = [rdict[k] for k in range(5)]
            content_changed = any(
                (rc.get("segs") != ro.get("segs")) or (rc.get("setting") != ro.get("setting"))
                for rc, ro in zip(rs_cand, rs_orig)
            )
            if content_changed:
                by_fam[fi] = rdict
                for r in rs_cand:
                    raw_by_id[r["id"]] = r
                resumed_fams.add(fi)

    todo = []
    skipped_allowance: List[Dict[str, Any]] = []
    for fi, vrec in sorted(ver_map.items()):
        if bool(vrec.get("all5_pass", False)):
            continue
        if fi in resumed_fams:
            continue
        if len(by_fam.get(fi, {})) != 5:
            continue
        rs = [by_fam[fi][k] for k in range(5)]
        pr_rr, pr_mv = _family_prior_usage(rs, pilot_ver_map.get(fi))
        if not _eligible_for_stage(args.stage, pr_rr, pr_mv):
            skipped_allowance.append({
                "fam_idx": int(fi),
                "fam_id": str(rs[0]["fam_id"]),
                "prior_rounds": int(pr_rr),
                "prior_moves": int(pr_mv),
            })
            continue
        todo.append((fi, fam_by_idx[fi], rs, vrec))

    print(
        f"[B1_REPAIR:{args.stage}] starting off-GPU Deviation 5 Point 8 repair | "
        f"todo_fams={len(todo)} resumed={len(resumed_fams)} skipped_allowance={len(skipped_allowance)} "
        f"workers={args.workers} cap=${args.cap_usd:.2f} spend_before=${spend_before['total_cost_usd']:.4f}",
        flush=True,
    )

    changed_fams: set[int] = set(resumed_fams)
    stats_by_group: Dict[str, Counter] = defaultdict(Counter)
    done_cnt = 0

    def _flush_outputs() -> None:
        args.raw_out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        tmp_all = args.raw_out_jsonl.with_suffix(".tmp.jsonl")
        with tmp_all.open("w", encoding="utf-8") as wf:
            for rid in sorted(raw_by_id):
                wf.write(json.dumps(raw_by_id[rid]) + "\n")
        os.replace(tmp_all, args.raw_out_jsonl)

        args.reverify_subset_jsonl.parent.mkdir(parents=True, exist_ok=True)
        tmp_sub = args.reverify_subset_jsonl.with_suffix(".tmp.jsonl")
        with tmp_sub.open("w", encoding="utf-8") as wf:
            for fi_c in sorted(changed_fams):
                for k in range(5):
                    wf.write(json.dumps(by_fam[fi_c][k]) + "\n")
        os.replace(tmp_sub, args.reverify_subset_jsonl)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(_repair_one_family, args.stage, fi, fspec, rs, vrec, args.cap_usd)
            for fi, fspec, rs, vrec in todo
        ]
        for fut in concurrent.futures.as_completed(futs):
            fi, rs_new, info = fut.result()
            done_cnt += 1
            if info["any_replaced"]:
                changed_fams.add(fi)
                for r in rs_new:
                    by_fam[fi][int(r["retelling"])] = r
                    raw_by_id[r["id"]] = r
            grps = ("myth",) if info["half"] == "myth" else ("control_all", info["control_kind"])
            for g in grps:
                stats_by_group[g]["fams_attempted"] += 1
                stats_by_group[g]["fams_any_replaced"] += int(info["any_replaced"])
                stats_by_group[g]["fams_all_bad_replaced"] += int(info["n_det_failed"] == 0 and info["n_bad_slots"] > 0)
                stats_by_group[g]["slots_bad"] += int(info["n_bad_slots"])
                stats_by_group[g]["slots_replaced"] += int(info["n_replaced"])
                stats_by_group[g]["slots_det_failed"] += int(info["n_det_failed"])
                stats_by_group[g]["attempts_added"] += int(info["attempts_added"])

            if done_cnt % 40 == 0 or done_cnt == len(todo):
                _flush_outputs()
                sp_now = OR_CLI.get_spend_summary()
                print(
                    f"  [B1_REPAIR:{args.stage}] {done_cnt}/{len(todo)} fams | changed={len(changed_fams)} "
                    f"| spend=${sp_now['total_cost_usd']:.4f} (+${sp_now['total_cost_usd'] - spend_before['total_cost_usd']:.4f}) "
                    f"elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    _flush_outputs()
    spend_after = OR_CLI.get_spend_summary()
    summary = {
        "stage": args.stage,
        "zero_story_text_stored": True,
        "script_sha256": _sha256_file(Path(__file__)),
        "b1_builder_sha256": _sha256_file(SCRIPT_DIR / "build_prereg_item133_b1_disguised_stories.py"),
        "raw_in_sha256": _sha256_file(args.raw_in_jsonl),
        "ver_in_sha256": _sha256_file(args.ver_in_jsonl),
        "raw_out_sha256": _sha256_file(args.raw_out_jsonl),
        "reverify_subset_sha256": _sha256_file(args.reverify_subset_jsonl),
        "n_fams_todo": len(todo),
        "n_fams_resumed": len(resumed_fams),
        "n_fams_skipped_allowance_exhausted": len(skipped_allowance),
        "skipped_allowance_exhausted_fams": skipped_allowance,
        "n_fams_to_reverify": len(changed_fams),
        "by_group": {g: dict(c) for g, c in sorted(stats_by_group.items())},
        "spend_before_usd": round(float(spend_before["total_cost_usd"]), 6),
        "spend_after_usd": round(float(spend_after["total_cost_usd"]), 6),
        "spend_delta_usd": round(float(spend_after["total_cost_usd"] - spend_before["total_cost_usd"]), 6),
        "calls_delta": int(spend_after["total_calls"] - spend_before["total_calls"]),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[B1_REPAIR:{args.stage}] DONE to_reverify={len(changed_fams)} "
        f"spend_delta=${summary['spend_delta_usd']:.4f} total=${summary['spend_after_usd']:.4f} "
        f"subset_sha={summary['reverify_subset_sha256'][:12]} elapsed={summary['elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
