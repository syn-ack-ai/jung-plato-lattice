"""Phase A Loss-Gain Isolation — Stage 3 Continuation-Selection Decision Test (Gated: Run ONLY After Tier 1 Review & Manifest Hash Commit).

Verifies exact SHA-256 hashes of all Stage 3 item files against `stage3_selection_manifest_and_hashes.json`
BEFORE scoring any arm!

Evaluates 4-way forced-choice continuation accuracy (summed log-prob of each ~32-token candidate given the
128-token context, FP32) across ALL 3 foil levels per item:
  - `same_text`    (passage-level: 3 foils drawn strictly from later in the same story/article/book)
  - `same_domain`  (topic-level: 3 foils from a different story in the same geography/craft domain / same outlet / other held_myth book)
  - `other_domain` (domain-level: 3 foils from a different domain/outlet/canon)

Evaluated sets (reported pooled AND split by book / author model!):
  1. `held_myth_1000` (pooled + `odyssey` + `phantastes`)
  2. `set_5a_postcutoff_2026_11_18_to_28` (550 post-2026-11-18 natural prose items — strictly after ALL 8/8 models!)
  3. `set_5a_bbc_2025_06_most_recent` (500 BBC June 2025 items)
  4. `set_5b_brand_new_stories_500` (pooled + `google/gemini-flash` + `anthropic/claude-fable-5-2`)

Arms scored (all 5 seeds 101..105 using saved unmerged adapters from Stages 1 & 2, zero retraining):
  - `base`, `pure_jpl_all4_mega_4d` (true), `pure_shuf_all4_mega_4d` (global shuffle),
    `plain_ce_all4_wt2_matched`, `plain_ce_all4_norm054_matched`,
    PLUS every Stage 2 Tier 1 arm with `R_obs >= 0.8` on primary `held_myth`!
Reports accuracy + 5-seed paired t-CI AND 10k item-level paired bootstrap 95% CI vs. `base` and vs. `shuf`.
"""
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
STAGE3_DIR = CACHE / "stage3_selection"
OUT_DIR = ROOT / "results_phase_a_isolation"
ADAPTER_DIR = OUT_DIR / "adapters"
EXP258_DIR = ROOT.parent / "exp258_code_lattice"
EXP257_DIR = ROOT.parent / "exp257_rigorous"
for p in (str(ROOT), str(EXP258_DIR), str(EXP257_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_rigorous as ev  # noqa: E402
import run_phase_a_isolation_stage1_cuda as s1  # noqa: E402

SEEDS = s1.SEEDS
FOIL_LEVELS = ("foils_same_text", "foils_same_domain", "foils_other_domain")


def item_boot_acc(a_hits_seeds, b_hits_seeds, n_boot=10000, seed=30303):
    """Paired 10k item-level bootstrap 95% CI for accuracy difference (A - B)."""
    A = np.asarray(a_hits_seeds, dtype=np.float64)
    B = np.asarray(b_hits_seeds, dtype=np.float64)
    d = (A - B).mean(axis=0) if A.ndim == 2 else (A - B)
    N = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N, size=(n_boot, N))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float(np.mean(boots <= 0.0)), float(np.mean(boots >= 0.0))))
    return {
        "n_items": int(N),
        "obs_diff": round(float(d.mean()), 5),
        "boot_ci95": [round(float(lo), 5), round(float(hi), 5)],
        "boot_p": round(max(p, 1.0 / n_boot), 5),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


@torch.no_grad()
def score_selection_set_fp32(model, items, pad_id, dev, batch_size=16):
    """Score all 10 candidate continuations per item (1 true + 3 same_text + 3 same_domain + 3 other_domain)
       using exact FP32 summed log-prob given context_ids!
       Optimization: compute context KV-cache ONCE per item batch OR run compact batched sequences
       (10 * 160 tokens per item -> ~1600 tokens/item, batch_size=16 -> ~20s per 500 items on RTX 4090!)."""
    model.eval()
    n_items = len(items)
    # Build flat list of (item_idx, slot_idx, full_ids, ctx_len) where slot 0=true, 1..3=same_text, 4..6=same_domain, 7..9=other_domain
    jobs = []
    for ii, it in enumerate(items):
        ctx = it["context_ids"]
        c_len = len(ctx)
        jobs.append((ii, 0, ctx + it["true_cont_ids"], c_len))
        slot = 1
        for lvl in FOIL_LEVELS:
            for f in it[lvl]:
                jobs.append((ii, slot, ctx + f["ids"], c_len))
                slot += 1

    scores = np.zeros((n_items, 10), dtype=np.float64)
    for s0 in range(0, len(jobs), batch_size):
        ch = jobs[s0 : s0 + batch_size]
        ml = max(len(x[2]) for x in ch)
        inp = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((len(ch), ml), dtype=torch.long, device=dev)
        for bi, (_, _, seq, _) in enumerate(ch):
            inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
            attn[bi, : len(seq)] = 1
        logits = model(input_ids=inp, attention_mask=attn, use_cache=False).logits
        for bi, (ii, slot, seq, c_len) in enumerate(ch):
            # Sum log p(seq[t] | seq[:t]) for t in [c_len .. len(seq)-1] -> logits at [c_len-1 .. len(seq)-2]
            lg = logits[bi, c_len - 1 : len(seq) - 1].float()
            tgt = inp[bi, c_len : len(seq)]
            lp = -F.cross_entropy(lg, tgt, reduction="sum").item()
            scores[ii, slot] = lp
        del logits, inp, attn
    torch.cuda.empty_cache()

    # Forced-choice accuracy per foil level (true score > max of 3 foils; ties split 1/k)
    res = {}
    for li, lvl in enumerate(FOIL_LEVELS):
        sl_lo = 1 + 3 * li
        sl_hi = sl_lo + 3
        s_true = scores[:, 0:1]
        s_foils = scores[:, sl_lo:sl_hi]
        strictly_better = (s_foils > s_true + 1e-12).sum(axis=1)
        tied = (np.abs(s_foils - s_true) <= 1e-12).sum(axis=1) + 1
        hits = np.where(strictly_better == 0, 1.0 / tied, 0.0)
        res[lvl] = {"acc": round(float(hits.mean()), 5), "hits": [round(float(x), 4) for x in hits]}
    return res


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--base-only-check",
        action="store_true",
        help="Evaluate ONLY unmodified base Qwen/Qwen3-0.6B per foil level BEFORE any trained arm is scored; flag >90 pct or <30 pct as uninformative and write into manifest.",
    )
    args = ap.parse_args()

    t0 = time.time()
    man_p = STAGE3_DIR / "stage3_selection_manifest_and_hashes.json"
    assert man_p.exists(), f"Missing committed Stage 3 manifest {man_p}!"
    manifest = json.loads(man_p.read_text())

    # Verify exact SHA-256 of every Stage 3 file BEFORE scoring!
    loaded_sets = {}
    for sk, sv in manifest["sets"].items():
        fp = STAGE3_DIR / sv["local_file"]
        assert fp.exists(), f"Missing Stage 3 file {fp}!"
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual_sha == sv["sha256"], f"SHA-256 MISMATCH for {sk}: {actual_sha} != {sv['sha256']}"
        loaded_sets[sk] = [json.loads(l) for l in open(fp) if l.strip()]
        print(f"[STAGE3:VERIFY] {sk:34s} n={len(loaded_sets[sk]):4d} sha256={actual_sha[:16]} VERIFIED OK!", flush=True)

    # Define subsets for split reporting (pooled + book splits + author_model splits!)
    sub_views = {}
    for sk, items in loaded_sets.items():
        sub_views[sk] = (sk, list(range(len(items))))
        if sk == "held_myth_1000":
            sub_views["held_myth_odyssey"] = (sk, [i for i, r in enumerate(items) if r.get("book") == "odyssey"])
            sub_views["held_myth_phantastes"] = (sk, [i for i, r in enumerate(items) if r.get("book") == "phantastes"])
        elif sk == "set_5b_brand_new_stories_500":
            sub_views["brand_new_stories_google_gemini_flash"] = (sk, [i for i, r in enumerate(items) if r.get("author_vendor") == "google"])
            sub_views["brand_new_stories_anthropic_claude"] = (sk, [i for i, r in enumerate(items) if r.get("author_vendor") == "anthropic"])

    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(s1.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(s1.MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    if args.base_only_check:
        base_raw = {sk: score_selection_set_fp32(model, items, pad_id, dev) for sk, items in loaded_sets.items()}
        base_info = {}
        for vname, (sk, idxs) in sub_views.items():
            idx_arr = np.asarray(idxs, dtype=np.int64)
            v_info = {"source_set": sk, "n_items": len(idxs), "levels": {}}
            for lvl in FOIL_LEVELS:
                acc = float(np.asarray(base_raw[sk][lvl]["hits"], dtype=np.float64)[idx_arr].mean())
                if acc > 0.90:
                    flag = "UNINFORMATIVE_CEILING_GT_90PCT"
                    informative = False
                elif acc < 0.30:
                    flag = "UNINFORMATIVE_FLOOR_LT_30PCT"
                    informative = False
                else:
                    flag = "INFORMATIVE_30_TO_90PCT"
                    informative = True
                v_info["levels"][lvl] = {"base_acc": round(acc, 5), "informative": informative, "flag": flag}
            base_info[vname] = v_info
            print(
                f"[STAGE3:BASE_CHECK {vname:38s}] "
                + " | ".join(f"{l[6:]}={v_info['levels'][l]['base_acc']:.4f}({'OK' if v_info['levels'][l]['informative'] else 'UNINFO'})" for l in FOIL_LEVELS),
                flush=True,
            )
        out_b = STAGE3_DIR / "stage3_base_only_informativeness_check.json"
        out_b.write_text(json.dumps({"model": s1.MODEL_ID, "evaluated_before_any_trained_arm": True, "by_view": base_info, "elapsed_sec": round(time.time() - t0, 1)}, indent=2))
        manifest["base_model_accuracy_and_informativeness"] = {"model": s1.MODEL_ID, "evaluated_before_any_trained_arm": True, "by_view": base_info}
        man_p.write_text(json.dumps(manifest, indent=2))
        print(f"[STAGE3:BASE_CHECK] DONE in {time.time()-t0:.1f}s! Updated {man_p} & saved {out_b}", flush=True)
        return

    # Select Tier 1 arms with R_obs >= 0.8 on primary `held_myth` automatically from Stage 2 Tier 1 report!
    t1_p = OUT_DIR / "phase_a_isolation_stage2_tier1_report.json"
    assert t1_p.exists(), f"Missing Stage 2 Tier 1 report {t1_p} — run & review Tier 1 first!"
    t1_rep = json.loads(t1_p.read_text())
    r_ge_08_arms = []
    for aname in t1_rep["tier1_arms"]:
        r_obs = t1_rep["table_by_set"]["held_myth"][aname]["recovery_ratio_cv2"]["R_obs"]
        if r_obs is not None and r_obs >= 0.8:
            r_ge_08_arms.append(aname)
    arms_to_score = [
        "pure_jpl_all4_mega_4d",
        "pure_shuf_all4_mega_4d",
        "plain_ce_all4_wt2_matched",
        "plain_ce_all4_norm054_matched",
    ] + r_ge_08_arms
    print(f"[STAGE3] Arms selected (base + core + Tier1 R>=0.8={r_ge_08_arms}): {arms_to_score}", flush=True)

    s1_sha = s1.stage1_module_sha256()
    print(f"[STAGE3:IMPORT] Loaded Stage 1 module sha256={s1_sha}", flush=True)
    first_sk = next(iter(loaded_sets))
    guard_seqs = [it["prefix_ids"] + it["true_ids"] for it in loaded_sets[first_sk][:2]]
    guard_tuple = s1.capture_unwrapped_guard_logits(model, guard_seqs, pad_id, dev)
    wrappers = s1.attach_lora_wrappers(model, rank=16)
    toggle_guard_res = None

    try:
        # 1. Base model
        for _, _, _, _, w in wrappers:
            w.enabled = False
        base_raw = {sk: score_selection_set_fp32(model, items, pad_id, dev) for sk, items in loaded_sets.items()}
        for sk in loaded_sets:
            print(f"[STAGE3:BASE {sk:30s}] " + " | ".join(f"{l}={base_raw[sk][l]['acc']:.4f}" for l in FOIL_LEVELS), flush=True)

        # 2. All selected arms x 5 seeds
        arm_raw = {a: {sk: [] for sk in loaded_sets} for a in arms_to_score}
        for sd in SEEDS:
            for a in arms_to_score:
                st = torch.load(ADAPTER_DIR / f"{a}_s{sd}.pt", map_location="cpu", weights_only=True)
                b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                if toggle_guard_res is None:
                    toggle_guard_res = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"S3:{a}_s{sd}")
                for sk, items in loaded_sets.items():
                    r = score_selection_set_fp32(model, items, pad_id, dev)
                    arm_raw[a][sk].append(r)
                print(
                    f"[STAGE3:{a:28s} s={sd}] myth_st={arm_raw[a]['held_myth_1000'][-1]['foils_same_text']['acc']:.4f} "
                    f"pc26_st={arm_raw[a]['set_5a_postcutoff_2026_11_18_to_28'][-1]['foils_same_text']['acc']:.4f} "
                    f"bn_st={arm_raw[a]['set_5b_brand_new_stories_500'][-1]['foils_same_text']['acc']:.4f}",
                    flush=True,
                )
                del st
    finally:
        s1.detach_lora_wrappers(wrappers)
        del wrappers; gc.collect(); torch.cuda.empty_cache()

    # 3. Aggregate accuracy + dual-CI contrasts vs base & vs shuf across ALL views (incl. author_model split!)
    results_by_view = {}
    for vname, (sk, idxs) in sub_views.items():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        v_out = {"source_set": sk, "n_items": len(idxs), "base": {}, "by_arm": {}}
        for lvl in FOIL_LEVELS:
            b_hits = np.asarray(base_raw[sk][lvl]["hits"], dtype=np.float64)[idx_arr]
            v_out["base"][lvl] = round(float(b_hits.mean()), 5)
            sh_hits = [np.asarray(arm_raw["pure_shuf_all4_mega_4d"][sk][si][lvl]["hits"], dtype=np.float64)[idx_arr] for si in range(len(SEEDS))]
            for a in arms_to_score:
                a_hits = [np.asarray(arm_raw[a][sk][si][lvl]["hits"], dtype=np.float64)[idx_arr] for si in range(len(SEEDS))]
                a_accs = [float(h.mean()) for h in a_hits]
                sh_accs = [float(h.mean()) for h in sh_hits]
                v_out["by_arm"].setdefault(a, {})[lvl] = {
                    "acc": s1.sample_stats(a_accs),
                    "vs_base": {
                        "seed_ci": s1.sample_stats([x - float(b_hits.mean()) for x in a_accs]),
                        "item_ci": item_boot_acc(a_hits, b_hits),
                    },
                    "vs_shuf": {
                        "seed_ci": s1.sample_stats([x - y for x, y in zip(a_accs, sh_accs)]),
                        "item_ci": item_boot_acc(a_hits, sh_hits),
                    },
                }
        results_by_view[vname] = v_out

    report = {
        "stage": "phase_a_isolation_stage3_continuation_selection",
        "stage1_module_sha256": s1_sha,
        "toggle_guard": toggle_guard_res,
        "evaluator_sha256": ev.evaluator_sha256(),
        "verified_manifest_hashes": {sk: sv["sha256"] for sk, sv in manifest["sets"].items()},
        "arms_scored": arms_to_score,
        "tier1_arms_clearing_R_ge_0.8": r_ge_08_arms,
        "results_by_view": results_by_view,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT_DIR / "phase_a_isolation_stage3_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[STAGE 3] ALL DONE in {time.time()-t0:.1f}s! Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
