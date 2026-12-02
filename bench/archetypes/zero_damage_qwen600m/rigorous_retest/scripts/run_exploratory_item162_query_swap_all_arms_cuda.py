#!/usr/bin/env python3
"""Exploratory Item 162 Query-Swap Across All Saved Arms + StoryAnalogy Query-Swap
(Referee Notes 2026-12-01 18:50 PT Points 1b/1c & 19:10 PT Points 2 & 4 — INFERENCE ONLY, NO TRAINING).

Supports BOTH `--student-kind qwen06b` (fp32, dreamer) AND `--student-kind e4b` (bf16, partb1).
- ARN 596 test items: uses the exact fixed different-proverb derangement from Item 162c
  (`seed=1622026`, `SHA-256: 0e103d8eaef8...`, 596/596 verified different proverb & query).
- StoryAnalogy 360 items: uses a fixed deterministic query-swap derangement (`seed=1622027`,
  360/360 verified distinct source queries) and scores `untouched`, `gold`, `teacher_zero`,
  `teacher_fewshot`, and `shuffled` (both right-query and wrong-query, both orders).
- Point 4 Headline Rule: leads every trained arm with `right - wrong` on `far_vs_near` and
  `far_vs_far`; labels `near_vs_far` and `near_vs_near` as
  `"solvable from the candidates alone (includes candidates-only cue)"`, and order-averaged
  totals as `"includes candidates-only cue"`.
- Zero ARN/StoryAnalogy text stored in JSON/git; every adapter toggle-guarded (`0.00e+00`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB
import run_exploratory_item102_teacher_dose_grid_cuda as I102
import run_exploratory_item142_s4_e4b_base_cuda as S4
import run_exploratory_item142_stage0_arn_all4_cuda as S0
import run_exploratory_item142_stageBC_cuda as SBC
import run_exploratory_item156_working_out_relay_cuda as I156
import run_exploratory_item159_fewshot_base_models_cuda as I159
import run_exploratory_item162_copy_base_teacher_answers_cuda as I162
import run_exploratory_item162c_gold_shortcut_and_armf_b7_qwen06b_cuda as I162C

PARTITIONS = I162.PARTITIONS
NEAR_PARTITIONS = ("near_vs_far", "near_vs_near")
ARN_SWAP_SEED = I162C.ANCHOR_SWAP_SEED  # 1622026 -> 0e103d8eaef8...
EXPECTED_ARN_SWAP_SHA = "0e103d8eaef80ae86599ea2e11c4ef65c59833eeaf4a76ec33da448f862bb889"
SA_SWAP_SEED = 1622027

DEFAULT_QWEN06B_ARMS = (
    "teacher_zero",
    "shuffled",
    "teacher_zero_hard",
    "shuffled_hard",
    "teacher_fewshot_hard",
    "shuffled_fewshot_hard",
    "shuffled_fewshot",
    "teacher_fewshot_plus_T1bw25_B7",
    "teacher_fewshot_plus_T1bw25_shuf_B7",
    "armf_plus_T1bw25",
    "armf_plus_T1bw25_shuf",
)
DEFAULT_E4B_ARMS = (
    "gold",
    "teacher_zero",
    "teacher_fewshot",
    "shuffled",
    "shuffled_fewshot",
    "teacher_zero_hard",
    "shuffled_hard",
    "teacher_fewshot_hard",
    "shuffled_fewshot_hard",
)
SA_SWAP_ARMS = ("untouched", "gold", "teacher_zero", "teacher_fewshot", "shuffled")


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _det_seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16)


def build_sa_query_derangement(queries: list[str], seed: int = SA_SWAP_SEED) -> np.ndarray:
    """Deterministic derangement over StoryAnalogy queries (guaranteed different query string for 360/360)."""
    n = len(queries)
    q_norm = [q.strip().lower() for q in queries]
    rng = np.random.default_rng(seed)
    for _attempt in range(500):
        perm = rng.permutation(n).astype(np.int32)
        bad = [i for i in range(n) if perm[i] == i or q_norm[int(perm[i])] == q_norm[i]]
        for bi in bad:
            cands = [
                j for j in range(n)
                if j != bi
                and perm[j] != bi
                and q_norm[int(perm[j])] != q_norm[bi]
                and perm[bi] != j
                and q_norm[int(perm[bi])] != q_norm[j]
            ]
            if not cands:
                break
            sj = int(cands[int(rng.integers(0, len(cands)))])
            perm[bi], perm[sj] = perm[sj], perm[bi]
        if all(perm[i] != i and q_norm[int(perm[i])] != q_norm[i] for i in range(n)):
            return perm
    raise RuntimeError("Failed to construct StoryAnalogy query derangement")


def _metrics_from_diffs(diff_ab: np.ndarray, diff_ba: np.ndarray) -> dict[str, np.ndarray]:
    ab = np.asarray(diff_ab, dtype=np.float64)
    ba = np.asarray(diff_ba, dtype=np.float64)
    if ab.ndim == 1:
        ab = ab[None, :]
        ba = ba[None, :]
    oa_hit = (0.5 * (ab - ba) > 0.0).astype(np.float64)
    pp_hit = 0.5 * ((ab > 0.0).astype(np.float64) + (ba < 0.0).astype(np.float64))
    pA = 0.5 * ((ab > 0.0).astype(np.float64) + (ba > 0.0).astype(np.float64))
    cd = ((ab > 0.0) != (ba > 0.0)).astype(np.float64)
    return {"oa_hit": oa_hit, "pp_hit": pp_hit, "pA": pA, "cd": cd}


def summarize_right_vs_wrong_arn(
    norm_ab: np.ndarray,
    norm_ba: np.ndarray,
    swap_ab: np.ndarray,
    swap_ba: np.ndarray,
    test_cats: np.ndarray,
    arm_name: str,
    is_trained: bool = True,
) -> dict:
    rm = _metrics_from_diffs(norm_ab, norm_ba)
    wm = _metrics_from_diffs(swap_ab, swap_ba)
    r_oa = rm["oa_hit"].mean(axis=0)
    w_oa = wm["oa_hit"].mean(axis=0)
    r_pp = rm["pp_hit"].mean(axis=0)
    w_pp = wm["pp_hit"].mean(axis=0)

    by_part = {}
    for part in ("total",) + PARTITIONS:
        mask = np.ones(len(test_cats), dtype=bool) if part == "total" else (test_cats == part)
        rec = {
            "n": int(mask.sum()),
            "right_query_order_avg": round(float(r_oa[mask].mean()), 5),
            "wrong_query_order_avg": round(float(w_oa[mask].mean()), 5),
            "wrong_query_order_avg_ci95": I162C._boot_mean_ci95(w_oa[mask], _det_seed(f"162sw|{arm_name}|{part}|woa")),
            "right_minus_wrong_order_avg": S0._paired_boot_diff_ci(
                r_oa[mask], w_oa[mask], _det_seed(f"162sw|{arm_name}|{part}|rmw_oa")
            ),
            "right_query_per_prompt": round(float(r_pp[mask].mean()), 5),
            "wrong_query_per_prompt": round(float(w_pp[mask].mean()), 5),
            "right_minus_wrong_per_prompt": S0._paired_boot_diff_ci(
                r_pp[mask], w_pp[mask], _det_seed(f"162sw|{arm_name}|{part}|rmw_pp")
            ),
            "right_query_pA": round(float(rm["pA"][:, mask].mean()), 5),
            "right_query_cd": round(float(rm["cd"][:, mask].mean()), 5),
            "wrong_query_pA": round(float(wm["pA"][:, mask].mean()), 5),
            "wrong_query_cd": round(float(wm["cd"][:, mask].mean()), 5),
        }
        if is_trained and part in NEAR_PARTITIONS:
            rec["partition_label"] = "solvable from the candidates alone (includes candidates-only cue)"
        elif is_trained and part == "total":
            rec["partition_label"] = "includes candidates-only cue"
        by_part[part] = rec

    return {
        "headline_right_minus_wrong_far_vs_near": by_part["far_vs_near"]["right_minus_wrong_order_avg"],
        "headline_right_minus_wrong_far_vs_far": by_part["far_vs_far"]["right_minus_wrong_order_avg"],
        "by_partition": by_part,
    }


def summarize_right_vs_wrong_sa(
    norm_ab: np.ndarray,
    norm_ba: np.ndarray,
    swap_ab: np.ndarray,
    swap_ba: np.ndarray,
    arm_name: str,
) -> dict:
    rm = _metrics_from_diffs(norm_ab, norm_ba)
    wm = _metrics_from_diffs(swap_ab, swap_ba)
    r_oa = rm["oa_hit"].mean(axis=0)
    w_oa = wm["oa_hit"].mean(axis=0)
    r_pp = rm["pp_hit"].mean(axis=0)
    w_pp = wm["pp_hit"].mean(axis=0)
    return {
        "n": int(len(r_oa)),
        "right_query_order_avg": round(float(r_oa.mean()), 5),
        "right_query_order_avg_ci95": I162C._boot_mean_ci95(r_oa, _det_seed(f"162sa|{arm_name}|roa")),
        "wrong_query_order_avg": round(float(w_oa.mean()), 5),
        "wrong_query_order_avg_ci95": I162C._boot_mean_ci95(w_oa, _det_seed(f"162sa|{arm_name}|woa")),
        "right_minus_wrong_order_avg": S0._paired_boot_diff_ci(
            r_oa, w_oa, _det_seed(f"162sa|{arm_name}|rmw_oa")
        ),
        "right_query_per_prompt": round(float(r_pp.mean()), 5),
        "wrong_query_per_prompt": round(float(w_pp.mean()), 5),
        "right_minus_wrong_per_prompt": S0._paired_boot_diff_ci(
            r_pp, w_pp, _det_seed(f"162sa|{arm_name}|rmw_pp")
        ),
        "right_query_pA": round(float(rm["pA"].mean()), 5),
        "right_query_cd": round(float(rm["cd"].mean()), 5),
        "wrong_query_pA": round(float(wm["pA"].mean()), 5),
        "wrong_query_cd": round(float(wm["cd"].mean()), 5),
    }


def _self_test_cpu() -> None:
    qs = [f"unique query story {i}" for i in range(60)]
    perm = build_sa_query_derangement(qs, seed=SA_SWAP_SEED)
    assert len(perm) == 60
    assert all(int(perm[i]) != i and qs[int(perm[i])] != qs[i] for i in range(60))
    rng = np.random.default_rng(42)
    cats = np.array(["far_vs_far"] * 20 + ["far_vs_near"] * 20 + ["near_vs_far"] * 20 + ["near_vs_near"] * 20)
    nab = rng.normal(1.0, 0.3, size=(3, 80))
    nba = -rng.normal(1.0, 0.3, size=(3, 80))
    sab = rng.normal(0.0, 1.0, size=(3, 80))
    sba = -rng.normal(0.0, 1.0, size=(3, 80))
    res = summarize_right_vs_wrong_arn(nab, nba, sab, sba, cats, "syn_arm", is_trained=True)
    assert res["headline_right_minus_wrong_far_vs_near"]["sig_gt_0"] is True
    assert "solvable from the candidates alone" in res["by_partition"]["near_vs_far"]["partition_label"]
    sa_res = summarize_right_vs_wrong_sa(nab[:, :40], nba[:, :40], sab[:, :40], sba[:, :40], "syn_arm")
    assert sa_res["right_minus_wrong_order_avg"]["sig_gt_0"] is True
    print("ITEM162_QUERY_SWAP_ALL_ARMS_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 162 Inference-Only Query Swap (All Saved Arms + StoryAnalogy)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--student-kind", choices=["qwen06b", "e4b"], default="qwen06b")
    ap.add_argument("--arn-csv", type=Path, default=None)
    ap.add_argument("--storyanalogy-json", type=Path, default=None)
    ap.add_argument("--eval-donors-npz", type=Path, default=None)
    ap.add_argument("--adapters-dir", type=Path, default=None)
    ap.add_argument("--extra-adapters-dir", type=Path, default=None)
    ap.add_argument("--npz-162", type=Path, default=None)
    ap.add_argument("--npz-162c", type=Path, default=None)
    ap.add_argument("--arms", type=str, default=None, help="Comma-separated list of arms to score")
    ap.add_argument("--sa-arms", type=str, default=",".join(SA_SWAP_ARMS))
    ap.add_argument("--out-npz", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        _self_test_cpu()
        return

    t0 = time.time()
    dev = torch.device("cuda")
    use_bf16 = args.student_kind == "e4b"
    seeds = (101, 102, 103) if use_bf16 else (101, 102, 103, 104, 105)
    model_id = S4.E4B_HF_ID if use_bf16 else "Qwen/Qwen3-0.6B-Base"

    assert args.arn_csv and args.arn_csv.exists()
    assert args.storyanalogy_json and args.storyanalogy_json.exists()
    assert args.adapters_dir and args.adapters_dir.exists()
    assert args.npz_162 and args.npz_162.exists()

    rows = I162._load_arn_rows_with_proverb(args.arn_csv)
    fit_idx, test_idx, split_meta = I156.build_strict_3story_disjoint_arn_split(rows)
    test_cats = np.array([rows[int(i)]["category"] for i in test_idx])

    d162 = np.load(args.npz_162, allow_pickle=True)
    assert np.array_equal(test_idx, d162["test_idx"]), "test_idx mismatch vs --npz-162"
    d162c = np.load(args.npz_162c, allow_pickle=True) if (args.npz_162c and args.npz_162c.exists()) else None

    # Exact Item 162c ARN derangement
    test_provs = [rows[int(i)]["proverb"] for i in test_idx.tolist()]
    test_qs = [rows[int(i)]["query"] for i in test_idx.tolist()]
    arn_perm = I162C.build_diff_proverb_derangement(test_provs, test_qs, seed=ARN_SWAP_SEED)
    arn_perm_sha = hashlib.sha256(arn_perm.tobytes()).hexdigest()
    assert arn_perm_sha == EXPECTED_ARN_SWAP_SHA, f"ARN swap perm SHA mismatch: {arn_perm_sha}"

    # StoryAnalogy query derangement
    sa_items = I159._load_storyanalogy_items(args.storyanalogy_json)
    sa_qs = [r["query"] for r in sa_items]
    sa_perm = build_sa_query_derangement(sa_qs, seed=SA_SWAP_SEED)
    sa_perm_sha = hashlib.sha256(sa_perm.tobytes()).hexdigest()

    nl_pref = not use_bf16
    pref_str = "\n" if nl_pref else ""
    if use_bf16:
        model, tok, _rev = PB._load_model_bf16(model_id, hf_token=None)
        dev = next(model.parameters()).device
        pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else int(tok.eos_token_id)
        tok_A = tok.encode("Answer: Option A", add_special_tokens=False)[-1]
        tok_B = tok.encode("Answer: Option B", add_special_tokens=False)[-1]
        layers, _ = PB._find_decoder_layers_and_embed(model)
    else:
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        pad_id = int(tok.pad_token_id)
        tok_A = tok.encode(" A", add_special_tokens=False)[-1]
        tok_B = tok.encode(" B", add_special_tokens=False)[-1]
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32, trust_remote_code=True).to(dev)
        layers = list(model.model.layers)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    def _mk_s_pair(r: dict, anchor_override: str | None = None):
        anc = anchor_override if anchor_override is not None else r["query"]
        p_ab = pref_str + SBC.R2_PROMPT_TEMPLATE.format(anchor=anc, cand_a=r["analogy"], cand_b=r["distractor"])
        p_ba = pref_str + SBC.R2_PROMPT_TEMPLATE.format(anchor=anc, cand_a=r["distractor"], cand_b=r["analogy"])
        return (SBC._encode_native(tok, p_ab), SBC._encode_native(tok, p_ba))

    arn_swap_pairs = [_mk_s_pair(rows[int(test_idx[k])], anchor_override=test_qs[int(arn_perm[k])]) for k in range(len(test_idx))]
    sa_swap_pairs = [_mk_s_pair(sa_items[k], anchor_override=sa_qs[int(sa_perm[k])]) for k in range(len(sa_items))]

    # Guard setup
    if use_bf16:
        g_seqs = [arn_swap_pairs[i][0][:128] for i in range(4)]
        ref_guard = []
        with torch.no_grad():
            for gs in g_seqs:
                inp = torch.tensor([gs], dtype=torch.long, device=dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
                ref_guard.append(F.log_softmax(lg, dim=-1).detach())
                del inp
    else:
        s1 = I102.s1
        dt = dict(np.load(args.eval_donors_npz, allow_pickle=True))
        wm_f, wm_o = dt["wm_ev_ids_flat"], dt["wm_ev_ids_off"]
        wm_seqs = [wm_f[int(wm_o[i]) : int(wm_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(min(32, len(wm_o) - 1))]
        guard_tuple = s1.capture_unwrapped_guard_logits(model, wm_seqs, pad_id, dev)

    def _with_adapter(state: dict, label: str, fn):
        if use_bf16:
            wrappers, _ = S4._attach_e4b_lora(layers, rank=16)
            try:
                for name, _, _, w in wrappers:
                    w.lora_A.data.copy_(state[name]["lora_A"].to(dev, dtype=w.lora_A.dtype))
                    w.lora_B.data.copy_(state[name]["lora_B"].to(dev, dtype=w.lora_B.dtype))
                    w.scale = float(state[name]["scale"])
                tg = S4._toggle_guard_bf16(model, wrappers, g_seqs, ref_guard, pad_id, dev, label)
                for _, _, _, w in wrappers:
                    w.active_scale = w.scale
                out = fn()
            finally:
                S4._detach_e4b_lora(wrappers)
            return out, tg
        else:
            wrappers = s1.attach_lora_wrappers(model, rank=16)
            try:
                b_scales = s1.load_adapter_into_wrappers(wrappers, state, dev)
                tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=label)
                for wtag, _, _, _, w in wrappers:
                    w.scale = b_scales[wtag]
                    w.enabled = True
                out = fn()
            finally:
                s1.detach_lora_wrappers(wrappers)
            return out, tg

    def _find_adapter(arm: str, sd: int) -> Path | None:
        fname = f"162_{args.student_kind}_{arm}_s{sd}.pt"
        for d in (args.adapters_dir, args.extra_adapters_dir):
            if d is None:
                continue
            p = d / fname
            if p.exists():
                return p
            # Also handle 162c naming for armf_plus_T1bw25
            p2 = d / f"162c_{args.student_kind}_{arm}_s{sd}.pt"
            if p2.exists():
                return p2
        return None

    target_arms = (
        [x.strip() for x in args.arms.split(",") if x.strip()]
        if args.arms
        else list(DEFAULT_E4B_ARMS if use_bf16 else DEFAULT_QWEN06B_ARMS)
    )
    sa_arms_req = [x.strip() for x in args.sa_arms.split(",") if x.strip()]

    npz_pack: dict[str, np.ndarray] = {
        "seeds": np.array(seeds, dtype=np.int32),
        "test_idx": test_idx.astype(np.int32),
        "test_cats": test_cats,
        "arn_swap_perm": arn_perm,
        "sa_swap_perm": sa_perm,
    }
    arn_results = {}
    sa_results = {}
    toggle_guards = []

    # 1) Reuse already-scored untouched/gold/teacher_fewshot ARN swaps from 162c if present; otherwise score untouched now
    if d162c is not None and "anchor_swap__untouched_diff_ab" in d162c:
        for pre_arm in ("untouched", "gold", "teacher_fewshot"):
            if f"anchor_swap__{pre_arm}_diff_ab" in d162c and f"{pre_arm}__arn_diff_ab" in d162:
                nab, nba = d162[f"{pre_arm}__arn_diff_ab"], d162[f"{pre_arm}__arn_diff_ba"]
                sab, sba = d162c[f"anchor_swap__{pre_arm}_diff_ab"], d162c[f"anchor_swap__{pre_arm}_diff_ba"]
                arn_results[pre_arm] = summarize_right_vs_wrong_arn(
                    nab, nba, sab, sba, test_cats, pre_arm, is_trained=(pre_arm != "untouched")
                )
                arn_results[pre_arm]["source"] = "reused_from_item162c_npz"
                npz_pack[f"arn_swap__{pre_arm}_diff_ab"] = sab.astype(np.float32)
                npz_pack[f"arn_swap__{pre_arm}_diff_ba"] = sba.astype(np.float32)
    else:
        sc_u = I162._score_pairs_exact_b1_with_orders(model, arn_swap_pairs, tok_A, tok_B, dev, use_bf16=use_bf16)
        arn_results["untouched"] = summarize_right_vs_wrong_arn(
            d162["untouched__arn_diff_ab"], d162["untouched__arn_diff_ba"],
            sc_u["diff_ab"], sc_u["diff_ba"], test_cats, "untouched", is_trained=False,
        )
        npz_pack["arn_swap__untouched_diff_ab"] = sc_u["diff_ab"].astype(np.float32)
        npz_pack["arn_swap__untouched_diff_ba"] = sc_u["diff_ba"].astype(np.float32)

    # 2) StoryAnalogy untouched query-swap
    if "untouched" in sa_arms_req:
        print("[SWAP] Scoring StoryAnalogy query-swap: untouched...", flush=True)
        sc_sa_u = I162._score_pairs_exact_b1_with_orders(model, sa_swap_pairs, tok_A, tok_B, dev, use_bf16=use_bf16)
        sa_results["untouched"] = summarize_right_vs_wrong_sa(
            d162["untouched__sa_diff_ab"], d162["untouched__sa_diff_ba"],
            sc_sa_u["diff_ab"], sc_sa_u["diff_ba"], "untouched",
        )
        npz_pack["sa_swap__untouched_diff_ab"] = sc_sa_u["diff_ab"].astype(np.float32)
        npz_pack["sa_swap__untouched_diff_ba"] = sc_sa_u["diff_ba"].astype(np.float32)

    # 3) Score all requested arms on ARN swap and/or StoryAnalogy swap
    all_loop_arms = list(dict.fromkeys(target_arms + [a for a in sa_arms_req if a != "untouched"]))
    for arm in all_loop_arms:
        need_arn = arm in target_arms and arm not in arn_results
        need_sa = arm in sa_arms_req and arm not in sa_results
        if not (need_arn or need_sa):
            continue
        paths = [_find_adapter(arm, sd) for sd in seeds]
        if any(p is None for p in paths):
            print(f"[SWAP] SKIP {arm} (missing adapter files)", flush=True)
            continue

        # Locate normal-query diffs in d162 or d162c
        norm_src = d162 if f"{arm}__arn_diff_ab" in d162 else d162c
        if norm_src is None or f"{arm}__arn_diff_ab" not in norm_src:
            print(f"[SWAP] SKIP {arm} (missing normal diffs in NPZ)", flush=True)
            continue

        print(f"[SWAP] Scoring {arm} ({len(seeds)} seeds; arn={need_arn}, sa={need_sa})...", flush=True)
        arn_sabs, arn_sbas, sa_sabs, sa_sbas = [], [], [], []
        for sd, apath in zip(seeds, paths):
            ck = torch.load(apath, map_location="cpu", weights_only=False)
            st = ck["adapter_state"] if (isinstance(ck, dict) and "adapter_state" in ck) else ck
            def _do_eval():
                out = {}
                if need_arn:
                    out["arn"] = I162._score_pairs_exact_b1_with_orders(model, arn_swap_pairs, tok_A, tok_B, dev, use_bf16=use_bf16)
                if need_sa:
                    out["sa"] = I162._score_pairs_exact_b1_with_orders(model, sa_swap_pairs, tok_A, tok_B, dev, use_bf16=use_bf16)
                return out
            ev_s, tg = _with_adapter(st, f"162sw:{arm}_s{sd}", _do_eval)
            off_diff = float(tg.get("off_max_diff", tg.get("all_off_max_abs_diff", tg.get("all_off_max_abs_diff_vs_unwrapped_fp32", 0.0))))
            tg_pass = bool(tg.get("passed", off_diff <= 1e-6))
            toggle_guards.append({"arm": arm, "seed": sd, "off_max_diff": off_diff, "passed": tg_pass})
            assert tg_pass, f"Toggle guard failed on {arm} s{sd}: {tg}"
            if need_arn:
                arn_sabs.append(ev_s["arn"]["diff_ab"])
                arn_sbas.append(ev_s["arn"]["diff_ba"])
            if need_sa:
                sa_sabs.append(ev_s["sa"]["diff_ab"])
                sa_sbas.append(ev_s["sa"]["diff_ba"])

        if need_arn:
            sab_arr = np.stack(arn_sabs, axis=0)
            sba_arr = np.stack(arn_sbas, axis=0)
            arn_results[arm] = summarize_right_vs_wrong_arn(
                norm_src[f"{arm}__arn_diff_ab"], norm_src[f"{arm}__arn_diff_ba"],
                sab_arr, sba_arr, test_cats, arm, is_trained=True,
            )
            npz_pack[f"arn_swap__{arm}_diff_ab"] = sab_arr.astype(np.float32)
            npz_pack[f"arn_swap__{arm}_diff_ba"] = sba_arr.astype(np.float32)
            h_fvn = arn_results[arm]["headline_right_minus_wrong_far_vs_near"]
            h_fvf = arn_results[arm]["headline_right_minus_wrong_far_vs_far"]
            nvf_w = arn_results[arm]["by_partition"]["near_vs_far"]["wrong_query_order_avg"]
            print(
                f"  [ARN_SWAP:{arm}] HEADLINE rmw fvn={h_fvn['obs']:+.5f} {h_fvn['ci95']} | "
                f"fvf={h_fvf['obs']:+.5f} {h_fvf['ci95']} | wrong nvf={nvf_w:.4f}",
                flush=True,
            )

        if need_sa:
            sa_sab_arr = np.stack(sa_sabs, axis=0)
            sa_sba_arr = np.stack(sa_sbas, axis=0)
            sa_results[arm] = summarize_right_vs_wrong_sa(
                norm_src[f"{arm}__sa_diff_ab"], norm_src[f"{arm}__sa_diff_ba"],
                sa_sab_arr, sa_sba_arr, arm,
            )
            npz_pack[f"sa_swap__{arm}_diff_ab"] = sa_sab_arr.astype(np.float32)
            npz_pack[f"sa_swap__{arm}_diff_ba"] = sa_sba_arr.astype(np.float32)
            rmw = sa_results[arm]["right_minus_wrong_order_avg"]
            print(
                f"  [SA_SWAP:{arm}] right={sa_results[arm]['right_query_order_avg']:.5f} "
                f"wrong={sa_results[arm]['wrong_query_order_avg']:.5f} "
                f"rmw={rmw['obs']:+.5f} {rmw['ci95']}",
                flush=True,
            )

    out_npz_sha = None
    if args.out_npz is not None:
        args.out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out_npz, **npz_pack)
        out_npz_sha = _sha256_file(args.out_npz)

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "inference_only_no_training": True,
        "item": (
            f"Item 162 Query-Swap Across All Saved Arms + StoryAnalogy Query-Swap ({model_id}, "
            "Referee Notes 2026-12-01 18:50 PT Pt 1c & 19:10 PT Pts 2/4)"
        ),
        "model_hf_id": model_id,
        "precision": "bfloat16" if use_bf16 else "float32",
        "newline_prefix": nl_pref,
        "seeds": list(seeds),
        "zero_arn_or_storyanalogy_text_stored": True,
        "arn_swap_seed": ARN_SWAP_SEED,
        "arn_swap_perm_sha256": arn_perm_sha,
        "sa_swap_seed": SA_SWAP_SEED,
        "sa_swap_perm_sha256": sa_perm_sha,
        "sa_distinct_queries_verified": f"{len(sa_items)}/{len(sa_items)}",
        "toggle_guards_summary": {
            "n_checked": len(toggle_guards),
            "n_passed": sum(1 for g in toggle_guards if g["passed"]),
            "max_off_diff": max((g["off_max_diff"] for g in toggle_guards), default=0.0),
        },
        "arn_query_swap_all_arms": arn_results,
        "storyanalogy_query_swap": sa_results,
        "saved_npz_name": args.out_npz.name if args.out_npz else None,
        "saved_npz_sha256": out_npz_sha,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "elapsed_sec": round(time.time() - t0, 1),
    }

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(f"[SWAP] WROTE {args.out_json} sha256={_sha256_file(args.out_json)[:12]}", flush=True)
    print(f"[SWAP] ALL_DONE guards={rep['toggle_guards_summary']['n_passed']}/{rep['toggle_guards_summary']['n_checked']} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
