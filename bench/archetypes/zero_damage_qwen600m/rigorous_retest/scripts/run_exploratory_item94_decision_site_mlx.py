r"""Exploratory Item 94 — Locate the Decision Site Inside qwen38_27b and gemma4_31b (Mac MLX, Forward Passes Only).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Item 94a–94c; pre-registered BEFORE running;
Mac MLX forward passes only, one model loaded at a time, NO cross-model map, ARN stays strictly on the Mac,
ZERO training, ZERO ARN text stored, Item 84f/85 native-format BOS gate, Item 99 dynamic findings hygiene).

Protocol (Referee Note Item 94a–94c):
  - Models (loaded strictly one at a time on Mac MLX):
      1. `qwen38_27b` (`lmstudio-community/Qwen3.8-27B-MLX-8bit`, native: none)
      2. `gemma4_31b` (`mlx-community/gemma-4-31b-it-4bit`, native: bos id=2)
  - Prompts: ARN Condition 1 raw (`R2_PROMPT_TEMPLATE`), both option orders (`AB` & `BA`), exact same
    tokenization & A/B token resolution as Part B census and Item 66c (strict unpatched parity check).
  - Prompt grouping (Item 93c / 94b):
      * Split items by whether the model's unpatched preferred letter differs between the two option orders
        (`content_driven`: `(diff_AB > 0) != (diff_BA > 0)`) vs. stays the same (`position_driven`).
      * Item 94b runs on ALL content-driven items across all 4 ARN partitions (`near_vs_far`, `near_vs_near`,
        `far_vs_far`, `far_vs_near`); optionally also supports `--include-position-driven` (default: content-driven
        only per 94b to keep Mac runtime tight; position-driven counts reported from unpatched census).
  - Depths: `30 / 50 / 70 / 85%` (`qwen38_27b` 64L: `L19, L32, L44, L54`; `gemma4_31b` 60L: `L18, L30, L41, L50`,
    matching exact Part B `round(pct * (n_layers - 1))`).
  - Five causal sites (94a) — at each `(model, depth)`, replace Order `oi`'s hidden state with the SAME model's
    own hidden state from opposite option order `1 - oi` at:
      1. `ref_end`    — last token of the reference passage (`{anchor}`)
      2. `optA_end`   — last token of option A's passage (`{cand_a}`)
      3. `optB_end`   — last token of option B's passage (`{cand_b}`)
      4. `final_pos`  — final prompt position (`T - 1`)
      5. `all_four`   — all four positions replaced together
    (Note: because `{anchor}` precedes Option A & B and is identical in both orders in a causal model,
    `ref_end` is verified to have `max_abs_diff == 0.0` between orders across all prompts, and still
    explicitly checked on the self-patch guard & reported.)
  - Outcome (94b): flip rate of the preferred letter (A <-> B) on content-driven prompts, per partition
    (`near_vs_far`, `near_vs_near`, `far_vs_far`, `far_vs_near`, plus `all_4_partitions`), with counts
    (`n_items`, `n_prompts`) and 10,000-draw item-bootstrap 95% CIs.
  - Pre-stated reading (94c):
      * A site is labelled `"causal"` at a depth iff its flip rate is `>= 0.50` on content-driven `near_vs_far` prompts.
      * If no single site AND not `all_four` reaches `>= 0.50` at `70%` depth or earlier (`30%, 50%, 70%`) in a model,
        record verbatim: `"the decision is not carried at passage-end or answer positions in <model>"`
        and flag Item 74 arm A2 for the HARD STOP review with that note.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zlib

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(SCRIPT_DIR.parents[4].parent)))
E258_DIR = SYS_ROOT / "exp258_code_lattice"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"

for p in (str(SCRIPT_DIR), str(E258_DIR), str(E264_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import bos_gate_84f_native as bg85  # noqa: E402
import extract_and_align_code_lattice as cl  # noqa: E402
import extract_world_myth_5fam_mlx as wm5  # noqa: E402
import run_exploratory_arn_skill_census_mlx as cns  # noqa: E402
from run_exploratory_test_r1_rep_arn_cuda_mlx import load_arn_csv  # noqa: E402

PARTITIONS = ("near_vs_far", "near_vs_near", "far_vs_far", "far_vs_near")
DEPTH_PCTS = (30, 50, 70, 85)
DEPTH_KEYS = ("d30", "d50", "d70", "d85")
SITES_5 = ("ref_end", "optA_end", "optB_end", "final_pos", "all_four")
NON_IDENTITY_SITES_4 = ("optA_end", "optB_end", "final_pos", "all_four")

STACK_QUANT_78B = {
    "qwen38_27b": "MLX, 8-bit (lmstudio-community/Qwen3.8-27B-MLX-8bit)",
    "gemma4_31b": "MLX, 4-bit (mlx-community/gemma-4-31b-it-4bit)",
}


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _boot_mean_ci(vals: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    v = np.asarray(vals, dtype=np.float64)
    n = len(v)
    if n == 0:
        return {"n_items": 0, "mean": None, "ci95": [None, None]}
    obs = float(v.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bs = v[idx].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {
        "n_items": int(n),
        "n_prompts": int(2 * n),
        "mean": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
    }


def _build_prompt_and_spans(anchor: str, cand_a: str, cand_b: str):
    p0 = (
        "Read the reference passage and the two candidate passages below. "
        "Which candidate shares the same underlying structure or pattern as the reference passage, "
        "Option A or Option B?\n\nReference: "
    )
    p1 = "\n\nOption A: "
    p2 = "\n\nOption B: "
    p3 = "\n\nAnswer: Option"
    a_start = len(p0)
    a_end = a_start + len(anchor)
    ca_start = a_end + len(p1)
    ca_end = ca_start + len(cand_a)
    cb_start = ca_end + len(p2)
    cb_end = cb_start + len(cand_b)
    text = p0 + anchor + p1 + cand_a + p2 + cand_b + p3
    assert text == cns.R2_PROMPT_TEMPLATE.format(anchor=anchor, cand_a=cand_a, cand_b=cand_b)
    return text, (a_start, a_end), (ca_start, ca_end), (cb_start, cb_end)


def _locate_last_token_in_span(offsets: list, s_char: int, e_char: int, shift: int) -> int:
    hit = -1
    for i, (st, en) in enumerate(offsets):
        if en <= st:
            continue
        if en > s_char and st < e_char:
            hit = i + shift
    assert hit > 0, f"Could not locate valid tok_idx > 0 for span ({s_char}, {e_char})"
    return int(hit)


def _tokenize_with_four_sites(hf_tok, bos_id, native_begins_bos: bool, anchor: str, cand_a: str, cand_b: str):
    text, sp_ref, sp_a, sp_b = _build_prompt_and_spans(anchor, cand_a, cand_b)
    enc = hf_tok(text, add_special_tokens=True, return_offsets_mapping=True, truncation=False)
    ids = list(enc["input_ids"])
    offsets = list(enc["offset_mapping"])
    shift = 0
    if native_begins_bos and bos_id is not None:
        if len(ids) == 0 or int(ids[0]) != int(bos_id):
            ids = [int(bos_id)] + ids
            shift = 1
    p_ref = _locate_last_token_in_span(offsets, sp_ref[0], sp_ref[1], shift)
    p_a = _locate_last_token_in_span(offsets, sp_a[0], sp_a[1], shift)
    p_b = _locate_last_token_in_span(offsets, sp_b[0], sp_b[1], shift)
    p_fin = len(ids) - 1
    assert 0 < p_ref < p_a < p_b < p_fin, f"Non-monotonic site positions: {(p_ref, p_a, p_b, p_fin)}"
    return ids, (p_ref, p_a, p_b, p_fin)


def _resolve_ab_tokens(hf_tok) -> tuple:
    base_txt = "Answer: Option"
    b_ids = hf_tok(base_txt, add_special_tokens=False)["input_ids"]
    a_ids = hf_tok(base_txt + " A", add_special_tokens=False)["input_ids"]
    bb_ids = hf_tok(base_txt + " B", add_special_tokens=False)["input_ids"]
    assert len(a_ids) == len(b_ids) + 1 and a_ids[:-1] == b_ids, f"A token resolution mismatch: {a_ids} vs {b_ids}"
    assert len(bb_ids) == len(b_ids) + 1 and bb_ids[:-1] == b_ids, f"B token resolution mismatch: {bb_ids} vs {b_ids}"
    return int(a_ids[-1]), int(bb_ids[-1])


def _run_one_model(
    mname: str,
    triples: list,
    rung1_dir: Path,
    calibrate_only: bool = False,
    n_cal_items: int = 4,
    include_position_driven: bool = False,
    raw_dump_dir: Path = None,
) -> dict:
    import mlx.core as mx
    from mlx_lm import load as mlx_load

    t0 = time.time()
    mpath = wm5.MODEL_PATHS[mname]
    print(f"\n================ [ITEM94 LOAD: {mname}] ================", flush=True)
    model, tok = mlx_load(mpath)
    hf_tok = getattr(tok, "_tokenizer", tok)
    assert getattr(hf_tok, "is_fast", False), f"Fast tokenizer required for char offsets on {mname}"
    tok_A, tok_B = _resolve_ab_tokens(hf_tok)

    native_info = bg85.inspect_native_bos_format(tok)
    bos_id = native_info["tokenizer_bos_token_id"]
    native_bos = bool(native_info["native_format_begins_with_bos"])

    # Load unpatched census decisions for content-driven vs position-driven split + parity guard
    z_cen = np.load(rung1_dir / f"arn_census_rung1_states_{mname}.npz")
    unp_ab_all = z_cen["cond1__diff_ab_orders"].astype(np.float64)  # (1095, 2)
    cats_all = np.array([t["category"] for t in triples])
    assert unp_ab_all.shape == (len(triples), 2)

    content_mask_all = (unp_ab_all[:, 0] > 0.0) != (unp_ab_all[:, 1] > 0.0)
    sel_idxs = np.arange(len(triples), dtype=np.int32) if include_position_driven else np.where(content_mask_all)[0].astype(np.int32)
    if calibrate_only:
        sel_idxs = sel_idxs[:n_cal_items]

    # Tokenize selected items in both orders & enforce Item 84f/85 native-format BOS gate
    prompt_ids = []
    prompt_pos = []
    n_began_bos = 0
    for gi in sel_idxs.tolist():
        it = triples[gi]
        ids_ab, pos_ab = _tokenize_with_four_sites(hf_tok, bos_id, native_bos, it["query"], it["analogy"], it["distractor"])
        ids_ba, pos_ba = _tokenize_with_four_sites(hf_tok, bos_id, native_bos, it["query"], it["distractor"], it["analogy"])
        if bos_id is not None:
            if int(ids_ab[0]) == int(bos_id):
                n_began_bos += 1
            if int(ids_ba[0]) == int(bos_id):
                n_began_bos += 1
        prompt_ids.append((ids_ab, ids_ba))
        prompt_pos.append((pos_ab, pos_ba))

    bos_gate = bg85.enforce_native_bos_gate_84f(mname, tok, 2 * len(sel_idxs), n_began_bos)
    print(
        f"  [84f/85 BOS {mname}] native={bos_gate['native_bos_status']} | "
        f"bos_id={bos_gate['tokenizer_bos_token_id']} | began={bos_gate['n_texts_began_with_bos']}/{bos_gate['n_texts']}",
        flush=True,
    )

    layers = cl._find_layers(model)
    n_layers = len(layers)
    layer_ids = {id(blk) for blk in layers}
    depth_to_layer = {dk: int(round((pct / 100.0) * (n_layers - 1))) for dk, pct in zip(DEPTH_KEYS, DEPTH_PCTS)}
    layer_to_dk = {lv: dk for dk, lv in depth_to_layer.items()}
    print(f"  [ITEM94 {mname}] n_layers={n_layers} | depth_to_layer={depth_to_layer} | n_selected_items={len(sel_idxs)}", flush=True)

    # Hook supporting BOTH capture (4 positions across all 4 depths in 1 pass) AND multi-site batched patching
    hook_state = {
        "mode": "none",  # "capture" | "patch" | "none"
        "capture_pos": None,  # tuple of 4 ints
        "captured": {},
        "patch_layer": -1,
        "patch_specs": None,  # list of len B; each element is list of (pos_idx, mx.array(D,))
        "applied": 0,
    }
    visit_ctr = [0]
    patched_classes = {}
    for blk in layers:
        cls = type(blk)
        if cls not in patched_classes:
            orig_fn = cls.__call__
            patched_classes[cls] = orig_fn

            def _make_hk(fn):
                def _hk(self, *a, **k):
                    is_mine = id(self) in layer_ids
                    vi = visit_ctr[0] if is_mine else -1
                    out = fn(self, *a, **k)
                    if is_mine:
                        visit_ctr[0] = vi + 1
                        mode = hook_state["mode"]
                        if mode == "capture" and vi in layer_to_dk:
                            h = out[0] if isinstance(out, tuple) else out  # (1, T, D)
                            pos4 = hook_state["capture_pos"]
                            p_arr = mx.array(list(pos4), dtype=mx.int32)
                            hook_state["captured"][layer_to_dk[vi]] = h[0, p_arr, :].astype(mx.float32)  # (4, D)
                        elif mode == "patch" and vi == hook_state["patch_layer"] and hook_state["patch_specs"] is not None:
                            h = out[0] if isinstance(out, tuple) else out  # (B, T, D)
                            B, T, D = h.shape
                            rows_out = []
                            for bi in range(B):
                                spec = hook_state["patch_specs"][bi]
                                # Sort unique positions to slice cleanly without mutation
                                spec_s = sorted(spec, key=lambda x: x[0])
                                parts = []
                                cur = 0
                                for pos_i, vec_d in spec_s:
                                    if pos_i > cur:
                                        parts.append(h[bi : bi + 1, cur:pos_i, :])
                                    parts.append(vec_d.astype(h.dtype)[None, None, :])
                                    cur = pos_i + 1
                                if cur < T:
                                    parts.append(h[bi : bi + 1, cur:T, :])
                                rows_out.append(mx.concatenate(parts, axis=1))
                            h_new = mx.concatenate(rows_out, axis=0)
                            out = (h_new,) + out[1:] if isinstance(out, tuple) else h_new
                            hook_state["applied"] += 1
                    return out
                return _hk

            cls.__call__ = _make_hk(orig_fn)

    def _extract_prompt(ids_seq: list, pos4: tuple):
        visit_ctr[0] = 0
        hook_state["mode"] = "capture"
        hook_state["capture_pos"] = pos4
        hook_state["captured"] = {}
        inp = mx.array([ids_seq], dtype=mx.int32)
        logits = model(inp)[0, -1, :].astype(mx.float32)
        diff_ab = logits[tok_A] - logits[tok_B]
        caps = [hook_state["captured"][dk] for dk in DEPTH_KEYS]
        mx.eval(diff_ab, *caps)
        assert visit_ctr[0] == n_layers
        hook_state["mode"] = "none"
        return float(diff_ab.item()), {dk: np.asarray(c, dtype=np.float32) for dk, c in zip(DEPTH_KEYS, caps)}

    def _run_patched_batch(ids_seq: list, target_layer: int, patch_specs_np: list) -> np.ndarray:
        """patch_specs_np: list of B configs, each a list of (pos_idx, np.ndarray(D,))."""
        visit_ctr[0] = 0
        hook_state["mode"] = "patch"
        hook_state["patch_layer"] = int(target_layer)
        hook_state["patch_specs"] = [
            [(int(p), mx.array(v, dtype=mx.float32)) for p, v in cfg]
            for cfg in patch_specs_np
        ]
        hook_state["applied"] = 0
        B = len(patch_specs_np)
        inp = mx.array([ids_seq] * B, dtype=mx.int32)
        logits = model(inp)[:, -1, :].astype(mx.float32)
        diffs = logits[:, tok_A] - logits[:, tok_B]
        mx.eval(diffs)
        assert visit_ctr[0] == n_layers
        assert hook_state["applied"] == 1
        hook_state["mode"] = "none"
        return np.asarray(diffs, dtype=np.float64)

    try:
        # Phase 1: Extract all 4 positions across all 4 depths in 1 pass per prompt + verify parity & ref_end causal identity
        t_ext = time.time()
        n_sel = len(sel_idxs)
        live_unp = np.zeros((n_sel, 2), dtype=np.float64)
        # Store states as dict[dk] -> (n_sel, 2, 4, D) float16 (compact in RAM: ~100 MB)
        states_by_d = {}
        ref_max_diff_by_d = {dk: 0.0 for dk in DEPTH_KEYS}
        for si in range(n_sel):
            for oi in (0, 1):
                dval, cap_d = _extract_prompt(prompt_ids[si][oi], prompt_pos[si][oi])
                live_unp[si, oi] = dval
                for dk in DEPTH_KEYS:
                    if dk not in states_by_d:
                        D_m = cap_d[dk].shape[-1]
                        states_by_d[dk] = np.empty((n_sel, 2, 4, D_m), dtype=np.float16)
                    states_by_d[dk][si, oi] = cap_d[dk].astype(np.float16)
            for dk in DEPTH_KEYS:
                rd = float(np.max(np.abs(states_by_d[dk][si, 0, 0].astype(np.float32) - states_by_d[dk][si, 1, 0].astype(np.float32))))
                if rd > ref_max_diff_by_d[dk]:
                    ref_max_diff_by_d[dk] = rd
            if (si + 1) % 200 == 0 or (si + 1) == n_sel:
                print(f"  [ITEM94:{mname} EXTRACT] {si+1}/{n_sel} ({time.time()-t_ext:.1f}s)", flush=True)

        ext_sec = time.time() - t_ext
        unp_parity_max = float(np.max(np.abs(live_unp - unp_ab_all[sel_idxs])))
        print(
            f"  [ITEM94:{mname} PARITY] live_unp vs Part B max_abs_diff={unp_parity_max:.6f} | "
            f"ref_end AB-vs-BA max_abs_diff={ref_max_diff_by_d} | ext_sec={ext_sec:.1f}s",
            flush=True,
        )
        assert unp_parity_max < 0.05, f"Unpatched parity drift on {mname}: {unp_parity_max}"

        # Self-patch identity guard + batch-vs-B1 parity guard on first min(4, n_sel) items at d50
        n_guard = min(4, n_sel)
        sp_max_by_d = {}
        for dk in DEPTH_KEYS:
            lv = depth_to_layer[dk]
            diffs_sp = []
            for si in range(n_guard):
                for oi in (0, 1):
                    p4 = prompt_pos[si][oi]
                    s4 = states_by_d[dk][si, oi].astype(np.float32)
                    cfg_all4 = [(p4[k], s4[k]) for k in range(4)]
                    out_sp = _run_patched_batch(prompt_ids[si][oi], lv, [cfg_all4])[0]
                    diffs_sp.append(abs(float(out_sp) - float(live_unp[si, oi])))
            sp_max_by_d[dk] = round(float(max(diffs_sp)), 6)
            assert sp_max_by_d[dk] < 0.15, f"Self-patch guard failed on {mname} {dk}: {sp_max_by_d[dk]}"

        # Verify B=4 batch matches B=1 on item 0 at d50
        p4_0 = prompt_pos[0][0]
        opp4_0 = states_by_d["d50"][0, 1].astype(np.float32)
        cfgs4 = [
            [(p4_0[1], opp4_0[1])],
            [(p4_0[2], opp4_0[2])],
            [(p4_0[3], opp4_0[3])],
            [(p4_0[k], opp4_0[k]) for k in range(4)],
        ]
        t_cal = time.time()
        b4_out = _run_patched_batch(prompt_ids[0][0], depth_to_layer["d50"], cfgs4)
        b4_sec_1prompt = time.time() - t_cal
        b1_out = np.array([_run_patched_batch(prompt_ids[0][0], depth_to_layer["d50"], [c])[0] for c in cfgs4])
        batch_diff = float(np.max(np.abs(b4_out - b1_out)))
        use_batched = bool(batch_diff < 0.05)
        print(
            f"  [ITEM94:{mname} GUARDS] self_patch_max={sp_max_by_d} | B4_vs_B1_diff={batch_diff:.6f} "
            f"(use_batched={use_batched}, 1_prompt_B4={b4_sec_1prompt:.3f}s)",
            flush=True,
        )

        if calibrate_only:
            # Time all 4 depths on n_cal_items to give an exact runtime projection
            t_p = time.time()
            for dk in DEPTH_KEYS:
                lv = depth_to_layer[dk]
                for si in range(n_sel):
                    for oi in (0, 1):
                        p4 = prompt_pos[si][oi]
                        opp4 = states_by_d[dk][si, 1 - oi].astype(np.float32)
                        cfgs = [
                            [(p4[1], opp4[1])],
                            [(p4[2], opp4[2])],
                            [(p4[3], opp4[3])],
                            [(p4[k], opp4[k]) for k in range(4)],
                        ]
                        _ = _run_patched_batch(prompt_ids[si][oi], lv, cfgs) if use_batched else np.array(
                            [_run_patched_batch(prompt_ids[si][oi], lv, [c])[0] for c in cfgs]
                        )
            patch_cal_sec = time.time() - t_p
            n_cd_tot = int(content_mask_all.sum())
            scale = float(n_cd_tot) / float(n_sel)
            est_ext_min = (ext_sec * scale) / 60.0
            est_pat_min = (patch_cal_sec * scale) / 60.0
            return {
                "model": mname,
                "n_calibrated_items": int(n_sel),
                "n_content_driven_total": n_cd_tot,
                "est_extract_min": round(est_ext_min, 1),
                "est_patch_all4depths_min": round(est_pat_min, 1),
                "est_total_min": round(est_ext_min + est_pat_min, 1),
                "use_batched": use_batched,
                "unp_parity_max": round(unp_parity_max, 6),
                "self_patch_max_by_d": sp_max_by_d,
            }

        # Phase 2: Full 4-depth causal patching across all selected items
        by_depth = {}
        raw_dump = {"sel_idxs": sel_idxs, "live_unp": live_unp}
        sel_cats = cats_all[sel_idxs]
        sel_cd = content_mask_all[sel_idxs]

        for dk in DEPTH_KEYS:
            td = time.time()
            lv = depth_to_layer[dk]
            # ref_end is verified causally identical to unpatched whenever ref_max_diff == 0.0;
            # run it explicitly ONLY if ref_max_diff > 1e-4, else assign exact live_unp
            run_ref_explicit = bool(ref_max_diff_by_d[dk] > 1e-4)
            pat_ab = {s: np.zeros((n_sel, 2), dtype=np.float64) for s in SITES_5}
            if not run_ref_explicit:
                pat_ab["ref_end"] = live_unp.copy()

            for si in range(n_sel):
                for oi in (0, 1):
                    p4 = prompt_pos[si][oi]
                    opp4 = states_by_d[dk][si, 1 - oi].astype(np.float32)
                    cfgs = []
                    site_order = []
                    if run_ref_explicit:
                        cfgs.append([(p4[0], opp4[0])])
                        site_order.append("ref_end")
                    cfgs.extend([
                        [(p4[1], opp4[1])],
                        [(p4[2], opp4[2])],
                        [(p4[3], opp4[3])],
                        [(p4[k], opp4[k]) for k in range(4)],
                    ])
                    site_order.extend(NON_IDENTITY_SITES_4)
                    res_v = (
                        _run_patched_batch(prompt_ids[si][oi], lv, cfgs)
                        if use_batched
                        else np.array([_run_patched_batch(prompt_ids[si][oi], lv, [c])[0] for c in cfgs])
                    )
                    for idx_s, sname in enumerate(site_order):
                        pat_ab[sname][si, oi] = res_v[idx_s]

                if (si + 1) % 200 == 0 or (si + 1) == n_sel:
                    nvf_cd = (sel_cats[: si + 1] == "near_vs_far") & sel_cd[: si + 1]
                    if nvf_cd.any():
                        u_p = (live_unp[: si + 1][nvf_cd] > 0.0)
                        s_str = " ".join(
                            f"{sn}={float(np.mean((pat_ab[sn][: si + 1][nvf_cd] > 0.0) != u_p)):.3f}"
                            for sn in NON_IDENTITY_SITES_4
                        )
                    else:
                        s_str = "no_nvf_yet"
                    print(f"  [ITEM94:{mname} {dk} L{lv}] {si+1}/{n_sel} | nvf_cd flips: {s_str} ({time.time()-td:.1f}s)", flush=True)

            # Score flip rates on content-driven prompts per partition (and all_4_partitions)
            sites_out = {}
            unp_pref = (live_unp > 0.0)
            for sname in SITES_5:
                raw_dump[f"{dk}__{sname}"] = pat_ab[sname].astype(np.float32)
                flips = ((pat_ab[sname] > 0.0) != unp_pref).astype(np.float64)  # (n_sel, 2)
                item_fr = 0.5 * (flips[:, 0] + flips[:, 1])
                by_part = {}
                for part in PARTITIONS + ("all_4_partitions",):
                    pm = sel_cd if part == "all_4_partitions" else ((sel_cats == part) & sel_cd)
                    by_part[part] = _boot_mean_ci(item_fr[pm], _det_seed(f"item94|{mname}|{dk}|{sname}|{part}"))
                    by_part[part]["order_AB_flip_rate"] = round(float(flips[pm, 0].mean()), 5) if pm.any() else None
                    by_part[part]["order_BA_flip_rate"] = round(float(flips[pm, 1].mean()), 5) if pm.any() else None
                nvf_rate = by_part["near_vs_far"]["mean"]
                sites_out[sname] = {
                    "causal_ge_50pct_on_nvf_content_driven": bool(nvf_rate is not None and nvf_rate >= 0.50),
                    "by_partition_content_driven": by_part,
                }

            by_depth[dk] = {
                "layer_idx": int(lv),
                "depth_pct": int(round(100.0 * lv / (n_layers - 1))),
                "ref_end_explicitly_patched": run_ref_explicit,
                "ref_end_ab_vs_ba_max_abs_diff": round(float(ref_max_diff_by_d[dk]), 6),
                "sites": sites_out,
                "elapsed_sec": round(time.time() - td, 1),
            }

        if raw_dump_dir is not None:
            raw_dump_dir.mkdir(parents=True, exist_ok=True)
            np.savez(raw_dump_dir / f"item94_raw_logits_{mname}.npz", **raw_dump)

        # Item 94c verdict: does ANY site (including all_four) reach >= 50% on content-driven near_vs_far at <= 70% depth?
        causal_le70 = []
        causal_all = []
        for dk in DEPTH_KEYS:
            for sn in SITES_5:
                if by_depth[dk]["sites"][sn]["causal_ge_50pct_on_nvf_content_driven"]:
                    causal_all.append(f"{dk}:{sn}")
                    if dk in ("d30", "d50", "d70"):
                        causal_le70.append(f"{dk}:{sn}")
        not_at_le70 = len(causal_le70) == 0
        verbatim_94c = (
            f"the decision is not carried at passage-end or answer positions in {mname}"
            if not_at_le70
            else None
        )

        # Population counts by partition (content-driven vs position-driven) from full census
        pop_counts = {}
        for part in PARTITIONS + ("all_4_partitions",):
            pm = np.ones(len(triples), dtype=bool) if part == "all_4_partitions" else (cats_all == part)
            pop_counts[part] = {
                "n_total": int(pm.sum()),
                "n_content_driven": int((pm & content_mask_all).sum()),
                "n_position_driven": int((pm & ~content_mask_all).sum()),
            }

        return {
            "model": mname,
            "stack_and_quantisation_78b": STACK_QUANT_78B[mname],
            "n_layers": int(n_layers),
            "depth_to_layer": depth_to_layer,
            "bos_gate_84f_85": bos_gate,
            "parity_guards": {
                "unpatched_vs_partb_max_abs_diff": round(unp_parity_max, 6),
                "self_patch_all4_max_abs_diff_by_depth": sp_max_by_d,
                "batch_b4_vs_b1_max_abs_diff": round(batch_diff, 6),
                "used_batched": use_batched,
            },
            "population_counts_cond1_raw": pop_counts,
            "by_depth": by_depth,
            "verdict_94c": {
                "causal_sites_at_le_70pct": causal_le70,
                "causal_sites_all_depths": causal_all,
                "any_site_causal_at_le_70pct": not not_at_le70,
                "recorded_94c_statement": verbatim_94c,
                "flag_item74_arm_A2_for_review": bool(not_at_le70),
            },
            "elapsed_sec": round(time.time() - t0, 1),
        }
    finally:
        for cls, orig_fn in patched_classes.items():
            cls.__call__ = orig_fn
        del model, tok
        mx.clear_cache()
        gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arn-csv", type=Path, default=SYS_ROOT / "datasets/arn_zenodo_11044026/arn_dataset.csv")
    ap.add_argument("--rung1-states-dir", type=Path, default=SYS_ROOT / "datasets/arn_zenodo_11044026/arn_census_rung1_states")
    ap.add_argument("--models", type=str, default="qwen38_27b,gemma4_31b")
    ap.add_argument("--calibrate-only", action="store_true")
    ap.add_argument("--n-cal-items", type=int, default=4)
    ap.add_argument("--include-position-driven", action="store_true")
    ap.add_argument("--raw-dump-dir", type=Path, default=SYS_ROOT / "datasets/arn_zenodo_11044026/item94_raw_logits")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_item94_decision_site_report.json")
    args = ap.parse_args()

    t0 = time.time()
    triples, _ = load_arn_csv(args.arn_csv)
    models_req = [m.strip() for m in args.models.split(",") if m.strip()]

    by_model = {}
    for m in models_req:
        by_model[m] = _run_one_model(
            m,
            triples,
            args.rung1_states_dir,
            calibrate_only=args.calibrate_only,
            n_cal_items=args.n_cal_items,
            include_position_driven=args.include_position_driven,
            raw_dump_dir=None if args.calibrate_only else args.raw_dump_dir,
        )

    if args.calibrate_only:
        tot_min = sum(v["est_total_min"] for v in by_model.values())
        print("\n[ITEM94 CALIBRATION]", json.dumps({"by_model": by_model, "combined_est_min": round(tot_min, 1)}, indent=2), flush=True)
        return

    # Dynamic findings strictly from computed values (Item 99 rule)
    summary_parts = []
    for m, mv in by_model.items():
        v94 = mv["verdict_94c"]
        nvf_all4 = "/".join(
            f"{dk}={mv['by_depth'][dk]['sites']['all_four']['by_partition_content_driven']['near_vs_far']['mean']:.3f}"
            for dk in DEPTH_KEYS
        )
        nvf_fin = "/".join(
            f"{dk}={mv['by_depth'][dk]['sites']['final_pos']['by_partition_content_driven']['near_vs_far']['mean']:.3f}"
            for dk in DEPTH_KEYS
        )
        summary_parts.append(
            f"{m}: causal_le70={v94['causal_sites_at_le_70pct']}, causal_all={v94['causal_sites_all_depths']}, "
            f"nvf_cd final_pos({nvf_fin}), all_four({nvf_all4}), statement={v94['recorded_94c_statement']!r}"
        )

    report = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 94 (Locate the decision site inside qwen38_27b and gemma4_31b separately via same-model opposite-order causal patching at 4 sites + all_four across 30/50/70/85%; Mac MLX, forward passes only)",
        "zero_arn_text_stored": True,
        "by_model": by_model,
        "findings_dynamic_item99": {"summary": " | ".join(summary_parts)},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 1),
    }

    raw = json.dumps(report, indent=2)
    for bad in ("/Users/", "/home/", "/content/"):
        assert bad not in raw, f"Hygiene violation: {bad}"

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(raw + "\n", encoding="utf-8")
    print(f"\n[ITEM94 DONE] Saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
