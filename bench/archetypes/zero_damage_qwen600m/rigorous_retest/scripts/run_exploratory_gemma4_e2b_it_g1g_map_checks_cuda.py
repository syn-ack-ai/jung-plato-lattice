#!/usr/bin/env python3
"""
Exploratory Phase G1(g) — Map Checks M1, M2a, M2b, M3 (`google/gemma-4-E2B-it` & `-Base` ref).

Authority:
  AUTHOR'S NOTE (2026-12-07 ~09:35 PT) & (~10:10 PT Section 4) (paper agent).
  Diagnostic forward-only reads (zero training, zero paper/ edits, zero text stored).

Checks included:
  M1. Home and chat's change:
      - Already answered from G1 (NOT BLIND): 2/3 CHAT_OWN heads on special (full_attn) layers
        [4,9,14,19,24,29,34]; cos(it-base, 53050c00 Q_only)=+0.001680 < CTRL (+0.003656).
      - (a) Share of read-out jumps in G1(c) (0e8bbca) right after a special layer (both
            positive-mass share and count of jumps >= +0.05 / >= +0.10, primary & raw,
            s3a_py_nr & s2a_py_nr; also reports shifted li-1 convention for transparency).
      - (b) Share of direct push toward the right answer (exact linearized Gemma-4 push w/
            post_attention_layernorm + cumulative layer_scalar) carried by BASE_HEADS
            {L24H3, L29H1, L29H0} and CHAT_OWN {L29H1, L27H7, L29H5} against all later
            heads (>= L24, >= L27, >= L29, and all 280) on s3a/s2a:py_nr (primary & raw).
      - (c) -Base look-back: one forward-only 280-head eager screen of google/gemma-4-E2B
            (raw form, s2a:py_nr & s3a:py_nr & pooled) reporting attention & rank/280 for
            L27H7, L21H6, L21H2, L29H5, L29H4 (plus L29H1, L24H3, L29H0) beside chat (raw).

  M2a. Judge, format twins (~10:10 PT Sec 4):
      - All 5 distinct-fault cells reported separately AND pooled:
          1. s3a:table_rows_not_recent (primary) [note: G1(i)=TABLE_READ_AS_NEW_ROW -> ending also changes]
          2. s3a:table_rows_recent     (primary) [note: ending also changes]
          3. scope_V1:py_nocmt         (primary) [CLEAN FORMAT READ]
          4. c2:lookup_3assign:A3      (primary) [CLEAN FORMAT READ]
          5. s3a:kv_log_not_recent     (raw)     [CLEAN FORMAT READ]
        Pooled over all 5 AND pooled over the 3 clean format reads.
        Also reports companion scope_V2:py_nocmt (primary, >=80 split twins).
      - Depths (post-layer residual output, entering L+1): L10 (~31%), L14 (~43%, full),
        L19 (~57%, full), L26 (just before CHAT_OWN L27), L28 (just before CHAT_OWN L29).
      - Sites: (i) matched value-digit tokens only, (ii) answer position (t_read) only.
      - Controls: same-layout swap from a different split item (derangement SEED=20261332)
        AND 5 random pushes of exact matched L2 norm (SEED=20261333).

  M2b. Judge, wrapper twins (raw vs primary, exact identical line tokens):
      - 3 registered cells (split items where right_form is right & wrong_form is wrong):
          1. c2:lookup_3assign:A3 : raw -> primary
          2. scope_V2:py_nocmt    : raw -> primary
          3. c2:compute_inc:A     : primary -> raw (reverse case)
      - Same 5 depths [10, 14, 19, 26, 28]; sites: (i) all shared line tokens, (ii) t_read only.
      - Controls: different item of same cell (both wrong-form donor AND right-form donor logged).

  M3. Wording depth (80 prose look-up items asking for lowercase number word while prompt holds
      digits, fresh SEED=20261334, primary form w/ STEM_NOSPACE="Answer:" because Gemma-4 word
      tokens absorb leading space: " one".." nine" verified single tokens!).
      - Scored only if accuracy >= 0.80.
      - Layer-by-layer L0..L34 share of correct items where logit(right_word) > logit(right_digit).
      - Classifies lasting switch layer vs CHAT_OWN band [L27, L29].
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1e_twin_agreement_cuda as g1e_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1f_weak_cells_cuda as g1f_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as sr1_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_E2B_IT = g1_mod.REV_E2B_IT
REV_E2B_BASE = gp_mod.GEMMA_E2B_REV
PAD_ID = g1_mod.PAD_ID
BOS_ID = g1_mod.BOS_ID
SPECIAL_LAYERS: tuple[int, ...] = (4, 9, 14, 19, 24, 29, 34)
SPECIAL_SET = set(SPECIAL_LAYERS)

# Fresh disjoint seeds (last used: 20261331 in G1(f))
SEED_M2_DERANG = 20261332
SEED_M2_RAND = 20261333
SEED_M3_WORDING = 20261334

CHAT_OWN_3: tuple[tuple[int, int], ...] = ((29, 1), (27, 7), (29, 5))
BASE_HEADS_3: tuple[tuple[int, int], ...] = ((24, 3), (29, 1), (29, 0))
M1_LOOKBACK_HEADS: tuple[tuple[int, int], ...] = (
    (27, 7), (21, 6), (21, 2), (29, 5), (29, 4),
    (29, 1), (24, 3), (29, 0),
    (29, 6), (24, 0), (27, 0), (24, 4),
)
PATCH_DEPTHS: tuple[int, ...] = (10, 14, 19, 23, 26, 28)  # 31%, 43%, 57%, pre-L24 (~10:20 PT), pre-L27, pre-L29
N_RAND_PUSHES = 5

NUM_WORDS_1_TO_9 = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine",
}
M3_USER_PREFIX = (
    "Complete the final prompt below with ONLY the single lowercase English number word "
    "(one, two, three, four, five, six, seven, eight, or nine), not a digit.\n\n"
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def analyze_readout_jumps(curve: list[float]) -> dict[str, Any]:
    """Share of G1(c) probe jumps right after a special (full_attn) layer {4,9,14,19,24,29,34}.

    Because H[li] is the post-layer residual after layer li, diff d[li] = acc[li] - acc[li-1]
    at li in SPECIAL_SET is the jump produced by special layer li itself. Also reports
    li-1 in SPECIAL_SET (layer immediately following a special layer) for transparency.
    """
    arr = [float(x) for x in curve]
    diffs = [(li, arr[li] - arr[li - 1]) for li in range(1, len(arr))]
    pos_tot = sum(max(0.0, d) for _, d in diffs)
    pos_sp = sum(max(0.0, d) for li, d in diffs if li in SPECIAL_SET)
    pos_next = sum(max(0.0, d) for li, d in diffs if (li - 1) in SPECIAL_SET)
    out = {
        "n_transitions": len(diffs),
        "n_special_transitions": sum(1 for li, _ in diffs if li in SPECIAL_SET),
        "chance_layer_frac": round(7.0 / 34.0, 4),
        "total_pos_jump_mass": round(pos_tot, 5),
        "pos_mass_at_special_layer": round(pos_sp, 5),
        "pos_mass_share_at_special": round(pos_sp / pos_tot, 5) if pos_tot > 1e-9 else 0.0,
        "pos_mass_share_after_special_li_minus_1": round(pos_next / pos_tot, 5) if pos_tot > 1e-9 else 0.0,
        "top5_jumps": [
            {"to_layer": li, "is_special": li in SPECIAL_SET, "delta": round(d, 5), "acc_after": round(arr[li], 5)}
            for li, d in sorted(diffs, key=lambda kv: -kv[1])[:5]
        ],
    }
    for thr_tag, thr in (("ge_005", 0.05), ("ge_010", 0.10)):
        big = [(li, d) for li, d in diffs if d >= thr - 1e-12]
        big_sp = [x for x in big if x[0] in SPECIAL_SET]
        out[f"jumps_{thr_tag}"] = {
            "total": len(big),
            "at_special": len(big_sp),
            "share": round(len(big_sp) / len(big), 5) if big else None,
            "layers": [li for li, _ in big],
        }
    return out


def make_derangement(n: int, labels: list[int], seed: int) -> list[int]:
    """Deterministic permutation perm[i] != i preferring labels[perm[i]] != labels[i]."""
    assert n >= 2
    rng = np.random.default_rng(seed)
    for _ in range(200):
        p = rng.permutation(n).tolist()
        if all(p[i] != i and labels[p[i]] != labels[i] for i in range(n)):
            return p
    # Fallback: strict derangement minimizing label collision
    for _ in range(200):
        p = rng.permutation(n).tolist()
        if all(p[i] != i for i in range(n)):
            return p
    return [(i + 1) % n for i in range(n)]


def find_digit_positions_in_ids(ids: list[int], digits_ordered: list[str], dmap: dict[str, int]) -> list[int]:
    """Locate each unique single-digit token ID in a sequence (all values distinct!)."""
    out = []
    for d in digits_ordered:
        tid = dmap[d]
        hits = [i for i, t in enumerate(ids) if t == tid]
        assert len(hits) == 1, f"Expected unique occurrence of digit {d} (tid={tid}), got {hits}"
        out.append(hits[0])
    return out


def find_shared_subseq_indices(ids_a: list[int], ids_b: list[int], raw_prompt: str) -> tuple[list[int], list[int]]:
    """Find longest exact matching raw-body token subsequence between raw (ids_a) and primary (ids_b)."""
    # ids_a starts with BOS; drop BOS and optional trailing space token
    end_a = len(ids_a) - 1 if raw_prompt.endswith(" ") else len(ids_a)
    for start_a in (1, 2):
        sub = ids_a[start_a:end_a]
        L = len(sub)
        if L < 10:
            continue
        for j in range(len(ids_b) - L + 1):
            if ids_b[j : j + L] == sub:
                return list(range(start_a, end_a)), list(range(j, j + L))
    raise RuntimeError("Could not align shared line tokens between raw and primary!")


def capture_residuals_at_depths(
    lm: Any,
    layers: Any,
    id_lists: list[list[int]],
    depths: tuple[int, ...],
    pos_lists: list[list[int]],
    device: Any,
    batch_size: int = 32,
) -> dict[int, list[Any]]:
    """Capture post-layer residual h[depth][i, pos_lists[i], :] on CPU (bf16)."""
    import torch

    n = len(id_lists)
    out: dict[int, list[Any]] = {d: [None] * n for d in depths}
    cur_s = 0
    cur_e = 0
    hooks = []
    for d in depths:
        def _mk(dp: int):
            def _hk(_mod: Any, _inp: Any, o: Any) -> None:
                h = o[0] if isinstance(o, tuple) else o
                for bi in range(cur_e - cur_s):
                    gi = cur_s + bi
                    ps = pos_lists[gi]
                    out[dp][gi] = h[bi, ps, :].detach().cpu().clone()
            return _hk
        hooks.append(layers[d].register_forward_hook(_mk(d)))

    try:
        with torch.inference_mode():
            for b0 in range(0, n, batch_size):
                b1 = min(n, b0 + batch_size)
                cur_s, cur_e = b0, b1
                inp, att = gp_mod.make_padded_batch(id_lists[b0:b1], PAD_ID, device)
                lm(input_ids=inp, attention_mask=att, use_cache=False)
                del inp, att
    finally:
        for hk in hooks:
            hk.remove()
    return out


def eval_patched_top1(
    lm: Any,
    layers: Any,
    W_lm: Any,
    softcap: float | None,
    dst_ids: list[list[int]],
    depth: int,
    dst_pos: list[list[int]],
    src_vecs: list[Any],  # list of [K_i, D] tensors (replacement vectors)
    device: Any,
    batch_size: int = 32,
    v_chunk: int = 32768,
) -> np.ndarray:
    """Replace layers[depth] output at dst_pos[i] with src_vecs[i] and return exact fp32 full-vocab top-1."""
    import torch
    import torch.nn.functional as F

    n = len(dst_ids)
    V = int(W_lm.shape[0])
    top1 = np.empty(n, dtype=np.int64)
    cur_s = 0
    cur_e = 0

    def _hk(_mod: Any, _inp: Any, o: Any) -> Any:
        is_tup = isinstance(o, tuple)
        h = (o[0] if is_tup else o).clone()
        for bi in range(cur_e - cur_s):
            gi = cur_s + bi
            ps = dst_pos[gi]
            h[bi, ps, :] = src_vecs[gi].to(device=h.device, dtype=h.dtype)
        return (h,) + o[1:] if is_tup else h

    hk = layers[depth].register_forward_hook(_hk)
    try:
        with torch.inference_mode():
            for b0 in range(0, n, batch_size):
                b1 = min(n, b0 + batch_size)
                cur_s, cur_e = b0, b1
                sub = dst_ids[b0:b1]
                mb = len(sub)
                inp, att = gp_mod.make_padded_batch(sub, PAD_ID, device)
                last = torch.tensor([len(s) - 1 for s in sub], dtype=torch.long, device=device)
                hs = lm(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
                hf = hs[torch.arange(mb, device=device), last, :].float()
                best_v = torch.full((mb,), -float("inf"), dtype=torch.float32, device=device)
                best_i = torch.zeros((mb,), dtype=torch.long, device=device)
                for v0 in range(0, V, v_chunk):
                    v1 = min(V, v0 + v_chunk)
                    zc = gp_mod.apply_softcap(F.linear(hf, W_lm[v0:v1].float()), softcap)
                    cv, ci = zc.max(dim=-1)
                    upd = cv > best_v
                    best_v = torch.where(upd, cv, best_v)
                    best_i = torch.where(upd, ci + v0, best_i)
                    del zc
                top1[b0:b1] = best_i.cpu().numpy()
                del inp, att, hs, hf
    finally:
        hk.remove()
    return top1


def find_lasting_switch(shares: list[float], thr: float = 0.50) -> dict[str, Any]:
    """First layer L* where share >= thr AND stays >= thr through the last layer L34."""
    n = len(shares)
    last_below = -1
    for i, v in enumerate(shares):
        if v < thr - 1e-12:
            last_below = i
    l_star = (last_below + 1) if (last_below + 1) < n else None
    if l_star is None:
        band = "NEVER_SWITCHES"
    elif l_star < 27:
        band = "BEFORE_CHAT_OWN"
    elif 27 <= l_star <= 29:
        band = "WITHIN_CHAT_OWN_BAND"
    else:
        band = "STRICTLY_AFTER_CHAT_OWN"
    first_ge = next((i for i, v in enumerate(shares) if v >= thr - 1e-12), None)
    return {
        "lasting_switch_layer": l_star,
        "first_ge_050_layer": first_ge,
        "band_vs_CHAT_OWN_L27_L29": band,
        "share_at_L26": round(shares[26], 5),
        "share_at_L27": round(shares[27], 5),
        "share_at_L28": round(shares[28], 5),
        "share_at_L29": round(shares[29], 5),
        "share_at_L34": round(shares[34], 5),
    }


def mode_self_test() -> None:
    t0 = time.time()
    # 1. Jump analysis
    c = [0.1] * 35
    c[14] = 0.5
    c[15:] = [0.5] * 20
    c[29] = 0.9
    c[30:] = [0.9] * 5
    ja = analyze_readout_jumps(c)
    assert abs(ja["pos_mass_share_at_special"] - 1.0) < 1e-6 and ja["jumps_ge_010"]["at_special"] == 2

    # 2. Derangement
    lbls = [i % 9 for i in range(40)]
    dm = make_derangement(40, lbls, SEED_M2_DERANG)
    assert all(dm[i] != i and lbls[dm[i]] != lbls[i] for i in range(40))

    # 3. Lasting switch classifier
    sh = [0.1] * 28 + [0.6] * 7
    sw = find_lasting_switch(sh)
    assert sw["lasting_switch_layer"] == 28 and sw["band_vs_CHAT_OWN_L27_L29"] == "WITHIN_CHAT_OWN_BAND"
    sh2 = [0.1] * 31 + [0.8] * 4
    assert find_lasting_switch(sh2)["band_vs_CHAT_OWN_L27_L29"] == "STRICTLY_AFTER_CHAT_OWN"
    sh3 = [0.1] * 20 + [0.7] * 15
    assert find_lasting_switch(sh3)["band_vs_CHAT_OWN_L27_L29"] == "BEFORE_CHAT_OWN"

    # 4. Tokenizer checks for M3 word tokens & M2b alignment
    tok_ok = False
    snap = gp_mod.default_hf_hub() / "models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    if snap.exists():
        from transformers import AutoTokenizer
        gtok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
        for d, w in NUM_WORDS_1_TO_9.items():
            s0 = gtok.encode("Answer:", add_special_tokens=False)
            s1 = gtok.encode("Answer: " + w, add_special_tokens=False)
            sp_tid = gtok.encode(" " + w, add_special_tokens=False)
            assert len(sp_tid) == 1 and s1 == s0 + sp_tid, (w, sp_tid, s0, s1)
        tok_ok = True

    print(
        json.dumps(
            {
                "status": "SELF_TEST_PASS",
                "script_sha256": sha256_file(Path(__file__).resolve()),
                "seeds": {"derang": SEED_M2_DERANG, "rand": SEED_M2_RAND, "m3": SEED_M3_WORDING},
                "depths": list(PATCH_DEPTHS),
                "m3_single_tok_words_ok": tok_ok,
                "elapsed_sec": round(time.time() - t0, 3),
            }
        )
    )


def mode_run(args: argparse.Namespace) -> None:
    t_start = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    snap_it = gp_mod.default_hf_hub() / "models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    snap_base = gp_mod.default_hf_hub() / "models--google--gemma-4-E2B/snapshots" / REV_E2B_BASE
    assert snap_it.exists() and snap_base.exists()

    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    dmap = {str(d): int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)}
    d10_tids = [dmap[str(d)] for d in range(10)]
    word_sp_tid = {d: int(gtok.encode(" " + w, add_special_tokens=False)[0]) for d, w in NUM_WORDS_1_TO_9.items()}
    word_bare_tid = {d: int(gtok.encode(w, add_special_tokens=False)[0]) for d, w in NUM_WORDS_1_TO_9.items()}
    for d, w in NUM_WORDS_1_TO_9.items():
        assert len(gtok.encode(" " + w, add_special_tokens=False)) == 1
        assert len(gtok.encode(w, add_special_tokens=False)) == 1

    # Load G1 report for M1(a) read-out jumps + already-answered NOT BLIND items
    g1_path = SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_gemma4_e2b_it_g1_find_report.json"
    g1_rep = json.loads(g1_path.read_text(encoding="utf-8"))

    m1_jumps: dict[str, Any] = {}
    for fm in ("primary", "raw"):
        m1_jumps[fm] = {}
        for ck in ("s3a_py_nr", "s2a_py_nr"):
            pb = g1_rep["g1c_held_vs_said_probes"][fm][ck]
            m1_jumps[fm][ck] = {
                mk: analyze_readout_jumps(pb[mk])
                for mk in ("by_layer_within_4fold_new", "by_layer_transfer_lk", "by_layer_cross_prose_to_py", "by_layer_logit_lens_10d_new")
                if pb.get(mk)
            }
    print("[M1(a) DONE] Read-out jump analysis computed from 0e8bbca.", flush=True)

    # Canonical datasets
    s2a = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3a = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    prior = {x["prompt"] for fd in (cd, cc) for fdict in fd.values() for lst in fdict.values() for x in lst}
    c2 = gc_mod.generate_census_dataset(seed=bnd_mod.SEED_CENSUS_CONF2, n_per_form=160, exclude_prompts=prior)
    scope_ev = fb_mod.generate_scope_v1_v2(seed=fb_mod.SEED_SCOPE, n_per_cell=160, exclude_prompts=prior)

    s2_py = [x for x in s2a if x["layout"] == "python_assign" and not x["is_recent"]]
    s3_py = [x for x in s3a if x["layout"] == "python_assign" and not x["is_recent"]]

    # Load MODEL 1/2: google/gemma-4-E2B-it
    print(f"\n[MODEL 1/2] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]}...", flush=True)
    m_it, lm_it, layers_it, norm_it, h_it, sc_it = gc_mod.load_base_model(snap_it, "gemma4")
    for p in m_it.parameters():
        p.requires_grad_(False)
    m_it.eval()
    gp_mod.set_gemma_attn_impl(m_it, "sdpa")
    W_it = h_it.weight.detach()
    dev = W_it.device
    W_d10_it = W_it.index_select(0, torch.tensor(d10_tids, dtype=torch.long, device=dev)).detach().float()
    all_280 = [(l, h) for l in range(35) for h in range(8)]

    # Self-identity test of patching hook (guardrails.md)
    test_ids = [g1_mod.encode_primary(gtok, x["prompt"]) for x in s3_py[:4]]
    test_pos = [[len(s) - 1] for s in test_ids]
    cap_self = capture_residuals_at_depths(lm_it, layers_it, test_ids, (19,), test_pos, dev, batch_size=4)
    t1_orig, _ = gp_mod.eval_fp32_readout_batched(lm_it, W_it, sc_it, test_ids, PAD_ID, d10_tids, batch_size=4)
    t1_self = eval_patched_top1(lm_it, layers_it, W_it, sc_it, test_ids, 19, test_pos, cap_self[19], dev, batch_size=4)
    assert np.array_equal(t1_orig, t1_self), (t1_orig, t1_self)
    print("[SELF-IDENTITY OK] Patching with own residual at L19 returned identical top-1!", flush=True)

    # --- M1(b): direct push share of BASE_HEADS & CHAT_OWN vs all later heads (280 heads) ---
    print("\n[M1(b)] Computing exact linearized direct push across ALL 280 heads...", flush=True)
    m1_push: dict[str, Any] = {}
    for fm, enc_fn in (("primary", g1_mod.encode_primary), ("raw", g1_mod.encode_raw)):
        m1_push[fm] = {}
        for tag, lst, is3 in (("s3a_py_nr", s3_py, True), ("s2a_py_nr", s2_py, False)):
            ids_l = [enc_fn(gtok, x["prompt"]) for x in lst]
            ad = [int(x["ans_val"]) for x in lst]
            wd = [int(x["val_first"] if is3 else x["stale_vals"][0]) for x in lst]
            pd, le = g1f_mod.compute_direct_push_exact_gemma(
                lm_it, layers_it, norm_it, W_d10_it, sc_it, ids_l, ad, wd, None, None, all_280, dev, batch_size=16
            )
            def _sum_group(hs: list[tuple[int, int]], key: str, pos_only: bool = False) -> float:
                vals = [pd[f"L{l}H{h}"][key] for l, h in hs]
                return float(sum(max(0.0, v) if pos_only else v for v in vals))

            later_24 = [(l, h) for l, h in all_280 if l >= 24]
            later_27 = [(l, h) for l, h in all_280 if l >= 27]
            later_29 = [(l, h) for l, h in all_280 if l >= 29]
            top10_r = sorted(pd.items(), key=lambda kv: -kv[1]["c10_right"])[:10]
            m1_push[fm][tag] = {
                "pa_norm_lin_rel_err": le,
                "per_head_spotlight": {
                    f"L{l}H{h}": {k: pd[f"L{l}H{h}"][k] for k in ("c10_right", "c10_wrong", "c10_margin", "cap_margin")}
                    for l, h in sorted(set(BASE_HEADS_3) | set(CHAT_OWN_3) | {(21, 6), (34, 7)})
                },
                "top10_by_c10_right": [{"head": k, "c10_right": v["c10_right"], "c10_margin": v["c10_margin"]} for k, v in top10_r],
                "shares_c10_right": {
                    "BASE_HEADS_sum": round(_sum_group(list(BASE_HEADS_3), "c10_right"), 5),
                    "CHAT_OWN_sum": round(_sum_group(list(CHAT_OWN_3), "c10_right"), 5),
                    "all_ge_L24_pos_sum": round(_sum_group(later_24, "c10_right", True), 5),
                    "all_ge_L24_net_sum": round(_sum_group(later_24, "c10_right", False), 5),
                    "all_ge_L27_pos_sum": round(_sum_group(later_27, "c10_right", True), 5),
                    "all_ge_L27_net_sum": round(_sum_group(later_27, "c10_right", False), 5),
                    "all_280_pos_sum": round(_sum_group(all_280, "c10_right", True), 5),
                    "all_280_net_sum": round(_sum_group(all_280, "c10_right", False), 5),
                    "BASE_share_of_ge_L24_pos": round(_sum_group(list(BASE_HEADS_3), "c10_right") / max(1e-9, _sum_group(later_24, "c10_right", True)), 5),
                    "CHAT_OWN_share_of_ge_L24_pos": round(_sum_group(list(CHAT_OWN_3), "c10_right") / max(1e-9, _sum_group(later_24, "c10_right", True)), 5),
                    "CHAT_OWN_share_of_ge_L27_pos": round(_sum_group(list(CHAT_OWN_3), "c10_right") / max(1e-9, _sum_group(later_27, "c10_right", True)), 5),
                    "BASE_share_of_ge_L24_net": round(_sum_group(list(BASE_HEADS_3), "c10_right") / max(1e-9, abs(_sum_group(later_24, "c10_right", False))), 5),
                    "CHAT_OWN_share_of_ge_L27_net": round(_sum_group(list(CHAT_OWN_3), "c10_right") / max(1e-9, abs(_sum_group(later_27, "c10_right", False))), 5),
                },
                "shares_c10_margin": {
                    "BASE_HEADS_sum": round(_sum_group(list(BASE_HEADS_3), "c10_margin"), 5),
                    "CHAT_OWN_sum": round(_sum_group(list(CHAT_OWN_3), "c10_margin"), 5),
                    "all_ge_L24_pos_sum": round(_sum_group(later_24, "c10_margin", True), 5),
                    "all_ge_L27_pos_sum": round(_sum_group(later_27, "c10_margin", True), 5),
                    "all_ge_L29_pos_sum": round(_sum_group(later_29, "c10_margin", True), 5),
                    "BASE_share_of_ge_L24_pos": round(_sum_group(list(BASE_HEADS_3), "c10_margin") / max(1e-9, _sum_group(later_24, "c10_margin", True)), 5),
                    "CHAT_OWN_share_of_ge_L27_pos": round(_sum_group(list(CHAT_OWN_3), "c10_margin") / max(1e-9, _sum_group(later_27, "c10_margin", True)), 5),
                },
            }
            print(f"  M1(b) {fm:7s} {tag}: BASE/ge24+={m1_push[fm][tag]['shares_c10_right']['BASE_share_of_ge_L24_pos']:.3f} "
                  f"CHAT/ge27+={m1_push[fm][tag]['shares_c10_right']['CHAT_OWN_share_of_ge_L27_pos']:.3f} "
                  f"top3={[(k, v['c10_right']) for k, v in top10_r[:3]]}", flush=True)

    # Also capture exact chat raw 280-head screen so we have exact ranks of ALL 8 M1 lookback heads in chat raw!
    print("[M1(c) chat] Quick 280-head raw eager screen on chat for exact ranks of all look-back heads...", flush=True)
    def _screen_py_raw(m_obj: Any, lm_obj: Any) -> dict[str, dict[str, np.ndarray]]:
        res = {}
        for tag, lst, is3 in (("s2a_py_nr", s2_py, False), ("s3a_py_nr", s3_py, True)):
            ids_r = [g1_mod.encode_raw(gtok, x["prompt"]) for x in lst]
            pn = [g1_mod.locate_char_span_token(gtok, x["prompt"], x["spans"][x["k_ans"]]["val_s"], x["spans"][x["k_ans"]]["val_e"], dmap[str(x["ans_val"])], prepend_bos=True) for x in lst]
            pf = [g1_mod.locate_char_span_token(gtok, x["prompt"], x["spans"][x["k_first"] if is3 else x["stale_stmt_idxs"][0]]["val_s"], x["spans"][x["k_first"] if is3 else x["stale_stmt_idxs"][0]]["val_e"], dmap[str(x["val_first"] if is3 else x["stale_vals"][0])], prepend_bos=True) for x in lst]
            pm = [g1_mod.locate_char_span_token(gtok, x["prompt"], x["spans"][x["k_mid"]]["val_s"], x["spans"][x["k_mid"]]["val_e"], dmap[str(x["val_mid"])], prepend_bos=True) for x in lst] if is3 else None
            res[tag] = g1_mod.run_full_280head_screen(m_obj, lm_obj, ids_r, pn, pf, pm, dev, batch_size=8)
        res["pooled_py"] = {
            k: 0.5 * (res["s2a_py_nr"][k] + res["s3a_py_nr"][k])
            for k in ("either", "newest", "first", "mid", "other")
        }
        return res

    chat_raw_scr = _screen_py_raw(m_it, lm_it)

    # --- M2a: Judge, format twins (5 registered distinct-fault cells + scope_V2 companion) ---
    print("\n[M2a] Running format-twin activation swaps across 5 depths x 2 sites...", flush=True)
    m2a_specs = [
        ("s3a:table_rows_not_recent", "primary", False, "ending_also_changes"),
        ("s3a:table_rows_recent", "primary", False, "ending_also_changes"),
        ("scope_V1:py_nocmt", "primary", True, "clean_format_read"),
        ("c2:lookup_3assign:A3", "primary", True, "clean_format_read"),
        ("s3a:kv_log_not_recent", "raw", True, "clean_format_read"),
        ("scope_V2:py_nocmt", "primary", False, "companion_scope_v2"),
    ]
    twin_cells = g1e_mod.build_all_twin_cells()
    rng_rand = np.random.default_rng(SEED_M2_RAND)
    m2a_res: dict[str, Any] = {}

    for cn, fm, is_clean, role in m2a_specs:
        tc = twin_cells[cn]
        enc_fn = g1_mod.encode_primary if fm == "primary" else g1_mod.encode_raw
        o_ids_all = [enc_fn(gtok, p) for p in tc["other_prompts"]]
        p_ids_all = [enc_fn(gtok, p) for p in tc["prose_prompts"]]
        ans_t_all = np.asarray([dmap[a] for a in tc["ans_strs"]], dtype=np.int64)
        t1_o, _ = gp_mod.eval_fp32_readout_batched(lm_it, W_it, sc_it, o_ids_all, PAD_ID, d10_tids, batch_size=32)
        t1_p, _ = gp_mod.eval_fp32_readout_batched(lm_it, W_it, sc_it, p_ids_all, PAD_ID, d10_tids, batch_size=32)
        split_idx = [i for i in range(len(o_ids_all)) if (t1_p[i] == ans_t_all[i]) and (t1_o[i] != ans_t_all[i])]
        M = len(split_idx)
        if M < 80:
            m2a_res[cn] = {"status": "TOO_FEW_SPLIT_TWINS", "form": fm, "n_split": M, "role": role}
            print(f"  [M2a] {cn} ({fm}): TOO_FEW_SPLIT_TWINS (n={M})", flush=True)
            continue

        o_ids = [o_ids_all[i] for i in split_idx]
        p_ids = [p_ids_all[i] for i in split_idx]
        ans_t = ans_t_all[split_idx]
        ans_ints = [int(tc["ans_strs"][i]) for i in split_idx]
        der = make_derangement(M, ans_ints, SEED_M2_DERANG + len(m2a_res))

        # Matched value-digit token positions (identical distinct digits in both prompts!)
        o_vpos, p_vpos = [], []
        for i in split_idx:
            digs_o = re.findall(r"\d", tc["other_prompts"][i])
            digs_p = re.findall(r"\d", tc["prose_prompts"][i])
            assert set(digs_o) == set(digs_p) and len(digs_o) == len(set(digs_o)), f"Digit mismatch on {cn}[{i}]"
            o_vpos.append(find_digit_positions_in_ids(o_ids_all[i], digs_o, dmap))
            p_vpos.append(find_digit_positions_in_ids(p_ids_all[i], digs_o, dmap))
        o_apos = [[len(s) - 1] for s in o_ids]
        p_apos = [[len(s) - 1] for s in p_ids]

        # Capture source & dst residuals once across all 5 depths
        p_val_h = capture_residuals_at_depths(lm_it, layers_it, p_ids, PATCH_DEPTHS, p_vpos, dev)
        o_val_h = capture_residuals_at_depths(lm_it, layers_it, o_ids, PATCH_DEPTHS, o_vpos, dev)
        p_ans_h = capture_residuals_at_depths(lm_it, layers_it, p_ids, PATCH_DEPTHS, p_apos, dev)
        o_ans_h = capture_residuals_at_depths(lm_it, layers_it, o_ids, PATCH_DEPTHS, o_apos, dev)

        depth_tbl: dict[str, Any] = {}
        for dp in PATCH_DEPTHS:
            # (i) value tokens
            # Note: same-layout donor may have different K_i (6 vs 7 in s3a) -> match min length or pad from same K
            t_vp = float((eval_patched_top1(lm_it, layers_it, W_it, sc_it, o_ids, dp, o_vpos, p_val_h[dp], dev) == ans_t).mean())
            ctrl_v_vecs = []
            for ii in range(M):
                jj = der[ii]
                ki = len(o_vpos[ii])
                # Prefer same K_i donor for exact 1-to-1 value positions
                if len(o_vpos[jj]) != ki:
                    cands = [u for u in range(M) if u != ii and len(o_vpos[u]) == ki and ans_ints[u] != ans_ints[ii]]
                    jj = cands[ii % len(cands)] if cands else jj
                ctrl_v_vecs.append(o_val_h[dp][jj][:ki])
            t_vc = float((eval_patched_top1(lm_it, layers_it, W_it, sc_it, o_ids, dp, o_vpos, ctrl_v_vecs, dev) == ans_t).mean())
            rv_rates = []
            for _r in range(N_RAND_PUSHES):
                rvecs = []
                for ii in range(M):
                    dst_v = o_val_h[dp][ii].float()
                    diff_n = (p_val_h[dp][ii].float() - dst_v).norm(dim=-1, keepdim=True)
                    g = torch.from_numpy(rng_rand.standard_normal(dst_v.shape).astype(np.float32))
                    g = g / (g.norm(dim=-1, keepdim=True) + 1e-9) * diff_n
                    rvecs.append((dst_v + g).to(torch.bfloat16))
                rv_rates.append(float((eval_patched_top1(lm_it, layers_it, W_it, sc_it, o_ids, dp, o_vpos, rvecs, dev) == ans_t).mean()))

            # (ii) answer position
            t_ap = float((eval_patched_top1(lm_it, layers_it, W_it, sc_it, o_ids, dp, o_apos, p_ans_h[dp], dev) == ans_t).mean())
            ctrl_a_vecs = [o_ans_h[dp][der[ii]] for ii in range(M)]
            t_ac = float((eval_patched_top1(lm_it, layers_it, W_it, sc_it, o_ids, dp, o_apos, ctrl_a_vecs, dev) == ans_t).mean())
            ra_rates = []
            for _r in range(N_RAND_PUSHES):
                rvecs = []
                for ii in range(M):
                    dst_v = o_ans_h[dp][ii].float()
                    diff_n = (p_ans_h[dp][ii].float() - dst_v).norm(dim=-1, keepdim=True)
                    g = torch.from_numpy(rng_rand.standard_normal(dst_v.shape).astype(np.float32))
                    g = g / (g.norm(dim=-1, keepdim=True) + 1e-9) * diff_n
                    rvecs.append((dst_v + g).to(torch.bfloat16))
                ra_rates.append(float((eval_patched_top1(lm_it, layers_it, W_it, sc_it, o_ids, dp, o_apos, rvecs, dev) == ans_t).mean()))

            depth_tbl[f"L{dp}"] = {
                "value_lines": {
                    "swap_turn": round(t_vp, 5), "ctrl_same_layout": round(t_vc, 5),
                    "net_vs_ctrl": round(t_vp - t_vc, 5),
                    "rand5_mean": round(float(np.mean(rv_rates)), 5),
                },
                "answer_pos": {
                    "swap_turn": round(t_ap, 5), "ctrl_same_layout": round(t_ac, 5),
                    "net_vs_ctrl": round(t_ap - t_ac, 5),
                    "rand5_mean": round(float(np.mean(ra_rates)), 5),
                },
            }

        best_val_early = max(depth_tbl[f"L{d}"]["value_lines"]["net_vs_ctrl"] for d in (10, 14, 19, 23))
        best_ans_pre = max(depth_tbl[f"L{d}"]["answer_pos"]["net_vs_ctrl"] for d in (26, 28))
        m2a_res[cn] = {
            "status": "SCORED",
            "form": fm,
            "is_clean_format_read": is_clean,
            "role": role,
            "n_split": M,
            "by_depth": depth_tbl,
            "best_val_early_L10_14_19_net": round(best_val_early, 5),
            "best_ans_pre_chat_own_L26_28_net": round(best_ans_pre, 5),
        }
        print(
            f"  [M2a] {cn:26s} ({fm:7s}, n={M:3d}, {role:19s}) | "
            f"val_net={[round(depth_tbl[f'L{d}']['value_lines']['net_vs_ctrl'], 3) for d in PATCH_DEPTHS]} | "
            f"ans_net={[round(depth_tbl[f'L{d}']['answer_pos']['net_vs_ctrl'], 3) for d in PATCH_DEPTHS]}",
            flush=True,
        )

    # Pooled M2a over registered 5 cells AND over 3 clean format reads (weighted by n_split)
    def _pool_m2a(cell_names: list[str]) -> dict[str, Any]:
        tot_n = sum(m2a_res[c]["n_split"] for c in cell_names)
        bd = {}
        for dp in PATCH_DEPTHS:
            lk = f"L{dp}"
            bd[lk] = {}
            for site in ("value_lines", "answer_pos"):
                sw = sum(m2a_res[c]["n_split"] * m2a_res[c]["by_depth"][lk][site]["swap_turn"] for c in cell_names) / tot_n
                ct = sum(m2a_res[c]["n_split"] * m2a_res[c]["by_depth"][lk][site]["ctrl_same_layout"] for c in cell_names) / tot_n
                rn = sum(m2a_res[c]["n_split"] * m2a_res[c]["by_depth"][lk][site]["rand5_mean"] for c in cell_names) / tot_n
                bd[lk][site] = {"swap_turn": round(sw, 5), "ctrl_same_layout": round(ct, 5), "net_vs_ctrl": round(sw - ct, 5), "rand5_mean": round(rn, 5)}
        return {"cells": cell_names, "total_split_twins": tot_n, "by_depth": bd}

    m2a_reg5 = [c for c, _, _, r in m2a_specs if r != "companion_scope_v2" and m2a_res[c]["status"] == "SCORED"]
    m2a_clean3 = [c for c, _, ic, _ in m2a_specs if ic and m2a_res[c]["status"] == "SCORED"]

    # --- M2b: Judge, wrapper twins (raw <-> primary, exact shared line tokens) ---
    print("\n[M2b] Running wrapper-twin activation swaps across 5 depths x 2 sites...", flush=True)
    m2b_specs = [
        ("c2:lookup_3assign:A3", "raw", "primary",
         [cw_mod.to_form_a3(x["prompt"]) for x in c2["lookup_3assign"]["A"]],
         [str(x["ans_str"]) for x in c2["lookup_3assign"]["A"]]),
        ("scope_V2:py_nocmt", "raw", "primary",
         [sr1_mod.strip_scope_comment_py(x["prompt"]) for x in scope_ev["V2"]["A"]],
         [str(x["ans_str"]) for x in scope_ev["V2"]["A"]]),
        ("c2:compute_inc:A", "primary", "raw",
         [x["prompt"] for x in c2["compute_inc"]["A"]],
         [str(x["ans_str"]) for x in c2["compute_inc"]["A"]]),
    ]
    m2b_res: dict[str, Any] = {}
    for cn, src_fm, dst_fm, raw_prompts, ans_strs in m2b_specs:
        enc_src = g1_mod.encode_raw if src_fm == "raw" else g1_mod.encode_primary
        enc_dst = g1_mod.encode_raw if dst_fm == "raw" else g1_mod.encode_primary
        s_ids_all = [enc_src(gtok, p) for p in raw_prompts]
        d_ids_all = [enc_dst(gtok, p) for p in raw_prompts]
        ans_t_all = np.asarray([dmap[a] for a in ans_strs], dtype=np.int64)
        t1_s, _ = gp_mod.eval_fp32_readout_batched(lm_it, W_it, sc_it, s_ids_all, PAD_ID, d10_tids, batch_size=32)
        t1_d, _ = gp_mod.eval_fp32_readout_batched(lm_it, W_it, sc_it, d_ids_all, PAD_ID, d10_tids, batch_size=32)
        split_idx = [i for i in range(len(raw_prompts)) if (t1_s[i] == ans_t_all[i]) and (t1_d[i] != ans_t_all[i])]
        M = len(split_idx)
        s_ids = [s_ids_all[i] for i in split_idx]
        d_ids = [d_ids_all[i] for i in split_idx]
        ans_t = ans_t_all[split_idx]
        ans_ints = [int(ans_strs[i]) for i in split_idx]
        der = make_derangement(M, ans_ints, SEED_M2_DERANG + 100 + len(m2b_res))

        s_lpos, d_lpos = [], []
        for i in split_idx:
            if src_fm == "raw":
                pr_idx, pp_idx = find_shared_subseq_indices(s_ids_all[i], d_ids_all[i], raw_prompts[i])
                s_lpos.append(pr_idx); d_lpos.append(pp_idx)
            else:
                pr_idx, pp_idx = find_shared_subseq_indices(d_ids_all[i], s_ids_all[i], raw_prompts[i])
                d_lpos.append(pr_idx); s_lpos.append(pp_idx)
            assert [s_ids_all[i][u] for u in s_lpos[-1]] == [d_ids_all[i][u] for u in d_lpos[-1]]
        s_apos = [[len(s) - 1] for s in s_ids]
        d_apos = [[len(s) - 1] for s in d_ids]

        s_line_h = capture_residuals_at_depths(lm_it, layers_it, s_ids, PATCH_DEPTHS, s_lpos, dev)
        d_line_h = capture_residuals_at_depths(lm_it, layers_it, d_ids, PATCH_DEPTHS, d_lpos, dev)
        s_ans_h = capture_residuals_at_depths(lm_it, layers_it, s_ids, PATCH_DEPTHS, s_apos, dev)
        d_ans_h = capture_residuals_at_depths(lm_it, layers_it, d_ids, PATCH_DEPTHS, d_apos, dev)

        depth_tbl = {}
        for dp in PATCH_DEPTHS:
            t_lp = float((eval_patched_top1(lm_it, layers_it, W_it, sc_it, d_ids, dp, d_lpos, s_line_h[dp], dev) == ans_t).mean())
            # Controls: different item of same cell (both right-form donor and wrong-form donor)
            c_ls_vecs, c_ld_vecs = [], []
            for ii in range(M):
                ki = len(d_lpos[ii])
                jj = der[ii]
                if len(s_lpos[jj]) != ki:
                    cands = [u for u in range(M) if u != ii and len(s_lpos[u]) == ki and ans_ints[u] != ans_ints[ii]]
                    if not cands:
                        cands = [u for u in range(M) if u != ii and len(s_lpos[u]) >= ki]
                    jj = cands[ii % len(cands)] if cands else jj
                if len(s_lpos[jj]) >= ki:
                    c_ls_vecs.append(s_line_h[dp][jj][:ki])
                    c_ld_vecs.append(d_line_h[dp][jj][:ki])
                else:
                    # Fallback truncate dst slice not needed unless short; pad from dst tail
                    pad_k = ki - len(s_lpos[jj])
                    c_ls_vecs.append(torch.cat([s_line_h[dp][jj], d_line_h[dp][ii][-pad_k:]], dim=0))
                    c_ld_vecs.append(torch.cat([d_line_h[dp][jj], d_line_h[dp][ii][-pad_k:]], dim=0))
            t_lc_src = float((eval_patched_top1(lm_it, layers_it, W_it, sc_it, d_ids, dp, d_lpos, c_ls_vecs, dev) == ans_t).mean())
            t_lc_dst = float((eval_patched_top1(lm_it, layers_it, W_it, sc_it, d_ids, dp, d_lpos, c_ld_vecs, dev) == ans_t).mean())

            t_ap = float((eval_patched_top1(lm_it, layers_it, W_it, sc_it, d_ids, dp, d_apos, s_ans_h[dp], dev) == ans_t).mean())
            t_ac_src = float((eval_patched_top1(lm_it, layers_it, W_it, sc_it, d_ids, dp, d_apos, [s_ans_h[dp][der[ii]] for ii in range(M)], dev) == ans_t).mean())
            t_ac_dst = float((eval_patched_top1(lm_it, layers_it, W_it, sc_it, d_ids, dp, d_apos, [d_ans_h[dp][der[ii]] for ii in range(M)], dev) == ans_t).mean())

            depth_tbl[f"L{dp}"] = {
                "shared_lines": {
                    "swap_turn": round(t_lp, 5),
                    "ctrl_diff_item_right_form": round(t_lc_src, 5),
                    "ctrl_diff_item_wrong_form": round(t_lc_dst, 5),
                    "net_vs_right_ctrl": round(t_lp - t_lc_src, 5),
                    "net_vs_wrong_ctrl": round(t_lp - t_lc_dst, 5),
                },
                "answer_pos": {
                    "swap_turn": round(t_ap, 5),
                    "ctrl_diff_item_right_form": round(t_ac_src, 5),
                    "ctrl_diff_item_wrong_form": round(t_ac_dst, 5),
                    "net_vs_right_ctrl": round(t_ap - t_ac_src, 5),
                    "net_vs_wrong_ctrl": round(t_ap - t_ac_dst, 5),
                },
            }
        m2b_res[cn] = {
            "direction": f"{src_fm} -> {dst_fm}",
            "src_acc_all160": round(float((t1_s == ans_t_all).mean()), 5),
            "dst_acc_all160": round(float((t1_d == ans_t_all).mean()), 5),
            "n_split": M,
            "shared_tok_len_min_max": [min(len(x) for x in s_lpos), max(len(x) for x in s_lpos)],
            "by_depth": depth_tbl,
        }
        print(
            f"  [M2b] {cn:24s} ({src_fm}->{dst_fm}, n={M:3d}) | "
            f"line_turn={[round(depth_tbl[f'L{d}']['shared_lines']['swap_turn'], 3) for d in PATCH_DEPTHS]} | "
            f"ans_turn={[round(depth_tbl[f'L{d}']['answer_pos']['swap_turn'], 3) for d in PATCH_DEPTHS]}",
            flush=True,
        )

    # --- M3: Wording depth (80 prose look-up items asking for lowercase number word, primary form) ---
    print("\n[M3] Running wording-depth layerwise word-vs-digit check (n=80, primary form)...", flush=True)
    m3_raw_ds = gc_mod.pa_mod.generate_three_assign_dataset(seed=SEED_M3_WORDING, n_per_cell=80)
    m3_items = [x for x in m3_raw_ds if x["layout"] == "prose_ledger" and not x["is_recent"]]
    assert len(m3_items) == 80
    m3_ids = []
    hh_m3 = hashlib.sha256()
    for x in m3_items:
        p_body = x["prompt"].rstrip()
        txt = str(
            gtok.apply_chat_template(
                [{"role": "user", "content": M3_USER_PREFIX + p_body}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        ) + "Answer:"  # STEM_NOSPACE: Gemma-4 word tokens absorb leading space (" one".." nine")
        ids = [int(t) for t in gtok.encode(txt, add_special_tokens=False)]
        assert ids[0] == BOS_ID and ids[1] != BOS_ID
        w_str = " " + NUM_WORDS_1_TO_9[int(x["ans_val"])]
        wtid = word_sp_tid[int(x["ans_val"])]
        assert [int(t) for t in gtok.encode(txt + w_str, add_special_tokens=False)] == ids + [wtid]
        m3_ids.append(ids)
        hh_m3.update(bytes(f"{ids}|{wtid}\n", "utf-8"))

    t1_m3, _ = gp_mod.eval_fp32_readout_batched(lm_it, W_it, sc_it, m3_ids, PAD_ID, list(word_sp_tid.values()), batch_size=32)
    ans_wtids = np.asarray([word_sp_tid[int(x["ans_val"])] for x in m3_items], dtype=np.int64)
    ans_dtids = np.asarray([dmap[str(x["ans_val"])] for x in m3_items], dtype=np.int64)
    ans_btids = np.asarray([word_bare_tid[int(x["ans_val"])] for x in m3_items], dtype=np.int64)
    ok_m3 = t1_m3 == ans_wtids
    acc_m3 = float(ok_m3.mean())
    acc_m3_digit = float((t1_m3 == ans_dtids).mean())
    print(f"  [M3] acc_word={acc_m3:.5f} ({int(ok_m3.sum())}/80) | said_digit={acc_m3_digit:.5f}", flush=True)

    m3_res: dict[str, Any] = {
        "n_items": 80,
        "seed": SEED_M3_WORDING,
        "prompt_form": "primary with STEM_NOSPACE='Answer:' (Gemma-4 word tokens ' one'..' nine' are single tokens absorbing leading space)",
        "word_sp_token_ids": {str(k): v for k, v in word_sp_tid.items()},
        "word_bare_token_ids": {str(k): v for k, v in word_bare_tid.items()},
        "tokenized_sha256": hh_m3.hexdigest(),
        "acc_word_exact": round(acc_m3, 5),
        "n_correct": int(ok_m3.sum()),
        "said_digit_rate": round(acc_m3_digit, 5),
        "eligible_ge_080": bool(acc_m3 >= 0.80 - 1e-12),
    }
    if acc_m3 >= 0.80 - 1e-12:
        H_m3 = g1_mod.capture_layer_residuals_gemma(lm_it, layers_it, m3_ids, dev, batch_size=32)  # [35, 80, D]
        nw = norm_it.weight.detach().float().cpu().numpy()
        neps = float(getattr(norm_it, "eps", getattr(norm_it, "variance_epsilon", 1e-6)))
        W_wsp = W_it.index_select(0, torch.tensor([word_sp_tid[d] for d in range(1, 10)], device=dev)).float().cpu().numpy()
        W_wba = W_it.index_select(0, torch.tensor([word_bare_tid[d] for d in range(1, 10)], device=dev)).float().cpu().numpy()
        W_dig = W_it.index_select(0, torch.tensor([dmap[str(d)] for d in range(1, 10)], device=dev)).float().cpu().numpy()
        y_idx = np.asarray([int(x["ans_val"]) - 1 for x in m3_items], dtype=np.int64)
        c_idx = np.nonzero(ok_m3)[0]
        sh_sp, sh_max = [], []
        mean_diff_sp = []
        for li in range(35):
            X = H_m3[li, c_idx, :]
            ir = 1.0 / np.sqrt(np.mean(X * X, axis=-1, keepdims=True) + neps)
            Xn = X * ir * nw[None, :]
            lw_sp = (Xn @ W_wsp.T)[np.arange(len(c_idx)), y_idx[c_idx]]
            lw_ba = (Xn @ W_wba.T)[np.arange(len(c_idx)), y_idx[c_idx]]
            ld = (Xn @ W_dig.T)[np.arange(len(c_idx)), y_idx[c_idx]]
            sh_sp.append(round(float((lw_sp > ld).mean()), 5))
            sh_max.append(round(float((np.maximum(lw_sp, lw_ba) > ld).mean()), 5))
            mean_diff_sp.append(round(float((lw_sp - ld).mean()), 4))
        m3_res["by_layer_share_word_sp_gt_digit"] = sh_sp
        m3_res["by_layer_share_word_max_gt_digit"] = sh_max
        m3_res["by_layer_mean_logit_word_sp_minus_digit"] = mean_diff_sp
        m3_res["switch_word_sp"] = find_lasting_switch(sh_sp)
        m3_res["switch_word_max_sp_bare"] = find_lasting_switch(sh_max)
        print(f"  [M3 SWITCH] sp={m3_res['switch_word_sp']} | max={m3_res['switch_word_max_sp_bare']['lasting_switch_layer']}", flush=True)

    # STRICT GPU UNLOAD before loading -Base!
    del m_it, lm_it, layers_it, norm_it, h_it, W_it, W_d10_it
    gc.collect()
    torch.cuda.empty_cache()
    assert torch.cuda.memory_allocated() < 128 * 1024 * 1024, torch.cuda.memory_allocated()
    print(f"\n[UNLOADED chat model cleanly: {torch.cuda.memory_allocated()/1e6:.2f} MB residual]", flush=True)

    # --- MODEL 2/2: google/gemma-4-E2B (-Base) forward-only 280-head raw screen for M1(c) ---
    print(f"[MODEL 2/2] Loading google/gemma-4-E2B@{REV_E2B_BASE[:12]} (-Base M1 look-back)...", flush=True)
    m_b, lm_b, _lb, _nb, h_b, _sb = gc_mod.load_base_model(snap_base, "gemma4")
    for p in m_b.parameters():
        p.requires_grad_(False)
    m_b.eval()
    base_raw_scr = _screen_py_raw(m_b, lm_b)
    del m_b, lm_b, _lb, _nb, h_b
    gc.collect()
    torch.cuda.empty_cache()

    m1_lookback: dict[str, Any] = {}
    for tag in ("s2a_py_nr", "s3a_py_nr", "pooled_py"):
        rows = {}
        bs, cs = base_raw_scr[tag], chat_raw_scr[tag]
        for li, hi in M1_LOOKBACK_HEADS:
            hnm = f"L{li}H{hi}"
            br = g1f_mod.compute_exact_rank(bs["either"], li, hi)
            cr = g1f_mod.compute_exact_rank(cs["either"], li, hi)
            rows[hnm] = {
                "is_full_attn": li in SPECIAL_SET,
                "base_raw": {
                    "rank": br, "either": round(float(bs["either"][li, hi]), 5),
                    "newest": round(float(bs["newest"][li, hi]), 5),
                    "first": round(float(bs["first"][li, hi]), 5),
                    "mid": round(float(bs["mid"][li, hi]), 5),
                },
                "chat_raw": {
                    "rank": cr, "either": round(float(cs["either"][li, hi]), 5),
                    "newest": round(float(cs["newest"][li, hi]), 5),
                    "first": round(float(cs["first"][li, hi]), 5),
                    "mid": round(float(cs["mid"][li, hi]), 5),
                },
                "d_either_chat_minus_base": round(float(cs["either"][li, hi] - bs["either"][li, hi]), 5),
                "d_rank_base_minus_chat": br - cr,
            }
        m1_lookback[tag] = {
            "heads": rows,
            "base_raw_top10": g1f_mod.topk_heads_from_matrices(bs["either"], bs["newest"], bs["first"], k=10),
            "chat_raw_top10": g1f_mod.topk_heads_from_matrices(cs["either"], cs["newest"], cs["first"], k=10),
        }
    print("[M1(c) DONE] -Base vs chat raw ranks (pooled_py):", flush=True)
    for li, hi in M1_LOOKBACK_HEADS:
        rw = m1_lookback["pooled_py"]["heads"][f"L{li}H{hi}"]
        print(f"  L{li}H{hi}: base rk={rw['base_raw']['rank']:3d} ({rw['base_raw']['either']:.4f}) -> "
              f"chat rk={rw['chat_raw']['rank']:3d} ({rw['chat_raw']['either']:.4f}) "
              f"d_either={rw['d_either_chat_minus_base']:+.4f}", flush=True)

    report = {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_G1G_MAP_CHECKS_M1_M2A_M2B_M3",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~09:35 PT & ~10:10 PT Sec 4) (paper agent), Phase G1(g)",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "model_base_ref": f"google/gemma-4-E2B@{REV_E2B_BASE}",
        "special_full_attn_layers": list(SPECIAL_LAYERS),
        "chat_own_3": [f"L{l}H{h}" for l, h in CHAT_OWN_3],
        "base_heads_3": [f"L{l}H{h}" for l, h in BASE_HEADS_3],
        "patch_depths": list(PATCH_DEPTHS),
        "seeds": {"derang": SEED_M2_DERANG, "rand": SEED_M2_RAND, "m3": SEED_M3_WORDING},
        "self_identity_check_L19_exact": True,
        "fp32_readout_note": g1_mod.FP32_NOTE,
        "open_book_disclaimer": g1_mod.OPEN_BOOK_NOTE,
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "M1_home_and_chat_change": {
            "not_blind_from_g1_0e8bbca": {
                "chat_own_on_special_layers": "2/3 (L29H1, L29H5 full; L27H7 sliding)",
                "cos_chat_change_vs_53050c00_Q_only": 0.001680,
                "cos_chat_change_vs_53050c00_CTRL_Q_only": 0.003656,
            },
            "part_a_g1c_readout_jumps": m1_jumps,
            "part_b_direct_push_shares_280heads": m1_push,
            "part_c_base_vs_chat_raw_lookback": m1_lookback,
        },
        "M2a_judge_format_twins": {
            "g1i_table_note": (
                "G1(i) (417ace6) read TABLE_READ_AS_NEW_ROW: the two table_rows swaps change the ending "
                "as well as the format. Clean format reads are scope_V1:py_nocmt (primary), "
                "c2:lookup_3assign:A3 (primary), and s3a:kv_log_not_recent (raw)."
            ),
            "per_cell": m2a_res,
            "pooled_all_5_registered": _pool_m2a(m2a_reg5),
            "pooled_3_clean_format_reads": _pool_m2a(m2a_clean3),
        },
        "M2b_judge_wrapper_twins": m2b_res,
        "M3_wording_depth": m3_res,
        "elapsed_sec": round(time.time() - t_start, 2),
    }

    out_path = Path(args.out)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    print(f"\n[DONE] Saved {out_path} ({out_path.stat().st_size} B, SHA={sha256_file(out_path)}) in {report['elapsed_sec']:.1f}s", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase G1(g): Map checks M1, M2a, M2b, M3 (forward-only)")
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument(
        "--out",
        default=str(
            SCRIPT_DIR.parent
            / "v4_reasoning_unlock"
            / "exploratory_gemma4_e2b_it_g1g_map_checks_report.json"
        ),
    )
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)
