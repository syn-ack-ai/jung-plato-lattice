#!/usr/bin/env python3
"""
Exploratory GPU Addendum (forward-only, ~30s) — AUTHOR'S NOTES 2026-12-06 ~09:40 PT (Item 2) & ~09:55 PT (Items 2a, 3):
  1. FIRST READABLE LAYER addendum on untouched Qwen/Qwen3-0.6B-Base (census_disc 20261247 & census_conf 20261248,
     residual states l=0..28 where l=0 is pre-layer-0 and l=k is post-layer-(k-1), exact chunked fp32 lm_head):
       (a) First layer where full-vocab logit-lens top-1 matches the answer's TOKEN TYPE >= 0.50
           (plus exact family K-class pool membership >= 0.50).
       (b) Cross-form held >= 0.50 reference from committed 034b9d94.
       (c) First layer where logit-lens answer == gold passes 0.50 (exact K-class restricted, union-class, and full-vocab).
       (d) 90% per-item lock-in layer: earliest l such that on >= 90% of items, pred[i, l'] == pred[i, 28]
           for ALL l' in [l, 28] (both exact K-class restricted and full-vocab).
     Reported pooled AND per form (A and B separately).
  2. LOST AFTER THE CHOOSERS (~09:55 PT Item 3, forward-only on census_conf 20261248 primary + census_disc 20261247):
     Arms: untouched, TASK s101-s103 (+ 3-seed mean), AIM_s101, S2_L19_KV2_s101, CONTROL s101-s103 (+ 3-seed mean).
     Per arm, per family (12), per form (A, B, pooled):
       - Exact K-class restricted fp32 logit lens at states l=22 (post-L21) through l=28 (post-L27 / final).
         (Also logs l=23 post-L22 sensitivity and compute_inc 10-digit restricted so init_x='1' is included!)
       - Counts & shares: right-to-right (RR), right-to-wrong (RW, lost late), wrong-to-right (WR, rescued late),
         wrong-to-wrong (WW).
       - For lost-late (RW) items: last-exit flip layer histogram over L23..L28 (plus first-exit after L22),
         and what replaces the right answer at L28: named competitor vs other.
       - Readings (~09:55 PT Item 3):
           * LATE_LOSS if RW_share >= 0.15 AND RW_count >= 3 * WR_count; else NO_LATE_LOSS.
           * Repaired models: REPAIR_REMOVES_LATE_LOSS if RW_share < 0.03.
       - Author prediction (registered before scoring): LATE_LOSS on lookup_2assign Form A,
         flips concentrated at L23..L27, and none (< 0.03) in the repaired models.

Zero prompt/completion text stored. Zero PII. Offline local_files_only=True. bf16, TF32 OFF.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
EXPECTED_SHAS = {
    "census_disc_20261247": "a06ea7eff906860d",
    "census_conf_20261248": "07c3add06e68ab54",
}

DIGIT_FAMILIES = {
    "lookup_2assign", "lookup_3assign", "alias_chain", "dict_lookup",
    "list_indexing", "func_arg_binding", "var_shadowing", "instruction_override", "compute_inc",
}
LOWER_WORD_FAMILIES = {"entity_in_box", "latest_status"}
CAP_NAME_FAMILIES = {"pronoun_reference"}

DELTA_SPECS = (
    ("TASK_s101", "delta_TASK_s101.pt"),
    ("TASK_s102", "delta_TASK_s102.pt"),
    ("TASK_s103", "delta_TASK_s103.pt"),
    ("AIM_s101", "delta_AIM_s101.pt"),
    ("S2_L19_KV2_s101", "delta_S2_L19_KV2_s101.pt"),
    ("CONTROL_s101", "delta_CONTROL_s101.pt"),
    ("CONTROL_s102", "delta_CONTROL_s102.pt"),
    ("CONTROL_s103", "delta_CONTROL_s103.pt"),
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def build_token_type_masks(tok: Any, vocab_size: int) -> dict[str, np.ndarray]:
    """Precompute boolean lookup masks over token IDs for each family's answer token type."""
    is_digit_exact = np.zeros(vocab_size, dtype=bool)
    is_digit_strip = np.zeros(vocab_size, dtype=bool)
    is_lead_lower_word = np.zeros(vocab_size, dtype=bool)
    is_lead_cap_name = np.zeros(vocab_size, dtype=bool)
    for d in range(10):
        ids = tok.encode(str(d), add_special_tokens=False)
        if len(ids) == 1 and ids[0] < vocab_size:
            is_digit_exact[ids[0]] = True
    for tid in range(min(vocab_size, len(tok))):
        s = tok.decode([tid], skip_special_tokens=False)
        st = s.strip()
        if len(st) == 1 and st in "0123456789" and s.isascii():
            is_digit_strip[tid] = True
        if s.startswith(" ") and len(s) >= 2 and s[1:].isascii() and s[1:].isalpha():
            body = s[1:]
            if body.islower():
                is_lead_lower_word[tid] = True
            elif body[0].isupper() and (len(body) == 1 or body[1:].islower()):
                is_lead_cap_name[tid] = True
    return {
        "digit_exact": is_digit_exact,
        "digit_strip": is_digit_strip,
        "lead_lower_word": is_lead_lower_word,
        "lead_cap_name": is_lead_cap_name,
    }


def compute_lock_in_curve(preds: np.ndarray, threshold: float = 0.90) -> tuple[int, list[float]]:
    """
    preds: [L, N] int array across states l=0..L-1 (final state = L-1).
    Returns earliest l such that mean_i(all_{l' >= l} preds[l', i] == preds[L-1, i]) >= threshold,
    plus full per-state lock-in share curve.
    """
    L, N = preds.shape
    fin = preds[L - 1]
    eq = (preds == fin[None, :])  # [L, N]
    # Suffix all: locked[l, i] = True iff eq[l', i] True for all l' in [l, L-1]
    locked = np.empty_like(eq)
    locked[L - 1] = True
    for l in range(L - 2, -1, -1):
        locked[l] = locked[l + 1] & eq[l]
    curve = [round(float(locked[l].mean()), 5) for l in range(L)]
    first_l = next((l for l, v in enumerate(curve) if v >= threshold), L - 1)
    return int(first_l), curve


def classify_late_loss(rw: int, wr: int, n: int) -> dict[str, Any]:
    rw_sh = rw / float(n)
    wr_sh = wr / float(n)
    is_late = (rw_sh >= 0.15) and (rw >= 3 * wr)
    return {
        "reading": "LATE_LOSS" if is_late else "NO_LATE_LOSS",
        "repair_removes_late_loss": bool(rw_sh < 0.03),
        "ratio_rw_to_wr": round(rw / float(wr), 3) if wr > 0 else (float("inf") if rw > 0 else 0.0),
    }


def summarize_late_loss_slice(
    preds_l22_to_l28: np.ndarray,  # [7, N] predicted token IDs at states 22..28
    ans_tids: np.ndarray,          # [N]
    comp_tids: np.ndarray,         # [N]
    start_state: int = 22,
) -> dict[str, Any]:
    """Summarize transition from state `start_state` (index 0) to final state 28 (index -1)."""
    n = len(ans_tids)
    ok0 = (preds_l22_to_l28[0] == ans_tids)
    okf = (preds_l22_to_l28[-1] == ans_tids)
    rr = int((ok0 & okf).sum())
    rw_mask = ok0 & (~okf)
    rw = int(rw_mask.sum())
    wr = int(((~ok0) & okf).sum())
    ww = int(((~ok0) & (~okf)).sum())
    assert rr + rw + wr + ww == n

    n_states = preds_l22_to_l28.shape[0]
    last_flip_hist = {f"L{start_state + k}": 0 for k in range(1, n_states)}
    first_flip_hist = {f"L{start_state + k}": 0 for k in range(1, n_states)}
    repl_comp = 0
    repl_other = 0
    for i in np.where(rw_mask)[0].tolist():
        seq_ok = (preds_l22_to_l28[:, i] == ans_tids[i])
        # First exit after start_state
        k_first = next(k for k in range(1, n_states) if not seq_ok[k])
        first_flip_hist[f"L{start_state + k_first}"] += 1
        # Last exit before staying wrong through L28
        last_true = max(k for k in range(n_states - 1) if seq_ok[k])
        last_flip_hist[f"L{start_state + last_true + 1}"] += 1
        if int(preds_l22_to_l28[-1, i]) == int(comp_tids[i]):
            repl_comp += 1
        else:
            repl_other += 1

    cls = classify_late_loss(rw, wr, n)
    ratio_val = None if (cls["ratio_rw_to_wr"] == float("inf")) else cls["ratio_rw_to_wr"]
    return {
        "n": n,
        "start_state": start_state,
        "end_state": start_state + n_states - 1,
        "acc_start": round(float(ok0.mean()), 5),
        "acc_end": round(float(okf.mean()), 5),
        "delta_end_minus_start": round(float(okf.mean() - ok0.mean()), 5),
        "counts": {"RR": rr, "RW_lost_late": rw, "WR_rescued_late": wr, "WW": ww},
        "shares": {
            "RR": round(rr / float(n), 5),
            "RW_lost_late": round(rw / float(n), 5),
            "WR_rescued_late": round(wr / float(n), 5),
            "WW": round(ww / float(n), 5),
        },
        "reading": cls["reading"],
        "repair_removes_late_loss": cls["repair_removes_late_loss"],
        "ratio_rw_to_wr": ratio_val,
        "ratio_rw_to_wr_is_inf": bool(rw > 0 and wr == 0),
        "lost_late_last_exit_layer_hist": last_flip_hist,
        "lost_late_first_exit_layer_hist": first_flip_hist,
        "lost_late_replacement_at_L28": {
            "competitor_count": repl_comp,
            "other_count": repl_other,
            "competitor_share_of_rw": round(repl_comp / float(rw), 5) if rw > 0 else None,
            "other_share_of_rw": round(repl_other / float(rw), 5) if rw > 0 else None,
        },
    }


def extract_logit_lens_states(
    model: Any,
    id_lists: list[list[int]],
    pad_id: int,
    batch_size: int,
    state_ids: list[int],
    all_class_tids: list[int],
    want_full_vocab: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Exact chunked fp32 logit lens at t_read for residual states in `state_ids` (0=pre-L0, k=post-L(k-1)).
    Returns:
      cls_logits: [len(state_ids), N, len(all_class_tids)] float32
      full_top1:  [len(state_ids), N] int32 if want_full_vocab else None
    """
    import torch

    layers = model.model.layers
    norm = model.model.norm
    W = model.lm_head.weight
    bias = model.lm_head.bias
    V_tot = W.shape[0]
    N = len(id_lists)
    state_ids = sorted(set(state_ids))
    st_to_pos = {s: i for i, s in enumerate(state_ids)}
    cls_t = torch.tensor(all_class_tids, dtype=torch.long, device="cuda")
    W_cls_f = W.index_select(0, cls_t).float().T.contiguous()  # [D, C]
    b_cls_f = bias.index_select(0, cls_t).float() if bias is not None else None

    cls_logits = np.empty((len(state_ids), N, len(all_class_tids)), dtype=np.float32)
    full_top1 = np.empty((len(state_ids), N), dtype=np.int32) if want_full_vocab else None

    order = sorted(range(N), key=lambda i: len(id_lists[i]))
    cur_bidxs: list[int] = []
    cur_last: Any = None

    def _project_and_store(st_idx: int, v: Any) -> None:
        si = st_to_pos[st_idx]
        vn_f = norm(v).float()
        c_lg = torch.matmul(vn_f, W_cls_f)
        if b_cls_f is not None:
            c_lg = c_lg + b_cls_f
        cls_logits[si, cur_bidxs] = c_lg.cpu().numpy()
        if want_full_vocab and full_top1 is not None:
            best_v = torch.full((vn_f.shape[0],), float("-inf"), dtype=torch.float32, device=vn_f.device)
            best_i = torch.zeros((vn_f.shape[0],), dtype=torch.long, device=vn_f.device)
            for v0 in range(0, V_tot, 32768):
                v1 = min(V_tot, v0 + 32768)
                sub = torch.matmul(vn_f, W[v0:v1].float().T)
                if bias is not None:
                    sub = sub + bias[v0:v1].float()
                mv, mi = sub.max(dim=-1)
                upd = mv > best_v
                best_v = torch.where(upd, mv, best_v)
                best_i = torch.where(upd, mi + v0, best_i)
            full_top1[si, cur_bidxs] = best_i.cpu().numpy().astype(np.int32)

    hooks = []
    if 0 in st_to_pos:
        def _pre0(_m, args):
            hs = args[0].detach()
            v = hs[torch.arange(hs.shape[0], device=hs.device), cur_last]
            _project_and_store(0, v)
        hooks.append(layers[0].register_forward_pre_hook(_pre0))

    for s in state_ids:
        if s >= 1:
            li = s - 1
            def _make_post(st_val: int):
                def _post(_m, _i, o):
                    hs = (o[0] if isinstance(o, tuple) else o).detach()
                    v = hs[torch.arange(hs.shape[0], device=hs.device), cur_last]
                    _project_and_store(st_val, v)
                return _post
            hooks.append(layers[li].register_forward_hook(_make_post(s)))

    try:
        with torch.inference_mode():
            for s0 in range(0, N, batch_size):
                bidxs = order[s0 : s0 + batch_size]
                lens = [len(id_lists[i]) for i in bidxs]
                max_l = max(lens)
                inp = torch.full((len(bidxs), max_l), pad_id, dtype=torch.long, device="cuda")
                msk = torch.zeros((len(bidxs), max_l), dtype=torch.long, device="cuda")
                for bi, oi in enumerate(bidxs):
                    ln = len(id_lists[oi])
                    inp[bi, :ln] = torch.tensor(id_lists[oi], dtype=torch.long, device="cuda")
                    msk[bi, :ln] = 1
                cur_bidxs = bidxs
                cur_last = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device="cuda")
                _ = model.model(input_ids=inp, attention_mask=msk, use_cache=False)
    finally:
        for hh in hooks:
            hh.remove()
    return cls_logits, full_top1


def mode_self_test() -> None:
    t0 = time.time()
    # Test lock-in curve
    preds = np.array([
        [1, 8, 3, 4, 5, 6, 7, 8, 9, 0],
        [9, 2, 3, 4, 5, 6, 7, 8, 9, 0],  # 9/10 stay equal to final (idx 0 bounces later)
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 0],  # 10/10 equal from here on
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 0],
    ], dtype=np.int32)
    fl, curve = compute_lock_in_curve(preds, 0.90)
    assert fl == 1 and curve == [0.8, 0.9, 1.0, 1.0], f"Bad lock-in: {fl}, {curve}"
    # Test late loss classification & flip histograms
    ans = np.array([1] * 20, dtype=np.int32)
    comp = np.array([2] * 20, dtype=np.int32)
    seq = np.ones((7, 20), dtype=np.int32)
    # 4 RW items (20% >= 15%), 1 WR item (5%, 4 >= 3*1 -> LATE_LOSS)
    seq[1:, 0] = 2      # flips at L23 to comp
    seq[2:, 1] = 2      # flips at L24 to comp
    seq[3:, 2] = 9      # flips at L25 to other
    seq[1, 3] = 9; seq[2, 3] = 1; seq[4:, 3] = 2  # first exit L23, last exit L26 -> comp
    seq[0, 4] = 2       # WR item
    res = summarize_late_loss_slice(seq, ans, comp, start_state=22)
    assert res["reading"] == "LATE_LOSS" and not res["repair_removes_late_loss"]
    assert res["counts"] == {"RR": 15, "RW_lost_late": 4, "WR_rescued_late": 1, "WW": 0}
    assert res["lost_late_last_exit_layer_hist"]["L26"] == 1
    assert res["lost_late_first_exit_layer_hist"]["L23"] == 2
    assert res["lost_late_replacement_at_L28"]["competitor_count"] == 3
    assert res["lost_late_replacement_at_L28"]["other_count"] == 1
    assert classify_late_loss(0, 0, 100)["repair_removes_late_loss"] is True
    assert classify_late_loss(3, 0, 100)["repair_removes_late_loss"] is False
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": sha256_file(Path(__file__)),
        "elapsed_sec": round(time.time() - t0, 3),
    }))


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()

    hf_hub = Path(args.hf_hub_dir)
    delta_dir = Path(args.delta_dir)
    v4_dir = Path(args.v4_dir)
    out_p = Path(args.out_json)

    snap = hf_hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / REV_Q06
    assert snap.is_dir(), f"Missing snapshot {snap}"
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=gc_mod.N_PER_FORM_CENSUS)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=gc_mod.N_PER_FORM_CENSUS)
    sha_d = gc_mod.prompts_sha256([it["prompt"] for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in cd[f][fm]])
    sha_c = gc_mod.prompts_sha256([it["prompt"] for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in cc[f][fm]])
    assert sha_d.startswith(EXPECTED_SHAS["census_disc_20261247"])
    assert sha_c.startswith(EXPECTED_SHAS["census_conf_20261248"])
    print(f"[SHA OK] disc={sha_d[:16]} conf={sha_c[:16]}", flush=True)

    all_cls_strs = set(gc_mod.DIGITS_10)
    for fam in gc_mod.FAMILIES_12:
        all_cls_strs.update(cd[fam]["A"][0]["classes_str"])
    all_class_tids = sorted({int(tok.encode(cs, add_special_tokens=False)[0]) for cs in all_cls_strs})
    all_class_tids_arr = np.array(all_class_tids, dtype=np.int32)
    tid_to_cpos = {tid: i for i, tid in enumerate(all_class_tids)}
    d10_tids = np.array([int(tok.encode(str(dd), add_special_tokens=False)[0]) for dd in range(10)], dtype=np.int32)
    d10_cpos = np.array([tid_to_cpos[int(t)] for t in d10_tids], dtype=np.int64)

    def _pack(sp: dict[str, dict[str, list[dict[str, Any]]]]) -> tuple[list[list[int]], dict[tuple[str, str], tuple[int, int]]]:
        ids: list[list[int]] = []
        sl: dict[tuple[str, str], tuple[int, int]] = {}
        for fam in gc_mod.FAMILIES_12:
            for fm in ("A", "B"):
                s0 = len(ids)
                for it in sp[fam][fm]:
                    ids.append(tok.encode(it["prompt"], add_special_tokens=True))
                sl[(fam, fm)] = (s0, len(ids))
        return ids, sl

    d_ids, d_sl = _pack(cd)
    c_ids, c_sl = _pack(cc)

    base_census_p = v4_dir / "exploratory_gap_census_and_teacher_aim_report.json"
    base_census = json.loads(base_census_p.read_text())

    model = AutoModelForCausalLM.from_pretrained(str(snap), dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    vocab_size = int(model.lm_head.weight.shape[0])
    tt_masks = build_token_type_masks(tok, vocab_size)

    def _fam_type_key(fam: str) -> str:
        if fam in DIGIT_FAMILIES:
            return "digit_exact"
        if fam in LOWER_WORD_FAMILIES:
            return "lead_lower_word"
        if fam in CAP_NAME_FAMILIES:
            return "lead_cap_name"
        raise ValueError(fam)

    # =========================================================================
    # PART 1: FIRST READABLE LAYER (untouched 0.6B, all 29 states 0..28, disc & conf)
    # =========================================================================
    all_29 = list(range(29))
    tx = time.time()
    clg_d_unt, ft1_d_unt = extract_logit_lens_states(model, d_ids, pad_id, args.batch_size, all_29, all_class_tids, want_full_vocab=True)
    clg_c_unt, ft1_c_unt = extract_logit_lens_states(model, c_ids, pad_id, args.batch_size, all_29, all_class_tids, want_full_vocab=True)
    torch.cuda.synchronize()
    print(f"[PART 1] Untouched 0.6B full-vocab+class logit lens (29 states x 7,680 items) in {time.time()-tx:.1f}s (peak={torch.cuda.max_memory_allocated()/1024**3:.2f} GiB)", flush=True)

    first_readable: dict[str, Any] = {}
    for sp_name, sp_data, sl_map, clg, ft1 in [
        ("census_disc_20261247", cd, d_sl, clg_d_unt, ft1_d_unt),
        ("census_conf_20261248", cc, c_sl, clg_c_unt, ft1_c_unt),
    ]:
        sp_out: dict[str, Any] = {}
        for fam in gc_mod.FAMILIES_12:
            cls_tids_f = np.array([int(tok.encode(cs, add_special_tokens=False)[0]) for cs in sp_data[fam]["A"][0]["classes_str"]], dtype=np.int32)
            cls_cpos_f = np.array([tid_to_cpos[int(t)] for t in cls_tids_f], dtype=np.int64)
            in_pool_mask = np.zeros(vocab_size, dtype=bool)
            in_pool_mask[cls_tids_f] = True
            tkey = _fam_type_key(fam)
            tmask = tt_masks[tkey]

            def _slice_first(idxs_slice: list[int], items_list: list[dict[str, Any]]) -> dict[str, Any]:
                ia = np.array(idxs_slice, dtype=np.int64)
                ans_t = np.array([int(tok.encode(it["ans_str"], add_special_tokens=False)[0]) for it in items_list], dtype=np.int32)
                ft = ft1[:, ia]  # [29, N]
                # Exact K-class restricted argmax token IDs [29, N]
                rk_idx = np.argmax(clg[:, ia, :][:, :, cls_cpos_f], axis=2)
                rk_tid = cls_tids_f[rk_idx]
                # Union-class restricted (matches 034b9d94 definition!)
                un_idx = np.argmax(clg[:, ia, :], axis=2)
                un_tid = all_class_tids_arr[un_idx]

                tt_curve = [round(float(tmask[ft[l]].mean()), 5) for l in range(29)]
                pool_curve = [round(float(in_pool_mask[ft[l]].mean()), 5) for l in range(29)]
                rk_curve = [round(float((rk_tid[l] == ans_t).mean()), 5) for l in range(29)]
                un_curve = [round(float((un_tid[l] == ans_t).mean()), 5) for l in range(29)]
                fv_curve = [round(float((ft[l] == ans_t).mean()), 5) for l in range(29)]

                l_tt = next((l for l, v in enumerate(tt_curve) if v >= 0.50), None)
                l_pool = next((l for l, v in enumerate(pool_curve) if v >= 0.50), None)
                l_rk = next((l for l, v in enumerate(rk_curve) if v >= 0.50), None)
                l_un = next((l for l, v in enumerate(un_curve) if v >= 0.50), None)
                l_fv = next((l for l, v in enumerate(fv_curve) if v >= 0.50), None)
                lock_rk, lock_rk_curve = compute_lock_in_curve(rk_tid, 0.90)
                lock_fv, lock_fv_curve = compute_lock_in_curve(ft, 0.90)

                out_s = {
                    "n": len(items_list),
                    "token_type_rule": tkey,
                    "first_token_type_ge_050": l_tt,
                    "first_exact_K_pool_ge_050": l_pool,
                    "first_logitlens_K_restricted_ge_050": l_rk,
                    "first_logitlens_union_ge_050": l_un,
                    "first_logitlens_fullvocab_ge_050": l_fv,
                    "lock_in_90_K_restricted": lock_rk,
                    "lock_in_90_fullvocab": lock_fv,
                    "final_token_type_share": tt_curve[-1],
                    "final_K_restricted_acc": rk_curve[-1],
                    "final_fullvocab_acc": fv_curve[-1],
                    "token_type_by_state": tt_curve,
                    "logitlens_K_restricted_by_state": rk_curve,
                    "logitlens_fullvocab_by_state": fv_curve,
                    "lock_in_K_restricted_by_state": lock_rk_curve,
                    "lock_in_fullvocab_by_state": lock_fv_curve,
                }
                if tkey == "digit_exact":
                    ds_curve = [round(float(tt_masks["digit_strip"][ft[l]].mean()), 5) for l in range(29)]
                    out_s["first_digit_strip_ge_050"] = next((l for l, v in enumerate(ds_curve) if v >= 0.50), None)
                return out_s

            a0, a1 = sl_map[(fam, "A")]; b0, b1 = sl_map[(fam, "B")]
            ref_hb = base_census["per_model_full"]["qwen06b"]["census_discovery"][fam]["held_by_layer"]
            ref_first_held = next((l for l, v in enumerate(ref_hb) if v >= 0.50), None)
            sp_out[fam] = {
                "ref_034b9d94_disc_first_held_ge_050": ref_first_held,
                "pooled": _slice_first(list(range(a0, a1)) + list(range(b0, b1)), sp_data[fam]["A"] + sp_data[fam]["B"]),
                "form_A": _slice_first(list(range(a0, a1)), sp_data[fam]["A"]),
                "form_B": _slice_first(list(range(b0, b1)), sp_data[fam]["B"]),
            }
        first_readable[sp_name] = sp_out
        if sp_name == "census_conf_20261248":
            print("\n=== FIRST READABLE LAYER (Qwen3-0.6B-Base, census_conf 20261248, pooled) ===", flush=True)
            for fam in gc_mod.FAMILIES_12:
                p = sp_out[fam]["pooled"]
                print(
                    f"  {fam:21s} | (a)type>=0.5:{str(p['first_token_type_ge_050']):>4s} (pool:{str(p['first_exact_K_pool_ge_050']):>4s}) "
                    f"| (b)held_d:{str(sp_out[fam]['ref_034b9d94_disc_first_held_ge_050']):>4s} "
                    f"| (c)lensK:{str(p['first_logitlens_K_restricted_ge_050']):>4s} (fv:{str(p['first_logitlens_fullvocab_ge_050']):>4s}) "
                    f"| lock90_K:L{p['lock_in_90_K_restricted']:02d} lock90_fv:L{p['lock_in_90_fullvocab']:02d}",
                    flush=True,
                )

    # =========================================================================
    # PART 2: LOST AFTER THE CHOOSERS (states 22..28, all arms, every family x form!)
    # =========================================================================
    def _eval_late_loss_arm(arm_name: str, clg_d_22_28: np.ndarray, clg_c_22_28: np.ndarray) -> dict[str, Any]:
        out_arm = {}
        for sp_name, sp_data, sl_map, clg_sub in [
            ("census_conf_20261248", cc, c_sl, clg_c_22_28),
            ("census_disc_20261247", cd, d_sl, clg_d_22_28),
        ]:
            sp_res = {}
            for fam in gc_mod.FAMILIES_12:
                cls_tids_f = np.array([int(tok.encode(cs, add_special_tokens=False)[0]) for cs in sp_data[fam]["A"][0]["classes_str"]], dtype=np.int32)
                cls_cpos_f = np.array([tid_to_cpos[int(t)] for t in cls_tids_f], dtype=np.int64)
                a0, a1 = sl_map[(fam, "A")]; b0, b1 = sl_map[(fam, "B")]
                f_res = {}
                for tag, idxs_l, items_l in [
                    ("form_A", list(range(a0, a1)), sp_data[fam]["A"]),
                    ("form_B", list(range(b0, b1)), sp_data[fam]["B"]),
                    ("pooled", list(range(a0, a1)) + list(range(b0, b1)), sp_data[fam]["A"] + sp_data[fam]["B"]),
                ]:
                    ia = np.array(idxs_l, dtype=np.int64)
                    ans_t = np.array([int(tok.encode(it["ans_str"], add_special_tokens=False)[0]) for it in items_l], dtype=np.int32)
                    comp_t = np.array([int(tok.encode(it["comp_str"], add_special_tokens=False)[0]) for it in items_l], dtype=np.int32)
                    pk = cls_tids_f[np.argmax(clg_sub[:, ia, :][:, :, cls_cpos_f], axis=2)]  # [7, N]
                    rec = summarize_late_loss_slice(pk, ans_t, comp_t, start_state=22)
                    rec["start_state_L23_sensitivity_rw_share"] = summarize_late_loss_slice(pk[1:], ans_t, comp_t, start_state=23)["shares"]["RW_lost_late"]
                    if fam == "compute_inc":
                        p10 = d10_tids[np.argmax(clg_sub[:, ia, :][:, :, d10_cpos], axis=2)]
                        rec["restricted_10digits_incl_init1"] = summarize_late_loss_slice(p10, ans_t, comp_t, start_state=22)
                    f_res[tag] = rec
                sp_res[fam] = f_res
            out_arm[sp_name] = sp_res
        return out_arm

    late_loss_arms: dict[str, Any] = {}
    late_loss_arms["untouched"] = _eval_late_loss_arm("untouched", clg_d_unt[22:29], clg_c_unt[22:29])
    del clg_d_unt, ft1_d_unt, clg_c_unt, ft1_c_unt

    st_22_28 = list(range(22, 29))
    for arm_name, dfn in DELTA_SPECS:
        dp = delta_dir / dfn
        assert dp.exists(), f"Missing delta {dp}"
        rt_mod.apply_saved_delta(model, base_sd_cpu, dp)
        tx = time.time()
        cd_sub, _ = extract_logit_lens_states(model, d_ids, pad_id, args.batch_size, st_22_28, all_class_tids, want_full_vocab=False)
        cc_sub, _ = extract_logit_lens_states(model, c_ids, pad_id, args.batch_size, st_22_28, all_class_tids, want_full_vocab=False)
        late_loss_arms[arm_name] = _eval_late_loss_arm(arm_name, cd_sub, cc_sub)
        print(f"  [PART 2] {arm_name:18s} done in {time.time()-tx:.1f}s", flush=True)

    # Restore untouched base cleanly
    model.load_state_dict(base_sd_cpu, strict=True)

    # Aggregate 3-seed means for TASK and CONTROL + print crisp summary on census_conf
    def _mean3_group(prefix: str) -> dict[str, Any]:
        seeds = [f"{prefix}_s101", f"{prefix}_s102", f"{prefix}_s103"]
        out_g = {}
        for sp_name in ("census_conf_20261248", "census_disc_20261247"):
            out_g[sp_name] = {}
            for fam in gc_mod.FAMILIES_12:
                out_g[sp_name][fam] = {}
                for tag in ("form_A", "form_B", "pooled"):
                    recs = [late_loss_arms[sn][sp_name][fam][tag] for sn in seeds]
                    rw_m = float(np.mean([r["shares"]["RW_lost_late"] for r in recs]))
                    wr_m = float(np.mean([r["shares"]["WR_rescued_late"] for r in recs]))
                    rr_m = float(np.mean([r["shares"]["RR"] for r in recs]))
                    ww_m = float(np.mean([r["shares"]["WW"] for r in recs]))
                    out_g[sp_name][fam][tag] = {
                        "mean_acc_L22": round(float(np.mean([r["acc_start"] for r in recs])), 5),
                        "mean_acc_L28": round(float(np.mean([r["acc_end"] for r in recs])), 5),
                        "mean_RR": round(rr_m, 5),
                        "mean_RW_lost_late": round(rw_m, 5),
                        "mean_WR_rescued_late": round(wr_m, 5),
                        "mean_WW": round(ww_m, 5),
                        "mean_reading": "LATE_LOSS" if (rw_m >= 0.15 and rw_m >= 3.0 * wr_m) else "NO_LATE_LOSS",
                        "mean_repair_removes_late_loss": bool(rw_m < 0.03),
                        "per_seed_rw_shares": [r["shares"]["RW_lost_late"] for r in recs],
                    }
        return out_g

    task_m3 = _mean3_group("TASK")
    ctrl_m3 = _mean3_group("CONTROL")

    print("\n=== LOST AFTER THE CHOOSERS (census_conf 20261248, L22 -> L28 exact K-class) ===", flush=True)
    unt_late_cells = []
    for fam in gc_mod.FAMILIES_12:
        for tag in ("form_A", "form_B", "pooled"):
            u = late_loss_arms["untouched"]["census_conf_20261248"][fam][tag]
            tm = task_m3["census_conf_20261248"][fam][tag]
            cm = ctrl_m3["census_conf_20261248"][fam][tag]
            ai = late_loss_arms["AIM_s101"]["census_conf_20261248"][fam][tag]
            s2 = late_loss_arms["S2_L19_KV2_s101"]["census_conf_20261248"][fam][tag]
            if u["reading"] == "LATE_LOSS":
                unt_late_cells.append(f"{fam}/{tag}")
            if u["reading"] == "LATE_LOSS" or fam in ("lookup_2assign", "lookup_3assign", "var_shadowing", "compute_inc", "dict_lookup"):
                print(
                    f"  {fam:21s} {tag:6s} | UNT {u['acc_start']:.3f}->{u['acc_end']:.3f} "
                    f"RW={u['counts']['RW_lost_late']:3d}({u['shares']['RW_lost_late']:.3f}) WR={u['counts']['WR_rescued_late']:3d}({u['shares']['WR_rescued_late']:.3f}) "
                    f"[{u['reading']:12s}] comp={u['lost_late_replacement_at_L28']['competitor_count']} hist={u['lost_late_last_exit_layer_hist']} | "
                    f"TASK_RW={tm['mean_RW_lost_late']:.3f} AIM_RW={ai['shares']['RW_lost_late']:.3f} S2_RW={s2['shares']['RW_lost_late']:.3f} CTRL_RW={cm['mean_RW_lost_late']:.3f}",
                    flush=True,
                )

    u_l2a_conf = late_loss_arms["untouched"]["census_conf_20261248"]["lookup_2assign"]["form_A"]
    t_l2a_conf = task_m3["census_conf_20261248"]["lookup_2assign"]["form_A"]
    u_l2a_disc = late_loss_arms["untouched"]["census_disc_20261247"]["lookup_2assign"]["form_A"]
    t_l2a_disc = task_m3["census_disc_20261247"]["lookup_2assign"]["form_A"]

    rep = {
        "status": "OK",
        "authority_ref": "AUTHOR'S NOTES 2026-12-06 ~09:40 PT (Item 2) & ~09:55 PT (Items 2a, 3)",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "base_census_report_sha256": sha256_file(base_census_p),
        "model_id": "Qwen/Qwen3-0.6B-Base",
        "revision": REV_Q06,
        "dtype": "bfloat16",
        "lm_head_precision": "exact_chunked_fp32",
        "tf32_enabled": False,
        "state_index_convention": "l=0 is pre-layer-0 embedding; l=k (1..28) is post-layer-(k-1) residual stream. Thus L22=post-layer-21, L28=post-layer-27 (final).",
        "prompt_shas_verified": {"census_disc_20261247": sha_d, "census_conf_20261248": sha_c},
        "registered_prediction_0955_item3": {
            "text": "LATE_LOSS on lookup_2assign Form A, flips concentrated at L23..L27, and none (<0.03) in the repaired models.",
            "conf_untouched_lookup_2assign_A_reading": u_l2a_conf["reading"],
            "conf_untouched_lookup_2assign_A_rw_share": u_l2a_conf["shares"]["RW_lost_late"],
            "conf_untouched_lookup_2assign_A_wr_share": u_l2a_conf["shares"]["WR_rescued_late"],
            "conf_untouched_lookup_2assign_A_last_exit_hist": u_l2a_conf["lost_late_last_exit_layer_hist"],
            "conf_task3_lookup_2assign_A_rw_share": t_l2a_conf["mean_RW_lost_late"],
            "conf_task3_removes_late_loss": t_l2a_conf["mean_repair_removes_late_loss"],
            "conf_aim_lookup_2assign_A_rw_share": late_loss_arms["AIM_s101"]["census_conf_20261248"]["lookup_2assign"]["form_A"]["shares"]["RW_lost_late"],
            "conf_s2_lookup_2assign_A_rw_share": late_loss_arms["S2_L19_KV2_s101"]["census_conf_20261248"]["lookup_2assign"]["form_A"]["shares"]["RW_lost_late"],
            "conf_ctrl3_lookup_2assign_A_rw_share": ctrl_m3["census_conf_20261248"]["lookup_2assign"]["form_A"]["mean_RW_lost_late"],
            "disc_untouched_lookup_2assign_A_reading": u_l2a_disc["reading"],
            "disc_untouched_lookup_2assign_A_rw_share": u_l2a_disc["shares"]["RW_lost_late"],
            "disc_task3_lookup_2assign_A_rw_share": t_l2a_disc["mean_RW_lost_late"],
            "all_untouched_conf_late_loss_cells": unt_late_cells,
        },
        "item2_first_readable_layer_untouched_qwen06b": first_readable,
        "item3_lost_after_choosers_by_arm": late_loss_arms,
        "item3_lost_after_choosers_3seed_means": {"TASK": task_m3, "CONTROL": ctrl_m3},
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\n[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={sha256_file(out_p)[:12]}) in {rep['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default="")
    ap.add_argument("--delta-dir", default="")
    ap.add_argument("--v4-dir", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        for k in ("hf_hub_dir", "delta_dir", "v4_dir", "out_json"):
            assert getattr(args, k), f"Missing --{k.replace('_','-')}"
        mode_run(args)


if __name__ == "__main__":
    main()
