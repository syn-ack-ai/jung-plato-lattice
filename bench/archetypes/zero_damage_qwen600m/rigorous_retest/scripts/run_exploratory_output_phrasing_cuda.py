#!/usr/bin/env python3
"""OUTPUT PHRASING ON BASE AND CHAT 0.6B (~20:40 Item 2 & 3 / ~21:05 Item 6 & 7).

Approved direct Author go-ahead (2026-12-06 21:05 PT) to test BOTH:
  1. Qwen/Qwen3-0.6B-Base @ da87bfb608c14b7cf20ba1ce41287e8de496c0cd
  2. Qwen/Qwen3-0.6B (chat sibling) @ c1899de289a04d12100db370d81485cdf75e47ca
     (loaded strictly AFTER unloading -Base! One base model on GPU at a time.)

Few-shot prose look-ups (n=160 not_recent, 1..9 — all 9 digits + 0 = 10/10 have
single-token English number words in both bare and leading-space forms!) where the
prompt holds digits and the answer line gives the number word; same items with
digit answers for comparison.
  (a) CAN IT: word-form accuracy vs digit-form accuracy (n=160).
  (b) WHEN: at t_read, by layer (L0..L27): first layer where RMSNorm logit lens
      ranks the right number word above the right digit; which leads at L21.
  (c) WHERE: zero G3={L21H10,L22H7,L22H8} & D={L22H7,L22H8} & 2 matched random sets;
      mean-ablate attention output of layers 22..27 one layer at a time (t_read & all_pos).
      Report d_acc in word form vs digit form.
  (d) Chat sibling check: verify {L19H4, L19H5, L20H14, L21H8} still choose on
      prose_ledger_nr & python_assign_nr (attention on newest vs first + c10 + zeroing).

Exploratory, forward-only, zero paper/ edits, zero raw text stored in JSON.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402
import run_exploratory_suppressors_cuda as sup_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_BASE = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
REV_CHAT = "c1899de289a04d12100db370d81485cdf75e47ca"
G3_HEADS: tuple[tuple[int, int], ...] = ((21, 10), (22, 7), (22, 8))
D_HEADS: tuple[tuple[int, int], ...] = ((22, 7), (22, 8))
CHOOSERS: tuple[tuple[int, int], ...] = ((19, 4), (19, 5), (20, 14), (21, 8))
HEAD_DIM = 128
NUM_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")

SEED_PHRASING_CTRL = 20261319  # disjoint new seed
SEED_PHRASING_DATA = 20261320  # disjoint new seed for 4-shot demo items

V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
OUT_JSON = V4_DIR / "exploratory_output_phrasing_report.json"

FP32_NOTE = (
    "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; "
    "the bf16 read-out matches on 379 (bs=32)."
)
SELF_REPAIR_NOTE = (
    "Later heads can compensate (self-repair, McDougall et al. 2023), "
    "so zeroing/ablation effects are lower bounds."
)


def default_hf_hub() -> Path:
    return Path.home() / ".cache" / "huggingface" / "hub"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def fmt_h(hs: tuple[tuple[int, int], ...]) -> list[str]:
    return [f"L{li}H{hi}" for li, hi in hs]


def build_g3_controls() -> dict[str, tuple[tuple[int, int], ...]]:
    rng = random.Random(SEED_PHRASING_CTRL)
    p22 = rng.sample([h for h in range(16) if h not in (7, 8, 9)], 4)
    p21 = rng.sample([h for h in range(16) if h not in (8, 10)], 2)
    return {
        "CTRL_G3_a": tuple(sorted([(21, p21[0]), (22, p22[0]), (22, p22[1])])),
        "CTRL_G3_b": tuple(sorted([(21, p21[1]), (22, p22[2]), (22, p22[3])])),
    }


def decide_phrasing_verdict(
    word_acc: float,
    frac_after_l21: float,
    frac_le_l19: float,
) -> dict[str, Any]:
    """Registered ~20:40 Item 2 / ~21:05 Item 6 verdict."""
    if word_acc < 0.50 - 1e-12:
        lbl = "UNTESTABLE_ON_BASE"
    elif frac_after_l21 >= 0.70 - 1e-12:
        lbl = "PHRASING_AFTER_CHOOSE"
    elif frac_le_l19 >= 0.70 - 1e-12:
        lbl = "PHRASING_BEFORE_CHOOSE"
    else:
        lbl = "MIXED"
    return {
        "label": lbl,
        "prediction": "PHRASING_AFTER_CHOOSE",
        "word_acc": round(word_acc, 5),
        "frac_first_word_gt_digit_after_L21": round(frac_after_l21, 5),
        "frac_first_word_gt_digit_le_L19": round(frac_le_l19, 5),
    }


def make_right_padded(batch_ids: list[list[int]], pad_id: int, device: Any) -> tuple[Any, Any, Any]:
    import torch

    bs = len(batch_ids)
    ml = max(len(x) for x in batch_ids)
    inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
    am = torch.zeros((bs, ml), dtype=torch.long, device=device)
    last = torch.empty(bs, dtype=torch.long, device=device)
    for i, seq in enumerate(batch_ids):
        n = len(seq)
        inp[i, :n] = torch.tensor(seq, dtype=torch.long, device=device)
        am[i, :n] = 1
        last[i] = n - 1
    return inp, am, last


def mode_self_test() -> None:
    ct = build_g3_controls()
    assert set(ct["CTRL_G3_a"]).isdisjoint(set(ct["CTRL_G3_b"]))
    assert decide_phrasing_verdict(0.45, 0.90, 0.05)["label"] == "UNTESTABLE_ON_BASE"
    assert decide_phrasing_verdict(0.85, 0.80, 0.10)["label"] == "PHRASING_AFTER_CHOOSE"
    assert decide_phrasing_verdict(0.85, 0.10, 0.75)["label"] == "PHRASING_BEFORE_CHOOSE"
    assert decide_phrasing_verdict(0.85, 0.50, 0.30)["label"] == "MIXED"
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "controls": {k: fmt_h(v) for k, v in ct.items()},
    }))


def strip_trailing_space_answer(prompt: str) -> str:
    return prompt.rstrip(" ")


def eval_single_model(
    tag: str,
    snap: Path,
    use_chat_template: bool,
    demos_raw: list[dict[str, Any]],
    eval_pr: list[dict[str, Any]],
    eval_py: list[dict[str, Any]],
    ctrls: dict[str, tuple[tuple[int, int], ...]],
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    tm0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    # Verify single-token number words & digits
    d_tids = [tok.encode(str(d), add_special_tokens=False) for d in range(10)]
    w_bare = [tok.encode(w, add_special_tokens=False) for w in NUM_WORDS]
    w_sp = [tok.encode(" " + w, add_special_tokens=False) for w in NUM_WORDS]
    w_cap = [tok.encode(w.capitalize(), add_special_tokens=False) for w in NUM_WORDS]
    assert all(len(x) == 1 for x in d_tids + w_bare + w_sp + w_cap)
    d10 = [x[0] for x in d_tids]
    wb10 = [x[0] for x in w_bare]
    ws10 = [x[0] for x in w_sp]
    wc10 = [x[0] for x in w_cap]

    # Build 4-shot prefixes (disjoint demo items from SEED_PHRASING_DATA!)
    demo_word_blocks = []
    demo_dig_blocks = []
    for dm in demos_raw:
        v = int(dm["ans_val"])
        p_body = strip_trailing_space_answer(dm["prompt"])
        demo_word_blocks.append(f"{p_body} {NUM_WORDS[v]}")
        demo_dig_blocks.append(f"{p_body} {v}")
    pfx_word = "Write each final answer as a single lowercase English number word.\n\n" + "\n\n".join(demo_word_blocks) + "\n\n"
    pfx_dig = "Write each final answer as a single digit.\n\n" + "\n\n".join(demo_dig_blocks) + "\n\n"

    # Build prompt token lists for:
    #   word_sp   : pfx_word + body (no trailing space -> single token " three") [Base primary]
    #   word_bare : pfx_word + body + " " (trailing space -> single token "three") [Base companion]
    #   digit     : pfx_dig + body + " " (trailing space -> single token "3")
    #   (and for chat_template: user message with 4-shot demos + enable_thinking=False -> bare word / digit!)
    ans_vals = np.array([int(x["ans_val"]) for x in eval_pr], dtype=np.int64)
    fst_vals = np.array([int(x["stale_vals"][0]) for x in eval_pr], dtype=np.int64)
    N = len(eval_pr)

    def _chat_enc(user_msg: str) -> list[int]:
        s = tok.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return tok.encode(s, add_special_tokens=False)

    modes_spec: dict[str, tuple[list[list[int]], list[int], list[list[int]]]] = {}
    # value: (ids, primary_target_10_tids, accepted_sets_per_digit)
    if use_chat_template:
        ids_cw = [
            _chat_enc(pfx_word + strip_trailing_space_answer(x["prompt"]) + "\nReply with ONLY the single lowercase English number word (one, two, three, four, five, six, seven, eight, or nine).")
            for x in eval_pr
        ]
        ids_cd = [
            _chat_enc(pfx_dig + strip_trailing_space_answer(x["prompt"]) + "\nReply with ONLY the single digit (1-9).")
            for x in eval_pr
        ]
        modes_spec["chat_word"] = (ids_cw, wb10, [[wb10[d], ws10[d], wc10[d]] for d in range(10)])
        modes_spec["chat_digit"] = (ids_cd, d10, [[d10[d]] for d in range(10)])
    # Always also include raw few-shot completion (primary for Base; reference for Chat!)
    ids_w_sp = [tok.encode(pfx_word + strip_trailing_space_answer(x["prompt"]), add_special_tokens=True) for x in eval_pr]
    ids_w_bare = [tok.encode(pfx_word + strip_trailing_space_answer(x["prompt"]) + " ", add_special_tokens=True) for x in eval_pr]
    ids_dig = [tok.encode(pfx_dig + strip_trailing_space_answer(x["prompt"]) + " ", add_special_tokens=True) for x in eval_pr]
    modes_spec["fewshot_word_nospace"] = (ids_w_sp, ws10, [[ws10[d], wb10[d], wc10[d]] for d in range(10)])
    modes_spec["fewshot_word_space"] = (ids_w_bare, wb10, [[wb10[d], ws10[d], wc10[d]] for d in range(10)])
    modes_spec["fewshot_digit"] = (ids_dig, d10, [[d10[d]] for d in range(10)])

    model, lm, layers, norm, lm_head, _ = gc_mod.load_base_model(snap, "qwen3")
    model.eval()
    for lay in layers:
        lay.self_attn.config._attn_implementation = "sdpa"
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    W_lm_f = W_lm.float()
    fn_w = norm.weight.detach().float()
    fn_eps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))
    n_layers = len(layers)
    assert n_layers == 28

    # Startup exact bf16 parity
    with torch.inference_mode():
        k0 = next(iter(modes_spec.keys()))
        pi, pa, pl = make_right_padded(modes_spec[k0][0][:2], pad_id, dev)
        rl = model(input_ids=pi, attention_mask=pa, use_cache=False).logits[torch.arange(2, device=dev), pl, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[torch.arange(2, device=dev), pl, :]
        par_bf16 = float((F.linear(hl, W_lm).float() - rl.float()).abs().max().item())
        assert par_bf16 < 1e-3, f"Parity fail {tag}: {par_bf16}"
    print(f"  [{tag}] STARTUP PARITY OK bf16_max={par_bf16:.6f}", flush=True)

    W_d10 = W_lm_f[d10]
    W_wb10 = W_lm_f[wb10]
    W_ws10 = W_lm_f[ws10]
    W_wc10 = W_lm_f[wc10]

    def eval_acc_and_lens(ids: list[list[int]], prim_t10: list[int], acc_sets: list[list[int]], is_word: bool) -> dict[str, Any]:
        h_layers = np.empty((N, n_layers, 1024), dtype=np.float32) if is_word else None
        preds = np.empty(N, dtype=np.int64)
        cur_sl = (0, 0); cur_l: Any = None
        hks = []
        if is_word:
            for li in range(n_layers):
                def _mk(lii: int):
                    def _hk(_m, _a, out):
                        x = out[0] if isinstance(out, tuple) else out
                        bar = torch.arange(x.shape[0], device=x.device)
                        h_layers[cur_sl[0]:cur_sl[1], lii] = x[bar, cur_l, :].float().cpu().numpy()
                    return _hk
                hks.append(layers[li].register_forward_hook(_mk(li)))
        try:
            with torch.inference_mode():
                for b0 in range(0, N, 32):
                    b1 = min(N, b0 + 32); cur_sl = (b0, b1)
                    inp, am, last = make_right_padded(ids[b0:b1], pad_id, dev)
                    cur_l = last
                    hr = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[torch.arange(b1 - b0, device=dev), last, :].float()
                    preds[b0:b1] = (hr @ W_lm_f.T).argmax(dim=-1).cpu().numpy()
        finally:
            for hk in hks:
                hk.remove()

        exact_ok = np.array([int(preds[i]) == prim_t10[ans_vals[i]] for i in range(N)])
        any_form_ok = np.array([int(preds[i]) in acc_sets[ans_vals[i]] for i in range(N)])
        said_digit = np.array([int(preds[i]) == d10[ans_vals[i]] for i in range(N)])
        said_fst_any = np.array([int(preds[i]) in acc_sets[fst_vals[i]] for i in range(N)])
        out: dict[str, Any] = {
            "n": N,
            "acc_exact_primary_tok": round(float(exact_ok.mean()), 5),
            "acc_any_case_space_word": round(float(any_form_ok.mean()), 5),
            "said_right_digit_rate": round(float(said_digit.mean()), 5),
            "said_first_wrong_rate": round(float(said_fst_any.mean()), 5),
        }
        if is_word and h_layers is not None:
            # Per-layer RMSNorm logit lens comparing right word (primary tok AND max(bare, space, cap)) vs right digit
            W_p = W_lm_f[prim_t10]
            first_gt_exact = np.full(N, -1, dtype=np.int64)
            first_gt_maxw = np.full(N, -1, dtype=np.int64)
            w_gt_d_by_l_exact = []
            w_gt_d_by_l_maxw = []
            mean_gap_by_l_exact = []
            with torch.inference_mode():
                for li in range(n_layers):
                    ht = torch.tensor(h_layers[:, li, :], dtype=torch.float32, device=dev)
                    ir = torch.rsqrt(ht.pow(2).mean(dim=-1, keepdim=True) + fn_eps)
                    hn = ht * ir * fn_w.view(1, -1)
                    ld = (hn @ W_d10.T).cpu().numpy()
                    lp = (hn @ W_p.T).cpu().numpy()
                    lmw = np.maximum.reduce([(hn @ W_wb10.T).cpu().numpy(), (hn @ W_ws10.T).cpu().numpy(), (hn @ W_wc10.T).cpu().numpy()])
                    ar = np.arange(N)
                    ge = lp[ar, ans_vals] > ld[ar, ans_vals]
                    gm = lmw[ar, ans_vals] > ld[ar, ans_vals]
                    for i in range(N):
                        if first_gt_exact[i] == -1 and ge[i]:
                            first_gt_exact[i] = li
                        if first_gt_maxw[i] == -1 and gm[i]:
                            first_gt_maxw[i] = li
                    w_gt_d_by_l_exact.append(round(float(ge.mean()), 4))
                    w_gt_d_by_l_maxw.append(round(float(gm.mean()), 4))
                    mean_gap_by_l_exact.append(round(float((lp[ar, ans_vals] - ld[ar, ans_vals]).mean()), 4))

            def _summ_first(arr: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
                sub = arr[mask]
                m_n = int(mask.sum())
                if m_n == 0:
                    return {"n_correct": 0, "frac_after_L21": 0.0, "frac_L20_L21": 0.0, "frac_le_L19": 0.0, "frac_never": 0.0, "median_layer": None, "hist": {}}
                hist = {str(int(k)): int((sub == k).sum()) for k in sorted(set(sub.tolist()))}
                pos = sub[sub >= 0]
                return {
                    "n_correct": m_n,
                    "frac_after_L21": round(float((sub > 21).mean()), 5),
                    "frac_L20_L21": round(float(((sub >= 20) & (sub <= 21)).mean()), 5),
                    "frac_le_L19": round(float(((sub >= 0) & (sub <= 19)).mean()), 5),
                    "frac_never": round(float((sub == -1).mean()), 5),
                    "median_layer": float(np.median(pos)) if len(pos) > 0 else None,
                    "hist": hist,
                }

            out["lens_by_layer"] = {
                "frac_word_gt_digit_exact_L0_L27": w_gt_d_by_l_exact,
                "frac_word_gt_digit_maxform_L0_L27": w_gt_d_by_l_maxw,
                "mean_gap_word_minus_digit_exact_L0_L27": mean_gap_by_l_exact,
                "L21_frac_word_leads_exact": w_gt_d_by_l_exact[21],
                "L21_frac_word_leads_maxform": w_gt_d_by_l_maxw[21],
                "L21_leader_exact": "word" if w_gt_d_by_l_exact[21] > 0.5 else "digit",
                "first_layer_word_gt_digit_on_exact_correct": _summ_first(first_gt_exact, exact_ok),
                "first_layer_word_gt_digit_on_any_correct_maxform": _summ_first(first_gt_maxw, any_form_ok),
                "first_layer_word_gt_digit_all_160_exact": _summ_first(first_gt_exact, np.ones(N, dtype=bool)),
            }
            out["verdict_exact"] = decide_phrasing_verdict(
                float(exact_ok.mean()),
                out["lens_by_layer"]["first_layer_word_gt_digit_on_exact_correct"]["frac_after_L21"],
                out["lens_by_layer"]["first_layer_word_gt_digit_on_exact_correct"]["frac_le_L19"],
            )
            out["verdict_any_form"] = decide_phrasing_verdict(
                float(any_form_ok.mean()),
                out["lens_by_layer"]["first_layer_word_gt_digit_on_any_correct_maxform"]["frac_after_L21"],
                out["lens_by_layer"]["first_layer_word_gt_digit_on_any_correct_maxform"]["frac_le_L19"],
            )
        return out

    mode_res = {}
    for mnm, (ids, pt10, asets) in modes_spec.items():
        is_w = "word" in mnm
        mr = eval_acc_and_lens(ids, pt10, asets, is_w)
        mode_res[mnm] = mr
        if is_w:
            ve = mr["verdict_exact"]
            va = mr["verdict_any_form"]
            print(f"  [{tag} | {mnm:20s}] exact={mr['acc_exact_primary_tok']:.4f} ({ve['label']}, >L21={ve['frac_first_word_gt_digit_after_L21']:.3f}) | any={mr['acc_any_case_space_word']:.4f} ({va['label']}, >L21={va['frac_first_word_gt_digit_after_L21']:.3f}) | L21_w={mr['lens_by_layer']['L21_frac_word_leads_exact']:.3f}", flush=True)
        else:
            print(f"  [{tag} | {mnm:20s}] digit_acc={mr['acc_exact_primary_tok']:.4f}", flush=True)

    # (c) WHERE: zero G3, D, CTRL_G3_a/b AND mean-ablate attention output of L22..L27 one layer at a time
    prim_w_key = "chat_word" if use_chat_template else "fewshot_word_nospace"
    prim_d_key = "chat_digit" if use_chat_template else "fewshot_digit"
    # If fewshot_word_space scores higher on base, run ablations on both? Run on prim_w_key, prim_d_key (and fewshot_word_space on base!)
    abl_keys = [prim_w_key, prim_d_key]
    if not use_chat_template:
        abl_keys.append("fewshot_word_space")

    def eval_with_hooks(ids: list[list[int]], pt10: list[int], asets: list[list[int]], hook_specs: Any) -> tuple[float, float]:
        preds = np.empty(N, dtype=np.int64)
        cur_l: Any = None
        hks = hook_specs(lambda: cur_l)
        try:
            with torch.inference_mode():
                for b0 in range(0, N, 32):
                    b1 = min(N, b0 + 32)
                    inp, am, last = make_right_padded(ids[b0:b1], pad_id, dev)
                    cur_l = last
                    hr = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[torch.arange(b1 - b0, device=dev), last, :].float()
                    preds[b0:b1] = (hr @ W_lm_f.T).argmax(dim=-1).cpu().numpy()
        finally:
            for hk in hks:
                hk.remove()
        acc_e = float(np.mean([int(preds[i]) == pt10[ans_vals[i]] for i in range(N)]))
        acc_a = float(np.mean([int(preds[i]) in asets[ans_vals[i]] for i in range(N)]))
        return acc_e, acc_a

    part_c: dict[str, Any] = {}
    for mnm in abl_keys:
        ids, pt10, asets = modes_spec[mnm]
        be = mode_res[mnm]["acc_exact_primary_tok"]
        ba = mode_res[mnm]["acc_any_case_space_word"]
        res_m: dict[str, Any] = {"base_exact": be, "base_any": ba, "zero_groups": {}, "mean_ablate_attn_L22_L27_tread": {}, "mean_ablate_attn_L22_L27_allpos": {}}
        for gnm, ghs in (("G3", G3_HEADS), ("D", D_HEADS), ("CTRL_G3_a", ctrls["CTRL_G3_a"]), ("CTRL_G3_b", ctrls["CTRL_G3_b"])):
            by_l: dict[int, list[int]] = {}
            for li, hi in ghs:
                by_l.setdefault(li, []).append(hi)
            def _mk_z(bl=by_l):
                def _build(_get_l):
                    out_h = []
                    for li, hlist in bl.items():
                        def _pre(_m, args, hl=hlist):
                            z = args[0].clone()
                            for hh in hl:
                                z[:, :, hh * HEAD_DIM : (hh + 1) * HEAD_DIM] = 0.0
                            return (z,) + args[1:]
                        out_h.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_pre))
                    return out_h
                return _build
            ae, aa = eval_with_hooks(ids, pt10, asets, _mk_z())
            res_m["zero_groups"][gnm] = {"acc_exact": round(ae, 5), "d_exact": round(ae - be, 5), "acc_any": round(aa, 5), "d_any": round(aa - ba, 5)}

        # Capture mean o_proj output at t_read for L22..L27
        mu_tr = {li: torch.zeros(1024, dtype=torch.float64, device=dev) for li in range(22, 28)}
        cur_lm: Any = None
        hkm = []
        for li in range(22, 28):
            def _mkc(lii: int):
                def _hk(_m, _a, out):
                    bar = torch.arange(out.shape[0], device=out.device)
                    mu_tr[lii] += out[bar, cur_lm, :].double().sum(dim=0)
                return _hk
            hkm.append(layers[li].self_attn.o_proj.register_forward_hook(_mkc(li)))
        try:
            with torch.inference_mode():
                for b0 in range(0, N, 32):
                    inp, am, last = make_right_padded(ids[b0:b0+32], pad_id, dev)
                    cur_lm = last
                    _ = lm(input_ids=inp, attention_mask=am, use_cache=False)
        finally:
            for hk in hkm:
                hk.remove()
        mu_tr_b = {li: (mu_tr[li] / N).to(dtype=W_lm.dtype) for li in range(22, 28)}

        for li in range(22, 28):
            mv = mu_tr_b[li]
            def _mk_ma_tr(lii=li, mvec=mv):
                def _build(get_l):
                    def _hk(_m, _a, out):
                        oc = out.clone(); l_idx = get_l()
                        oc[torch.arange(out.shape[0], device=out.device), l_idx, :] = mvec
                        return oc
                    return [layers[lii].self_attn.o_proj.register_forward_hook(_hk)]
                return _build
            def _mk_ma_ap(lii=li, mvec=mv):
                def _build(_get_l):
                    def _hk(_m, _a, out):
                        return mvec.view(1, 1, -1).expand_as(out).clone()
                    return [layers[lii].self_attn.o_proj.register_forward_hook(_hk)]
                return _build
            ae_t, aa_t = eval_with_hooks(ids, pt10, asets, _mk_ma_tr())
            ae_a, aa_a = eval_with_hooks(ids, pt10, asets, _mk_ma_ap())
            res_m["mean_ablate_attn_L22_L27_tread"][f"L{li}"] = {"acc_exact": round(ae_t, 5), "d_exact": round(ae_t - be, 5), "acc_any": round(aa_t, 5), "d_any": round(aa_t - ba, 5)}
            res_m["mean_ablate_attn_L22_L27_allpos"][f"L{li}"] = {"acc_exact": round(ae_a, 5), "d_exact": round(ae_a - be, 5), "acc_any": round(aa_a, 5), "d_any": round(aa_a - ba, 5)}
        part_c[mnm] = res_m
        print(f"  [{tag} ABL {mnm:20s}] dG3={res_m['zero_groups']['G3']['d_any']:+.4f} dD={res_m['zero_groups']['D']['d_any']:+.4f} ctrls={res_m['zero_groups']['CTRL_G3_a']['d_any']:+.4f}/{res_m['zero_groups']['CTRL_G3_b']['d_any']:+.4f} | L22-27_tr={[res_m['mean_ablate_attn_L22_L27_tread'][f'L{l}']['d_any'] for l in range(22,28)]}", flush=True)

    # (d) Verify {L19H4, L19H5, L20H14, L21H8} still choose (raw 0-shot prose & py, + chat template on chat!)
    chooser_check: dict[str, Any] = {}
    ch_layers = sorted({li for li, _ in CHOOSERS})
    for cnm, rows in (("prose_nr_raw", eval_pr), ("py_nr_raw", eval_py)):
        ids_c, pn_c, pf_c, vn_c, vf_c = [], [], [], [], []
        for x in rows:
            p = x["prompt"]; seq = tok.encode(p, add_special_tokens=True)
            sn = x["spans"][x["k_ans"]]; sf = x["spans"][x["stale_stmt_idxs"][0]]
            pn_c.append(sup_mod.locate_span_tok(tok, p, sn["val_s"], sn["val_e"], True))
            pf_c.append(sup_mod.locate_span_tok(tok, p, sf["val_s"], sf["val_e"], True))
            vn_c.append(int(x["ans_val"])); vf_c.append(int(x["stale_vals"][0]))
            ids_c.append(seq)
        for li in ch_layers:
            layers[li].self_attn.config._attn_implementation = "eager"
        att_s = {f"L{li}H{hi}": {"newest": 0.0, "first": 0.0} for li, hi in CHOOSERS}
        preds_b = np.empty(len(ids_c), dtype=np.int64)
        cur_lc: Any = None; cur_slc = (0, 0)
        hka = []
        for li, hi in CHOOSERS:
            def _mka(lii=li, hh=hi):
                def _hk(_m, _a, ret):
                    aw = ret[1]; bar = torch.arange(aw.shape[0], device=aw.device)
                    pr = aw[bar, hh, cur_lc, :].float()
                    b0, b1 = cur_slc
                    att_s[f"L{lii}H{hh}"]["newest"] += float(pr[bar, torch.tensor(pn_c[b0:b1], device=aw.device)].sum().item())
                    att_s[f"L{lii}H{hh}"]["first"] += float(pr[bar, torch.tensor(pf_c[b0:b1], device=aw.device)].sum().item())
                return _hk
            hka.append(layers[li].self_attn.register_forward_hook(_mka()))
        try:
            with torch.inference_mode():
                for b0 in range(0, len(ids_c), 32):
                    b1 = min(len(ids_c), b0 + 32); cur_slc = (b0, b1)
                    inp, am, last = make_right_padded(ids_c[b0:b1], pad_id, dev)
                    cur_lc = last
                    hr = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[torch.arange(b1 - b0, device=dev), last, :].float()
                    preds_b[b0:b1] = (hr @ W_lm_f.T).argmax(dim=-1).cpu().numpy()
        finally:
            for hk in hka:
                hk.remove()
            for li in ch_layers:
                layers[li].self_attn.config._attn_implementation = "sdpa"
        # Zero all 4 choosers together
        hkz = []
        by_lc: dict[int, list[int]] = {}
        for li, hi in CHOOSERS:
            by_lc.setdefault(li, []).append(hi)
        for li, hl in by_lc.items():
            def _prez(_m, args, hlist=hl):
                z = args[0].clone()
                for hh in hlist:
                    z[:, :, hh * HEAD_DIM : (hh + 1) * HEAD_DIM] = 0.0
                return (z,) + args[1:]
            hkz.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_prez))
        preds_z = np.empty(len(ids_c), dtype=np.int64)
        try:
            with torch.inference_mode():
                for b0 in range(0, len(ids_c), 32):
                    b1 = min(len(ids_c), b0 + 32)
                    inp, am, last = make_right_padded(ids_c[b0:b1], pad_id, dev)
                    hr = lm(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[torch.arange(b1 - b0, device=dev), last, :].float()
                    preds_z[b0:b1] = (hr @ W_lm_f.T).argmax(dim=-1).cpu().numpy()
        finally:
            for hk in hkz:
                hk.remove()
        bn = float(np.mean([preds_b[i] == d10[vn_c[i]] for i in range(len(ids_c))]))
        bf = float(np.mean([preds_b[i] == d10[vf_c[i]] for i in range(len(ids_c))]))
        zn = float(np.mean([preds_z[i] == d10[vn_c[i]] for i in range(len(ids_c))]))
        zf = float(np.mean([preds_z[i] == d10[vf_c[i]] for i in range(len(ids_c))]))
        chooser_check[cnm] = {
            "base_said_newest": round(bn, 5), "base_said_first": round(bf, 5),
            "zero4_said_newest": round(zn, 5), "zero4_said_first": round(zf, 5),
            "d_said_newest": round(zn - bn, 5), "d_said_first": round(zf - bf, 5),
            "attn_mean": {k: {ak: round(av / len(ids_c), 5) for ak, av in v.items()} for k, v in att_s.items()},
        }
        print(f"  [{tag} CHOOSER {cnm}] base sn={bn:.4f} sf={bf:.4f} -> zero4 sn={zn:.4f} sf={zf:.4f} | H5={chooser_check[cnm]['attn_mean']['L19H5']}", flush=True)

    # Strict GPU unload!
    del model, lm, layers, norm, lm_head, W_lm, W_lm_f, W_d10, W_wb10, W_ws10, W_wc10
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model_tag": tag,
        "snapshot": snap.name,
        "use_chat_template": use_chat_template,
        "startup_bf16_parity_max_abs_diff": round(par_bf16, 6),
        "n_single_token_digits_0_to_9": 10,
        "n_single_token_digits_in_lookups_1_to_9": 9,
        "modes": mode_res,
        "part_c_ablations": part_c,
        "chooser_4head_check": chooser_check,
        "elapsed_sec": round(time.time() - tm0, 2),
    }


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    script_sha = sha256_file(Path(__file__).resolve())
    hub = Path(args.hf_hub)
    ctrls = build_g3_controls()

    # Disjoint 4-shot demo items + eval items (n=160 prose_ledger_nr + py_assign_nr from s2a)
    demo_pool = rt_mod.base_mod.generate_lookup_dataset(seed=SEED_PHRASING_DATA, n_per_cell=8)
    demos_pr = [x for x in demo_pool if x["layout"] == "prose_ledger" and not x["is_recent"]][:4]
    # Ensure 4 distinct demo answers
    seen_v = set(); demos_4 = []
    for x in [x for x in demo_pool if x["layout"] == "prose_ledger" and not x["is_recent"]]:
        if x["ans_val"] not in seen_v:
            seen_v.add(x["ans_val"]); demos_4.append(x)
        if len(demos_4) == 4:
            break
    assert len(demos_4) == 4

    s2a = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    eval_pr = [x for x in s2a if x["layout"] == "prose_ledger" and not x["is_recent"]]
    eval_py = [x for x in s2a if x["layout"] == "python_assign" and not x["is_recent"]]
    assert len(eval_pr) == 160 and len(eval_py) == 160
    assert {x["prompt"] for x in demos_4}.isdisjoint({x["prompt"] for x in eval_pr})

    print("=== [1/2] Qwen/Qwen3-0.6B-Base ===", flush=True)
    snap_base = hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / REV_BASE
    res_base = eval_single_model("Qwen3-0.6B-Base", snap_base, False, demos_4, eval_pr, eval_py, ctrls)

    print("\n=== [2/2] Qwen/Qwen3-0.6B (chat sibling, -Base strictly unloaded) ===", flush=True)
    snap_chat = hub / "models--Qwen--Qwen3-0.6B" / "snapshots" / REV_CHAT
    res_chat = eval_single_model("Qwen3-0.6B-Chat", snap_chat, True, demos_4, eval_pr, eval_py, ctrls)

    rep = {
        "status": "OK",
        "experiment": "OUTPUT_PHRASING_BASE_AND_CHAT_06B",
        "authority_ref": "Author Notes 2026-12-06 ~20:40 PT Items 2 & 3, ~21:05 PT Items 6 & 7, direct Author approval 2026-12-06 21:05 PT for Qwen/Qwen3-0.6B chat.",
        "fp32_readout_note": FP32_NOTE,
        "self_repair_note": SELF_REPAIR_NOTE,
        "open_book_disclaimer": "OPEN-BOOK SCORES ONLY. Exploratory, zero paper/ edits.",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "seeds": {"SEED_PHRASING_CTRL": SEED_PHRASING_CTRL, "SEED_PHRASING_DATA": SEED_PHRASING_DATA},
        "n_shots": 4,
        "demo_ans_vals": [int(x["ans_val"]) for x in demos_4],
        "single_token_number_words": {"count_0_to_9": 10, "count_in_lookups_1_to_9": 9, "note": "All 10 digits 0..9 have single-token English words in bare, leading-space, and capitalized forms on both tokenizers."},
        "groups": {"G3": fmt_h(G3_HEADS), "D": fmt_h(D_HEADS), "choosers": fmt_h(CHOOSERS), **{k: fmt_h(v) for k, v in ctrls.items()}},
        "primary_verdict_base": res_base["modes"]["fewshot_word_nospace"]["verdict_exact"],
        "primary_verdict_chat": res_chat["modes"]["chat_word"]["verdict_any_form"],
        "qwen3_06b_base": res_base,
        "qwen3_06b_chat": res_chat,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    Path(args.out).write_text(json.dumps(rep, indent=2) + "\n")
    print(f"[WROTE] {Path(args.out).name} sha={sha256_file(Path(args.out))} ({rep['elapsed_sec']}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub", type=str, default=str(default_hf_hub()))
    ap.add_argument("--out", type=str, default=str(OUT_JSON))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
