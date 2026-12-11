#!/usr/bin/env python3
"""
WORDING SETS THE RULE (~15:35 PT, paper/PR agent) — forward-only on untouched Qwen3-0.6B-Base,
plus a tiny 1-sec forward-only attention peek locating where S2g (79271ba) parks L19H4 & L19H5
on compute_inc Form A3 (since init_x=0.000, inc_one=0.000/0.014).

Sub-reads (screen 2a [20261245] & 3a [20261246], not_recent cells, prose_ledger vs python_assign):
  a. WHERE IT IS READABLE: 5-fold stratified-by-item linear probe at t_read across states 0..28
     (embed 0, after L0..L27), computed on CPU strictly AFTER GPU unload (Rule b); reports first
     layer >= 0.95 + cross-screen transfer (2a <-> 3a).
  b. PUSH TOWARD PROSE: on python_assign_not_recent, add +a * (mu_prose - mu_python) at t_read
     after each layer l in 12..18 separately AND after all of 12..18 simultaneously, a in {0.5, 1.0, 2.0}.
     Also reports cross-split steering vector (derived on 3a applied to 2a, and vice versa) +
     mean_scaled all-12..18 (a/7) diagnostic, plus non_digit share & 10d restricted accuracy.
     Reads accuracy and newest / first share of L19H4, L19H5, L20H14 (+ L21H8).
  c. PUSH TOWARD CODE: the reverse (-a * (mu_prose - mu_python)) on prose_ledger_not_recent.
  d. CONTROLS: (i) norm-matched random direction (mean across 5 random seeds), and
               (ii) exact same push applied after layer 21 (downstream of chooser heads).

Registered rule (~15:35 PT; prediction: WORDING_SETS_THE_RULE):
  - WORDING_SETS_THE_RULE if in b L19H5 newest rises >= +0.20 AND acc rises >= +0.20 at some (l, a)
    with random control < 0.05 (|d_L19H5| < 0.05 and |d_acc| < 0.05), AND in c L19H5 newest falls
    >= 0.20 (<= -0.20).
  - CUES_NOT_WORDING if best b L19H5 rise < 0.05 AND best c L19H5 drop < 0.05 (both < 0.05).
  - Else MIXED.

Single-token accuracy uses fp32 read-out (400/400 match fp64; bf16 matches 379/400 bs=32).
Zero prompt/completion/code text stored in JSON (only generic syntactic token-role categories!).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPT_DIR = Path(__file__).resolve().parent
RIGOROUS_DIR = SCRIPT_DIR.parent
OUT_DIR_DEFAULT = RIGOROUS_DIR / "v4_reasoning_unlock"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_aim_two_heads_cuda as aim_mod  # noqa: E402
import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
STEER_LAYERS = (12, 13, 14, 15, 16, 17, 18)
ALPHAS = (0.5, 1.0, 2.0)
RAND_SEEDS = (20261286, 20261287, 20261288, 20261289, 20261290)
PROBE_SEED = 20261291
TRACK_HEADS = ((19, 4), (19, 5), (20, 14), (21, 8))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def score_wording_rule(
    b_rows: list[dict[str, Any]],
    c_rows: list[dict[str, Any]],
    rand_b_rows: dict[tuple[str, float], dict[str, Any]],
) -> dict[str, Any]:
    qual_b = []
    max_b_l19 = max(r["d_L19H5_newest"] for r in b_rows)
    max_b_acc = max(r["d_acc_any"] for r in b_rows)
    min_c_l19 = min(r["d_L19H5_newest"] for r in c_rows)
    max_c_drop = -min_c_l19
    min_c_acc = min(r["d_acc_any"] for r in c_rows)
    for r in b_rows:
        rc = rand_b_rows[(r["target"], r["alpha"])]
        if (
            r["d_L19H5_newest"] >= 0.20
            and r["d_acc_any"] >= 0.20
            and abs(rc["d_L19H5_newest"]) < 0.05
            and abs(rc["d_acc_any"]) < 0.05
        ):
            qual_b.append((r["target"], r["alpha"], r["d_L19H5_newest"], r["d_acc_any"]))
    c_ok = (max_c_drop >= 0.20)
    if qual_b and c_ok:
        lbl = "WORDING_SETS_THE_RULE"
    elif max_b_l19 < 0.05 and max_c_drop < 0.05:
        lbl = "CUES_NOT_WORDING"
    else:
        lbl = "MIXED"
    return {
        "reading": lbl,
        "qualifying_b_configs": qual_b,
        "best_b_d_L19H5_newest": round(float(max_b_l19), 5),
        "best_b_d_acc_any": round(float(max_b_acc), 5),
        "best_c_drop_L19H5_newest": round(float(max_c_drop), 5),
        "best_c_d_acc_any": round(float(min_c_acc), 5),
        "c_drop_ge_020": bool(c_ok),
    }


def capture_all_29_states_tread(
    model: Any,
    id_lists: list[list[int]],
    pad_id: int,
    batch_size: int = 32,
) -> np.ndarray:
    """Return float32 array (29, N, D): index 0 = embed output, index l+1 = after layer l (0..27)."""
    import torch
    device = next(model.parameters()).device
    N = len(id_lists)
    n_l = len(model.model.layers)
    D = int(model.config.hidden_size)
    out = np.empty((n_l + 1, N, D), dtype=np.float32)
    with torch.inference_mode():
        for s0 in range(0, N, batch_size):
            sub = id_lists[s0 : s0 + batch_size]
            bs = len(sub)
            ml = max(len(x) for x in sub)
            inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((bs, ml), dtype=torch.long, device=device)
            for j, x in enumerate(sub):
                inp[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                am[j, : len(x)] = 1
            last = torch.tensor([len(x) - 1 for x in sub], dtype=torch.long, device=device)
            bi = torch.arange(bs, device=device)
            res = model.model(input_ids=inp, attention_mask=am, output_hidden_states=True, use_cache=False)
            hs = res.hidden_states  # tuple of 29 tensors (bs, L, D)
            assert len(hs) == n_l + 1
            for si in range(n_l + 1):
                out[si, s0 : s0 + bs] = hs[si][bi, last].float().cpu().numpy()
    return out


def eval_steered(
    model: Any,
    id_lists: list[list[int]],
    ans_t: np.ndarray,
    pos_new: list[int],
    pos_fst: list[int],
    d10_tids: np.ndarray,
    pad_id: int,
    add_by_layer: dict[int, Any],  # layer_idx -> (D,) float32 CUDA tensor added at t_read to layer output
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate fp32 read-out accuracy + newest/first attention of TRACK_HEADS with steering hooks."""
    import torch
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    device = next(model.parameters()).device
    N = len(id_lists)
    W_fp32 = model.lm_head.weight.detach().float()
    d10_tc = torch.tensor(d10_tids.tolist(), dtype=torch.long, device=device)
    d10_set = set(int(x) for x in d10_tids.tolist())

    layers_attn = sorted({l for l, _ in TRACK_HEADS})
    by_l: dict[int, list[int]] = {}
    for l, h in TRACK_HEADS:
        by_l.setdefault(l, []).append(h)

    acc_new = {f"L{l}H{h}": 0.0 for l, h in TRACK_HEADS}
    acc_fst = {f"L{l}H{h}": 0.0 for l, h in TRACK_HEADS}
    ft1 = np.empty(N, dtype=np.int32)
    rst1 = np.empty(N, dtype=np.int32)
    ctx: dict[str, Any] = {}
    hooks = []
    saved_fwds = []

    try:
        # Install steering hooks on output of specified layers (adds delta strictly at t_read)
        for li, delta_vec in add_by_layer.items():
            dv = delta_vec
            def _mk_hk(d_v: Any):
                def _hk(_m, _inp, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    hs = hs.clone()
                    tr = ctx["tr"]
                    bi = torch.arange(tr.size(0), device=hs.device)
                    hs[bi, tr, :] = (hs[bi, tr, :].float() + d_v).to(hs.dtype)
                    return (hs,) + out[1:] if isinstance(out, tuple) else hs
                return _hk
            hooks.append(model.model.layers[li].register_forward_hook(_mk_hk(dv)))

        # Install attention capture wrappers on TRACK_HEADS
        for li in layers_attn:
            attn = model.model.layers[li].self_attn
            orig_f = attn.forward
            saved_fwds.append((attn, orig_f))
            qhs = by_l[li]
            def _mk_a(layer_i: int, qh_l: list[int], base_f: Any):
                def _wrap(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
                    with torch.inference_mode():
                        inp_sh = hidden_states.shape[:-1]
                        hid_sh = (*inp_sh, -1, self.head_dim)
                        q = self.q_norm(self.q_proj(hidden_states).view(hid_sh)).transpose(1, 2)
                        k = self.k_norm(self.k_proj(hidden_states).view(hid_sh)).transpose(1, 2)
                        cos, sin = position_embeddings
                        q, k = apply_rotary_pos_emb(q, k, cos, sin)
                        tr, a2, pn, pf = ctx["tr"], ctx["a2"], ctx["pn"], ctx["pf"]
                        bi = torch.arange(tr.size(0), device=q.device)
                        L_seq = k.size(2)
                        vk = (a2 == 1) & (torch.arange(L_seq, device=q.device).unsqueeze(0) <= tr.unsqueeze(1))
                        gqa = q.size(1) // k.size(1)
                        for hh in qh_l:
                            gg = hh // gqa
                            sc = torch.bmm(q[bi, hh, tr, :].float().unsqueeze(1), k[:, gg, :, :].float().transpose(1, 2)).squeeze(1) * float(self.scaling)
                            sc = sc.masked_fill(~vk, -1e9)
                            pr = torch.softmax(sc, dim=-1)
                            acc_new[f"L{layer_i}H{hh}"] += float(pr[bi, pn].sum().item())
                            acc_fst[f"L{layer_i}H{hh}"] += float(pr[bi, pf].sum().item())
                    return base_f(hidden_states, position_embeddings, attention_mask, past_key_values=past_key_values, **kwargs)
                return _wrap
            attn.forward = types.MethodType(_mk_a(li, qhs, orig_f), attn)

        with torch.inference_mode():
            for s0 in range(0, N, batch_size):
                e0 = min(N, s0 + batch_size)
                sub = id_lists[s0:e0]
                bs = len(sub)
                ml = max(len(x) for x in sub)
                inp = torch.full((bs, ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((bs, ml), dtype=torch.long, device=device)
                for j, x in enumerate(sub):
                    inp[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                    am[j, : len(x)] = 1
                tr = torch.tensor([len(x) - 1 for x in sub], dtype=torch.long, device=device)
                ctx["tr"] = tr; ctx["a2"] = am
                ctx["pn"] = torch.tensor(pos_new[s0:e0], dtype=torch.long, device=device)
                ctx["pf"] = torch.tensor(pos_fst[s0:e0], dtype=torch.long, device=device)
                # last_hidden_state is ALREADY post-model.model.norm (no second norm!)
                hl = model.model(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state[torch.arange(bs, device=device), tr].float()
                lg = hl @ W_fp32.T
                ft1[s0:e0] = lg.argmax(dim=-1).cpu().numpy().astype(np.int32)
                d10_lg = lg.index_select(1, d10_tc).argmax(dim=-1).cpu().numpy()
                rst1[s0:e0] = d10_tids[d10_lg]
    finally:
        for hk in hooks:
            hk.remove()
        for attn, orig_f in saved_fwds:
            attn.forward = orig_f

    del W_fp32
    return {
        "acc_any": round(float((ft1 == ans_t).mean()), 5),
        "acc_10d": round(float((rst1 == ans_t).mean()), 5),
        "non_digit": round(float(np.mean([int(x) not in d10_set for x in ft1])), 5),
        "heads": {h: {"newest": round(acc_new[h] / N, 5), "first": round(acc_fst[h] / N, 5)} for h in sorted(acc_new)},
    }


def classify_cinc_a3_token_role(tok: Any, prompt: str, ids: list[int], init_v: str, qv: str, pos: int) -> str:
    """Zero-text syntactic token-role bucket for compute_inc A3 attention parking diagnostic."""
    if pos == 0:
        return "tok_0_first"
    if pos == len(ids) - 1:
        return "t_read_self"
    s = tok.decode([ids[pos]])
    st = s.strip()
    if st == "+":
        return "plus_op"
    if st == "1":
        return "digit_1"
    if st == init_v:
        return "init_x_digit"
    if st.isdigit():
        return "distractor_digit"
    if st == "==":
        return "eq_eq"
    if st == "=":
        return "eq_assign"
    if st == "assert":
        return "assert_kw"
    if st == "":
        return "newline_or_ws"
    if qv.startswith(st) or st in qv:
        return "query_var_tok"
    return "other_var_or_tok"


def run_5fold_probe(X: np.ndarray, y: np.ndarray, seed: int) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    pr = np.empty_like(y)
    for tr, te in skf.split(X, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0, random_state=seed))
        clf.fit(X[tr], y[tr])
        pr[te] = clf.predict(X[te])
    return round(float((pr == y).mean()), 5)


def mode_self_test() -> None:
    t0 = time.time()
    rb = {("L18", 1.0): {"d_L19H5_newest": 0.01, "d_acc_any": 0.01}}
    assert score_wording_rule([{"target": "L18", "alpha": 1.0, "d_L19H5_newest": 0.25, "d_acc_any": 0.25}], [{"target": "L18", "alpha": 1.0, "d_L19H5_newest": -0.25, "d_acc_any": -0.2}], rb)["reading"] == "WORDING_SETS_THE_RULE"
    assert score_wording_rule([{"target": "L18", "alpha": 1.0, "d_L19H5_newest": 0.02, "d_acc_any": 0.01}], [{"target": "L18", "alpha": 1.0, "d_L19H5_newest": -0.03, "d_acc_any": -0.01}], rb)["reading"] == "CUES_NOT_WORDING"
    assert score_wording_rule([{"target": "L18", "alpha": 1.0, "d_L19H5_newest": 0.25, "d_acc_any": 0.08}], [{"target": "L18", "alpha": 1.0, "d_L19H5_newest": -0.25, "d_acc_any": -0.1}], rb)["reading"] == "MIXED"
    print(json.dumps({"status": "SELF_TEST_PASS", "script_sha256": sha256_file(Path(__file__)), "elapsed_sec": round(time.time() - t0, 3)}))


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import run_exploratory_hint_autopick_and_mech_cuda as ham_mod

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")

    snap_06 = Path(args.hf_hub_dir) / f"models--Qwen--Qwen3-0.6B-Base/snapshots/{REV_Q06}"
    tok = AutoTokenizer.from_pretrained(str(snap_06), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)

    s2_all = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3_all = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)

    def _prep(its: list[dict[str, Any]], is_3a: bool):
        ids = [tok.encode(x["prompt"], add_special_tokens=True) for x in its]
        ans = np.array([int(d10_tids[int(x["ans_val"])]) for x in its], dtype=np.int32)
        pn, pf = [], []
        for x in its:
            p = x["prompt"]
            sl = x["spans"][int(x["k_ans"])]
            pn.append(fb_mod.locate_single_char_tok(tok, p, int(sl["val_s"]), int(sl["val_e"]), str(x["ans_val"])))
            if is_3a:
                s0 = x["spans"][min(int(k) for k in x["stale_stmt_idxs"])]
                pf.append(fb_mod.locate_single_char_tok(tok, p, int(s0["val_s"]), int(s0["val_e"]), str(x["val_first"])))
            else:
                s0 = x["spans"][int(x["stale_stmt_idxs"][0])]
                pf.append(fb_mod.locate_single_char_tok(tok, p, int(s0["val_s"]), int(s0["val_e"]), str(x["stale_vals"][0])))
        return ids, ans, pn, pf

    splits = {}
    for sk, raw, is3 in (("2a", s2_all, False), ("3a", s3_all, True)):
        py = [x for x in raw if x["layout"] == "python_assign" and not x["is_recent"]]
        pr = [x for x in raw if x["layout"] == "prose_ledger" and not x["is_recent"]]
        splits[sk] = {"py": _prep(py, is3), "pr": _prep(pr, is3)}

    # Also prep compute_inc A3 from census_confirm2 for bonus S2g parking check
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    rw = gc_mod.generate_census_dataset(seed=20261266, n_per_form=160)
    prior_c = {it["prompt"] for sp in (cd, cc, rw) for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in sp[f][fm]}
    c2 = gc_mod.generate_census_dataset(seed=bnd_mod.SEED_CENSUS_CONF2, n_per_form=160, exclude_prompts=prior_c)
    cinc_a3_its = c2["compute_inc"]["A"]
    cinc_a3_ps = [cw_mod.to_form_a3(x["prompt"]) for x in cinc_a3_its]
    cinc_a3_ids = [tok.encode(p, add_special_tokens=True) for p in cinc_a3_ps]

    # GPU PHASE
    m06 = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device)
    m06.eval()
    base_sd = {k: v.detach().cpu().clone() for k, v in m06.state_dict().items()}

    # Startup logit parity assert
    chk = splits["2a"]["py"][0][:8]; ml = max(len(x) for x in chk)
    ic = torch.full((8, ml), pad_id, dtype=torch.long, device=device)
    ac = torch.zeros((8, ml), dtype=torch.long, device=device)
    for j, x in enumerate(chk):
        ic[j, : len(x)] = torch.tensor(x, dtype=torch.long, device=device); ac[j, : len(x)] = 1
    with torch.inference_mode():
        rl = m06(input_ids=ic, attention_mask=ac, use_cache=False).logits
        lc = torch.tensor([len(x) - 1 for x in chk], dtype=torch.long, device=device)
        rd10 = rl[torch.arange(8, device=device), lc].index_select(1, torch.tensor(d10_tids.tolist(), device=device)).float().cpu().numpy()
    _, c10 = bnd_mod.eval_final_fp32_batched(m06, chk, pad_id, d10_tids.tolist(), batch_size=8)
    assert float(np.max(np.abs(c10 - rd10))) < 0.25

    # Capture all 29 states (embed + after L0..L27) for 2a & 3a (py & pr)
    states = {}
    diffs = {}
    for sk in ("2a", "3a"):
        sp_py = capture_all_29_states_tread(m06, splits[sk]["py"][0], pad_id, batch_size=32)
        sp_pr = capture_all_29_states_tread(m06, splits[sk]["pr"][0], pad_id, batch_size=32)
        states[sk] = {"py": sp_py, "pr": sp_pr}
        # Layer l output sits at index l + 1
        diffs[sk] = {l: (sp_pr[l + 1].mean(axis=0) - sp_py[l + 1].mean(axis=0)).astype(np.float32) for l in range(28)}

    steer_results: dict[str, Any] = {}
    for sk in ("2a", "3a"):
        other_sk = "3a" if sk == "2a" else "2a"
        base_py = eval_steered(m06, *splits[sk]["py"], d10_tids, pad_id, {})
        base_pr = eval_steered(m06, *splits[sk]["pr"], d10_tids, pad_id, {})
        print(f"  [BASE {sk}] py acc={base_py['acc_any']:.3f} L19H5={base_py['heads']['L19H5']['newest']:.3f}/{base_py['heads']['L19H5']['first']:.3f} | pr acc={base_pr['acc_any']:.3f} L19H5={base_pr['heads']['L19H5']['newest']:.3f}/{base_pr['heads']['L19H5']['first']:.3f}", flush=True)

        targets = [(f"L{l}", (l,), 1.0) for l in STEER_LAYERS] + [
            ("all_L12_L18", STEER_LAYERS, 1.0),
            ("all_L12_L18_div7", STEER_LAYERS, 1.0 / 7.0),
            ("ctrl_after_L21", (21,), 1.0),
        ]

        def _sweep(vec_src: str) -> dict[str, Any]:
            b_rows, c_rows, post21_b, post21_c = [], [], [], []
            rand_b: dict[tuple[str, float], dict[str, Any]] = {}
            for tname, l_tup, scale_k in targets:
                for a in ALPHAS:
                    eff_a = a * scale_k
                    vec_b = {li: torch.tensor(eff_a * diffs[vec_src][li], device=device) for li in l_tup}
                    vec_c = {li: torch.tensor(-eff_a * diffs[vec_src][li], device=device) for li in l_tup}
                    rb = eval_steered(m06, *splits[sk]["py"], d10_tids, pad_id, vec_b)
                    rc = eval_steered(m06, *splits[sk]["pr"], d10_tids, pad_id, vec_c)
                    row_b = {
                        "target": tname, "alpha": a, **rb,
                        "d_acc_any": round(rb["acc_any"] - base_py["acc_any"], 5),
                        "d_acc_10d": round(rb["acc_10d"] - base_py["acc_10d"], 5),
                        "d_L19H5_newest": round(rb["heads"]["L19H5"]["newest"] - base_py["heads"]["L19H5"]["newest"], 5),
                        "d_L20H14_newest": round(rb["heads"]["L20H14"]["newest"] - base_py["heads"]["L20H14"]["newest"], 5),
                    }
                    row_c = {
                        "target": tname, "alpha": a, **rc,
                        "d_acc_any": round(rc["acc_any"] - base_pr["acc_any"], 5),
                        "d_acc_10d": round(rc["acc_10d"] - base_pr["acc_10d"], 5),
                        "d_L19H5_newest": round(rc["heads"]["L19H5"]["newest"] - base_pr["heads"]["L19H5"]["newest"], 5),
                        "d_L20H14_newest": round(rc["heads"]["L20H14"]["newest"] - base_pr["heads"]["L20H14"]["newest"], 5),
                    }
                    if tname == "ctrl_after_L21":
                        post21_b.append(row_b); post21_c.append(row_c)
                    elif tname != "all_L12_L18_div7":
                        b_rows.append(row_b); c_rows.append(row_c)
                    else:
                        post21_b.append(row_b); post21_c.append(row_c)  # stored in extra diag

                    if vec_src == sk and tname != "ctrl_after_L21" and tname != "all_L12_L18_div7":
                        # 5-seed norm-matched random control
                        r_accs, r_l19s = [], []
                        for rs in RAND_SEEDS:
                            rg = np.random.default_rng(rs + int(a * 100) + sum(l_tup))
                            rv = {}
                            for li in l_tup:
                                u = rg.normal(size=diffs[vec_src][li].shape).astype(np.float32)
                                u = u / float(np.linalg.norm(u)) * float(np.linalg.norm(diffs[vec_src][li]))
                                rv[li] = torch.tensor(eff_a * u, device=device)
                            rr = eval_steered(m06, *splits[sk]["py"], d10_tids, pad_id, rv)
                            r_accs.append(rr["acc_any"] - base_py["acc_any"])
                            r_l19s.append(rr["heads"]["L19H5"]["newest"] - base_py["heads"]["L19H5"]["newest"])
                        rand_b[(tname, a)] = {
                            "d_acc_any": round(float(np.mean(r_accs)), 5),
                            "d_acc_any_max_abs": round(float(np.max(np.abs(r_accs))), 5),
                            "d_L19H5_newest": round(float(np.mean(r_l19s)), 5),
                            "d_L19H5_newest_max_abs": round(float(np.max(np.abs(r_l19s))), 5),
                        }
            return {"b_rows": b_rows, "c_rows": c_rows, "extra_rows_b": post21_b, "extra_rows_c": post21_c, "rand_b": rand_b}

        in_sp = _sweep(sk)
        cr_sp = _sweep(other_sk)
        ver_in = score_wording_rule(in_sp["b_rows"], in_sp["c_rows"], in_sp["rand_b"])
        ver_cr = score_wording_rule(cr_sp["b_rows"], cr_sp["c_rows"], in_sp["rand_b"])
        steer_results[sk] = {
            "base_python": base_py,
            "base_prose": base_pr,
            "diff_l2_norms_L12_L21": {f"L{l}": round(float(np.linalg.norm(diffs[sk][l])), 3) for l in (*STEER_LAYERS, 21)},
            "verdict_in_split": ver_in,
            "verdict_cross_split": ver_cr,
            "in_split_b_push_to_prose": in_sp["b_rows"],
            "in_split_c_push_to_code": in_sp["c_rows"],
            "in_split_controls_extra_b": in_sp["extra_rows_b"],
            "in_split_controls_extra_c": in_sp["extra_rows_c"],
            "rand_5seed_ctrl_b": {f"{k[0]}_a{k[1]}": v for k, v in in_sp["rand_b"].items()},
            "cross_split_vec_source": other_sk,
            "cross_split_b_push_to_prose": cr_sp["b_rows"],
            "cross_split_c_push_to_code": cr_sp["c_rows"],
        }
        print(f"  [VERDICT {sk}] in={ver_in['reading']} (b_L19={ver_in['best_b_d_L19H5_newest']:+.3f}, b_acc={ver_in['best_b_d_acc_any']:+.3f}, c_drop={ver_in['best_c_drop_L19H5_newest']:+.3f}) | cross={ver_cr['reading']}", flush=True)

    # Bonus 1-sec diagnostic: where does S2g (3 seeds) & S4g_s101 park L19H4 & L19H5 on compute_inc A3?
    sel_dir = Path(args.sel_ckpt_dir)
    s2g_park: dict[str, Any] = {}
    for arm_tag, dfn in (("untouched", None), ("S2g_s101", "delta_S2g_s101.pt"), ("S2g_s102", "delta_S2g_s102.pt"), ("S2g_s103", "delta_S2g_s103.pt")):
        if dfn is None:
            m06.load_state_dict(base_sd, strict=True)
        else:
            dp = sel_dir / dfn
            if not dp.exists():
                continue
            rt_mod.apply_saved_delta(m06, base_sd, dp)
        m06.eval()
        pr_l = ham_mod.capture_selected_heads_full_probs(m06, cinc_a3_ids, ((19, 4), (19, 5)), pad_id, batch_size=32)
        role_mass = {"L19H4": {}, "L19H5": {}}
        for i, it in enumerate(cinc_a3_its):
            iv = str(int(it["ans_str"]) - 1)
            qv = cinc_a3_ps[i].split("\n")[0].split("=")[0].strip()
            ids_i = cinc_a3_ids[i]
            for hi, hnm in ((0, "L19H4"), (1, "L19H5")):
                pv = pr_l[i][hi]
                for pos_j in range(len(ids_i)):
                    w = float(pv[pos_j])
                    if w < 1e-4:
                        continue
                    rk = classify_cinc_a3_token_role(tok, cinc_a3_ps[i], ids_i, iv, qv, pos_j)
                    role_mass[hnm][rk] = role_mass[hnm].get(rk, 0.0) + w / len(cinc_a3_its)
        s2g_park[arm_tag] = {h: {k: round(v, 4) for k, v in sorted(rm.items(), key=lambda kv: -kv[1])[:6]} for h, rm in role_mass.items()}
        print(f"  [PARK {arm_tag:9s}] L19H4={s2g_park[arm_tag]['L19H4']} | L19H5={s2g_park[arm_tag]['L19H5']}", flush=True)

    # STRICT RULE (b): UNLOAD GPU BEFORE CPU 5-FOLD PROBES!
    del m06, base_sd
    gc.collect()
    torch.cuda.empty_cache()

    # CPU PHASE: part (a) 5-fold linear probe per layer 0..27 (+ embed 0)
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    probe_out: dict[str, Any] = {}
    for sk in ("2a", "3a"):
        osk = "3a" if sk == "2a" else "2a"
        accs_cv, accs_cross = [], []
        first_ge95 = None
        for si in range(29):
            X = np.vstack([states[sk]["py"][si], states[sk]["pr"][si]])
            y = np.array([0] * len(states[sk]["py"][si]) + [1] * len(states[sk]["pr"][si]))
            cv = run_5fold_probe(X, y, PROBE_SEED + si)
            Xo = np.vstack([states[osk]["py"][si], states[osk]["pr"][si]])
            yo = np.array([0] * len(states[osk]["py"][si]) + [1] * len(states[osk]["pr"][si]))
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0, random_state=PROBE_SEED))
            clf.fit(X, y)
            cr = round(float((clf.predict(Xo) == yo).mean()), 5)
            lbl_s = "embed" if si == 0 else f"after_L{si-1}"
            accs_cv.append({"state_idx": si, "label": lbl_s, "cv_5fold": cv, "cross_to_" + osk: cr})
            if si >= 1 and first_ge95 is None and cv >= 0.95:
                first_ge95 = si - 1
        probe_out[sk] = {"first_layer_ge_095": first_ge95, "embed_cv_5fold": accs_cv[0]["cv_5fold"], "by_state_0_to_28": accs_cv}
        print(f"  [PROBE {sk}] embed={accs_cv[0]['cv_5fold']:.4f} first_layer_ge_095=L{first_ge95}", flush=True)

    report = {
        "status": "OK",
        "authority_ref": "AUTHOR'S NOTE 2026-12-06 ~15:35 PT (paper/PR agent)",
        "fp32_readout_note": "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; the bf16 read-out matches on 379 (bs=32).",
        "prediction": "WORDING_SETS_THE_RULE",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "part_a_where_readable_5fold": probe_out,
        "parts_bcd_steering": steer_results,
        "bonus_s2g_cinc_A3_attn_role_mass": s2g_park,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={sha256_file(out_p)}) in {report['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default=str(Path.home() / ".cache/huggingface/hub"))
    ap.add_argument("--sel-ckpt-dir", default=str(Path.home() / "systemone/saved_livesync_ckpts/selective_repair"))
    ap.add_argument("--out-json", default=str(OUT_DIR_DEFAULT / "exploratory_wording_sets_rule_report.json"))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
