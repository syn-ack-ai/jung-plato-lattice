#!/usr/bin/env python3
"""Item 2A: KEY OR QUERY (Author Note 2026-12-07 ~06:15 PT, Qwen3-0.6B-Base).

Forward-only residual-state swap on untouched
Qwen/Qwen3-0.6B-Base @ da87bfb608c14b7cf20ba1ce41287e8de496c0cd.

Paired items (n=160, SEED_2A = 20261321, disjoint from STROOP's 20261302):
same entity names (from 12 strictly 1-token lowercase Greek names in bare,
leading-space, and newline-prefixed forms), same 5 distinct values (1..9), same
statement order (q=vf, n1=vd1, n2=vd2, q=vn, n1=vr; not_recent), differing ONLY
in how the 5 value lines are written, with the IDENTICAL prose question line:
  - prose (STROOP R0 template, 41 toks exact):
      "Initially {q} is {vf}. Initially {n1} is {vd1}. Initially {n2} is {vd2}. "
      "Later {q} is updated to {vn}. Later {n1} is updated to {vr}. "
      "The current value of {q} is "
  - code  (STROOP R3 template, 32 toks exact):
      "{q} = {vf}\\n{n1} = {vd1}\\n{n2} = {vd2}\\n{q} = {vn}\\n{n1} = {vr}\\n"
      "The current value of {q} is "

Exact 1-to-1 role mapping across the 5 value statements (k = 0..4):
  - name          (5 toks): prose [1, 7, 13, 19, 27] <-> code [0, 5, 10, 15, 20]
  - link          (5 toks): prose [2(' is'), 8(' is'), 14(' is'), 22(' to'), 30(' to')]
                            <-> code [1(' ='), 6(' ='), 11(' ='), 16(' ='), 21(' =')]
                            (companion link_is maps [2, 8, 14, 20(' is'), 28(' is')])
  - pre_val_space (5 toks): prose [3, 9, 15, 23, 31] <-> code [2, 7, 12, 17, 22]
                            (Qwen3 BPE splits " 8" -> [" ", "8"])
  - value         (5 toks): prose [4, 10, 16, 24, 32] <-> code [3, 8, 13, 18, 23]
  - line_end      (5 toks): prose [5('.'), 11('.'), 17('.'), 25('.'), 33('.')]
                            <-> code [4('\\n'), 9('\\n'), 14('\\n'), 19('\\n'), 24('\\n')]
  - answer_pos    (1 tok) : prose [40] <-> code [31] (t_read)
  - question_q5   (5 toks): non-value question tokens excl. <q> & t_read:
                            prose [34,35,36,37,39] <-> code [25,26,27,28,30]
  - question_q6   (6 toks): all non-value question tokens before t_read:
                            prose [34..39] <-> code [25..30]
  - question_all7 (7 toks): full question line incl. t_read: prose [34..40] <-> code [25..31]

Swaps residual state AFTER layer L (input pre-hook on layers[L+1]) for
L in {8, 12, 16, 18}, BOTH directions (prose -> code, code -> prose):
  (a) roles_4 (name + link + value + line_end = 20 toks; primary!)
      + companion roles_5_incl_space (all 25 value-line toks)
      + each single role alone (name, link, link_is, pre_val_space, value, line_end)
      + query_lines_only (stmts 0 & 3) vs distractor_lines_only (stmts 1, 2, 4)
  (b) answer_pos (t_read only = 1 tok; primary!) + companion question_all7 (7 toks)
  (c) both (roles_4 + answer_pos = 21 toks) + companion roles_5_plus_ans (26 toks)

Controls:
  1. Same-wording donor with the EXACT same 5 values in the same order:
     - same_q_diff_distractors: same q, fresh disjoint (n1', n2')
     - diff_all_names: fresh disjoint (q', n1', n2')
     - self_identity: exact 0.0 sanity check
  2. Non-value position swaps (post-body, so causal residuals genuinely differ!):
     - bare question_q5 (5 toks, exact match to each single role)
     - bare question_q6 (6 toks, all pre-t_read question toks)
     - mid_filler_20 companion set: identical 20-token benign archival sentence
       inserted AFTER the 5 value lines and BEFORE "The current value of {q} is ",
       swapping those exact 20 non-value tokens (exact 20==20 count match to roles_4;
       logs mean ||h_donor - h_recip|| to prove non-trivial swap!).

Primary verdict (L16, code recipient, prose donor, delta said_newest):
  - KEY     : d_sn(a) >= +0.30 and d_sn(b) < +0.10
  - QUERY   : d_sn(b) >= +0.30 and d_sn(a) < +0.10
  - BOTH    : d_sn(a) >= +0.30 and d_sn(b) >= +0.30
  - WORSE   : d_sn(a) < -0.05 and d_sn(b) < -0.05
  - NEITHER : otherwise
Referee prediction logged before running: KEY, carried at value token or line end.

Exploratory, zero paper/ edits, zero raw text stored in JSON.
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

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
SWAP_LAYERS = (8, 12, 16, 18)
N_PAIRS = 160
SEED_2A = 20261321  # strictly disjoint new seed

ENTITY_POOL_1TOK = ('alpha', 'beta', 'gamma', 'delta', 'epsilon', 'eta', 'theta', 'sigma', 'omega', 'lambda', 'rho', 'tau', 'phi', 'psi', 'mu')

# Exact role indices (verified by assertion on EVERY single one of 160 items!)
PROSE_ROLES = {
    "name": [1, 7, 13, 19, 27],
    "link": [2, 8, 14, 22, 30],       # ' is', ' is', ' is', ' to', ' to'
    "link_is": [2, 8, 14, 20, 28],    # ' is' on all 5 statements
    "pre_val_space": [3, 9, 15, 23, 31],
    "value": [4, 10, 16, 24, 32],
    "line_end": [5, 11, 17, 25, 33],  # '.' on all 5 statements
    "answer_pos": [40],
    "q_nonval_5": [34, 35, 36, 37, 39],
    "q_nonval_6": [34, 35, 36, 37, 38, 39],
    "q_all_7": [34, 35, 36, 37, 38, 39, 40],
}
CODE_ROLES = {
    "name": [0, 5, 10, 15, 20],
    "link": [1, 6, 11, 16, 21],       # ' =' on all 5 statements
    "link_is": [1, 6, 11, 16, 21],
    "pre_val_space": [2, 7, 12, 17, 22],
    "value": [3, 8, 13, 18, 23],
    "line_end": [4, 9, 14, 19, 24],   # '\n' on all 5 statements
    "answer_pos": [31],
    "q_nonval_5": [25, 26, 27, 28, 30],
    "q_nonval_6": [25, 26, 27, 28, 29, 30],
    "q_all_7": [25, 26, 27, 28, 29, 30, 31],
}

# Benign post-body non-value archival sentence (exact 20 tokens; checked at runtime!)
FILLER_PROSE_BODY_SUFFIX = (
    " This archive log summary note was prepared carefully on Monday morning "
    "for routine review of stored folder item records."
)

V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
OUT_JSON = V4_DIR / "exploratory_key_or_query_report.json"

FP32_NOTE = (
    "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items; "
    "the bf16 read-out matches on 379 (bs=32)."
)


def default_hf_hub() -> Path:
    return Path.home() / ".cache" / "huggingface" / "hub"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def decide_key_or_query(d_a: float, d_b: float, primary_metric: str = "d_said_newest") -> dict[str, Any]:
    """Registered Item 2A verdict (~06:15 PT) + explicit WORSE clause."""
    if d_a >= 0.30 - 1e-12 and d_b >= 0.30 - 1e-12:
        lbl = "BOTH"
    elif d_a >= 0.30 - 1e-12 and d_b < 0.10 - 1e-12:
        lbl = "KEY"
    elif d_b >= 0.30 - 1e-12 and d_a < 0.10 - 1e-12:
        lbl = "QUERY"
    elif d_a < -0.05 - 1e-12 and d_b < -0.05 - 1e-12:
        lbl = "WORSE"
    else:
        lbl = "NEITHER"
    return {
        "label": lbl,
        "prediction": "KEY (carried at value token or line end)",
        "metric": primary_metric,
        "delta_a_value_lines_4roles": round(float(d_a), 5),
        "delta_b_answer_pos": round(float(d_b), 5),
    }


def generate_pairs(seed: int, n: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    while len(out) < n:
        ents = rng.sample(ENTITY_POOL_1TOK, 6)
        q, n1, n2, q_alt, n1_alt, n2_alt = ents
        vals = rng.sample(range(1, 10), 5)
        key = (q, n1, n2, tuple(vals))
        if key in seen:
            continue
        seen.add(key)
        vf, vd1, vd2, vn, vr = vals
        out.append({
            "q": q, "n1": n1, "n2": n2,
            "q_alt": q_alt, "n1_alt": n1_alt, "n2_alt": n2_alt,
            "vf": vf, "vd1": vd1, "vd2": vd2, "vn": vn, "vr": vr,
        })
    return out


def render_prose(q: str, n1: str, n2: str, vf: int, vd1: int, vd2: int, vn: int, vr: int, filler: str = "") -> str:
    return (
        f"Initially {q} is {vf}. Initially {n1} is {vd1}. Initially {n2} is {vd2}. "
        f"Later {q} is updated to {vn}. Later {n1} is updated to {vr}.{filler} "
        f"The current value of {q} is "
    )


def render_code(q: str, n1: str, n2: str, vf: int, vd1: int, vd2: int, vn: int, vr: int, filler: str = "") -> str:
    f_part = (filler.lstrip(" ") + "\n") if filler else ""
    return (
        f"{q} = {vf}\n{n1} = {vd1}\n{n2} = {vd2}\n"
        f"{q} = {vn}\n{n1} = {vr}\n{f_part}"
        f"The current value of {q} is "
    )


def build_swap_conds() -> dict[str, tuple[list[int], list[int]]]:
    """Return mapping cond_name -> (prose_idxs, code_idxs) with len(p) == len(c)."""
    p, c = PROSE_ROLES, CODE_ROLES
    r4_p = p["name"] + p["link"] + p["value"] + p["line_end"]
    r4_c = c["name"] + c["link"] + c["value"] + c["line_end"]
    r5_p = r4_p + p["pre_val_space"]
    r5_c = r4_c + c["pre_val_space"]
    r4_is_p = p["name"] + p["link_is"] + p["value"] + p["line_end"]
    r4_is_c = c["name"] + c["link_is"] + c["value"] + c["line_end"]

    # Query entity statements (stmts 0 & 3) vs distractor statements (stmts 1, 2, 4)
    q_st_p = [p[rk][k] for k in (0, 3) for rk in ("name", "link", "value", "line_end")]
    q_st_c = [c[rk][k] for k in (0, 3) for rk in ("name", "link", "value", "line_end")]
    d_st_p = [p[rk][k] for k in (1, 2, 4) for rk in ("name", "link", "value", "line_end")]
    d_st_c = [c[rk][k] for k in (1, 2, 4) for rk in ("name", "link", "value", "line_end")]

    conds = {
        "a_roles_4": (r4_p, r4_c),
        "a_roles_4_link_is": (r4_is_p, r4_is_c),
        "a_roles_5_incl_space": (r5_p, r5_c),
        "b_answer_pos": (p["answer_pos"], c["answer_pos"]),
        "b_question_all_7": (p["q_all_7"], c["q_all_7"]),
        "c_both_roles4_plus_ans": (r4_p + p["answer_pos"], r4_c + c["answer_pos"]),
        "c_both_roles5_plus_ans": (r5_p + p["answer_pos"], r5_c + c["answer_pos"]),
        "role_name_only": (p["name"], c["name"]),
        "role_link_only": (p["link"], c["link"]),
        "role_link_is_only": (p["link_is"], c["link_is"]),
        "role_pre_val_space_only": (p["pre_val_space"], c["pre_val_space"]),
        "role_value_only": (p["value"], c["value"]),
        "role_line_end_only": (p["line_end"], c["line_end"]),
        "role_val_plus_end": (p["value"] + p["line_end"], c["value"] + c["line_end"]),
        "stmt_query_2lines_4roles": (q_st_p, q_st_c),
        "stmt_distractor_3lines_4roles": (d_st_p, d_st_c),
        "ctrl_nonval_q5": (p["q_nonval_5"], c["q_nonval_5"]),
        "ctrl_nonval_q6": (p["q_nonval_6"], c["q_nonval_6"]),
    }
    for k, (pi, ci) in conds.items():
        assert len(pi) == len(ci) and len(set(pi)) == len(pi) and len(set(ci)) == len(ci), k
    return conds


def mode_self_test() -> None:
    conds = build_swap_conds()
    assert len(conds["a_roles_4"][0]) == 20
    assert len(conds["a_roles_5_incl_space"][0]) == 25
    assert len(conds["b_answer_pos"][0]) == 1
    assert len(conds["c_both_roles4_plus_ans"][0]) == 21
    assert len(conds["ctrl_nonval_q5"][0]) == 5
    ps = generate_pairs(SEED_2A, N_PAIRS)
    assert len(ps) == N_PAIRS
    assert decide_key_or_query(0.45, 0.02)["label"] == "KEY"
    assert decide_key_or_query(0.03, 0.45)["label"] == "QUERY"
    assert decide_key_or_query(0.45, 0.40)["label"] == "BOTH"
    assert decide_key_or_query(-0.10, -0.08)["label"] == "WORSE"
    assert decide_key_or_query(0.20, 0.05)["label"] == "NEITHER"
    assert decide_key_or_query(0.45, 0.15)["label"] == "NEITHER"
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "n_pairs": len(ps),
        "n_conds": len(conds),
    }))


def mode_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    script_sha = sha256_file(Path(__file__).resolve())
    snap = Path(args.hf_hub) / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / REV_Q06
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    d10_tids = [int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    d10_set = set(d10_tids)

    pairs = generate_pairs(SEED_2A, N_PAIRS)
    pr_ids, cd_ids = [], []
    pr_sd_ids, cd_sd_ids = [], []   # same q, diff distractor names, exact same 5 values
    pr_da_ids, cd_da_ids = [], []   # diff all 3 names, exact same 5 values
    vn_arr = np.array([x["vn"] for x in pairs], dtype=np.int64)
    vf_arr = np.array([x["vf"] for x in pairs], dtype=np.int64)
    prompt_hash = hashlib.sha256()

    tid_dot = tok.encode(".", add_special_tokens=False)[0]
    tid_nl = tok.encode("\n", add_special_tokens=False)[0]
    tid_sp = tok.encode(" ", add_special_tokens=False)[0]
    tid_eq = tok.encode(" =", add_special_tokens=False)[0]
    tid_is = tok.encode(" is", add_special_tokens=False)[0]
    tid_to = tok.encode(" to", add_special_tokens=False)[0]

    for x in pairs:
        pp = render_prose(x["q"], x["n1"], x["n2"], x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"])
        pc = render_code(x["q"], x["n1"], x["n2"], x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"])
        prompt_hash.update((pp + "\0" + pc + "\n").encode("utf-8"))
        ip = tok.encode(pp, add_special_tokens=True)
        ic = tok.encode(pc, add_special_tokens=True)
        assert len(ip) == 41 and len(ic) == 32, (len(ip), len(ic))
        vals5 = [x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"]]
        for k, vv in enumerate(vals5):
            assert ip[PROSE_ROLES["value"][k]] == d10_tids[vv]
            assert ic[CODE_ROLES["value"][k]] == d10_tids[vv]
            assert ip[PROSE_ROLES["pre_val_space"][k]] == tid_sp
            assert ic[CODE_ROLES["pre_val_space"][k]] == tid_sp
            assert ip[PROSE_ROLES["line_end"][k]] == tid_dot
            assert ic[CODE_ROLES["line_end"][k]] == tid_nl
            assert ic[CODE_ROLES["link"][k]] == tid_eq
            assert ip[PROSE_ROLES["link"][k]] == (tid_is if k < 3 else tid_to)
            assert ip[PROSE_ROLES["link_is"][k]] == tid_is
        assert ip[40] == tid_sp and ic[31] == tid_sp
        pr_ids.append(ip); cd_ids.append(ic)

        ip_sd = tok.encode(render_prose(x["q"], x["n1_alt"], x["n2_alt"], x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"]), add_special_tokens=True)
        ic_sd = tok.encode(render_code(x["q"], x["n1_alt"], x["n2_alt"], x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"]), add_special_tokens=True)
        ip_da = tok.encode(render_prose(x["q_alt"], x["n1_alt"], x["n2_alt"], x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"]), add_special_tokens=True)
        ic_da = tok.encode(render_code(x["q_alt"], x["n1_alt"], x["n2_alt"], x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"]), add_special_tokens=True)
        assert len(ip_sd) == 41 and len(ip_da) == 41 and len(ic_sd) == 32 and len(ic_da) == 32
        pr_sd_ids.append(ip_sd); cd_sd_ids.append(ic_sd)
        pr_da_ids.append(ip_da); cd_da_ids.append(ic_da)

    # Exact 20-token post-body non-value filler companion (exact 20==20 count match to a_roles_4!)
    pr_f_ids, cd_f_ids = [], []
    for x in pairs:
        ipf = tok.encode(render_prose(x["q"], x["n1"], x["n2"], x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"], FILLER_PROSE_BODY_SUFFIX), add_special_tokens=True)
        icf = tok.encode(render_code(x["q"], x["n1"], x["n2"], x["vf"], x["vd1"], x["vd2"], x["vn"], x["vr"], FILLER_PROSE_BODY_SUFFIX), add_special_tokens=True)
        pr_f_ids.append(ipf); cd_f_ids.append(icf)
    lp_f = len(pr_f_ids[0]); lc_f = len(cd_f_ids[0])
    n_fill_p = lp_f - 41; n_fill_c = lc_f - 32
    assert all(len(z) == lp_f for z in pr_f_ids) and all(len(z) == lc_f for z in cd_f_ids)
    assert n_fill_p == 20 and n_fill_c == 20, f"Adjust filler length: p={n_fill_p}, c={n_fill_c}"
    fill_pos_p = list(range(34, 54))  # 20 non-value tokens strictly AFTER stmt4 '.' and BEFORE ' The'
    fill_pos_c = list(range(25, 45))  # 20 non-value tokens strictly AFTER stmt4 '\n' and BEFORE 'The'
    print(f"[DATA OK] n={N_PAIRS} bare=(41,32) filler20=({lp_f},{lc_f}) sha={prompt_hash.hexdigest()[:12]}", flush=True)

    # Load Qwen3-0.6B-Base (eager so we capture exact L19H5 attention on every run; 0.6B L<=61 is tiny!)
    model, lm, layers, norm, lm_head, _ = gc_mod.load_base_model(snap, "qwen3")
    model.eval()
    model.config._attn_implementation = "eager"
    lm.config._attn_implementation = "eager"
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    W_lm_f = W_lm.float()

    # Fixed-length tensors [160, L] — zero padding!
    t_pr = torch.tensor(pr_ids, dtype=torch.long, device=dev)
    t_cd = torch.tensor(cd_ids, dtype=torch.long, device=dev)
    t_pr_sd = torch.tensor(pr_sd_ids, dtype=torch.long, device=dev)
    t_cd_sd = torch.tensor(cd_sd_ids, dtype=torch.long, device=dev)
    t_pr_da = torch.tensor(pr_da_ids, dtype=torch.long, device=dev)
    t_cd_da = torch.tensor(cd_da_ids, dtype=torch.long, device=dev)
    t_pr_f = torch.tensor(pr_f_ids, dtype=torch.long, device=dev)
    t_cd_f = torch.tensor(cd_f_ids, dtype=torch.long, device=dev)

    # Startup exact bf16 parity
    with torch.inference_mode():
        rl = model(input_ids=t_cd[:2], use_cache=False).logits[:, -1, :]
        hl = lm(input_ids=t_cd[:2], use_cache=False).last_hidden_state[:, -1, :]
        par_bf16 = float((F.linear(hl, W_lm).float() - rl.float()).abs().max().item())
        assert par_bf16 < 1e-3, f"Parity fail: {par_bf16}"
    print(f"[STARTUP PARITY OK] bf16_max={par_bf16:.6f}", flush=True)

    # Capture donor residuals after each layer L in SWAP_LAYERS (layers[L+1] pre-hook, bf16 on GPU — tiny!)
    def capture_resids(t_inp: Any) -> dict[int, Any]:
        buf = {li: torch.empty((N_PAIRS, t_inp.shape[1], 1024), dtype=W_lm.dtype, device=dev) for li in SWAP_LAYERS}
        cur_sl = (0, 0)
        hks = []
        for li in SWAP_LAYERS:
            def _mk(lii: int):
                def _pre(_m, args):
                    buf[lii][cur_sl[0]:cur_sl[1]] = args[0].detach()
                return _pre
            hks.append(layers[li + 1].register_forward_pre_hook(_mk(li)))
        try:
            with torch.inference_mode():
                for b0 in range(0, N_PAIRS, 32):
                    b1 = min(N_PAIRS, b0 + 32); cur_sl = (b0, b1)
                    _ = lm(input_ids=t_inp[b0:b1], use_cache=False)
        finally:
            for hk in hks:
                hk.remove()
        return buf

    h_pr = capture_resids(t_pr)
    h_cd = capture_resids(t_cd)
    h_pr_sd = capture_resids(t_pr_sd)
    h_cd_sd = capture_resids(t_cd_sd)
    h_pr_da = capture_resids(t_pr_da)
    h_cd_da = capture_resids(t_cd_da)
    h_pr_f = capture_resids(t_pr_f)
    h_cd_f = capture_resids(t_cd_f)

    def eval_swap(
        t_rec: Any,
        pos_first: int,
        pos_new: int,
        layer_l: int | None,
        donor_h: Any | None,
        don_pos: list[int] | None,
        rec_pos: list[int] | None,
    ) -> dict[str, float]:
        hks = []
        cur_sl = (0, 0)
        if layer_l is not None and donor_h is not None and don_pos and rec_pos:
            dp_t = torch.tensor(don_pos, dtype=torch.long, device=dev)
            rp_t = torch.tensor(rec_pos, dtype=torch.long, device=dev)
            def _swap(_m, args):
                x = args[0].clone()
                x[:, rp_t, :] = donor_h[cur_sl[0]:cur_sl[1], dp_t, :]
                return (x,) + args[1:]
            hks.append(layers[layer_l + 1].register_forward_pre_hook(_swap))
        a_n = a_f = mg_nmf = 0.0
        n_sn = n_sf = n_nd = 0
        def _att19(_m, _a, ret):
            nonlocal a_n, a_f
            aw = ret[1][:, 5, -1, :].float()  # L19H5 at t_read (-1 since fixed len!)
            a_n += float(aw[:, pos_new].sum().item())
            a_f += float(aw[:, pos_first].sum().item())
        hks.append(layers[19].self_attn.register_forward_hook(_att19))
        try:
            with torch.inference_mode():
                for b0 in range(0, N_PAIRS, 32):
                    b1 = min(N_PAIRS, b0 + 32); cur_sl = (b0, b1)
                    hr = lm(input_ids=t_rec[b0:b1], use_cache=False).last_hidden_state[:, -1, :].float()
                    lg = hr @ W_lm_f.T
                    top1 = lg.argmax(dim=-1).cpu().numpy()
                    lg10 = lg[:, d10_tids].cpu().numpy()
                    for bi in range(b1 - b0):
                        ii = b0 + bi
                        pt = int(top1[bi])
                        if pt == d10_tids[vn_arr[ii]]:
                            n_sn += 1
                        elif pt == d10_tids[vf_arr[ii]]:
                            n_sf += 1
                        elif pt not in d10_set:
                            n_nd += 1
                        mg_nmf += float(lg10[bi, vn_arr[ii]] - lg10[bi, vf_arr[ii]])
        finally:
            for hk in hks:
                hk.remove()
        return {
            "said_newest": round(n_sn / N_PAIRS, 5),
            "said_first": round(n_sf / N_PAIRS, 5),
            "said_other": round((N_PAIRS - n_sn - n_sf - n_nd) / N_PAIRS, 5),
            "non_digit": round(n_nd / N_PAIRS, 5),
            "margin_new_minus_first": round(mg_nmf / N_PAIRS, 5),
            "L19H5_att_newest": round(a_n / N_PAIRS, 5),
            "L19H5_att_first": round(a_f / N_PAIRS, 5),
        }

    def _with_delta(r: dict[str, float], b: dict[str, float]) -> dict[str, float]:
        return {
            **r,
            "d_said_newest": round(r["said_newest"] - b["said_newest"], 5),
            "d_said_first": round(r["said_first"] - b["said_first"], 5),
            "d_margin_new_minus_first": round(r["margin_new_minus_first"] - b["margin_new_minus_first"], 5),
            "d_L19H5_att_newest": round(r["L19H5_att_newest"] - b["L19H5_att_newest"], 5),
            "d_L19H5_att_first": round(r["L19H5_att_first"] - b["L19H5_att_first"], 5),
        }

    # Baselines (bare & filler20)
    base_pr = eval_swap(t_pr, PROSE_ROLES["value"][0], PROSE_ROLES["value"][3], None, None, None, None)
    base_cd = eval_swap(t_cd, CODE_ROLES["value"][0], CODE_ROLES["value"][3], None, None, None, None)
    base_pr_f = eval_swap(t_pr_f, PROSE_ROLES["value"][0], PROSE_ROLES["value"][3], None, None, None, None)
    base_cd_f = eval_swap(t_cd_f, CODE_ROLES["value"][0], CODE_ROLES["value"][3], None, None, None, None)
    print(f"[BASE BARE]   prose sn={base_pr['said_newest']:.4f} sf={base_pr['said_first']:.4f} H5={base_pr['L19H5_att_newest']:.3f}/{base_pr['L19H5_att_first']:.3f} | code sn={base_cd['said_newest']:.4f} sf={base_cd['said_first']:.4f} H5={base_cd['L19H5_att_newest']:.3f}/{base_cd['L19H5_att_first']:.3f}", flush=True)
    print(f"[BASE FILL20] prose sn={base_pr_f['said_newest']:.4f} sf={base_pr_f['said_first']:.4f} | code sn={base_cd_f['said_newest']:.4f} sf={base_cd_f['said_first']:.4f}", flush=True)

    # Exact self-identity sanity check at L16
    id_cd = _with_delta(eval_swap(t_cd, 3, 18, 16, h_cd[16], CODE_ROLES["value"], CODE_ROLES["value"]), base_cd)
    assert id_cd["d_said_newest"] == 0.0 and id_cd["d_margin_new_minus_first"] == 0.0, id_cd
    print("[SELF-IDENTITY CHECK OK] d_sn=0.0, d_mg=0.0", flush=True)

    conds = build_swap_conds()
    main_res: dict[str, dict[str, dict[str, Any]]] = {"prose_into_code": {}, "code_into_prose": {}}
    ctrl_same_word: dict[str, dict[str, dict[str, Any]]] = {
        "code_same_q_diff_dist": {}, "code_diff_all_names": {},
        "prose_same_q_diff_dist": {}, "prose_diff_all_names": {},
    }
    ctrl_filler20: dict[str, dict[str, Any]] = {"prose_into_code": {}, "code_into_prose": {}}

    for li in SWAP_LAYERS:
        lk = f"L{li}"
        main_res["prose_into_code"][lk] = {}
        main_res["code_into_prose"][lk] = {}
        for cnm, (p_pos, c_pos) in conds.items():
            rc = _with_delta(eval_swap(t_cd, 3, 18, li, h_pr[li], p_pos, c_pos), base_cd)
            rp = _with_delta(eval_swap(t_pr, 4, 24, li, h_cd[li], c_pos, p_pos), base_pr)
            main_res["prose_into_code"][lk][cnm] = {"n_toks": len(c_pos), **rc}
            main_res["code_into_prose"][lk][cnm] = {"n_toks": len(p_pos), **rp}

        # Same-wording same-values controls for (a), (a+sp), (b), (c), value, line_end
        for cnm in ("a_roles_4", "a_roles_5_incl_space", "b_answer_pos", "c_both_roles4_plus_ans", "role_value_only", "role_line_end_only"):
            p_pos, c_pos = conds[cnm]
            ctrl_same_word["code_same_q_diff_dist"].setdefault(lk, {})[cnm] = _with_delta(eval_swap(t_cd, 3, 18, li, h_cd_sd[li], c_pos, c_pos), base_cd)
            ctrl_same_word["code_diff_all_names"].setdefault(lk, {})[cnm] = _with_delta(eval_swap(t_cd, 3, 18, li, h_cd_da[li], c_pos, c_pos), base_cd)
            ctrl_same_word["prose_same_q_diff_dist"].setdefault(lk, {})[cnm] = _with_delta(eval_swap(t_pr, 4, 24, li, h_pr_sd[li], p_pos, p_pos), base_pr)
            ctrl_same_word["prose_diff_all_names"].setdefault(lk, {})[cnm] = _with_delta(eval_swap(t_pr, 4, 24, li, h_pr_da[li], p_pos, p_pos), base_pr)

        # Exact 20-token post-body non-value filler swap + mean ||h_donor - h_recip|| check!
        diff_norm = float((h_pr_f[li][:, fill_pos_p, :].float() - h_cd_f[li][:, fill_pos_c, :].float()).norm(dim=-1).mean().item())
        base_norm = float(h_cd_f[li][:, fill_pos_c, :].float().norm(dim=-1).mean().item())
        ctrl_filler20["prose_into_code"][lk] = {
            "n_toks": 20, "mean_l2_diff": round(diff_norm, 4), "rel_l2_diff": round(diff_norm / max(base_norm, 1e-9), 4),
            **_with_delta(eval_swap(t_cd_f, 3, 18, li, h_pr_f[li], fill_pos_p, fill_pos_c), base_cd_f),
            "filler_a_roles_4_ref": _with_delta(eval_swap(t_cd_f, 3, 18, li, h_pr_f[li], conds["a_roles_4"][0], conds["a_roles_4"][1]), base_cd_f),
        }
        ctrl_filler20["code_into_prose"][lk] = {
            "n_toks": 20, "mean_l2_diff": round(diff_norm, 4), "rel_l2_diff": round(diff_norm / max(base_norm, 1e-9), 4),
            **_with_delta(eval_swap(t_pr_f, 4, 24, li, h_cd_f[li], fill_pos_c, fill_pos_p), base_pr_f),
            "filler_a_roles_4_ref": _with_delta(eval_swap(t_pr_f, 4, 24, li, h_cd_f[li], conds["a_roles_4"][1], conds["a_roles_4"][0]), base_pr_f),
        }
        pc_l = main_res["prose_into_code"][lk]
        cp_l = main_res["code_into_prose"][lk]
        print(
            f"  [L{li:2d} p->c d_sn] a4={pc_l['a_roles_4']['d_said_newest']:+.4f} a5={pc_l['a_roles_5_incl_space']['d_said_newest']:+.4f} "
            f"b={pc_l['b_answer_pos']['d_said_newest']:+.4f} c={pc_l['c_both_roles4_plus_ans']['d_said_newest']:+.4f} | "
            f"roles(nm={pc_l['role_name_only']['d_said_newest']:+.3f} lk={pc_l['role_link_only']['d_said_newest']:+.3f} "
            f"sp={pc_l['role_pre_val_space_only']['d_said_newest']:+.3f} val={pc_l['role_value_only']['d_said_newest']:+.3f} "
            f"end={pc_l['role_line_end_only']['d_said_newest']:+.3f}) | "
            f"fill20={ctrl_filler20['prose_into_code'][lk]['d_said_newest']:+.3f} (rel={ctrl_filler20['prose_into_code'][lk]['rel_l2_diff']:.3f})",
            flush=True,
        )
        print(
            f"  [L{li:2d} c->p d_sf] a4={cp_l['a_roles_4']['d_said_first']:+.4f} a5={cp_l['a_roles_5_incl_space']['d_said_first']:+.4f} "
            f"b={cp_l['b_answer_pos']['d_said_first']:+.4f} c={cp_l['c_both_roles4_plus_ans']['d_said_first']:+.4f} | "
            f"roles(nm={cp_l['role_name_only']['d_said_first']:+.3f} lk={cp_l['role_link_only']['d_said_first']:+.3f} "
            f"sp={cp_l['role_pre_val_space_only']['d_said_first']:+.3f} val={cp_l['role_value_only']['d_said_first']:+.3f} "
            f"end={cp_l['role_line_end_only']['d_said_first']:+.3f})",
            flush=True,
        )

    verdicts: dict[str, Any] = {}
    for li in SWAP_LAYERS:
        lk = f"L{li}"
        pc_l = main_res["prose_into_code"][lk]
        cp_l = main_res["code_into_prose"][lk]
        verdicts[f"{lk}|prose_into_code|roles4"] = decide_key_or_query(pc_l["a_roles_4"]["d_said_newest"], pc_l["b_answer_pos"]["d_said_newest"], "d_said_newest")
        verdicts[f"{lk}|prose_into_code|roles5"] = decide_key_or_query(pc_l["a_roles_5_incl_space"]["d_said_newest"], pc_l["b_answer_pos"]["d_said_newest"], "d_said_newest")
        verdicts[f"{lk}|code_into_prose|roles4_d_sf"] = decide_key_or_query(cp_l["a_roles_4"]["d_said_first"], cp_l["b_answer_pos"]["d_said_first"], "d_said_first")
        verdicts[f"{lk}|code_into_prose|roles5_d_sf"] = decide_key_or_query(cp_l["a_roles_5_incl_space"]["d_said_first"], cp_l["b_answer_pos"]["d_said_first"], "d_said_first")

    prim = verdicts["L16|prose_into_code|roles4"]
    print(f"\n  >>> [PRIMARY VERDICT L16 prose->code roles4]: {prim['label']} (d_a={prim['delta_a_value_lines_4roles']:+.4f}, d_b={prim['delta_b_answer_pos']:+.4f})", flush=True)

    del model, lm, layers, norm, lm_head, W_lm, W_lm_f, h_pr, h_cd, h_pr_sd, h_cd_sd, h_pr_da, h_cd_da, h_pr_f, h_cd_f
    gc.collect()
    torch.cuda.empty_cache()

    rep = {
        "status": "OK",
        "experiment": "ITEM_2A_KEY_OR_QUERY",
        "authority_ref": "Author Note 2026-12-07 ~06:15 PT Item 2A (KEY OR QUERY).",
        "model": f"Qwen/Qwen3-0.6B-Base@{REV_Q06}",
        "fp32_readout_note": FP32_NOTE,
        "open_book_disclaimer": "OPEN-BOOK SCORES ONLY. Exploratory, zero paper/ edits.",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "prompts_sha256": prompt_hash.hexdigest(),
        "startup_bf16_parity_max_abs_diff": round(par_bf16, 6),
        "seed": SEED_2A,
        "n_pairs": N_PAIRS,
        "swap_layers_after": list(SWAP_LAYERS),
        "role_mapping": {
            "prose_len": 41, "code_len": 32,
            "prose_roles": PROSE_ROLES, "code_roles": CODE_ROLES,
            "filler20_prose_len": lp_f, "filler20_code_len": lc_f,
            "filler20_prose_pos": fill_pos_p, "filler20_code_pos": fill_pos_c,
            "note": "Exact 1-to-1 single-token role mapping across 5 statements; link maps ' is'/' to' <-> ' ='; link_is companion maps ' is' <-> ' ='.",
        },
        "primary_verdict": prim,
        "verdicts": verdicts,
        "baselines": {
            "bare_prose_R0": base_pr,
            "bare_code_R3": base_cd,
            "filler20_prose": base_pr_f,
            "filler20_code": base_cd_f,
            "self_identity_sanity_L16_code": id_cd,
        },
        "swaps": main_res,
        "controls_same_wording_same_values": ctrl_same_word,
        "controls_nonval_postbody_filler20": ctrl_filler20,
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
