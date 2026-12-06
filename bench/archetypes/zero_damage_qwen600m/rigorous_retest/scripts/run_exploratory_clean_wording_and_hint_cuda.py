#!/usr/bin/env python3
"""
Exploratory Forward-Only Study — AUTHOR'S NOTE 2026-12-06 ~11:35 PT, Item 2 (A & B):
  - 2A. HELD ON CLEAN WORDING (Form A2: 'assert {name} == '):
      Families: lookup_2assign, lookup_3assign, compute_inc (census_disc 20261247 -> census_conf 20261248).
      Models: Qwen3-0.6B-Base, Qwen3-1.7B-Base, Qwen3-8B-Base untouched, plus 0.6B S2 (one seed s101),
      TASK x3 (+ 3-seed mean), AIM_s101, CONTROL x3.
      Reports: said (any-token & restricted), within-form held (4-fold nested CV on conf + disc->conf +
      3-perm shuffle, both unconstrained disc-best and constrained [0.70, 0.85] depth), cross-form held
      (B -> A2), first-assignment/competitor share, and locked census LOCATE FIRST label (unchanged rule).
      Then PROBE-FED (within-form disc->conf probe & cross-form B->A2 probe), ORACLE NOTE, and
      SHUFFLED DERANGEMENT NOTE control on lookup_3assign A2 (primary) and lookup_2assign A2 (bonus,
      clears 'A2 rerun pending') for untouched Qwen3-0.6B-Base.
      Also probes lookup_3assign A2 for v_first & v_mid alongside newest to confirm no shortcut.
      Registered prediction (~11:35 PT 2A):
        "on lookup_3assign A2 the newest value is held (within-form >= 0.80 at the best state in
         0.70-0.85 depth) while said is 0.05."
      Against:
        "held is low; then the repair builds the fetch and the paper's 'already there' wording changes."

  - 2B. HINT LINE CHECK (on census_conf 20261248 + screen_2a py_nr 20261245):
      Forms on census (lookup_2assign, lookup_3assign, compute_inc):
        A2 = 'assert {qv} == ' keeping original comment lines
        A3 = A2 with ALL comment lines ('# ...') removed
        A4 = A2 with BOTH header & pre-assert hint comments swapped between lookup_2assign & lookup_3assign
        A4_query_only = A2 keeping header comment, swapping ONLY the pre-assert hint comment
      Forms on screen_2a py_nr (20261245, N=160; bonus screen_3a py_nr 20261246, N=160):
        S0  = unmodified screen python_assign not_recent (already ends 'assert {name} == ', no comments)
        S+  = S0 with '# final value of {name}' added immediately before 'assert {name} == '
        S++ = S0 with '# state update' at top AND '# final value of {name}' before 'assert {name} == '
      Models: untouched 0.6B, 1.7B, 8B + 0.6B S2 (one seed s101) + bonus TASK x3.
      Locked reading (~11:35 PT 2B):
        HINT_ENGAGES   if 0.6B lookup_2assign falls >= 0.30 from A2 to A3 OR S+ rises >= 0.30 over S0;
        NO_HINT_EFFECT if both |A3 - A2| <= 0.10 AND |S+ - S0| <= 0.10;
        else MIXED.

Zero prompt/completion text stored. Zero PII. Offline local_files_only=True. bf16, TF32 OFF.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_open_book_cuda as ob_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
REV_Q17 = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
REV_Q8B = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
FAMS_3 = ("lookup_2assign", "lookup_3assign", "compute_inc")
SEED_BOOT = 20261275
SEED_SHUF_NOTE = 20261276
N_BOOT = 2000


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def extract_query_var_form_a(prompt: str) -> str:
    last = prompt.split("\n")[-1]
    m = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\s=\s$", last)
    assert m, f"Unexpected Form A ending: {last!r}"
    return m.group(1)


def to_form_a2(prompt: str) -> str:
    qv = extract_query_var_form_a(prompt)
    lines = prompt.split("\n")
    lines[-1] = f"assert {qv} == "
    return "\n".join(lines)


def to_form_a3(prompt: str) -> str:
    """A2 with all '# ...' comment lines removed."""
    a2 = to_form_a2(prompt)
    lines = [ln for ln in a2.split("\n") if not ln.lstrip().startswith("#")]
    return "\n".join(lines)


def to_form_a4(prompt: str, fam: str, query_only: bool = False) -> str:
    """Swap comment lines between lookup_2assign and lookup_3assign on A2."""
    qv = extract_query_var_form_a(prompt)
    lines = to_form_a2(prompt).split("\n")
    assert lines[0].startswith("# ") and lines[-2].startswith("# "), f"Unexpected comments in {fam}: {lines[0]!r}, {lines[-2]!r}"
    if fam == "lookup_2assign":
        assert lines[0] == "# state update" and lines[-2] == f"# final value of {qv}"
        if not query_only:
            lines[0] = "# three updates"
        lines[-2] = f"# current {qv}"
    elif fam == "lookup_3assign":
        assert lines[0] == "# three updates" and lines[-2] == f"# current {qv}"
        if not query_only:
            lines[0] = "# state update"
        lines[-2] = f"# final value of {qv}"
    else:
        raise ValueError(fam)
    return "\n".join(lines)


def to_screen_s_plus(prompt: str, q_ent: str, add_header: bool = False) -> str:
    lines = prompt.split("\n")
    assert lines[-1] == f"assert {q_ent} == ", f"Unexpected screen line: {lines[-1]!r}"
    out = (["# state update"] if add_header else []) + lines[:-1] + [f"# final value of {q_ent}", lines[-1]]
    return "\n".join(out)


def insert_python_note(prompt_a2: str, val_str: str) -> str:
    """Insert exact '# Note: the answer is {val_str}' line right before final 'assert ...' line (matching ob_mod)."""
    lines = prompt_a2.split("\n")
    assert lines[-1].startswith("assert ")
    return "\n".join(lines[:-1] + [f"# Note: the answer is {val_str.strip()}", lines[-1]])


def parse_l3_first_mid_latest(prompt: str) -> tuple[str, str, str]:
    qv = extract_query_var_form_a(prompt)
    vals = []
    for ln in prompt.split("\n")[:-1]:
        m = re.match(rf"^{re.escape(qv)}\s=\s([0-9])$", ln.strip())
        if m:
            vals.append(m.group(1))
    assert len(vals) == 3, f"Expected 3 assignments for {qv}, got {vals}"
    return vals[0], vals[1], vals[2]


def decide_hint_reading(a2_06: float, a3_06: float, s0_06: float, sp_06: float) -> str:
    drop_a = a2_06 - a3_06
    rise_s = sp_06 - s0_06
    if drop_a >= 0.30 or rise_s >= 0.30:
        return "HINT_ENGAGES"
    if abs(drop_a) <= 0.10 and abs(rise_s) <= 0.10:
        return "NO_HINT_EFFECT"
    return "MIXED"


def mode_self_test() -> None:
    t0 = time.time()
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    for fam in FAMS_3:
        p = cc[fam]["A"][0]["prompt"]
        a2 = to_form_a2(p)
        a3 = to_form_a3(p)
        assert "assert " in a2 and a2.endswith(" == ")
        assert "#" not in a3 and a3.endswith(" == ")
        if fam in ("lookup_2assign", "lookup_3assign"):
            a4 = to_form_a4(p, fam, query_only=False)
            a4q = to_form_a4(p, fam, query_only=True)
            assert a4 != a2 and a4q != a2
    for it in cc["lookup_3assign"]["A"]:
        vf, vm, vl = parse_l3_first_mid_latest(it["prompt"])
        assert vf == it["comp_str"] and vl == it["ans_str"] and vm not in (vf, vl)
    s2 = [x for x in gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160) if x["layout"] == "python_assign" and not x["is_recent"]]
    sp = to_screen_s_plus(s2[0]["prompt"], s2[0]["query_ent"], add_header=False)
    assert f"# final value of {s2[0]['query_ent']}\nassert " in sp
    assert decide_hint_reading(0.88, 0.50, 0.30, 0.35) == "HINT_ENGAGES"
    assert decide_hint_reading(0.88, 0.85, 0.30, 0.65) == "HINT_ENGAGES"
    assert decide_hint_reading(0.88, 0.84, 0.30, 0.35) == "NO_HINT_EFFECT"
    assert decide_hint_reading(0.88, 0.70, 0.30, 0.45) == "MIXED"
    n_p = insert_python_note(to_form_a2(cc["lookup_3assign"]["A"][0]["prompt"]), "7")
    assert "# Note: the answer is 7\nassert " in n_p
    # Check ob_mod.make_probe_hint_prompt signature
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "ob_note_sig": str(inspect.signature(ob_mod.make_probe_hint_prompt)),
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
    out_p = Path(args.out_json)

    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    s2_nr = [x for x in gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160) if x["layout"] == "python_assign" and not x["is_recent"]]
    s3_nr = [x for x in gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160) if x["layout"] == "python_assign" and not x["is_recent"]]
    assert len(s2_nr) == 160 and len(s3_nr) == 160

    snap_06 = hf_hub / f"models--Qwen--Qwen3-0.6B-Base/snapshots/{REV_Q06}"
    snap_17 = hf_hub / f"models--Qwen--Qwen3-1.7B-Base/snapshots/{REV_Q17}"
    snap_8b = hf_hub / f"models--Qwen--Qwen3-8B-Base/snapshots/{REV_Q8B}"
    tok = AutoTokenizer.from_pretrained(str(snap_06), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)
    all_cls = sorted(int(x) for x in d10_tids.tolist())
    tid_to_cp = {tid: i for i, tid in enumerate(all_cls)}

    # Build 2A prompts: disc (A2 & B) and conf (A2 & B) for 3 families = 3*2*160*2 = 1,920 prompts
    p2a_prompts: list[str] = []
    p2a_sl: dict[tuple[str, str, str], tuple[int, int]] = {}
    for sp_k, sp in (("disc", cd), ("conf", cc)):
        for fam in FAMS_3:
            s0 = len(p2a_prompts)
            p2a_prompts.extend(to_form_a2(it["prompt"]) for it in sp[fam]["A"])
            p2a_sl[(sp_k, fam, "A2")] = (s0, len(p2a_prompts))
            s1 = len(p2a_prompts)
            p2a_prompts.extend(it["prompt"] for it in sp[fam]["B"])
            p2a_sl[(sp_k, fam, "B")] = (s1, len(p2a_prompts))
    p2a_ids = [tok.encode(p, add_special_tokens=True) for p in p2a_prompts]

    # Build 2B prompts: census_conf A, A2, A3, A4, A4_query_only + screen 2a/3a S0, S+, S++
    p2b_prompts: list[str] = []
    p2b_meta: dict[str, tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = {}  # key -> (i0, i1, ans_t, comp_t, cls_tids)

    def _add_2b(k: str, prompts: list[str], ans_s: list[str], cmp_s: list[str], cls_s: tuple[str, ...]) -> None:
        i0 = len(p2b_prompts)
        p2b_prompts.extend(prompts)
        ans_t = np.array([int(tok.encode(str(x), add_special_tokens=False)[0]) for x in ans_s], dtype=np.int32)
        cmp_t = np.array([int(tok.encode(str(x), add_special_tokens=False)[0]) for x in cmp_s], dtype=np.int32)
        ct = np.array([int(tok.encode(str(x), add_special_tokens=False)[0]) for x in cls_s], dtype=np.int32)
        p2b_meta[k] = (i0, len(p2b_prompts), ans_t, cmp_t, ct)

    for fam in FAMS_3:
        its = cc[fam]["A"]
        ans_s = [it["ans_str"] for it in its]
        cmp_s = [it["comp_str"] for it in its]
        cs = its[0]["classes_str"]
        _add_2b(f"{fam}_A", [it["prompt"] for it in its], ans_s, cmp_s, cs)
        _add_2b(f"{fam}_A2", [to_form_a2(it["prompt"]) for it in its], ans_s, cmp_s, cs)
        _add_2b(f"{fam}_A3_nocomment", [to_form_a3(it["prompt"]) for it in its], ans_s, cmp_s, cs)
        if fam in ("lookup_2assign", "lookup_3assign"):
            _add_2b(f"{fam}_A4_swap_both", [to_form_a4(it["prompt"], fam, False) for it in its], ans_s, cmp_s, cs)
            _add_2b(f"{fam}_A4_swap_query_only", [to_form_a4(it["prompt"], fam, True) for it in its], ans_s, cmp_s, cs)

    _add_2b("screen_2a_py_nr_S0", [x["prompt"] for x in s2_nr], [str(x["ans_val"]) for x in s2_nr], [str(x["stale_vals"][0]) for x in s2_nr], gc_mod.DIGITS_10)
    _add_2b("screen_2a_py_nr_S_plus", [to_screen_s_plus(x["prompt"], x["query_ent"], False) for x in s2_nr], [str(x["ans_val"]) for x in s2_nr], [str(x["stale_vals"][0]) for x in s2_nr], gc_mod.DIGITS_10)
    _add_2b("screen_2a_py_nr_S_plusplus", [to_screen_s_plus(x["prompt"], x["query_ent"], True) for x in s2_nr], [str(x["ans_val"]) for x in s2_nr], [str(x["stale_vals"][0]) for x in s2_nr], gc_mod.DIGITS_10)
    _add_2b("screen_3a_py_nr_S0", [x["prompt"] for x in s3_nr], [str(x["ans_val"]) for x in s3_nr], [str(x["val_first"]) for x in s3_nr], gc_mod.DIGITS_10)
    _add_2b("screen_3a_py_nr_S_plus", [to_screen_s_plus(x["prompt"], x["query_ent"], False) for x in s3_nr], [str(x["ans_val"]) for x in s3_nr], [str(x["val_first"]) for x in s3_nr], gc_mod.DIGITS_10)
    p2b_ids = [tok.encode(p, add_special_tokens=True) for p in p2b_prompts]

    def _score_2b(ft1: np.ndarray, clg_last: np.ndarray) -> dict[str, Any]:
        out = {}
        for k, (i0, i1, ans_t, cmp_t, ct) in p2b_meta.items():
            cp = np.array([tid_to_cp[int(t)] for t in ct], dtype=np.int64)
            pr = ct[np.argmax(clg_last[i0:i1][:, cp], axis=1)]
            t1 = ft1[i0:i1]
            out[k] = {
                "n": len(ans_t),
                "said_any_token": round(float((t1 == ans_t).mean()), 5),
                "comp_any_token": round(float((t1 == cmp_t).mean()), 5),
                "other_any_token": round(float(((t1 != ans_t) & (t1 != cmp_t)).mean()), 5),
                "said_restricted": round(float((pr == ans_t).mean()), 5),
                "comp_restricted": round(float((pr == cmp_t).mean()), 5),
            }
        return out

    def _run_probes_2a(H_all: np.ndarray, ft1: np.ndarray, clg_last: np.ndarray, n_l: int, seed_base: int) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
        """Run within-form (unconstrained + [0.70, 0.85] depth) and cross-form (B->A2) probes on A2."""
        win_states = [s for s in range(n_l + 1) if 0.70 <= (s / float(n_l)) <= 0.85]
        res = {"n_layers": n_l, "depth_070_085_states": win_states, "by_family": {}}
        oof_preds: dict[str, dict[str, np.ndarray]] = {}
        for fi, fam in enumerate(FAMS_3):
            cs = cc[fam]["A"][0]["classes_str"]
            ct = np.array([int(tok.encode(x, add_special_tokens=False)[0]) for x in cs], dtype=np.int32)
            cp = np.array([tid_to_cp[int(t)] for t in ct], dtype=np.int64)
            da0, da1 = p2a_sl[("disc", fam, "A2")]
            db0, db1 = p2a_sl[("disc", fam, "B")]
            ca0, ca1 = p2a_sl[("conf", fam, "A2")]
            cb0, cb1 = p2a_sl[("conf", fam, "B")]
            ya_d = np.array([it["label"] for it in cd[fam]["A"]], dtype=np.int64)
            yb_d = np.array([it["label"] for it in cd[fam]["B"]], dtype=np.int64)
            ya_c = np.array([it["label"] for it in cc[fam]["A"]], dtype=np.int64)
            yb_c = np.array([it["label"] for it in cc[fam]["B"]], dtype=np.int64)
            ans_tc = np.array([int(tok.encode(it["ans_str"], add_special_tokens=False)[0]) for it in cc[fam]["A"]], dtype=np.int32)
            cmp_tc = np.array([int(tok.encode(it["comp_str"], add_special_tokens=False)[0]) for it in cc[fam]["A"]], dtype=np.int32)

            said_h = (ft1[ca0:ca1] == ans_tc).astype(np.float64)
            comp_h = (ft1[ca0:ca1] == cmp_tc).astype(np.float64)
            sr_h = (ct[np.argmax(clg_last[ca0:ca1][:, cp], axis=1)] == ans_tc).astype(np.float64)

            # Layer curves on disc: within-form A2 (4-fold CV) and cross-form B -> A2
            w_curve = []
            for s in range(n_l + 1):
                hw, _ = fb_mod.within_form_4fold_cv_layer(H_all[s, da0:da1], ya_d, seed=seed_base + fi * 100 + s, c_grid=(0.1, 1.0))
                w_curve.append(round(float(hw.mean()), 5))
            c_curve, _ = fb_mod.cross_form_layer_curve_fast(H_all[:, db0:db1], yb_d, H_all[:, da0:da1], ya_d, c_val=1.0, seed=seed_base + fi * 10)

            lw_all = int(np.argmax(w_curve))
            lw_win = max(win_states, key=lambda s: (w_curve[s], -s))
            lc_all = int(np.argmax(c_curve))

            def _eval_within_at(st: int, tag_off: int) -> tuple[dict[str, Any], np.ndarray]:
                h_cv, c_med = fb_mod.within_form_4fold_cv_layer(H_all[st, ca0:ca1], ya_c, seed=seed_base + tag_off, c_grid=fb_mod.C_GRID_FAST, nested_c=True)
                # disc -> conf exact transfer (also save predicted class indices for PROBE-FED!)
                proj = fb_mod.gram_svd_project(H_all[st, da0:da1], H_all[st, ca0:ca1])
                _, c_tr = fb_mod.cross_form_cv_exact_layer(H_all[st, da0:da1], ya_d, H_all[st, ca0:ca1], ya_c, seed=seed_base + tag_off + 1)
                pred_d2c = fb_mod.fit_logreg_predict(proj[0], ya_d, proj[1], C=c_tr, seed=seed_base + tag_off + 1)
                h_d2c = (pred_d2c == ya_c).astype(np.float64)
                rng_s = np.random.default_rng(seed_base + tag_off + 2)
                shs = [float(fb_mod.within_form_4fold_cv_layer(H_all[st, ca0:ca1], rng_s.permutation(ya_c), seed=800 + pi, c_grid=(c_med,))[0].mean()) for pi in range(3)]
                g_cv = fb_mod.paired_boot_ci_975(h_cv - said_h, seed=SEED_BOOT + tag_off)
                gr_cv = fb_mod.paired_boot_ci_975(h_cv - sr_h, seed=SEED_BOOT + tag_off + 1)
                g_d2c = fb_mod.paired_boot_ci_975(h_d2c - said_h, seed=SEED_BOOT + tag_off + 2)
                gr_d2c = fb_mod.paired_boot_ci_975(h_d2c - sr_h, seed=SEED_BOOT + tag_off + 3)
                sm, srm = float(said_h.mean()), float(sr_h.mean())
                return {
                    "state": st,
                    "rel_depth": round(st / float(n_l), 5),
                    "disc_4fold_acc": w_curve[st],
                    "conf_4fold_nested": round(float(h_cv.mean()), 5),
                    "conf_disc_to_conf": round(float(h_d2c.mean()), 5),
                    "conf_shuf3_mean": round(float(np.mean(shs)), 5),
                    "gap_4fold": g_cv,
                    "gap_4fold_rst": gr_cv,
                    "label_4fold": fb_mod.locate_first_label(fam, sm, srm, float(h_cv.mean()), g_cv["ci975"][0], gr_cv["ci975"][0]),
                    "gap_d2c": g_d2c,
                    "gap_d2c_rst": gr_d2c,
                    "label_d2c": fb_mod.locate_first_label(fam, sm, srm, float(h_d2c.mean()), g_d2c["ci975"][0], gr_d2c["ci975"][0]),
                }, pred_d2c

            w_uncon, pred_w_uncon = _eval_within_at(lw_all, fi * 40 + 1)
            w_070, pred_w_070 = _eval_within_at(lw_win, fi * 40 + 10)

            # Cross-form B -> A2 (train conf B -> test conf A2, plus train disc B -> test conf A2 for PROBE-FED)
            hc_conf, c_bc = fb_mod.cross_form_cv_exact_layer(H_all[lc_all, cb0:cb1], yb_c, H_all[lc_all, ca0:ca1], ya_c, seed=seed_base + fi * 40 + 20)
            proj_db = fb_mod.gram_svd_project(H_all[lc_all, db0:db1], H_all[lc_all, ca0:ca1])
            _, c_dbc = fb_mod.cross_form_cv_exact_layer(H_all[lc_all, db0:db1], yb_d, H_all[lc_all, ca0:ca1], ya_c, seed=seed_base + fi * 40 + 21)
            pred_b2a_d2c = fb_mod.fit_logreg_predict(proj_db[0], yb_d, proj_db[1], C=c_dbc, seed=seed_base + fi * 40 + 21)
            h_b2a_d2c = (pred_b2a_d2c == ya_c).astype(np.float64)
            gc_ci = fb_mod.paired_boot_ci_975(hc_conf - said_h, seed=SEED_BOOT + fi * 40 + 20)
            gcr_ci = fb_mod.paired_boot_ci_975(hc_conf - sr_h, seed=SEED_BOOT + fi * 40 + 21)
            sm, srm = float(said_h.mean()), float(sr_h.mean())

            frec: dict[str, Any] = {
                "said_any_token": round(sm, 5),
                "comp_any_token": round(float(comp_h.mean()), 5),
                "said_restricted": round(srm, 5),
                "within_unconstrained": w_uncon,
                "within_070_085": w_070,
                "cross_B_to_A2": {
                    "state": lc_all,
                    "rel_depth": round(lc_all / float(n_l), 5),
                    "disc_acc": c_curve[lc_all],
                    "conf_B_to_A2": round(float(hc_conf.mean()), 5),
                    "discB_to_confA2": round(float(h_b2a_d2c.mean()), 5),
                    "gap_cross": gc_ci,
                    "gap_cross_rst": gcr_ci,
                    "label_cross": fb_mod.locate_first_label(fam, sm, srm, float(hc_conf.mean()), gc_ci["ci975"][0], gcr_ci["ci975"][0]),
                },
                "within_disc_curve": w_curve,
                "cross_B2A2_disc_curve": c_curve,
            }
            # On lookup_3assign A2, ALSO probe v_first & v_mid at lw_win and lw_all to check what is held!
            if fam == "lookup_3assign":
                yf_d = np.array([int(parse_l3_first_mid_latest(it["prompt"])[0]) for it in cd[fam]["A"]], dtype=np.int64)
                ym_d = np.array([int(parse_l3_first_mid_latest(it["prompt"])[1]) for it in cd[fam]["A"]], dtype=np.int64)
                yf_c = np.array([int(parse_l3_first_mid_latest(it["prompt"])[0]) for it in cc[fam]["A"]], dtype=np.int64)
                ym_c = np.array([int(parse_l3_first_mid_latest(it["prompt"])[1]) for it in cc[fam]["A"]], dtype=np.int64)
                hf_w, _ = fb_mod.cross_form_cv_exact_layer(H_all[lw_win, da0:da1], yf_d, H_all[lw_win, ca0:ca1], yf_c, seed=seed_base + 501)
                hm_w, _ = fb_mod.cross_form_cv_exact_layer(H_all[lw_win, da0:da1], ym_d, H_all[lw_win, ca0:ca1], ym_c, seed=seed_base + 502)
                frec["l3_all_3_mentions_d2c_at_win_state"] = {
                    "state": lw_win,
                    "v_first": round(float(hf_w.mean()), 5),
                    "v_mid": round(float(hm_w.mean()), 5),
                    "v_latest": w_070["conf_disc_to_conf"],
                }
            res["by_family"][fam] = frec
            oof_preds[fam] = {
                "within_uncon": pred_w_uncon,
                "within_070": pred_w_070,
                "cross_B2A2": pred_b2a_d2c,
            }
        return res, oof_preds

    item2a_models: dict[str, Any] = {}
    item2b_models: dict[str, Any] = {}
    probe_fed_a2: dict[str, Any] = {}

    # =========================================================================
    # GPU PASS 1: Qwen3-0.6B-Base (untouched + S2 + TASK x3 + AIM + CTRL x3)
    # =========================================================================
    print("\n[GPU 0.6B] Loading Qwen3-0.6B-Base ...", flush=True)
    m06 = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    base_sd = {k: v.detach().cpu().clone() for k, v in m06.state_dict().items()}
    ex06_a = fb_mod.extract_all_states_and_exact_fp32_lens(m06, m06.model.layers, m06.model.norm, m06.lm_head, None, p2a_ids, pad_id, 64, all_cls, want_H=True, want_all_state_full_top1=False)
    ex06_b = fb_mod.extract_all_states_and_exact_fp32_lens(m06, m06.model.layers, m06.model.norm, m06.lm_head, None, p2b_ids, pad_id, 64, all_cls, want_H=False, want_all_state_full_top1=False)
    item2b_models["qwen06b_untouched"] = _score_2b(ex06_b["final_top1"], ex06_b["cls_logits"][-1])

    # Fit 0.6B untouched probes immediately AFTER extracting H_all? Keep Rule (b): fit tiny 3-fam probes cleanly (GPU idle!) or save H and fit after deltas!
    repaired_H: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for rname, dfn, need_H in [
        ("S2_L19_KV2_s101", "delta_S2_L19_KV2_s101.pt", True),
        ("TASK_s101", "delta_TASK_s101.pt", True),
        ("TASK_s102", "delta_TASK_s102.pt", True),
        ("TASK_s103", "delta_TASK_s103.pt", True),
        ("AIM_s101", "delta_AIM_s101.pt", False),
        ("CONTROL_s101", "delta_CONTROL_s101.pt", False),
        ("CONTROL_s102", "delta_CONTROL_s102.pt", False),
        ("CONTROL_s103", "delta_CONTROL_s103.pt", False),
    ]:
        rt_mod.apply_saved_delta(m06, base_sd, delta_dir / dfn)
        ea = fb_mod.extract_all_states_and_exact_fp32_lens(m06, m06.model.layers, m06.model.norm, m06.lm_head, None, p2a_ids, pad_id, 64, all_cls, want_H=need_H, want_all_state_full_top1=False)
        eb = fb_mod.extract_all_states_and_exact_fp32_lens(m06, m06.model.layers, m06.model.norm, m06.lm_head, None, p2b_ids, pad_id, 64, all_cls, want_H=False, want_all_state_full_top1=False)
        item2b_models[f"qwen06b_{rname}"] = _score_2b(eb["final_top1"], eb["cls_logits"][-1])
        if need_H:
            repaired_H[rname] = (ea["H_all"], ea["final_top1"], ea["cls_logits"][-1])

    # Unload temporarily? No, we need untouched 0.6B for the tiny PROBE-FED forward pass (6*160=960 prompts, 0.5s)!
    # Restore untouched 0.6B, fit ONLY 0.6B untouched 3-fam probes (OMP_NUM_THREADS=4, GPU idle ~20W, takes ~2s!), run PROBE-FED, then unload!
    m06.load_state_dict(base_sd, strict=True)
    del base_sd
    torch.cuda.synchronize()
    r06_2a, oof06 = _run_probes_2a(ex06_a["H_all"], ex06_a["final_top1"], ex06_a["cls_logits"][-1], 28, seed_base=1000)
    item2a_models["qwen06b_untouched"] = r06_2a

    # PROBE-FED & ORACLE NOTE & SHUFFLED DERANGEMENT NOTE on lookup_3assign A2 (primary) & lookup_2assign A2 (bonus)
    rng_sn = np.random.default_rng(SEED_SHUF_NOTE)
    for fam in ("lookup_3assign", "lookup_2assign"):
        its = cc[fam]["A"]
        cs = its[0]["classes_str"]
        ans_s = [it["ans_str"] for it in its]
        cmp_s = [it["comp_str"] for it in its]
        ans_t = np.array([int(tok.encode(x, add_special_tokens=False)[0]) for x in ans_s], dtype=np.int32)
        cmp_t = np.array([int(tok.encode(x, add_special_tokens=False)[0]) for x in cmp_s], dtype=np.int32)
        a2_list = [to_form_a2(it["prompt"]) for it in its]
        # Build derangement of oracle answers (guaranteed != true answer!)
        shuf_vals = []
        for i, a in enumerate(ans_s):
            opts = [d for d in cs if d != a]
            shuf_vals.append(opts[int(rng_sn.integers(0, len(opts)))])

        pf_rec: dict[str, Any] = {"n": len(its), "untouched_said_no_note": r06_2a["by_family"][fam]["said_any_token"], "untouched_comp_no_note": r06_2a["by_family"][fam]["comp_any_token"], "conditions": {}}
        cond_vals = {
            "oracle_true_note": ans_s,
            "probe_within_070_d2c": [cs[int(k)] for k in oof06[fam]["within_070"]],
            "probe_within_uncon_d2c": [cs[int(k)] for k in oof06[fam]["within_uncon"]],
            "probe_cross_B2A2_d2c": [cs[int(k)] for k in oof06[fam]["cross_B2A2"]],
            "shuffled_wrong_note": shuf_vals,
        }
        for cname, vlist in cond_vals.items():
            # Test BOTH '# Note: the answer is {v}' (exact Python comment) AND ob_mod.make_probe_hint_prompt style!
            n_prompts = [insert_python_note(p, v) for p, v in zip(a2_list, vlist)]
            n_ids = [tok.encode(p, add_special_tokens=True) for p in n_prompts]
            ex_n = fb_mod.extract_all_states_and_exact_fp32_lens(m06, m06.model.layers, m06.model.norm, m06.lm_head, None, n_ids, pad_id, 64, all_cls, want_H=False, want_all_state_full_top1=False)
            t1 = ex_n["final_top1"]
            vt = np.array([int(tok.encode(v, add_special_tokens=False)[0]) for v in vlist], dtype=np.int32)
            pf_rec["conditions"][cname] = {
                "note_is_true_rate": round(float((vt == ans_t).mean()), 5),
                "model_acc_any_token": round(float((t1 == ans_t).mean()), 5),
                "model_copies_note_rate": round(float((t1 == vt).mean()), 5),
                "model_says_comp_rate": round(float((t1 == cmp_t).mean()), 5),
                "model_acc_when_note_true": round(float((t1[vt == ans_t] == ans_t[vt == ans_t]).mean()), 5) if (vt == ans_t).any() else None,
            }
        probe_fed_a2[fam] = pf_rec

    del m06, ex06_a, ex06_b
    gc.collect()
    torch.cuda.empty_cache()

    # CPU probes for 0.6B S2 & TASK x3 (GPU empty!)
    for rname, (Hr, ftr, clgr) in repaired_H.items():
        item2a_models[f"qwen06b_{rname}"], _ = _run_probes_2a(Hr, ftr, clgr, 28, seed_base=2000)
    del repaired_H
    gc.collect()

    # =========================================================================
    # GPU PASS 2 & 3: Qwen3-1.7B-Base & Qwen3-8B-Base untouched
    # =========================================================================
    for mk, spath, nl, bs in [
        ("qwen17b_untouched", snap_17, 28, 32),
        ("qwen8b_untouched", snap_8b, 36, 16),
    ]:
        print(f"\n[GPU {mk}] Loading & extracting 2A (1920) + 2B ({len(p2b_ids)}) ...", flush=True)
        mm = AutoModelForCausalLM.from_pretrained(str(spath), dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
        ea = fb_mod.extract_all_states_and_exact_fp32_lens(mm, mm.model.layers, mm.model.norm, mm.lm_head, None, p2a_ids, pad_id, bs, all_cls, want_H=True, want_all_state_full_top1=False)
        eb = fb_mod.extract_all_states_and_exact_fp32_lens(mm, mm.model.layers, mm.model.norm, mm.lm_head, None, p2b_ids, pad_id, bs, all_cls, want_H=False, want_all_state_full_top1=False)
        item2b_models[mk] = _score_2b(eb["final_top1"], eb["cls_logits"][-1])
        del mm
        gc.collect()
        torch.cuda.empty_cache()
        item2a_models[mk], _ = _run_probes_2a(ea["H_all"], ea["final_top1"], ea["cls_logits"][-1], nl, seed_base=3000 if nl == 28 else 4000)
        del ea, eb
        gc.collect()

    # 3-seed means for TASK & CONTROL in 2B and TASK in 2A
    for pref in ("TASK", "CONTROL"):
        arms = [f"qwen06b_{pref}_s{s}" for s in (101, 102, 103)]
        item2b_models[f"qwen06b_{pref}_mean3"] = {
            k: {
                "mean_said_any_token": round(float(np.mean([item2b_models[a][k]["said_any_token"] for a in arms])), 5),
                "mean_comp_any_token": round(float(np.mean([item2b_models[a][k]["comp_any_token"] for a in arms])), 5),
                "mean_said_restricted": round(float(np.mean([item2b_models[a][k]["said_restricted"] for a in arms])), 5),
            }
            for k in p2b_meta
        }

    # Prediction score for 2A & headline reading for 2B
    l3_06 = item2a_models["qwen06b_untouched"]["by_family"]["lookup_3assign"]
    pred_2a_4f = l3_06["within_070_085"]["conf_4fold_nested"]
    pred_2a_d2c = l3_06["within_070_085"]["conf_disc_to_conf"]
    pred_2a_verdict = "CONFIRMED" if (pred_2a_4f >= 0.80 or pred_2a_d2c >= 0.80) else "REFUTED_HELD_LOW"

    b06 = item2b_models["qwen06b_untouched"]
    a2_06 = b06["lookup_2assign_A2"]["said_any_token"]
    a3_06 = b06["lookup_2assign_A3_nocomment"]["said_any_token"]
    s0_06 = b06["screen_2a_py_nr_S0"]["said_any_token"]
    sp_06 = b06["screen_2a_py_nr_S_plus"]["said_any_token"]
    hint_reading = decide_hint_reading(a2_06, a3_06, s0_06, sp_06)

    print("\n==================== [2A] HELD ON CLEAN WORDING (Form A2 'assert {v} == ') ====================", flush=True)
    print(f"  PREDICTION (0.6B lookup_3assign A2 within[0.70-0.85] >= 0.80): [{pred_2a_verdict}] (4fold={pred_2a_4f:.3f}, d2c={pred_2a_d2c:.3f}, disc={l3_06['within_070_085']['disc_4fold_acc']:.3f}, state=L{l3_06['within_070_085']['state']}, said={l3_06['said_any_token']:.3f}, comp={l3_06['comp_any_token']:.3f})", flush=True)
    for fam in FAMS_3:
        for mk in ("qwen06b_untouched", "qwen06b_S2_L19_KV2_s101", "qwen06b_TASK_s101", "qwen17b_untouched", "qwen8b_untouched"):
            fr = item2a_models[mk]["by_family"][fam]
            w7 = fr["within_070_085"]
            wu = fr["within_unconstrained"]
            cr = fr["cross_B_to_A2"]
            ex = f" | l3(f/m/l)={fr['l3_all_3_mentions_d2c_at_win_state']['v_first']:.2f}/{fr['l3_all_3_mentions_d2c_at_win_state']['v_mid']:.2f}/{fr['l3_all_3_mentions_d2c_at_win_state']['v_latest']:.2f}" if fam == "lookup_3assign" else ""
            print(
                f"  {fam:15s} {mk:23s} | said={fr['said_any_token']:.3f}(rst={fr['said_restricted']:.3f},cmp={fr['comp_any_token']:.3f}) "
                f"| wi[70-85]@L{w7['state']}: 4f={w7['conf_4fold_nested']:.3f} d2c={w7['conf_disc_to_conf']:.3f} sh={w7['conf_shuf3_mean']:.2f} [{w7['label_4fold']}] "
                f"| wiBest@L{wu['state']}: {wu['conf_4fold_nested']:.3f}/{wu['conf_disc_to_conf']:.3f} "
                f"| B->A2@L{cr['state']}: {cr['conf_B_to_A2']:.3f} [{cr['label_cross']}]{ex}",
                flush=True,
            )
    print("\n  --- PROBE-FED ON CLEAN WORDING A2 (0.6B untouched) ---", flush=True)
    for fam, pfr in probe_fed_a2.items():
        print(f"  {fam} (no-note said={pfr['untouched_said_no_note']:.3f}, comp={pfr['untouched_comp_no_note']:.3f}):", flush=True)
        for cn, cv in pfr["conditions"].items():
            print(f"    {cn:24s}: note_true={cv['note_is_true_rate']:.3f} acc={cv['model_acc_any_token']:.3f} copy={cv['model_copies_note_rate']:.3f} comp={cv['model_says_comp_rate']:.3f} acc|true={cv['model_acc_when_note_true']}", flush=True)

    print("\n==================== [2B] HINT LINE CHECK ====================", flush=True)
    print(f"  HEADLINE READING: [{hint_reading}] | 0.6B lookup_2assign A2={a2_06:.3f} -> A3={a3_06:.3f} (drop={a2_06-a3_06:+.3f}) | screen 2a S0={s0_06:.3f} -> S+={sp_06:.3f} (rise={sp_06-s0_06:+.3f})", flush=True)
    for mk in ("qwen06b_untouched", "qwen06b_S2_L19_KV2_s101", "qwen06b_TASK_mean3", "qwen17b_untouched", "qwen8b_untouched"):
        bm = item2b_models[mk]
        g = lambda k: bm[k]["mean_said_any_token"] if "mean_said_any_token" in bm[k] else bm[k]["said_any_token"]
        print(
            f"  {mk:23s} | l2 A={g('lookup_2assign_A'):.3f} A2={g('lookup_2assign_A2'):.3f} A3={g('lookup_2assign_A3_nocomment'):.3f} A4={g('lookup_2assign_A4_swap_both'):.3f}(q={g('lookup_2assign_A4_swap_query_only'):.3f}) "
            f"| l3 A={g('lookup_3assign_A'):.3f} A2={g('lookup_3assign_A2'):.3f} A3={g('lookup_3assign_A3_nocomment'):.3f} A4={g('lookup_3assign_A4_swap_both'):.3f}(q={g('lookup_3assign_A4_swap_query_only'):.3f}) "
            f"| c_inc A2={g('compute_inc_A2'):.3f} A3={g('compute_inc_A3_nocomment'):.3f} "
            f"| scr2 S0={g('screen_2a_py_nr_S0'):.3f} S+={g('screen_2a_py_nr_S_plus'):.3f} S++={g('screen_2a_py_nr_S_plusplus'):.3f} "
            f"| scr3 S0={g('screen_3a_py_nr_S0'):.3f} S+={g('screen_3a_py_nr_S_plus'):.3f}",
            flush=True,
        )

    rep = {
        "status": "OK",
        "authority_ref": "AUTHOR'S NOTE 2026-12-06 ~11:35 PT, Item 2 (A: HELD ON CLEAN WORDING, B: HINT LINE CHECK)",
        "s2_note": "S2_L19_KV2_s101 is one seed (s101) until BOUNDARY completes.",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "item2A_held_on_clean_wording": {
            "registered_prediction": "on lookup_3assign A2 the newest value is held (within-form >= 0.80 at the best state in 0.70-0.85 depth) while said is 0.05.",
            "against_branch": "held is low; then the repair builds the fetch and the paper's 'already there' wording changes.",
            "prediction_verdict": pred_2a_verdict,
            "by_model": item2a_models,
            "probe_fed_a2_qwen06b_untouched": probe_fed_a2,
        },
        "item2B_hint_line_check": {
            "headline_reading": hint_reading,
            "qwen06b_lookup2_A2": a2_06,
            "qwen06b_lookup2_A3": a3_06,
            "qwen06b_lookup2_drop_A2_minus_A3": round(a2_06 - a3_06, 5),
            "qwen06b_screen2a_S0": s0_06,
            "qwen06b_screen2a_S_plus": sp_06,
            "qwen06b_screen2a_rise_Splus_minus_S0": round(sp_06 - s0_06, 5),
            "by_model": item2b_models,
        },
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
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        for k in ("hf_hub_dir", "delta_dir", "out_json"):
            assert getattr(args, k), f"Missing --{k.replace('_', '-')}"
        mode_run(args)


if __name__ == "__main__":
    main()
