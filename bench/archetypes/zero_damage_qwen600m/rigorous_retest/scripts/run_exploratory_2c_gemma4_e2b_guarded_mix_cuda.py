#!/usr/bin/env python3
"""Item 2C — GEMMA, GUARDED MIX (google/gemma-4-E2B, Q_only & CTRL_Q_only, 3 seeds).

Authority: AUTHOR'S NOTE (2026-12-07 ~06:15 PT) Item 2C.
- Independent model lineage from Qwen3: google/gemma-4-E2B (@433813a669639fd7eaa83155828e9000ed357d53).
- Training mix: exact comment-stripped guarded mix c67f00ed8b893bb26db4964b9e5f5c6b4004a139139049db58997ad9063e66c3
  (N = 8,000: lk2=2000, lk3=2000, cinc_A3=1000, cinc_B=1000, scope_V1_A/B=500/500, scope_V2_A/B=500/500;
  1,000 Python scope comments stripped; 0 internal dups; 0 overlap with all eval splits),
  retokenized with Gemma BOS=2 and verified single-token digit targets.
- Arms: Q_only ({L24H3, L29H1, L29H0}) and CTRL_Q_only ({L24H0, L29H5, L29H6}), 3 seeds (s101..103).
- Deltas saved under ~/systemone/saved_livesync_ckpts/gemma4_e2b_guarded_mix/ (dff56b7 untouched).
- Evaluation: exact same full suite as dff56b7 (2-val and 3-val separate, paired bootstrap 97.5% CI
  with disjoint seed 20261322, L29H0 attn, WT2 NLL, dev top-32 KL, compute_inc, scope V1/V2, R2 ORDER).
- Verdict: registered Gemma replication label (gp_mod.decide_gemma_pilot_verdict) PLUS scope clause
  scope_V1:py_nocmt >= 0.80 (untouched 0.88125). Explicit WORSE handling included.

Exploratory, zero paper/ edits, zero raw text stored in JSON.
Single-token accuracy uses exact chunked fp32 read-out (matches fp64 on 400/400 on 0.6B; bf16 379/400, bs=32).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

SCRIPT_DIR = Path(__file__).resolve().parent
V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_boundary_cuda as bnd_mod  # noqa: E402
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402
import run_exploratory_open_book_cuda as ob_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402
import run_exploratory_cue_or_rule_cuda as cor_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as sr1_mod  # noqa: E402

SEEDS_3 = (101, 102, 103)
SEED_BOOT_2C = 20261322  # disjoint fresh bootstrap seed (>= 20261322)
N_BOOT = 4000
SCOPE_V1_NC_BAR = 0.80
EXPECTED_NC_MIX_SHA = "c67f00ed8b893bb26db4964b9e5f5c6b4004a139139049db58997ad9063e66c3"
DEFAULT_OUT = V4_DIR / "exploratory_2c_gemma4_e2b_guarded_mix_report.json"


def default_guarded_ckpt_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "gemma4_e2b_guarded_mix"


def decide_2c_verdict(
    unt_3a: float,
    arm_3a: float,
    ctrl_3a: float,
    d_wt2: float,
    scope_v1_nc: float,
    unt_scope_v1_nc: float,
) -> dict[str, Any]:
    vm = gp_mod.decide_gemma_pilot_verdict(unt_3a, arm_3a, ctrl_3a, d_wt2)
    scope_pass = bool(scope_v1_nc >= SCOPE_V1_NC_BAR)
    vm["scope_clause_bar"] = SCOPE_V1_NC_BAR
    vm["scope_v1_py_nocmt"] = round(float(scope_v1_nc), 5)
    vm["scope_v1_py_nocmt_untouched"] = round(float(unt_scope_v1_nc), 5)
    vm["scope_clause_pass"] = scope_pass
    vm["label_with_scope"] = f"{vm['label']}|SCOPE_{'PASS' if scope_pass else 'FAIL'}"
    vm["referee_prediction"] = (
        "scope V1 py_nocmt >= 0.80, 3-value Python >= 0.90, dWT2 > +0.01"
    )
    vm["referee_prediction_checks"] = {
        "scope_v1_nc_ge_080": scope_pass,
        "s3a_py_nr_ge_090": bool(arm_3a >= 0.90),
        "d_wt2_gt_001": bool(d_wt2 > 0.01),
    }
    return vm


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def mode_self_test() -> None:
    t0 = time.time()
    v1 = decide_2c_verdict(0.08125, 0.9875, 0.6875, 0.008, 0.85, 0.88125)
    v2 = decide_2c_verdict(0.08125, 0.95, 0.60, 0.015, 0.80, 0.88125)
    v3 = decide_2c_verdict(0.08125, 0.02, 0.6875, 0.001, 0.10, 0.88125)
    v4 = decide_2c_verdict(0.08125, 0.9875, 0.60, 0.005, 0.7999, 0.88125)
    assert v1["label"] == "REPAIR_REPLICATES_IN_GEMMA" and v1["scope_clause_pass"] is True
    assert v2["label"] == "PARTIAL" and v2["scope_clause_pass"] is True
    assert all(v2["referee_prediction_checks"].values())
    assert v3["label"] == "WORSE" and v3["scope_clause_pass"] is False
    assert v4["label"] == "REPAIR_REPLICATES_IN_GEMMA" and v4["scope_clause_pass"] is False
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "gp_mod_sha256": sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_repair_pilot_cuda.py"),
        "seeds": list(SEEDS_3),
        "elapsed_sec": round(time.time() - t0, 3),
    }))


def mode_run(args: argparse.Namespace) -> None:
    t_start = time.time()
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    script_sha = sha256_file(Path(__file__).resolve())
    gp_sha = sha256_file(SCRIPT_DIR / "run_exploratory_gemma4_e2b_repair_pilot_cuda.py")
    hf_hub = Path(args.hf_hub)
    dd = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)

    g_snap = hf_hub / "models--google--gemma-4-E2B" / "snapshots" / gp_mod.GEMMA_E2B_REV
    q_snap = hf_hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / gp_mod.QWEN_06B_REV
    gtok = AutoTokenizer.from_pretrained(str(g_snap), local_files_only=True)
    qtok = AutoTokenizer.from_pretrained(str(q_snap), local_files_only=True)
    bos_id = int(gtok.bos_token_id)
    pad_id = int(gtok.pad_token_id)
    digit_tid_by_val = {d: int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)}
    digit_set = set(digit_tid_by_val.values())

    print("[PREP] Building exact c67f00ed comment-stripped guarded mix & retokenizing for Gemma-4...", flush=True)
    excl_p1, _ = sr1_mod.collect_all_eval_prompts()
    base_mix_items, base_mix_meta = sr1_mod.build_guarded_train_mix_20261280(qtok, excl_p1)
    assert base_mix_meta["mix_prompts_sha256"] == cor_mod.EXPECTED_BASE_MIX_SHA, base_mix_meta
    nc_items, nc_meta = cor_mod.build_nc_mix_from_base(qtok, base_mix_items, excl_p1)
    assert nc_meta["mix_prompts_sha256_nc"] == EXPECTED_NC_MIX_SHA, nc_meta
    assert len(nc_items) == 8000
    tr_group_counts: dict[str, int] = {}
    tr_prompts: list[str] = []
    tr_ids: list[list[int]] = []
    tr_ans: list[int] = []
    for x in nc_items:
        gt = str(x["group_tag"])
        tr_group_counts[gt] = tr_group_counts.get(gt, 0) + 1
        p_str = qtok.decode(x["input_ids"], skip_special_tokens=False)
        a_str = qtok.decode([int(x["ans_tid"])])
        a_gids = gtok.encode(a_str, add_special_tokens=False)
        assert len(a_gids) == 1 and int(a_str) in digit_tid_by_val and a_gids[0] == digit_tid_by_val[int(a_str)]
        tr_prompts.append(p_str)
        tr_ids.append(gp_mod.encode_with_bos(gtok, p_str))
        tr_ans.append(int(a_gids[0]))
    tr_prompts_sha = gc_mod.prompts_sha256(tr_prompts)
    assert tr_prompts_sha == EXPECTED_NC_MIX_SHA, tr_prompts_sha
    tr_prompt_set = set(tr_prompts)
    assert len(tr_prompt_set) == 8000
    tr_max_gemma_len = max(len(s) for s in tr_ids)
    print(f"  [NC MIX OK] N=8000 sha={tr_prompts_sha[:16]}... max_gemma_len={tr_max_gemma_len} groups={dict(sorted(tr_group_counts.items()))}", flush=True)

    s2a = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3a = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)
    lk2_fresh = rt_mod.base_mod.generate_lookup_dataset(seed=bnd_mod.SEED_LOOKUP_2A_FRESH, n_per_cell=160)
    lk3_fresh = gc_mod.pa_mod.generate_three_assign_dataset(seed=bnd_mod.SEED_LOOKUP_3A_FRESH, n_per_cell=160)
    assert tr_prompt_set.isdisjoint({x["prompt"] for x in (s2a + s3a + lk2_fresh + lk3_fresh)})

    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    prior_c = {x["prompt"] for fd in (cd, cc) for fdict in fd.values() for lst in fdict.values() for x in lst}
    c2 = gc_mod.generate_census_dataset(seed=bnd_mod.SEED_CENSUS_CONF2, n_per_form=160, exclude_prompts=prior_c)
    c2_fams = sorted(c2.keys())
    scope_all = fb_mod.generate_scope_v1_v2(seed=fb_mod.SEED_SCOPE, n_per_cell=160, exclude_prompts=prior_c)

    attn_sets: dict[str, tuple[list[list[int]], dict[str, list[int]]]] = {}
    for sc_name, sc_list, is_3a in [("s2a", s2a, False), ("s3a", s3a, True)]:
        for lay in ("prose_ledger", "python_assign"):
            sub = [x for x in sc_list if x["layout"] == lay and not x["is_recent"]]
            ids_s = [gp_mod.encode_with_bos(gtok, x["prompt"]) for x in sub]
            pn, pf, pm = [], [], []
            for x in sub:
                sn = x["spans"][x["k_ans"]]
                sf = x["spans"][x["k_first"] if is_3a else x["stale_stmt_idxs"][0]]
                pn.append(fb_mod.locate_single_char_tok(gtok, x["prompt"], sn["val_s"], sn["val_e"], str(x["ans_val"])))
                pf.append(fb_mod.locate_single_char_tok(gtok, x["prompt"], sf["val_s"], sf["val_e"], str(x["val_first"] if is_3a else x["stale_vals"][0])))
                if is_3a:
                    sm = x["spans"][x["k_mid"]]
                    pm.append(fb_mod.locate_single_char_tok(gtok, x["prompt"], sm["val_s"], sm["val_e"], str(x["val_mid"])))
            tpd = {"newest": pn, "first": pf}
            if is_3a:
                tpd["mid"] = pm
            attn_sets[f"{sc_name}:{lay}_not_recent"] = (ids_s, tpd)

    kl_tr_seqs, kl_dv_seqs, kl_meta = gp_mod.retokenize_kl_passages(
        dd / "live_sync_frames_pack.npz", qtok, gtok,
        gp_mod.KL_POOL_TRAIN_N, gp_mod.KL_DEV_N, gp_mod.KL_MAX_LEN, gp_mod.SEED_KL_SAMPLE,
    )
    del qtok

    wt2_lines = json.loads((dd / "wikitext2_raw_test.json").read_text())
    wt2_all_ids = gtok.encode("\n\n".join(x for x in wt2_lines if str(x).strip()), add_special_tokens=False)
    wt2_chunks = [
        wt2_all_ids[i : i + gp_mod.WT2_SEQ_LEN]
        for i in range(0, min(len(wt2_all_ids) - gp_mod.WT2_SEQ_LEN, gp_mod.WT2_MAX_CHUNKS * gp_mod.WT2_SEQ_LEN), gp_mod.WT2_SEQ_LEN)
    ]

    he_rows = json.loads((dd / "humaneval_164.json").read_text())
    mb_rows = json.loads((dd / "sanitized-mbpp.json").read_text())
    r2_probs, _ = ob_mod.prepare_r2_r3_problems(he_rows, mb_rows, gtok)

    st_ids: list[list[int]] = []
    st_slices: dict[str, tuple[int, int]] = {}

    def _reg_st(name: str, prompts: list[str]) -> None:
        i0 = len(st_ids)
        for p in prompts:
            st_ids.append(gp_mod.encode_with_bos(gtok, p))
        st_slices[name] = (i0, len(st_ids))

    _reg_st("s2a", [x["prompt"] for x in s2a])
    _reg_st("s3a", [x["prompt"] for x in s3a])
    _reg_st("lk2_fresh", [x["prompt"] for x in lk2_fresh])
    _reg_st("lk3_fresh", [x["prompt"] for x in lk3_fresh])

    c2_meta: dict[str, list[dict[str, Any]]] = {}
    all_cls_set = set(digit_set)
    for fam in c2_fams:
        for fm in ("A", "B"):
            lst_f = c2[fam][fm]
            _reg_st(f"c2:{fam}:{fm}", [x["prompt"] for x in lst_f])
            c2_meta[f"c2:{fam}:{fm}"] = lst_f
            for x in lst_f:
                for cs in x["classes_str"]:
                    all_cls_set.add(int(gtok.encode(str(cs), add_special_tokens=False)[0]))
        if fam in sr1_mod.FAMS_3:
            lst_a = c2[fam]["A"]
            _reg_st(f"c2:{fam}:A2", [cw_mod.to_form_a2(x["prompt"]) for x in lst_a])
            c2_meta[f"c2:{fam}:A2"] = lst_a
            _reg_st(f"c2:{fam}:A3", [cw_mod.to_form_a3(x["prompt"]) for x in lst_a])
            c2_meta[f"c2:{fam}:A3"] = lst_a

    scope_meta: dict[str, list[dict[str, Any]]] = {}
    for var in ("V1", "V2"):
        _reg_st(f"scope_{var}:py_cmt", [x["prompt"] for x in scope_all[var]["A"]])
        scope_meta[f"scope_{var}:py_cmt"] = scope_all[var]["A"]
        _reg_st(f"scope_{var}:py_nocmt", [sr1_mod.strip_scope_comment_py(x["prompt"]) for x in scope_all[var]["A"]])
        scope_meta[f"scope_{var}:py_nocmt"] = scope_all[var]["A"]
        _reg_st(f"scope_{var}:prose", [x["prompt"] for x in scope_all[var]["B"]])
        scope_meta[f"scope_{var}:prose"] = scope_all[var]["B"]

    all_eval_prompts_chk = (
        {x["prompt"] for x in (s2a + s3a + lk2_fresh + lk3_fresh)}
        | {x["prompt"] for fam in c2_fams for fm in ("A", "B") for x in c2[fam][fm]}
        | {cw_mod.to_form_a2(x["prompt"]) for fam in sr1_mod.FAMS_3 for x in c2[fam]["A"]}
        | {cw_mod.to_form_a3(x["prompt"]) for fam in sr1_mod.FAMS_3 for x in c2[fam]["A"]}
        | {x["prompt"] for var in ("V1", "V2") for fm in ("A", "B") for x in scope_all[var][fm]}
        | {sr1_mod.strip_scope_comment_py(x["prompt"]) for var in ("V1", "V2") for x in scope_all[var]["A"]}
    )
    assert tr_prompt_set.isdisjoint(all_eval_prompts_chk), "Train/eval prompt overlap detected!"
    del tr_prompts, tr_prompt_set, all_eval_prompts_chk
    all_cls = sorted(all_cls_set)
    tid_to_ci = {t: i for i, t in enumerate(all_cls)}
    print(f"[PREP OK] total_st={len(st_ids)} r2={len(r2_probs)} ({time.time()-t_start:.1f}s)", flush=True)

    # Load Gemma-4-E2B once
    model, lm, layers, norm, lm_head, softcap = gc_mod.load_base_model(g_snap, "gemma4")
    del norm
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    W_lm = lm_head.weight.detach()
    dev = W_lm.device

    # Startup exact parity check
    with torch.inference_mode():
        pi, pa = gp_mod.make_padded_batch(st_ids[:4], pad_id, dev)
        rl = model(input_ids=pi, attention_mask=pa, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[:, -1, :]
        ob = gp_mod.apply_softcap(F.linear(hl, W_lm), softcap)
        par_bf16 = float((ob.float() - rl.float()).abs().max().item())
        assert par_bf16 < 1e-3, f"Startup bf16 parity FAIL: {par_bf16}"
        del pi, pa, rl, hl, ob
    torch.cuda.empty_cache()
    print(f"[STARTUP PARITY OK] bf16_max={par_bf16:.6f}", flush=True)

    orig_w = gp_mod.snapshot_target_weights(lm)
    dev_ref_cache = gp_mod.build_dev_ref_cache(lm, W_lm, softcap, kl_dv_seqs, pad_id, batch_size=4)
    heads_inspect = list(gp_mod.TARGET_HEADS) + list(gp_mod.INSPECT_EXTRA_HEADS) + list(gp_mod.CTRL_HEADS)

    fam_defs = [
        ("Q_only", gp_mod.TARGET_HEADS, False),
        ("CTRL_Q_only", gp_mod.CTRL_HEADS, False),
    ]
    jobs = []
    for fnm, qh, inc_k in fam_defs:
        for sd in SEEDS_3:
            jobs.append({
                "arm": f"{fnm}_s{sd}",
                "family": fnm,
                "seed": sd,
                "q_heads": qh,
                "include_donor_k": inc_k,
                "delta_path": ckpt_dir / f"delta_{fnm}_s{sd}.pt",
            })

    # Stage 1: Train missing seeds (reusing verified s101 deltas from 0073eec!)
    train_logs: dict[str, Any] = {}
    for ji, jb in enumerate(jobs, 1):
        an = jb["arm"]
        dp = jb["delta_path"]
        sd = jb["seed"]
        if dp.exists():
            info = gp_mod.apply_gemma_delta_file(lm, orig_w, dp)
            gp_mod.restore_target_weights(lm, orig_w)
            dsha = sha256_file(dp)
            print(f"[SKIP TRAIN {ji}/6] {an}: {dp.name} (sha={dsha[:12]}, l2={info['delta_l2']})", flush=True)
            train_logs[an] = {"skipped_existing_reused": True, "delta_sha256": dsha, **info}
            continue

        ta = time.time()
        gp_mod.restore_target_weights(lm, orig_w)
        gp_mod.set_gemma_attn_impl(model, "sdpa")
        torch.manual_seed(sd)
        np.random.seed(sd)
        rng = np.random.default_rng(sd)
        n_tr = len(tr_ids)
        lk_perm = rng.permutation(n_tr)
        kl_perm = rng.permutation(len(kl_tr_seqs))
        lk_ptr = kl_ptr = 0

        with gp_mod.sparse_gemma_patch(lm, jb["q_heads"], jb["include_donor_k"], dev) as sp:
            n_trainable = sum(int(p.numel()) for p in sp["params"])
            with torch.inference_mode():
                tb, tab = gp_mod.make_padded_batch(tr_ids[:2], pad_id, dev)
                sp["enabled"] = False
                h0 = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
                sp["enabled"] = True
                h1 = lm(input_ids=tb, attention_mask=tab, use_cache=False).last_hidden_state
                assert float((h1 - h0).abs().max().item()) == 0.0
                del tb, tab, h0, h1

            opt = torch.optim.AdamW(sp["params"], lr=gp_mod.LR, weight_decay=gp_mod.WEIGHT_DECAY)
            hist = []
            for step in range(1, gp_mod.STEPS + 1):
                if step <= gp_mod.WARMUP:
                    cur_lr = gp_mod.LR * (step / float(gp_mod.WARMUP))
                else:
                    prog = (step - gp_mod.WARMUP) / float(gp_mod.STEPS - gp_mod.WARMUP)
                    cur_lr = gp_mod.LR * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                opt.zero_grad(set_to_none=True)
                s_ce = s_kl = 0.0
                for _ga in range(gp_mod.GRAD_ACCUM):
                    if lk_ptr + gp_mod.LOOKUP_MB > n_tr:
                        lk_perm = rng.permutation(n_tr); lk_ptr = 0
                    bi_idx = lk_perm[lk_ptr : lk_ptr + gp_mod.LOOKUP_MB].tolist(); lk_ptr += gp_mod.LOOKUP_MB
                    seqs_l = [tr_ids[g] for g in bi_idx]
                    inp_l, att_l = gp_mod.make_padded_batch(seqs_l, pad_id, dev)
                    lp_l = torch.tensor([len(s) - 1 for s in seqs_l], dtype=torch.long, device=dev)
                    ans_t = torch.tensor([tr_ans[g] for g in bi_idx], dtype=torch.long, device=dev)
                    sp["enabled"] = True
                    hs_l = lm(input_ids=inp_l, attention_mask=att_l, use_cache=False).last_hidden_state
                    h_r = hs_l[torch.arange(gp_mod.LOOKUP_MB, device=dev), lp_l, :]
                    lg_r = gp_mod.apply_softcap(F.linear(h_r.to(W_lm.dtype), W_lm).float(), softcap)
                    l_ce = F.cross_entropy(lg_r, ans_t)
                    s_ce += float(l_ce.item()) / gp_mod.GRAD_ACCUM
                    (l_ce / float(gp_mod.GRAD_ACCUM)).backward()
                    del inp_l, att_l, hs_l, h_r, lg_r, l_ce

                    if kl_ptr + gp_mod.KL_MB > len(kl_tr_seqs):
                        kl_perm = rng.permutation(len(kl_tr_seqs)); kl_ptr = 0
                    ki_idx = kl_perm[kl_ptr : kl_ptr + gp_mod.KL_MB].tolist(); kl_ptr += gp_mod.KL_MB
                    inp_k, att_k = gp_mod.make_padded_batch([kl_tr_seqs[g] for g in ki_idx], pad_id, dev)
                    sp["enabled"] = False
                    with torch.inference_mode():
                        hr_k = lm(input_ids=inp_k, attention_mask=att_k, use_cache=False).last_hidden_state.detach()
                    sp["enabled"] = True
                    hs_k = lm(input_ids=inp_k, attention_mask=att_k, use_cache=False).last_hidden_state
                    l_kl, _ = gp_mod.chunked_top32_kl_gemma(hs_k, hr_k, W_lm, softcap, inp_k, att_k, top_k=gp_mod.KL_TOP_K)
                    s_kl += float(l_kl.item()) / gp_mod.GRAD_ACCUM
                    ((gp_mod.LAMBDA_KL * l_kl) / float(gp_mod.GRAD_ACCUM)).backward()
                    del inp_k, att_k, hr_k, hs_k, l_kl

                gn = float(torch.nn.utils.clip_grad_norm_(sp["params"], gp_mod.GRAD_CLIP).item())
                opt.step()
                if step in (1, 100, 250, 500):
                    hist.append({"step": step, "ce": round(s_ce, 4), "kl": round(s_kl, 5), "gn": round(gn, 3), "el_s": round(time.time()-ta, 1)})
                    print(f"  [{an}] step={step:3d}/500 ce={s_ce:.4f} kl={s_kl:.5f} gn={gn:.3f} ({time.time()-ta:.1f}s)", flush=True)

            with torch.inference_mode():
                pi, pa = gp_mod.make_padded_batch(st_ids[:4], pad_id, dev)
                sp["enabled"] = True
                h_hk = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[:, -1, :].float()
                payload = {
                    "arm": jb["family"], "seed": sd, "base_rev": gp_mod.GEMMA_E2B_REV,
                    "script_sha256": script_sha, "q_heads": list(jb["q_heads"]),
                    "has_donor_k": bool(jb["include_donor_k"]),
                    "dq": {f"{li}:{hi}": p.detach().cpu().float() for (li, hi), p in sp["dq"].items()},
                }
                if sp["dk_donor"] is not None:
                    payload["dk_donor"] = sp["dk_donor"].detach().cpu().float()
                torch.save(payload, dp)

        m_info = gp_mod.apply_gemma_delta_file(lm, orig_w, dp)
        with torch.inference_mode():
            h_mg = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[:, -1, :].float()
            dh = (h_mg - h_hk).abs()
            hm, hx = float(dh.mean().item()), float(dh.max().item())
            dl = (gp_mod.apply_softcap(F.linear(h_mg, W_lm.float()), softcap) - gp_mod.apply_softcap(F.linear(h_hk, W_lm.float()), softcap)).abs()
            lm_m, lm_x = float(dl.mean().item()), float(dl.max().item())
            del pi, pa, h_hk, h_mg, dh, dl
        assert hm < 0.15 and lm_m < 0.20, f"Merge parity fail {an}: hm={hm} lm={lm_m}"
        gp_mod.restore_target_weights(lm, orig_w)
        pk = round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 3)
        torch.cuda.reset_peak_memory_stats()
        dt_a = round(time.time() - ta, 2)
        dsha = sha256_file(dp)
        print(f"[TRAIN DONE {ji}/6] {an}: l2={m_info['delta_l2']} h_mean={hm:.4f} lg_mean={lm_m:.4f} peak={pk}GiB ({dt_a}s)", flush=True)
        train_logs[an] = {
            "n_params": n_trainable, "delta_l2": m_info["delta_l2"], "delta_sha256": dsha,
            "merge_hidden_mean": round(hm, 6), "merge_hidden_max": round(hx, 6),
            "merge_logit_mean": round(lm_m, 6), "merge_logit_max": round(lm_x, 6),
            "peak_vram_gib": pk, "elapsed_sec": dt_a, "history": hist,
        }
        gc.collect()
        torch.cuda.empty_cache()

    # Stage 2: Evaluate untouched + all 9 arms
    eval_list = ["untouched"] + [j["arm"] for j in jobs]
    jb_map = {j["arm"]: j for j in jobs}
    results: dict[str, Any] = {}
    s3a_py_nr_idxs = [i for i, x in enumerate(s3a) if x["layout"] == "python_assign" and not x["is_recent"]]
    s2a_py_nr_idxs = [i for i, x in enumerate(s2a) if x["layout"] == "python_assign" and not x["is_recent"]]
    s3_hits: dict[str, np.ndarray] = {}
    s2_hits: dict[str, np.ndarray] = {}
    v1nc_hits: dict[str, np.ndarray] = {}
    r2_pfix: dict[str, dict[str, np.ndarray]] = {}

    for ei, an in enumerate(eval_list, 1):
        te = time.time()
        if an == "untouched":
            gp_mod.restore_target_weights(lm, orig_w)
        else:
            gp_mod.apply_gemma_delta_file(lm, orig_w, jb_map[an]["delta_path"])
        gp_mod.set_gemma_attn_impl(model, "sdpa")
        top1, cls_lg = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, st_ids, pad_id, all_cls, batch_size=32)

        def _sl(k: str):
            i0, i1 = st_slices[k]
            return top1[i0:i1], cls_lg[i0:i1]

        t_s2, _ = _sl("s2a"); t_s3, _ = _sl("s3a")
        t_l2, _ = _sl("lk2_fresh"); t_l3, _ = _sl("lk3_fresh")
        s3_hits[an] = np.array([1.0 if int(t_s3[i]) == digit_tid_by_val[int(s3a[i]["ans_val"])] else 0.0 for i in s3a_py_nr_idxs], dtype=np.float64)
        s2_hits[an] = np.array([1.0 if int(t_s2[i]) == digit_tid_by_val[int(s2a[i]["ans_val"])] else 0.0 for i in s2a_py_nr_idxs], dtype=np.float64)

        sc_s2a = gp_mod.score_lookup_breakdown(s2a, t_s2, digit_tid_by_val, digit_set, False)
        sc_s3a = gp_mod.score_lookup_breakdown(s3a, t_s3, digit_tid_by_val, digit_set, True)
        sc_l2f = gp_mod.score_lookup_breakdown(lk2_fresh, t_l2, digit_tid_by_val, digit_set, False)
        sc_l3f = gp_mod.score_lookup_breakdown(lk3_fresh, t_l3, digit_tid_by_val, digit_set, True)

        c2_sc = {}
        for k, lst in c2_meta.items():
            tk, ck = _sl(k)
            ha = [1.0 if int(tk[j]) == int(gtok.encode(str(x["ans_str"]), add_special_tokens=False)[0]) else 0.0 for j, x in enumerate(lst)]
            c2_sc[k] = round(float(np.mean(ha)), 5)

        sc_sc = {}
        for k, lst in scope_meta.items():
            tk, _ = _sl(k)
            hv = np.array([1.0 if int(tk[j]) == int(gtok.encode(str(x["ans_str"]), add_special_tokens=False)[0]) else 0.0 for j, x in enumerate(lst)], dtype=np.float64)
            sc_sc[k] = round(float(hv.mean()), 5)
            if k == "scope_V1:py_nocmt":
                v1nc_hits[an] = hv

        attn_r = {ak: gp_mod.capture_selected_heads_attn(model, aids, atpd, heads_inspect, pad_id, 32) for ak, (aids, atpd) in attn_sets.items()}
        r2_r = gp_mod.eval_r2_order_gemma(lm, W_lm, softcap, r2_probs, bos_id, pad_id, 16)
        r2_pfix[an] = r2_r.pop("_p_fix_by_cond"); r2_r.pop("_hit_by_cond")
        wt2_nll = gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_chunks, 64)
        dev_kl = gp_mod.eval_dev_kl_gemma(lm, W_lm, softcap, kl_dv_seqs, dev_ref_cache, pad_id, 4)

        results[an] = {
            "s2a": sc_s2a, "s3a": sc_s3a, "lk2_fresh": sc_l2f, "lk3_fresh": sc_l3f,
            "c2_any": c2_sc, "scope_outer": sc_sc, "attn_not_recent": attn_r,
            "r2_order": r2_r, "wt2_nll": round(float(wt2_nll), 6), "dev_kl_top32": round(float(dev_kl), 6),
        }
        p3 = sc_s3a["by_cell"]["python_assign_not_recent"]
        print(
            f"[EVAL {ei:2d}/7 {an:16s}] 3a_py={p3['said_newest']:.4f}(m={p3['said_mid']:.3f}) "
            f"2a_py={sc_s2a['by_cell']['python_assign_not_recent']['said_newest']:.4f} "
            f"lk2={sc_l2f['all_1280']['said_newest']:.4f} lk3={sc_l3f['all_1280']['said_newest']:.4f} "
            f"cIncA3={c2_sc['c2:compute_inc:A3']:.4f} V1nc={sc_sc['scope_V1:py_nocmt']:.4f} "
            f"wt2={wt2_nll:.5f} dKL={dev_kl:.5f} ({time.time()-te:.1f}s)",
            flush=True,
        )

    del model, lm, layers, lm_head, W_lm, dev_ref_cache
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 3: 3-seed means, per-seed labels, paired bootstrap 97.5% CIs
    unt_wt2 = float(results["untouched"]["wt2_nll"])
    unt_3a = float(s3_hits["untouched"].mean())
    for an in eval_list:
        results[an]["d_wt2_nll"] = round(float(results[an]["wt2_nll"]) - unt_wt2, 6)

    fam_summary: dict[str, Any] = {}
    for fi, fnm in enumerate(("Q_only", "CTRL_Q_only")):
        ms = [f"{fnm}_s{s}" for s in SEEDS_3]
        h3_m = np.mean([s3_hits[m] for m in ms], axis=0)
        c3_m = np.mean([s3_hits[f"CTRL_Q_only_s{s}"] for s in SEEDS_3], axis=0)
        h2_m = np.mean([s2_hits[m] for m in ms], axis=0)
        ou = r2_pfix["untouched"]["labelled_buggy_first"] - r2_pfix["untouched"]["labelled_fixed_first"]
        oa = np.mean([r2_pfix[m]["labelled_buggy_first"] - r2_pfix[m]["labelled_fixed_first"] for m in ms], axis=0)
        dwt_list = [results[m]["d_wt2_nll"] for m in ms]
        dkl_list = [results[m]["dev_kl_top32"] for m in ms]
        fam_summary[fnm] = {
            "seeds": list(SEEDS_3),
            "s3a_py_nr_mean": round(float(h3_m.mean()), 5),
            "s3a_py_nr_per_seed": [round(float(s3_hits[m].mean()), 5) for m in ms],
            "s3a_py_nr_mid_mean": round(float(np.mean([results[m]["s3a"]["by_cell"]["python_assign_not_recent"]["said_mid"] for m in ms])), 5),
            "s3a_py_nr_fst_mean": round(float(np.mean([results[m]["s3a"]["by_cell"]["python_assign_not_recent"]["said_first"] for m in ms])), 5),
            "s3a_py_nr_vs_unt_ci975": fb_mod.paired_boot_ci_975(h3_m - s3_hits["untouched"], n_boot=N_BOOT, seed=SEED_BOOT_2C + fi * 10),
            "s3a_py_nr_vs_ctrl_ci975": fb_mod.paired_boot_ci_975(h3_m - c3_m, n_boot=N_BOOT, seed=SEED_BOOT_2C + fi * 10 + 1),
            "s2a_py_nr_mean": round(float(h2_m.mean()), 5),
            "s2a_py_nr_vs_unt_ci975": fb_mod.paired_boot_ci_975(h2_m - s2_hits["untouched"], n_boot=N_BOOT, seed=SEED_BOOT_2C + fi * 10 + 2),
            "lk2_all_mean": round(float(np.mean([results[m]["lk2_fresh"]["all_1280"]["said_newest"] for m in ms])), 5),
            "lk2_by_cell_mean": {c: round(float(np.mean([results[m]["lk2_fresh"]["by_cell"][c]["said_newest"] for m in ms])), 5) for c in sorted(results[ms[0]]["lk2_fresh"]["by_cell"])},
            "lk3_all_mean": round(float(np.mean([results[m]["lk3_fresh"]["all_1280"]["said_newest"] for m in ms])), 5),
            "lk3_by_cell_mean": {c: round(float(np.mean([results[m]["lk3_fresh"]["by_cell"][c]["said_newest"] for m in ms])), 5) for c in sorted(results[ms[0]]["lk3_fresh"]["by_cell"])},
            "s3a_all_mean": round(float(np.mean([results[m]["s3a"]["all_1280"]["said_newest"] for m in ms])), 5),
            "s2a_all_mean": round(float(np.mean([results[m]["s2a"]["all_1280"]["said_newest"] for m in ms])), 5),
            "scope_mean": {k: round(float(np.mean([results[m]["scope_outer"][k] for m in ms])), 5) for k in sorted(results[ms[0]]["scope_outer"])},
            "scope_v1_py_nocmt_per_seed": [results[m]["scope_outer"]["scope_V1:py_nocmt"] for m in ms],
            "scope_v1_py_nocmt_vs_unt_ci975": fb_mod.paired_boot_ci_975(np.mean([v1nc_hits[m] for m in ms], axis=0) - v1nc_hits["untouched"], n_boot=N_BOOT, seed=SEED_BOOT_2C + fi * 10 + 4),
            "scope_v1_py_nocmt_vs_ctrl_ci975": fb_mod.paired_boot_ci_975(np.mean([v1nc_hits[m] for m in ms], axis=0) - np.mean([v1nc_hits[f"CTRL_Q_only_s{s}"] for s in SEEDS_3], axis=0), n_boot=N_BOOT, seed=SEED_BOOT_2C + fi * 10 + 5),
            "c2_any_mean": {k: round(float(np.mean([results[m]["c2_any"][k] for m in ms])), 5) for k in sorted(results[ms[0]]["c2_any"])},
            "r2_order_lbl_mean": round(float(oa.mean()), 5),
            "r2_order_lbl_delta_ci975": fb_mod.paired_boot_ci_975(oa - ou, n_boot=N_BOOT, seed=SEED_BOOT_2C + fi * 10 + 3),
            "d_wt2_mean": round(float(np.mean(dwt_list)), 6),
            "d_wt2_per_seed": dwt_list,
            "dev_kl_mean": round(float(np.mean(dkl_list)), 6),
            "dev_kl_per_seed": dkl_list,
            "L29H0_s2a_py_attn_mean": {
                k: round(float(np.mean([results[m]["attn_not_recent"]["s2a:python_assign_not_recent"]["L29H0"][k] for m in ms])), 5)
                for k in ("newest", "first")
            },
            "L29H0_s3a_py_attn_mean": {
                k: round(float(np.mean([results[m]["attn_not_recent"]["s3a:python_assign_not_recent"]["L29H0"][k] for m in ms])), 5)
                for k in ("newest", "first", "mid")
            },
        }

    ctrl_3a_mean = fam_summary["CTRL_Q_only"]["s3a_py_nr_mean"]
    unt_v1_nc = float(results["untouched"]["scope_outer"]["scope_V1:py_nocmt"])
    vm_q = decide_2c_verdict(
        unt_3a,
        fam_summary["Q_only"]["s3a_py_nr_mean"],
        ctrl_3a_mean,
        fam_summary["Q_only"]["d_wt2_mean"],
        fam_summary["Q_only"]["scope_mean"]["scope_V1:py_nocmt"],
        unt_v1_nc,
    )
    vm_q["per_seed"] = {
        f"s{s}": decide_2c_verdict(
            unt_3a,
            float(s3_hits[f"Q_only_s{s}"].mean()),
            float(s3_hits[f"CTRL_Q_only_s{s}"].mean()),
            results[f"Q_only_s{s}"]["d_wt2_nll"],
            float(results[f"Q_only_s{s}"]["scope_outer"]["scope_V1:py_nocmt"]),
            unt_v1_nc,
        )
        for s in SEEDS_3
    }
    verdicts_3s = {"Q_only": vm_q}

    report = {
        "status": "OK",
        "experiment": "ITEM_2C_GEMMA4_E2B_GUARDED_MIX",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~06:15 PT) Item 2C.",
        "independent_lineage_note": "google/gemma-4-E2B is an independent model lineage from Qwen3.",
        "fp32_readout_note": "Single-token accuracy uses the fp32 read-out, which matches fp64 on 400 of 400 items on 0.6B; the bf16 read-out matches on 379 (bs=32).",
        "open_book_disclaimer": "OPEN-BOOK SCORES ONLY (closed-context single-token accuracy & R2 ORDER).",
        "zero_text_stored": True,
        "script_sha256": script_sha,
        "gp_mod_sha256": gp_sha,
        "bootstrap_seed": SEED_BOOT_2C,
        "n_boot": N_BOOT,
        "startup_bf16_parity_max_abs_diff": round(par_bf16, 6),
        "train_prompts_sha256": tr_prompts_sha,
        "train_mix_meta": nc_meta,
        "train_group_counts": dict(sorted(tr_group_counts.items())),
        "train_max_gemma_len": tr_max_gemma_len,
        "heads": {
            "Q_only": [f"L{l}H{h}" for l, h in gp_mod.TARGET_HEADS],
            "CTRL_Q_only": [f"L{l}H{h}" for l, h in gp_mod.CTRL_HEADS],
        },
        "train_hyperparams": {
            "steps": gp_mod.STEPS, "warmup": gp_mod.WARMUP, "lr": gp_mod.LR,
            "weight_decay": gp_mod.WEIGHT_DECAY, "lambda_kl": gp_mod.LAMBDA_KL,
            "kl_top_k": gp_mod.KL_TOP_K, "lookup_mb": gp_mod.LOOKUP_MB,
            "kl_mb": gp_mod.KL_MB, "grad_accum": gp_mod.GRAD_ACCUM,
            "grad_clip": gp_mod.GRAD_CLIP,
        },
        "kl_meta": kl_meta,
        "primary_verdict": verdicts_3s["Q_only"],
        "verdicts": verdicts_3s,
        "family_3seed_summary": fam_summary,
        "train_logs": train_logs,
        "per_arm_results": results,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    rsha = sha256_file(out_path)
    print(f"\n=== 2C VERDICT (Q_only): {vm_q['label_with_scope']} | 3a_py={fam_summary['Q_only']['s3a_py_nr_mean']:.4f} ({fam_summary['Q_only']['s3a_py_nr_per_seed']}) ctrl={ctrl_3a_mean:.4f} V1_nc={vm_q['scope_v1_py_nocmt']:.4f} (unt={unt_v1_nc:.4f}) dWT2={fam_summary['Q_only']['d_wt2_mean']:+.5f} ===", flush=True)
    print(f"[DONE] Wrote {out_path.name} ({out_path.stat().st_size/1024:.1f} KB, sha={rsha}) in {report['elapsed_sec']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    ap.add_argument("--hf-hub", type=str, default=str(gp_mod.default_hf_hub()))
    ap.add_argument("--data-dir", type=str, default=str(gp_mod.default_data_dir()))
    ap.add_argument("--ckpt-dir", type=str, default=str(default_guarded_ckpt_dir()))
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
