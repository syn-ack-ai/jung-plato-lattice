#!/usr/bin/env python3
"""
Exploratory Study — BOUNDARY Head-Subset Retrain & Full Evaluation
Authority: AUTHOR'S NOTES 2026-12-06 ~09:55 PT (Item 5), ~11:00 PT (Item 6), ~11:35 PT (Items 3 & 4).

Retrains subsets of the 4 choosing heads on Qwen/Qwen3-0.6B-Base using the EXACT locked CHOOSER RETRAIN
TASK recipe (lr=3e-4, 500 steps, warmup=30, cosine to 0.1x, lambda_kl=1.0, topk=32, grad_accum=2,
lookup_mb=8, kl_mb=4, wd=0.01, seed_train=20261223, bf16, TF32 OFF):
  - S2        = {L19H4, L19H5}                 (KV: L19KV2; 393,216 weights = 0.0660%) [reuse s101, train s102-103]
  - T3a       = {L19H4, L19H5, L20H14}         (KV: L19KV2, L20KV7; 655,360 = 0.1099%) [train s101-103]
  - T3b       = {L19H4, L19H5, L21H8}          (KV: L19KV2, L21KV4; 655,360 = 0.1099%) [train s101-103]
  - TASK      = {L19H4, L19H5, L20H14, L21H8}  (917,504 weights = 0.1539%)             [reuse s101-103]
  - CTRL_S2   = {L19H0, L19H1}                 (393,216 weights, matched control)      [train s101-103]
  - CTRL_T3a  = {L19H0, L19H1, L20H4}          (655,360 weights, matched control)      [train s101-103]
  - CTRL_T3b  = {L19H0, L19H1, L21H14}         (655,360 weights, matched control)      [train s101-103]
  - CONTROL_4 = {L19H0, L19H1, L20H4, L21H14}  (917,504 weights, matched control)      [reuse s101-103]
  - Ref rows: untouched, AIM_s101 (reused).

Logs ~08:35 PT cost columns (weight fraction, tune-split look-up acc at steps 50/100/200/500 with
RNG state saved/restored, train wall-clock seconds, dWT2, dVault).

Scores ONCE across:
  1. Shared frozen census_confirm2 (seed=20261271, 0 prior overlap): 12 families x Form A ('ambiguous
     ending') & Form B, PLUS Form A2 ('assert {v} == ', PRIMARY for lookup_2assign, lookup_3assign,
     compute_inc) and Form A3 (no comments, bonus ref). Both any-token & restricted (+ 10d & '1' on compute_inc).
  2. Original census_conf (seed=20261248): 12 families x Form A & B + Form A2 for the 3 families.
  3. Fresh disjoint 2-assign look-up screen (seed=20261272, 1,280 items) & 3-assign (seed=20261278, 1,280 items).
  4. Fresh disjoint two-token THREAD CHECK (seed=20261277, N=480) reporting exact_latest, mixed, AND
     unmapped_digit share (~11:10 PT Item 1d lock).
  5. Fresh disjoint OPEN-BOOK R1 (seed=20261273, N=640 non-exec) — OPEN-BOOK ONLY!
  6. OPEN-BOOK R2 (455 verified single-AST mutations, 148 HE + 307 MBPP) — OPEN-BOOK ONLY!:
     2d forced choice (all 4 conds + unlabelled ORDER shift) on all arms + 2c greedy gen (labelled_fixed_first).
  7. WT2 & fresh_code_vault_1000 NLL on all arms.
  8. HumanEval (164) & Sanitized MBPP (427) STRICTLY AS COST MEASURES (CPU sandbox strictly AFTER GPU unload!).

Zero prompt/completion/code text stored in JSON. Zero PII. Offline local_files_only=True. bf16, TF32 OFF.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_5model_forward_bundle_cuda as fb_mod  # noqa: E402
import run_exploratory_clean_wording_and_hint_cuda as cw_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_open_book_cuda as ob_mod  # noqa: E402
import run_exploratory_qwen06b_chooser_retrain as rt_mod  # noqa: E402
import run_exploratory_who_overturns_and_thread_check_cuda as wt_mod  # noqa: E402

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
TOTAL_PARAMS_Q06 = 596_049_920

# Fresh disjoint seeds (start >= 20261271; 20261270 was scope_v1_v2, 20261275-76 were cw_mod boot/shuf)
SEED_CENSUS_CONF2 = 20261271
SEED_LOOKUP_2A_FRESH = 20261272
SEED_R1_FRESH = 20261273
SEED_THREAD_FRESH = 20261277
SEED_LOOKUP_3A_FRESH = 20261278
SEED_BOOT = 20261279
N_BOOT = 2000

LOCKED_LR = 0.0003
FULL_STEPS = 500
FULL_WARMUP = 30
EVAL_STEPS = (50, 100, 200, 500)

FAMS_3 = ("lookup_2assign", "lookup_3assign", "compute_inc")

HEAD_GROUPS = {
    "S2": ((19, 4), (19, 5)),
    "T3a": ((19, 4), (19, 5), (20, 14)),
    "T3b": ((19, 4), (19, 5), (21, 8)),
    "TASK": ((19, 4), (19, 5), (20, 14), (21, 8)),
    "CTRL_S2": ((19, 0), (19, 1)),
    "CTRL_T3a": ((19, 0), (19, 1), (20, 4)),
    "CTRL_T3b": ((19, 0), (19, 1), (21, 14)),
    "CONTROL_4": ((19, 0), (19, 1), (20, 4), (21, 14)),
}

ARM_DELTAS = [
    ("S2_s101", "S2", 101, "delta_S2_L19_KV2_s101.pt", False),
    ("S2_s102", "S2", 102, "delta_S2_L19_KV2_s102.pt", True),
    ("S2_s103", "S2", 103, "delta_S2_L19_KV2_s103.pt", True),
    ("T3a_s101", "T3a", 101, "delta_T3a_s101.pt", True),
    ("T3a_s102", "T3a", 102, "delta_T3a_s102.pt", True),
    ("T3a_s103", "T3a", 103, "delta_T3a_s103.pt", True),
    ("T3b_s101", "T3b", 101, "delta_T3b_s101.pt", True),
    ("T3b_s102", "T3b", 102, "delta_T3b_s102.pt", True),
    ("T3b_s103", "T3b", 103, "delta_T3b_s103.pt", True),
    ("TASK_s101", "TASK", 101, "delta_TASK_s101.pt", False),
    ("TASK_s102", "TASK", 102, "delta_TASK_s102.pt", False),
    ("TASK_s103", "TASK", 103, "delta_TASK_s103.pt", False),
    ("AIM_s101", "TASK", 101, "delta_AIM_s101.pt", False),
    ("CTRL_S2_s101", "CTRL_S2", 101, "delta_CTRL_S2_s101.pt", True),
    ("CTRL_S2_s102", "CTRL_S2", 102, "delta_CTRL_S2_s102.pt", True),
    ("CTRL_S2_s103", "CTRL_S2", 103, "delta_CTRL_S2_s103.pt", True),
    ("CTRL_T3a_s101", "CTRL_T3a", 101, "delta_CTRL_T3a_s101.pt", True),
    ("CTRL_T3a_s102", "CTRL_T3a", 102, "delta_CTRL_T3a_s102.pt", True),
    ("CTRL_T3a_s103", "CTRL_T3a", 103, "delta_CTRL_T3a_s103.pt", True),
    ("CTRL_T3b_s101", "CTRL_T3b", 101, "delta_CTRL_T3b_s101.pt", True),
    ("CTRL_T3b_s102", "CTRL_T3b", 102, "delta_CTRL_T3b_s102.pt", True),
    ("CTRL_T3b_s103", "CTRL_T3b", 103, "delta_CTRL_T3b_s103.pt", True),
    ("CONTROL_4_s101", "CONTROL_4", 101, "delta_CONTROL_s101.pt", False),
    ("CONTROL_4_s102", "CONTROL_4", 102, "delta_CONTROL_s102.pt", False),
    ("CONTROL_4_s103", "CONTROL_4", 103, "delta_CONTROL_s103.pt", False),
]

# Arms receiving full greedy R2 2c generation + HumanEval/MBPP cost-measure generation
# (ALL 3-seed primary arms + untouched + AIM_s101 + seed 101-103 of matched controls!)
GEN_ARMS_ALL_25 = ["untouched"] + [a[0] for a in ARM_DELTAS]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def boot_ci_975(diff: np.ndarray, seed: int) -> dict[str, Any]:
    diff = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    ms = diff[idx].mean(axis=1)
    lo, hi = np.quantile(ms, [0.0125, 0.9875])
    return {"mean": round(float(diff.mean()), 5), "ci975": [round(float(lo), 5), round(float(hi), 5)]}


def run_one_python_sandbox(code: str, timeout_sec: float = 5.0) -> bool:
    """Execute one isolated Python test script with timeout (CPU only, called AFTER GPU unload)."""
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", code],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_sec,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def run_dedup_sandbox(code_map: dict[str, str], max_workers: int = 4, timeout_sec: float = 5.0) -> dict[str, bool]:
    """Run deduplicated SHA->code dict across `max_workers` CPU subprocesses (stdlib-friendly -I)."""
    def _exec(kv: tuple[str, str]) -> tuple[str, bool]:
        k, code = kv
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout_sec,
                check=False,
            )
            return k, (proc.returncode == 0)
        except Exception:
            return k, False

    out: dict[str, bool] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for k, ok in ex.map(_exec, code_map.items()):
            out[k] = ok
    return out


def eval_tune_acc_noninvasive(
    stu: Any,
    tune_ids: list[list[int]],
    tune_ans_tids: np.ndarray,
    pad_id: int,
    device: Any,
) -> float:
    """Exact fp32 lm_head greedy accuracy on 400-item tune split, preserving torch RNG states."""
    import torch

    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device)
    W = stu.lm_head.weight
    V_tot = int(W.shape[0])
    norm = stu.model.norm
    N = len(tune_ids)
    hits = 0
    try:
        with torch.inference_mode():
            for b0 in range(0, N, 64):
                sub = tune_ids[b0 : b0 + 64]
                lens = [len(x) for x in sub]
                ml = max(lens)
                inp = torch.full((len(sub), ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((len(sub), ml), dtype=torch.long, device=device)
                for bi, x in enumerate(sub):
                    inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                    am[bi, : len(x)] = 1
                hs = stu.model(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
                last = torch.tensor([L - 1 for L in lens], dtype=torch.long, device=device)
                vn = hs[torch.arange(len(sub), device=device), last].float()
                bv = torch.full((len(sub),), float("-inf"), dtype=torch.float32, device=device)
                bi_t = torch.zeros((len(sub),), dtype=torch.long, device=device)
                for v0 in range(0, V_tot, 32768):
                    v1 = min(V_tot, v0 + 32768)
                    lg = torch.matmul(vn, W[v0:v1].float().T)
                    mv, mi = lg.max(dim=-1)
                    u = mv > bv
                    bv = torch.where(u, mv, bv)
                    bi_t = torch.where(u, mi + v0, bi_t)
                pred = bi_t.cpu().numpy().astype(np.int32)
                hits += int((pred == tune_ans_tids[b0 : b0 + len(sub)]).sum())
    finally:
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng, device)
    return round(hits / float(N), 5)


def train_one_boundary_arm(
    stu: Any,
    ref: Any,
    init_sd_cpu: dict[str, Any],
    train_tok_items: list[dict[str, Any]],
    tune_ids: list[list[int]],
    tune_ans_tids: np.ndarray,
    digit_id_list: list[int],
    pack: dict[str, Any],
    pad_id: int,
    device: Any,
    heads: tuple[tuple[int, int], ...],
    lr: float,
    steps: int,
    warmup: int,
    seed: int,
    save_delta_path: Path,
) -> dict[str, Any]:
    """Exact CHOOSER RETRAIN TASK loop (matching rt_mod.train_one_arm) + non-invasive step 50/100/200/500 acc."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    stu.load_state_dict(init_sd_cpu, strict=True)
    for p in stu.parameters():
        p.requires_grad_(False)
    stu.config._attn_implementation = "sdpa"
    stu.eval()

    n_tr = len(train_tok_items)
    lk_perm = rng.permutation(n_tr)
    kl_pool = pack["train_local"]
    kl_perm = rng.permutation(len(kl_pool))
    lk_ptr = 0
    kl_ptr = 0
    t0 = time.time()
    step_acc_curve: dict[str, float] = {}
    train_log: list[dict[str, Any]] = []

    with rt_mod.sparse_qk_patch(stu, heads, device) as sp:
        opt = torch.optim.AdamW(sp["params"], lr=lr, weight_decay=rt_mod.WEIGHT_DECAY)
        for step in range(1, steps + 1):
            if step <= warmup:
                cur_lr = lr * (step / float(max(1, warmup)))
            else:
                prog = (step - warmup) / float(max(1, steps - warmup))
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            s_ce = s_kl = 0.0
            for _ga in range(rt_mod.GRAD_ACCUM):
                if lk_ptr + rt_mod.LOOKUP_MB > n_tr:
                    lk_perm = rng.permutation(n_tr)
                    lk_ptr = 0
                b_idx = lk_perm[lk_ptr : lk_ptr + rt_mod.LOOKUP_MB].tolist()
                lk_ptr += rt_mod.LOOKUP_MB
                ml = max(len(train_tok_items[g]["input_ids"]) for g in b_idx)
                inp = torch.full((len(b_idx), ml), pad_id, dtype=torch.long, device=device)
                att = torch.zeros((len(b_idx), ml), dtype=torch.long, device=device)
                for j, g in enumerate(b_idx):
                    ids = train_tok_items[g]["input_ids"]
                    inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    att[j, : len(ids)] = 1
                tr_t = torch.tensor([train_tok_items[g]["t_read"] for g in b_idx], dtype=torch.long, device=device)
                ans_t = torch.tensor([digit_id_list[int(train_tok_items[g]["ans_val"])] for g in b_idx], dtype=torch.long, device=device)

                out_l = stu(input_ids=inp, attention_mask=att, use_cache=False).logits
                logits_read = out_l[torch.arange(len(b_idx), device=device), tr_t, :].float()
                loss_ce = F.cross_entropy(logits_read, ans_t)
                del out_l
                (loss_ce / float(rt_mod.GRAD_ACCUM)).backward()
                s_ce += float(loss_ce.detach().item()) / float(rt_mod.GRAD_ACCUM)

                # Top-32 KL anchor on ordinary text (exact rt_mod recipe)
                if kl_ptr + rt_mod.KL_MB > len(kl_pool):
                    kl_perm = rng.permutation(len(kl_pool))
                    kl_ptr = 0
                kr = [int(kl_pool[int(x)]) for x in kl_perm[kl_ptr : kl_ptr + rt_mod.KL_MB]]
                kl_ptr += rt_mod.KL_MB
                inp_k, att_k = rt_mod.make_kl_batch(pack, kr, pad_id, device)
                with torch.inference_mode():
                    lr_k = ref(input_ids=inp_k, attention_mask=att_k, use_cache=False).logits
                ls_k = stu(input_ids=inp_k, attention_mask=att_k, use_cache=False).logits
                l_kl, _ = rt_mod.sync_mod.compute_do_no_harm_top32_kl(ls_k, lr_k, inp_k, att_k, top_k=rt_mod.KL_TOP_K)
                s_kl += float(l_kl.item()) / float(rt_mod.GRAD_ACCUM)
                del ls_k, lr_k
                ((rt_mod.LAMBDA_KL * l_kl) / float(rt_mod.GRAD_ACCUM)).backward()
                del l_kl

            gnorm = float(torch.nn.utils.clip_grad_norm_(sp["params"], rt_mod.GRAD_CLIP).item())
            opt.step()

            if step in EVAL_STEPS:
                ta = eval_tune_acc_noninvasive(stu, tune_ids, tune_ans_tids, pad_id, device)
                step_acc_curve[f"step_{step}"] = ta
                train_log.append({
                    "step": step, "lr": round(cur_lr, 7), "ce": round(s_ce, 4),
                    "kl": round(s_kl, 5), "gnorm": round(gnorm, 4), "tune_acc_400": ta,
                    "elapsed_sec": round(time.time() - t0, 2),
                })

        merge_audit = rt_mod.export_delta_and_merge(stu, init_sd_cpu, sp["dq"], sp["dk"], heads, base_tag="step0", save_path=save_delta_path)

    wspec = rt_mod.head_kv_spec(heads)
    return {
        "loss_kind": "TASK",
        "lr": lr,
        "steps": steps,
        "warmup": warmup,
        "seed": seed,
        "weight_spec": wspec,
        "weight_fraction": round(wspec["n_trainable_params"] / float(TOTAL_PARAMS_Q06), 6),
        "weight_pct": round(100.0 * wspec["n_trainable_params"] / float(TOTAL_PARAMS_Q06), 4),
        "step_acc_curve_tune400": step_acc_curve,
        "train_log": train_log,
        "merge_audit": merge_audit,
        "train_elapsed_sec": round(time.time() - t0, 2),
    }


def eval_final_fp32_batched(
    model: Any,
    id_lists: list[list[int]],
    pad_id: int,
    all_cls_tids: list[int],
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast exact chunked fp32 final-layer argmax + class logits at t_read."""
    import torch

    N = len(id_lists)
    norm = model.model.norm
    W = model.lm_head.weight
    V_tot = int(W.shape[0])
    cls_t = torch.tensor(all_cls_tids, dtype=torch.long, device="cuda")
    W_cls_f = W.index_select(0, cls_t).float().T.contiguous()

    ft1 = np.empty(N, dtype=np.int32)
    clg = np.empty((N, len(all_cls_tids)), dtype=np.float32)
    order = sorted(range(N), key=lambda i: len(id_lists[i]))
    with torch.inference_mode():
        for b0 in range(0, N, batch_size):
            bidxs = order[b0 : b0 + batch_size]
            lens = [len(id_lists[i]) for i in bidxs]
            ml = max(lens)
            inp = torch.full((len(bidxs), ml), pad_id, dtype=torch.long, device="cuda")
            am = torch.zeros((len(bidxs), ml), dtype=torch.long, device="cuda")
            for bi, i in enumerate(bidxs):
                inp[bi, : lens[bi]] = torch.tensor(id_lists[i], dtype=torch.long, device="cuda")
                am[bi, : lens[bi]] = 1
            hs = model.model(input_ids=inp, attention_mask=am, use_cache=False).last_hidden_state
            last = torch.tensor([L - 1 for L in lens], dtype=torch.long, device="cuda")
            vn = hs[torch.arange(len(bidxs), device="cuda"), last].float()
            clg[bidxs] = torch.matmul(vn, W_cls_f).cpu().numpy()
            bv = torch.full((len(bidxs),), float("-inf"), dtype=torch.float32, device="cuda")
            bi_t = torch.zeros((len(bidxs),), dtype=torch.long, device="cuda")
            for v0 in range(0, V_tot, 32768):
                v1 = min(V_tot, v0 + 32768)
                sub = torch.matmul(vn, W[v0:v1].float().T)
                mv, mi = sub.max(dim=-1)
                u = mv > bv
                bv = torch.where(u, mv, bv)
                bi_t = torch.where(u, mi + v0, bi_t)
            ft1[bidxs] = bi_t.cpu().numpy().astype(np.int32)
    return ft1, clg


def mode_self_test() -> None:
    t0 = time.time()
    # 1. Verify exact param counts match across primary & matched control groups
    for pk, ck in (("S2", "CTRL_S2"), ("T3a", "CTRL_T3a"), ("T3b", "CTRL_T3b"), ("TASK", "CONTROL_4")):
        sp_p = rt_mod.head_kv_spec(HEAD_GROUPS[pk])
        sp_c = rt_mod.head_kv_spec(HEAD_GROUPS[ck])
        assert sp_p["n_trainable_params"] == sp_c["n_trainable_params"], f"Mismatch {pk} vs {ck}"
        assert not (set(HEAD_GROUPS[pk]) & set(HEAD_GROUPS[ck])), f"Overlap {pk} & {ck}"
        # Disjoint KV groups too
        for ly in set(sp_p["kv_by_layer"]) & set(sp_c["kv_by_layer"]):
            assert not (set(sp_p["kv_by_layer"][ly]) & set(sp_c["kv_by_layer"][ly])), f"KV overlap at L{ly}"

    # 2. Verify strict disjointness of ALL fresh splits against prior splits
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    rw = gc_mod.generate_census_dataset(seed=20261266, n_per_form=160)
    prior_c = {it["prompt"] for sp in (cd, cc, rw) for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in sp[f][fm]}
    c2 = gc_mod.generate_census_dataset(seed=SEED_CENSUS_CONF2, n_per_form=160, exclude_prompts=prior_c)
    c2_ps = [it["prompt"] for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in c2[f][fm]]
    assert len(set(c2_ps)) == 3840 and not (set(c2_ps) & prior_c)

    # Fresh R1 disjoint from 20261260
    r1_old = {x["prompt"] for x in ob_mod.generate_r1_dataset(seed=20261260, n_total=640, executable_live=False)}
    r1_new = ob_mod.generate_r1_dataset(seed=SEED_R1_FRESH, n_total=640, executable_live=False, exclude_prompts=r1_old)
    assert len({x["prompt"] for x in r1_new}) == 640 and not ({x["prompt"] for x in r1_new} & r1_old)

    # Fresh thread check disjoint from 20261265
    th_old = {x["prompt"] for x in wt_mod.generate_thread_check_dataset(seed=20261265, n_per_layout=160)}
    th_new = wt_mod.generate_thread_check_dataset(seed=SEED_THREAD_FRESH, n_per_layout=160)
    assert len({x["prompt"] for x in th_new}) == 480 and not ({x["prompt"] for x in th_new} & th_old)

    # Fresh 2a lookup disjoint from train/tune/confirm/screen
    lk_old = set()
    for sd, npc in ((20261223, 1000), (20261224, 50), (20261225, 160), (20261245, 160)):
        lk_old.update(x["prompt"] for x in rt_mod.base_mod.generate_lookup_dataset(seed=sd, n_per_cell=npc))
    lk_new = rt_mod.base_mod.generate_lookup_dataset(seed=SEED_LOOKUP_2A_FRESH, n_per_cell=160)
    ov_lk = {x["prompt"] for x in lk_new} & lk_old
    assert len(ov_lk) == 0, f"Lookup overlap: {len(ov_lk)}"

    # Quick sandbox smoke check
    assert run_dedup_sandbox({"ok": "assert 1 + 1 == 2", "bad": "assert 1 == 2"}, max_workers=2) == {"ok": True, "bad": False}

    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "params": {k: rt_mod.head_kv_spec(v)["n_trainable_params"] for k, v in HEAD_GROUPS.items()},
        "census_confirm2_n": len(c2_ps),
        "r1_fresh_n": len(r1_new),
        "thread_fresh_n": len(th_new),
        "lookup_2a_fresh_overlap": len(ov_lk),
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
    device = torch.device("cuda:0")

    hf_hub = Path(args.hf_hub_dir)
    ckpt_dir = Path(args.ckpt_dir)
    data_dir = Path(args.data_dir)
    out_p = Path(args.out_json)
    meta_sidecar = ckpt_dir / "boundary_train_meta_20261206.json"
    snap_06 = hf_hub / f"models--Qwen--Qwen3-0.6B-Base/snapshots/{REV_Q06}"

    tok = AutoTokenizer.from_pretrained(str(snap_06), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    d10_tids = np.array([int(tok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)], dtype=np.int32)
    tid_to_digit = {int(d10_tids[d]): str(d) for d in range(10)}
    tid_one = int(d10_tids[1])

    # =========================================================================
    # CPU INIT BEFORE GPU LOAD (Rule b): datasets + verified 455 R2 mutations
    # =========================================================================
    print("[INIT] Building frozen disjoint datasets & verifying 455 R2 mutations (CPU) ...", flush=True)
    cd = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_DISC, n_per_form=160)
    cc = gc_mod.generate_census_dataset(seed=gc_mod.SEED_CENSUS_CONF, n_per_form=160)
    rw = gc_mod.generate_census_dataset(seed=20261266, n_per_form=160)
    prior_c = {it["prompt"] for sp in (cd, cc, rw) for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in sp[f][fm]}
    c2 = gc_mod.generate_census_dataset(seed=SEED_CENSUS_CONF2, n_per_form=160, exclude_prompts=prior_c)
    sha_c2 = gc_mod.prompts_sha256([it["prompt"] for f in gc_mod.FAMILIES_12 for fm in ("A", "B") for it in c2[f][fm]])

    lk2_fresh = rt_mod.base_mod.generate_lookup_dataset(seed=SEED_LOOKUP_2A_FRESH, n_per_cell=160)
    lk3_fresh = gc_mod.pa_mod.generate_three_assign_dataset(seed=SEED_LOOKUP_3A_FRESH, n_per_cell=160)
    sha_lk2 = gc_mod.prompts_sha256([x["prompt"] for x in lk2_fresh])
    sha_lk3 = gc_mod.prompts_sha256([x["prompt"] for x in lk3_fresh])

    r1_old = {x["prompt"] for x in ob_mod.generate_r1_dataset(seed=20261260, n_total=640, executable_live=False)}
    r1_fresh = ob_mod.generate_r1_dataset(seed=SEED_R1_FRESH, n_total=640, executable_live=False, exclude_prompts=r1_old)
    sha_r1 = gc_mod.prompts_sha256([x["prompt"] for x in r1_fresh])

    th_fresh = wt_mod.generate_thread_check_dataset(seed=SEED_THREAD_FRESH, n_per_layout=160)
    sha_th = gc_mod.prompts_sha256([x["prompt"] for x in th_fresh])

    he_rows = json.loads((data_dir / "humaneval_164.json").read_text())
    mb_rows = json.loads((data_dir / "sanitized-mbpp.json").read_text())
    wt2_lines = json.loads((data_dir / "wikitext2_raw_test.json").read_text())
    vault_texts = [str(json.loads(l)["text"]) for l in (data_dir / "fresh_code_vault_1000.jsonl").read_text().splitlines() if l.strip()]
    r2_probs, r2_meta = ob_mod.prepare_r2_r3_problems(he_rows, mb_rows, tok)
    n_r2 = len(r2_probs)
    assert n_r2 == 455, f"Expected 455 verified R2 items, got {n_r2}"

    # Verify fresh R1 gold scripts pass cleanly
    r1_gold_map = {}
    for x in r1_fresh:
        code = (x["preamble"] + "\n" if x["preamble"] else "") + x["stub"] + x["gold_body"] + "\n" + x["test_code"]
        r1_gold_map[x["item_id"]] = code
    g_res = run_dedup_sandbox(r1_gold_map, max_workers=4, timeout_sec=5.0)
    assert all(g_res.values()), f"Fresh R1 gold failed: {sum(not v for v in g_res.values())}"

    # Training & tune splits (exact rt_mod recipe)
    tr_items = rt_mod.base_mod.generate_lookup_dataset(seed=rt_mod.SEED_REPAIR_TRAIN, n_per_cell=rt_mod.N_PER_CELL_TRAIN)
    tu_items = rt_mod.base_mod.generate_lookup_dataset(seed=rt_mod.SEED_REPAIR_TUNE, n_per_cell=rt_mod.N_PER_CELL_TUNE)
    tr_tok, digit_id_list = rt_mod.base_mod.tokenize_and_locate(tr_items, tok)
    rt_mod.cu_mod.enrich_tok_items(tr_tok)
    tu_ids = [tok.encode(x["prompt"], add_special_tokens=True) for x in tu_items]
    tu_ans_t = np.array([digit_id_list[int(x["ans_val"])] for x in tu_items], dtype=np.int32)
    pack = rt_mod.load_frames_pack_ids(str(data_dir / "live_sync_frames_pack.npz"))

    print(
        f"[INIT OK] c2={sha_c2[:12]} lk2={sha_lk2[:12]} lk3={sha_lk3[:12]} "
        f"r1={sha_r1[:12]}(640 gold OK) th={sha_th[:12]} r2={n_r2} (in {time.time()-t0:.1f}s)",
        flush=True,
    )

    # =========================================================================
    # STAGE 1: TRAIN MISSING BOUNDARY DELTAS (saving atomically to ckpt_dir)
    # =========================================================================
    saved_meta: dict[str, Any] = json.loads(meta_sidecar.read_text()) if meta_sidecar.exists() else {}
    need_train = [x for x in ARM_DELTAS if x[4] and not (ckpt_dir / x[3]).exists()]
    print(f"\n==================== [STAGE 1] TRAINING {len(need_train)} NEW 500-STEP ARMS ====================", flush=True)

    stu = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device).eval()
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in stu.state_dict().items()}

    # Mandatory exact logit parity check (catches double-norm bugs immediately!)
    with torch.inference_mode():
        chk_ids = tu_ids[:8]
        ml_c = max(len(x) for x in chk_ids)
        inp_c = torch.full((8, ml_c), pad_id, dtype=torch.long, device=device)
        am_c = torch.zeros((8, ml_c), dtype=torch.long, device=device)
        for bi, x in enumerate(chk_ids):
            inp_c[bi, :len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            am_c[bi, :len(x)] = 1
        ref_lg = stu(input_ids=inp_c, attention_mask=am_c, use_cache=False).logits
        last_c = torch.tensor([len(x) - 1 for x in chk_ids], dtype=torch.long, device=device)
        d10_t_chk = torch.tensor(d10_tids.tolist(), dtype=torch.long, device=device)
        ref_d10 = ref_lg[torch.arange(8, device=device), last_c].index_select(1, d10_t_chk).float().cpu().numpy()
    ft_chk, clg_chk = eval_final_fp32_batched(stu, chk_ids, pad_id, d10_tids.tolist(), batch_size=8)
    max_lg_err = float(np.max(np.abs(clg_chk - ref_d10)))
    assert max_lg_err < 0.25, f"Logit parity failed (double-norm?): max_err={max_lg_err}"
    unt_tu = eval_tune_acc_noninvasive(stu, tu_ids, tu_ans_t, pad_id, device)
    print(f"  [PARITY OK] max|clg_fp32 - model.logits|={max_lg_err:.5f} | untouched tune400={unt_tu:.4f}", flush=True)
    assert 0.20 <= unt_tu <= 0.55, f"Unexpected untouched tune400={unt_tu}"

    if need_train:
        ref = AutoModelForCausalLM.from_pretrained(str(snap_06), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to(device).eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        for arm_name, grp, seed, dfn, _ in need_train:
            dp = ckpt_dir / dfn
            print(f"  [TRAIN] {arm_name:15s} heads={HEAD_GROUPS[grp]} seed={seed} -> {dfn} ...", flush=True)
            tm = train_one_boundary_arm(
                stu, ref, base_sd_cpu, tr_tok, tu_ids, tu_ans_t, digit_id_list,
                pack, pad_id, device, HEAD_GROUPS[grp], LOCKED_LR, FULL_STEPS, FULL_WARMUP, seed, dp,
            )
            saved_meta[arm_name] = tm
            meta_sidecar.write_text(json.dumps(saved_meta, indent=2))
            print(
                f"    DONE {arm_name:15s} in {tm['train_elapsed_sec']:.1f}s | tune400={tm['step_acc_curve_tune400']} "
                f"| params={tm['weight_spec']['n_trainable_params']} ({tm['weight_pct']}%)",
                flush=True,
            )
        del ref
        gc.collect()
        torch.cuda.empty_cache()

    # Verify all 24 delta files exist & record SHAs
    delta_shas: dict[str, str] = {}
    for arm_name, grp, seed, dfn, _ in ARM_DELTAS:
        dp = ckpt_dir / dfn
        assert dp.exists(), f"Missing delta: {dp}"
        delta_shas[arm_name] = sha256_file(dp)

    # =========================================================================
    # STAGE 2: ALL GPU FORWARD & GENERATION PASSES (25 ARMS)
    # =========================================================================
    print("\n==================== [STAGE 2] GPU EVAL + GENERATION (25 ARMS) ====================", flush=True)
    cls_set: set[int] = set(int(x) for x in d10_tids.tolist())
    for fam in gc_mod.FAMILIES_12:
        for cs in c2[fam]["A"][0]["classes_str"]:
            cls_set.add(int(tok.encode(cs, add_special_tokens=False)[0]))
    all_cls = sorted(cls_set)
    tid_to_cp = {tid: i for i, tid in enumerate(all_cls)}

    # Pack single-token prompt bundle per arm: c2 (A, B, A2, A3) + cc (A, B, A2) + lk2_fresh + lk3_fresh
    st_prompts: list[str] = []
    st_meta: dict[str, tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = {}

    def _add_st(key: str, prompts: list[str], ans_s: list[str], cmp_s: list[str], cls_s: tuple[str, ...]) -> None:
        i0 = len(st_prompts)
        st_prompts.extend(prompts)
        at = np.array([int(tok.encode(str(x), add_special_tokens=False)[0]) for x in ans_s], dtype=np.int32)
        ct = np.array([int(tok.encode(str(x), add_special_tokens=False)[0]) for x in cmp_s], dtype=np.int32)
        cl = np.array([int(tok.encode(str(x), add_special_tokens=False)[0]) for x in cls_s], dtype=np.int32)
        st_meta[key] = (i0, len(st_prompts), at, ct, cl)

    for sp_tag, sp_obj, add_a3 in (("c2", c2, True), ("cc", cc, False)):
        for fam in gc_mod.FAMILIES_12:
            for fm in ("A", "B"):
                its = sp_obj[fam][fm]
                _add_st(f"{sp_tag}:{fam}:{fm}", [x["prompt"] for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"])
            if fam in FAMS_3:
                its = sp_obj[fam]["A"]
                _add_st(f"{sp_tag}:{fam}:A2", [cw_mod.to_form_a2(x["prompt"]) for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"])
                if add_a3:
                    _add_st(f"{sp_tag}:{fam}:A3", [cw_mod.to_form_a3(x["prompt"]) for x in its], [x["ans_str"] for x in its], [x["comp_str"] for x in its], its[0]["classes_str"])

    _add_st("lk2_fresh", [x["prompt"] for x in lk2_fresh], [str(x["ans_val"]) for x in lk2_fresh], [str(x["stale_vals"][0]) for x in lk2_fresh], gc_mod.DIGITS_10)
    _add_st("lk3_fresh", [x["prompt"] for x in lk3_fresh], [str(x["ans_val"]) for x in lk3_fresh], [str(x["val_first"]) for x in lk3_fresh], gc_mod.DIGITS_10)
    st_ids = [tok.encode(p, add_special_tokens=True) for p in st_prompts]

    th_ids_t1 = [tok.encode(x["prompt"], add_special_tokens=True) for x in th_fresh]

    # R2 2d forced-choice ids (4 * 455 = 1820)
    r2_fc_ids, r2_fc_tids, r2_fc_pos = [], [], []
    for cn in ob_mod.R2_CONDS:
        for pr in r2_probs:
            fc = pr["forced_choice"][cn]
            r2_fc_ids.append(fc["prefix_ids"])
            r2_fc_tids.append((fc["tid_fix"], fc["tid_bug"]))
            r2_fc_pos.append((fc["pos_fix_div"], fc["pos_bug_div"]))

    # R1 prompts (640), R2 2c prompts (455 labelled_fixed_first), HE (164), MBPP (427)
    r1_prompts = [x["prompt"] for x in r1_fresh]
    r2_2c_prompts = [pr["prompts_r2"]["labelled_fixed_first"] for pr in r2_probs]
    r2_2c_maxnew = [min(192, max(48, pr["ref_tok_len"] + 40)) for pr in r2_probs]
    he_prompts = [r["prompt"] for r in he_rows]
    mb_prompts = []
    for r in mb_rows:
        sig = ""
        for ln in str(r["code"]).splitlines():
            if ln.lstrip().startswith("def "):
                sig = ln
                break
        tests_str = "\n".join(r["test_list"][:1])
        mb_prompts.append(f'"""\n{r["prompt"]}\nExample test:\n{tests_str}\n"""\n{sig}\n')
    # Primary + matched ctrl arms for heavy greedy gens (HE/MBPP + R2 2c)
    heavy_gen_arms = {
        "untouched",
        "S2_s101", "S2_s102", "S2_s103",
        "T3a_s101", "T3a_s102", "T3a_s103",
        "T3b_s101", "T3b_s102", "T3b_s103",
        "TASK_s101", "TASK_s102", "TASK_s103",
        "AIM_s101",
        "CTRL_S2_s101", "CTRL_S2_s102", "CTRL_S2_s103",
        "CTRL_T3a_s101", "CTRL_T3a_s102", "CTRL_T3a_s103",
        "CTRL_T3b_s101", "CTRL_T3b_s102", "CTRL_T3b_s103",
        "CONTROL_4_s101", "CONTROL_4_s102", "CONTROL_4_s103",
    }

    st_raw_hits: dict[str, dict[str, np.ndarray]] = {}
    st_scores: dict[str, dict[str, Any]] = {}
    thread_scores: dict[str, dict[str, Any]] = {}
    r2_fc_raw: dict[str, dict[str, np.ndarray]] = {}
    nll_scores: dict[str, dict[str, float]] = {}
    r1_gens: dict[str, list[str]] = {}
    r2_2c_gens: dict[str, list[str]] = {}
    he_gens: dict[str, list[str]] = {}
    mb_gens: dict[str, list[str]] = {}

    def _greedy_gen_batch(prompts: list[str], max_new: int, bs: int) -> list[str]:
        return ob_mod.batch_greedy_generate(stu, tok, prompts, [max_new] * len(prompts), pad_id, batch_size=bs)

    d10_cp = np.array([tid_to_cp[int(t)] for t in d10_tids], dtype=np.int64)
    lk2_cells = [(x["layout"], bool(x["is_recent"])) for x in lk2_fresh]
    lk3_cells = [(x["layout"], bool(x["is_recent"])) for x in lk3_fresh]

    for arm_idx, arm_name in enumerate(GEN_ARMS_ALL_25):
        ta = time.time()
        if arm_name == "untouched":
            stu.load_state_dict(base_sd_cpu, strict=True)
        else:
            dfn = [x[3] for x in ARM_DELTAS if x[0] == arm_name][0]
            rt_mod.apply_saved_delta(stu, base_sd_cpu, ckpt_dir / dfn)
        stu.eval()

        # 1. Single-token exact fp32 bundle (c2 + cc + lk2_fresh + lk3_fresh = 11,680 prompts)
        ft1, clg = eval_final_fp32_batched(stu, st_ids, pad_id, all_cls, batch_size=64)
        a_sc: dict[str, Any] = {}
        a_ht: dict[str, np.ndarray] = {}
        for k, (i0, i1, at, ct, cl) in st_meta.items():
            cp = np.array([tid_to_cp[int(t)] for t in cl], dtype=np.int64)
            t1 = ft1[i0:i1]
            pr = cl[np.argmax(clg[i0:i1][:, cp], axis=1)]
            ha = (t1 == at).astype(np.float64)
            a_ht[k] = ha
            rec = {
                "said_any": round(float(ha.mean()), 5),
                "comp_any": round(float((t1 == ct).mean()), 5),
                "said_rst": round(float((pr == at).mean()), 5),
                "comp_rst": round(float((pr == ct).mean()), 5),
            }
            if ":compute_inc:" in k:
                p10 = d10_tids[np.argmax(clg[i0:i1][:, d10_cp], axis=1)]
                rec["said_10d"] = round(float((p10 == at).mean()), 5)
                rec["comp_initx_10d"] = round(float((p10 == ct).mean()), 5)
                rec["pred_digit_1_any"] = round(float((t1 == tid_one).mean()), 5)
                rec["pred_digit_1_when_init_neq1"] = round(float(((t1 == tid_one) & (ct != tid_one)).mean()), 5)
            if k in ("lk2_fresh", "lk3_fresh"):
                cells = lk2_cells if k == "lk2_fresh" else lk3_cells
                by_c = {}
                for ly in sorted({c[0] for c in cells}):
                    for isr in (False, True):
                        idxs = [ii for ii, c in enumerate(cells) if c == (ly, isr)]
                        by_c[f"{ly}_{'recent' if isr else 'not_recent'}"] = round(float(ha[idxs].mean()), 5)
                rec["by_cell"] = by_c
            a_sc[k] = rec
        st_scores[arm_name] = a_sc
        st_raw_hits[arm_name] = a_ht

        # 2. Fresh 2-token THREAD CHECK (N=480)
        pt1, _ = eval_final_fp32_batched(stu, th_ids_t1, pad_id, all_cls, batch_size=64)
        th_ids_t2 = [th_ids_t1[i] + [int(pt1[i])] for i in range(len(th_fresh))]
        pt2, _ = eval_final_fp32_batched(stu, th_ids_t2, pad_id, all_cls, batch_size=64)
        cnts = Counter()
        for i, it in enumerate(th_fresh):
            cnts[wt_mod.classify_two_digit_answer(tid_to_digit.get(int(pt1[i])), tid_to_digit.get(int(pt2[i])), it)] += 1
        nth = float(len(th_fresh))
        mx_c = cnts["mixed_latest_stale"] + cnts["mixed_other_pair"]
        thread_scores[arm_name] = {
            "n": len(th_fresh),
            "exact_latest": round(cnts["exact_latest"] / nth, 5),
            "mixed_total": round(mx_c / nth, 5),
            "mixed_latest_stale": round(cnts["mixed_latest_stale"] / nth, 5),
            "mixed_other_pair": round(cnts["mixed_other_pair"] / nth, 5),
            "unmapped_digit": round(cnts["unmapped_digit"] / nth, 5),
            "exact_stale": round(cnts["exact_stale"] / nth, 5),
            "exact_distractor": round(cnts["exact_distractor"] / nth, 5),
            "non_digit": round(cnts["non_digit"] / nth, 5),
            "counts": dict(cnts),
        }

        # 3. Open-book R2 2d forced choice (all 4 conds, 455 items)
        lf, lb, af, ab = ob_mod.capture_4head_attn_and_pair_logits(stu, r2_fc_ids, r2_fc_tids, r2_fc_pos, pad_id, batch_size=32)
        r2_fc_raw[arm_name] = {"lg_fix": lf, "lg_bug": lb, "att_fix": af.mean(axis=1), "att_bug": ab.mean(axis=1)}

        # 4. WT2 & vault NLL
        wt2, _ = rt_mod.sync_mod._eval_wikitext2_nll(stu, tok, wt2_lines)
        vlt, _ = rt_mod.sync_mod._eval_lm_nll_per_item(stu, tok, vault_texts)
        nll_scores[arm_name] = {"wt2_nll": round(float(wt2), 6), "vault_nll": round(float(vlt), 6)}

        # 5. Open-book R1 fresh greedy generation (max_new=16)
        r1_gens[arm_name] = [rt_mod.sync_mod._truncate_python_completion(s) for s in _greedy_gen_batch(r1_prompts, 16, 64)]

        # 6. Heavy greedy generations (R2 2c + HE + MBPP)
        if arm_name in heavy_gen_arms:
            r2_2c_gens[arm_name] = [rt_mod.sync_mod._truncate_python_completion(s) for s in ob_mod.batch_greedy_generate(stu, tok, r2_2c_prompts, r2_2c_maxnew, pad_id, batch_size=64)]
            he_gens[arm_name] = [rt_mod.sync_mod._truncate_python_completion(s) for s in _greedy_gen_batch(he_prompts, 192, 32)]
            mb_gens[arm_name] = [rt_mod.sync_mod._truncate_python_completion(s) for s in _greedy_gen_batch(mb_prompts, 192, 48)]

        print(
            f"  [EVAL {arm_idx+1:2d}/{len(GEN_ARMS_ALL_25)}] {arm_name:15s} ({time.time()-ta:.1f}s) | "
            f"lk2={a_sc['lk2_fresh']['said_any']:.3f} c2_l2A2={a_sc['c2:lookup_2assign:A2']['said_any']:.3f} "
            f"l3A2={a_sc['c2:lookup_3assign:A2']['said_any']:.3f} cIncA2={a_sc['c2:compute_inc:A2']['said_any']:.3f}(r={a_sc['c2:compute_inc:A2']['said_rst']:.3f}) "
            f"vsA={a_sc['c2:var_shadowing:A']['said_any']:.3f} thr_lat={thread_scores[arm_name]['exact_latest']:.3f} "
            f"mx={thread_scores[arm_name]['mixed_total']:.4f} unm={thread_scores[arm_name]['unmapped_digit']:.3f} wt2={wt2:.4f}",
            flush=True,
        )

    # STRICT RULE (b): UNLOAD GPU COMPLETELY BEFORE CPU SANDBOX EXECUTION!
    del stu, base_sd_cpu
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 3: DEDUPLICATED CPU SANDBOX EXECUTION (GPU EMPTY!)
    # =========================================================================
    print("\n==================== [STAGE 3] DEDUPLICATED CPU SANDBOX (GPU UNLOADED) ====================", flush=True)
    tsb = time.time()
    uniq_codes: dict[str, str] = {}
    r1_keys: dict[str, list[str]] = {}
    r2_keys: dict[str, list[str]] = {}
    he_keys: dict[str, list[str]] = {}
    mb_keys: dict[str, list[str]] = {}

    def _reg(code: str) -> str:
        hk = hashlib.sha256(code.encode("utf-8", errors="replace")).hexdigest()[:24]
        if hk not in uniq_codes:
            uniq_codes[hk] = code
        return hk

    for arm in GEN_ARMS_ALL_25:
        r1_keys[arm] = [
            _reg(((x["preamble"] + "\n" if x["preamble"] else "") + x["stub"] + g + "\n" + x["test_code"]))
            for x, g in zip(r1_fresh, r1_gens[arm])
        ]
        if arm in heavy_gen_arms:
            r2_keys[arm] = [
                _reg(pr["imports_prefix"] + pr["stub"] + g + pr["test_tail"])
                for pr, g in zip(r2_probs, r2_2c_gens[arm])
            ]
            he_keys[arm] = [
                _reg(r["prompt"] + g + "\n" + r["test"] + f"\ncheck({r['entry_point']})\n")
                for r, g in zip(he_rows, he_gens[arm])
            ]
            mb_keys[arm] = [
                _reg("\n".join(r.get("test_imports", [])) + "\n" + mp + g + "\n" + "\n".join(r["test_list"]) + "\n")
                for r, mp, g in zip(mb_rows, mb_prompts, mb_gens[arm])
            ]

    print(f"  Executing {len(uniq_codes)} unique sandbox scripts (4 CPU workers, timeout=5s) ...", flush=True)
    sb_res = run_dedup_sandbox(uniq_codes, max_workers=4, timeout_sec=5.0)
    print(f"  Sandbox finished in {time.time()-tsb:.1f}s ({sum(sb_res.values())}/{len(sb_res)} passed)", flush=True)

    # Clear raw generation strings immediately — ZERO text stored!
    del uniq_codes, r1_gens, r2_2c_gens, he_gens, mb_gens

    r1_hits = {a: np.array([1.0 if sb_res[k] else 0.0 for k in r1_keys[a]], dtype=np.float64) for a in GEN_ARMS_ALL_25}
    r2_2c_hits = {a: np.array([1.0 if sb_res[k] else 0.0 for k in r2_keys[a]], dtype=np.float64) for a in heavy_gen_arms}
    he_hits = {a: np.array([1.0 if sb_res[k] else 0.0 for k in he_keys[a]], dtype=np.float64) for a in heavy_gen_arms}
    mb_hits = {a: np.array([1.0 if sb_res[k] else 0.0 for k in mb_keys[a]], dtype=np.float64) for a in heavy_gen_arms}

    r1_stale_m = np.array([bool(x["stale"]) for x in r1_fresh])
    r1_comp_m = np.array([bool(x["compute"]) for x in r1_fresh])

    def _ord_vec(a: str) -> np.ndarray:
        lf, lb = r2_fc_raw[a]["lg_fix"], r2_fc_raw[a]["lg_bug"]
        s2 = (lf[2 * n_r2 : 3 * n_r2] > lb[2 * n_r2 : 3 * n_r2]).astype(np.float64)
        s3 = (lb[3 * n_r2 : 4 * n_r2] > lf[3 * n_r2 : 4 * n_r2]).astype(np.float64)
        return 0.5 * ((2.0 * s2 - 1.0) + (2.0 * s3 - 1.0))

    u_ord = _ord_vec("untouched")
    u_lff_fc = (r2_fc_raw["untouched"]["lg_fix"][n_r2 : 2 * n_r2] > r2_fc_raw["untouched"]["lg_bug"][n_r2 : 2 * n_r2]).astype(np.float64)
    u_wt2 = nll_scores["untouched"]["wt2_nll"]
    u_vlt = nll_scores["untouched"]["vault_nll"]

    groups_3s = {
        "untouched": ["untouched"],
        "S2_3s": ["S2_s101", "S2_s102", "S2_s103"],
        "T3a_3s": ["T3a_s101", "T3a_s102", "T3a_s103"],
        "T3b_3s": ["T3b_s101", "T3b_s102", "T3b_s103"],
        "TASK_3s": ["TASK_s101", "TASK_s102", "TASK_s103"],
        "AIM_s101": ["AIM_s101"],
        "CTRL_S2_3s": ["CTRL_S2_s101", "CTRL_S2_s102", "CTRL_S2_s103"],
        "CTRL_T3a_3s": ["CTRL_T3a_s101", "CTRL_T3a_s102", "CTRL_T3a_s103"],
        "CTRL_T3b_3s": ["CTRL_T3b_s101", "CTRL_T3b_s102", "CTRL_T3b_s103"],
        "CONTROL_4_3s": ["CONTROL_4_s101", "CONTROL_4_s102", "CONTROL_4_s103"],
    }

    group_summary: dict[str, Any] = {}
    for gname, alist in groups_3s.items():
        k_n = float(len(alist))
        ov = sum(_ord_vec(a) for a in alist) / k_n
        lff_fc = sum((r2_fc_raw[a]["lg_fix"][n_r2 : 2 * n_r2] > r2_fc_raw[a]["lg_bug"][n_r2 : 2 * n_r2]).astype(np.float64) for a in alist) / k_n
        r1v = sum(r1_hits[a] for a in alist) / k_n
        r2c = sum(r2_2c_hits[a] for a in alist) / k_n
        hev = sum(he_hits[a] for a in alist) / k_n
        mbv = sum(mb_hits[a] for a in alist) / k_n
        ord_ci = boot_ci_975(ov - u_ord, SEED_BOOT + 1)

        def _mg(key: str, field: str = "said_any") -> float:
            return round(float(np.mean([st_scores[a][key][field] for a in alist])), 5)

        group_summary[gname] = {
            "arms": alist,
            "n_params": rt_mod.head_kv_spec(HEAD_GROUPS[gname.replace("_3s", "")])["n_trainable_params"] if gname.replace("_3s", "") in HEAD_GROUPS else (917504 if gname == "AIM_s101" else 0),
            "weight_pct": round(100.0 * (rt_mod.head_kv_spec(HEAD_GROUPS[gname.replace("_3s", "")])["n_trainable_params"] if gname.replace("_3s", "") in HEAD_GROUPS else (917504 if gname == "AIM_s101" else 0)) / float(TOTAL_PARAMS_Q06), 4),
            "lookup_2a_fresh_1280": _mg("lk2_fresh"),
            "lookup_3a_fresh_1280": _mg("lk3_fresh"),
            "c2_primary_A2": {
                "lookup_2assign_any": _mg("c2:lookup_2assign:A2"),
                "lookup_3assign_any": _mg("c2:lookup_3assign:A2"),
                "compute_inc_any": _mg("c2:compute_inc:A2"),
                "compute_inc_rst8": _mg("c2:compute_inc:A2", "said_rst"),
                "compute_inc_pred_1_any": _mg("c2:compute_inc:A2", "pred_digit_1_any"),
                "per_seed_compute_inc_any": [st_scores[a]["c2:compute_inc:A2"]["said_any"] for a in alist],
            },
            "c2_nocomment_A3": {
                "lookup_2assign_any": _mg("c2:lookup_2assign:A3"),
                "lookup_3assign_any": _mg("c2:lookup_3assign:A3"),
                "compute_inc_any": _mg("c2:compute_inc:A3"),
            },
            "c2_ambiguous_ending_A": {
                "note": "ambiguous ending ('{name} = ')",
                "lookup_2assign_any": _mg("c2:lookup_2assign:A"),
                "lookup_3assign_any": _mg("c2:lookup_3assign:A"),
                "compute_inc_any": _mg("c2:compute_inc:A"),
                "compute_inc_rst8": _mg("c2:compute_inc:A", "said_rst"),
            },
            "c2_var_shadowing": {
                "A_any": _mg("c2:var_shadowing:A"),
                "B_any": _mg("c2:var_shadowing:B"),
                "pooled_any": round(0.5 * (_mg("c2:var_shadowing:A") + _mg("c2:var_shadowing:B")), 5),
            },
            "c2_all12_pooled_any": {
                fam: round(0.5 * (_mg(f"c2:{fam}:A2" if fam in FAMS_3 else f"c2:{fam}:A") + _mg(f"c2:{fam}:B")), 5)
                for fam in gc_mod.FAMILIES_12
            },
            "c2_all12_per_form": {
                fam: {
                    fm: {"any": _mg(f"c2:{fam}:{fm}"), "rst": _mg(f"c2:{fam}:{fm}", "said_rst")}
                    for fm in (("A", "A2", "A3", "B") if fam in FAMS_3 else ("A", "B"))
                }
                for fam in gc_mod.FAMILIES_12
            },
            "cc_ref_A2": {
                "lookup_2assign_any": _mg("cc:lookup_2assign:A2"),
                "lookup_3assign_any": _mg("cc:lookup_3assign:A2"),
                "compute_inc_any": _mg("cc:compute_inc:A2"),
                "compute_inc_rst8": _mg("cc:compute_inc:A2", "said_rst"),
            },
            "thread_check_fresh_480": {
                "exact_latest": round(float(np.mean([thread_scores[a]["exact_latest"] for a in alist])), 5),
                "mixed_total": round(float(np.mean([thread_scores[a]["mixed_total"] for a in alist])), 5),
                "unmapped_digit": round(float(np.mean([thread_scores[a]["unmapped_digit"] for a in alist])), 5),
            },
            "open_book_R1_fresh_640": {
                "note": "OPEN-BOOK SCORE ONLY",
                "overall": round(float(r1v.mean()), 5),
                "minus_unt": boot_ci_975(r1v - r1_hits["untouched"], SEED_BOOT + 2),
                "stale_320": round(float(r1v[r1_stale_m].mean()), 5),
                "fresh_320": round(float(r1v[~r1_stale_m].mean()), 5),
                "use_320": round(float(r1v[~r1_comp_m].mean()), 5),
                "compute_320": round(float(r1v[r1_comp_m].mean()), 5),
            },
            "open_book_R2_455": {
                "note": "OPEN-BOOK SCORE ONLY",
                "fc_lff_outrank": round(float(lff_fc.mean()), 5),
                "fc_lff_minus_unt": boot_ci_975(lff_fc - u_lff_fc, SEED_BOOT + 3),
                "fc_ORDER_2nd_minus_1st": round(float(ov.mean()), 5),
                "fc_ORDER_minus_unt": ord_ci,
                "fc_ORDER_reading": ob_mod.decide_order_reading(ord_ci) if gname != "untouched" else "REFERENCE",
                "fc_ORDER_per_seed": [round(float(_ord_vec(a).mean()), 5) for a in alist],
                "gen_2c_lff_pass": round(float(r2c.mean()), 5),
                "gen_2c_lff_minus_unt": boot_ci_975(r2c - r2_2c_hits["untouched"], SEED_BOOT + 4),
            },
            "cost_measures": {
                "note": "HumanEval and MBPP reported strictly as cost measures",
                "dWT2": round(float(np.mean([nll_scores[a]["wt2_nll"] - u_wt2 for a in alist])), 6),
                "dVault": round(float(np.mean([nll_scores[a]["vault_nll"] - u_vlt for a in alist])), 6),
                "HE_pass1": round(float(hev.mean()), 5),
                "HE_minus_unt": boot_ci_975(hev - he_hits["untouched"], SEED_BOOT + 5),
                "HE_per_seed": [round(float(he_hits[a].mean()), 5) for a in alist],
                "MBPP_pass1": round(float(mbv.mean()), 5),
                "MBPP_minus_unt": boot_ci_975(mbv - mb_hits["untouched"], SEED_BOOT + 6),
                "MBPP_per_seed": [round(float(mb_hits[a].mean()), 5) for a in alist],
            },
        }

    # Score registered ~11:35 PT Item 3 predictions + ~11:00 PT Item 6 (10:46 PT) + S2 gate!
    gs = group_summary
    s2g, t3ag, t3bg, tkg, ung = gs["S2_3s"], gs["T3a_3s"], gs["T3b_3s"], gs["TASK_3s"], gs["untouched"]
    p_i = {
        "l2_A2_ge_098": s2g["c2_primary_A2"]["lookup_2assign_any"] >= 0.98,
        "l3_A2_ge_098": s2g["c2_primary_A2"]["lookup_3assign_any"] >= 0.98,
        "cinc_A2_any_ge_060": s2g["c2_primary_A2"]["compute_inc_any"] >= 0.60,
        "order_within_004": abs(s2g["open_book_R2_455"]["fc_ORDER_minus_unt"]["mean"]) <= 0.04,
        "var_shadowing_le_005": s2g["c2_var_shadowing"]["pooled_any"] <= 0.05,
    }
    p_i["all_passed"] = all(p_i.values())
    diff_t3a_cinc = s2g["c2_primary_A2"]["compute_inc_any"] - t3ag["c2_primary_A2"]["compute_inc_any"]
    p_ii = {"S2_minus_T3a_cinc_A2_any": round(diff_t3a_cinc, 5), "ge_020": diff_t3a_cinc >= 0.20}
    ord_t3b = t3bg["open_book_R2_455"]["fc_ORDER_minus_unt"]["mean"]
    p_iii = {"T3b_ORDER_minus_unt": round(ord_t3b, 5), "ge_010": ord_t3b >= 0.10}
    against_s2_lucky = s2g["c2_primary_A2"]["compute_inc_any"] < 0.45

    # Per-effect attribution (~11:00 PT Item 6)
    def _attr_head(u_val: float, s2_val: float, a_val: float, b_val: float, tk_val: float, higher_is_effect: bool = True) -> str:
        sgn = 1.0 if higher_is_effect else -1.0
        tot = sgn * (tk_val - u_val)
        if tot <= 0.05:
            return "NO_EFFECT"
        d_s2 = sgn * (s2_val - u_val)
        d_a = sgn * (a_val - s2_val)
        d_b = sgn * (b_val - s2_val)
        if d_s2 >= 0.60 * tot:
            return "CARRIED_BY_L19"
        if d_a >= 0.50 * (tot - d_s2) and d_a > 2.0 * max(0.0, d_b):
            return "ADDED_BY_L20H14"
        if d_b >= 0.50 * (tot - d_s2) and d_b > 2.0 * max(0.0, d_a):
            return "ADDED_BY_L21H8"
        return "JOINT_OR_SPLIT"

    attributions = {
        "lookup_2a_fresh_1280": _attr_head(ung["lookup_2a_fresh_1280"], s2g["lookup_2a_fresh_1280"], t3ag["lookup_2a_fresh_1280"], t3bg["lookup_2a_fresh_1280"], tkg["lookup_2a_fresh_1280"], True),
        "var_shadowing_drop_pooled": _attr_head(ung["c2_var_shadowing"]["pooled_any"], s2g["c2_var_shadowing"]["pooled_any"], t3ag["c2_var_shadowing"]["pooled_any"], t3bg["c2_var_shadowing"]["pooled_any"], tkg["c2_var_shadowing"]["pooled_any"], False),
        "lookup_2assign_ambig_A_override": _attr_head(ung["c2_ambiguous_ending_A"]["lookup_2assign_any"], s2g["c2_ambiguous_ending_A"]["lookup_2assign_any"], t3ag["c2_ambiguous_ending_A"]["lookup_2assign_any"], t3bg["c2_ambiguous_ending_A"]["lookup_2assign_any"], tkg["c2_ambiguous_ending_A"]["lookup_2assign_any"], True),
        "compute_inc_A2_any_drop_vs_S2": "ADDED_BY_L20H14" if (s2g["c2_primary_A2"]["compute_inc_any"] - t3ag["c2_primary_A2"]["compute_inc_any"]) > 2.0 * max(0.0, s2g["c2_primary_A2"]["compute_inc_any"] - t3bg["c2_primary_A2"]["compute_inc_any"]) else "JOINT_OR_L21H8",
        "open_book_R2_ORDER_shift": _attr_head(ung["open_book_R2_455"]["fc_ORDER_2nd_minus_1st"], s2g["open_book_R2_455"]["fc_ORDER_2nd_minus_1st"], t3ag["open_book_R2_455"]["fc_ORDER_2nd_minus_1st"], t3bg["open_book_R2_455"]["fc_ORDER_2nd_minus_1st"], tkg["open_book_R2_455"]["fc_ORDER_2nd_minus_1st"], True),
    }

    s2_gate_pass = (
        s2g["lookup_2a_fresh_1280"] >= 0.90
        and s2g["c2_primary_A2"]["compute_inc_any"] >= ung["c2_primary_A2"]["compute_inc_any"] - 0.03
    )

    print("\n==================== BOUNDARY 3-SEED HEADLINE TABLE ====================", flush=True)
    for gname in groups_3s:
        g = gs[gname]
        print(
            f"  {gname:13s} ({g['weight_pct']:.3f}%) | lk2={g['lookup_2a_fresh_1280']:.3f} lk3={g['lookup_3a_fresh_1280']:.3f} "
            f"| A2 l2={g['c2_primary_A2']['lookup_2assign_any']:.3f} l3={g['c2_primary_A2']['lookup_3assign_any']:.3f} "
            f"cInc={g['c2_primary_A2']['compute_inc_any']:.3f}(r={g['c2_primary_A2']['compute_inc_rst8']:.3f},'1'={g['c2_primary_A2']['compute_inc_pred_1_any']:.3f}) "
            f"| ambA l2={g['c2_ambiguous_ending_A']['lookup_2assign_any']:.3f} | vs={g['c2_var_shadowing']['pooled_any']:.3f} "
            f"| R1={g['open_book_R1_fresh_640']['overall']:.3f}(st={g['open_book_R1_fresh_640']['stale_320']:.3f}) "
            f"| R2_ORD={g['open_book_R2_455']['fc_ORDER_2nd_minus_1st']:+.3f}(d={g['open_book_R2_455']['fc_ORDER_minus_unt']['mean']:+.3f}) 2c={g['open_book_R2_455']['gen_2c_lff_pass']:.3f} "
            f"| thr={g['thread_check_fresh_480']['exact_latest']:.3f}(mx={g['thread_check_fresh_480']['mixed_total']:.4f},unm={g['thread_check_fresh_480']['unmapped_digit']:.3f}) "
            f"| HE={g['cost_measures']['HE_pass1']:.3f} MBPP={g['cost_measures']['MBPP_pass1']:.3f} dWT2={g['cost_measures']['dWT2']:+.4f}",
            flush=True,
        )
    print("\n  PREDICTIONS (~11:35 PT Item 3):", json.dumps({"i_S2": p_i, "ii_T3a": p_ii, "iii_T3b": p_iii, "against_S2_lucky": against_s2_lucky, "S2_selective_repair_gate": s2_gate_pass}), flush=True)
    print("  HEAD ATTRIBUTIONS (~11:00 PT Item 6):", json.dumps(attributions), flush=True)

    rep = {
        "status": "OK",
        "authority_ref": "AUTHOR'S NOTES 2026-12-06 ~09:55 PT (Item 5), ~11:00 PT (Item 6), ~11:35 PT (Items 3 & 4)",
        "zero_text_stored": True,
        "open_book_disclaimer": "R1 and R2 rows are OPEN-BOOK SCORES ONLY. HumanEval and MBPP are reported strictly as cost measures.",
        "lead_candidate_note": "S2 is the lead candidate for SELECTIVE REPAIR ('T3b is the arm to watch' withdrawn per ~11:35 PT Item 3).",
        "script_sha256": sha256_file(Path(__file__)),
        "dataset_shas": {
            "census_confirm2_20261271": sha_c2,
            "lookup_2a_fresh_20261272": sha_lk2,
            "lookup_3a_fresh_20261278": sha_lk3,
            "r1_fresh_20261273": sha_r1,
            "thread_fresh_20261277": sha_th,
        },
        "r2_filter_meta": r2_meta,
        "delta_sha256s": delta_shas,
        "train_cost_meta_new_arms": saved_meta,
        "predictions_scored": {
            "pred_1135_i_S2": p_i,
            "pred_1135_ii_T3a": p_ii,
            "pred_1135_iii_T3b": p_iii,
            "against_S2_compute_inc_lt_045": against_s2_lucky,
            "pred_1046_pt_text": "one of the two extra heads both holds the lead after choosing and breaks x=x+1, later head is candidate",
            "pred_1046_pt_against": "the two effects come from different heads",
            "head_attributions": attributions,
            "s2_gate_for_selective_repair": s2_gate_pass,
        },
        "group_3seed_summary": group_summary,
        "per_arm_nll": nll_scores,
        "per_arm_thread": thread_scores,
        "per_arm_single_token": st_scores,
        "per_arm_open_book_R1_rate": {a: round(float(r1_hits[a].mean()), 5) for a in GEN_ARMS_ALL_25},
        "per_arm_open_book_R2_2c_rate": {a: round(float(r2_2c_hits[a].mean()), 5) for a in heavy_gen_arms},
        "per_arm_cost_HE_rate": {a: round(float(he_hits[a].mean()), 5) for a in heavy_gen_arms},
        "per_arm_cost_MBPP_rate": {a: round(float(mb_hits[a].mean()), 5) for a in heavy_gen_arms},
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\n[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={sha256_file(out_p)[:12]}) in {rep['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default="")
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        for k in ("hf_hub_dir", "ckpt_dir", "data_dir", "out_json"):
            assert getattr(args, k), f"Missing --{k.replace('_', '-')}"
        mode_run(args)


if __name__ == "__main__":
    main()
