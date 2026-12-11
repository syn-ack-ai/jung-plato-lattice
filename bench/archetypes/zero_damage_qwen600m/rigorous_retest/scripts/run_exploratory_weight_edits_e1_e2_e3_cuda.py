"""Exploratory Zero-Gradient Direct Weight Edits & Base Failure Census (E1, E2, Conditional E3).

Logged as exploratory under Deviations in `prereg_missing_part.md` BEFORE execution.
STRICT RULE: NEVER opens or touches `fresh_exec_pass1_vault_1000.jsonl`!
Screens strictly on `fresh_exec_dev_200.jsonl` only (inside `bwrap` OS sandbox).

E1 — Closed-Form ROME/MEMIT JPL Weight Edit (no gradient steps, no KL anchor, no PCGrad, no l_perp):
  - Matrices: `down_proj` of block 8 (30%), block 14 (50%), then both (sequential L8 -> L14).
  - K  = `down_proj` inputs at the Exp 257 alignment positions (exact 1,200 stratified fit passages).
  - dH = `(z_star - z_cur) @ V_q.T` using the exact same targets, `R_star`, and `V_q` as `recipe_rigorous.py`.
  - C  = `down_proj` input second-moment matrix on >= 100k general-text tokens (WikiText-2 train +
         KodCode train; strictly disjoint from WikiText-2 test, held_gut, dev_code, and dev_200).
  - dW = `dH K^T (K K^T + lam * C_scaled)^-1`; chooses `lam` from 5 log-spaced values using
         2-fold passage-grouped fit-set OOF r2 ONLY (zero contact with any eval/dev set).
  - Arms: `true` (deterministic), `shuffle_within_domain` (5 seeds 101-105),
          `random_dw_matched` (5 seeds 101-105, matched exact per-matrix Frobenius norm).
  - Reports: blind r2 (Phi-4, OLMo 3) at L8 & L14; FP32 token KL from base; canonical FP32
             held_gut, WikiText-2, dev_code NLL; greedy pass@1 on `fresh_exec_dev_200` (`bwrap`);
             10k item-level paired bootstrap (`true` vs `shuffled`, vs `random_dw_matched`, vs `base`).

E2 — Failure Census on Base `Qwen/Qwen3-0.6B`:
  - Benchmarks: HumanEval (164), MBPP test (257), dev MBPP (170), and Proc 41-80 (200).
  - Classifies EVERY failure into 4 mutually exclusive classes:
      `repetition_loop` / `token_limit_hit` / `syntax_or_format_error` / `runs_but_wrong`
  - Reports exact counts, shares, sub-error breakdown, and 5 concrete examples per class.

E3 — Conditional Rank-1 Projection Edit (`W <- (I - v v^T) W`, MIT CSAIL style):
  - Triggered if E2 shows a failure class > 30% of failures (reports explicitly whether any
    mechanical/blocking defect vs. `runs_but_wrong` exceeds 30%).
  - Estimates `v = unit(mean(h_fail) - mean(h_pass))` per block `L0..L27` strictly on practice
    items (`rl_train_tasks_500.jsonl[:300]`, zero overlap with dev_200 or vault_1000).
  - Applies `W <- (I - v v^T) W` on `down_proj` of the 2 blocks with largest normalized separation.
  - Control: 5 seeds of random unit direction on the exact same 2 blocks.
  - Screens on `fresh_exec_dev_200` (not a vault result).
"""
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
EXP258_DIR = ROOT.parent / "exp258_code_lattice"
EXP268_DIR = ROOT.parent / "exp268_pillar3_scaleup"
for p in (str(ROOT), str(EXP258_DIR), str(EXP268_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_exec_pass1_vault as bev  # noqa: E402
import eval_rigorous as ev  # noqa: E402
import recipe_rigorous as rec  # noqa: E402
import run_exp257_cancellation_diagnostic_cuda as diag257  # noqa: E402

SEEDS = [101, 102, 103, 104, 105]
LAM_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
OUT_DIR = ROOT / "results_exploratory_edits"
T_CRIT_DF4 = 2.7764451051977987


def item_boot_binary(a_bools, b_bools_list, n_boot=10000, seed=42):
    """Item-level paired bootstrap for binary pass@1: deterministic `a` minus mean of `b_list`."""
    a = np.asarray(a_bools, dtype=np.float64)
    B = np.asarray(b_bools_list, dtype=np.float64)
    b_mean = B.mean(axis=0) if B.ndim == 2 else B
    d = a - b_mean
    N = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N, size=(n_boot, N))
    boots = d[idx].sum(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float(np.mean(boots <= 0.0)), float(np.mean(boots >= 0.0))))
    return {
        "n_items": int(N),
        "a_hits": round(float(a.sum()), 2),
        "b_mean_hits": round(float(b_mean.sum()), 2),
        "diff_tasks": round(float(d.sum()), 3),
        "diff_pp": round(float(d.mean() * 100.0), 3),
        "boot_ci95_tasks": [round(float(lo), 3), round(float(hi), 3)],
        "boot_ci95_pp": [round(float(lo / N * 100.0), 3), round(float(hi / N * 100.0), 3)],
        "boot_p": round(max(p, 1.0 / n_boot), 5),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def load_general_cov_sequences(tok, target_tokens: int = 120000):
    """Load >= 100k general-text tokens (50% WikiText-2 train + 50% KodCode train),
    strictly disjoint from WikiText-2 test, held_gut, dev_code, and fresh_exec_dev_200."""
    half_tok = target_tokens // 2
    wt_seqs, wt_toks = [], 0
    try:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        buf = []
        for row in ds:
            txt = row["text"].strip()
            if len(txt) < 40:
                continue
            buf.append(txt)
            if len(buf) >= 4:
                ids = tok.encode("\n".join(buf), add_special_tokens=False)[:512]
                buf = []
                if len(ids) >= 32:
                    wt_seqs.append(ids)
                    wt_toks += len(ids)
                    if wt_toks >= half_tok:
                        break
    except Exception as e:
        print(f"[E1:WARN] HF wikitext train load fallback ({e}); using Exp257 train prose.", flush=True)
        d_t = np.load(ev.default_paths()["targets_npz"], allow_pickle=True)
        ids_f, ids_o = d_t["tr_ids_flat"], d_t["tr_ids_off"]
        for i in range(len(ids_o) - 1):
            ids = ids_f[int(ids_o[i]):int(ids_o[i + 1])].astype(np.int64).tolist()[:512]
            if len(ids) >= 16:
                wt_seqs.append(ids)
                wt_toks += len(ids)
                if wt_toks >= half_tok:
                    break

    code_seqs, code_toks = [], 0
    code_p = EXP268_DIR / "data" / "scaleup_train_48000.jsonl"
    with open(code_p) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            txt = row.get("text") or row.get("code") or ""
            ids = tok.encode(txt, add_special_tokens=False)[:512]
            if len(ids) >= 32:
                code_seqs.append(ids)
                code_toks += len(ids)
                if code_toks >= half_tok:
                    break

    all_seqs = wt_seqs + code_seqs
    tot_tok = wt_toks + code_toks
    assert tot_tok >= 100000, f"General covariance tokens {tot_tok} < 100,000!"
    print(f"[E1:COV] Loaded {len(all_seqs)} general sequences ({wt_toks} wikitext-train + {code_toks} code-train = {tot_tok} tokens)", flush=True)
    return all_seqs, {"wikitext_train_tokens": wt_toks, "code_train_tokens": code_toks, "total_tokens": tot_tok}


@torch.no_grad()
def compute_down_proj_covariance(model, seqs, layers, pad_id, dev, batch_size=16):
    """Compute exact FP64 second-moment matrix C_l = sum(k k^T) & token count for down_proj inputs."""
    model.eval()
    d_in = model.model.layers[layers[0]].mlp.down_proj.in_features
    cov = {li: np.zeros((d_in, d_in), dtype=np.float64) for li in layers}
    n_tok = {li: 0 for li in layers}
    cur_mask = [None]
    hooks = []

    for li in layers:
        def _make_pre(idx):
            def _pre(_m, inp):
                x = inp[0].float()  # (B, T, d_in)
                m = cur_mask[0].bool()
                xf = x[m]  # (M, d_in)
                if xf.shape[0] > 0:
                    c_gpu = (xf.T @ xf).double().cpu().numpy()
                    cov[idx] += c_gpu
                    n_tok[idx] += int(xf.shape[0])
            return _pre
        hooks.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(_make_pre(li)))

    try:
        for s in range(0, len(seqs), batch_size):
            batch = seqs[s : s + batch_size]
            ml = max(len(x) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            for bi, ids in enumerate(batch):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                attn[bi, : len(ids)] = 1
            cur_mask[0] = attn
            _ = model.model(input_ids=inp, attention_mask=attn, use_cache=False)
            del inp, attn
        torch.cuda.empty_cache()
    finally:
        for hk in hooks:
            hk.remove()
    return cov, n_tok


@torch.no_grad()
def extract_fit_K_and_H(model, d_t, fit_idx, layers, pad_id, dev, batch_size=32):
    """Extract `down_proj` inputs K (N, 3072) and block outputs H (N, 1024) at exact Exp 257 alignment positions."""
    model.eval()
    ids_f, ids_o = d_t["tr_ids_flat"], d_t["tr_ids_off"]
    pts_f, pts_o = d_t["tr_pts_flat"], d_t["tr_pts_off"]
    cap_k, cap_h = {}, {}
    hooks = []
    for li in layers:
        def _mk_pre(idx):
            def _pre(_m, inp):
                cap_k[idx] = inp[0].detach()
            return _pre
        def _mk_out(idx):
            def _hk(_m, _i, out):
                cap_h[idx] = (out[0] if isinstance(out, tuple) else out).detach()
            return _hk
        hooks.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(_mk_pre(li)))
        hooks.append(model.model.layers[li].register_forward_hook(_mk_out(li)))

    Ks = {li: [] for li in layers}
    Hs = {li: [] for li in layers}
    pass_ids = []
    try:
        for s in range(0, len(fit_idx), batch_size):
            sub = fit_idx[s : s + batch_size]
            b_ids = [ids_f[int(ids_o[i]):int(ids_o[i + 1])].astype(np.int64) for i in sub]
            b_pts = [pts_f[int(pts_o[i]):int(pts_o[i + 1])].astype(np.int64) for i in sub]
            ml = max(len(x) for x in b_ids)
            inp = torch.full((len(b_ids), ml), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros((len(b_ids), ml), dtype=torch.long, device=dev)
            for bi, ids in enumerate(b_ids):
                inp[bi, : len(ids)] = torch.from_numpy(ids).to(dev)
                attn[bi, : len(ids)] = 1
            _ = model.model(input_ids=inp, attention_mask=attn, use_cache=False)
            for li in layers:
                kv = cap_k[li].float().cpu().numpy()
                hv = cap_h[li].float().cpu().numpy()
                for bi, pts in enumerate(b_pts):
                    Ks[li].append(kv[bi, pts, :])
                    Hs[li].append(hv[bi, pts, :])
            for bi, (i_abs, pts) in enumerate(zip(sub, b_pts)):
                pass_ids.extend([int(i_abs)] * len(pts))
            del inp, attn
        torch.cuda.empty_cache()
    finally:
        for hk in hooks:
            hk.remove()
    return (
        {li: np.concatenate(Ks[li], axis=0).astype(np.float64) for li in layers},
        {li: np.concatenate(Hs[li], axis=0).astype(np.float64) for li in layers},
        np.array(pass_ids, dtype=np.int64),
    )


def solve_closed_form_dw(K_rows, dH_rows, C_raw, n_cov_tok, pass_ids, frame, lam_override=None):
    """Closed-form ROME/MEMIT solve:
       dW = dH K^T (K K^T + lam * C_scaled)^-1
    where K_rows is (N, d_in), dH_rows is (N, d_out), C_scaled = (C_raw / n_cov_tok) * N.
    Selects `lam` from LAM_GRID using 2-fold passage-grouped fit-set OOF r2 ONLY (zero eval contact)."""
    N, d_in = K_rows.shape
    C_mean = C_raw / float(max(1, n_cov_tok))
    V_q = frame["V_q"].detach().cpu().numpy().astype(np.float64)  # (1024, 256)

    # 2-fold passage-grouped CV strictly inside the 1,200 fit passages
    uniq_p = sorted(set(pass_ids.tolist()))
    p_fold = {p: (i % 2) for i, p in enumerate(uniq_p)}
    folds = np.array([p_fold[p] for p in pass_ids], dtype=np.int32)

    lam_audit = {}
    if lam_override is None:
        best_lam, best_r2 = LAM_GRID[0], -1e9
        for lam in LAM_GRID:
            pred_oof = np.zeros_like(dH_rows)
            for tf in (0, 1):
                tr, te = folds != tf, folds == tf
                Kt, dHt = K_rows[tr], dH_rows[tr]
                n_tr = Kt.shape[0]
                A = Kt.T @ Kt + (lam * n_tr) * C_mean + 1e-6 * np.eye(d_in, dtype=np.float64)
                B = Kt.T @ dHt  # (d_in, d_out)
                W_t = np.linalg.solve(A, B)  # (d_in, d_out) = dW^T
                pred_oof[te] = K_rows[te] @ W_t
            # Measure OOF r2 in the exact 256D alignment subspace V_q
            z_pred = pred_oof @ V_q
            z_true = dH_rows @ V_q
            r2_oof = 1.0 - float(np.sum((z_true - z_pred) ** 2)) / max(1e-12, float(np.sum((z_true - z_true.mean(0, keepdims=True)) ** 2)))
            # Also in-sample r2 on full 1,200 passages
            A_f = K_rows.T @ K_rows + (lam * N) * C_mean + 1e-6 * np.eye(d_in, dtype=np.float64)
            W_f = np.linalg.solve(A_f, K_rows.T @ dH_rows)
            z_in = (K_rows @ W_f) @ V_q
            r2_in = 1.0 - float(np.sum((z_true - z_in) ** 2)) / max(1e-12, float(np.sum((z_true - z_true.mean(0, keepdims=True)) ** 2)))
            lam_audit[str(lam)] = {
                "fit_oof_r2": round(r2_oof, 5),
                "fit_insample_r2": round(r2_in, 5),
                "dw_fro": round(float(np.linalg.norm(W_f, "fro")), 5),
            }
            if r2_oof > best_r2:
                best_r2 = r2_oof
                best_lam = lam
        chosen_lam = best_lam
    else:
        chosen_lam = float(lam_override)

    # Final closed-form solve on all 1,200 fit passages using chosen_lam
    A_full = K_rows.T @ K_rows + (chosen_lam * N) * C_mean + 1e-6 * np.eye(d_in, dtype=np.float64)
    W_T = np.linalg.solve(A_full, K_rows.T @ dH_rows)  # (d_in, d_out)
    dW = W_T.T.astype(np.float32)  # (d_out=1024, d_in=3072)
    return dW, chosen_lam, lam_audit


@torch.no_grad()
def eval_exec_dev200_batched_fp32(model, tok, dev_tasks, max_new_tokens=512, batch_size=24):
    """Fast batched exact-FP32 greedy generation + parallel bwrap grading on `fresh_exec_dev_200.jsonl`."""
    dev = next(model.parameters()).device
    prompts = []
    for t in dev_tasks:
        prompt = (
            "Write a clean, self-contained Python function solving the problem below. "
            "Output ONLY the Python code in a ```python``` block.\n\n"
            f"Problem: {t['prompt']}\n\nFunction name: `{t['entry_point']}`\n"
        )
        prompts.append(tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False))
    gens = ev._generate_batched_fp32(model, tok, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size)

    def _grade(pair):
        t, raw = pair
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
        code = blocks[0].strip() if blocks else ev.extract_python_code(raw)
        ok = bool(bev.verify_canonical_passes_bwrap(code, t["test"]))
        return {"task_id": t["task_id"], "ok": ok, "code": code, "raw": raw}

    with ThreadPoolExecutor(max_workers=12) as ex:
        per_task = list(ex.map(_grade, zip(dev_tasks, gens)))
    bools = [int(r["ok"]) for r in per_task]
    return {"hits": int(sum(bools)), "total": len(bools), "pass1": round(float(np.mean(bools)), 5), "bools": bools, "per_task": per_task}


@torch.no_grad()
def eval_kl_against_cached_base(model, base_lp_cpu, seqs, pad_id, dev, batch_size=4):
    """Exact FP32 mean token KL(p_base || p_model) against cached base log-probs."""
    model.eval()
    per_item_kl, per_item_tok = [], []
    idx = 0
    for s in range(0, len(seqs), batch_size):
        batch = seqs[s : s + batch_size]
        ml = max(len(x) for x in batch)
        inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
        for bi, ids in enumerate(batch):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            attn[bi, : len(ids)] = 1
        lg = model(input_ids=inp, attention_mask=attn, use_cache=False).logits.float()
        for bi, ids in enumerate(batch):
            L = len(ids) - 1
            lp_b = base_lp_cpu[idx].to(dev)
            lp_c = F.log_softmax(lg[bi, :L], dim=-1)
            tok_kl = (lp_b.exp() * (lp_b - lp_c)).sum(dim=-1)
            per_item_kl.append(float(tok_kl.sum().item()))
            per_item_tok.append(int(L))
            idx += 1
        del lg, inp, attn
    torch.cuda.empty_cache()
    return {
        "mean_tok_kl": round(float(sum(per_item_kl) / max(1, sum(per_item_tok))), 8),
        "per_item_kl_sum": [round(float(x), 8) for x in per_item_kl],
        "per_item_tokens": [int(x) for x in per_item_tok],
    }


def eval_e1_bundle(model, tok, d_t, d_c, paths, dev_tasks, kl_seqs, base_lp_cpu, dev):
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    bl = ev.eval_blind_alignment(model, tok, d_t)
    hg = ev.eval_held_gut_nll(model, tok, paths["plato_dir"])
    wt = ev.eval_wikitext2_nll(model, tok, paths["data_dir"])
    dc = diag257.eval_dev_code_nll_fp32(model, tok, d_c)
    kl = eval_kl_against_cached_base(model, base_lp_cpu, kl_seqs, pad_id, dev, batch_size=4)
    d2 = eval_exec_dev200_batched_fp32(model, tok, dev_tasks, max_new_tokens=512, batch_size=24)
    return {
        "blind_30_r2_frob": bl["blind_30_r2_frob"],
        "blind_50_r2_frob": bl["blind_50_r2_frob"],
        "blind_phi4_30_r2": bl["detail"]["phi4_30"]["r2_frob"],
        "blind_olmo3_30_r2": bl["detail"]["olmo3_30"]["r2_frob"],
        "blind_phi4_50_r2": bl["detail"]["phi4_50"]["r2_frob"],
        "blind_olmo3_50_r2": bl["detail"]["olmo3_50"]["r2_frob"],
        "kl_from_base": kl["mean_tok_kl"],
        "held_gut_nll": hg["nll"],
        "held_gut_sums": [round(p["nll"] * p["n_tok"], 6) for p in hg["per_passage"]],
        "held_gut_toks": [int(p["n_tok"]) for p in hg["per_passage"]],
        "wikitext2_nll": wt["nll"],
        "wikitext2_sums": [round(a["nll"] * a["n_tok"], 6) for a in wt["per_article"]],
        "wikitext2_toks": [int(a["n_tok"]) for a in wt["per_article"]],
        "dev_code_nll": dc["nll"],
        "dev_code_sums": dc["per_fn_nll_sum"],
        "dev_code_toks": dc["per_fn_tokens"],
        "dev200_hits": d2["hits"],
        "dev200_pass1": d2["pass1"],
        "dev200_bools": d2["bools"],
    }


def has_rep_loop(raw: str, ids: list) -> bool:
    if len(ids) >= 48:
        for w in (8, 16, 24, 32):
            tail = ids[-w * 3 :]
            if len(tail) == w * 3 and tail[:w] == tail[w : 2 * w] == tail[2 * w :]:
                return True
        ng = Counter(tuple(ids[i : i + 12]) for i in range(len(ids) - 11))
        if ng and ng.most_common(1)[0][1] >= 4:
            return True
    lines = [ln.strip() for ln in raw.splitlines() if len(ln.strip()) >= 12]
    if lines and Counter(lines).most_common(1)[0][1] >= 4:
        return True
    return False


def classify_code_failure(r: dict, tok, max_new_tokens: int) -> tuple:
    raw, code, err = r["raw"], r["code"], r["err"]
    ids = tok.encode(raw, add_special_tokens=False)
    hit_lim = len(ids) >= (max_new_tokens - 4)
    rep = has_rep_loop(raw, ids)
    if rep:
        return "repetition_loop", f"rep_loop (toks={len(ids)}, err={err})"
    if hit_lim:
        return "token_limit_hit", f"hit_max_tokens={len(ids)} (err={err})"
    syn_bad = False
    if not code.strip():
        syn_bad = True
    else:
        try:
            ast.parse(code)
        except SyntaxError:
            syn_bad = True
    if syn_bad or "SyntaxError" in err or "IndentationError" in err:
        return "syntax_or_format_error", f"syntax/format (err={err})"
    return "runs_but_wrong", err or "wrong_output"


def run_e2_failure_census(model, tok, paths):
    """E2: Classify EVERY failure of Base Qwen3-0.6B on HumanEval (164), MBPP test (257),
    dev MBPP (170), and Proc 41-80 (200) into the 4 mutually exclusive classes + 5 examples each."""
    print("\n================ E2: FAILURE CENSUS ON BASE QWEN3-0.6B ================", flush=True)
    he = ev.eval_humaneval(model, tok, paths["data_dir"])
    mt = ev.eval_mbpp_test(model, tok, paths["data_dir"])

    # dev MBPP (170: task_id < 11 or task_id > 510)
    mbpp_all = json.loads((paths["data_dir"] / "sanitized-mbpp.json").read_text())
    dev_tasks = [x for x in mbpp_all if int(x["task_id"]) < 11 or int(x["task_id"]) > 510]
    sys_msg = (
        "You are an expert Python programmer. Solve the task using the exact requested function signature. "
        "Output only the complete Python implementation inside a single ```python``` block."
    )
    dev_prompts = []
    for t in dev_tasks:
        sigs = ev.extract_mbpp_signatures(t["code"])
        imp = ("\nRequired imports:\n" + "\n".join(t["test_imports"])) if t.get("test_imports") else ""
        u_msg = f"{t['prompt'].strip()}\n\nUse this exact signature:\n```python\n{sigs}\n```{imp}"
        dev_prompts.append(tok.apply_chat_template([{"role": "system", "content": sys_msg}, {"role": "user", "content": u_msg}], tokenize=False, add_generation_prompt=True, enable_thinking=False))
    dev_gens = ev._generate_batched_fp32(model, tok, dev_prompts, max_new_tokens=320, batch_size=24)
    with ThreadPoolExecutor(max_workers=12) as ex:
        dev_per = list(ex.map(lambda pair: ev.grade_mbpp_one(pair[0], pair[1]), zip(dev_tasks, dev_gens)))

    # Proc 41-80 (200 items: items 40..79 per kind in proc_held.jsonl)
    proc_all = [json.loads(l) for l in open(paths["probes_dir"] / "proc_held.jsonl") if l.strip()]
    by_k = {}
    for r in proc_all:
        by_k.setdefault(r["kind"], []).append(r)
    proc_rows = [r for k in sorted(by_k.keys()) for r in by_k[k][40:80]]
    proc_prompts = []
    proc_choices_list = []
    rng_p = random.Random(257)
    for r in proc_rows:
        opts = [r["answer"]] + list(r["wrong"])
        rng_p.shuffle(opts)
        letters = ["A", "B", "C", "D"][: len(opts)]
        gold_letter = letters[opts.index(r["answer"])]
        opt_str = "\n".join(f"{L}. {o.strip()}" for L, o in zip(letters, opts))
        u_msg = (
            f"{r['passage'].strip()}\n\nQuestion: {r['question'].strip()}\n\n{opt_str}\n\n"
            "Answer with ONLY the single letter (A, B, C, or D) of the correct option."
        )
        proc_prompts.append(tok.apply_chat_template([{"role": "user", "content": u_msg}], tokenize=False, add_generation_prompt=True, enable_thinking=False))
        proc_choices_list.append((gold_letter, r["answer"].strip(), letters, opts))
    proc_gens = ev._generate_batched_fp32(model, tok, proc_prompts, max_new_tokens=256, batch_size=32)

    classes = ("repetition_loop", "token_limit_hit", "syntax_or_format_error", "runs_but_wrong")
    examples = {c: [] for c in classes}
    by_bench = {}
    pooled_counts = Counter()
    pooled_total_fail = 0
    pooled_coding_counts = Counter()
    pooled_coding_fail = 0

    for bname, rows in (("humaneval_164", he["per_task_full"]), ("mbpp_test_257", mt["per_task_full"]), ("dev_mbpp_170", dev_per)):
        cnt = Counter()
        sub = Counter()
        n_pass = sum(1 for r in rows if r["ok"])
        fails = [r for r in rows if not r["ok"]]
        for r in fails:
            c, detail = classify_code_failure(r, tok, max_new_tokens=320)
            cnt[c] += 1
            pooled_counts[c] += 1
            pooled_coding_counts[c] += 1
            if c == "runs_but_wrong":
                sub[detail.split(":")[0][:32]] += 1
            if len(examples[c]) < 5:
                examples[c].append({
                    "benchmark": bname, "task_id": str(r["task_id"]),
                    "detail": detail, "raw_preview": r["raw"][:400],
                })
        pooled_total_fail += len(fails)
        pooled_coding_fail += len(fails)
        by_bench[bname] = {
            "total": len(rows), "pass": n_pass, "fail": len(fails),
            "pass_rate": round(n_pass / max(1, len(rows)), 5),
            "failure_counts": {c: int(cnt[c]) for c in classes},
            "failure_shares": {c: round(cnt[c] / max(1, len(fails)), 4) for c in classes},
            "runs_but_wrong_top_errors": dict(sub.most_common(8)),
        }
        print(f"[E2:{bname}] pass={n_pass}/{len(rows)} fail={len(fails)} -> {by_bench[bname]['failure_counts']}", flush=True)

    # Classify Proc 41-80 free-generation failures
    p_cnt = Counter()
    p_pass = 0
    p_fails = 0
    for idx, (raw, (gold_L, gold_txt, letters, opts)) in enumerate(zip(proc_gens, proc_choices_list)):
        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        ids = tok.encode(raw, add_special_tokens=False)
        m = re.search(r"\b([A-D])\b", cleaned)
        pred_L = m.group(1) if m else None
        if pred_L == gold_L:
            p_pass += 1
            continue
        p_fails += 1
        if has_rep_loop(raw, ids):
            c, detail = "repetition_loop", f"rep_loop (toks={len(ids)})"
        elif len(ids) >= 252:
            c, detail = "token_limit_hit", f"hit_max_tokens={len(ids)}"
        elif pred_L is None:
            c, detail = "syntax_or_format_error", f"no_valid_option_letter (gold={gold_L})"
        else:
            c, detail = "runs_but_wrong", f"wrong_option pred={pred_L} gold={gold_L}"
        p_cnt[c] += 1
        pooled_counts[c] += 1
        pooled_total_fail += 1
        if len(examples[c]) < 5:
            examples[c].append({
                "benchmark": "proc_41_80_200_gen", "task_id": f"proc_{idx}",
                "detail": detail, "raw_preview": raw[:400],
            })
    by_bench["proc_41_80_200_gen"] = {
        "total": len(proc_rows), "pass": p_pass, "fail": p_fails,
        "pass_rate": round(p_pass / max(1, len(proc_rows)), 5),
        "failure_counts": {c: int(p_cnt[c]) for c in classes},
        "failure_shares": {c: round(p_cnt[c] / max(1, p_fails), 4) for c in classes},
    }
    print(f"[E2:proc_41_80_200_gen] pass={p_pass}/{len(proc_rows)} fail={p_fails} -> {by_bench['proc_41_80_200_gen']['failure_counts']}", flush=True)

    return {
        "by_benchmark": by_bench,
        "pooled_coding_591": {
            "total_failures": pooled_coding_fail,
            "counts": {c: int(pooled_coding_counts[c]) for c in classes},
            "shares": {c: round(pooled_coding_counts[c] / max(1, pooled_coding_fail), 4) for c in classes},
        },
        "pooled_all_4_benchmarks": {
            "total_failures": pooled_total_fail,
            "counts": {c: int(pooled_counts[c]) for c in classes},
            "shares": {c: round(pooled_counts[c] / max(1, pooled_total_fail), 4) for c in classes},
        },
        "five_examples_per_class": examples,
    }


def run_e3_projection_screen(model, tok, paths, d_c, dev_tasks, base_res, e2_report, dev):
    """E3: MIT-style rank-1 projection `W <- (I - v v^T) W` on `down_proj` of the 2 blocks
    with largest fail-minus-pass separation on practice items ONLY, screened on `fresh_exec_dev_200`."""
    print("\n================ E3: RANK-1 PROJECTION EDIT SCREEN (PRACTICE ITEMS -> DEV_200) ================", flush=True)
    shares_all = e2_report["pooled_all_4_benchmarks"]["shares"]
    shares_code = e2_report["pooled_coding_591"]["shares"]
    blocking_gt_30 = {c: shares_all[c] for c in ("repetition_loop", "token_limit_hit", "syntax_or_format_error") if shares_all[c] >= 0.30}
    any_gt_30 = {c: shares_all[c] for c, s in shares_all.items() if s >= 0.30}
    print(f"[E3] Blocking classes >= 30%: {blocking_gt_30} | Any class >= 30%: {any_gt_30}", flush=True)

    if not any_gt_30:
        return {"triggered": False, "reason": "No failure class exceeded 30%."}

    # Load practice items strictly from `rl_train_tasks_500.jsonl` (ZERO overlap with dev_200 or vault_1000!)
    prac_path = EXP268_DIR / "data" / "rl_train_tasks_500.jsonl"
    prac_tasks = [json.loads(l) for l in open(prac_path) if l.strip()][:300]
    prac_prompts = []
    for t in prac_tasks:
        sigs = t.get("sigs") or f"Function name: `{t.get('entry_point', 'solution')}`"
        prompt = (
            "Write a clean, self-contained Python function solving the problem below. "
            "Output ONLY the Python code in a ```python``` block.\n\n"
            f"Problem: {t['prompt']}\n\nUse this exact signature:\n```python\n{sigs}\n```\n"
        )
        prac_prompts.append(tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False))

    prac_gens = ev._generate_batched_fp32(model, tok, prac_prompts, max_new_tokens=320, batch_size=24)

    def _grade_prac(pair):
        import secrets as _sec
        t, raw = pair
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
        code = blocks[0].strip() if blocks else ev.extract_python_code(raw)
        test_str = t.get("test_script") or t.get("test") or "\n".join(t.get("test_list", []))
        if "from solution import" in test_str or "import solution" in test_str:
            return bool(bev.verify_canonical_passes_bwrap(code, test_str))
        sentinel = f"__PRAC_OK_{_sec.token_hex(8)}__"
        script = f"{code}\n\n{test_str}\nprint({sentinel!r})\n"
        rc, out_s, _ = ev.run_in_sandbox(script, timeout_s=4.0)
        return bool(rc == 0 and sentinel in out_s.splitlines())

    with ThreadPoolExecutor(max_workers=12) as ex:
        prac_ok = list(ex.map(_grade_prac, zip(prac_tasks, prac_gens)))
    n_pass = sum(prac_ok)
    n_fail = len(prac_ok) - n_pass
    print(f"[E3] Practice items ({len(prac_ok)}): pass={n_pass}, fail={n_fail}", flush=True)

    # Extract residual stream at end of each block L0..L27 at final prompt token for practice items
    n_layers = len(model.model.layers)
    cap = {}
    hooks = []
    for li in range(n_layers):
        def _mk(idx):
            def _hk(_m, _i, out):
                cap[idx] = (out[0] if isinstance(out, tuple) else out).detach()
            return _hk
        hooks.append(model.model.layers[li].register_forward_hook(_mk(li)))

    H_by_l = {li: [] for li in range(n_layers)}
    try:
        with torch.no_grad():
            for pr in prac_prompts:
                inp = tok(pr, return_tensors="pt").to(dev)
                _ = model.model(**inp, use_cache=False)
                for li in range(n_layers):
                    H_by_l[li].append(cap[li][0, -1, :].float().cpu().numpy())
    finally:
        for hk in hooks:
            hk.remove()

    ok_arr = np.array(prac_ok, dtype=bool)
    sep_by_l = {}
    v_by_l = {}
    for li in range(n_layers):
        H = np.stack(H_by_l[li], axis=0).astype(np.float64)
        hf, hp = H[~ok_arr], H[ok_arr]
        diff = hf.mean(axis=0) - hp.mean(axis=0)
        norm_d = float(np.linalg.norm(diff))
        # Normalized separation: ||mu_f - mu_p|| / pooled_rms
        pooled_rms = float(np.sqrt(0.5 * (np.mean(np.sum((hf - hf.mean(0)) ** 2, axis=1)) + np.mean(np.sum((hp - hp.mean(0)) ** 2, axis=1))))) + 1e-12
        sep = norm_d / pooled_rms
        sep_by_l[li] = {"norm_diff": round(norm_d, 5), "normalized_sep": round(sep, 5)}
        v_by_l[li] = (diff / max(1e-12, norm_d)).astype(np.float32)

    top2 = sorted(range(n_layers), key=lambda li: sep_by_l[li]["normalized_sep"], reverse=True)[:2]
    print(f"[E3] Top-2 separation blocks: {top2} ({[(l, sep_by_l[l]['normalized_sep']) for l in top2]})", flush=True)

    def eval_proj(vecs_dict, label):
        saved = {}
        with torch.no_grad():
            for li, v_np in vecs_dict.items():
                mod = model.model.layers[li].mlp.down_proj
                saved[li] = mod.weight.data.clone()
                v = torch.from_numpy(v_np).to(dev, dtype=torch.float32)  # (1024,)
                W = mod.weight.data.float()  # (1024, 3072)
                # W <- (I - v v^T) W = W - v (v^T W)
                W_new = W - torch.outer(v, v @ W)
                mod.weight.data.copy_(W_new.to(mod.weight.dtype))
        try:
            d2 = eval_exec_dev200_batched_fp32(model, tok, dev_tasks, max_new_tokens=512, batch_size=24)
            wt = ev.eval_wikitext2_nll(model, tok, paths["data_dir"])
            dc = diag257.eval_dev_code_nll_fp32(model, tok, d_c)
        finally:
            with torch.no_grad():
                for li, w_orig in saved.items():
                    model.model.layers[li].mlp.down_proj.weight.data.copy_(w_orig)
            del saved; torch.cuda.empty_cache()
        print(f"[E3:{label}] dev200={d2['hits']}/200 ({100*d2['pass1']:.1f}%) WT2={wt['nll']:.5f} CODE={dc['nll']:.5f}", flush=True)
        return {"dev200_hits": d2["hits"], "dev200_pass1": d2["pass1"], "dev200_bools": d2["bools"], "wikitext2_nll": wt["nll"], "dev_code_nll": dc["nll"]}

    true_e3 = eval_proj({li: v_by_l[li] for li in top2}, "true_fail_minus_pass")
    rand_e3 = []
    for sd in SEEDS:
        rng_u = np.random.default_rng(sd + 31337)
        u_dict = {}
        for li in top2:
            u = rng_u.standard_normal(v_by_l[li].shape).astype(np.float32)
            u /= max(1e-12, float(np.linalg.norm(u)))
            u_dict[li] = u
        rand_e3.append({"seed": sd, **eval_proj(u_dict, f"rand_unit_s{sd}")})

    vs_base = item_boot_binary(true_e3["dev200_bools"], base_res["dev200_bools"])
    vs_rand = item_boot_binary(true_e3["dev200_bools"], [r["dev200_bools"] for r in rand_e3])
    clears = bool(vs_base["excludes_zero"] and vs_base["diff_tasks"] > 0 and vs_rand["excludes_zero"] and vs_rand["diff_tasks"] > 0)
    return {
        "triggered": True,
        "blocking_defect_gt_30pct": blocking_gt_30,
        "dominant_class_note": "No mechanical/blocking class >= 30% on coding; executed on dominant `runs_but_wrong` failure class for completeness." if not blocking_gt_30 else "Blocking defect >= 30% detected.",
        "practice_items_n": len(prac_ok),
        "practice_pass": int(n_pass),
        "practice_fail": int(n_fail),
        "per_block_separation": {f"L{l}": sep_by_l[l] for l in range(n_layers)},
        "edited_blocks": top2,
        "true_edit": {k: v for k, v in true_e3.items() if k != "dev200_bools"},
        "rand_unit_5seed_dev200_hits": [r["dev200_hits"] for r in rand_e3],
        "rand_unit_5seed_mean_hits": round(float(np.mean([r["dev200_hits"] for r in rand_e3])), 2),
        "rand_unit_5seed_wt2_mean": round(float(np.mean([r["wikitext2_nll"] for r in rand_e3])), 6),
        "contrast_true_minus_base_dev200": vs_base,
        "contrast_true_minus_rand_dev200": vs_rand,
        "clears_dev200_screen": clears,
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = ev.default_paths()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(ev.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(ev.MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    d_t = dict(np.load(paths["targets_npz"], allow_pickle=True))
    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    dev_tasks = [json.loads(l) for l in open(EXP268_DIR / "data" / "fresh_exec_dev_200.jsonl") if l.strip()]
    assert len(dev_tasks) == 200

    # Fixed held-out batch for exact FP32 KL(base || edited)
    kl_picked, kl_seqs = diag257.build_fixed_kl_batch(d_t, max_per_dom=20)
    base_lp_cpu = []
    with torch.no_grad():
        for s in range(0, len(kl_seqs), 4):
            batch = kl_seqs[s : s + 4]
            ml = max(len(x) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            for bi, ids in enumerate(batch):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                attn[bi, : len(ids)] = 1
            lg = model(input_ids=inp, attention_mask=attn, use_cache=False).logits.float()
            for bi, ids in enumerate(batch):
                base_lp_cpu.append(F.log_softmax(lg[bi, : len(ids) - 1], dim=-1).cpu())
            del lg, inp, attn
        torch.cuda.empty_cache()

    # Base evaluation
    base_res = eval_e1_bundle(model, tok, d_t, d_c, paths, dev_tasks, kl_seqs, base_lp_cpu, dev)
    print(f"[BASE] r2_30={base_res['blind_30_r2_frob']:.5f} r2_50={base_res['blind_50_r2_frob']:.5f} "
          f"gut={base_res['held_gut_nll']:.5f} wt2={base_res['wikitext2_nll']:.5f} "
          f"code={base_res['dev_code_nll']:.5f} dev200={base_res['dev200_hits']}/200", flush=True)

    # ================= E1: CLOSED-FORM ROME/MEMIT JPL EDIT =================
    print("\n================ E1: CLOSED-FORM ROME/MEMIT JPL WEIGHT EDITS ================", flush=True)
    cov_seqs, cov_meta = load_general_cov_sequences(tok, target_tokens=120000)
    tr_domains = d_t["tr_domains"]
    fit_idx, fit_dom_counts = rec.select_stratified_indices(tr_domains, n_fit=1200, seed=2026)
    r30_true = d_t["r3_30_tr"]
    r50_true = d_t["r3_50_tr"]
    pts_o = d_t["tr_pts_off"]

    def get_fit_targets(arr_all):
        return np.concatenate([arr_all[int(pts_o[i]):int(pts_o[i + 1])] for i in fit_idx], axis=0).astype(np.float64)

    # Fit exact recipe_rigorous.py native frames (V_q, R_star, mu_x, mu_y) on Base for true targets
    true_frames = rec.fit_native_frames_indexed(
        model, d_t["tr_ids_flat"], d_t["tr_ids_off"], d_t["tr_pts_flat"], d_t["tr_pts_off"],
        {rec.LAYER_30: r30_true, rec.LAYER_50: r50_true}, fit_idx, pad_id, dev,
    )
    # Precompute base K, H, and general covariance C for blocks 8 and 14
    cov_base, ncov_base = compute_down_proj_covariance(model, cov_seqs, [rec.LAYER_30, rec.LAYER_50], pad_id, dev)
    K_base, H_base, pass_ids = extract_fit_K_and_H(model, d_t, fit_idx, [rec.LAYER_30, rec.LAYER_50], pad_id, dev)

    def make_dH(H_mat, Y_mat, fr):
        mu_x = fr["mu_x"].detach().cpu().numpy().astype(np.float64)
        V_q = fr["V_q"].detach().cpu().numpy().astype(np.float64)
        mu_y = fr["mu_y"].detach().cpu().numpy().astype(np.float64)
        R_star = fr["R_star"].detach().cpu().numpy().astype(np.float64)
        z_cur = (H_mat - mu_x) @ V_q
        z_star = (Y_mat - mu_y) @ R_star
        return (z_star - z_cur) @ V_q.T  # (N, 1024)

    # Precompute shuffled frames & targets for seeds 101..105 (exact recipe_rigorous.py shuffle!)
    shuf_data = {}
    for sd in SEEDS:
        r30_s, r50_s, _ = rec.within_domain_segment_shuffle(r30_true, r50_true, pts_o, tr_domains, seed=sd)
        fr_s = rec.fit_native_frames_indexed(
            model, d_t["tr_ids_flat"], d_t["tr_ids_off"], d_t["tr_pts_flat"], d_t["tr_pts_off"],
            {rec.LAYER_30: r30_s, rec.LAYER_50: r50_s}, fit_idx, pad_id, dev,
        )
        shuf_data[sd] = {"r30": r30_s, "r50": r50_s, "frames": fr_s}

    def apply_and_eval_dws(dw_dict, label):
        saved = {}
        fros = {}
        with torch.no_grad():
            for li, dw_np in dw_dict.items():
                mod = model.model.layers[li].mlp.down_proj
                saved[li] = mod.weight.data.clone()
                dw_t = torch.from_numpy(dw_np).to(dev, dtype=mod.weight.dtype)
                fros[f"L{li}"] = round(float(torch.linalg.matrix_norm(dw_t.float()).item()), 5)
                mod.weight.data.add_(dw_t)
        try:
            res = eval_e1_bundle(model, tok, d_t, d_c, paths, dev_tasks, kl_seqs, base_lp_cpu, dev)
        finally:
            with torch.no_grad():
                for li, w_o in saved.items():
                    model.model.layers[li].mlp.down_proj.weight.data.copy_(w_o)
            del saved; torch.cuda.empty_cache()
        res["dw_fro"] = fros
        print(f"[E1:{label}] fro={fros} | r2_30={res['blind_30_r2_frob']:.4f} r2_50={res['blind_50_r2_frob']:.4f} "
              f"KL={res['kl_from_base']:.5f} gut={res['held_gut_nll']:.4f} wt2={res['wikitext2_nll']:.4f} "
              f"code={res['dev_code_nll']:.4f} dev200={res['dev200_hits']}/200", flush=True)
        return res

    e1_configs = {}
    # Solve L8 and L14 individually first
    dH8_true = make_dH(H_base[8], get_fit_targets(r30_true), true_frames[8])
    dW8_true, lam8_star, lam8_audit = solve_closed_form_dw(K_base[8], dH8_true, cov_base[8], ncov_base[8], pass_ids, true_frames[8])
    dH14_true = make_dH(H_base[14], get_fit_targets(r50_true), true_frames[14])
    dW14_true, lam14_star, lam14_audit = solve_closed_form_dw(K_base[14], dH14_true, cov_base[14], ncov_base[14], pass_ids, true_frames[14])
    print(f"[E1:LAM] L8 lam*={lam8_star} audit={lam8_audit}", flush=True)
    print(f"[E1:LAM] L14 lam*={lam14_star} audit={lam14_audit}", flush=True)

    # Sequential `both_8_14`: apply dW8_true first, recompute K_14/H_14/C_14 post-L8, then solve dW14_seq
    w8_orig = model.model.layers[8].mlp.down_proj.weight.data.clone()
    with torch.no_grad():
        model.model.layers[8].mlp.down_proj.weight.data.add_(torch.from_numpy(dW8_true).to(dev, dtype=w8_orig.dtype))
    cov14_post8, ncov14_post8 = compute_down_proj_covariance(model, cov_seqs, [14], pad_id, dev)
    K14_post8, H14_post8, _ = extract_fit_K_and_H(model, d_t, fit_idx, [14], pad_id, dev)
    with torch.no_grad():
        model.model.layers[8].mlp.down_proj.weight.data.copy_(w8_orig)
    dH14_seq_true = make_dH(H14_post8[14], get_fit_targets(r50_true), true_frames[14])
    dW14_seq_true, lam14_seq_star, lam14_seq_audit = solve_closed_form_dw(K14_post8[14], dH14_seq_true, cov14_post8[14], ncov14_post8[14], pass_ids, true_frames[14])
    print(f"[E1:LAM] BOTH(L14|L8) lam*={lam14_seq_star} audit={lam14_seq_audit}", flush=True)

    for cfg_name, target_layers, true_dws, lam_map, lam_aud in (
        ("block_8", [8], {8: dW8_true}, {8: lam8_star}, {"L8": lam8_audit}),
        ("block_14", [14], {14: dW14_true}, {14: lam14_star}, {"L14": lam14_audit}),
        ("both_8_14", [8, 14], {8: dW8_true, 14: dW14_seq_true}, {8: lam8_star, 14: lam14_seq_star}, {"L8": lam8_audit, "L14_post_L8": lam14_seq_audit}),
    ):
        t_res = apply_and_eval_dws(true_dws, f"{cfg_name}:true")
        shuf_runs, rand_runs = [], []
        for sd in SEEDS:
            sd_obj = shuf_data[sd]
            sh_dws = {}
            if 8 in target_layers:
                dh8_s = make_dH(H_base[8], get_fit_targets(sd_obj["r30"]), sd_obj["frames"][8])
                sh_dws[8], _, _ = solve_closed_form_dw(K_base[8], dh8_s, cov_base[8], ncov_base[8], pass_ids, sd_obj["frames"][8], lam_override=lam_map[8])
            if 14 in target_layers:
                if 8 in target_layers:
                    # Sequential post-L8 for shuffled too
                    with torch.no_grad():
                        model.model.layers[8].mlp.down_proj.weight.data.add_(torch.from_numpy(sh_dws[8]).to(dev, dtype=w8_orig.dtype))
                    K14_s, H14_s, _ = extract_fit_K_and_H(model, d_t, fit_idx, [14], pad_id, dev)
                    with torch.no_grad():
                        model.model.layers[8].mlp.down_proj.weight.data.copy_(w8_orig)
                    dh14_s = make_dH(H14_s[14], get_fit_targets(sd_obj["r50"]), sd_obj["frames"][14])
                    sh_dws[14], _, _ = solve_closed_form_dw(K14_s[14], dh14_s, cov_base[14], ncov_base[14], pass_ids, sd_obj["frames"][14], lam_override=lam_map[14])
                else:
                    dh14_s = make_dH(H_base[14], get_fit_targets(sd_obj["r50"]), sd_obj["frames"][14])
                    sh_dws[14], _, _ = solve_closed_form_dw(K_base[14], dh14_s, cov_base[14], ncov_base[14], pass_ids, sd_obj["frames"][14], lam_override=lam_map[14])
            shuf_runs.append({"seed": sd, **apply_and_eval_dws(sh_dws, f"{cfg_name}:shuf_s{sd}")})

            # Exact Frobenius-norm-matched random dW control
            rng_r = np.random.default_rng(sd + 55555 + (100 if cfg_name == "both_8_14" else target_layers[0]))
            rd_dws = {}
            for li in target_layers:
                tgt_norm = float(np.linalg.norm(true_dws[li], "fro"))
                R = rng_r.standard_normal(true_dws[li].shape).astype(np.float32)
                R *= tgt_norm / max(1e-12, float(np.linalg.norm(R, "fro")))
                rd_dws[li] = R
            rand_runs.append({"seed": sd, **apply_and_eval_dws(rd_dws, f"{cfg_name}:rand_s{sd}")})

        # Item-level paired bootstrap: true vs shuffled (and vs random_dw_matched & base)
        def summarize_arm(runs_list):
            out_s = {}
            for k in ("blind_30_r2_frob", "blind_50_r2_frob", "kl_from_base", "held_gut_nll", "wikitext2_nll", "dev_code_nll", "dev200_hits", "dev200_pass1"):
                out_s[k] = diag257.sample_stats([r[k] for r in runs_list])
            return out_s

        def strip_heavy(r):
            return {k: v for k, v in r.items() if not k.endswith(("_sums", "_toks", "_bools"))}

        contrasts = {}
        for cname, ref_runs in (("true_minus_shuf", shuf_runs), ("true_minus_rand", rand_runs)):
            contrasts[cname] = {
                "held_gut_nll": diag257.item_bootstrap_nll([t_res["held_gut_sums"]], [r["held_gut_sums"] for r in ref_runs], base_res["held_gut_toks"]),
                "wikitext2_nll": diag257.item_bootstrap_nll([t_res["wikitext2_sums"]], [r["wikitext2_sums"] for r in ref_runs], base_res["wikitext2_toks"]),
                "dev_code_nll": diag257.item_bootstrap_nll([t_res["dev_code_sums"]], [r["dev_code_sums"] for r in ref_runs], base_res["dev_code_toks"]),
                "dev200_pass1": item_boot_binary(t_res["dev200_bools"], [r["dev200_bools"] for r in ref_runs]),
            }
        contrasts["true_minus_base"] = {
            "held_gut_nll": diag257.item_bootstrap_nll(t_res["held_gut_sums"], base_res["held_gut_sums"], base_res["held_gut_toks"]),
            "wikitext2_nll": diag257.item_bootstrap_nll(t_res["wikitext2_sums"], base_res["wikitext2_sums"], base_res["wikitext2_toks"]),
            "dev_code_nll": diag257.item_bootstrap_nll(t_res["dev_code_sums"], base_res["dev_code_sums"], base_res["dev_code_toks"]),
            "dev200_pass1": item_boot_binary(t_res["dev200_bools"], base_res["dev200_bools"]),
        }

        e1_configs[cfg_name] = {
            "chosen_lam": {f"L{k}": v for k, v in lam_map.items()},
            "lam_fit_cv_audit": lam_aud,
            "true": strip_heavy(t_res),
            "shuffle_within_domain_5seed": summarize_arm(shuf_runs),
            "random_dw_matched_5seed": summarize_arm(rand_runs),
            "item_bootstrap_contrasts": contrasts,
        }

    # ================= E2: FAILURE CENSUS ON BASE QWEN3-0.6B =================
    e2_report = run_e2_failure_census(model, tok, paths)

    # ================= E3: CONDITIONAL PROJECTION EDIT SCREEN =================
    e3_report = run_e3_projection_screen(model, tok, paths, d_c, dev_tasks, base_res, e2_report, dev)

    final_report = {
        "status": "exploratory_logged_in_deviations_dev200_screen_only",
        "vault_1000_untouched": True,
        "evaluator_sha256": ev.evaluator_sha256(),
        "covariance_meta": cov_meta,
        "fit_domain_counts": fit_dom_counts,
        "base": {k: v for k, v in base_res.items() if not k.endswith(("_sums", "_toks", "_bools"))},
        "E1_closed_form_jpl_edits": e1_configs,
        "E2_base_failure_census": e2_report,
        "E3_conditional_projection_edit": e3_report,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT_DIR / "exploratory_weight_edits_e1_e2_e3_report.json"
    out_p.write_text(json.dumps(final_report, indent=2))
    print(f"\n[E1/E2/E3] ALL DONE in {time.time()-t0:.1f}s! Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
