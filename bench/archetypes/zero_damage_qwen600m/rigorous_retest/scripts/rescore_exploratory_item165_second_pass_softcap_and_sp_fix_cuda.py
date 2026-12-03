#!/usr/bin/env python3
"""
Exploratory Item 165 Stage A — Second Pass (Gemma-31B Read Teacher) Companion Re-Scorer:
EXACT Gemma-4 `final_logit_softcapping = 30.0` + Canonical Surface-String Piece Matching (Row 7 & Entry 30b).

STATUS: EXPLORATORY_UNREGISTERED (Companion fix to pre-committed `27f64905`; leaves `27f64905` report untouched;
ZERO model re-extraction — reads saved `states_second_*.npy` & `head_second_gemma4_31b_base.npz` directly from
`--work-dir`, plus `lm_head.weight` directly from local HF safetensors cache for Llama/Mistral/Qwen3;
ZERO passage text stored in git or JSON; `stageB_auto_opened: false`).

TWO BUGS FIXED FROM `27f64905` (diagnosed cleanly during execution):
  1. Gemma-4 `final_logit_softcapping = 30.0`: `google/gemma-4-31B` applies `30.0 * tanh(logits / 30.0)` before
     softmax (`Gemma4ForConditionalGeneration.forward`); raw pre-softcap logits hit median max `45.07` (max `83.99`),
     making raw uncapped softmax wildly overconfident (mean top-1 prob `0.9255`, H=`0.225` vs softcap `0.6539`, H=`1.428`)
     and inflating Gemma Row 1 NLL from ~`1.8-2.2` to `4.60241`. Every Gemma readout row (`1, 1p, 2, 3a, 3b, 3d,
     3e_ridge, 4, 5`, and Gemma Row 7/30b probabilities) now applies exact `30.0 * tanh(lg / 30.0)`.
  2. SentencePiece leading-space decoding (`decode([tid])` stripping `▁` in Gemma-4 & Mistral-7B-v0.3):
     Replaced with universal canonical anchor-decode (`decode(encode('a') + [tid])[1:]`, excluding `<0x..>` byte-fallback
     tokens), matching `28,138` exact canonical surface pieces across all 4 tokenizers (including `' the'`, `'the'`,
     `','`, `'.'`, `'ing'`, `' and'`, `'and'`) instead of only `6.9%` non-space tokens. Asserts every individual
     teacher's Row 7 NLL < 4.0 so no tokenizer-mapping bug can slip through silently.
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

from huggingface_hub import snapshot_download
import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_item165_shape_capture_v2_stageA_cuda as I165A
import run_exploratory_item165_stageA_companions_3cde_cuda as I165C
import run_exploratory_item165_stageA_second_pass_cuda as I165S2

TEACHERS = I165S2.TEACHERS
READ_KEY = I165S2.READ_KEY
GEMMA_SOFTCAP = 30.0
RIDGE_REL_GRID = I165S2.RIDGE_REL_GRID
K_GRID = (384, 1024, 2560)
FIT_VAL_SEED = I165S2.FIT_VAL_SEED
FIT_VAL_FRAC = I165S2.FIT_VAL_FRAC
BYTE_FALLBACK_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")


def _sha256_file(p: Path) -> str:
    return I165A._sha256_file(p)


def _det_seed(tag: str) -> int:
    return I165A._det_seed(tag)


def _resolve_local_hf_snapshot(hf_id: str) -> Path:
    """Resolve local HF snapshot directory directly from HF cache without hiding CUDA."""
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    hub_dir = Path(os.environ.get("HF_HUB_CACHE", str(hf_home / "hub")))
    repo_dir = hub_dir / f"models--{hf_id.replace('/', '--')}"
    snaps_dir = repo_dir / "snapshots"
    if snaps_dir.is_dir():
        ref_main = repo_dir / "refs" / "main"
        if ref_main.is_file():
            rev = ref_main.read_text(encoding="utf-8").strip()
            cand = snaps_dir / rev
            if cand.is_dir() and ((cand / "model.safetensors.index.json").exists() or (cand / "model.safetensors").exists()):
                return cand
        for cand in sorted(snaps_dir.iterdir()):
            if cand.is_dir() and ((cand / "model.safetensors.index.json").exists() or (cand / "model.safetensors").exists()):
                return cand
    return Path(snapshot_download(hf_id, local_files_only=True))


def _load_lm_head_from_cache(hf_id: str) -> np.ndarray:
    snap = _resolve_local_hf_snapshot(hf_id)
    idx_p = snap / "model.safetensors.index.json"
    if idx_p.exists():
        idx = json.loads(idx_p.read_text(encoding="utf-8"))
        wmap = idx["weight_map"]
        key = "lm_head.weight" if "lm_head.weight" in wmap else "model.embed_tokens.weight"
        sf_path = snap / wmap[key]
    else:
        sf_path = snap / "model.safetensors"
        key = "lm_head.weight"
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        t = f.get_tensor(key)
        return t.float().numpy()


def _passage_paired_stats(a_tok: np.ndarray, b_tok: np.ndarray, pass_ids: np.ndarray, mask: np.ndarray, tag: str) -> dict:
    """Compute token-level mean diff AND paired per-passage win counts & 10,000-rep bootstrap 95% CI on `mask`."""
    idx = np.flatnonzero(mask)
    n_tok = int(len(idx))
    if n_tok == 0:
        return {"n_tokens": 0, "n_passages": 0}
    at = a_tok[idx].astype(np.float64)
    bt = b_tok[idx].astype(np.float64)
    pids = pass_ids[idx]
    uniq_p = np.unique(pids)
    pa = np.empty(len(uniq_p), dtype=np.float64)
    pb = np.empty(len(uniq_p), dtype=np.float64)
    for j, pid in enumerate(uniq_p):
        m = (pids == pid)
        pa[j] = float(at[m].mean())
        pb[j] = float(bt[m].mean())
    diff = pa - pb
    rng = np.random.default_rng(_det_seed(f"165_reconcile|{tag}"))
    bidx = rng.integers(0, len(diff), size=(10000, len(diff)))
    bm = diff[bidx].mean(axis=1)
    lo, hi = float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))
    return {
        "n_tokens": n_tok,
        "token_share_of_held": round(n_tok / float(len(mask)), 5),
        "n_passages_with_tokens": int(len(uniq_p)),
        "a_token_nll": round(float(at.mean()), 5),
        "b_token_nll": round(float(bt.mean()), 5),
        "token_diff_a_minus_b": round(float(at.mean() - bt.mean()), 5),
        "a_wins_lower_loss": int((pa < pb).sum()),
        "b_wins_lower_loss": int((pb < pa).sum()),
        "ties": int((pa == pb).sum()),
        "a_win_share": round(float((pa < pb).mean()), 5),
        "passage_mean_diff_a_minus_b": round(float(diff.mean()), 5),
        "passage_diff_ci95": [round(lo, 5), round(hi, 5)],
        "ci_strictly_lt_0": bool(hi < 0.0),
        "ci_strictly_gt_0": bool(lo > 0.0),
    }


def build_canonical_surface_vocab_maps(
    toks: dict[str, AutoTokenizer],
) -> tuple[dict[str, dict[str, int]], dict[str, np.ndarray]]:
    """Build exact canonical surface-string -> token_id map per tokenizer via anchor-decode,
    preserving leading spaces on SentencePiece (`▁`) and byte-BPE (`Ġ`) while skipping `<0x..>` byte fallbacks."""
    surf_maps: dict[str, dict[str, int]] = {}
    for tkey, tok in toks.items():
        a_ids = tok.encode("a", add_special_tokens=False)
        a_str = tok.decode(a_ids, clean_up_tokenization_spaces=False)
        assert a_str == "a", f"Anchor 'a' decode failed for {tkey}: {a_ids} -> {a_str!r}"
        spec = set(getattr(tok, "all_special_ids", []) or [])
        v = len(tok)
        raw_toks = tok.convert_ids_to_tokens(list(range(v)))
        decs = tok.batch_decode([a_ids + [tid] for tid in range(v)], clean_up_tokenization_spaces=False)
        mp: dict[str, int] = {}
        for tid, (rt, ds) in enumerate(zip(raw_toks, decs)):
            if tid in spec or rt is None or BYTE_FALLBACK_RE.match(rt) or not ds.startswith("a"):
                continue
            surf = ds[1:]
            if not surf or "\ufffd" in surf:
                continue
            if surf not in mp:
                mp[surf] = int(tid)
        surf_maps[tkey] = mp

    # Exact intersection across all teachers in deterministic sorted surface-string order
    tkeys = list(toks.keys())
    common_surfs = sorted(set.intersection(*(set(surf_maps[k].keys()) for k in tkeys)))
    shared_vocab: dict[str, np.ndarray] = {}
    for k in tkeys:
        shared_vocab[k] = np.array([surf_maps[k][s] for s in common_surfs], dtype=np.int32)
    return surf_maps, shared_vocab


def build_id_to_canonical_surface(tok: AutoTokenizer) -> dict[int, str]:
    a_ids = tok.encode("a", add_special_tokens=False)
    spec = set(getattr(tok, "all_special_ids", []) or [])
    v = len(tok)
    raw_toks = tok.convert_ids_to_tokens(list(range(v)))
    decs = tok.batch_decode([a_ids + [tid] for tid in range(v)], clean_up_tokenization_spaces=False)
    out: dict[int, str] = {}
    for tid, (rt, ds) in enumerate(zip(raw_toks, decs)):
        if tid in spec or rt is None or BYTE_FALLBACK_RE.match(rt) or not ds.startswith("a"):
            continue
        surf = ds[1:]
        if surf and "\ufffd" not in surf:
            out[int(tid)] = surf
    return out


@torch.no_grad()
def eval_nll_through_head_softcap(
    H: np.ndarray,
    y: np.ndarray,
    W_t: torch.Tensor,
    b_t: torch.Tensor | None,
    dev: torch.device,
    softcap: float | None = GEMMA_SOFTCAP,
    chunk: int = 1024,
    return_per_row: bool = False,
) -> tuple[float, np.ndarray | None]:
    """Exact full-vocabulary NLL through `W_t` with optional Gemma-4 `softcap * tanh(lg / softcap)`."""
    n = int(len(y))
    tot = 0.0
    per_row = np.empty(n, dtype=np.float32) if return_per_row else None
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        h_t = torch.from_numpy(np.asarray(H[a:b], dtype=np.float32)).to(dev, non_blocking=True)
        y_t = torch.from_numpy(np.asarray(y[a:b], dtype=np.int64)).to(dev, non_blocking=True)
        lg = h_t @ W_t
        if b_t is not None:
            lg = lg + b_t
        if softcap is not None:
            lg = float(softcap) * torch.tanh(lg / float(softcap))
        loss_vec = F.cross_entropy(lg, y_t, reduction="none")
        tot += float(loss_vec.sum().item())
        if per_row is not None:
            per_row[a:b] = loss_vec.detach().cpu().numpy()
        del h_t, y_t, lg, loss_vec
    return float(tot / max(1, n)), per_row


def _optimize_4teacher_simplex_on_fit_val_softcap(
    views_val: list[np.ndarray],
    mu_g: np.ndarray,
    y_v: np.ndarray,
    W_t: torch.Tensor,
    b_t: torch.Tensor | None,
    dev: torch.device,
    softcap: float | None = GEMMA_SOFTCAP,
) -> tuple[tuple[float, float, float, float], float]:
    """GPU-resident 2-start Adam + exact full-fit_val simplex refinement under exact softcap-30 Gemma head."""
    n = int(len(y_v))
    store_dtype = torch.float16 if dev.type == "cuda" else torch.float32
    devs_g = [torch.from_numpy((v - mu_g).astype(np.float32)).to(dev, dtype=store_dtype) for v in views_val]
    mu_t = torch.from_numpy(np.asarray(mu_g, dtype=np.float32)).to(dev)
    y_t = torch.from_numpy(np.asarray(y_v, dtype=np.int64)).to(dev)

    @torch.no_grad()
    def _eval_w_gpu(w: tuple[float, float, float, float], chunk: int = 1024) -> float:
        tot = 0.0
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            h = mu_t.unsqueeze(0) + (
                w[0] * devs_g[0][a:b].float()
                + w[1] * devs_g[1][a:b].float()
                + w[2] * devs_g[2][a:b].float()
                + w[3] * devs_g[3][a:b].float()
            )
            lg = h @ W_t
            if b_t is not None:
                lg = lg + b_t
            if softcap is not None:
                lg = float(softcap) * torch.tanh(lg / float(softcap))
            tot += float(F.cross_entropy(lg, y_t[a:b], reduction="sum").item())
            del h, lg
        return float(tot / max(1, n))

    # 1) Fast GPU-resident 2-start minibatch Adam on softmax simplex weights (exact smooth optimum!)
    adam_cands: list[tuple[float, float, float, float]] = []
    bsz = min(1024, n)
    n_steps = 250 if n >= 2048 else 120
    for s_idx, init_logits in enumerate(([0.0, 0.0, 0.0, 0.0], [2.5, 0.0, 0.0, 0.0])):
        rng = np.random.default_rng(165350 + s_idx)
        z = torch.nn.Parameter(torch.tensor(init_logits, dtype=torch.float32, device=dev))
        opt = torch.optim.Adam([z], lr=0.15)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.005)
        for _ in range(n_steps):
            idx_t = torch.from_numpy(rng.integers(0, n, size=bsz).astype(np.int64)).to(dev)
            opt.zero_grad(set_to_none=True)
            w_s = torch.softmax(z, dim=0)
            h = mu_t.unsqueeze(0) + (
                w_s[0] * devs_g[0][idx_t].float()
                + w_s[1] * devs_g[1][idx_t].float()
                + w_s[2] * devs_g[2][idx_t].float()
                + w_s[3] * devs_g[3][idx_t].float()
            )
            lg = h @ W_t
            if b_t is not None:
                lg = lg + b_t
            if softcap is not None:
                lg = float(softcap) * torch.tanh(lg / float(softcap))
            loss = F.cross_entropy(lg, y_t[idx_t])
            loss.backward()
            opt.step()
            sched.step()
            del idx_t, h, lg, loss
        w_fin = torch.softmax(z.detach(), dim=0).cpu().numpy().tolist()
        w_fin_r = tuple(round(float(x), 4) for x in w_fin[:3])
        w_fin_t = (w_fin_r[0], w_fin_r[1], w_fin_r[2], round(max(0.0, 1.0 - sum(w_fin_r)), 4))
        adam_cands.append(w_fin_t)
        del z, opt, sched

    # 2) Exact full-fit_val evaluation on corners, equal, Adam optima, and 0.02 fine neighborhood
    base_cands = [
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
        (0.25, 0.25, 0.25, 0.25),
    ] + adam_cands
    best_w = (1.0, 0.0, 0.0, 0.0)
    best_l = float("inf")
    seen: set[tuple[float, float, float, float]] = set()
    for w in base_cands:
        if w in seen:
            continue
        seen.add(w)
        l = _eval_w_gpu(w)
        if l < best_l:
            best_l = l
            best_w = w

    w0c = round(round(best_w[0] / 0.02) * 0.02, 4)
    w1c = round(round(best_w[1] / 0.02) * 0.02, 4)
    w2c = round(round(best_w[2] / 0.02) * 0.02, 4)
    fine = []
    for d0 in (-0.02, 0.0, 0.02):
        for d1 in (-0.02, 0.0, 0.02):
            for d2 in (-0.02, 0.0, 0.02):
                w0 = round(w0c + d0, 4)
                w1 = round(w1c + d1, 4)
                w2 = round(w2c + d2, 4)
                w3 = round(1.0 - w0 - w1 - w2, 4)
                cand = (w0, w1, w2, w3)
                if w0 >= 0.0 and w1 >= 0.0 and w2 >= 0.0 and w3 >= 0.0 and cand not in seen:
                    seen.add(cand)
                    fine.append(cand)
    for w in sorted(fine):
        l = _eval_w_gpu(w)
        if l < best_l:
            best_l = l
            best_w = w

    del devs_g, mu_t, y_t
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return best_w, best_l


def fit_and_eval_linear_codec_softcap(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_held: np.ndarray,
    y_held: np.ndarray,
    X_sm: np.ndarray,
    y_sm: np.ndarray,
    mu_r: np.ndarray,
    V_k: np.ndarray,
    W_t: torch.Tensor,
    b_t: torch.Tensor | None,
    dev: torch.device,
    softcap: float | None = GEMMA_SOFTCAP,
    steps: int = 1200,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 165,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Train rank-k linear codec (E, D) through FROZEN Gemma head WITH exact softcap=30.0."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    d_in, k = int(V_k.shape[0]), int(V_k.shape[1])
    mu_t = torch.from_numpy(mu_r.astype(np.float32)).to(dev)
    E = torch.nn.Parameter(torch.from_numpy(V_k.astype(np.float32).copy()).to(dev))
    D = torch.nn.Parameter(torch.from_numpy(V_k.T.astype(np.float32).copy()).to(dev))
    opt = torch.optim.Adam([E, D], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    n_fit = int(len(y_fit))
    rng = np.random.default_rng(seed)
    for st in range(steps):
        idx = rng.integers(0, n_fit, size=batch_size)
        xb = torch.from_numpy(np.asarray(X_fit[idx], dtype=np.float32)).to(dev, non_blocking=True)
        yb = torch.from_numpy(np.asarray(y_fit[idx], dtype=np.int64)).to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        h_hat = mu_t + ((xb - mu_t) @ E) @ D
        lg = h_hat @ W_t
        if b_t is not None:
            lg = lg + b_t
        if softcap is not None:
            lg = float(softcap) * torch.tanh(lg / float(softcap))
        loss = F.cross_entropy(lg, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([E, D], 1.0)
        opt.step()
        sched.step()
        del xb, yb, h_hat, lg, loss

    E_np = E.detach().cpu().numpy().astype(np.float32)
    D_np = D.detach().cpu().numpy().astype(np.float32)
    del E, D, opt, sched, mu_t
    torch.cuda.empty_cache()

    held_hat = mu_r + ((X_held - mu_r) @ E_np) @ D_np
    sm_hat = mu_r + ((X_sm - mu_r) @ E_np) @ D_np
    held_l, held_per_row = eval_nll_through_head_softcap(held_hat, y_held, W_t, b_t, dev, softcap=softcap, return_per_row=True)
    sm_l, _ = eval_nll_through_head_softcap(sm_hat, y_sm, W_t, b_t, dev, softcap=softcap)
    return float(held_l), float(sm_l), E_np, D_np, held_per_row


@torch.no_grad()
def _score_teacher_probs_gpu(
    mmap_arr: np.ndarray,
    rows_idx: np.ndarray,
    cap: float,
    tgt_ids: np.ndarray,
    W_t: torch.Tensor,
    b_t: torch.Tensor | None,
    shared_ids_t: torch.Tensor | None,
    dev: torch.device,
    softcap: float | None = None,
    chunk: int = 1024,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Score exact full-vocab (and optional restricted shared-vocab) probability of `tgt_ids` on GPU."""
    n = int(len(rows_idx))
    p_full = np.empty(n, dtype=np.float32)
    p_sh = np.empty(n, dtype=np.float32) if shared_ids_t is not None else None
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        X = mmap_arr[rows_idx[a:b]].astype(np.float32)
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        X = X * np.minimum(1.0, cap / np.maximum(nrm, 1e-6))
        h_t = torch.from_numpy(X).to(dev, non_blocking=True)
        lg = h_t @ W_t
        if b_t is not None:
            lg = lg + b_t
        if softcap is not None:
            lg = float(softcap) * torch.tanh(lg / float(softcap))
        lse_full = torch.logsumexp(lg, dim=-1)
        yt = torch.from_numpy(np.asarray(tgt_ids[a:b], dtype=np.int64)).to(dev, non_blocking=True)
        if shared_ids_t is not None:
            # tgt_ids are indices into shared_ids_t
            lg_sh = lg[:, shared_ids_t]
            lse_sh = torch.logsumexp(lg_sh, dim=-1)
            tgt_lg = lg_sh[torch.arange(b - a, device=dev), yt]
            p_full[a:b] = torch.exp(tgt_lg - lse_full).cpu().numpy()
            p_sh[a:b] = torch.exp(tgt_lg - lse_sh).cpu().numpy()
            del lg_sh, lse_sh, tgt_lg
        else:
            tgt_lg = lg[torch.arange(b - a, device=dev), yt]
            p_full[a:b] = torch.exp(tgt_lg - lse_full).cpu().numpy()
            del tgt_lg
        del h_t, lg, lse_full, yt
    return p_full, p_sh


def _fit_procrustes_map_gpu_fast(
    get_A,
    get_B,
    n_rows: int,
    d_a: int,
    d_b: int,
    dev: torch.device,
    chunk: int = 32768,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact centered orthogonal Procrustes on GPU (`torch.linalg.svd` fp32 on Blackwell: ~1.2s vs ~95s CPU).
    Since R^T R = I_{d_a}, ||A_c R^T||_F^2 == ||A_c||_F^2 identically (eliminating 3rd scan)."""
    sum_a = np.zeros(d_a, dtype=np.float64)
    sum_b = np.zeros(d_b, dtype=np.float64)
    for a in range(0, n_rows, chunk):
        b = min(n_rows, a + chunk)
        sum_a += get_A(a, b).astype(np.float64).sum(axis=0)
        sum_b += get_B(a, b).astype(np.float64).sum(axis=0)
    mu_a = (sum_a / float(n_rows)).astype(np.float32).reshape(1, d_a)
    mu_b = (sum_b / float(n_rows)).astype(np.float32).reshape(1, d_b)

    mu_a_t = torch.from_numpy(mu_a).to(dev)
    mu_b_t = torch.from_numpy(mu_b).to(dev)
    M_acc = torch.zeros((d_b, d_a), dtype=torch.float64, device=dev)
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    for a in range(0, n_rows, chunk):
        b = min(n_rows, a + chunk)
        At = torch.from_numpy(get_A(a, b).astype(np.float32)).to(dev) - mu_a_t
        Bt = torch.from_numpy(get_B(a, b).astype(np.float32)).to(dev) - mu_b_t
        M_acc += (Bt.T @ At).double()
        norm_a_sq += float((At.double() ** 2).sum().item())
        norm_b_sq += float((Bt.double() ** 2).sum().item())
        del At, Bt
    U, _S, Vt = torch.linalg.svd(M_acc.float(), full_matrices=False)
    R = (U @ Vt).cpu().numpy().astype(np.float32)
    del M_acc, mu_a_t, mu_b_t, U, _S, Vt
    s = float(np.sqrt(norm_b_sq) / max(1e-12, np.sqrt(norm_a_sq)))
    return mu_a, mu_b, R, s


def _run_gpa_fit_gpu(
    get_views_fn,
    n_rows: int,
    dims: list[int],
    d_ref: int,
    dev: torch.device,
    coverage_normalized: bool = False,
    n_rounds: int = I165A.GPA_ROUNDS,
    chunk: int = 32768,
) -> tuple[list[tuple], np.ndarray | None, np.ndarray]:
    """Mathematically identical to `I165A.run_gpa_fit`, executing BOTH `At @ Rt.T` AND SVD on `dev`
    (reduces 20 rounds of 5376-d GPA from ~120 min CPU-SVD to ~2 min GPU-SVD)."""
    K = len(dims)
    C = np.empty((n_rows, d_ref), dtype=np.float16)
    for a in range(0, n_rows, chunk):
        b = min(n_rows, a + chunk)
        C[a:b] = get_views_fn(0, a, b).astype(np.float16)

    inv_P = None
    for rnd in range(n_rounds):
        maps = [
            _fit_procrustes_map_gpu_fast(
                lambda a, b, k_=k: get_views_fn(k_, a, b),
                lambda a, b: C[a:b].astype(np.float32),
                n_rows, dims[k], d_ref, dev, chunk=chunk,
            )
            for k in range(K)
        ]
        inv_P_t = None
        if coverage_normalized:
            P_sum_t = torch.zeros((d_ref, d_ref), dtype=torch.float32, device=dev)
            eye_t = torch.eye(d_ref, dtype=torch.float32, device=dev)
            for (_ma, _mb, R_np, _s) in maps:
                if R_np.shape[0] == R_np.shape[1]:
                    P_sum_t += eye_t
                else:
                    Rt = torch.from_numpy(R_np).to(dev)
                    P_sum_t += Rt @ Rt.T
                    del Rt
            ev_p, V_p = torch.linalg.eigh(P_sum_t)
            inv_P_t = (V_p * (1.0 / torch.clamp(ev_p, min=1e-6)).unsqueeze(0)) @ V_p.T
            inv_P = inv_P_t.cpu().numpy().astype(np.float32)
            del P_sum_t, eye_t, ev_p, V_p

        C_next = np.empty((n_rows, d_ref), dtype=np.float16)
        mean_acc = np.zeros(d_ref, dtype=np.float64)
        for a in range(0, n_rows, chunk):
            b = min(n_rows, a + chunk)
            dev_sum = torch.zeros((b - a, d_ref), dtype=torch.float32, device=dev)
            mu_sum = np.zeros((1, d_ref), dtype=np.float64)
            for k in range(K):
                mu_a, mu_b, R, s = maps[k]
                At = torch.from_numpy(get_views_fn(k, a, b).astype(np.float32) - mu_a).to(dev)
                Rt = torch.from_numpy(R).to(dev)
                dev_sum += float(s) * (At @ Rt.T)
                mu_sum += mu_b.astype(np.float64)
                del At, Rt
            if coverage_normalized:
                comb = (dev_sum @ inv_P_t).cpu().numpy() + (mu_sum / float(K)).astype(np.float32)
            else:
                comb = (dev_sum / float(K)).cpu().numpy() + (mu_sum / float(K)).astype(np.float32)
            del dev_sum
            C_next[a:b] = comb.astype(np.float16)
            mean_acc += comb.astype(np.float64).sum(axis=0)
        if inv_P_t is not None:
            del inv_P_t

        mu_c = (mean_acc / float(n_rows)).astype(np.float32).reshape(1, d_ref)
        sq_c = 0.0
        for a in range(0, n_rows, chunk):
            b = min(n_rows, a + chunk)
            Xc = C_next[a:b].astype(np.float32) - mu_c
            sq_c += float(np.sum(Xc.astype(np.float64) ** 2))
        rms_c = float(np.sqrt(sq_c / float(n_rows * d_ref)))
        for a in range(0, n_rows, chunk):
            b = min(n_rows, a + chunk)
            C[a:b] = ((C_next[a:b].astype(np.float32) - mu_c) / rms_c).astype(np.float16)
        del C_next
        print(f"    [GPA_GPU rnd={rnd+1:2d}/{n_rounds}] cov_norm={coverage_normalized} rms_pre={rms_c:.5f}", flush=True)
    return maps, inv_P, C


def _fit_procrustes_map_gpu_tensors(
    A_fp16: torch.Tensor,
    scale_a: float,
    B_fp16: torch.Tensor,
    scale_b: float,
    dev: torch.device,
    chunk: int = 65536,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact centered orthogonal Procrustes directly on GPU-resident fp16 tensors (zero CPU loops / zero PCIe)."""
    n_rows, d_a = A_fp16.shape
    d_b = B_fp16.shape[1]
    sa = float(scale_a)
    sb = float(scale_b)
    sum_a = torch.zeros(d_a, dtype=torch.float64, device=dev)
    sum_b = torch.zeros(d_b, dtype=torch.float64, device=dev)
    for a in range(0, n_rows, chunk):
        b = min(n_rows, a + chunk)
        sum_a += A_fp16[a:b].float().sum(dim=0, dtype=torch.float64)
        sum_b += B_fp16[a:b].float().sum(dim=0, dtype=torch.float64)
    mu_a_t = ((sum_a / float(n_rows)) * sa).float().reshape(1, d_a)
    mu_b_t = ((sum_b / float(n_rows)) * sb).float().reshape(1, d_b)

    M_acc = torch.zeros((d_b, d_a), dtype=torch.float64, device=dev)
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    for a in range(0, n_rows, chunk):
        b = min(n_rows, a + chunk)
        At = A_fp16[a:b].float().mul_(sa).sub_(mu_a_t)
        Bt = B_fp16[a:b].float().mul_(sb).sub_(mu_b_t)
        M_acc += (Bt.T @ At).double()
        norm_a_sq += float((At * At).sum(dtype=torch.float64).item())
        norm_b_sq += float((Bt * Bt).sum(dtype=torch.float64).item())
        del At, Bt
    U, _S, Vt = torch.linalg.svd(M_acc.float(), full_matrices=False)
    R = (U @ Vt).cpu().numpy().astype(np.float32)
    mu_a = mu_a_t.cpu().numpy().astype(np.float32)
    mu_b = mu_b_t.cpu().numpy().astype(np.float32)
    del M_acc, mu_a_t, mu_b_t, U, _S, Vt
    s = float(np.sqrt(norm_b_sq) / max(1e-12, np.sqrt(norm_a_sq)))
    return mu_a, mu_b, R, s


def _run_gpa_fit_gpu_resident(
    views_gpu_fp16: list[torch.Tensor],
    inv_scales: list[float],
    dims: list[int],
    d_ref: int,
    dev: torch.device,
    coverage_normalized: bool = False,
    n_rounds: int = I165A.GPA_ROUNDS,
    chunk: int = 65536,
) -> tuple[list[tuple], np.ndarray | None, torch.Tensor]:
    """GPU-resident exact GPA on fp16 tensors (mathematically identical to `_run_gpa_fit_gpu`, ~40x faster on 96GB GPU)."""
    K = len(dims)
    n_rows = int(views_gpu_fp16[0].shape[0])
    C = torch.empty((n_rows, d_ref), dtype=torch.float16, device=dev)
    s0 = float(inv_scales[0])
    for a in range(0, n_rows, chunk):
        b = min(n_rows, a + chunk)
        C[a:b] = (views_gpu_fp16[0][a:b].float() * s0).to(torch.float16)

    inv_P = None
    for rnd in range(n_rounds):
        t_r = time.time()
        maps = [
            _fit_procrustes_map_gpu_tensors(
                views_gpu_fp16[k], inv_scales[k], C, 1.0, dev, chunk=chunk
            )
            for k in range(K)
        ]
        inv_P_t = None
        if coverage_normalized:
            P_sum_t = torch.zeros((d_ref, d_ref), dtype=torch.float32, device=dev)
            eye_t = torch.eye(d_ref, dtype=torch.float32, device=dev)
            for (_ma, _mb, R_np, _s) in maps:
                if R_np.shape[0] == R_np.shape[1]:
                    P_sum_t += eye_t
                else:
                    Rt = torch.from_numpy(R_np).to(dev)
                    P_sum_t += Rt @ Rt.T
                    del Rt
            ev_p, V_p = torch.linalg.eigh(P_sum_t)
            inv_P_t = (V_p * (1.0 / torch.clamp(ev_p, min=1e-6)).unsqueeze(0)) @ V_p.T
            inv_P = inv_P_t.cpu().numpy().astype(np.float32)
            del P_sum_t, eye_t, ev_p, V_p

        mu_a_ts = [torch.from_numpy(maps[k][0]).to(dev) for k in range(K)]
        Rt_ts = [torch.from_numpy(maps[k][2].T.copy()).to(dev) for k in range(K)]
        mu_avg_t = torch.from_numpy(
            (sum(maps[k][1].astype(np.float64) for k in range(K)) / float(K)).astype(np.float32)
        ).to(dev)

        C_next = torch.empty((n_rows, d_ref), dtype=torch.float16, device=dev)
        mean_acc = torch.zeros(d_ref, dtype=torch.float64, device=dev)
        for a in range(0, n_rows, chunk):
            b = min(n_rows, a + chunk)
            dev_sum = torch.zeros((b - a, d_ref), dtype=torch.float32, device=dev)
            for k in range(K):
                At = views_gpu_fp16[k][a:b].float().mul_(float(inv_scales[k])).sub_(mu_a_ts[k])
                dev_sum.addmm_(At, Rt_ts[k], beta=1.0, alpha=float(maps[k][3]))
                del At
            if coverage_normalized:
                comb = (dev_sum @ inv_P_t).add_(mu_avg_t)
            else:
                comb = dev_sum.div_(float(K)).add_(mu_avg_t)
            C_next[a:b] = comb.to(torch.float16)
            mean_acc += comb.sum(dim=0, dtype=torch.float64)
            del dev_sum, comb
        del mu_a_ts, Rt_ts, mu_avg_t
        if inv_P_t is not None:
            del inv_P_t

        mu_c_t = (mean_acc / float(n_rows)).float().reshape(1, d_ref)
        sq_c = 0.0
        for a in range(0, n_rows, chunk):
            b = min(n_rows, a + chunk)
            Xc = C_next[a:b].float().sub_(mu_c_t)
            sq_c += float((Xc * Xc).sum(dtype=torch.float64).item())
            del Xc
        rms_c = float(np.sqrt(sq_c / float(n_rows * d_ref)))
        inv_rms_c = 1.0 / max(1e-12, rms_c)
        for a in range(0, n_rows, chunk):
            b = min(n_rows, a + chunk)
            C[a:b] = C_next[a:b].float().sub_(mu_c_t).mul_(inv_rms_c).to(torch.float16)
        del C_next, mu_c_t
        print(f"    [GPA_GPU_RES rnd={rnd+1:2d}/{n_rounds}] cov_norm={coverage_normalized} rms_pre={rms_c:.5f} t={time.time()-t_r:.2f}s", flush=True)
    return maps, inv_P, C


def _self_test_cpu() -> None:
    # Verify softcap=30.0 exact math & compression of high-magnitude logits
    rng = np.random.default_rng(16599)
    H = rng.normal(0.0, 1.0, size=(16, 8)).astype(np.float32)
    W = rng.normal(0.0, 20.0, size=(8, 32)).astype(np.float32)
    y = rng.integers(0, 32, size=16).astype(np.int64)
    W_t = torch.from_numpy(W)
    l_raw, _ = eval_nll_through_head_softcap(H, y, W_t, None, torch.device("cpu"), softcap=None)
    l_cap, pr = eval_nll_through_head_softcap(H, y, W_t, None, torch.device("cpu"), softcap=30.0, return_per_row=True)
    assert np.isfinite(l_raw) and np.isfinite(l_cap) and abs(l_cap - float(pr.mean())) < 1e-5
    assert l_cap < l_raw  # softcap prevents extreme outlier logit explosions
    assert BYTE_FALLBACK_RE.match("<0x2C>") and not BYTE_FALLBACK_RE.match(",")
    # Check EM mixture solver from I165S2
    P_syn = np.array([[0.3, 0.7, 0.2, 0.8] * 25, [0.7, 0.3, 0.8, 0.2] * 25], dtype=np.float64)
    w, _ = I165S2.fit_convex_forecast_mixture_em(P_syn)
    assert abs(w[0] - 0.5) < 1e-3 and abs(w.sum() - 1.0) < 1e-8
    # Verify GPU-resident GPA matches CPU-backed GPA identically
    v0 = rng.normal(0.0, 1.0, size=(64, 12)).astype(np.float16)
    v1 = rng.normal(0.0, 1.0, size=(64, 8)).astype(np.float16)
    sc = [2.0, 0.5]
    m_cpu, p_cpu, c_cpu = _run_gpa_fit_gpu(
        lambda k, a, b: [v0, v1][k][a:b].astype(np.float32) / sc[k],
        64, [12, 8], 12, torch.device("cpu"), coverage_normalized=True, n_rounds=2, chunk=32,
    )
    m_res, p_res, c_res = _run_gpa_fit_gpu_resident(
        [torch.from_numpy(v0), torch.from_numpy(v1)], [1.0 / sc[0], 1.0 / sc[1]],
        [12, 8], 12, torch.device("cpu"), coverage_normalized=True, n_rounds=2, chunk=32,
    )
    assert float(np.max(np.abs(c_cpu.astype(np.float32) - c_res.numpy().astype(np.float32)))) < 5e-3
    assert float(np.max(np.abs(p_cpu - p_res))) < 5e-4
    # Verify fast simplex optimizer recovers dominant informative teacher view
    H_true = rng.normal(0.0, 1.0, size=(64, 8)).astype(np.float32)
    W_s = rng.normal(0.0, 2.0, size=(8, 16)).astype(np.float32)
    y_s = np.argmax(H_true @ W_s, axis=1).astype(np.int64)
    vs_syn = [
        H_true,
        rng.normal(0.0, 2.0, size=(64, 8)).astype(np.float32),
        rng.normal(0.0, 2.0, size=(64, 8)).astype(np.float32),
        rng.normal(0.0, 2.0, size=(64, 8)).astype(np.float32),
    ]
    w_opt, l_opt = _optimize_4teacher_simplex_on_fit_val_softcap(
        vs_syn, np.zeros(8, dtype=np.float32), y_s, torch.from_numpy(W_s), None, torch.device("cpu"), softcap=30.0
    )
    assert w_opt[0] >= 0.85 and np.isfinite(l_opt), (w_opt, l_opt)
    print("ITEM165_2ND_RESCORE_SOFTCAP_SP_SELF_TEST_OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--segs-json", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--codec-steps", type=int, default=1200)
    args = ap.parse_args()

    if args.self_test:
        _self_test_cpu()
        return

    assert args.segs_json and args.work_dir and args.out_json
    t0_all = time.time()
    assert torch.cuda.is_available(), "CUDA GPU required for rescore_exploratory_item165_second_pass_softcap_and_sp_fix_cuda.py!"
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[I165_2ND_FIX] Starting softcap=30.0 + canonical-surface-vocab re-score on {gpu_name}...", flush=True)

    # 1) Load exact corpus & splits (100% bit-identical to 27f64905)
    raw = json.loads(args.segs_json.read_text(encoding="utf-8"))
    texts = ["".join(s) for s in raw["segs"]]
    n_pass = len(texts)
    assert n_pass == 4907, f"Expected 4907 passages, got {n_pass}"
    fit_pass_idx, held_pass_idx, split_sha = I165A.build_passage_split(n_pass)
    rng_fv = np.random.default_rng(FIT_VAL_SEED)
    perm_f = rng_fv.permutation(len(fit_pass_idx))
    n_fv = int(round(len(fit_pass_idx) * FIT_VAL_FRAC))
    fv_pass_idx = np.sort(fit_pass_idx[perm_f[:n_fv]]).astype(np.int32)
    ft_pass_idx = np.sort(fit_pass_idx[perm_f[n_fv:]]).astype(np.int32)

    # 2) Load all 4 tokenizers directly from local HF cache snapshots (zero network!)
    toks = {}
    for tkey, thf in TEACHERS:
        snap = _resolve_local_hf_snapshot(thf)
        toks[tkey] = AutoTokenizer.from_pretrained(str(snap), use_fast=True, local_files_only=True)
        assert toks[tkey].is_fast, f"Tokenizer must be fast: {thf}"

    read_idx = [k for k, _ in TEACHERS].index(READ_KEY)
    read_tok = toks[READ_KEY]
    surf_maps, shared_vocab = build_canonical_surface_vocab_maps(toks)
    n_shared_vocab = int(len(shared_vocab[READ_KEY]))
    read_id_to_shared_idx = {int(tid): int(i) for i, tid in enumerate(shared_vocab[READ_KEY].tolist())}
    read_id_to_surf = build_id_to_canonical_surface(read_tok)
    print(f"[I165_2ND_FIX] Canonical surface-string shared vocab across all 4 teachers: {n_shared_vocab:,} pieces", flush=True)

    # Align all passages 100% identically to 27f64905
    s_ids_list, s_ends_list = [], []
    for txt in texts:
        enc = read_tok(txt, add_special_tokens=False, return_offsets_mapping=True)
        s_ids_list.append([int(x) for x in enc["input_ids"]])
        s_ends_list.append([int(b) for _, b in enc["offset_mapping"]])
    p_off = np.concatenate([[0], np.cumsum([len(x) for x in s_ids_list])]).astype(np.int64)
    n_tot_rows = int(p_off[-1])
    s_ids_flat = np.concatenate([np.array(x, dtype=np.int32) for x in s_ids_list])

    align_stats = {}
    exact_end_flat_by_t = {}
    all_exact_mask = np.ones(n_tot_rows, dtype=bool)
    for tkey, _ in TEACHERS:
        tok_t = toks[tkey]
        lead = I165A.lead_in_tokens(tok_t)
        tot_ex, tot_lg = 0, 0
        ex_flat = np.zeros(n_tot_rows, dtype=bool)
        for pi in range(n_pass):
            _t_ids, _pts, nex, nlg, em = I165A.align_teacher_to_student_grid(tok_t, s_ends_list[pi], texts[pi], lead)
            tot_ex += nex
            tot_lg += nlg
            ex_flat[p_off[pi] : p_off[pi + 1]] = em
        exact_end_flat_by_t[tkey] = ex_flat
        all_exact_mask &= ex_flat
        align_stats[tkey] = {"exact_end_share": round(tot_ex / max(1, n_tot_rows), 5), "total_read_tokens": int(n_tot_rows)}

    def _collect_nt_pairs(pass_indices: np.ndarray):
        rows_l, ys_l, pass_ids_l = [], [], []
        p_row_off = [0]
        r7_rows_l, r7_ys_sh_l, r7_pass_ids_l = [], [], []
        for pi in pass_indices.tolist():
            a, b = int(p_off[pi]), int(p_off[pi + 1])
            L = b - a
            for j in range(L - 1):
                g_row = a + j
                y_next = int(s_ids_flat[g_row + 1])
                rows_l.append(g_row)
                ys_l.append(y_next)
                pass_ids_l.append(pi)
                if all_exact_mask[g_row] and (y_next in read_id_to_shared_idx):
                    r7_rows_l.append(g_row)
                    r7_ys_sh_l.append(read_id_to_shared_idx[y_next])
                    r7_pass_ids_l.append(pi)
            p_row_off.append(len(rows_l))
        return (
            np.array(rows_l, dtype=np.int64),
            np.array(ys_l, dtype=np.int64),
            np.array(pass_ids_l, dtype=np.int32),
            np.array(p_row_off, dtype=np.int64),
            np.array(r7_rows_l, dtype=np.int64),
            np.array(r7_ys_sh_l, dtype=np.int64),
            np.array(r7_pass_ids_l, dtype=np.int32),
        )

    fit_nt_rows, fit_nt_y, _, _, r7_fit_rows, r7_fit_y_sh, r7_fit_pids = _collect_nt_pairs(fit_pass_idx)
    held_rows, held_y, held_pids, held_pass_row_off, r7_held_rows, r7_held_y_sh, r7_held_pids = _collect_nt_pairs(held_pass_idx)
    fv_nt_rows, fv_nt_y, _, _, _, _, _ = _collect_nt_pairs(fv_pass_idx)
    sm_pass = np.sort(np.random.default_rng(I165A.SPLIT_SEED + 7).choice(fit_pass_idx, size=500, replace=False)).astype(np.int32)
    sm_rows, sm_y, _, _, _, _, _ = _collect_nt_pairs(sm_pass)
    fit_rows = np.concatenate([np.arange(int(p_off[pi]), int(p_off[pi + 1]), dtype=np.int64) for pi in fit_pass_idx.tolist()])
    # Note: clean_fit_rows for PCA/ridge uses ALL fit tokens (identical to 27f64905); codec uses fit_nt_rows!
    print(
        f"[I165_2ND_FIX] Held pairs={len(held_rows):,} | CANONICAL Row7/30b exact-boundary shared: "
        f"held={len(r7_held_rows):,} ({100.0*len(r7_held_rows)/len(held_rows):.1f}%), "
        f"fit={len(r7_fit_rows):,} ({100.0*len(r7_fit_rows)/len(fit_nt_rows):.1f}%)",
        flush=True,
    )
    # Report canonical surface-string piece match rates per teacher BEFORE scoring (08:55 PT Point 2a!)
    pre_score_match_rates = {}
    for tkey, _ in TEACHERS:
        t_mp = surf_maps[tkey]
        m_k = np.array([(read_id_to_surf.get(int(tid)) in t_mp) for tid in held_y.tolist()], dtype=bool)
        ex_k = exact_end_flat_by_t[tkey][held_rows]
        pre_score_match_rates[tkey] = {
            "held_y_single_token_match_rate": round(float(m_k.mean()), 5),
            "held_y_exact_and_mapped_rate": round(float((m_k & ex_k).mean()), 5),
            "n_mapped": int(m_k.sum()),
            "n_exact_and_mapped": int((m_k & ex_k).sum()),
        }
        print(
            f"  [MATCH_RATE BEFORE SCORING:{tkey}] single_tok={pre_score_match_rates[tkey]['held_y_single_token_match_rate']:.5f} "
            f"({int(m_k.sum()):,}/{len(held_y):,}) | exact_and_mapped={pre_score_match_rates[tkey]['held_y_exact_and_mapped_rate']:.5f}",
            flush=True,
        )

    # 3) Load saved state memmaps & Gemma head + 5x-median caps strictly on fit rows
    mmaps = [np.load(args.work_dir / f"states_second_{k}.npy", mmap_mode="r") for k, _ in TEACHERS]
    dims = [int(m.shape[1]) for m in mmaps]
    head_d = np.load(args.work_dir / f"head_second_{READ_KEY}.npz")
    W_head = head_d["W"].astype(np.float32)  # [262144, 5376]
    b_head = head_d["b"].astype(np.float32) if bool(head_d["has_bias"].item()) else None
    d_read = int(W_head.shape[1])
    W_t = torch.from_numpy(W_head.T.copy()).to(dev)
    b_t = torch.from_numpy(b_head.copy()).to(dev) if b_head is not None else None

    caps = []
    clean_fit_mask = np.ones(len(fit_rows), dtype=bool)
    for ti in range(len(TEACHERS)):
        fit_nrms = np.empty(len(fit_rows), dtype=np.float32)
        for a in range(0, len(fit_rows), 65536):
            X = mmaps[ti][fit_rows[a : a + 65536]].astype(np.float32)
            fit_nrms[a : a + 65536] = np.linalg.norm(X, axis=1)
        cap = I165A.CAP_TIMES_MEDIAN * float(np.median(fit_nrms))
        clean_fit_mask &= (fit_nrms <= cap)
        caps.append(cap)

    clean_fit_rows = fit_rows[clean_fit_mask]
    row_to_pass = np.empty(n_tot_rows, dtype=np.int32)
    for pi in range(n_pass):
        row_to_pass[int(p_off[pi]) : int(p_off[pi + 1])] = pi
    clean_ft_pos = np.flatnonzero(np.isin(row_to_pass[clean_fit_rows], ft_pass_idx))
    clean_ft_rows = clean_fit_rows[clean_ft_pos]

    def _get_capped(ti: int, row_idx: np.ndarray) -> np.ndarray:
        X = mmaps[ti][row_idx].astype(np.float32)
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        return X * np.minimum(1.0, caps[ti] / np.maximum(nrm, 1e-6))

    # Pre-cache capped clean_fit_rows ONCE into contiguous RAM fp16 (~36.7 GB out of 176 GB RAM)
    # to eliminate 240+ redundant random-seek memmap scans during 20-round GPA & Ridge (40x speedup).
    t_cache0 = time.time()
    clean_capped_fp16 = []
    for ti in range(len(TEACHERS)):
        arr = np.empty((len(clean_fit_rows), dims[ti]), dtype=np.float16)
        for a in range(0, len(clean_fit_rows), 65536):
            b = min(len(clean_fit_rows), a + 65536)
            arr[a:b] = _get_capped(ti, clean_fit_rows[a:b]).astype(np.float16)
        clean_capped_fp16.append(arr)
    print(f"[I165_2ND_FIX] Pre-cached 4 contiguous clean_fit_rows fp16 tensors in {time.time()-t_cache0:.1f}s", flush=True)

    rms_list = []
    for ti in range(len(TEACHERS)):
        arr = clean_capped_fp16[ti]
        s = np.zeros(dims[ti], dtype=np.float64)
        for a in range(0, len(arr), 65536):
            s += arr[a : a + 65536].astype(np.float64).sum(axis=0)
        mu_t = (s / float(len(arr))).reshape(1, -1)
        sq = 0.0
        for a in range(0, len(arr), 65536):
            xc = arr[a : a + 65536].astype(np.float64) - mu_t
            sq += float(np.sum(xc * xc))
        rms_list.append(float(np.sqrt(sq / float(len(arr) * dims[ti]))))

    # 4) ROW 1: Gemma-31B whole (EXACT softcap=30.0 + uncapped parity check!)
    r1_held_states = _get_capped(read_idx, held_rows)
    r1_sm_states = _get_capped(read_idx, sm_rows)
    r1_fv_states = _get_capped(read_idx, fv_nt_rows)
    row1_loss, row1_per_row = eval_nll_through_head_softcap(r1_held_states, held_y, W_t, b_t, dev, softcap=GEMMA_SOFTCAP, return_per_row=True)
    row1_fit_loss, _ = eval_nll_through_head_softcap(r1_sm_states, sm_y, W_t, b_t, dev, softcap=GEMMA_SOFTCAP)
    row1_no_softcap_check, _ = eval_nll_through_head_softcap(r1_held_states, held_y, W_t, b_t, dev, softcap=None)
    print(f"  [ROW 1 softcap=30.0] held={row1_loss:.5f} fit={row1_fit_loss:.5f} | (uncapped bug check={row1_no_softcap_check:.5f})", flush=True)

    # 5) ROW 2: Gemma-31B PCA-256
    read_clean_fp16 = clean_capped_fp16[read_idx]
    mu_r, ev_r, V_r = I165A._chunked_pca(read_clean_fp16, dev)
    V_r256 = V_r[:, :256]
    r2_held = mu_r + ((r1_held_states - mu_r) @ V_r256) @ V_r256.T
    r2_sm = mu_r + ((r1_sm_states - mu_r) @ V_r256) @ V_r256.T
    row2_loss, _ = eval_nll_through_head_softcap(r2_held, held_y, W_t, b_t, dev, softcap=GEMMA_SOFTCAP)
    row2_fit_loss, _ = eval_nll_through_head_softcap(r2_sm, sm_y, W_t, b_t, dev, softcap=GEMMA_SOFTCAP)
    del r2_held, r2_sm, V_r
    print(f"  [ROW 2 PCA-256 softcap=30.0] held={row2_loss:.5f} fit={row2_fit_loss:.5f}", flush=True)

    # 6) REGISTERED ROTATION ROWS (3a, 1p, 3b) under exact softcap=30.0
    def _get_norm_clean_view(ti: int, a: int, b: int) -> np.ndarray:
        return clean_capped_fp16[ti][a:b].astype(np.float32) / float(rms_list[ti])

    def _build_rot_combined(row_idx: np.ndarray, maps_u, invP_u, m_read_u) -> np.ndarray:
        out = np.empty((len(row_idx), d_read), dtype=np.float32)
        for a in range(0, len(row_idx), 16384):
            b = min(len(row_idx), a + 16384)
            rviews = [_get_capped(ti, row_idx[a:b]) for ti in range(len(TEACHERS))]
            out[a:b] = I165A._apply_combined_chunk(rviews, rms_list, maps_u, invP_u, m_read_u)
        return out

    free_vram_gb = torch.cuda.mem_get_info(dev)[0] / (1024.0 ** 3)
    need_vram_gb = sum(arr.nbytes for arr in clean_capped_fp16) / (1024.0 ** 3) + 2.2 * (clean_capped_fp16[read_idx].nbytes / (1024.0 ** 3)) + 3.0
    use_gpu_res_gpa = free_vram_gb > need_vram_gb
    views_gpu_fp16 = None
    inv_scales = [1.0 / float(r) for r in rms_list]
    if use_gpu_res_gpa:
        t_st = time.time()
        views_gpu_fp16 = [torch.from_numpy(arr).to(dev) for arr in clean_capped_fp16]
        print(f"[I165_2ND_FIX] Staged 4 fp16 clean_fit views on GPU ({need_vram_gb:.1f} GB est / {free_vram_gb:.1f} GB free) in {time.time()-t_st:.1f}s", flush=True)
        maps_3a, invP_3a, avg_fit_3a_g = _run_gpa_fit_gpu_resident(views_gpu_fp16, inv_scales, dims, d_read, dev, coverage_normalized=False)
        m_to_read_3a = _fit_procrustes_map_gpu_tensors(avg_fit_3a_g, 1.0, views_gpu_fp16[read_idx], 1.0, dev)
        del avg_fit_3a_g
        torch.cuda.empty_cache()
    else:
        maps_3a, invP_3a, avg_fit_3a = _run_gpa_fit_gpu(_get_norm_clean_view, len(clean_fit_rows), dims, d_read, dev, coverage_normalized=False)
        m_to_read_3a = _fit_procrustes_map_gpu_fast(
            lambda a, b: avg_fit_3a[a:b].astype(np.float32),
            lambda a, b: read_clean_fp16[a:b].astype(np.float32),
            len(clean_fit_rows), d_read, d_read, dev,
        )
        del avg_fit_3a
    r3a_held = _build_rot_combined(held_rows, maps_3a, invP_3a, m_to_read_3a)
    row3a_loss, row3a_per_row = eval_nll_through_head_softcap(r3a_held, held_y, W_t, b_t, dev, softcap=GEMMA_SOFTCAP, return_per_row=True)
    r3a_sm = _build_rot_combined(sm_rows, maps_3a, invP_3a, m_to_read_3a)
    row3a_fit_loss, _ = eval_nll_through_head_softcap(r3a_sm, sm_y, W_t, b_t, dev, softcap=GEMMA_SOFTCAP)
    r3a_pass = I165C._passage_wins_vs_row1(row3a_per_row, row1_per_row, held_pass_row_off, "2nd_fix_3a")
    del r3a_held, r3a_sm
    print(f"  [ROW 3a rot softcap=30.0] held={row3a_loss:.5f} fit={row3a_fit_loss:.5f} wins={r3a_pass['row_wins_lower_loss']}/491", flush=True)

    narrow_k = next(k for k in range(len(TEACHERS)) if dims[k] < d_read)
    R_n = maps_3a[narrow_k][2].astype(np.float32)
    P_n = R_n @ R_n.T
    dev_g = r1_held_states - mu_r
    dev_in = dev_g @ P_n
    r1p_held = mu_r + dev_in + 0.25 * (dev_g - dev_in)
    row1p_loss, _ = eval_nll_through_head_softcap(r1p_held, held_y, W_t, b_t, dev, softcap=GEMMA_SOFTCAP)
    del dev_g, dev_in, r1p_held, P_n
    print(f"  [ROW 1p softcap=30.0] held={row1p_loss:.5f} (vs R1: {row1p_loss - row1_loss:+.5f})", flush=True)

    if use_gpu_res_gpa:
        maps_3b, invP_3b, avg_fit_3b_g = _run_gpa_fit_gpu_resident(views_gpu_fp16, inv_scales, dims, d_read, dev, coverage_normalized=True)
        m_to_read_3b = _fit_procrustes_map_gpu_tensors(avg_fit_3b_g, 1.0, views_gpu_fp16[read_idx], 1.0, dev)
        del avg_fit_3b_g, views_gpu_fp16, read_clean_fp16
        gc.collect()
        torch.cuda.empty_cache()
    else:
        maps_3b, invP_3b, avg_fit_3b = _run_gpa_fit_gpu(_get_norm_clean_view, len(clean_fit_rows), dims, d_read, dev, coverage_normalized=True)
        m_to_read_3b = _fit_procrustes_map_gpu_fast(
            lambda a, b: avg_fit_3b[a:b].astype(np.float32),
            lambda a, b: read_clean_fp16[a:b].astype(np.float32),
            len(clean_fit_rows), d_read, d_read, dev,
        )
        del avg_fit_3b, read_clean_fp16
        gc.collect()
    r3b_held = _build_rot_combined(held_rows, maps_3b, invP_3b, m_to_read_3b)
    row3b_loss, row3b_per_row = eval_nll_through_head_softcap(r3b_held, held_y, W_t, b_t, dev, softcap=GEMMA_SOFTCAP, return_per_row=True)
    r3b_sm = _build_rot_combined(sm_rows, maps_3b, invP_3b, m_to_read_3b)
    row3b_fit_loss, _ = eval_nll_through_head_softcap(r3b_sm, sm_y, W_t, b_t, dev, softcap=GEMMA_SOFTCAP)
    r3b_pass = I165C._passage_wins_vs_row1(row3b_per_row, row1_per_row, held_pass_row_off, "2nd_fix_3b")
    del r3b_held, r3b_sm
    print(f"  [ROW 3b rot-cov softcap=30.0] held={row3b_loss:.5f} fit={row3b_fit_loss:.5f} wins={r3b_pass['row_wins_lower_loss']}/491", flush=True)

    # 7) SECTION 6 PRIMARY: PER-TEACHER RIDGE MAPS (Row 3d & Row 3e_ridge) under exact softcap=30.0
    ridge_maps = {}
    ridge_alone = {}
    views_held_ridge = [None] * len(TEACHERS)
    views_sm_ridge = [None] * len(TEACHERS)
    views_fv_ridge = [None] * len(TEACHERS)
    views_held_ridge[read_idx] = r1_held_states
    views_sm_ridge[read_idx] = r1_sm_states
    views_fv_ridge[read_idx] = r1_fv_states

    for ti, (tkey, _thf) in enumerate(TEACHERS):
        if ti == read_idx:
            continue
        mu_x_ft, mu_y_ft, G_ft, C_ft = I165C._accum_centered_gram_and_cross(
            lambda a, b, ti_=ti: clean_capped_fp16[ti_][clean_ft_pos[a:b]].astype(np.float32),
            lambda a, b: clean_capped_fp16[read_idx][clean_ft_pos[a:b]].astype(np.float32),
            len(clean_ft_rows), dims[ti], d_read, dev,
        )
        evals_ft, evecs_ft = np.linalg.eigh(G_ft)
        QtC_ft = evecs_ft.T @ C_ft
        mean_eig_ft = float(np.maximum(evals_ft, 0.0).mean())
        X_fv = _get_capped(ti, fv_nt_rows) - mu_x_ft
        best_lam_rel, best_fv_loss = None, 1e9
        lam_curve = {}
        for rel_l in RIDGE_REL_GRID:
            W_cand = I165C._solve_ridge_from_eig(evals_ft, evecs_ft, QtC_ft, rel_l * mean_eig_ft).astype(np.float32)
            pred_fv = mu_y_ft + X_fv @ W_cand
            fv_l, _ = eval_nll_through_head_softcap(pred_fv, fv_nt_y, W_t, b_t, dev, softcap=GEMMA_SOFTCAP)
            lam_curve[str(rel_l)] = round(float(fv_l), 5)
            if fv_l < best_fv_loss:
                best_fv_loss = float(fv_l)
                best_lam_rel = float(rel_l)
            del W_cand, pred_fv
        W_ft_best = I165C._solve_ridge_from_eig(evals_ft, evecs_ft, QtC_ft, best_lam_rel * mean_eig_ft).astype(np.float32)
        views_fv_ridge[ti] = (mu_y_ft + X_fv @ W_ft_best).astype(np.float32)
        del G_ft, C_ft, evals_ft, evecs_ft, QtC_ft, X_fv, W_ft_best

        mu_x_all, mu_y_all, G_all, C_all = I165C._accum_centered_gram_and_cross(
            lambda a, b, ti_=ti: clean_capped_fp16[ti_][a:b].astype(np.float32),
            lambda a, b: clean_capped_fp16[read_idx][a:b].astype(np.float32),
            len(clean_fit_rows), dims[ti], d_read, dev,
        )
        evals_all, evecs_all = np.linalg.eigh(G_all)
        QtC_all = evecs_all.T @ C_all
        mean_eig_all = float(np.maximum(evals_all, 0.0).mean())
        W_all = I165C._solve_ridge_from_eig(evals_all, evecs_all, QtC_all, best_lam_rel * mean_eig_all).astype(np.float32)
        del G_all, C_all, evals_all, evecs_all, QtC_all
        ridge_maps[tkey] = (mu_x_all, mu_y_all, W_all)

        pred_held = mu_y_all + (_get_capped(ti, held_rows) - mu_x_all) @ W_all
        pred_sm = mu_y_all + (_get_capped(ti, sm_rows) - mu_x_all) @ W_all
        views_held_ridge[ti] = pred_held
        views_sm_ridge[ti] = pred_sm
        hl, _ = eval_nll_through_head_softcap(pred_held, held_y, W_t, b_t, dev, softcap=GEMMA_SOFTCAP)
        sl, _ = eval_nll_through_head_softcap(pred_sm, sm_y, W_t, b_t, dev, softcap=GEMMA_SOFTCAP)
        ridge_alone[tkey] = {
            "chosen_rel_lambda": best_lam_rel,
            "fit_val_loss_at_chosen": round(best_fv_loss, 5),
            "fit_val_lambda_curve": lam_curve,
            "heldout_loss": round(float(hl), 5),
            "fit_sample_loss": round(float(sl), 5),
        }
        print(f"  [3d alone softcap=30:{tkey}] rel_lam={best_lam_rel} fit_val={best_fv_loss:.5f} | held={hl:.5f} fit={sl:.5f}", flush=True)

    r3d_held = sum(views_held_ridge) / float(len(TEACHERS))
    r3d_sm = sum(views_sm_ridge) / float(len(TEACHERS))
    row3d_loss, row3d_per_row = eval_nll_through_head_softcap(r3d_held, held_y, W_t, b_t, dev, softcap=GEMMA_SOFTCAP, return_per_row=True)
    row3d_fit_loss, _ = eval_nll_through_head_softcap(r3d_sm, sm_y, W_t, b_t, dev, softcap=GEMMA_SOFTCAP)
    r3d_pass = I165C._passage_wins_vs_row1(row3d_per_row, row1_per_row, held_pass_row_off, "2nd_fix_3d")
    print(f"  [ROW 3d ridge softcap=30] held={row3d_loss:.5f} fit={row3d_fit_loss:.5f} | wins={r3d_pass['row_wins_lower_loss']}/491 diff={r3d_pass['passage_mean_diff_row_minus_row1']:+.5f} {r3d_pass['passage_diff_ci95']}", flush=True)

    w3e, w3e_fv_loss = _optimize_4teacher_simplex_on_fit_val_softcap(views_fv_ridge, mu_r, fv_nt_y, W_t, b_t, dev, softcap=GEMMA_SOFTCAP)
    r3e_held = (mu_r + sum(w3e[ti] * (views_held_ridge[ti] - mu_r) for ti in range(len(TEACHERS)))).astype(np.float32)
    r3e_sm = (mu_r + sum(w3e[ti] * (views_sm_ridge[ti] - mu_r) for ti in range(len(TEACHERS)))).astype(np.float32)
    row3e_loss, row3e_per_row = eval_nll_through_head_softcap(r3e_held, held_y, W_t, b_t, dev, softcap=GEMMA_SOFTCAP, return_per_row=True)
    row3e_fit_loss, _ = eval_nll_through_head_softcap(r3e_sm, sm_y, W_t, b_t, dev, softcap=GEMMA_SOFTCAP)
    r3e_pass = I165C._passage_wins_vs_row1(row3e_per_row, row1_per_row, held_pass_row_off, "2nd_fix_3e_ridge")

    # Built-in Point 3a split for 3e_ridge: canonical Row 7 shared vs remaining!
    r7_held_row_set = set(r7_held_rows.tolist())
    r7_mask_in_held = np.array([int(r) in r7_held_row_set for r in held_rows.tolist()], dtype=bool)
    r3e_vs_r1_split = {
        "all_heldout": _passage_paired_stats(row3e_per_row, row1_per_row, held_pids, np.ones(len(held_rows), dtype=bool), "2nd_3e_all"),
        "row7_canonical_shared": _passage_paired_stats(row3e_per_row, row1_per_row, held_pids, r7_mask_in_held, "2nd_3e_r7"),
        "remaining_non_row7": _passage_paired_stats(row3e_per_row, row1_per_row, held_pids, ~r7_mask_in_held, "2nd_3e_rem"),
    }
    print(
        f"  [ROW 3e_ridge softcap=30 w={dict(zip([k for k,_ in TEACHERS], w3e))}] held={row3e_loss:.5f} fit={row3e_fit_loss:.5f} | "
        f"wins={r3e_pass['row_wins_lower_loss']}/491 diff={r3e_pass['passage_mean_diff_row_minus_row1']:+.5f} {r3e_pass['passage_diff_ci95']} | "
        f"R7={r3e_vs_r1_split['row7_canonical_shared']['a_token_nll']:.5f} vs R1={r3e_vs_r1_split['row7_canonical_shared']['b_token_nll']:.5f}",
        flush=True,
    )
    del views_fv_ridge, views_held_ridge, views_sm_ridge
    gc.collect()

    # 8) ROWS 4 & 5 on Row 3d (ridge) under exact softcap=30.0 (GPU-accelerated ridge combine!)
    print("[I165_2ND_FIX] Computing Row 3d PCA & Rows 4/5 codecs under exact softcap=30.0...", flush=True)
    ridge_gpu = {
        tkey: (
            torch.from_numpy(mx.astype(np.float32)).to(dev),
            torch.from_numpy(my.astype(np.float32)).to(dev),
            torch.from_numpy(W_m.astype(np.float32)).to(dev),
        )
        for tkey, (mx, my, W_m) in ridge_maps.items()
    }
    r3d_fit_fp16 = np.empty((len(clean_fit_rows), d_read), dtype=np.float16)
    for a in range(0, len(clean_fit_rows), 32768):
        b = min(len(clean_fit_rows), a + 32768)
        acc = torch.from_numpy(clean_capped_fp16[read_idx][a:b].astype(np.float32)).to(dev)
        for ti, (tkey, _thf) in enumerate(TEACHERS):
            if ti == read_idx:
                continue
            mx_t, my_t, W_m_t = ridge_gpu[tkey]
            Xt = torch.from_numpy(clean_capped_fp16[ti][a:b].astype(np.float32)).to(dev)
            acc = acc + (my_t + (Xt - mx_t) @ W_m_t)
            del Xt
        r3d_fit_fp16[a:b] = (acc / float(len(TEACHERS))).cpu().numpy().astype(np.float16)
        del acc

    mu_c, ev_c, V_c = I165A._chunked_pca(r3d_fit_fp16, dev)
    del r3d_fit_fp16
    gc.collect()
    # Build Row 3d states on fit_nt_rows for codec training (aligned 1-to-1 with fit_nt_y)
    # Map fit_nt_rows into clean_capped_fp16 when clean_fit_rows == fit_rows (or fallback to _get_capped)
    clean_row_lookup = np.full(n_tot_rows, -1, dtype=np.int32)
    clean_row_lookup[clean_fit_rows] = np.arange(len(clean_fit_rows), dtype=np.int32)
    fit_nt_in_clean = clean_row_lookup[fit_nt_rows]
    all_nt_in_clean = bool(np.all(fit_nt_in_clean >= 0))
    r3d_fit_nt_fp16 = np.empty((len(fit_nt_rows), d_read), dtype=np.float16)
    for a in range(0, len(fit_nt_rows), 32768):
        b = min(len(fit_nt_rows), a + 32768)
        if all_nt_in_clean:
            pos_c = fit_nt_in_clean[a:b]
            acc = torch.from_numpy(clean_capped_fp16[read_idx][pos_c].astype(np.float32)).to(dev)
            for ti, (tkey, _thf) in enumerate(TEACHERS):
                if ti == read_idx:
                    continue
                mx_t, my_t, W_m_t = ridge_gpu[tkey]
                Xt = torch.from_numpy(clean_capped_fp16[ti][pos_c].astype(np.float32)).to(dev)
                acc = acc + (my_t + (Xt - mx_t) @ W_m_t)
                del Xt
        else:
            idx_c = fit_nt_rows[a:b]
            acc = torch.from_numpy(_get_capped(read_idx, idx_c)).to(dev)
            for ti, (tkey, _thf) in enumerate(TEACHERS):
                if ti == read_idx:
                    continue
                mx_t, my_t, W_m_t = ridge_gpu[tkey]
                Xt = torch.from_numpy(_get_capped(ti, idx_c)).to(dev)
                acc = acc + (my_t + (Xt - mx_t) @ W_m_t)
                del Xt
        r3d_fit_nt_fp16[a:b] = (acc / float(len(TEACHERS))).cpu().numpy().astype(np.float16)
        del acc
    del clean_capped_fp16, ridge_gpu
    gc.collect()
    torch.cuda.empty_cache()
    rows_4_and_5 = {}
    row5_per_row_by_k = {}
    for k in K_GRID:
        V_k = V_c[:, :k]
        r4_held = mu_c + ((r3d_held - mu_c) @ V_k) @ V_k.T
        r4_sm = mu_c + ((r3d_sm - mu_c) @ V_k) @ V_k.T
        r4_l, _ = eval_nll_through_head_softcap(r4_held, held_y, W_t, b_t, dev, softcap=GEMMA_SOFTCAP)
        r4_fl, _ = eval_nll_through_head_softcap(r4_sm, sm_y, W_t, b_t, dev, softcap=GEMMA_SOFTCAP)
        del r4_held, r4_sm

        r5_l, r5_fl, E_k, D_k, r5_per_row = fit_and_eval_linear_codec_softcap(
            r3d_fit_nt_fp16, fit_nt_y, r3d_held, held_y, r3d_sm, sm_y,
            mu_c, V_k, W_t, b_t, dev, softcap=GEMMA_SOFTCAP,
            steps=args.codec_steps, batch_size=256, lr=1e-3, seed=165200 + k,
        )
        row5_per_row_by_k[k] = r5_per_row
        r5_vs_r1 = I165C._passage_wins_vs_row1(r5_per_row, row1_per_row, held_pass_row_off, f"2nd_fix_r5_k{k}")
        codec_info = {"saved": False}
        if k == 384:
            cp = args.work_dir / "codec_second_softcap30_ridge_k384.npz"
            np.savez_compressed(cp, mu=mu_c.astype(np.float32), E=E_k, D=D_k)
            codec_info = {"saved": True, "filename": cp.name, "sha256": _sha256_file(cp), "bytes": int(cp.stat().st_size)}
        rows_4_and_5[f"k{k}"] = {
            "k": int(k),
            "row4_pca_heldout_loss": round(r4_l, 5),
            "row4_pca_fit_loss": round(r4_fl, 5),
            "row5_codec_heldout_loss": round(r5_l, 5),
            "row5_codec_fit_loss": round(r5_fl, 5),
            "row5_minus_row4": round(r5_l - r4_l, 5),
            "row5_minus_row1": round(r5_l - row1_loss, 5),
            "row5_vs_row1_passage_stats": r5_vs_r1,
            "codec_artifact": codec_info,
        }
        print(f"  [ROWS 4/5 softcap=30 k={k}] R4={r4_l:.5f} | R5={r5_l:.5f} (R5-R4={r5_l-r4_l:+.5f}, R5-R1={r5_l-row1_loss:+.5f})", flush=True)
    del r3d_fit_nt_fp16, V_c, W_t, b_t
    gc.collect()
    torch.cuda.empty_cache()

    # 9) CANONICAL ROW 7 & ENTRY 30b FITTED FORECAST MIXTURE (+ ALL-POSITIONS POINT 3c ENSEMBLE!)
    print("[I165_2ND_FIX] === Scoring Canonical Row 7, Entry 30b Fitted Forecast Mixture, & All-Pos 3c Ensemble ===", flush=True)
    P_fit_full = np.empty((len(TEACHERS), len(r7_fit_rows)), dtype=np.float32)
    P_fit_sh = np.empty((len(TEACHERS), len(r7_fit_rows)), dtype=np.float32)
    P_held_full = np.empty((len(TEACHERS), len(r7_held_rows)), dtype=np.float32)
    P_held_sh = np.empty((len(TEACHERS), len(r7_held_rows)), dtype=np.float32)

    # Also score ALL 115,136 held-out positions per teacher where canonical surface string matches a single token!
    all_held_p = {}
    all_held_mapped = {}
    all_held_exact = {}
    for ti, (tkey, thf) in enumerate(TEACHERS):
        if tkey == READ_KEY:
            W_np = W_head
            b_np = b_head
            sc = GEMMA_SOFTCAP
        else:
            W_np = _load_lm_head_from_cache(thf)
            b_np = None
            sc = None
        W_dev = torch.from_numpy(W_np.T.copy()).to(dev)
        b_dev = torch.from_numpy(b_np.copy()).to(dev) if b_np is not None else None
        sh_t = torch.from_numpy(shared_vocab[tkey].astype(np.int64)).to(dev)

        pf_f, pf_s = _score_teacher_probs_gpu(mmaps[ti], r7_fit_rows, caps[ti], r7_fit_y_sh, W_dev, b_dev, sh_t, dev, softcap=sc)
        ph_f, ph_s = _score_teacher_probs_gpu(mmaps[ti], r7_held_rows, caps[ti], r7_held_y_sh, W_dev, b_dev, sh_t, dev, softcap=sc)
        P_fit_full[ti] = pf_f
        P_fit_sh[ti] = pf_s
        P_held_full[ti] = ph_f
        P_held_sh[ti] = ph_s
        nll_t = float(-np.log(np.clip(ph_f, 1e-15, 1.0)).mean())
        print(f"  [CANON R7:{tkey}] held_full_nll={nll_t:.5f} | held_sh_nll={float(-np.log(np.clip(ph_s, 1e-15, 1.0)).mean()):.5f} | fit_full_nll={float(-np.log(np.clip(pf_f, 1e-15, 1.0)).mean()):.5f}", flush=True)
        assert nll_t < 4.0, f"SANITY FAIL: {tkey} Row 7 NLL={nll_t:.4f} >= 4.0 (tokenizer mapping bug?)"

        # Map ALL held_y tokens onto teacher tkey via canonical surface string
        t_surf_map = surf_maps[tkey]
        mapped_mask = np.zeros(len(held_y), dtype=bool)
        tgt_tids = np.zeros(len(held_y), dtype=np.int64)
        for idx_i, r_tid in enumerate(held_y.tolist()):
            sf = read_id_to_surf.get(int(r_tid))
            if sf is not None and sf in t_surf_map:
                mapped_mask[idx_i] = True
                tgt_tids[idx_i] = int(t_surf_map[sf])
        exact_mask = exact_end_flat_by_t[tkey][held_rows].copy()
        p_all = np.zeros(len(held_y), dtype=np.float32)
        m_idx = np.flatnonzero(mapped_mask)
        p_sub, _ = _score_teacher_probs_gpu(mmaps[ti], held_rows[m_idx], caps[ti], tgt_tids[m_idx], W_dev, b_dev, None, dev, softcap=sc)
        p_all[m_idx] = p_sub
        all_held_p[tkey] = p_all
        all_held_mapped[tkey] = mapped_mask
        all_held_exact[tkey] = exact_mask
        del W_dev, b_dev, sh_t, W_np
        gc.collect()
        torch.cuda.empty_cache()

    # Fit Entry 30b convex forecast mixture strictly on ALL fit-passage exact-boundary canonical shared positions!
    w30b_full, fit_nll_30b_full = I165S2.fit_convex_forecast_mixture_em(P_fit_full)
    w30b_sh, fit_nll_30b_sh = I165S2.fit_convex_forecast_mixture_em(P_fit_sh)
    eval_30b_full = I165S2.eval_forecast_mixture_vs_gemma(w30b_full, P_held_full, r7_held_pids, read_idx, "fix_full_30b")
    eval_30b_sh = I165S2.eval_forecast_mixture_vs_gemma(w30b_sh, P_held_sh, r7_held_pids, read_idx, "fix_sh_30b")
    w_eq = np.full(len(TEACHERS), 1.0 / len(TEACHERS), dtype=np.float64)
    eval_eq_full = I165S2.eval_forecast_mixture_vs_gemma(w_eq, P_held_full, r7_held_pids, read_idx, "fix_full_eq")
    eval_eq_sh = I165S2.eval_forecast_mixture_vs_gemma(w_eq, P_held_sh, r7_held_pids, read_idx, "fix_sh_eq")

    per_t_r7 = {}
    for ti, (tkey, _) in enumerate(TEACHERS):
        per_t_r7[tkey] = {
            "held_full_vocab_nll": round(float(-np.log(np.clip(P_held_full[ti], 1e-15, 1.0)).mean()), 5),
            "held_restricted_shared_nll": round(float(-np.log(np.clip(P_held_sh[ti], 1e-15, 1.0)).mean()), 5),
            "fit_full_vocab_nll": round(float(-np.log(np.clip(P_fit_full[ti], 1e-15, 1.0)).mean()), 5),
            "entry30b_fitted_share_full_vocab": round(float(w30b_full[ti]), 5),
            "entry30b_fitted_share_restricted_shared": round(float(w30b_sh[ti]), 5),
        }

    # All-positions Point 3c probability ensemble (equal active AND Entry-30b-weighted active!)
    def _eval_allpos_prob_mix_with_vec(weights_vec: np.ndarray, tag: str) -> tuple[dict, np.ndarray]:
        num = np.zeros(len(held_y), dtype=np.float64)
        den = np.zeros(len(held_y), dtype=np.float64)
        for ti, (tkey, _) in enumerate(TEACHERS):
            act = (all_held_mapped[tkey] & all_held_exact[tkey]) if tkey != READ_KEY else np.ones(len(held_y), dtype=bool)
            p_k = all_held_p[tkey].astype(np.float64) if tkey != READ_KEY else np.exp(-row1_per_row.astype(np.float64))
            num[act] += float(weights_vec[ti]) * p_k[act]
            den[act] += float(weights_vec[ti])
        p_mix = np.clip(num / np.maximum(den, 1e-12), 1e-15, 1.0)
        nll_mix = (-np.log(p_mix)).astype(np.float32)
        res = {
            "all_heldout_vs_row1": _passage_paired_stats(nll_mix, row1_per_row, held_pids, np.ones(len(held_y), dtype=bool), f"{tag}_all"),
            "row7_shared_vs_row1": _passage_paired_stats(nll_mix, row1_per_row, held_pids, r7_mask_in_held, f"{tag}_r7"),
            "remaining_vs_row1": _passage_paired_stats(nll_mix, row1_per_row, held_pids, ~r7_mask_in_held, f"{tag}_rem"),
        }
        return res, nll_mix

    allpos_eq, allpos_eq_nll = _eval_allpos_prob_mix_with_vec(w_eq, "2nd_allpos_eq")
    allpos_30b, allpos_30b_nll = _eval_allpos_prob_mix_with_vec(w30b_full, "2nd_allpos_30b")

    # 9b) 09:35 PT / 10:55 PT REFEREE DIRECTIVE: Compare EVERY combination against the BEST single teacher
    #     AND against Llama-3.1-8B explicitly (paired per-passage 95% CIs & win counts).
    row_to_held_pos = {int(r): i for i, r in enumerate(held_rows.tolist())}
    r7_pos_in_held = np.array([row_to_held_pos[int(r)] for r in r7_held_rows.tolist()], dtype=np.int64)
    r7_all_true = np.ones(len(r7_held_rows), dtype=bool)
    r7_teacher_nlls_full = {
        tkey: (-np.log(np.clip(P_held_full[ti].astype(np.float64), 1e-15, 1.0))).astype(np.float32)
        for ti, (tkey, _) in enumerate(TEACHERS)
    }
    r7_teacher_nlls_sh = {
        tkey: (-np.log(np.clip(P_held_sh[ti].astype(np.float64), 1e-15, 1.0))).astype(np.float32)
        for ti, (tkey, _) in enumerate(TEACHERS)
    }
    best_single_full_key = min(r7_teacher_nlls_full.keys(), key=lambda k: float(r7_teacher_nlls_full[k].mean()))
    best_single_sh_key = min(r7_teacher_nlls_sh.keys(), key=lambda k: float(r7_teacher_nlls_sh[k].mean()))
    r7_plain_eq_full_nll = (-np.log(np.clip(np.tensordot(w_eq, P_held_full, axes=(0, 0)), 1e-15, 1.0))).astype(np.float32)
    r7_30b_full_nll = (-np.log(np.clip(np.tensordot(w30b_full, P_held_full, axes=(0, 0)), 1e-15, 1.0))).astype(np.float32)
    r7_plain_eq_sh_nll = (-np.log(np.clip(np.tensordot(w_eq, P_held_sh, axes=(0, 0)), 1e-15, 1.0))).astype(np.float32)
    r7_30b_sh_nll = (-np.log(np.clip(np.tensordot(w30b_sh, P_held_sh, axes=(0, 0)), 1e-15, 1.0))).astype(np.float32)

    r7_combos_full = {
        "row1_gemma_whole": row1_per_row[r7_pos_in_held],
        "row3a_rot": row3a_per_row[r7_pos_in_held],
        "row3b_rot_covnorm": row3b_per_row[r7_pos_in_held],
        "row3d_ridge": row3d_per_row[r7_pos_in_held],
        "row3e_ridge": row3e_per_row[r7_pos_in_held],
        "plain_1of4_forecast_full_vocab": r7_plain_eq_full_nll,
        "entry30b_fitted_forecast_full_vocab": r7_30b_full_nll,
    }
    for k in K_GRID:
        r7_combos_full[f"row5_codec_k{k}"] = row5_per_row_by_k[k][r7_pos_in_held]

    vs_best_single_and_llama_0935pt = {
        "referee_note_ref": "REFEREE NOTE 2026-12-02 09:35 PT & 10:55 PT (compare every combination against the best single teacher and Llama-3.1-8B)",
        "best_single_teacher_canonical_row7_full_vocab": best_single_full_key,
        "best_single_teacher_canonical_row7_full_vocab_nll": round(float(r7_teacher_nlls_full[best_single_full_key].mean()), 5),
        "best_single_teacher_canonical_row7_restricted_shared": best_single_sh_key,
        "best_single_teacher_canonical_row7_restricted_shared_nll": round(float(r7_teacher_nlls_sh[best_single_sh_key].mean()), 5),
        "canonical_row7_full_vocab_vs_best_single_teacher": {
            cname: _passage_paired_stats(
                cvec, r7_teacher_nlls_full[best_single_full_key], r7_held_pids, r7_all_true, f"0935_best_{cname}"
            )
            for cname, cvec in r7_combos_full.items()
        },
        "canonical_row7_full_vocab_vs_llama31_8b_base": {
            cname: _passage_paired_stats(
                cvec, r7_teacher_nlls_full["llama31_8b_base"], r7_held_pids, r7_all_true, f"0935_llama_{cname}"
            )
            for cname, cvec in r7_combos_full.items()
        },
        "canonical_row7_restricted_shared_vs_best_single_teacher": {
            "plain_1of4_restricted_shared": _passage_paired_stats(
                r7_plain_eq_sh_nll, r7_teacher_nlls_sh[best_single_sh_key], r7_held_pids, r7_all_true, "0935_sh_best_eq"
            ),
            "entry30b_fitted_restricted_shared": _passage_paired_stats(
                r7_30b_sh_nll, r7_teacher_nlls_sh[best_single_sh_key], r7_held_pids, r7_all_true, "0935_sh_best_30b"
            ),
        },
        "canonical_row7_restricted_shared_vs_llama31_8b_base": {
            "plain_1of4_restricted_shared": _passage_paired_stats(
                r7_plain_eq_sh_nll, r7_teacher_nlls_sh["llama31_8b_base"], r7_held_pids, r7_all_true, "0935_sh_llama_eq"
            ),
            "entry30b_fitted_restricted_shared": _passage_paired_stats(
                r7_30b_sh_nll, r7_teacher_nlls_sh["llama31_8b_base"], r7_held_pids, r7_all_true, "0935_sh_llama_30b"
            ),
        },
    }
    # All exact-boundary positions where llama31_8b_base maps (~95% of held-out!)
    llama_act_mask = all_held_mapped["llama31_8b_base"] & all_held_exact["llama31_8b_base"]
    llama_all_nll = (-np.log(np.clip(all_held_p["llama31_8b_base"].astype(np.float64), 1e-15, 1.0))).astype(np.float32)
    allpos_combos = {
        "row1_gemma_whole": row1_per_row,
        "row3a_rot": row3a_per_row,
        "row3b_rot_covnorm": row3b_per_row,
        "row3d_ridge": row3d_per_row,
        "row3e_ridge": row3e_per_row,
        "allpos_equal_prob_ensemble": allpos_eq_nll,
        "allpos_entry30b_prob_ensemble": allpos_30b_nll,
    }
    for k in K_GRID:
        allpos_combos[f"row5_codec_k{k}"] = row5_per_row_by_k[k]
    vs_best_single_and_llama_0935pt["all_llama_mapped_exact_positions_vs_llama31_8b_base"] = {
        "n_positions": int(llama_act_mask.sum()),
        "share_of_held": round(float(llama_act_mask.mean()), 5),
        "comparisons": {
            cname: _passage_paired_stats(
                cvec, llama_all_nll, held_pids, llama_act_mask, f"0935_allllama_{cname}"
            )
            for cname, cvec in allpos_combos.items()
        },
    }
    print(
        f"  [09:35 PT BEST SINGLE TEACHER (Canon R7 full-vocab)] best={best_single_full_key} "
        f"({vs_best_single_and_llama_0935pt['best_single_teacher_canonical_row7_full_vocab_nll']:.5f}) | "
        f"Entry30b-best={vs_best_single_and_llama_0935pt['canonical_row7_full_vocab_vs_best_single_teacher']['entry30b_fitted_forecast_full_vocab']['passage_mean_diff_a_minus_b']:+.5f} "
        f"{vs_best_single_and_llama_0935pt['canonical_row7_full_vocab_vs_best_single_teacher']['entry30b_fitted_forecast_full_vocab']['passage_diff_ci95']} | "
        f"3e-best={vs_best_single_and_llama_0935pt['canonical_row7_full_vocab_vs_best_single_teacher']['row3e_ridge']['passage_mean_diff_a_minus_b']:+.5f} "
        f"{vs_best_single_and_llama_0935pt['canonical_row7_full_vocab_vs_best_single_teacher']['row3e_ridge']['passage_diff_ci95']}",
        flush=True,
    )

    print(
        f"  [ENTRY 30b CANON FULL-VOCAB] mix={eval_30b_full['mixture_heldout_nll']:.5f} vs Gemma={eval_30b_full['gemma_alone_same_pos_heldout_nll']:.5f} | "
        f"wins={eval_30b_full['mixture_wins_lower_loss']}/{eval_30b_full['n_held_passages_with_positions']} "
        f"diff={eval_30b_full['passage_mean_diff_mix_minus_gemma']:+.5f} {eval_30b_full['passage_diff_ci95']} | "
        f"shares={dict(zip([k for k,_ in TEACHERS], [round(float(x), 4) for x in w30b_full]))} | READING='{eval_30b_full['locked_reading_30b']}'",
        flush=True,
    )
    print(
        f"  [ALL-POS PROB MIX] eq={allpos_eq['all_heldout_vs_row1']['a_token_nll']:.5f} | "
        f"w30b={allpos_30b['all_heldout_vs_row1']['a_token_nll']:.5f} vs Gemma R1={row1_loss:.5f} "
        f"(wins={allpos_30b['all_heldout_vs_row1']['a_wins_lower_loss']}/491 diff={allpos_30b['all_heldout_vs_row1']['passage_mean_diff_a_minus_b']:+.5f} {allpos_30b['all_heldout_vs_row1']['passage_diff_ci95']})",
        flush=True,
    )

    # Combined-vs-Gemma locked reading (Section 7 / 22:15 PT)
    any_comb_beats_r1 = (
        (row3a_loss < row1_loss and r3a_pass["passage_diff_ci95"][1] < 0.0)
        or (row3b_loss < row1_loss and r3b_pass["passage_diff_ci95"][1] < 0.0)
        or (row3d_loss < row1_loss and r3d_pass["passage_diff_ci95"][1] < 0.0)
        or (row3e_loss < row1_loss and r3e_pass["passage_diff_ci95"][1] < 0.0)
    )
    comb_reading = (
        "a corrected combination beats one teacher (subject to Row-7/shared-vs-remaining audit above)"
        if any_comb_beats_r1
        else "the combination is worse than one teacher on this text"
    )

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "companion_fix_to_precommitted_27f64905": True,
        "bugs_fixed": [
            "Applied exact Gemma-4 final_logit_softcapping=30.0 (30.0 * tanh(logits / 30.0)) matching Gemma4ForConditionalGeneration.forward on all Gemma readout rows and codecs.",
            "Replaced single-token decode([tid]) (which stripped SentencePiece leading space ▁ on Gemma-4 and Mistral-7B-v0.3) with canonical anchor-decode surface-string matching excluding <0x..> byte fallbacks.",
        ],
        "precision_comparison_note": "Extracted in bfloat16 CUDA on NVIDIA RTX PRO 6000 Blackwell (reused saved states_second_*.npy); scored in fp32 with exact Gemma-4 softcap=30.0. Mouse project used 4-bit MLX.",
        "zero_passage_text_stored": True,
        "stageB_auto_opened": False,
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "split_sha256": split_sha,
        "read_teacher": READ_KEY,
        "gemma_final_logit_softcapping": GEMMA_SOFTCAP,
        "canonical_shared_vocab_size": n_shared_vocab,
        "alignment_stats": align_stats,
        "row1_gemma_whole": {
            "heldout_loss_softcap30": round(row1_loss, 5),
            "fit_sample_loss_softcap30": round(row1_fit_loss, 5),
            "uncapped_bug_parity_check": round(row1_no_softcap_check, 5),
        },
        "row1p_narrow_orth_shrink": {
            "heldout_loss": round(row1p_loss, 5),
            "minus_row1": round(row1p_loss - row1_loss, 5),
            "narrow_teacher_ref": TEACHERS[narrow_k][0],
        },
        "row2_gemma_pca256": {
            "heldout_loss": round(row2_loss, 5),
            "fit_sample_loss": round(row2_fit_loss, 5),
            "minus_row1": round(row2_loss - row1_loss, 5),
        },
        "row3a_registered_rotation": {
            "heldout_loss": round(row3a_loss, 5),
            "fit_sample_loss": round(row3a_fit_loss, 5),
            "minus_row1": round(row3a_loss - row1_loss, 5),
            "passage_stats_vs_row1": r3a_pass,
        },
        "row3b_registered_rotation_cov_norm": {
            "heldout_loss": round(row3b_loss, 5),
            "fit_sample_loss": round(row3b_fit_loss, 5),
            "minus_row1": round(row3b_loss - row1_loss, 5),
            "passage_stats_vs_row1": r3b_pass,
        },
        "row3d_per_teacher_ridge": {
            "alone_by_teacher": ridge_alone,
            "equal_weight_heldout_loss": round(row3d_loss, 5),
            "equal_weight_fit_loss": round(row3d_fit_loss, 5),
            "minus_row1": round(row3d_loss - row1_loss, 5),
            "passage_stats_vs_row1": r3d_pass,
        },
        "row3e_ridge_weighted_convex": {
            "weights_fitted_on_fit_val": {k: float(w) for (k, _), w in zip(TEACHERS, w3e)},
            "fit_val_loss": round(w3e_fv_loss, 5),
            "heldout_loss": round(row3e_loss, 5),
            "fit_sample_loss": round(row3e_fit_loss, 5),
            "minus_row1": round(row3e_loss - row1_loss, 5),
            "passage_stats_vs_row1": r3e_pass,
            "shared_vs_remaining_reconciliation": r3e_vs_r1_split,
        },
        "rows_4_and_5_on_row3d_ridge": rows_4_and_5,
        "row7_and_entry30b_canonical_surface_vocab": {
            "n_fit_exact_boundary_shared": int(len(r7_fit_rows)),
            "n_held_exact_boundary_shared": int(len(r7_held_rows)),
            "held_share_of_all_positions": round(len(r7_held_rows) / float(len(held_rows)), 5),
            "per_teacher_row7_and_shares": per_t_r7,
            "plain_equal_1of4_full_vocab": eval_eq_full,
            "plain_equal_1of4_restricted_shared": eval_eq_sh,
            "entry30b_fitted_mixture_full_vocab": {
                "fit_nll": round(fit_nll_30b_full, 5),
                "fitted_shares": {k: round(float(w), 5) for (k, _), w in zip(TEACHERS, w30b_full)},
                **eval_30b_full,
            },
            "entry30b_fitted_mixture_restricted_shared": {
                "fit_nll": round(fit_nll_30b_sh, 5),
                "fitted_shares": {k: round(float(w), 5) for (k, _), w in zip(TEACHERS, w30b_sh)},
                **eval_30b_sh,
            },
        },
        "all_positions_probability_ensemble_point3c": {
            "mapped_shares_on_held_y": {k: round(float(all_held_mapped[k].mean()), 5) for k, _ in TEACHERS},
            "exact_and_mapped_shares_on_held_y": {k: round(float((all_held_mapped[k] & all_held_exact[k]).mean()), 5) for k, _ in TEACHERS},
            "equal_active_avg_vs_row1": allpos_eq,
            "entry30b_weighted_active_avg_vs_row1": allpos_30b,
        },
        "vs_best_single_teacher_and_llama31_8b_0935pt": vs_best_single_and_llama_0935pt,
        "locked_readings": {
            "state_combination_vs_gemma": comb_reading,
            "entry30b_full_vocab_reading": eval_30b_full["locked_reading_30b"],
            "entry30b_restricted_shared_reading": eval_30b_sh["locked_reading_30b"],
        },
        "elapsed_sec": round(time.time() - t0_all, 1),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[I165_2ND_FIX] WROTE {args.out_json.name} sha={_sha256_file(args.out_json)[:12]} elapsed={rep['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
