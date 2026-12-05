#!/usr/bin/env python3
"""
Pre-Committed Exploratory — Universal Edit Hub `T0b` Multi-Position Forward-Carry JVP Scope Check
(Author's Reply 2026-12-04 ~17:55 PT Point 2: Before Any Redesign).

STATUS: EXPLORATORY_PRECOMMITTED_STRICTLY_BEFORE_RUN.
Forward passes only (`bf16`, TF32 OFF, native BOS, zero training, zero `paper/` edits).
Privacy Firewall: ZERO passage text, ZERO absolute paths written to JSON, stdout, or logs.

Protocol (exact match to T0b recipients, depths, and neutral `tok4` PCA-256 basis):
  - Recipients (5 `bf16` base models): `qwen3_0p6b_base`, `gemma4_e4b_base`, `mistral7b_base`,
    `olmo3_7b_base`, `llama31_8b_base`.
  - Depths: `15%, 30%, 50%, 70%, 85%`.
  - Neutral `tok4` PCA-256 (`V_256`) fitted on the exact same `1,000` neutral passages (`gut+proc+chat`)
    as `T0b` (`SEED_T0B = 202612042`).
  - On `N = 32` disjoint held-out neutral passages (`len >= 48` tokens), inject equal-L2 perturbations
    `delta = eps * u` (`eps = 0.05 * rms_h`) STRICTLY at a single pushed token position `t_pos = L - 18`
    for `M = 8` isotropic random unit directions inside `span(V_256)` (`inside_pca256_iso`),
    `M = 8` isotropic random unit directions orthogonal to `span(V_256)` (`orth_pca256_iso`), and
    `M = 8` variance-weighted random unit directions inside `span(V_256)` (`inside_pca256_varw`, secondary).
  - Measure exact full-vocabulary `KL(p_base(pos) || p_push(pos))` (and Top-64 logit L2 shift) at:
      * `h = 0` (same-position pushed token `t_pos`, matching `T0b`),
      * Strictly later positions summed over the next `H in {1, 4, 8, 16}` positions ahead:
        `KL_ahead(H) = sum_{h=1}^{H} KL(t_pos + h)` (PRIMARY),
      * Cumulative positions including `h = 0`: `KL_cum(H) = sum_{h=0}^{H-1} KL(t_pos + h)` (COMPANION),
      * Per-offset `KL(t_pos + h)` for all `h = 0..16`.
  - Locked Reading (Author's `17:55 PT`, verbatim):
      `"the variance basis carries forward information"` iff inside-PCA-256 pushes move later-position
      predictions at least `1.5x` as much as orthogonal pushes (`ratio >= 1.50`) at any of `H in {4, 8, 16}`
      positions ahead, even where the same-position (`h = 0`) ratio is `~1`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

DEPTHS_5 = (15, 30, 50, 70, 85)
TOK4_FRACS = (0.25, 0.50, 0.75, 1.00)
NEUTRAL_DOMAINS = ("gut", "proc", "chat")
N_FIT_PASSAGES = 1000
N_EVAL_PASSAGES = 32
N_DIRS_PER_ARM = 8
MAX_OFFSET_H = 16
HORIZONS = (1, 4, 8, 16)
EPS_REL = 0.05
MAX_LEN_PCA = 384
MAX_LEN_EVAL = 384
N_BOOT = 10000
SEED_T0B = 202612042
SEED_MP = 202612049

RECIPIENT_SPECS: dict[str, dict[str, Any]] = {
    "qwen3_0p6b_base": {"hf_id": "Qwen/Qwen3-0.6B-Base"},
    "gemma4_e4b_base": {"hf_id": "google/gemma-4-E4B"},
    "mistral7b_base": {"hf_id": "mistralai/Mistral-7B-v0.3"},
    "olmo3_7b_base": {"hf_id": "allenai/Olmo-3-1025-7B"},
    "llama31_8b_base": {"hf_id": "meta-llama/Llama-3.1-8B"},
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _sync_file(src: Path, dst_dir: Path | None) -> None:
    if dst_dir is None:
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst_dir / src.name)
    print(f"[SYNC] {src.name} -> {dst_dir / src.name}", flush=True)


def _clear_hf_cache_repo(repo_id: str) -> None:
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    repo_dir = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}"
    if repo_dir.exists():
        shutil.rmtree(repo_dir, ignore_errors=True)
        print(f"[CACHE] Cleared {repo_dir.name}", flush=True)


def tok4_positions(seq_len: int) -> list[int]:
    assert seq_len >= 2
    pts = [max(1, int(round(q * (seq_len - 1)))) for q in TOK4_FRACS]
    assert min(pts) >= 1
    return pts


def fit_pca_256(X: np.ndarray, k: int = 256) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit top-k variance PCA on X (`[N, d]`), returning `(V_k [d, k], eigvals_k [k], rms_h)`."""
    Xd = np.asarray(X, dtype=np.float64)
    mu = Xd.mean(axis=0, keepdims=True)
    Xc = Xd - mu
    n, d = Xc.shape
    rms_h = float(np.sqrt(np.mean(np.sum(Xc ** 2, axis=1))))
    ke = min(int(k), n - 1, d)
    if d <= n:
        vals, vecs = np.linalg.eigh((Xc.T @ Xc) / float(n))
        order = np.argsort(vals)[::-1][:ke]
        V = vecs[:, order]
        evals = np.maximum(vals[order], 0.0)
    else:
        _, s, vt = np.linalg.svd(Xc, full_matrices=False)
        V = vt[:ke].T
        evals = (s[:ke] ** 2) / float(n)
    return V, evals, rms_h


def sample_push_directions(
    V_256: np.ndarray, evals_256: np.ndarray, n_dirs: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample equal-unit-norm push directions strictly inside span(V_256) [isotropic & var-weighted]
    and strictly orthogonal to span(V_256)."""
    rng = np.random.default_rng(seed)
    d, k = V_256.shape

    # 1. Isotropic inside span(V_256)
    c_in = rng.standard_normal((n_dirs, k))
    U_in = c_in @ V_256.T
    U_in = U_in / np.maximum(1e-12, np.linalg.norm(U_in, axis=1, keepdims=True))

    # 2. Variance-weighted inside span(V_256)
    w_std = np.sqrt(np.maximum(evals_256, 1e-12))
    c_vw = rng.standard_normal((n_dirs, k)) * w_std[None, :]
    U_vw = c_vw @ V_256.T
    U_vw = U_vw / np.maximum(1e-12, np.linalg.norm(U_vw, axis=1, keepdims=True))

    # 3. Isotropic strictly orthogonal to span(V_256)
    r_raw = rng.standard_normal((n_dirs, d))
    r_orth = r_raw - (r_raw @ V_256) @ V_256.T
    U_orth = r_orth / np.maximum(1e-12, np.linalg.norm(r_orth, axis=1, keepdims=True))

    return U_in.astype(np.float32), U_orth.astype(np.float32), U_vw.astype(np.float32)


def paired_ratio_boot_ci95(a_per_p: np.ndarray, b_per_p: np.ndarray, boot_idx: np.ndarray) -> dict[str, Any]:
    """Paired passage-bootstrap 95% CI on `mean(a) / mean(b)` plus per-passage geometric-mean ratio."""
    a = np.asarray(a_per_p, dtype=np.float64)
    b = np.asarray(b_per_p, dtype=np.float64)
    ma, mb = float(a.mean()), float(b.mean())
    if ma < 1e-12 and mb < 1e-12:
        return {
            "in_mean": round(ma, 9),
            "orth_mean": round(mb, 9),
            "zero_causal_effect_both_arms": True,
            "ratio_in_over_orth": None,
            "ratio_ci95": None,
            "geom_mean_ratio": None,
            "clears_1p5x_point": False,
            "clears_1p5x_ci95_lower": False,
        }
    obs = ma / max(1e-15, mb)
    ba = a[boot_idx].mean(axis=1)
    bb = b[boot_idx].mean(axis=1)
    br = ba / np.maximum(1e-15, bb)
    lo, hi = float(np.quantile(br, 0.025)), float(np.quantile(br, 0.975))
    gm = float(np.exp(np.mean(np.log(np.maximum(1e-15, a) / np.maximum(1e-15, b)))))
    return {
        "in_mean": round(ma, 9),
        "orth_mean": round(mb, 9),
        "zero_causal_effect_both_arms": False,
        "ratio_in_over_orth": round(obs, 4),
        "ratio_ci95": [round(lo, 4), round(hi, 4)],
        "geom_mean_ratio": round(gm, 4),
        "clears_1p5x_point": bool(obs >= 1.50),
        "clears_1p5x_ci95_lower": bool(lo >= 1.50),
    }


def run_eval(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    import extract_partb_108_109_110_111_113b_cuda as PB

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir: Path | None = args.sync_dir
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    p_rows = [json.loads(l) for l in args.passages_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    neut_texts = [str(r["text"]).strip() for r in p_rows if str(r.get("domain", "")) in NEUTRAL_DOMAINS]
    pass_sha = sha256_file(args.passages_jsonl)
    rng_p = np.random.default_rng(SEED_T0B)
    perm_p = rng_p.permutation(len(neut_texts))
    fit_texts = [neut_texts[int(i)] for i in perm_p[:N_FIT_PASSAGES]]
    eval_cand_texts = [neut_texts[int(i)] for i in perm_p[N_FIT_PASSAGES : N_FIT_PASSAGES + 200]]

    models_run = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else list(RECIPIENT_SPECS.keys())
    report: dict[str, Any] = {
        "status": "EXPLORATORY_HUB_T0B_MULTIPOS_JVP_IN_PROGRESS",
        "authority_ref": "Author's Reply (2026-12-04 ~17:55 PT) Point 2 — T0b Multi-Position Forward-Carry JVP Scope Check",
        "zero_passage_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "passages_sha256": pass_sha,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "tf32_matmul": False,
        "tf32_cudnn": False,
        "n_fit_passages": N_FIT_PASSAGES,
        "n_eval_passages_target": N_EVAL_PASSAGES,
        "n_dirs_per_arm": N_DIRS_PER_ARM,
        "eps_rel_rms_h": EPS_REL,
        "horizons_ahead": list(HORIZONS),
        "locked_reading": (
            "'the variance basis carries forward information' if inside-PCA-256 pushes move "
            "later-position predictions at least 1.5x as much as orthogonal pushes at any of "
            "4-16 positions ahead (sum_{h=1}^{H} KL(t_pos + h)), even where same-position ratio is ~1."
        ),
        "models": {},
    }
    out_json = out_dir / "exploratory_hub_t0b_multipos_jvp_report.json"
    if args.resume_json is not None and args.resume_json.exists():
        prev = json.loads(args.resume_json.read_text(encoding="utf-8"))
        for mk_prev, md_prev in prev.get("models", {}).items():
            if all(float(dd.get("zero_push_kl_max", 1.0)) < 1e-5 for dd in md_prev.get("by_depth", {}).values()):
                report["models"][mk_prev] = md_prev
                print(f"[RESUME] Reusing verified matched-batch results for {mk_prev}", flush=True)
    t0_all = time.time()

    for mk in models_run:
        if mk in report["models"]:
            print(f"[SKIP] {mk} already completed in resume_json", flush=True)
            continue
        repo_id = RECIPIENT_SPECS[mk]["hf_id"]
        t0_m = time.time()
        print(f"\n=== [T0b_MULTIPOS:{mk}] Loading {repo_id} (bf16, TF32 OFF) ===", flush=True)
        model = tok = layers = emb_layer = None
        try:
            model, tok, rev = PB._load_model_bf16(repo_id, hf_token=hf_token)
            layers, emb_layer = PB._find_decoder_layers_and_embed(model)
            n_layers = len(layers)
            d_model = int(emb_layer.weight.shape[1])
            d2li = {d: PB._depth_to_layer_idx(n_layers, d) for d in DEPTHS_5}
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id if tok.eos_token_id is not None else 0)

            # 1. Fit exact neutral tok4 PCA-256 across all 5 depths (identical to T0b!)
            fit_seqs = [PB._encode_native_raw(tok, t, max_len=MAX_LEN_PCA) for t in fit_texts]
            fit_seqs = [s for s in fit_seqs if len(s) >= 8]
            uniq_li = sorted(set(d2li.values()))
            li_to_ds: dict[int, list[int]] = {}
            for d, li in d2li.items():
                li_to_ds.setdefault(li, []).append(d)

            X_tok4 = {d: np.zeros((len(fit_seqs) * 4, d_model), dtype=np.float32) for d in DEPTHS_5}
            cap: dict[int, Any] = {}
            hooks = []
            for li in uniq_li:
                def _mk(idx: int):
                    def _hk(_m, _i, out):
                        cap[idx] = (out[0] if isinstance(out, tuple) else out).detach()
                    return _hk
                hooks.append(layers[li].register_forward_hook(_mk(li)))

            order = sorted(range(len(fit_seqs)), key=lambda i: len(fit_seqs[i]), reverse=True)
            bs_pca = 16 if d_model <= 2560 else 8
            try:
                with torch.inference_mode():
                    for st in range(0, len(fit_seqs), bs_pca):
                        bi_list = order[st : st + bs_pca]
                        mb = max(len(fit_seqs[i]) for i in bi_list)
                        inp = torch.full((len(bi_list), mb), int(pad_id), dtype=torch.long, device="cuda:0")
                        attn = torch.zeros((len(bi_list), mb), dtype=torch.long, device="cuda:0")
                        for bi, oi in enumerate(bi_list):
                            s = fit_seqs[oi]
                            inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device="cuda:0")
                            attn[bi, : len(s)] = 1
                        cap.clear()
                        _ = model(input_ids=inp, attention_mask=attn, use_cache=False)
                        for li in uniq_li:
                            H = cap[li].float().cpu().numpy()
                            for bi, oi in enumerate(bi_list):
                                pts = tok4_positions(len(fit_seqs[oi]))
                                for pi, ppos in enumerate(pts):
                                    for d in li_to_ds[li]:
                                        X_tok4[d][oi * 4 + pi] = H[bi, ppos, :]
            finally:
                for h in hooks:
                    h.remove()

            pca_by_d = {d: fit_pca_256(X_tok4[d], 256) for d in DEPTHS_5}
            del X_tok4
            gc.collect()
            print(f"  [{mk}] PCA-256 tok4 fitted in {time.time()-t0_m:.1f}s (L={n_layers}, d={d_model})", flush=True)

            # 2. Select N_EVAL_PASSAGES disjoint held-out passages with length >= 48 (so t_pos = L - 18 >= 30 and 16 tokens follow!)
            eval_seqs = []
            for t in eval_cand_texts:
                s = PB._encode_native_raw(tok, t, max_len=MAX_LEN_EVAL)
                if len(s) >= 48:
                    eval_seqs.append(s)
                if len(eval_seqs) >= N_EVAL_PASSAGES:
                    break
            assert len(eval_seqs) == N_EVAL_PASSAGES, f"Only found {len(eval_seqs)} eval passages >= 48 tok"
            rng_b = np.random.default_rng(SEED_MP + 100)
            boot_idx = rng_b.integers(0, N_EVAL_PASSAGES, size=(N_BOOT, N_EVAL_PASSAGES))

            # Precompute untouched baseline log-probs & probs at positions `t_pos .. t_pos + 16` (17 positions!)
            # CRITICAL: run baseline at the EXACT SAME batch size `N_DIRS_PER_ARM` as the pushed forward passes
            # (with zero-push hook parity verified below) so cuBLAS bf16 kernel selection matches bit-for-bit
            # and zero-push KL is identically 0.0000000 at every offset h=0..16!
            base_cache = []
            with torch.inference_mode():
                for ids in eval_seqs:
                    inp_1 = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                    inp_b = inp_1.expand(N_DIRS_PER_ARM, -1).contiguous()
                    t_pos = len(ids) - (MAX_OFFSET_H + 2)  # guarantees t_pos + 16 < len(ids)
                    lg = model(input_ids=inp_b, use_cache=False).logits[0, t_pos : t_pos + MAX_OFFSET_H + 1, :].float()
                    lp = F.log_softmax(lg, dim=-1)
                    p = lp.exp()
                    top64 = torch.topk(lg, k=64, dim=-1).indices  # [17, 64]
                    base_cache.append((inp_1, t_pos, p.cpu(), lp.cpu(), lg.gather(-1, top64).cpu(), top64.cpu()))

            # 3. For each depth, inject equal-L2 perturbations strictly at `t_pos` and measure KL across h = 0..16!
            by_depth: dict[str, Any] = {}
            for d in DEPTHS_5:
                td = time.time()
                li = d2li[d]
                V_256, evals_256, rms_h = pca_by_d[d]
                eps = float(EPS_REL * rms_h)
                U_in, U_orth, U_vw = sample_push_directions(V_256, evals_256, N_DIRS_PER_ARM, SEED_MP + d * 17)
                arms_U = {
                    "inside_pca256_iso": torch.tensor(U_in * eps, dtype=torch.float32, device="cuda:0"),
                    "orth_pca256_iso": torch.tensor(U_orth * eps, dtype=torch.float32, device="cuda:0"),
                    "inside_pca256_varw": torch.tensor(U_vw * eps, dtype=torch.float32, device="cuda:0"),
                }

                # Mandatory zero-push parity guard at this depth on passage 0 (must have KL == 0.0 across h=0..16!)
                inp0_b = base_cache[0][0].expand(N_DIRS_PER_ARM, -1).contiguous()
                t0_pos = base_cache[0][1]
                p0_b = base_cache[0][2].to("cuda:0")
                lp0_b = base_cache[0][3].to("cuda:0")
                Z_zero = torch.zeros((N_DIRS_PER_ARM, d_model), dtype=torch.float32, device="cuda:0")
                def _inj_zero(_m, _i, out):
                    is_t = isinstance(out, tuple)
                    h = (out[0] if is_t else out).clone()
                    h[:, t0_pos, :] = (h[:, t0_pos, :].float() + Z_zero).to(h.dtype)
                    return (h,) + out[1:] if is_t else h
                hh_z = layers[li].register_forward_hook(_inj_zero)
                try:
                    with torch.inference_mode():
                        lg_z = model(input_ids=inp0_b, use_cache=False).logits[:, t0_pos : t0_pos + MAX_OFFSET_H + 1, :].float()
                        lp_z = F.log_softmax(lg_z, dim=-1)
                        zero_kl_max = float(torch.clamp((p0_b.unsqueeze(0) * (lp0_b.unsqueeze(0) - lp_z)).sum(dim=-1), min=0.0).max().item())
                finally:
                    hh_z.remove()
                assert zero_kl_max < 1e-5, f"Zero-push KL parity failed on {mk} d{d}: max_kl={zero_kl_max:.3e}"

                # Shape [N_EVAL_PASSAGES, 17] per arm: mean over M=8 directions of KL(p_base || p_push) at offset h=0..16
                kl_by_arm = {k: np.zeros((N_EVAL_PASSAGES, MAX_OFFSET_H + 1), dtype=np.float64) for k in arms_U}
                l2_by_arm = {k: np.zeros((N_EVAL_PASSAGES, MAX_OFFSET_H + 1), dtype=np.float64) for k in arms_U}

                for pi, (inp_1, t_pos, p_base_cpu, lp_base_cpu, lg64_base_cpu, top64_cpu) in enumerate(base_cache):
                    inp_b = inp_1.expand(N_DIRS_PER_ARM, -1).contiguous()
                    p_b = p_base_cpu.to("cuda:0")        # [17, V]
                    lp_b = lp_base_cpu.to("cuda:0")      # [17, V]
                    lg64_b = lg64_base_cpu.to("cuda:0")  # [17, 64]
                    t64_b = top64_cpu.to("cuda:0").unsqueeze(0).expand(N_DIRS_PER_ARM, -1, -1)

                    for aname, D_t in arms_U.items():
                        def _inj(_m, _i, out):
                            is_t = isinstance(out, tuple)
                            h = (out[0] if is_t else out).clone()
                            h[:, t_pos, :] = (h[:, t_pos, :].float() + D_t).to(h.dtype)
                            return (h,) + out[1:] if is_t else h
                        hh = layers[li].register_forward_hook(_inj)
                        try:
                            with torch.inference_mode():
                                lg_p = model(input_ids=inp_b, use_cache=False).logits[:, t_pos : t_pos + MAX_OFFSET_H + 1, :].float()
                                lp_p = F.log_softmax(lg_p, dim=-1)
                                # Exact forward KL(p_base || p_push) = sum_v p_base * (lp_base - lp_push)
                                kl_pos = torch.clamp((p_b.unsqueeze(0) * (lp_b.unsqueeze(0) - lp_p)).sum(dim=-1), min=0.0)  # [M, 17]
                                lg64_p = lg_p.gather(-1, t64_b)
                                l2_pos = torch.linalg.norm(lg64_p - lg64_b.unsqueeze(0), dim=-1)  # [M, 17]
                                kl_by_arm[aname][pi] = kl_pos.mean(dim=0).cpu().numpy()
                                l2_by_arm[aname][pi] = l2_pos.mean(dim=0).cpu().numpy()
                        finally:
                            hh.remove()

                # Summarize same-position (h=0), strictly-ahead summed KL (H=1,4,8,16), cumulative KL, and per-offset decay!
                same_pos_iso = paired_ratio_boot_ci95(kl_by_arm["inside_pca256_iso"][:, 0], kl_by_arm["orth_pca256_iso"][:, 0], boot_idx)
                same_pos_vw = paired_ratio_boot_ci95(kl_by_arm["inside_pca256_varw"][:, 0], kl_by_arm["orth_pca256_iso"][:, 0], boot_idx)

                ahead_iso, ahead_vw, cum_iso, ahead_l2_iso = {}, {}, {}, {}
                for H in HORIZONS:
                    # Strictly later positions: t_pos + 1 .. t_pos + H
                    a_in = kl_by_arm["inside_pca256_iso"][:, 1 : H + 1].sum(axis=1)
                    a_or = kl_by_arm["orth_pca256_iso"][:, 1 : H + 1].sum(axis=1)
                    a_vw = kl_by_arm["inside_pca256_varw"][:, 1 : H + 1].sum(axis=1)
                    ahead_iso[f"next_{H}_ahead"] = paired_ratio_boot_ci95(a_in, a_or, boot_idx)
                    ahead_vw[f"next_{H}_ahead"] = paired_ratio_boot_ci95(a_vw, a_or, boot_idx)

                    # Cumulative including pushed position: t_pos .. t_pos + H - 1
                    c_in = kl_by_arm["inside_pca256_iso"][:, 0:H].sum(axis=1)
                    c_or = kl_by_arm["orth_pca256_iso"][:, 0:H].sum(axis=1)
                    cum_iso[f"cum_{H}_incl_h0"] = paired_ratio_boot_ci95(c_in, c_or, boot_idx)

                    # Top-64 logit L2 strictly ahead
                    l2_in = l2_by_arm["inside_pca256_iso"][:, 1 : H + 1].mean(axis=1)
                    l2_or = l2_by_arm["orth_pca256_iso"][:, 1 : H + 1].mean(axis=1)
                    ahead_l2_iso[f"next_{H}_ahead"] = paired_ratio_boot_ci95(l2_in, l2_or, boot_idx)

                per_offset = {}
                for h in range(MAX_OFFSET_H + 1):
                    m_in = float(kl_by_arm["inside_pca256_iso"][:, h].mean())
                    m_or = float(kl_by_arm["orth_pca256_iso"][:, h].mean())
                    m_vw = float(kl_by_arm["inside_pca256_varw"][:, h].mean())
                    r_h = None if (m_in < 1e-12 and m_or < 1e-12) else round(m_in / max(1e-15, m_or), 4)
                    r_vw = None if (m_vw < 1e-12 and m_or < 1e-12) else round(m_vw / max(1e-15, m_or), 4)
                    per_offset[f"h{h}"] = {
                        "in_iso_kl": round(m_in, 9),
                        "orth_iso_kl": round(m_or, 9),
                        "in_varw_kl": round(m_vw, 9),
                        "ratio_iso": r_h,
                        "ratio_varw": r_vw,
                    }

                triggers_4_16_iso = any(ahead_iso[f"next_{H}_ahead"]["clears_1p5x_point"] for H in (4, 8, 16))
                triggers_4_16_ci95 = any(ahead_iso[f"next_{H}_ahead"]["clears_1p5x_ci95_lower"] for H in (4, 8, 16))
                triggers_4_16_vw = any(ahead_vw[f"next_{H}_ahead"]["clears_1p5x_point"] for H in (4, 8, 16))

                by_depth[f"d{d}"] = {
                    "layer_idx": int(li),
                    "rms_h": round(rms_h, 4),
                    "eps_l2": round(eps, 5),
                    "zero_push_kl_max": float(zero_kl_max),
                    "same_pos_h0_iso": same_pos_iso,
                    "same_pos_h0_varw": same_pos_vw,
                    "PRIMARY_sum_kl_strictly_ahead_iso": ahead_iso,
                    "SECONDARY_sum_kl_strictly_ahead_varw": ahead_vw,
                    "COMPANION_sum_kl_cumulative_incl_h0_iso": cum_iso,
                    "COMPANION_mean_top64_logit_l2_ahead_iso": ahead_l2_iso,
                    "per_offset_kl_h0_to_h16": per_offset,
                    "reading_forward_carry_triggered_iso_point_4_16": triggers_4_16_iso,
                    "reading_forward_carry_triggered_iso_ci95_4_16": triggers_4_16_ci95,
                    "reading_forward_carry_triggered_varw_point_4_16": triggers_4_16_vw,
                }
                def _fr(rec: dict[str, Any]) -> str:
                    v = rec["ratio_in_over_orth"]
                    return "ZERO" if v is None else f"{v:.2f}x"
                print(
                    f"  [T0b_MP:{mk:16s}:d{d:02d}] zeroKL={zero_kl_max:.1e} | KL ratio in/orth (iso): h0={_fr(same_pos_iso)} | "
                    f"+1={_fr(ahead_iso['next_1_ahead'])} "
                    f"+4={_fr(ahead_iso['next_4_ahead'])} "
                    f"+8={_fr(ahead_iso['next_8_ahead'])} "
                    f"+16={_fr(ahead_iso['next_16_ahead'])} "
                    f"(varw +16={_fr(ahead_vw['next_16_ahead'])}) [{time.time()-td:.1f}s]",
                    flush=True,
                )

            report["models"][mk] = {
                "hf_id": repo_id,
                "hf_revision_sha": rev,
                "n_layers": n_layers,
                "d_model": d_model,
                "n_eval_passages": len(eval_seqs),
                "by_depth": by_depth,
                "elapsed_sec": round(time.time() - t0_m, 2),
            }
            out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            _sync_file(out_json, sync_dir)
        finally:
            model = tok = layers = emb_layer = None
            gc.collect()
            torch.cuda.empty_cache()
            if args.clear_cache:
                _clear_hf_cache_repo(repo_id)

    report["status"] = "EXPLORATORY_HUB_T0B_MULTIPOS_JVP_COMPLETE"
    report["total_elapsed_sec"] = round(time.time() - t0_all, 2)
    report["total_gpu_hours"] = round(report["total_elapsed_sec"] / 3600.0, 4)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _sync_file(out_json, sync_dir)
    flag = out_dir / "HUB_T0B_MULTIPOS_COMPLETE.flag"
    flag.write_text("OK\n", encoding="utf-8")
    _sync_file(flag, sync_dir)
    print(f"\n[T0B_MULTIPOS_DONE] total_gpu_hours={report['total_gpu_hours']:.4f}", flush=True)


def run_self_test() -> None:
    print("=== Running T0b Multi-Position Forward-Carry JVP --mode self_test (CPU only) ===")
    rng = np.random.default_rng(SEED_MP)
    X = rng.standard_normal((200, 64))
    V, ev, rms = fit_pca_256(X, 16)
    U_in, U_orth, U_vw = sample_push_directions(V, ev, 8, 7)
    # Verify exact unit norms and exact orthogonality to V for U_orth, exact inclusion for U_in & U_vw!
    assert np.allclose(np.linalg.norm(U_in, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(U_orth, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(U_vw, axis=1), 1.0, atol=1e-5)
    assert float(np.max(np.abs(U_orth @ V))) < 1e-5
    assert float(np.max(np.abs((U_in @ V) @ V.T - U_in))) < 1e-5
    assert float(np.max(np.abs((U_vw @ V) @ V.T - U_vw))) < 1e-5

    # Verify paired bootstrap ratio detects 2.0x forward carry cleanly
    boot_i = rng.integers(0, 32, size=(1000, 32))
    a = np.full(32, 0.020) + rng.normal(0, 0.001, 32)
    b = np.full(32, 0.010) + rng.normal(0, 0.001, 32)
    res = paired_ratio_boot_ci95(a, b, boot_i)
    assert res["clears_1p5x_point"] and res["clears_1p5x_ci95_lower"] and 1.8 < res["ratio_in_over_orth"] < 2.2, res
    print(f"  [PASS] Subspace orthogonality & paired ratio bootstrap verified (ratio={res['ratio_in_over_orth']:.3f}x, ci95={res['ratio_ci95']})")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="T0b Multi-Position Forward-Carry JVP Scope Check")
    ap.add_argument("--mode", required=True, choices=("self_test", "run"))
    ap.add_argument("--passages-jsonl", type=Path, default=Path("/tmp/passages.jsonl"))
    ap.add_argument("--models", type=str, default="")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/t0b_multipos_out"))
    ap.add_argument("--sync-dir", type=Path, default=None)
    ap.add_argument("--resume-json", type=Path, default=None)
    ap.add_argument("--clear-cache", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
