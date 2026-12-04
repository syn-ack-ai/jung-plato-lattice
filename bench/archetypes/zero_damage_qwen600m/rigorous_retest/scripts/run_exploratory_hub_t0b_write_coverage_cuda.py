#!/usr/bin/env python3
"""
Pre-Registered Exploratory Universal Edit Hub — T0b: Write-Side Coverage (Review Step 0).

Authority: Author's Reply (2026-12-04 ~15:50 PT), Section D (T0b) & Section F.
Pre-committed STRICTLY BEFORE running. Base checkpoints only (bf16, TF32 OFF, native BOS).
Zero training. Zero Mac jobs. Zero paper/ edits.

Question (Review Step 0 / Fable 5.2):
  A variance-PCA hub ranks directions by activation variance, whereas a causal edit acts ONLY
  through directions B's downstream layers actually read (the output Jacobian). At each candidate
  write depth (15, 30, 50, 70, 85%) and hub width k in (64, 128, 256, 512, 1024), what share of
  B's output-sensitive directions on held-out text lies inside the subspace span(V_k) that the
  hub can write?

Protocol (5 independent bf16 base families, strictly disjoint fit/eval passages from passages.jsonl):
  - Models: `qwen3_0p6b_base` (T2 ladder recipient), `gemma4_e4b_base`, `mistral7b_base`,
    `olmo3_7b_base`, `llama31_8b_base` (T1/T4 cross-family recipients).
  - Hub write subspace V_k: fitted via centered PCA strictly on `tok4` (25/50/75/100%, NEVER pos0)
    of `1,000` train passages (`seed=202612040`, `4,000` token states), capturing activation variance
    share `activation_var_share_k`.
  - Output-sensitivity measurements on `N = 48` strictly held-out test passages at the final
    pre-next-token position `t = T - 2` (predicting true next token `x_{T-1}`):
      1. Next-token NLL gradient (`g_nll = d(-log p(y*))/dh`): fraction of squared norm in span(V_k).
      2. Top-8 predicted-token centered logit Jacobian (`J_top8`): fraction of Frobenius energy in span(V_k).
      3. Top-64 logit Hutchinson VJP sketch (`Q = 16` Rademacher probes `v_q = J_top64^T u_q`):
         unbiased Frobenius energy share `||J_top64 V_k||_F^2 / ||J_top64||_F^2`.
      4. Direct forward-pass finite-difference JVP verification (`eps = 0.01 * ||h||_2`):
         mean `||Delta logits_top64||_2` and `KL(p_base || p_pert)` for random equal-norm unit
         perturbations strictly inside `span(V_k)` vs. strictly orthogonal `V_k^perp` (at k=256).
  - Benchmarks reported beside every coverage figure:
      * Isotropic random-subspace baseline `k / d_model` (chance coverage).
      * Activation variance share retained by `V_k` (`activation_var_share_k`).
      * Ratio `coverage / (k / d_model)` (enrichment over random subspace) and `coverage / act_var_share`
        (whether downstream layers preferentially read loud vs. quiet directions).
  - Privacy Firewall: ZERO passage text stored in JSON or stdout.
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

EXPECTED_PASSAGES_SHA256 = "bddc080b0e4c9084f34924135c3af6877584f178f1e6c2c4d33af74a6d160c60"
DEPTHS_5 = (15, 30, 50, 70, 85)
WIDTHS_K = (64, 128, 256, 512, 1024)
TOK4_FRACS = (0.25, 0.50, 0.75, 1.00)
MAX_LEN = 384
N_FIT_PASSAGES = 1000
N_EVAL_PASSAGES = 48
N_HUTCH_PROBES = 16
N_TOP_LOGITS_EXACT = 8
N_TOP_LOGITS_SKETCH = 64
N_JVP_DIRS = 8
JVP_EPS_FRAC = 0.01
SEED_SPLIT = 202612040
SEED_PROBES = 202612048

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen3_0p6b_base": {"hf_id": "Qwen/Qwen3-0.6B-Base"},
    "gemma4_e4b_base": {"hf_id": "google/gemma-4-E4B"},
    "mistral7b_base": {"hf_id": "mistralai/Mistral-7B-v0.3"},
    "olmo3_7b_base": {"hf_id": "allenai/Olmo-3-1025-7B"},
    "llama31_8b_base": {"hf_id": "meta-llama/Llama-3.1-8B"},
}
ALL_5_MODELS = tuple(MODEL_SPECS.keys())


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def fit_pca_basis(X: np.ndarray, max_k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (mu [1, d], V [d, k_eff], evals_desc [k_eff], total_var)."""
    Xd = np.asarray(X, dtype=np.float64)
    mu = Xd.mean(axis=0, keepdims=True)
    Xc = Xd - mu
    n, p = Xc.shape
    k_eff = min(int(max_k), n - 1, p)
    if p <= n:
        cov = (Xc.T @ Xc) / float(n)
        vals, vecs = np.linalg.eigh(cov)
        idx = np.argsort(vals)[::-1]
        vals = np.maximum(vals[idx], 0.0)
        V = vecs[:, idx[:k_eff]]
        tot = float(vals.sum())
        return mu, V, vals[:k_eff] / max(1e-30, tot)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    vals = (S ** 2) / float(n)
    tot = float(vals.sum())
    return mu, Vt[:k_eff].T, vals[:k_eff] / max(1e-30, tot)


def subspace_energy_shares(vecs: np.ndarray, V_full: np.ndarray, ks: tuple[int, ...]) -> dict[int, float]:
    """Given gradient/VJP vectors `vecs` [M, d] and orthonormal basis `V_full` [d, Kmax],
    compute exact fraction of total squared Frobenius energy inside top-k columns of V_full."""
    G = np.asarray(vecs, dtype=np.float64)
    if G.ndim == 1:
        G = G[None, :]
    tot_sq = float(np.sum(G ** 2))
    if tot_sq <= 1e-30:
        return {k: 0.0 for k in ks}
    proj = G @ V_full  # [M, Kmax]
    col_energy = np.sum(proj ** 2, axis=0)  # [Kmax]
    cum = np.cumsum(col_energy) / tot_sq
    out = {}
    for k in ks:
        ke = min(int(k), V_full.shape[1])
        out[k] = float(cum[ke - 1]) if ke >= 1 else 0.0
    return out


def bootstrap_ci95(vals: np.ndarray, n_boot: int = 2000, seed: int = SEED_PROBES) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    m = arr[idx].mean(axis=1)
    return [round(float(np.quantile(m, 0.025)), 6), round(float(np.quantile(m, 0.975)), 6)]


def tok4_positions(seq_len: int) -> list[int]:
    assert seq_len >= 4
    pts = [max(1, int(round(q * (seq_len - 1)))) for q in TOK4_FRACS]
    assert min(pts) >= 1
    return pts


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


def run_t0b_gpu(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    import extract_partb_108_109_110_111_113b_cuda as PB

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    pass_sha = sha256_file(args.passages_jsonl)
    assert pass_sha == EXPECTED_PASSAGES_SHA256, f"passages.jsonl SHA mismatch: {pass_sha}"
    rows = [json.loads(l) for l in args.passages_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 3598

    rng_sp = np.random.default_rng(SEED_SPLIT)
    perm = rng_sp.permutation(len(rows))
    fit_texts = [str(rows[int(i)]["text"]) for i in perm[:N_FIT_PASSAGES]]
    eval_texts = [str(rows[int(i)]["text"]) for i in perm[N_FIT_PASSAGES : N_FIT_PASSAGES + N_EVAL_PASSAGES]]

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir: Path | None = args.sync_dir
    out_json = out_dir / "exploratory_hub_t0b_write_coverage_report.json"

    if sync_dir is not None and (sync_dir / out_json.name).exists():
        report = json.loads((sync_dir / out_json.name).read_text(encoding="utf-8"))
    else:
        report = {
            "status": "EXPLORATORY_HUB_T0B_IN_PROGRESS",
            "authority_ref": "Author's Reply (2026-12-04 ~15:50 PT) Section D (T0b) & Section F",
            "zero_passage_text_stored": True,
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "gpu_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "tf32_matmul": False,
            "tf32_cudnn": False,
            "passages_sha256": pass_sha,
            "n_fit_passages": N_FIT_PASSAGES,
            "n_eval_passages": N_EVAL_PASSAGES,
            "depths_pct": list(DEPTHS_5),
            "widths_k": list(WIDTHS_K),
            "models": {},
        }

    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    t0_all = time.time()

    for mk in model_keys:
        assert mk in MODEL_SPECS
        if mk in report.get("models", {}):
            print(f"[SKIP] {mk} already done", flush=True)
            continue
        repo_id = MODEL_SPECS[mk]["hf_id"]
        tm0 = time.time()
        print(f"\n=== [T0b:{mk}] Loading {repo_id} (bf16, TF32 OFF) ===", flush=True)
        model = tok = layers = emb_layer = None
        try:
            model, tok, rev_sha = PB._load_model_bf16(repo_id, hf_token=hf_token)
            for p in model.parameters():
                p.requires_grad_(False)
            layers, emb_layer = PB._find_decoder_layers_and_embed(model)
            n_layers = len(layers)
            d_model = int(emb_layer.weight.shape[1])
            d2li = {d: PB._depth_to_layer_idx(n_layers, d) for d in DEPTHS_5}
            uniq_lis = sorted(set(d2li.values()))
            print(f"  [{mk}] L={n_layers} d={d_model} d2li={d2li} rev={rev_sha[:16]}", flush=True)

            # 1. Fit neutral-prose tok4 PCA subspaces strictly on N_FIT_PASSAGES (never pos0!)
            t_f = time.time()
            fit_seqs = [PB._encode_native_raw(tok, t, max_len=MAX_LEN) for t in fit_texts]
            bos_audit = PB._check_native_bos_84f_85(mk, tok, fit_seqs)
            fit_buf = {d: np.empty((N_FIT_PASSAGES * 4, d_model), dtype=np.float32) for d in DEPTHS_5}
            cap: dict[int, Any] = {}
            hooks = [
                layers[li].register_forward_hook(
                    lambda _m, _i, out, idx=li: cap.__setitem__(idx, (out[0] if isinstance(out, tuple) else out).detach())
                )
                for li in uniq_lis
            ]
            try:
                with torch.inference_mode():
                    for pi, ids in enumerate(fit_seqs):
                        pos4 = tok4_positions(len(ids))
                        inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                        cap.clear()
                        _ = PB._forward_hidden_only(model, inp, torch.ones_like(inp))
                        for d in DEPTHS_5:
                            fit_buf[d][pi * 4 : (pi + 1) * 4] = cap[d2li[d]][0, pos4].float().cpu().numpy()
            finally:
                for hh in hooks:
                    hh.remove()

            max_k = min(max(WIDTHS_K), d_model)
            V_by_d: dict[int, np.ndarray] = {}
            act_var_by_d: dict[int, dict[int, float]] = {}
            for d in DEPTHS_5:
                _, V_d, var_frac = fit_pca_basis(fit_buf[d], max_k=max_k)
                V_by_d[d] = V_d
                cum_v = np.cumsum(var_frac)
                act_var_by_d[d] = {k: float(cum_v[min(k, len(cum_v)) - 1]) for k in WIDTHS_K}
            del fit_buf
            print(
                f"  [{mk}] PCA-tok4 fit DONE ({time.time()-t_f:.1f}s) | act_var@k256="
                + " ".join(f"d{d}:{act_var_by_d[d][256]:.3f}" for d in DEPTHS_5),
                flush=True,
            )

            # 2. Held-out VJP / Hutchinson Jacobian + JVP perturbation coverage per depth
            eval_seqs = [PB._encode_native_raw(tok, t, max_len=MAX_LEN) for t in eval_texts]
            eval_seqs = [s for s in eval_seqs if len(s) >= 8]
            rng_p = np.random.default_rng(SEED_PROBES + hash(mk) % 10000)

            by_depth: dict[str, Any] = {}
            for d in DEPTHS_5:
                td = time.time()
                li = d2li[d]
                V_d = V_by_d[d]  # [d_model, Kmax]
                V_256 = V_d[:, : min(256, V_d.shape[1])]
                # Pre-generate 8 inside-V256 and 8 orthogonal-to-V256 unit vectors for JVP check
                G_rand = rng_p.standard_normal((N_JVP_DIRS, d_model))
                in_raw = (G_rand @ V_256) @ V_256.T
                in_u = in_raw / np.maximum(1e-12, np.linalg.norm(in_raw, axis=1, keepdims=True))
                out_raw = G_rand - in_raw
                out_u = out_raw / np.maximum(1e-12, np.linalg.norm(out_raw, axis=1, keepdims=True))

                per_p_nll = {k: [] for k in WIDTHS_K}
                per_p_top8 = {k: [] for k in WIDTHS_K}
                per_p_top64 = {k: [] for k in WIDTHS_K}
                jvp_in_dlog, jvp_out_dlog = [], []
                jvp_in_kl, jvp_out_kl = [], []

                for p_idx, ids in enumerate(eval_seqs):
                    inp = torch.tensor([ids[:-1]], dtype=torch.long, device="cuda:0")
                    tgt_tok = int(ids[-1])
                    t_pos = inp.shape[1] - 1

                    # First get base logits & hidden norm at (li, t_pos) without grad
                    h_norm_box = [0.0]
                    def _norm_hook(_m, _i, out):
                        h0 = out[0] if isinstance(out, tuple) else out
                        h_norm_box[0] = float(h0[0, t_pos].float().norm().item())
                    hn = layers[li].register_forward_hook(_norm_hook)
                    with torch.inference_mode():
                        base_logits = model(input_ids=inp, use_cache=False).logits[0, -1].float()
                    hn.remove()
                    base_lp = F.log_softmax(base_logits, dim=-1)
                    base_p = torch.exp(base_lp)
                    top64_idx = torch.topk(base_logits, k=N_TOP_LOGITS_SKETCH).indices
                    top8_idx = top64_idx[:N_TOP_LOGITS_EXACT]
                    base_l64 = base_logits[top64_idx]

                    # Hook injecting differentiable leaf delta at (li, t_pos)
                    delta = torch.zeros(d_model, dtype=torch.float32, device="cuda:0", requires_grad=True)
                    def _inj_hook(_m, _i, out):
                        if isinstance(out, tuple):
                            h = out[0].clone()
                            h[:, t_pos, :] = (h[:, t_pos, :].float() + delta).to(h.dtype)
                            return (h,) + out[1:]
                        h = out.clone()
                        h[:, t_pos, :] = (h[:, t_pos, :].float() + delta).to(h.dtype)
                        return h

                    hh = layers[li].register_forward_hook(_inj_hook)
                    try:
                        out_g = model(input_ids=inp, use_cache=False)
                        logits_g = out_g.logits[0, -1].float()
                        # (1) Next-token NLL gradient
                        nll_val = F.cross_entropy(logits_g.unsqueeze(0), torch.tensor([tgt_tok], device="cuda:0"))
                        g_nll = torch.autograd.grad(nll_val, delta, retain_graph=True)[0].detach().cpu().numpy()

                        # (2) Exact Top-8 centered logit Jacobian rows
                        l8 = logits_g[top8_idx]
                        l8_c = l8 - l8.mean()
                        g_top8 = []
                        for r_i in range(N_TOP_LOGITS_EXACT):
                            gr = torch.autograd.grad(l8_c[r_i], delta, retain_graph=True)[0].detach().cpu().numpy()
                            g_top8.append(gr)
                        g_top8_arr = np.stack(g_top8, axis=0)

                        # (3) Hutchinson VJP sketch on Top-64 centered logits (Q = 16 Rademacher probes)
                        l64 = logits_g[top64_idx]
                        l64_c = l64 - l64.mean()
                        rad = torch.tensor(
                            rng_p.choice([-1.0, 1.0], size=(N_HUTCH_PROBES, N_TOP_LOGITS_SKETCH)),
                            dtype=torch.float32, device="cuda:0",
                        )
                        g_top64 = []
                        for q_i in range(N_HUTCH_PROBES):
                            sc_q = torch.dot(rad[q_i], l64_c)
                            gq = torch.autograd.grad(sc_q, delta, retain_graph=(q_i < N_HUTCH_PROBES - 1))[0].detach().cpu().numpy()
                            g_top64.append(gq)
                        g_top64_arr = np.stack(g_top64, axis=0)
                    finally:
                        hh.remove()
                        del out_g, logits_g, delta

                    sh_nll = subspace_energy_shares(g_nll, V_d, WIDTHS_K)
                    sh_t8 = subspace_energy_shares(g_top8_arr, V_d, WIDTHS_K)
                    sh_t64 = subspace_energy_shares(g_top64_arr, V_d, WIDTHS_K)
                    for k in WIDTHS_K:
                        per_p_nll[k].append(sh_nll[k])
                        per_p_top8[k].append(sh_t8[k])
                        per_p_top64[k].append(sh_t64[k])

                    # (4) Direct forward-pass JVP verification on first 16 eval passages (in V_256 vs orth V_256)
                    if p_idx < 16 and d_model > 256:
                        eps = JVP_EPS_FRAC * max(1e-6, h_norm_box[0])
                        for bank, dl_acc, kl_acc in ((in_u, jvp_in_dlog, jvp_in_kl), (out_u, jvp_out_dlog, jvp_out_kl)):
                            dlogs, kls = [], []
                            for ui in range(N_JVP_DIRS):
                                v_t = torch.tensor(bank[ui] * eps, dtype=torch.float32, device="cuda:0")
                                def _p_hook(_m, _i, out, vt=v_t):
                                    if isinstance(out, tuple):
                                        h = out[0].clone()
                                        h[:, t_pos, :] = (h[:, t_pos, :].float() + vt).to(h.dtype)
                                        return (h,) + out[1:]
                                    h = out.clone()
                                    h[:, t_pos, :] = (h[:, t_pos, :].float() + vt).to(h.dtype)
                                    return h
                                hp = layers[li].register_forward_hook(_p_hook)
                                with torch.inference_mode():
                                    pl = model(input_ids=inp, use_cache=False).logits[0, -1].float()
                                hp.remove()
                                dlogs.append(float(torch.norm(pl[top64_idx] - base_l64).item()))
                                plp = F.log_softmax(pl, dim=-1)
                                kls.append(max(0.0, float(torch.sum(base_p * (base_lp - plp)).item())))
                            dl_acc.append(float(np.mean(dlogs)))
                            kl_acc.append(float(np.mean(kls)))

                by_k: dict[str, Any] = {}
                for k in WIDTHS_K:
                    rand_floor = min(1.0, float(k) / float(d_model))
                    m_nll = float(np.mean(per_p_nll[k]))
                    m_t8 = float(np.mean(per_p_top8[k]))
                    m_t64 = float(np.mean(per_p_top64[k]))
                    av = act_var_by_d[d][k]
                    by_k[f"k{k}"] = {
                        "k_eff": min(k, d_model),
                        "random_subspace_floor": round(rand_floor, 6),
                        "activation_var_share": round(av, 6),
                        "nll_grad_coverage_mean": round(m_nll, 6),
                        "nll_grad_coverage_ci95": bootstrap_ci95(np.array(per_p_nll[k])),
                        "top8_jac_coverage_mean": round(m_t8, 6),
                        "top8_jac_coverage_ci95": bootstrap_ci95(np.array(per_p_top8[k])),
                        "top64_hutch_jac_coverage_mean": round(m_t64, 6),
                        "top64_hutch_jac_coverage_ci95": bootstrap_ci95(np.array(per_p_top64[k])),
                        "enrichment_top64_vs_random": round(m_t64 / max(1e-12, rand_floor), 4),
                        "ratio_top64_vs_act_var_share": round(m_t64 / max(1e-12, av), 4),
                    }
                jvp_check = {
                    "n_passages": len(jvp_in_dlog),
                    "k": min(256, d_model),
                    "inside_v256_mean_delta_logits64": round(float(np.mean(jvp_in_dlog)), 6) if jvp_in_dlog else None,
                    "orth_v256_mean_delta_logits64": round(float(np.mean(jvp_out_dlog)), 6) if jvp_out_dlog else None,
                    "ratio_in_vs_out_delta_logits64": round(float(np.mean(jvp_in_dlog) / max(1e-12, np.mean(jvp_out_dlog))), 4) if jvp_in_dlog else None,
                    "inside_v256_mean_kl_nats": round(float(np.mean(jvp_in_kl)), 6) if jvp_in_kl else None,
                    "orth_v256_mean_kl_nats": round(float(np.mean(jvp_out_kl)), 6) if jvp_out_kl else None,
                    "ratio_in_vs_out_kl": round(float(np.mean(jvp_in_kl) / max(1e-12, np.mean(jvp_out_kl))), 4) if jvp_in_kl else None,
                }
                by_depth[f"d{d}"] = {"layer_idx": int(li), "by_k": by_k, "jvp_forward_check_k256": jvp_check}
                c256 = by_k["k256"]
                c512 = by_k["k512"]
                print(
                    f"  [T0b:{mk:16s}:d{d:2d}] k256: actVar={c256['activation_var_share']:.3f} "
                    f"top64Jac={c256['top64_hutch_jac_coverage_mean']:.3f} (rand={c256['random_subspace_floor']:.3f}, "
                    f"enrich={c256['enrichment_top64_vs_random']:.2f}x) nllG={c256['nll_grad_coverage_mean']:.3f} "
                    f"jvp_in/out={jvp_check['ratio_in_vs_out_delta_logits64']} | "
                    f"k512: top64Jac={c512['top64_hutch_jac_coverage_mean']:.3f} ({time.time()-td:.1f}s)",
                    flush=True,
                )

            report["models"][mk] = {
                "hf_id": repo_id,
                "hf_revision_sha": rev_sha,
                "bos_audit": bos_audit,
                "n_layers": n_layers,
                "d_model": d_model,
                "n_eval_passages_used": len(eval_seqs),
                "by_depth": by_depth,
                "elapsed_sec": round(time.time() - tm0, 2),
            }
        finally:
            model = tok = layers = emb_layer = None
            gc.collect()
            torch.cuda.empty_cache()
            if args.clear_cache:
                _clear_hf_cache_repo(repo_id)

        report["total_elapsed_sec"] = round(time.time() - t0_all, 2)
        report["total_gpu_hours"] = round(report["total_elapsed_sec"] / 3600.0, 4)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        _sync_file(out_json, sync_dir)

    report["status"] = "EXPLORATORY_HUB_T0B_WRITE_COVERAGE_COMPLETE"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _sync_file(out_json, sync_dir)
    flag_p = out_dir / "HUB_T0B_COMPLETE.flag"
    flag_p.write_text("OK\n", encoding="utf-8")
    _sync_file(flag_p, sync_dir)
    print(f"\n[T0B_DONE] total_gpu_hours={report['total_gpu_hours']:.4f}", flush=True)


def run_self_test() -> None:
    print("=== Running T0b --mode self_test (CPU only, zero GPU) ===")
    rng = np.random.default_rng(202612046)
    d = 64
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    # Top-16 activation directions have 10x larger std than bottom-48
    scales = np.array([10.0] * 16 + [1.0] * 48)
    X = (rng.standard_normal((400, d)) * scales[None, :]) @ Q.T
    _, V, var_frac = fit_pca_basis(X, max_k=32)
    assert float(np.sum(var_frac[:16])) > 0.90

    # Case A: output Jacobian reads strictly inside top-16 activation subspace -> coverage ~1.0 at k=16
    J_in = rng.standard_normal((8, 16)) @ Q[:, :16].T
    sh_in = subspace_energy_shares(J_in, V, (8, 16, 32))
    assert sh_in[16] > 0.99, sh_in

    # Case B: output Jacobian reads strictly orthogonal bottom-16 subspace -> coverage ~0.0 at k=16
    J_out = rng.standard_normal((8, 16)) @ Q[:, 48:].T
    sh_out = subspace_energy_shares(J_out, V, (8, 16, 32))
    assert sh_out[16] < 0.01, sh_out

    # Case C: isotropic random Jacobian -> coverage ~ k/d = 16/64 = 0.25
    J_iso = rng.standard_normal((200, d))
    sh_iso = subspace_energy_shares(J_iso, V, (16, 32))
    assert abs(sh_iso[16] - 0.25) < 0.05 and abs(sh_iso[32] - 0.50) < 0.05, sh_iso

    print(f"  [PASS] VJP subspace energy recovery verified (aligned={sh_in[16]:.4f}, orth={sh_out[16]:.4f}, iso={sh_iso[16]:.4f})")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    ap = argparse.ArgumentParser(description="Universal Edit Hub T0b: Write-Side Coverage (VJP + JVP, bf16, TF32 OFF)")
    ap.add_argument("--mode", required=True, choices=("self_test", "run"))
    ap.add_argument("--models", type=str, default=",".join(ALL_5_MODELS))
    ap.add_argument("--passages-jsonl", type=Path, default=repo_root / "bench" / "archetypes" / "fluent" / "plato" / "passages.jsonl")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/hub_t0b_out"))
    ap.add_argument("--sync-dir", type=Path, default=None)
    ap.add_argument("--clear-cache", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_t0b_gpu(args)


if __name__ == "__main__":
    main()
