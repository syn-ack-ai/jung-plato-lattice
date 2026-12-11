#!/usr/bin/env python3
"""
Pre-Committed Exploratory — Author's Reply (2026-12-04 ~19:25 PT real time), Point 2:
  `T4` Write-Basis Rerun at Fixed `d50 -> d50 (L16)` on Task-Competent Pair
  `gemma4_e4b_base -> qwen35_9b_base`, Comparing:
    - `write_pca256` (baseline variance PCA-256)
    - `write_pca512` (variance PCA-512)
    - `write_jac256` (raw unweighted Top-64 Jacobian right singular vectors, k=256)
    - `write_fc256`  (Design Note Option A: Fisher-Covariance write basis
                      `W_fc = U_top256`, the exact top-256 orthonormal eigenvectors of
                      `Sigma_h^{1/2} G_J Sigma_h^{1/2}` via thin SVD of `J_mat @ Sigma_h^{1/2}`,
                      built from the exact same VJP matrix `J_mat` and cached covariance `Sigma_h`!)
  Evaluated beside `recipient_native`, `direct_pairwise`, `shuffled_correspondence`,
  `rand_pca_16` null, and exact held-out neutral KL (`N = 64` neutral passages) at EVERY dose
  `alphas = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0)`. Also logs a free forward-pass
  subspace-projection KL diagnostic on `L16` comparing the 4 write bases directly.

Locked Reading (Author's Reply 2026-12-04 ~19:25 PT real time, Point 2, verbatim):
  `"the write basis is the bottleneck"` iff a basis (`write_pca512`, `write_jac256`, or
  `write_fc256`) beats `write_pca256` by paired 95% CI `> 0` at matched dose with `KL <= 0.05`.

STATUS: EXPLORATORY_PRECOMMITTED_STRICTLY_BEFORE_RUN.
Forward passes only (`bf16`, TF32 OFF, native BOS, strict `bs=1`, zero training, zero `paper/` edits).
Privacy Firewall: ZERO story/passage text or absolute paths stored.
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

import run_exploratory_hub_write_basis_t3_t4_cuda as WB

SRC_MODEL = "gemma4_e4b_base"
TGT_MODEL = "qwen35_9b_base"
D_FIXED = 50
KL_BUDGET_NATS = 0.05
N_JAC_PASSAGES = WB.N_JAC_PASSAGES
N_HUTCH_PROBES = WB.N_HUTCH_PROBES
N_TOP_LOGITS_SKETCH = WB.N_TOP_LOGITS_SKETCH
MAX_LEN_JAC = WB.MAX_LEN_JAC
SEED_D50 = 202612048


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / max(1e-12, float(np.linalg.norm(v)))


def _sync_file(src: Path, dst_dir: Path | None) -> None:
    if dst_dir is None:
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst_dir / src.name)
    print(f"[SYNC] {src.name} -> {dst_dir / src.name}", flush=True)


def build_fisher_covariance_write_basis(
    X_cal: np.ndarray, J_mat: np.ndarray, k_out: int = 256, ridge_rel: float = 1e-4
) -> tuple[np.ndarray, dict[str, Any]]:
    """Design Note Option A exact orthonormal write basis:
    Given calibration hidden states `X_cal [N, d]` (covariance `Sigma_h`) and output-sensitivity
    VJP sketch `J_mat [M, d]` (`G_J = J_mat.T @ J_mat / M`), computes the exact top-`k_out`
    orthonormal eigenvectors `U_k` of `Sigma_h^{1/2} G_J Sigma_h^{1/2}` via thin SVD of
    `J_mat @ Sigma_h^{1/2}` (suppressing both zero-sensitivity high-variance directions and
    tiny-variance amplified-noise directions without amplifying finite-sample covariance noise!).
    """
    X = np.asarray(X_cal, dtype=np.float64)
    J = np.asarray(J_mat, dtype=np.float64)
    n, d = X.shape
    Xc = X - X.mean(axis=0, keepdims=True)
    Sigma = (Xc.T @ Xc) / max(1.0, float(n - 1))
    evals, evecs = np.linalg.eigh(Sigma)
    evals = np.maximum(evals, 0.0)
    eps = float(ridge_rel * max(1e-12, float(evals.mean())))
    sqrt_e = np.sqrt(evals + eps)
    Sigma_half = (evecs * sqrt_e[None, :]) @ evecs.T

    # Exact thin SVD of (J @ Sigma_half): right singular vectors are exact orthonormal eigenvectors of Sigma^{1/2} G_J Sigma^{1/2}!
    B = J @ Sigma_half  # [M, d]
    _, s_vals, Vt = np.linalg.svd(B, full_matrices=False)
    k_eff = min(int(k_out), Vt.shape[0], d)
    W_fc = Vt[:k_eff, :].T  # [d, k_eff], exact orthonormal columns W_fc^T W_fc = I_k!

    tot_kl = float(np.sum(s_vals ** 2))
    cap_kl = float(np.sum(s_vals[:k_eff] ** 2)) / max(1e-12, tot_kl)
    meta = {
        "k_eff": int(k_eff),
        "ridge_rel": ridge_rel,
        "fc_kl_energy_captured_by_top_k": round(cap_kl, 5),
        "top5_fc_svals": [round(float(x), 4) for x in s_vals[:5]],
    }
    return W_fc, meta


def extract_vjp_matrix_d50(
    model, layers, tok, PB: Any, neut_texts: list[str], layer_idx: int, d_model: int, seed: int = SEED_D50
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract raw Top-64 centered-logit Rademacher VJP matrix `J_mat [M, d_model]` at `layer_idx`
    (exact T0b / WB methodology, strictly label-free neutral passages)."""
    import torch

    t0 = time.time()
    rng = np.random.default_rng(seed)
    seqs = [PB._encode_native_raw(tok, t, max_len=MAX_LEN_JAC) for t in neut_texts[:N_JAC_PASSAGES]]
    seqs = [s for s in seqs if len(s) >= 8]
    vjp_rows = []

    for ids in seqs:
        inp = torch.tensor([ids[:-1]], dtype=torch.long, device="cuda:0")
        t_pos = inp.shape[1] - 1
        with torch.inference_mode():
            base_logits = model(input_ids=inp, use_cache=False).logits[0, -1].float()
        top64_idx = torch.topk(base_logits, k=N_TOP_LOGITS_SKETCH).indices

        delta = torch.zeros(d_model, dtype=torch.float32, device="cuda:0", requires_grad=True)
        def _inj_hook(_m, _i, out):
            if isinstance(out, tuple):
                h = out[0].clone()
                h[:, t_pos, :] = (h[:, t_pos, :].float() + delta).to(h.dtype)
                return (h,) + out[1:]
            h = out.clone()
            h[:, t_pos, :] = (h[:, t_pos, :].float() + delta).to(h.dtype)
            return h
        hh = layers[layer_idx].register_forward_hook(_inj_hook)
        try:
            logits_g = model(input_ids=inp, use_cache=False).logits[0, -1].float()
            l64 = logits_g[top64_idx]
            l64_c = l64 - l64.mean()
            rad = torch.tensor(
                rng.choice([-1.0, 1.0], size=(N_HUTCH_PROBES, N_TOP_LOGITS_SKETCH)),
                dtype=torch.float32, device="cuda:0",
            )
            for q_i in range(N_HUTCH_PROBES):
                sc = torch.dot(rad[q_i], l64_c)
                gq = torch.autograd.grad(sc, delta, retain_graph=(q_i < N_HUTCH_PROBES - 1))[0].detach().cpu().numpy()
                vjp_rows.append(gq / max(1e-8, float(np.linalg.norm(gq))))
        finally:
            hh.remove()
            del logits_g, delta
            torch.cuda.empty_cache()

    J_mat = np.stack(vjp_rows, axis=0).astype(np.float64)
    meta = {
        "n_passages": len(seqs),
        "n_vjp_rows": int(J_mat.shape[0]),
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_vjp_mem_allocated_gib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 4),
        "peak_vjp_mem_reserved_gib": round(float(torch.cuda.max_memory_reserved() / (1024 ** 3)), 4),
    }
    return J_mat, meta


def run_d50_rerun(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    import extract_partb_108_109_110_111_113b_cuda as PB
    import run_exploratory_hub_t4_exp241_rerun_cuda as T4

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    t4_dir: Path = args.t4_cache_dir
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir: Path | None = args.sync_dir
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    t0_all = time.time()
    bench = T4.load_t4_benchmarks(args.arch_dir, args.passages_jsonl)
    t4_rep = json.loads((t4_dir / "exploratory_hub_t4_exp241_rerun_report.json").read_text(encoding="utf-8"))
    pkey = f"{SRC_MODEL}__to__{TGT_MODEL}"
    cfg_d50_ref = t4_rep["pairs"][pkey]["configs"]["fixed_d50"]
    step_u = float(cfg_d50_ref["step_unit_l2"])

    # Load all 4 cached T4 states (ZERO re-extraction!)
    states, metas = {}, {}
    for mk in T4.ALL_4_MODELS:
        z = np.load(t4_dir / f"t4_states_{mk}.npz", allow_pickle=True)
        states[mk] = {k: z[k] for k in z.files if k != "meta_json"}
        metas[mk] = json.loads(str(z["meta_json"]))

    # Disjoint neutral passages: [0:1000]=cal, [1000:1064]=KL eval (exact T4!), [1064:1112]=Jacobian VJP!
    p_rows = [json.loads(l) for l in args.passages_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    neut_rows = [r for r in p_rows if str(r.get("domain", "")) in T4.NEUTRAL_DOMAINS]
    rng_p = np.random.default_rng(T4.SEED_T4)
    perm_p = rng_p.permutation(len(neut_rows))
    kl_neut_texts = [str(neut_rows[int(i)]["text"]).strip() for i in perm_p[T4.N_NEUT_CAL : T4.N_NEUT_CAL + T4.N_NEUT_KL]]
    jac_neut_texts = [str(neut_rows[int(i)]["text"]).strip() for i in perm_p[T4.N_NEUT_CAL + T4.N_NEUT_KL : T4.N_NEUT_CAL + T4.N_NEUT_KL + N_JAC_PASSAGES]]

    dev_sid_set = set(bench["dev_sids"])
    bm_dev_mask = np.array([str(r["setting_id"]) in dev_sid_set for r in bench["bm_rows"]], dtype=bool)

    def _swap_p2_dev(mk: str, d: int) -> np.ndarray:
        sg_u = unit(states[mk][f"sg_diff_{d}"].astype(np.float64).mean(axis=0))
        ov_u = unit(states[mk][f"ov_diff_{d}"].astype(np.float64).mean(axis=0))
        Q2 = T4.orthonormal_basis([sg_u, ov_u])
        bm_dev = states[mk][f"bm_diff_{d}"].astype(np.float64)[bm_dev_mask]
        return T4.project_out(unit(bm_dev.mean(axis=0)), Q2)

    # 1. Build FROZEN 4-family variance-PCA-256 read hub at d50 (exact match to T4 r3!)
    pcas_50, Zs_50 = {}, {}
    for m in T4.ALL_4_MODELS:
        X = states[m][f"neut_tok4_{D_FIXED}"].astype(np.float64).reshape(-1, metas[m]["d_model"])
        mu, V, rms, Z = T4.fit_pca(X, 256)
        pcas_50[m] = (mu, V, rms)
        Zs_50[m] = Z
    C_50, hmaps_50 = T4.fit_gpa_hub(Zs_50)

    u_src_dev = _swap_p2_dev(SRC_MODEL, D_FIXED)
    u_tgt_nat = _swap_p2_dev(TGT_MODEL, D_FIXED)
    u_hub = unit(hmaps_50[SRC_MODEL][2] @ (pcas_50[SRC_MODEL][1].T @ u_src_dev))

    # Direct pairwise & shuffled controls (exact T4 r3!)
    _, _, R_dir, _ = T4.fit_procrustes(Zs_50[SRC_MODEL], Zs_50[TGT_MODEL])
    w_direct = unit(pcas_50[TGT_MODEL][1] @ (R_dir @ (pcas_50[SRC_MODEL][1].T @ u_src_dev)))
    rng_sh = np.random.default_rng(T4.SEED_T4 + 909)
    sh_perm = rng_sh.permutation(len(Zs_50[SRC_MODEL]))
    _, _, R_sh, _ = T4.fit_procrustes(Zs_50[SRC_MODEL][sh_perm], Zs_50[TGT_MODEL])
    w_shuf = unit(pcas_50[TGT_MODEL][1] @ (R_sh @ (pcas_50[SRC_MODEL][1].T @ u_src_dev)))

    # 2. Load recipient qwen35_9b_base ONCE in bf16 (TF32 OFF, strict bs=1)
    repo_id = T4.MODEL_SPECS[TGT_MODEL]["hf_id"]
    print(f"=== [T4_WB_D50:{pkey}] Loading {repo_id} (bf16, TF32 OFF) ===", flush=True)
    torch.cuda.reset_peak_memory_stats()
    model, tok, _ = PB._load_model_bf16(repo_id, hf_token=hf_token)
    for p in model.parameters():
        p.requires_grad_(False)
    print(
        f"  [MEM_AFTER_LOAD] alloc={torch.cuda.memory_allocated()/(1024**3):.3f} GiB, "
        f"peak_alloc={torch.cuda.max_memory_allocated()/(1024**3):.3f} GiB, "
        f"peak_res={torch.cuda.max_memory_reserved()/(1024**3):.3f} GiB",
        flush=True,
    )
    layers, emb_layer = PB._find_decoder_layers_and_embed(model)
    n_layers = len(layers)
    d_model = int(emb_layer.weight.shape[1])
    li_50 = PB._depth_to_layer_idx(n_layers, D_FIXED)
    id_A = T4._letter_token_id(tok, "A")
    id_B = T4._letter_token_id(tok, "B")
    print(f"  Recipient {TGT_MODEL}: n_layers={n_layers}, d_model={d_model}, d50=L{li_50}", flush=True)

    # 3. Extract VJP matrix J_mat at L16 ONCE and build ALL 4 write bases!
    X_t_cal = states[TGT_MODEL][f"neut_tok4_{D_FIXED}"].astype(np.float64).reshape(-1, d_model)
    mu_t_cal = X_t_cal.mean(axis=0)
    _, W_pca256, _, _ = T4.fit_pca(X_t_cal, 256)
    _, W_pca512, _, _ = T4.fit_pca(X_t_cal, 512)

    print(f"  Extracting Top-64 VJP sketch at L{li_50} (d50) on {N_JAC_PASSAGES} disjoint neutral passages...", flush=True)
    J_mat, jac_meta = extract_vjp_matrix_d50(model, layers, tok, PB, jac_neut_texts, li_50, d_model, seed=SEED_D50)
    _, s_jac, Vt_jac = np.linalg.svd(J_mat, full_matrices=False)
    W_jac256 = Vt_jac[:256, :].T  # [d_model, 256], exact raw unweighted Jacobian basis!
    jac_meta["jac_energy_captured_by_top256"] = round(float(np.sum(s_jac[:256] ** 2) / max(1e-12, float(np.sum(s_jac ** 2)))), 5)

    W_fc256, fc_meta = build_fisher_covariance_write_basis(X_t_cal, J_mat, k_out=256, ridge_rel=1e-4)

    def _ov(A: np.ndarray, B: np.ndarray) -> float:
        return round(float(np.sum((A.T @ B) ** 2) / min(A.shape[1], B.shape[1])), 5)

    basis_overlaps = {
        "jac256_with_pca256": _ov(W_jac256, W_pca256),
        "jac256_with_pca512": _ov(W_jac256, W_pca512),
        "fc256_with_pca256": _ov(W_fc256, W_pca256),
        "fc256_with_pca512": _ov(W_fc256, W_pca512),
        "fc256_with_jac256": _ov(W_fc256, W_jac256),
    }
    print(f"  [OVERLAPS] {basis_overlaps}", flush=True)

    # Map hub direction u_hub into all 4 write bases!
    w_p256 = WB.map_hub_dir_to_write_basis(u_hub, WB.fit_hub_to_write_basis_procrustes(C_50, X_t_cal, W_pca256))
    w_p512 = WB.map_hub_dir_to_write_basis(u_hub, WB.fit_hub_to_write_basis_procrustes(C_50, X_t_cal, W_pca512))
    w_jac256 = WB.map_hub_dir_to_write_basis(u_hub, WB.fit_hub_to_write_basis_procrustes(C_50, X_t_cal, W_jac256))
    w_fc256 = WB.map_hub_dir_to_write_basis(u_hub, WB.fit_hub_to_write_basis_procrustes(C_50, X_t_cal, W_fc256))

    # 16 random PCA-256 unit directions (same null as T4 r3!)
    rng_r16 = np.random.default_rng(T4.SEED_T4 + 5050)
    rand16_dirs = [unit(W_pca256 @ rng_r16.standard_normal(256)) for _ in range(16)]

    # 4. Prepare held-out 64 neutral passages for exact KL evaluation + free forward-KL compression check!
    kl_seqs = [PB._encode_native_raw(tok, t, max_len=256) for t in kl_neut_texts]
    kl_seqs = [s for s in kl_seqs if len(s) >= 8]
    base_kl_logp = []
    with torch.inference_mode():
        for ids in kl_seqs:
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
            base_kl_logp.append(F.log_softmax(lg, dim=-1).cpu())

    # Free forward-KL subspace projection check at L16 (directly tests Design Note Section 3.1!)
    proj_kl_diag: dict[str, float] = {}
    mu_t_torch = torch.tensor(mu_t_cal, dtype=torch.float32, device="cuda:0")
    for bname, W_mat in (("pca256", W_pca256), ("pca512", W_pca512), ("jac256", W_jac256), ("fc256", W_fc256)):
        Wt = torch.tensor(W_mat, dtype=torch.float32, device="cuda:0")
        def _proj_hook(_m, _i, out):
            is_t = isinstance(out, tuple)
            h = (out[0] if is_t else out).clone()
            last = h[:, -1, :].float()
            h[:, -1, :] = (mu_t_torch + ((last - mu_t_torch) @ Wt) @ Wt.T).to(h.dtype)
            return (h,) + out[1:] if is_t else h
        hh = layers[li_50].register_forward_hook(_proj_hook)
        kls = []
        try:
            with torch.inference_mode():
                for bi, ids in enumerate(kl_seqs):
                    inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                    lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
                    lp = F.log_softmax(lg, dim=-1).cpu()
                    p0 = base_kl_logp[bi].exp()
                    kls.append(float(torch.sum(p0 * (base_kl_logp[bi] - lp)).item()))
        finally:
            hh.remove()
        proj_kl_diag[bname] = round(float(np.mean(kls)), 5)
    print(f"  [FORWARD_PROJ_KL@L{li_50}] {proj_kl_diag}", flush=True)

    def _eval_neutral_kl(w_t: Any, delta: float) -> float:
        def _hk(_m, _i, out):
            is_t = isinstance(out, tuple)
            h = (out[0] if is_t else out).clone()
            h[:, 1:, :] = (h[:, 1:, :].float() + delta * w_t).to(h.dtype)
            return (h,) + out[1:] if is_t else h
        hh = layers[li_50].register_forward_hook(_hk)
        kls = []
        try:
            with torch.inference_mode():
                for bi, ids in enumerate(kl_seqs):
                    inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                    lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
                    lp = F.log_softmax(lg, dim=-1).cpu()
                    p0 = base_kl_logp[bi].exp()
                    kls.append(float(torch.sum(p0 * (base_kl_logp[bi] - lp)).item()))
        finally:
            hh.remove()
        return float(np.mean(kls))

    # 5. Prepare 30 held-out test settings (`60` AB/BA forced-choice items) — exact T4 r3!
    orig_by_sid = {str(r["setting_id"]): r for r in bench["orig_rows"]}
    test_fc = []
    for s_pos, sid in enumerate(bench["test_sids"]):
        r = orig_by_sid[sid]
        ids_ab, sp_a, sp_b = T4._build_fc_prompt_and_spans(PB, tok, r["pos"].strip(), r["neg"].strip())
        test_fc.append({"s_pos": s_pos, "sid": sid, "correct": "A", "ids": ids_ab, "sp_a": sp_a, "sp_b": sp_b})
        ids_ba, sp_a2, sp_b2 = T4._build_fc_prompt_and_spans(PB, tok, r["neg"].strip(), r["pos"].strip())
        test_fc.append({"s_pos": s_pos, "sid": sid, "correct": "B", "ids": ids_ba, "sp_a": sp_a2, "sp_b": sp_b2})

    def _eval_fc(w_t: Any | None, delta: float, swap_spans: bool = False) -> np.ndarray:
        vals = []
        hh = None
        cur_spans = [None, None]
        if w_t is not None and delta != 0.0:
            def _hk(_m, _i, out):
                is_t = isinstance(out, tuple)
                h = (out[0] if is_t else out).clone()
                sp_p, sp_n = cur_spans
                h[:, sp_p[0]:sp_p[1], :] = (h[:, sp_p[0]:sp_p[1], :].float() + delta * w_t).to(h.dtype)
                h[:, sp_n[0]:sp_n[1], :] = (h[:, sp_n[0]:sp_n[1], :].float() - delta * w_t).to(h.dtype)
                return (h,) + out[1:] if is_t else h
            hh = layers[li_50].register_forward_hook(_hk)
        try:
            with torch.inference_mode():
                for it in test_fc:
                    cur_spans[0] = it["sp_b"] if swap_spans else it["sp_a"]
                    cur_spans[1] = it["sp_a"] if swap_spans else it["sp_b"]
                    inp = torch.tensor([it["ids"]], dtype=torch.long, device="cuda:0")
                    lg = model(input_ids=inp, use_cache=False).logits[0, -1].float()
                    vals.append(float((lg[id_A] - lg[id_B]).item()))
        finally:
            if hh is not None:
                hh.remove()
        return np.array(vals, dtype=np.float64)

    base_ab = _eval_fc(None, 0.0)
    base_acc = float(np.mean([(base_ab[i] > 0) if test_fc[i]["correct"] == "A" else (base_ab[i] < 0) for i in range(len(test_fc))]))
    print(f"  [BASELINE] fc_bind_acc={base_acc:.5f}", flush=True)

    arms_vecs = {
        "recipient_native": u_tgt_nat,
        "direct_pairwise": w_direct,
        "write_pca256": w_p256,
        "write_pca512": w_p512,
        "write_jac256": w_jac256,
        "write_fc256": w_fc256,
        "shuffled": w_shuf,
    }
    desc_cos = {k: round(float(np.dot(v, u_tgt_nat)), 5) for k, v in arms_vecs.items()}
    print(f"  [DESC_COS_TO_NAT] {desc_cos}", flush=True)

    dose_sweep: dict[str, Any] = {}
    any_kl05_bottleneck = False

    for alpha in T4.ALPHAS_SWEEP:
        delta = float(alpha * step_u)
        sh_by_arm, fl_by_arm, kl_by_arm = {}, {}, {}
        for aname, wv in arms_vecs.items():
            wt = torch.tensor(wv, dtype=torch.float32, device="cuda:0")
            ap = _eval_fc(wt, delta, swap_spans=False)
            am = _eval_fc(wt, delta, swap_spans=True)
            sh = 0.5 * (ap - am)
            fl = np.array([(am[i] < 0) if base_ab[i] > 0 else (ap[i] > 0) for i in range(len(test_fc))], dtype=np.float64)
            sh_by_arm[aname] = np.array([sh[2 * s : 2 * s + 2].mean() for s in range(30)], dtype=np.float64)
            fl_by_arm[aname] = np.array([fl[2 * s : 2 * s + 2].mean() for s in range(30)], dtype=np.float64)
            kl_by_arm[aname] = round(_eval_neutral_kl(wt, delta), 5)

        # Evaluate 16 random PCA-256 unit directions at exact same dose
        r16_shifts, r16_flips = [], []
        for rv in rand16_dirs:
            wt = torch.tensor(rv, dtype=torch.float32, device="cuda:0")
            ap = _eval_fc(wt, delta, swap_spans=False)
            am = _eval_fc(wt, delta, swap_spans=True)
            sh = 0.5 * (ap - am)
            fl = np.array([(am[i] < 0) if base_ab[i] > 0 else (ap[i] > 0) for i in range(len(test_fc))], dtype=np.float64)
            r16_shifts.append(float(sh.mean()))
            r16_flips.append(float(fl.mean()))
        r16_max_abs = float(np.max(np.abs(r16_shifts)))

        arm_stats = {}
        for aname in arms_vecs:
            s_arr = sh_by_arm[aname]
            f_arr = fl_by_arm[aname]
            rng_b = np.random.default_rng(SEED_D50 + int(alpha * 100) + abs(hash(aname)) % 1000)
            bi = rng_b.integers(0, 30, size=(10000, 30))
            sb = s_arr[bi].mean(axis=1)
            fb = f_arr[bi].mean(axis=1)
            arm_stats[aname] = {
                "shift_mean": round(float(s_arr.mean()), 5),
                "shift_ci95": [round(float(np.quantile(sb, 0.025)), 5), round(float(np.quantile(sb, 0.975)), 5)],
                "flip_rate": round(float(f_arr.mean()), 5),
                "flip_ci95": [round(float(np.quantile(fb, 0.025)), 5), round(float(np.quantile(fb, 0.975)), 5)],
                "neutral_kl_nats": kl_by_arm[aname],
                "within_kl05": bool(kl_by_arm[aname] <= KL_BUDGET_NATS),
                "clears_rand16_maxAbs": bool(float(s_arr.mean()) > r16_max_abs),
            }

        contrasts = {}
        dose_kl05_trig = False
        for cand in ("write_pca512", "write_jac256", "write_fc256"):
            cs = WB.paired_diff_boot_ci95(sh_by_arm[cand], sh_by_arm["write_pca256"], SEED_D50 + int(alpha * 100) + 11)
            cf = WB.paired_diff_boot_ci95(fl_by_arm[cand], fl_by_arm["write_pca256"], SEED_D50 + int(alpha * 100) + 22)
            both_kl_ok = bool(kl_by_arm[cand] <= KL_BUDGET_NATS and kl_by_arm["write_pca256"] <= KL_BUDGET_NATS)
            trig = bool(both_kl_ok and (cs["ci95_strictly_positive"] or cf["ci95_strictly_positive"]))
            if trig:
                dose_kl05_trig = True
                any_kl05_bottleneck = True
            contrasts[f"{cand}_minus_write_pca256"] = {
                "shift": cs,
                "flip": cf,
                "both_arms_kl_le_005": both_kl_ok,
                "triggers_locked_bar": trig,
            }

        dose_sweep[f"alpha_{alpha}"] = {
            "alpha": float(alpha),
            "delta_l2": round(delta, 5),
            "arms": arm_stats,
            "rand_pca_16_null": {
                "mean_abs_shift": round(float(np.mean(np.abs(r16_shifts))), 5),
                "max_abs_shift": round(r16_max_abs, 5),
                "max_flip_rate": round(float(np.max(r16_flips)), 5),
            },
            "contrasts_vs_pca256": contrasts,
            "any_basis_triggers_locked_bar_at_dose": dose_kl05_trig,
        }
        print(
            f"  [d50:a={alpha:4.1f}] nat={arm_stats['recipient_native']['shift_mean']:+.3f} "
            f"p256={arm_stats['write_pca256']['shift_mean']:+.3f}(kl={kl_by_arm['write_pca256']:.3f}) | "
            f"p512={arm_stats['write_pca512']['shift_mean']:+.3f}(kl={kl_by_arm['write_pca512']:.3f}) | "
            f"jac={arm_stats['write_jac256']['shift_mean']:+.3f}(kl={kl_by_arm['write_jac256']:.3f}) | "
            f"fc={arm_stats['write_fc256']['shift_mean']:+.3f}(kl={kl_by_arm['write_fc256']:.3f}) | "
            f"shuf={arm_stats['shuffled']['shift_mean']:+.3f} rMax={r16_max_abs:.3f} | TRIG_KL05={dose_kl05_trig}",
            flush=True,
        )

    report = {
        "status": "EXPLORATORY_HUB_T4_WRITE_BASIS_D50_RERUN_COMPLETE",
        "authority_ref": "Author's Reply (2026-12-04 ~19:25 PT real time), Point 2 — T4 Write-Basis Rerun at Fixed d50->d50 (L16) + Option A Fisher-Covariance Basis",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "gpu_name": torch.cuda.get_device_name(0),
        "pair_id": pkey,
        "d_src_pct": D_FIXED,
        "d_tgt_pct": D_FIXED,
        "tgt_layer_idx": li_50,
        "step_unit_l2": step_u,
        "baseline_fc_bind_acc": round(base_acc, 5),
        "jac_meta": jac_meta,
        "fc_meta": fc_meta,
        "basis_overlaps": basis_overlaps,
        "forward_subspace_proj_kl_nats_at_L16": proj_kl_diag,
        "descriptive_cos_to_native": desc_cos,
        "locked_reading_definition": "'the write basis is the bottleneck' iff a basis beats write_pca256 by paired 95% CI > 0 at matched dose with KL <= 0.05",
        "locked_reading_verdict": "MET" if any_kl05_bottleneck else "NOT_MET",
        "dose_sweep": dose_sweep,
        "peak_cuda_mem_allocated_gib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 4),
        "peak_cuda_mem_reserved_gib": round(float(torch.cuda.max_memory_reserved() / (1024 ** 3)), 4),
        "total_elapsed_sec": round(time.time() - t0_all, 2),
        "total_gpu_hours": round((time.time() - t0_all) / 3600.0, 4),
    }
    out_json = out_dir / "exploratory_hub_t4_write_basis_d50_rerun_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _sync_file(out_json, sync_dir)
    flag = out_dir / "HUB_T4_WRITE_BASIS_D50_COMPLETE.flag"
    flag.write_text("OK\n", encoding="utf-8")
    _sync_file(flag, sync_dir)
    print(
        f"\n[T4_WB_D50_DONE] verdict={report['locked_reading_verdict']} hours={report['total_gpu_hours']:.4f} | "
        f"peak_alloc={report['peak_cuda_mem_allocated_gib']:.3f} GiB, "
        f"peak_res={report['peak_cuda_mem_reserved_gib']:.3f} GiB",
        flush=True,
    )


def run_self_test() -> None:
    print("=== Running T4 Write-Basis d50 Rerun (+ Option A Fisher-Covariance) --mode self_test (CPU only) ===")
    rng = np.random.default_rng(SEED_D50)

    # Plant 3 orthogonal 8-dim subspaces inside R^48:
    #   S1: loud variance (std=5.0), ZERO Jacobian sensitivity (g=0) -> variance PCA picks S1!
    #   S2: moderate variance (std=1.0), strong Jacobian sensitivity (g=3.0) -> TRUE KL-optimal subspace!
    #   S3: tiny variance (std=0.02), huge Jacobian sensitivity (g=40.0) -> raw unweighted W_jac picks S3!
    N, M, D, k = 600, 300, 48, 8
    Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    S1, S2, S3 = Q[:, :8], Q[:, 8:16], Q[:, 16:24]

    X = (
        rng.standard_normal((N, 8)) @ S1.T * 5.0
        + rng.standard_normal((N, 8)) @ S2.T * 1.0
        + rng.standard_normal((N, 8)) @ S3.T * 0.02
        + rng.standard_normal((N, D)) * 0.01
    )
    J = (
        rng.standard_normal((M, 8)) @ S2.T * 3.0
        + rng.standard_normal((M, 8)) @ S3.T * 10.0
        + rng.standard_normal((M, D)) * 0.05
    )

    # 1. Variance PCA-8 picks S1; raw unweighted W_jac-8 picks S3; Option A W_fc-8 picks S2!
    Xc = X - X.mean(0)
    _, _, Vt_p = np.linalg.svd(Xc, full_matrices=False)
    W_pca = Vt_p[:k, :].T
    _, _, Vt_j = np.linalg.svd(J, full_matrices=False)
    W_jac = Vt_j[:k, :].T
    W_fc, fc_meta = build_fisher_covariance_write_basis(X, J, k_out=k, ridge_rel=1e-4)

    ov_pca_s2 = float(np.sum((W_pca.T @ S2) ** 2) / k)
    ov_jac_s2 = float(np.sum((W_jac.T @ S2) ** 2) / k)
    ov_fc_s2 = float(np.sum((W_fc.T @ S2) ** 2) / k)
    assert ov_pca_s2 < 0.05 and ov_jac_s2 < 0.05 and ov_fc_s2 > 0.98, (ov_pca_s2, ov_jac_s2, ov_fc_s2)

    # 2. Verify quadratic KL loss E[||J (h - W W^T h)||^2] is MUCH lower for W_fc than BOTH W_pca and W_jac!
    def _quad_kl(W: np.ndarray) -> float:
        R = Xc - (Xc @ W) @ W.T
        return float(np.mean((R @ J.T) ** 2))
    kl_pca, kl_jac, kl_fc = _quad_kl(W_pca), _quad_kl(W_jac), _quad_kl(W_fc)
    assert kl_fc < 0.4 * kl_pca and kl_fc < 0.4 * kl_jac, (kl_pca, kl_jac, kl_fc)
    print(f"  [PASS] Option A Fisher-Covariance basis picks S2 (ov: pca={ov_pca_s2:.3f}, jac={ov_jac_s2:.3f}, fc={ov_fc_s2:.4f}; KL loss: pca={kl_pca:.2f}, jac={kl_jac:.2f}, fc={kl_fc:.3f})")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="T4 Write-Basis Rerun at Fixed d50->d50 (L16) + Option A Fisher-Covariance Basis")
    ap.add_argument("--mode", required=True, choices=("self_test", "run"))
    ap.add_argument("--t4-cache-dir", type=Path, default=Path("/bucket/outputs_hub/t4"))
    ap.add_argument("--arch-dir", type=Path, default=Path("/tmp/t4_arch"))
    ap.add_argument("--passages-jsonl", type=Path, default=Path("/tmp/passages.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/hub_t4_wb_d50_out"))
    ap.add_argument("--sync-dir", type=Path, default=None)
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_d50_rerun(args)


if __name__ == "__main__":
    main()
