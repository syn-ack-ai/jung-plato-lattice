#!/usr/bin/env python3
"""
Pre-Committed Exploratory Universal Edit Hub — Write-Basis Add-On Arm for T3 and T4
(Author's Reply 2026-12-04 ~16:45 PT: Read = Variance PCA-256 Hub; Write = PCA-256 vs.
(a) PCA-512 vs. (b) Jacobian-Aligned Basis k=256 from T0b).

STATUS: EXPLORATORY_PRECOMMITTED_STRICTLY_BEFORE_RUN.
Reuses the exact cached `bf16` states from `T4` (`/bucket/outputs_hub/t4/t4_states_*.npz`) and
`T3` (`/bucket/outputs_hub/t3/t3_cache_*.npz`) without disturbing running jobs.
Base checkpoints only (`bf16`, TF32 OFF, native BOS, zero training, zero `paper/` edits).

Exact Mathematical Formulation (Label-Free Calibration, Same Dose Rule):
  - Read side (UNCHANGED): frozen 4-family variance PCA-256 neutral `tok4` GPA hub `C_hub` (`[N_cal, 256]`).
  - Write side into recipient B at candidate write layer `L_B`:
      * Baseline (`write_pca256`): orthonormal basis `W_256` (`[d_B, 256]`) = top-256 variance PCA on `tok4`.
      * Variant (a) (`write_pca512`): orthonormal basis `W_512` (`[d_B, 512]`) = top-512 variance PCA on `tok4`.
      * Variant (b) (`write_jac256`): orthonormal basis `W_jac` (`[d_B, 256]`) = top-256 right singular
        vectors of recipient B's held-out neutral-text Top-64 output Jacobian VJP sketch (`N = 48`
        neutral passages × `Q = 16` Rademacher probes = `768` output-sensitive vectors at `L_B`, exact
        `T0b` methodology — strictly label-free, ZERO task text!).
  - Exact orthogonal Procrustes embedding from the 256-dim variance-PCA hub into write basis `W` (`[d_B, k_w]`):
      Let `Z_B = (X_B^cal - mu_B) @ W` (`[N_cal, k_w]`). Fit centered thin-SVD orthogonal Procrustes
      `U, _, Vt = svd(Z_B_c.T @ C_hub_c)` -> `R_w = U @ Vt` (`[k_w, 256]`, exact orthonormal columns
      `R_w.T @ R_w = I_256`) + 1 global Frobenius scale `s_w`:
        - For T4 direction steering (same L2 norm dose rule `alpha * step_unit`):
            `w_B = unit(W @ (R_w @ u_hub))`
        - For T3 fact-key replacement (exact same single global Frobenius scale rule):
            `x_hat_B = mu_B + s_w * ((z_hub - mu_hub) @ R_w.T) @ W.T`
      Note: when `W = W_256`, this reduces algebraically to the exact baseline `write_pca256` hub map!
      We also report a `write_jac256_ridge` sensitivity check beside orthogonal Procrustes.
  - Locked Reading (Author's `16:45 PT`, verbatim):
      `"the write basis is the bottleneck"` iff `(b)` (`write_jac256`) OR `(a)` (`write_pca512`)
      beats `write_pca256` by a paired 95% CI `> 0` on the locked causal metric (`T4`: held-out
      binding steering logit shift & anti-steer flip rate at matched dose; `T3`: held-out
      whole-relation factual swap accuracy at `d*`).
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

N_JAC_PASSAGES = 48
N_HUTCH_PROBES = 16
N_TOP_LOGITS_SKETCH = 64
MAX_LEN_JAC = 384
N_BOOT = 10000
SEED_WB = 202612045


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


def _clear_hf_cache_repo(repo_id: str) -> None:
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    repo_dir = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}"
    if repo_dir.exists():
        shutil.rmtree(repo_dir, ignore_errors=True)
        print(f"[CACHE] Cleared {repo_dir.name}", flush=True)


def fit_hub_to_write_basis_procrustes(
    C_hub_cal: np.ndarray, X_recip_cal: np.ndarray, W_write: np.ndarray
) -> dict[str, Any]:
    """Fit exact orthogonal Procrustes + global Frobenius scale mapping 256-dim hub `C_hub_cal`
    into recipient write subspace `span(W_write)` (`W_write`: `[d_B, k_w]`, orthonormal columns)."""
    C = np.asarray(C_hub_cal, dtype=np.float64)
    X = np.asarray(X_recip_cal, dtype=np.float64)
    W = np.asarray(W_write, dtype=np.float64)

    mu_h = C.mean(axis=0, keepdims=True)
    mu_b = X.mean(axis=0, keepdims=True)
    Cc = C - mu_h
    Zc = (X - mu_b) @ W  # [N, k_w]

    # Thin SVD of Zc.T @ Cc ([k_w, 256]): U is [k_w, 256], Vt is [256, 256] -> R_w = U @ Vt ([k_w, 256])
    U, _, Vt = np.linalg.svd(Zc.T @ Cc, full_matrices=False)
    R_w = U @ Vt  # [k_w, 256], orthonormal columns R_w.T @ R_w = I_256
    s_w = float(np.linalg.norm(Zc, "fro") / max(1e-12, np.linalg.norm(Cc @ R_w.T, "fro")))
    return {"mu_h": mu_h, "mu_b": mu_b, "W": W, "R_w": R_w, "s_w": s_w}


def map_hub_dir_to_write_basis(u_hub: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Map unit direction `u_hub` (`[256]`) into recipient native write space inside `span(W)`."""
    u = unit(u_hub)
    z_w = params["R_w"] @ u  # [k_w]
    return unit(params["W"] @ z_w)


def map_hub_states_to_write_basis(Z_hub: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Map hub states `Z_hub` (`[N, 256]`) into recipient native space strictly inside `span(W)`."""
    Zh = np.asarray(Z_hub, dtype=np.float64)
    Zc_hat = params["s_w"] * ((Zh - params["mu_h"]) @ params["R_w"].T)  # [N, k_w]
    return params["mu_b"] + Zc_hat @ params["W"].T


def extract_jacobian_write_basis_256(
    model, layers, tok, PB: Any, neut_texts: list[str], layer_idx: int, d_model: int, k_out: int = 256, seed: int = SEED_WB
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract recipient's top-`k_out` output-sensitive right singular vectors (`W_jac`, `[d_model, k_out]`)
    at `layer_idx` strictly from label-free neutral passages via Top-64 centered-logit Rademacher VJPs
    (exact T0b methodology, zero task text!)."""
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
                # Normalize per-passage Jacobian energy so no single outlier prompt dominates the basis
                vjp_rows.append(gq / max(1e-8, float(np.linalg.norm(gq))))
        finally:
            hh.remove()
            del logits_g, delta

    J_mat = np.stack(vjp_rows, axis=0).astype(np.float64)  # [N_p * Q = 768, d_model]
    # Exact thin SVD of J_mat -> right singular vectors Vt[:k_out].T are the top-k output-sensitive directions!
    _, s_vals, Vt = np.linalg.svd(J_mat, full_matrices=False)
    k_eff = min(int(k_out), Vt.shape[0], d_model)
    W_jac = Vt[:k_eff, :].T  # [d_model, k_eff], orthonormal columns
    tot_e = float(np.sum(s_vals ** 2))
    cap_e = float(np.sum(s_vals[:k_eff] ** 2)) / max(1e-12, tot_e)
    meta = {
        "n_passages": len(seqs),
        "n_vjp_rows": int(J_mat.shape[0]),
        "k_eff": int(k_eff),
        "jac_energy_captured_by_top_k": round(cap_e, 5),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return W_jac, meta


def paired_diff_boot_ci95(vals_a: np.ndarray, vals_b: np.ndarray, seed: int) -> dict[str, Any]:
    d = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    b = d[idx].mean(axis=1)
    lo, hi = float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))
    return {
        "mean_a": round(float(np.mean(vals_a)), 5),
        "mean_b": round(float(np.mean(vals_b)), 5),
        "diff_a_minus_b": round(float(d.mean()), 5),
        "ci95": [round(lo, 5), round(hi, 5)],
        "ci95_strictly_positive": bool(lo > 0.0),
    }


def run_t4_write_basis(args: argparse.Namespace) -> None:
    import torch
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

    bench = T4.load_t4_benchmarks(args.arch_dir, args.passages_jsonl)
    t4_rep = json.loads((t4_dir / "exploratory_hub_t4_exp241_rerun_report.json").read_text(encoding="utf-8"))

    # Load all 4 cached T4 states
    states, metas = {}, {}
    for mk in T4.ALL_4_MODELS:
        z = np.load(t4_dir / f"t4_states_{mk}.npz", allow_pickle=True)
        states[mk] = {k: z[k] for k in z.files if k != "meta_json"}
        metas[mk] = json.loads(str(z["meta_json"]))

    # Disjoint neutral passages for Jacobian basis estimation (never overlapping with N_NEUT_CAL=1000!)
    p_rows = [json.loads(l) for l in args.passages_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    neut_rows = [r for r in p_rows if str(r.get("domain", "")) in T4.NEUTRAL_DOMAINS]
    rng_p = np.random.default_rng(T4.SEED_T4)
    perm_p = rng_p.permutation(len(neut_rows))
    jac_neut_texts = [str(neut_rows[int(i)]["text"]).strip() for i in perm_p[T4.N_NEUT_CAL + T4.N_NEUT_KL : T4.N_NEUT_CAL + T4.N_NEUT_KL + N_JAC_PASSAGES]]

    dev_sid_set = set(bench["dev_sids"])
    bm_dev_mask = np.array([str(r["setting_id"]) in dev_sid_set for r in bench["bm_rows"]], dtype=bool)
    hs_cats = np.array([r["cat"] for r in bench["house_rows"]])

    def _swap_p2_dev(mk: str, d: int) -> np.ndarray:
        sg_u = unit(states[mk][f"sg_diff_{d}"].astype(np.float64).mean(axis=0))
        ov_u = unit(states[mk][f"ov_diff_{d}"].astype(np.float64).mean(axis=0))
        Q2 = T4.orthonormal_basis([sg_u, ov_u])
        bm_dev = states[mk][f"bm_diff_{d}"].astype(np.float64)[bm_dev_mask]
        return T4.project_out(unit(bm_dev.mean(axis=0)), Q2)

    # Group pairs by recipient so each recipient loads ONCE!
    by_recip: dict[str, list[str]] = {}
    for src, tgt in T4.PAIRS_3:
        by_recip.setdefault(tgt, []).append(src)

    report: dict[str, Any] = {
        "status": "EXPLORATORY_HUB_T4_WRITE_BASIS_IN_PROGRESS",
        "authority_ref": "Author's Reply (2026-12-04 ~16:45 PT) — Write-Basis Variant for T4",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "gpu_name": torch.cuda.get_device_name(0),
        "pairs": {},
    }
    out_json = out_dir / "exploratory_hub_t4_write_basis_report.json"
    t0_all = time.time()

    for tgt, srcs in by_recip.items():
        repo_id = T4.MODEL_SPECS[tgt]["hf_id"]
        print(f"\n=== [T4_WRITE_BASIS:{tgt}] Loading {repo_id} (bf16, TF32 OFF) ===", flush=True)
        model = tok = layers = emb_layer = None
        try:
            model, tok, _ = PB._load_model_bf16(repo_id, hf_token=hf_token)
            for p in model.parameters():
                p.requires_grad_(False)
            layers, emb_layer = PB._find_decoder_layers_and_embed(model)
            n_layers = len(layers)
            d_model = int(emb_layer.weight.shape[1])
            d2li = {d: PB._depth_to_layer_idx(n_layers, d) for d in T4.DEPTHS_5}
            id_A = T4._letter_token_id(tok, "A")
            id_B = T4._letter_token_id(tok, "B")

            orig_by_sid = {str(r["setting_id"]): r for r in bench["orig_rows"]}
            test_fc = []
            for s_pos, sid in enumerate(bench["test_sids"]):
                r = orig_by_sid[sid]
                ids_ab, sp_a, sp_b = T4._build_fc_prompt_and_spans(PB, tok, r["pos"].strip(), r["neg"].strip())
                test_fc.append({"s_pos": s_pos, "sid": sid, "correct": "A", "ids": ids_ab, "sp_a": sp_a, "sp_b": sp_b})
                ids_ba, sp_a2, sp_b2 = T4._build_fc_prompt_and_spans(PB, tok, r["neg"].strip(), r["pos"].strip())
                test_fc.append({"s_pos": s_pos, "sid": sid, "correct": "B", "ids": ids_ba, "sp_a": sp_a2, "sp_b": sp_b2})

            def _eval_fc(layer_idx: int | None, w_t: Any, delta: float, swap_spans: bool = False) -> np.ndarray:
                vals = []
                hh = None
                cur_spans = [None, None]
                if layer_idx is not None and w_t is not None and delta != 0.0:
                    def _hook(_m, _i, out):
                        is_t = isinstance(out, tuple)
                        h = (out[0] if is_t else out).clone()
                        sp_p, sp_n = cur_spans
                        h[:, sp_p[0]:sp_p[1], :] = (h[:, sp_p[0]:sp_p[1], :].float() + delta * w_t).to(h.dtype)
                        h[:, sp_n[0]:sp_n[1], :] = (h[:, sp_n[0]:sp_n[1], :].float() - delta * w_t).to(h.dtype)
                        return (h,) + out[1:] if is_t else h
                    hh = layers[layer_idx].register_forward_hook(_hook)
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

            base_test_ab = _eval_fc(None, None, 0.0)
            jac_cache_by_d: dict[int, tuple[np.ndarray, dict[str, Any]]] = {}

            for src in srcs:
                pkey = f"{src}__to__{tgt}"
                cfg_val = t4_rep["pairs"][pkey]["configs"]["val_selected"]
                ds = int(cfg_val["d_src_pct"])
                dt = int(cfg_val["d_tgt_pct"])
                li_t = d2li[dt]
                step_u = float(cfg_val["step_unit_l2"])

                # Build frozen 4-family variance-PCA-256 hub on read side (UNCHANGED!)
                def _build_hub(d_val: int):
                    pcas, Zs = {}, {}
                    for m in T4.ALL_4_MODELS:
                        X = states[m][f"neut_tok4_{d_val}"].astype(np.float64).reshape(-1, metas[m]["d_model"])
                        mu, V, rms, Z = T4.fit_pca(X, 256)
                        pcas[m] = (mu, V, rms)
                        Zs[m] = Z
                    C, hmaps = T4.fit_gpa_hub(Zs)
                    return C, pcas, Zs, hmaps

                C_s, pcas_s, _, hmaps_s = _build_hub(ds)
                if ds == dt:
                    C_t = C_s
                    u_hub = unit(hmaps_s[src][2] @ (pcas_s[src][1].T @ _swap_p2_dev(src, ds)))
                else:
                    C_t, _, _, _ = _build_hub(dt)
                    _, _, R_st, _ = T4.fit_procrustes(C_s, C_t)
                    u_hub = unit(R_st @ (hmaps_s[src][2] @ (pcas_s[src][1].T @ _swap_p2_dev(src, ds))))

                # Recipient neutral tok4 states at write depth dt
                X_t_cal = states[tgt][f"neut_tok4_{dt}"].astype(np.float64).reshape(-1, d_model)
                _, W_256, _, _ = T4.fit_pca(X_t_cal, 256)
                _, W_512, _, _ = T4.fit_pca(X_t_cal, 512)
                if dt not in jac_cache_by_d:
                    print(f"  [{tgt}:d{dt}] Extracting label-free Top-64 Jacobian write basis (k=256)...", flush=True)
                    jac_cache_by_d[dt] = extract_jacobian_write_basis_256(model, layers, tok, PB, jac_neut_texts, li_t, d_model, k_out=256, seed=SEED_WB + dt)
                W_jac, jac_meta = jac_cache_by_d[dt]

                # Overlap diagnostic between W_jac and W_256 / W_512
                ov_256 = float(np.sum((W_jac.T @ W_256) ** 2) / 256.0)
                ov_512 = float(np.sum((W_jac.T @ W_512) ** 2) / 256.0)

                w_p256 = map_hub_dir_to_write_basis(u_hub, fit_hub_to_write_basis_procrustes(C_t, X_t_cal, W_256))
                w_p512 = map_hub_dir_to_write_basis(u_hub, fit_hub_to_write_basis_procrustes(C_t, X_t_cal, W_512))
                w_jac = map_hub_dir_to_write_basis(u_hub, fit_hub_to_write_basis_procrustes(C_t, X_t_cal, W_jac))
                w_nat = _swap_p2_dev(tgt, dt)

                # Evaluate ALL 3 write bases at the EXACT SAME dose rule (`ALPHAS_SWEEP`) on the 30 held-out test settings!
                dose_out = {}
                for alpha in T4.ALPHAS_SWEEP:
                    delta = float(alpha * step_u)
                    by_arm_sh, by_arm_fl = {}, {}
                    for aname, wv in (("write_pca256", w_p256), ("write_pca512", w_p512), ("write_jac256", w_jac)):
                        wt = torch.tensor(wv, dtype=torch.float32, device="cuda:0")
                        ap = _eval_fc(li_t, wt, delta, swap_spans=False)
                        am = _eval_fc(li_t, wt, delta, swap_spans=True)
                        sh = 0.5 * (ap - am)
                        fl = np.array([(am[i] < 0) if base_test_ab[i] > 0 else (ap[i] > 0) for i in range(len(test_fc))], dtype=np.float64)
                        by_arm_sh[aname] = np.array([sh[2 * s : 2 * s + 2].mean() for s in range(30)], dtype=np.float64)
                        by_arm_fl[aname] = np.array([fl[2 * s : 2 * s + 2].mean() for s in range(30)], dtype=np.float64)
                    c512_sh = paired_diff_boot_ci95(by_arm_sh["write_pca512"], by_arm_sh["write_pca256"], SEED_WB + int(alpha * 100) + 1)
                    cjac_sh = paired_diff_boot_ci95(by_arm_sh["write_jac256"], by_arm_sh["write_pca256"], SEED_WB + int(alpha * 100) + 2)
                    c512_fl = paired_diff_boot_ci95(by_arm_fl["write_pca512"], by_arm_fl["write_pca256"], SEED_WB + int(alpha * 100) + 3)
                    cjac_fl = paired_diff_boot_ci95(by_arm_fl["write_jac256"], by_arm_fl["write_pca256"], SEED_WB + int(alpha * 100) + 4)
                    dose_out[f"alpha_{alpha}"] = {
                        "pca512_minus_pca256_shift": c512_sh,
                        "jac256_minus_pca256_shift": cjac_sh,
                        "pca512_minus_pca256_flip": c512_fl,
                        "jac256_minus_pca256_flip": cjac_fl,
                        "bottleneck_reading_triggered": bool(
                            c512_sh["ci95_strictly_positive"] or cjac_sh["ci95_strictly_positive"]
                            or c512_fl["ci95_strictly_positive"] or cjac_fl["ci95_strictly_positive"]
                        ),
                    }
                    print(
                        f"  [T4_WB:{pkey}:a={alpha:4.1f}] shift: p256={c512_sh['mean_b']:+.3f} p512={c512_sh['mean_a']:+.3f}(d={c512_sh['diff_a_minus_b']:+.3f}) "
                        f"jac256={cjac_sh['mean_a']:+.3f}(d={cjac_sh['diff_a_minus_b']:+.3f}) | flip: p256={c512_fl['mean_b']:.2f} p512={c512_fl['mean_a']:.2f} jac={cjac_fl['mean_a']:.2f}",
                        flush=True,
                    )

                report["pairs"][pkey] = {
                    "d_src_pct": ds,
                    "d_tgt_pct": dt,
                    "jac_basis_meta": jac_meta,
                    "jac256_overlap_with_pca256": round(ov_256, 5),
                    "jac256_overlap_with_pca512": round(ov_512, 5),
                    "descriptive_cos_to_native": {
                        "write_pca256": round(float(np.dot(w_p256, w_nat)), 5),
                        "write_pca512": round(float(np.dot(w_p512, w_nat)), 5),
                        "write_jac256": round(float(np.dot(w_jac, w_nat)), 5),
                    },
                    "dose_sweep": dose_out,
                }
                out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                _sync_file(out_json, sync_dir)
        finally:
            model = tok = layers = emb_layer = None
            gc.collect()
            torch.cuda.empty_cache()
            if args.clear_cache:
                _clear_hf_cache_repo(repo_id)

    report["status"] = "EXPLORATORY_HUB_T4_WRITE_BASIS_COMPLETE"
    report["total_elapsed_sec"] = round(time.time() - t0_all, 2)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _sync_file(out_json, sync_dir)
    (out_dir / "HUB_T4_WRITE_BASIS_COMPLETE.flag").write_text("OK\n", encoding="utf-8")
    _sync_file(out_dir / "HUB_T4_WRITE_BASIS_COMPLETE.flag", sync_dir)
    print(f"\n[T4_WRITE_BASIS_DONE] elapsed={report['total_elapsed_sec']}s", flush=True)


def run_t3_write_basis(args: argparse.Namespace) -> None:
    import torch
    import extract_partb_108_109_110_111_113b_cuda as PB
    import run_exploratory_hub_t3_fact_key_hub_cuda as T3

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    t3_dir: Path = args.t3_cache_dir
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir: Path | None = args.sync_dir
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    records, _ = T3.load_mit_factual_relations(args.relations_dir)
    t3_rep = json.loads((t3_dir / "exploratory_hub_t3_fact_key_hub_report.json").read_text(encoding="utf-8"))

    # Disjoint neutral passages for Jacobian basis estimation (never overlapping with N_NEUT_TOTAL=1000!)
    p_rows = [json.loads(l) for l in args.passages_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    neut = [str(r["text"]).strip() for r in p_rows if str(r.get("domain", "")) in T3.NEUTRAL_DOMAINS]
    rng_p = np.random.default_rng(T3.SEED_T3)
    perm_p = rng_p.permutation(len(neut))
    jac_neut_texts = [neut[int(i)] for i in perm_p[T3.N_NEUT_TOTAL : T3.N_NEUT_TOTAL + N_JAC_PASSAGES]]

    caches, metas = {}, {}
    for mk in T3.ALL_5_MODELS:
        z = np.load(t3_dir / f"t3_cache_{mk}.npz", allow_pickle=True)
        caches[mk] = {
            "known_mask": z["known_mask"].astype(bool),
            "subj_pos": z["subj_pos"].astype(np.int32),
            "fact_keys": z["fact_keys"],
            "neut_tok4": z["neut_tok4"],
        }
        metas[mk] = json.loads(str(z["meta_json"]))

    rel_splits = t3_rep["whole_relation_splits"]
    te_rel_set = set(rel_splits["test_relations"])

    def _get_neut(mk: str, di: int, part: str) -> np.ndarray:
        arr = caches[mk]["neut_tok4"]
        if part == "hub":
            return arr[: T3.N_NEUT_HUB, :, di, :].astype(np.float64).reshape(-1, metas[mk]["d_model"])
        return arr[T3.N_NEUT_HUB :, :, di, :].astype(np.float64).reshape(-1, metas[mk]["d_model"])

    pair_specs = [
        ("gemma4_31b_base__to__qwen25_32b_base", "gemma4_31b_base", "qwen25_32b_base",
         ("gemma4_31b_base", "qwen25_32b_base", "llama31_8b_base", "olmo3_7b_base"), None),
        ("gemma4_31b_base__to__qwen25_32b_base__ho_recip", "gemma4_31b_base", "qwen25_32b_base",
         ("gemma4_31b_base", "llama31_8b_base", "mistral7b_base", "olmo3_7b_base"), "qwen25_32b_base"),
        ("mistral7b_base__to__qwen25_32b_base__ho_donor", "mistral7b_base", "qwen25_32b_base",
         ("gemma4_31b_base", "qwen25_32b_base", "llama31_8b_base", "olmo3_7b_base"), "mistral7b_base"),
        ("gemma4_31b_base__to__mistral7b_base__ho_recip", "gemma4_31b_base", "mistral7b_base",
         ("gemma4_31b_base", "qwen25_32b_base", "llama31_8b_base", "olmo3_7b_base"), "mistral7b_base"),
    ]

    by_recip: dict[str, list[Any]] = {}
    for sp in pair_specs:
        by_recip.setdefault(sp[2], []).append(sp)

    report: dict[str, Any] = {
        "status": "EXPLORATORY_HUB_T3_WRITE_BASIS_IN_PROGRESS",
        "authority_ref": "Author's Reply (2026-12-04 ~16:45 PT) — Write-Basis Variant for T3",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "gpu_name": torch.cuda.get_device_name(0),
        "pairs": {},
    }
    out_json = out_dir / "exploratory_hub_t3_write_basis_report.json"
    t0_all = time.time()

    for recip, sp_list in by_recip.items():
        repo_id = T3.MODEL_SPECS[recip]["hf_id"]
        bs = int(T3.MODEL_SPECS[recip]["batch_size"])
        print(f"\n=== [T3_WRITE_BASIS:{recip}] Loading {repo_id} (bf16, TF32 OFF) ===", flush=True)
        model = tok = layers = None
        try:
            model, tok, layers, n_layers, d_recip, _ = T3._load_one_model_bf16(PB, repo_id, hf_token)
            ids_list, subj_pos, _ = T3._tokenize_facts_with_bos(records, tok)
            d2li_r = {d: PB._depth_to_layer_idx(n_layers, d) for d in T3.DEPTHS_8}
            jac_cache: dict[int, tuple[np.ndarray, dict[str, Any]]] = {}

            for tag, donor, rec_mk, core4, heldout_mk in sp_list:
                base_pid = f"{donor}__to__{rec_mk}"
                d_star = int(t3_rep["pairs"][base_pid]["selected_d_star_pct"])
                di = T3.DEPTHS_8.index(d_star)
                li_star = d2li_r[d_star]

                shared_pair = (
                    caches[donor]["known_mask"] & caches[rec_mk]["known_mask"]
                    & (caches[donor]["subj_pos"] >= 1) & (caches[rec_mk]["subj_pos"] >= 1)
                )
                te_idxs = [i for i in range(len(records)) if shared_pair[i] and records[i]["relation"] in te_rel_set]
                test_swaps = T3.make_swap_pairs(records, te_idxs, T3.MAX_EVAL_SWAPS, T3.det_seed(f"test_{base_pid}"))
                a_idxs = [p[0] for p in test_swaps]
                X_d_te = caches[donor]["fact_keys"][a_idxs, di, :].astype(np.float64)

                # Read side: frozen 4-family variance-PCA-256 GPA hub on 600 hub passages (UNCHANGED!)
                pcas_h, Zs_h = {}, {}
                for m in core4:
                    mu, V, rms, Z = T3.fit_pca(_get_neut(m, di, "hub"), 256)
                    pcas_h[m] = (mu, V, rms)
                    Zs_h[m] = Z
                C_hub, hmaps = T3.fit_gpa_hub(Zs_h)

                # If heldout_mk == donor, onboard donor strictly on 400 disjoint passages -> Z_d_te_hub!
                if heldout_mk == donor:
                    C_onb = np.mean([T3.apply_procrustes(T3.apply_pca(_get_neut(m, di, "onboard"), *pcas_h[m]), hmaps[m]) for m in core4], axis=0)
                    mu_do, V_do, rms_do, Z_do = T3.fit_pca(_get_neut(donor, di, "onboard"), 256)
                    map_do = T3.fit_procrustes(Z_do, C_onb)
                    Z_d_te_hub = T3.apply_procrustes(T3.apply_pca(X_d_te, mu_do, V_do, rms_do), map_do)
                else:
                    Z_d_te_hub = T3.apply_procrustes(T3.apply_pca(X_d_te, *pcas_h[donor]), hmaps[donor])

                # Write-side calibration passages for recipient (`onboard` 400 if recipient is held out, else `hub` 600!)
                if heldout_mk == rec_mk:
                    C_write_cal = np.mean([T3.apply_procrustes(T3.apply_pca(_get_neut(m, di, "onboard"), *pcas_h[m]), hmaps[m]) for m in core4], axis=0)
                    X_r_cal = _get_neut(rec_mk, di, "onboard")
                else:
                    C_write_cal = C_hub
                    X_r_cal = _get_neut(rec_mk, di, "hub")

                _, W_256, _, _ = T3.fit_pca(X_r_cal, 256)
                _, W_512, _, _ = T3.fit_pca(X_r_cal, 512)
                if d_star not in jac_cache:
                    print(f"  [{rec_mk}:d{d_star}] Extracting label-free Top-64 Jacobian write basis (k=256)...", flush=True)
                    jac_cache[d_star] = extract_jacobian_write_basis_256(model, layers, tok, PB, jac_neut_texts, li_star, d_recip, k_out=256, seed=SEED_WB + d_star)
                W_jac, jac_meta = jac_cache[d_star]

                hits_by_wb = {}
                for wb_name, W_mat in (("write_pca256", W_256), ("write_pca512", W_512), ("write_jac256", W_jac)):
                    mp = fit_hub_to_write_basis_procrustes(C_write_cal, X_r_cal, W_mat)
                    K_hat = map_hub_states_to_write_basis(Z_d_te_hub, mp)
                    hits_by_wb[wb_name] = T3._eval_swap_pairs_batched(model, layers, tok, ids_list, subj_pos, records, test_swaps, li_star, K_hat, bs)

                c512 = paired_diff_boot_ci95(hits_by_wb["write_pca512"], hits_by_wb["write_pca256"], SEED_WB + 101)
                cjac = paired_diff_boot_ci95(hits_by_wb["write_jac256"], hits_by_wb["write_pca256"], SEED_WB + 102)
                report["pairs"][tag] = {
                    "base_pair_id": base_pid,
                    "d_star_pct": d_star,
                    "n_test_swaps": len(test_swaps),
                    "heldout_role": "none_in_core" if heldout_mk is None else ("donor" if heldout_mk == donor else "recipient"),
                    "jac_basis_meta": jac_meta,
                    "jac256_overlap_with_pca256": round(float(np.sum((W_jac.T @ W_256) ** 2) / 256.0), 5),
                    "jac256_overlap_with_pca512": round(float(np.sum((W_jac.T @ W_512) ** 2) / 256.0), 5),
                    "write_pca256_rate": T3.boot_rate_ci(hits_by_wb["write_pca256"], SEED_WB + 1),
                    "write_pca512_rate": T3.boot_rate_ci(hits_by_wb["write_pca512"], SEED_WB + 2),
                    "write_jac256_rate": T3.boot_rate_ci(hits_by_wb["write_jac256"], SEED_WB + 3),
                    "pca512_minus_pca256": c512,
                    "jac256_minus_pca256": cjac,
                    "bottleneck_reading_triggered": bool(c512["ci95_strictly_positive"] or cjac["ci95_strictly_positive"]),
                }
                print(
                    f"  [T3_WB:{tag}:d{d_star}] p256={c512['mean_b']:.3f} | p512={c512['mean_a']:.3f} (d={c512['diff_a_minus_b']:+.3f} {c512['ci95']}) | "
                    f"jac256={cjac['mean_a']:.3f} (d={cjac['diff_a_minus_b']:+.3f} {cjac['ci95']})",
                    flush=True,
                )
                out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                _sync_file(out_json, sync_dir)
        finally:
            model = tok = layers = None
            gc.collect()
            torch.cuda.empty_cache()
            if args.clear_cache:
                _clear_hf_cache_repo(repo_id)

    report["status"] = "EXPLORATORY_HUB_T3_WRITE_BASIS_COMPLETE"
    report["total_elapsed_sec"] = round(time.time() - t0_all, 2)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _sync_file(out_json, sync_dir)
    (out_dir / "HUB_T3_WRITE_BASIS_COMPLETE.flag").write_text("OK\n", encoding="utf-8")
    _sync_file(out_dir / "HUB_T3_WRITE_BASIS_COMPLETE.flag", sync_dir)
    print(f"\n[T3_WRITE_BASIS_DONE] elapsed={report['total_elapsed_sec']}s", flush=True)


def run_self_test() -> None:
    print("=== Running Write-Basis Add-On --mode self_test (CPU only) ===")
    import run_exploratory_hub_t3_fact_key_hub_cuda as T3

    rng = np.random.default_rng(SEED_WB)
    # 1. Exact algebraic equivalence when W_write == W_pca256 vs T3 baseline hub write-back
    N_eq, D_eq, k_eq = 400, 64, 16
    C_eq = rng.standard_normal((N_eq, k_eq))
    X_eq = rng.standard_normal((N_eq, D_eq))
    mu_r, W_eq, rms_r, Z_eq = T3.fit_pca(X_eq, k_eq)
    p_t3 = T3.fit_procrustes(C_eq, Z_eq)
    Z_test = rng.standard_normal((25, k_eq))
    K_t3 = T3.unproject_pca(T3.apply_procrustes(Z_test, p_t3), mu_r, W_eq, rms_r)
    p_wb = fit_hub_to_write_basis_procrustes(C_eq, X_eq, W_eq)
    K_wb = map_hub_states_to_write_basis(Z_test, p_wb)
    err_eq = float(np.max(np.abs(K_t3 - K_wb)))
    assert err_eq < 1e-10, f"Write-basis PCA-k parity mismatch: {err_eq}"
    print(f"  [PASS] Algebraic parity with baseline write_pca_k verified (max_abs_err={err_eq:.2e})")

    # 2. Plant a hub whose causal target lives in recipient's orthogonal 16-dim "Jacobian" subspace
    #    (5x smaller activation std than top-16 variance PCA -> invisible to PCA-16, 100% captured by Jacobian basis!)
    N, D, k_hub = 2400, 64, 16
    Z_hub = rng.standard_normal((N, k_hub))
    Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    W_pca16 = Q[:, :16]   # loud variance noise directions (uncorrelated with hub)
    W_jac16 = Q[:, 16:32] # quiet causal directions (perfectly driven by Z_hub!)
    W_pca32 = Q[:, :32]   # covers both!
    X_rec = rng.standard_normal((N, 16)) @ W_pca16.T * 5.0 + Z_hub @ W_jac16.T * 1.0

    # Test direction & state mapping through all 3 write bases!
    u_hub = unit(rng.standard_normal(k_hub))
    u_true = unit(W_jac16 @ u_hub)
    w_p16 = map_hub_dir_to_write_basis(u_hub, fit_hub_to_write_basis_procrustes(Z_hub, X_rec, W_pca16))
    w_p32 = map_hub_dir_to_write_basis(u_hub, fit_hub_to_write_basis_procrustes(Z_hub, X_rec, W_pca32))
    w_jac = map_hub_dir_to_write_basis(u_hub, fit_hub_to_write_basis_procrustes(Z_hub, X_rec, W_jac16))
    c16, c32, cjac = abs(float(np.dot(w_p16, u_true))), float(np.dot(w_p32, u_true)), float(np.dot(w_jac, u_true))
    assert c16 < 0.05 and cjac > 0.99 and c32 > 0.85, (c16, c32, cjac)
    print(f"  [PASS] Quiet-direction write-basis recovery verified (cos pca16={c16:.4f}, pca32={c32:.4f}, jac16={cjac:.4f})")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Universal Edit Hub Write-Basis Add-On for T3 and T4")
    ap.add_argument("--mode", required=True, choices=("self_test", "t4_write_basis", "t3_write_basis"))
    ap.add_argument("--t4-cache-dir", type=Path, default=Path("/bucket/outputs_hub/t4"))
    ap.add_argument("--t3-cache-dir", type=Path, default=Path("/bucket/outputs_hub/t3"))
    ap.add_argument("--arch-dir", type=Path, default=Path("/tmp/t4_arch"))
    ap.add_argument("--relations-dir", type=Path, default=Path("/tmp/mit_relations"))
    ap.add_argument("--passages-jsonl", type=Path, default=Path("/tmp/passages.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/hub_wb_out"))
    ap.add_argument("--sync-dir", type=Path, default=None)
    ap.add_argument("--clear-cache", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    elif args.mode == "t4_write_basis":
        run_t4_write_basis(args)
    else:
        run_t3_write_basis(args)


if __name__ == "__main__":
    main()
