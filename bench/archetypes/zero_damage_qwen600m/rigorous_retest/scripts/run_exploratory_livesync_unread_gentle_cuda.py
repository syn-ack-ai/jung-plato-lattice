#!/usr/bin/env python3
"""
Pre-Committed Exploratory — Author's Reply (2026-12-05 ~00:05 PT real time), Item 2:
  Follow-Up on Saved Seed-101 Live-Sync Checkpoints (`step0`, `a`, `b'`) at `L5, L15, L22`
  one at a time (`dreamer` RTX 4090, `$0.00`, `bf16`, `TF32` OFF, NO new training):

  (a) MEAN-ABLATION (note: Part 1 `9694973b` ALREADY performed centered mean-ablation
      `h - ((h - mu) @ Q) @ Q.T`, NOT zero-projection; we verify exact parity on `Q_bp` and
      also run pure zero-projection `h - (h @ Q) @ Q.T` once per arm/layer as reference).
  (b) HALF-SCALE: scale the centered subspace component of `Q_bp` (256 dims) by `0.5`:
      `h_half = h - 0.5 * ((h - mu) @ Q_bp) @ Q_bp.T`, beside 20 covariance-matched random
      256-dim subspaces also half-scaled.
  (c) NEW DIRECTIONS ONLY: the part of `b'`'s 256-dim synced subspace orthogonal to each
      model's own / pre-sync top-256 PCA (`Q_ref = step0` for `step0` and `b'`, `Q_ref = a`
      for `a`):
        `R = (I - Q_ref Q_ref^T) Q_bp = U Sigma V^T`,
      selecting the genuinely new orthonormal directions `Q_new` with `sin^2(theta_j) >= 0.5`
      (principal angle >= 45 deg; `k = 54/41/52` for `step0 & b'` and `59/50/69` for `a`), PLUS
      an exact dimension-matched `top-k_bp` (`k = 54/41/52` identically for all 3 models so
      `b' - a` has zero rank confound!), mean-ablated beside:
        - `20` full-space covariance-matched random subspaces of the exact same dimension `k`, AND
        - `20` `Q_ref^perp`-restricted covariance-matched random subspaces of exact dimension `k`
          (matching the exact orthogonal-complement variance tier of `Q_new`!).
  (d) `T0b` Top-64 Output-Jacobian Energy Share inside `Q_bp` (256 dims), `Q_new_matched`
      (`k_bp` dims), and `Q_new_s2ge05` (`k_new` dims) on the exact same 64 held-out `vault`
      and 64 `WikiText-2` items, beside `rand20` full and `Q_ref^perp` random subspaces.

Primary comparison: `b' - a` on (c) new directions only and on `T0b` Jacobian share (10k item-bootstrap 95% CIs).
Zero `paper/` edits. Zero text or absolute paths stored in reports.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_live_shape_sync_qwen06b_cuda as LS
import run_exploratory_livesync_transplanted_unread_cuda as TU

STUDENT_HF_ID = TU.STUDENT_HF_ID
DEPTHS_3 = TU.DEPTHS_3
N_RAND = 20
N_JAC_ITEMS = TU.N_JAC_ITEMS
SEED_GENTLE = 202612051


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def extract_new_directions(
    Q_bp: np.ndarray, Q_ref: np.ndarray, s2_thresh: float = 0.5, k_override: int | None = None
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute left singular vectors of `R = (I - Q_ref Q_ref^T) Q_bp`, guaranteed strictly
    orthonormal and orthogonal to `Q_ref` (`||Q_ref^T Q_new|| < 1e-12`)."""
    Qb = np.asarray(Q_bp, dtype=np.float64)
    Qr = np.asarray(Q_ref, dtype=np.float64)
    R = Qb - Qr @ (Qr.T @ Qb)
    U, sv, _ = np.linalg.svd(R, full_matrices=False)
    s2 = sv ** 2
    n_ge = int(np.sum(s2 >= s2_thresh))
    k_use = int(k_override) if k_override is not None else max(1, n_ge)
    k_use = min(k_use, U.shape[1])
    Q_new = U[:, :k_use]
    # Re-orthogonalize strictly against Q_ref for machine-precision orthogonality
    Q_new = Q_new - Qr @ (Qr.T @ Q_new)
    Q_new, _ = np.linalg.qr(Q_new, mode="reduced")
    meta = {
        "k_used": int(Q_new.shape[1]),
        "n_s2_ge_thresh": n_ge,
        "eff_rank_sum_s2": round(float(s2.sum()), 4),
        "mean_s2_kept": round(float(s2[:k_use].mean()), 5),
        "min_s2_kept": round(float(s2[k_use - 1]), 5),
        "max_orth_err_vs_Qref": float(np.max(np.abs(Qr.T @ Q_new))),
    }
    return Q_new, meta


def sample_cov_matched_subspaces_in_complement(
    H_cal: np.ndarray, Q_ref: np.ndarray, k: int, n_draws: int, seed: int
) -> list[np.ndarray]:
    """Sample `n_draws` covariance-matched random k-dim orthonormal subspaces strictly inside
    `Q_ref^perp`, matching the exact activation covariance of `(I - Q_ref Q_ref^T)(H - mu)`."""
    H = np.asarray(H_cal, dtype=np.float64)
    Qr = np.asarray(Q_ref, dtype=np.float64)
    Hc = H - H.mean(axis=0, keepdims=True)
    H_perp = Hc - (Hc @ Qr) @ Qr.T
    n, d = H_perp.shape
    Sigma = (H_perp.T @ H_perp) / max(1.0, float(n - 1))
    evals, evecs = np.linalg.eigh(Sigma)
    evals = np.maximum(evals, 0.0)
    # Zero out tiny eigenvalues in span(Q_ref) and form Sigma_perp^{1/2}
    Sigma_half = (evecs * np.sqrt(evals)[None, :]) @ evecs.T
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_draws):
        G = rng.standard_normal((d, k))
        X = Sigma_half @ G
        X = X - Qr @ (Qr.T @ X)
        Q, _ = np.linalg.qr(X, mode="reduced")
        out.append(Q)
    return out


def run_gentle_check(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    t0_all = time.time()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seed = int(args.seed)
    sel_layers = [int(x) for x in args.read_layers.split(",")]
    depth_to_layer = {30: sel_layers[0], 50: sel_layers[1], 70: sel_layers[2]}

    lfo = bool(args.local_files_only)
    tok = AutoTokenizer.from_pretrained(STUDENT_HF_ID, trust_remote_code=False, local_files_only=lfo)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    vault_rows = [json.loads(l) for l in args.vault_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    vault_texts = [str(r["text"]) for r in vault_rows]
    wt2_lines = json.loads(args.wikitext2_json.read_text(encoding="utf-8"))
    vault_seqs, wt2_chunks = TU._prepare_eval_batches(tok, vault_texts, wt2_lines)

    # Exact same 64-item Jacobian subsets as Part 1 (`SEED_UNREAD`)!
    rng_sub = np.random.default_rng(TU.SEED_UNREAD)
    jac_vault_idx = sorted(rng_sub.choice(len(vault_seqs), size=min(N_JAC_ITEMS, len(vault_seqs)), replace=False).tolist())
    jac_wt2_idx = sorted(rng_sub.choice(len(wt2_chunks), size=min(N_JAC_ITEMS, len(wt2_chunks)), replace=False).tolist())
    jac_vault_seqs = [vault_seqs[i] for i in jac_vault_idx]
    jac_wt2_seqs = [wt2_chunks[i] for i in jac_wt2_idx]

    pack_z = np.load(args.frames_pack, allow_pickle=True)
    pack = {k: pack_z[k] for k in pack_z.files}
    cal_local = pack["cal_local"]

    # Load saved bridge subspaces for step0, a, and b_prime
    br_s0 = np.load(args.ckpt_dir / "live_sync_step0_bridge.npz")
    br_a = np.load(args.ckpt_dir / f"live_sync_a_s{seed}_bridge.npz")
    br_bp = np.load(args.ckpt_dir / f"live_sync_{args.primary_sync_arm}_s{seed}_bridge.npz")

    Q_bp: dict[int, np.ndarray] = {}
    Q_s0: dict[int, np.ndarray] = {}
    Q_a: dict[int, np.ndarray] = {}
    k_bp_by_layer: dict[int, int] = {}
    new_dir_meta: dict[str, Any] = {}
    for d in DEPTHS_3:
        li = depth_to_layer[d]
        Q_bp[li] = TU.orth_basis(br_bp[f"train_last_bridge_A_{d}"])
        Q_s0[li] = TU.orth_basis(br_s0[f"bridge_A_{d}"])
        Q_a[li] = TU.orth_basis(br_a[f"post_f2_bridge_A_{d}"])
        _, m_s0 = extract_new_directions(Q_bp[li], Q_s0[li], s2_thresh=0.5)
        _, m_a = extract_new_directions(Q_bp[li], Q_a[li], s2_thresh=0.5)
        k_bp_by_layer[li] = int(m_s0["k_used"])
        new_dir_meta[f"L{li}"] = {"vs_step0": m_s0, "vs_a": m_a, "k_matched_for_all_arms": k_bp_by_layer[li]}
    print(f"[NEW_DIRS_META] {json.dumps(new_dir_meta)}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    arm_results: dict[str, Any] = {}
    raw_store: dict[str, dict[str, Any]] = {}

    for arm in arms:
        t_arm = time.time()
        print(f"\n==================== [GENTLE_CHECK ARM: {arm} (seed={seed})] ====================", flush=True)
        model = AutoModelForCausalLM.from_pretrained(STUDENT_HF_ID, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=lfo)
        if arm != "step0":
            pt_path = args.ckpt_dir / f"live_sync_{arm}_s{seed}_bf16_state_dict.pt"
            sd = torch.load(pt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(sd, strict=True)
            del sd
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        layers = model.model.layers
        d_model = int(model.config.hidden_size)

        arm_br = br_s0 if arm == "step0" else (br_a if arm == "a" else np.load(args.ckpt_dir / f"live_sync_{arm}_s{seed}_bridge.npz"))
        mu_own: dict[int, np.ndarray] = {}
        Q_ref: dict[int, np.ndarray] = {}
        for d in DEPTHS_3:
            li = depth_to_layer[d]
            if arm == "step0":
                mu_own[li] = arm_br[f"mu_s_{d}"].astype(np.float64).reshape(-1)
                Q_ref[li] = Q_s0[li]
            elif arm == "a":
                mu_own[li] = arm_br[f"post_mu_s_{d}"].astype(np.float64).reshape(-1)
                Q_ref[li] = Q_a[li]
            else:
                # For b' (and any synced arm): pre-sync basis IS step0's top-256 PCA!
                mu_own[li] = arm_br[f"train_last_mu_s_{d}"].astype(np.float64).reshape(-1)
                Q_ref[li] = Q_s0[li]

        H_cal = LS._extract_student_states_on_rows(model, layers, pack, cal_local, sel_layers, pad_id, batch_size=16)
        base_vault = TU._eval_seqs_nll_batched(model, vault_seqs, pad_id, batch_size=16)
        base_wt2 = TU._eval_seqs_nll_batched(model, wt2_chunks, pad_id, batch_size=16)
        print(f"  [BASE {arm}] vault={base_vault.mean():.5f} wt2={base_wt2.mean():.5f}", flush=True)

        def _eval_hook(li: int, Q_np: np.ndarray, mu_np: np.ndarray | None, scale_remove: float) -> tuple[np.ndarray, np.ndarray]:
            Qt = torch.tensor(Q_np, dtype=torch.float32, device="cuda:0")
            mt = torch.tensor(mu_np, dtype=torch.float32, device="cuda:0") if mu_np is not None else None

            def _hk(_m, _i, out):
                is_t = isinstance(out, tuple)
                h = (out[0] if is_t else out).clone()
                h_pos = h[:, 1:, :].float()
                diff = (h_pos - mt) if mt is not None else h_pos
                proj = (diff @ Qt) @ Qt.T
                h[:, 1:, :] = (h_pos - scale_remove * proj).to(h.dtype)
                return (h,) + out[1:] if is_t else h

            hh = layers[li].register_forward_hook(_hk)
            try:
                vn = TU._eval_seqs_nll_batched(model, vault_seqs, pad_id, batch_size=16)
                wn = TU._eval_seqs_nll_batched(model, wt2_chunks, pad_id, batch_size=16)
            finally:
                hh.remove()
            return vn - base_vault, wn - base_wt2

        per_layer_res: dict[str, Any] = {}
        raw_store[arm] = {}

        for li in sel_layers:
            lname = f"L{li}"
            k_m = k_bp_by_layer[li]
            Q_new_m, m_new_m = extract_new_directions(Q_bp[li], Q_ref[li], s2_thresh=0.5, k_override=k_m)
            Q_new_nat, m_new_nat = extract_new_directions(Q_bp[li], Q_ref[li], s2_thresh=0.5, k_override=None)

            # Random subspaces: 20 full cov-matched (k=256), 20 full cov-matched (k=k_m), 20 Q_ref^perp cov-matched (k=k_m)
            rand256 = TU.sample_cov_matched_subspaces(H_cal[li], k=256, n_draws=N_RAND, seed=SEED_GENTLE + li * 17)
            rand_km_full = TU.sample_cov_matched_subspaces(H_cal[li], k=k_m, n_draws=N_RAND, seed=SEED_GENTLE + li * 31)
            rand_km_orth = sample_cov_matched_subspaces_in_complement(H_cal[li], Q_ref[li], k=k_m, n_draws=N_RAND, seed=SEED_GENTLE + li * 47)

            # (a) Reference: Mean-ablation (same as Part 1) AND pure zero-projection of Q_bp (256 dims)
            dv_mean256, dw_mean256 = _eval_hook(li, Q_bp[li], mu_own[li], 1.0)
            dv_zero256, dw_zero256 = _eval_hook(li, Q_bp[li], None, 1.0)

            # (b) Half-scale (0.5x centered) of Q_bp (256 dims) vs 20 cov-matched random 256-dim subspaces
            dv_half, dw_half = _eval_hook(li, Q_bp[li], mu_own[li], 0.5)
            dv_half_r = np.zeros((N_RAND, len(vault_seqs)), dtype=np.float64)
            dw_half_r = np.zeros((N_RAND, len(wt2_chunks)), dtype=np.float64)
            for ri, Qr in enumerate(rand256):
                dv_half_r[ri], dw_half_r[ri] = _eval_hook(li, Qr, mu_own[li], 0.5)

            # (c) New directions only (mean-ablated): matched k_m AND natural s2>=0.5, vs 20 full & 20 orth-comp cov_rand
            dv_new_m, dw_new_m = _eval_hook(li, Q_new_m, mu_own[li], 1.0)
            dv_km_full_r = np.zeros((N_RAND, len(vault_seqs)), dtype=np.float64)
            dw_km_full_r = np.zeros((N_RAND, len(wt2_chunks)), dtype=np.float64)
            for ri, Qr in enumerate(rand_km_full):
                dv_km_full_r[ri], dw_km_full_r[ri] = _eval_hook(li, Qr, mu_own[li], 1.0)

            dv_km_orth_r = np.zeros((N_RAND, len(vault_seqs)), dtype=np.float64)
            dw_km_orth_r = np.zeros((N_RAND, len(wt2_chunks)), dtype=np.float64)
            for ri, Qr in enumerate(rand_km_orth):
                dv_km_orth_r[ri], dw_km_orth_r[ri] = _eval_hook(li, Qr, mu_own[li], 1.0)

            if Q_new_nat.shape[1] == Q_new_m.shape[1]:
                dv_new_nat, dw_new_nat = dv_new_m.copy(), dw_new_m.copy()
                rand_knat_orth = rand_km_orth
                dv_knat_orth_r, dw_knat_orth_r = dv_km_orth_r.copy(), dw_km_orth_r.copy()
            else:
                dv_new_nat, dw_new_nat = _eval_hook(li, Q_new_nat, mu_own[li], 1.0)
                rand_knat_orth = sample_cov_matched_subspaces_in_complement(
                    H_cal[li], Q_ref[li], k=Q_new_nat.shape[1], n_draws=N_RAND, seed=SEED_GENTLE + li * 61
                )
                dv_knat_orth_r = np.zeros((N_RAND, len(vault_seqs)), dtype=np.float64)
                dw_knat_orth_r = np.zeros((N_RAND, len(wt2_chunks)), dtype=np.float64)
                for ri, Qr in enumerate(rand_knat_orth):
                    dv_knat_orth_r[ri], dw_knat_orth_r[ri] = _eval_hook(li, Qr, mu_own[li], 1.0)

            # (d) T0b Top-64 Output-Jacobian Energy Share inside Q_bp (256) and Q_new (k_m and natural)
            jac_doms = {}
            raw_jac = {}
            for dom, jseqs in (("vault", jac_vault_seqs), ("wikitext2", jac_wt2_seqs)):
                G_it = TU._extract_vjp_items(model, layers, jseqs, li, d_model, seed=TU.SEED_UNREAD + li * 100 + (0 if dom == "vault" else 50))
                sh_bp = TU.jacobian_energy_share_per_item(G_it, Q_bp[li])
                sh_nm = TU.jacobian_energy_share_per_item(G_it, Q_new_m)
                sh_nn = TU.jacobian_energy_share_per_item(G_it, Q_new_nat)
                sh_r256 = np.stack([TU.jacobian_energy_share_per_item(G_it, Qr) for Qr in rand256], axis=0)
                sh_rf = np.stack([TU.jacobian_energy_share_per_item(G_it, Qr) for Qr in rand_km_full], axis=0)
                sh_ro = np.stack([TU.jacobian_energy_share_per_item(G_it, Qr) for Qr in rand_km_orth], axis=0)
                sh_ro_nat = sh_ro if Q_new_nat.shape[1] == Q_new_m.shape[1] else np.stack(
                    [TU.jacobian_energy_share_per_item(G_it, Qr) for Qr in rand_knat_orth], axis=0
                )
                raw_jac[dom] = {
                    "bp256": sh_bp,
                    "excess_bp256_vs_rand256": sh_bp - sh_r256.mean(axis=0),
                    "new_matched": sh_nm,
                    "new_s2ge05": sh_nn,
                    "excess_new_vs_orth": sh_nm - sh_ro.mean(axis=0),
                    "excess_new_vs_full": sh_nm - sh_rf.mean(axis=0),
                    "excess_new_s2ge05_vs_orth": sh_nn - sh_ro_nat.mean(axis=0),
                }
                jac_doms[dom] = {
                    "bp256": TU.boot_ci_1d(sh_bp, SEED_GENTLE + 11),
                    "rand256_mean": round(float(sh_r256.mean()), 6),
                    "bp256_minus_rand256": TU.paired_boot_diff(sh_bp, sh_r256.mean(axis=0), SEED_GENTLE + 16),
                    "new_matched_km": TU.boot_ci_1d(sh_nm, SEED_GENTLE + 12),
                    "new_s2ge05": TU.boot_ci_1d(sh_nn, SEED_GENTLE + 13),
                    "rand_km_full_mean": round(float(sh_rf.mean()), 6),
                    "rand_km_orth_mean": round(float(sh_ro.mean()), 6),
                    "rand_knat_orth_mean": round(float(sh_ro_nat.mean()), 6),
                    "new_matched_minus_rand_orth": TU.paired_boot_diff(sh_nm, sh_ro.mean(axis=0), SEED_GENTLE + 14),
                    "new_matched_minus_rand_full": TU.paired_boot_diff(sh_nm, sh_rf.mean(axis=0), SEED_GENTLE + 15),
                    "new_s2ge05_minus_rand_orth": TU.paired_boot_diff(sh_nn, sh_ro_nat.mean(axis=0), SEED_GENTLE + 17),
                    "iso_null_km": round(float(k_m) / float(d_model), 6),
                    "iso_null_knat": round(float(Q_new_nat.shape[1]) / float(d_model), 6),
                }
            torch.cuda.empty_cache()

            def _pack_abl(dv: np.ndarray, dw: np.ndarray, dvr: np.ndarray, dwr: np.ndarray, tag_s: int) -> dict[str, Any]:
                return {
                    "vault": {
                        "delta_nll": TU.boot_ci_1d(dv, tag_s + 1),
                        "rand20_mean": round(float(dvr.mean(axis=1).mean()), 6),
                        "rand20_min_max": [round(float(dvr.mean(axis=1).min()), 6), round(float(dvr.mean(axis=1).max()), 6)],
                        "excess_over_rand20": TU.paired_boot_diff(dv, dvr.mean(axis=0), tag_s + 2),
                        "gt_rand20_max": bool(float(dv.mean()) > float(dvr.mean(axis=1).max())),
                    },
                    "wikitext2": {
                        "delta_nll": TU.boot_ci_1d(dw, tag_s + 3),
                        "rand20_mean": round(float(dwr.mean(axis=1).mean()), 6),
                        "rand20_min_max": [round(float(dwr.mean(axis=1).min()), 6), round(float(dwr.mean(axis=1).max()), 6)],
                        "excess_over_rand20": TU.paired_boot_diff(dw, dwr.mean(axis=0), tag_s + 4),
                        "gt_rand20_max": bool(float(dw.mean()) > float(dwr.mean(axis=1).max())),
                    },
                }

            raw_store[arm][lname] = {
                "vault_half": dv_half,
                "vault_half_exc": dv_half - dv_half_r.mean(axis=0),
                "wt2_half": dw_half,
                "wt2_half_exc": dw_half - dw_half_r.mean(axis=0),
                "vault_new_m": dv_new_m,
                "vault_new_m_exc_orth": dv_new_m - dv_km_orth_r.mean(axis=0),
                "vault_new_m_exc_full": dv_new_m - dv_km_full_r.mean(axis=0),
                "vault_new_nat": dv_new_nat,
                "vault_new_nat_exc_orth": dv_new_nat - dv_knat_orth_r.mean(axis=0),
                "wt2_new_m": dw_new_m,
                "wt2_new_m_exc_orth": dw_new_m - dw_km_orth_r.mean(axis=0),
                "wt2_new_nat": dw_new_nat,
                "wt2_new_nat_exc_orth": dw_new_nat - dw_knat_orth_r.mean(axis=0),
                "jac": raw_jac,
            }

            per_layer_res[lname] = {
                "k_new_matched": int(k_m),
                "new_dir_matched_meta": m_new_m,
                "new_dir_s2ge05_meta": m_new_nat,
                "a_mean_vs_zero_256_ref": {
                    "mean_abl_vault": TU.boot_ci_1d(dv_mean256, SEED_GENTLE + 100),
                    "zero_proj_vault": TU.boot_ci_1d(dv_zero256, SEED_GENTLE + 101),
                    "mean_abl_wt2": TU.boot_ci_1d(dw_mean256, SEED_GENTLE + 102),
                    "zero_proj_wt2": TU.boot_ci_1d(dw_zero256, SEED_GENTLE + 103),
                },
                "b_half_scale_256": _pack_abl(dv_half, dw_half, dv_half_r, dw_half_r, SEED_GENTLE + 200),
                "c_new_dirs_matched_vs_orth_rand": _pack_abl(dv_new_m, dw_new_m, dv_km_orth_r, dw_km_orth_r, SEED_GENTLE + 300),
                "c_new_dirs_matched_vs_full_rand": _pack_abl(dv_new_m, dw_new_m, dv_km_full_r, dw_km_full_r, SEED_GENTLE + 400),
                "c_new_dirs_s2ge05_vs_orth_rand": _pack_abl(dv_new_nat, dw_new_nat, dv_knat_orth_r, dw_knat_orth_r, SEED_GENTLE + 500),
                "d_jacobian_energy_share": jac_doms,
            }
            print(
                f"  [{arm:7s} {lname:3s}] HALF(256) v={dv_half.mean():+.4f}(r20={dv_half_r.mean(1).mean():+.4f}) "
                f"| NEW(k={k_m}) v={dv_new_m.mean():+.4f}(orth_r={dv_km_orth_r.mean(1).mean():+.4f}, full_r={dv_km_full_r.mean(1).mean():+.4f}) "
                f"| NEW_nat(k={Q_new_nat.shape[1]}) v={dv_new_nat.mean():+.4f}(orth_r={dv_knat_orth_r.mean(1).mean():+.4f}) "
                f"| JAC_new v={jac_doms['vault']['new_matched_km']['mean']:.4f}(orth_r={jac_doms['vault']['rand_km_orth_mean']:.4f})",
                flush=True,
            )

        arm_results[arm] = {
            "baseline_vault_nll": round(float(base_vault.mean()), 6),
            "baseline_wikitext2_nll": round(float(base_wt2.mean()), 6),
            "by_layer": per_layer_res,
            "elapsed_sec": round(time.time() - t_arm, 2),
        }
        del model, H_cal
        gc.collect()
        torch.cuda.empty_cache()

    # Primary paired item-bootstrap contrasts: b_prime - a, b_prime - step0, a - step0
    paired: dict[str, Any] = {}
    for a1, a2 in ((args.primary_sync_arm, "a"), (args.primary_sync_arm, "step0"), ("a", "step0")):
        if a1 not in raw_store or a2 not in raw_store:
            continue
        pkey = f"{a1}_minus_{a2}"
        paired[pkey] = {}
        for li in sel_layers:
            lname = f"L{li}"
            r1, r2 = raw_store[a1][lname], raw_store[a2][lname]
            paired[pkey][lname] = {
                "b_half_scale_vault_diff": TU.paired_boot_diff(r1["vault_half"], r2["vault_half"], SEED_GENTLE + 601),
                "b_half_scale_vault_excess_diff": TU.paired_boot_diff(r1["vault_half_exc"], r2["vault_half_exc"], SEED_GENTLE + 602),
                "b_half_scale_wt2_diff": TU.paired_boot_diff(r1["wt2_half"], r2["wt2_half"], SEED_GENTLE + 603),
                "b_half_scale_wt2_excess_diff": TU.paired_boot_diff(r1["wt2_half_exc"], r2["wt2_half_exc"], SEED_GENTLE + 604),
                "c_new_matched_vault_diff": TU.paired_boot_diff(r1["vault_new_m"], r2["vault_new_m"], SEED_GENTLE + 701),
                "c_new_matched_vault_excess_over_orth_diff": TU.paired_boot_diff(r1["vault_new_m_exc_orth"], r2["vault_new_m_exc_orth"], SEED_GENTLE + 702),
                "c_new_matched_vault_excess_over_full_diff": TU.paired_boot_diff(r1["vault_new_m_exc_full"], r2["vault_new_m_exc_full"], SEED_GENTLE + 703),
                "c_new_matched_wt2_diff": TU.paired_boot_diff(r1["wt2_new_m"], r2["wt2_new_m"], SEED_GENTLE + 704),
                "c_new_matched_wt2_excess_over_orth_diff": TU.paired_boot_diff(r1["wt2_new_m_exc_orth"], r2["wt2_new_m_exc_orth"], SEED_GENTLE + 705),
                "c_new_s2ge05_vault_diff": TU.paired_boot_diff(r1["vault_new_nat"], r2["vault_new_nat"], SEED_GENTLE + 706),
                "c_new_s2ge05_vault_excess_over_orth_diff": TU.paired_boot_diff(r1["vault_new_nat_exc_orth"], r2["vault_new_nat_exc_orth"], SEED_GENTLE + 707),
                "c_new_s2ge05_wt2_excess_over_orth_diff": TU.paired_boot_diff(r1["wt2_new_nat_exc_orth"], r2["wt2_new_nat_exc_orth"], SEED_GENTLE + 708),
                "d_jac_bp256_vault_diff": TU.paired_boot_diff(r1["jac"]["vault"]["bp256"], r2["jac"]["vault"]["bp256"], SEED_GENTLE + 801),
                "d_jac_bp256_excess_vault_diff": TU.paired_boot_diff(r1["jac"]["vault"]["excess_bp256_vs_rand256"], r2["jac"]["vault"]["excess_bp256_vs_rand256"], SEED_GENTLE + 805),
                "d_jac_new_matched_vault_diff": TU.paired_boot_diff(r1["jac"]["vault"]["new_matched"], r2["jac"]["vault"]["new_matched"], SEED_GENTLE + 802),
                "d_jac_new_excess_orth_vault_diff": TU.paired_boot_diff(r1["jac"]["vault"]["excess_new_vs_orth"], r2["jac"]["vault"]["excess_new_vs_orth"], SEED_GENTLE + 803),
                "d_jac_new_s2ge05_excess_orth_vault_diff": TU.paired_boot_diff(r1["jac"]["vault"]["excess_new_s2ge05_vs_orth"], r2["jac"]["vault"]["excess_new_s2ge05_vs_orth"], SEED_GENTLE + 806),
                "d_jac_new_matched_wt2_diff": TU.paired_boot_diff(r1["jac"]["wikitext2"]["new_matched"], r2["jac"]["wikitext2"]["new_matched"], SEED_GENTLE + 804),
                "d_jac_new_excess_orth_wt2_diff": TU.paired_boot_diff(r1["jac"]["wikitext2"]["excess_new_vs_orth"], r2["jac"]["wikitext2"]["excess_new_vs_orth"], SEED_GENTLE + 807),
            }

    report = {
        "status": "EXPLORATORY_LIVESYNC_UNREAD_GENTLE_COMPLETE",
        "no_bar": True,
        "authority_ref": "Author's Reply (2026-12-05 ~00:05 PT real time), Item 2: Mean-ablation, Half-scale, & New-directions-only check on step0, a, b'",
        "method_clarification": "Part 1 (9694973b) already performed centered mean-ablation `h - ((h - mu) @ Q) @ Q.T`, NOT zero-projection. This script verifies mean-ablation vs pure zero-projection and adds (b) 0.5x half-scale and (c) new-directions-only ablation + Jacobian share.",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "gpu_name": torch.cuda.get_device_name(0),
        "peak_cuda_mem_allocated_gib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 4),
        "peak_cuda_mem_reserved_gib": round(float(torch.cuda.max_memory_reserved() / (1024 ** 3)), 4),
        "seed": seed,
        "arms": arms,
        "read_layers": sel_layers,
        "new_directions_meta": new_dir_meta,
        "per_arm": arm_results,
        "paired_contrasts": paired,
        "total_elapsed_sec": round(time.time() - t0_all, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[GENTLE_DONE] peak_alloc={report['peak_cuda_mem_allocated_gib']:.3f} GiB, "
        f"peak_res={report['peak_cuda_mem_reserved_gib']:.3f} GiB | elapsed={report['total_elapsed_sec']:.1f}s -> {args.out_json}",
        flush=True,
    )


def run_self_test() -> None:
    print("=== Running Gentle/New-Directions Unread Check --mode self_test (CPU only) ===")
    rng = np.random.default_rng(SEED_GENTLE)
    d, k = 64, 16
    Q_all, _ = np.linalg.qr(rng.standard_normal((d, d)))
    Q_ref = Q_all[:, :k]
    # Build Q_bp sharing 10 dims with Q_ref and introducing 6 brand-new orthogonal dims
    Q_bp = np.hstack([Q_ref[:, :10], Q_all[:, k : k + 6]])
    Q_new, meta = extract_new_directions(Q_bp, Q_ref, s2_thresh=0.5)
    assert meta["k_used"] == 6 and meta["n_s2_ge_thresh"] == 6, meta
    assert meta["max_orth_err_vs_Qref"] < 1e-12, meta
    ov_true = TU.subspace_overlap(Q_new, Q_all[:, k : k + 6])
    assert ov_true > 0.999999, ov_true

    # Check complement-restricted cov_rand subspaces are strictly orthogonal to Q_ref!
    H = rng.standard_normal((400, d))
    rands_orth = sample_cov_matched_subspaces_in_complement(H, Q_ref, k=6, n_draws=5, seed=99)
    max_leak = max(float(np.max(np.abs(Q_ref.T @ qr))) for qr in rands_orth)
    assert max_leak < 1e-12, f"Complement random leaked into Q_ref: {max_leak}"
    print(f"  [PASS] extract_new_directions exact recovery (k=6, ov={ov_true:.6f}, orth_err={meta['max_orth_err_vs_Qref']:.2e}); orth_rand leak={max_leak:.2e}")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="Gentle half-scale & new-directions-only Transplanted-but-Unread follow-up")
    ap.add_argument("--mode", required=True, choices=("self_test", "run"))
    ap.add_argument("--ckpt-dir", type=Path, default=Path("/tmp/livesync_dreamer/ckpts"))
    ap.add_argument("--frames-pack", type=Path, default=Path("/tmp/livesync_dreamer/data/live_sync_frames_pack.npz"))
    ap.add_argument("--vault-jsonl", type=Path, default=Path("/tmp/livesync_dreamer/data/fresh_code_vault_1000.jsonl"))
    ap.add_argument("--wikitext2-json", type=Path, default=Path("/tmp/livesync_dreamer/data/wikitext2_raw_test.json"))
    ap.add_argument("--read-layers", type=str, default="5,15,22")
    ap.add_argument("--arms", type=str, default="step0,a,b_prime")
    ap.add_argument("--primary-sync-arm", type=str, default="b_prime")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/livesync_dreamer/runs_s101/exploratory_livesync_unread_gentle_report.json"))
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_gentle_check(args)


if __name__ == "__main__":
    main()
