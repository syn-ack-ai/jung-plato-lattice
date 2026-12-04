#!/usr/bin/env python3
"""
Pre-Registered Exploratory Universal Edit Hub — T1: Cross-Family Onboarding & Hub-vs-Direct
Per-Item Displacement Geometry on Cached Sec 4.1 Base States (CPU ONLY, Zero GPU Spend).

Authority: Author's Reply (2026-12-04 ~15:50 PT), Section D (T1) & Section F.
Pre-committed STRICTLY BEFORE running. Base checkpoints only (bf16, TF32 OFF, native BOS).
Zero training. Zero Mac jobs. Zero paper/ edits.

Protocol (Section D, T1):
  - Models: 5 independent bf16 base families (`gemma4_31b_base`, `qwen35_9b_base`,
    `mistral7b_base`, `olmo3_7b_base`, `llama31_8b_base`) + 2 smaller base joiners
    (`gemma4_e4b_base`, `qwen3_06b_base`), loaded from cached Wave B2 `sec41_states_<mk>.npz`
    (`3,598` passages of `passages.jsonl`, SHA-256 `bddc080b...`).
  - Strict 3-way disjoint domain-stratified passage split (`seed=202612041`):
      1. `hub_fit` (1,400 passages): fit and FREEZE the 4-family GPA consensus hub U in R^k.
      2. `joiner_cal` (1,200 passages, strictly disjoint): run compatibility screen for the
         5th held-out family, attach it to the frozen 4-family hub via closed-form Orthogonal
         Procrustes, and fit rank-matched direct pairwise maps (same rank k, same 1,200
         calibration passages) + shuffled-correspondence control (5 seeds).
      3. `eval_test` (998 strictly held-out passages): evaluate paired within-domain per-item
         displacements Delta_i = x_i - x_{pi(i)} (deterministic derangement pi within domain,
         zero overlap) across all 40 directed onboarding pairs (5 held-out families x 4 partners
         x 2 directions: joiner_as_donor & joiner_as_recipient).
  - Depths & Widths: `30, 50, 70, 85%` (primary read `word_mean` + companion `clause_end`),
    widths `k = 256` (primary) and `k = 512` (secondary).
  - Locked Section D T1 Reading (stated strictly before running):
      `T1_PASS` iff hub retains >= 80% of rank-matched direct's per-item direction agreement
      (mean cosine similarity on held-out displacements) AND beats shuffled correspondence
      with paired bootstrap 95% CI > 0.
      Local neighbour overlap (`kNN@10` & `top-1` retrieval against untouched held-out target
      anchors) is reported separately alongside normalized distance error.
  - Privacy Firewall: ZERO passage text stored in JSON or stdout.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

EXPECTED_PASSAGES_SHA256 = "bddc080b0e4c9084f34924135c3af6877584f178f1e6c2c4d33af74a6d160c60"
FAMILIES_5 = (
    "gemma4_31b_base",
    "qwen35_9b_base",
    "mistral7b_base",
    "olmo3_7b_base",
    "llama31_8b_base",
)
EXTRA_JOINERS_2 = ("gemma4_e4b_base", "qwen3_06b_base")
JOINER_OWN_FAMILY = {
    "gemma4_e4b_base": "gemma4_31b_base",
    "qwen3_06b_base": "qwen35_9b_base",
}
DEPTHS_4 = (30, 50, 70, 85)
WIDTHS_2 = (256, 512)
READS_2 = (("word_mean", "tr_word_mean"), ("clause_end", "tr_clause_end"))
SEED_SPLIT = 202612041
SEED_BOOT = 202612049
N_BOOT = 2000
N_SHUF_SEEDS = 5


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def make_disjoint_3way_split(domains: list[str], seed: int = SEED_SPLIT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified 3-way disjoint split: ~1,400 hub_fit / ~1,200 joiner_cal / ~998 eval_test."""
    rng = np.random.default_rng(seed)
    by_dom: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(domains):
        by_dom[d].append(i)
    n_tot = len(domains)
    s1, s2, s3 = [], [], []
    for d in sorted(by_dom.keys()):
        arr = np.array(by_dom[d], dtype=np.int32)
        rng.shuffle(arr)
        nd = len(arr)
        n1 = int(round(nd * (1400.0 / 3598.0)))
        n2 = int(round(nd * (1200.0 / 3598.0)))
        s1.extend(arr[:n1].tolist())
        s2.extend(arr[n1 : n1 + n2].tolist())
        s3.extend(arr[n1 + n2 :].tolist())
    a1, a2, a3 = np.sort(np.array(s1, dtype=np.int32)), np.sort(np.array(s2, dtype=np.int32)), np.sort(np.array(s3, dtype=np.int32))
    assert len(set(a1.tolist()) & set(a2.tolist())) == 0
    assert len(set(a1.tolist()) & set(a3.tolist())) == 0
    assert len(set(a2.tolist()) & set(a3.tolist())) == 0
    assert len(a1) + len(a2) + len(a3) == n_tot
    return a1, a2, a3


def make_within_domain_derangement(domains_eval: list[str], seed: int = SEED_SPLIT + 7) -> np.ndarray:
    """Deterministic within-domain derangement pi[i] != i for every eval item i."""
    rng = np.random.default_rng(seed)
    by_dom: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(domains_eval):
        by_dom[d].append(i)
    pi = np.arange(len(domains_eval), dtype=np.int32)
    for d in sorted(by_dom.keys()):
        idx = np.array(by_dom[d], dtype=np.int32)
        assert len(idx) >= 2
        perm = rng.permutation(idx)
        # Cyclic shift of random permutation guarantees exact derangement with zero fixed points
        shifted = np.roll(perm, 1)
        for src, dst in zip(perm.tolist(), shifted.tolist()):
            pi[src] = dst
    assert np.all(pi != np.arange(len(domains_eval)))
    for i, j in enumerate(pi.tolist()):
        assert domains_eval[i] == domains_eval[j]
    return pi


def fit_pca(X_tr: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, float]:
    Xd = np.asarray(X_tr, dtype=np.float64)
    mu = Xd.mean(axis=0, keepdims=True)
    Xc = Xd - mu
    n, p = Xc.shape
    k_eff = min(int(k), n - 1, p)
    if p <= n:
        cov = (Xc.T @ Xc) / float(n)
        vals, vecs = np.linalg.eigh(cov)
        V = vecs[:, np.argsort(vals)[::-1][:k_eff]]
    else:
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        V = vt[:k_eff].T
    Z = Xc @ V
    rms = max(1e-12, float(np.sqrt(np.mean(Z ** 2))))
    return mu, V, rms


def apply_pca(X: np.ndarray, pca: tuple[np.ndarray, np.ndarray, float]) -> np.ndarray:
    mu, V, rms = pca
    return ((np.asarray(X, dtype=np.float64) - mu) @ V) / rms


def invert_pca_delta(dZ: np.ndarray, pca: tuple[np.ndarray, np.ndarray, float]) -> np.ndarray:
    _, V, rms = pca
    return (np.asarray(dZ, dtype=np.float64) * rms) @ V.T


def fit_procrustes_map(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    mu_a = A.mean(axis=0, keepdims=True)
    mu_b = B.mean(axis=0, keepdims=True)
    Ac, Bc = A - mu_a, B - mu_b
    U, _, Vt = np.linalg.svd(Bc.T @ Ac, full_matrices=False)
    R = U @ Vt
    s = float(np.linalg.norm(Bc, "fro") / max(1e-12, np.linalg.norm(Ac @ R.T, "fro")))
    return mu_a, mu_b, R, s


def apply_procrustes_map(A: np.ndarray, params: tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> np.ndarray:
    mu_a, mu_b, R, s = params
    return mu_b + s * ((np.asarray(A, dtype=np.float64) - mu_a) @ R.T)


def apply_procrustes_delta(dA: np.ndarray, params: tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> np.ndarray:
    _, _, R, s = params
    return s * (np.asarray(dA, dtype=np.float64) @ R.T)


def invert_procrustes_delta(dB: np.ndarray, params: tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> np.ndarray:
    _, _, R, s = params
    return (np.asarray(dB, dtype=np.float64) @ R) / max(1e-12, s)


def fit_gpa_consensus(Z_list: list[np.ndarray], n_iters: int = 10) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]]:
    C = Z_list[0].copy()
    for _ in range(n_iters):
        aligned = [apply_procrustes_map(Z, fit_procrustes_map(Z, C)) for Z in Z_list]
        C = np.mean(aligned, axis=0)
        C = C - C.mean(axis=0, keepdims=True)
        C = C / max(1e-12, float(np.sqrt(np.mean(C ** 2))))
    rots = [fit_procrustes_map(Z, C) for Z in Z_list]
    raw = np.mean([apply_procrustes_map(Z, r) for Z, r in zip(Z_list, rots)], axis=0)
    mu = raw.mean(axis=0, keepdims=True)
    rms = max(1e-12, float(np.sqrt(np.mean((raw - mu) ** 2))))
    C_final = (raw - mu) / rms
    rots_final = [fit_procrustes_map(Z, C_final) for Z in Z_list]
    return C_final, rots_final


def row_cosines(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    na = np.maximum(1e-12, np.linalg.norm(A, axis=1))
    nb = np.maximum(1e-12, np.linalg.norm(B, axis=1))
    return np.sum(A * B, axis=1) / (na * nb)


def normalized_dist_errors(A_hat: np.ndarray, A_true: np.ndarray) -> np.ndarray:
    num = np.linalg.norm(A_hat - A_true, axis=1)
    den = np.maximum(1e-12, np.linalg.norm(A_true, axis=1))
    return num / den


def local_neighbour_metrics(X_pred: np.ndarray, X_true: np.ndarray, k_nn: int = 10) -> dict[str, float]:
    """Compute top-1 retrieval accuracy against untouched held-out target anchors AND
    local kNN@10 overlap between predicted target points and true target points."""
    P = X_pred / np.maximum(1e-12, np.linalg.norm(X_pred, axis=1, keepdims=True))
    T = X_true / np.maximum(1e-12, np.linalg.norm(X_true, axis=1, keepdims=True))
    S_pt = P @ T.T
    top1 = float(np.mean(np.argmax(S_pt, axis=1) == np.arange(len(T))))

    # kNN@10 overlap (exclude self on true-true; compare top-10 anchors in T around P[i] vs T[i])
    S_tt = T @ T.T
    np.fill_diagonal(S_tt, -1e9)
    # Exclude exact index i from S_pt for kNN overlap so trivial self-match doesn't inflate neighbourhood
    S_pt_noself = S_pt.copy()
    np.fill_diagonal(S_pt_noself, -1e9)
    nn_true = np.argpartition(-S_tt, kth=k_nn, axis=1)[:, :k_nn]
    nn_pred = np.argpartition(-S_pt_noself, kth=k_nn, axis=1)[:, :k_nn]
    overlaps = [len(set(nn_true[i].tolist()) & set(nn_pred[i].tolist())) / float(k_nn) for i in range(len(T))]
    return {
        "anchor_top1_retrieval": round(top1, 6),
        "knn10_overlap": round(float(np.mean(overlaps)), 6),
    }


def ci95(arr: np.ndarray) -> list[float]:
    return [round(float(np.quantile(arr, 0.025)), 6), round(float(np.quantile(arr, 0.975)), 6)]


def eval_t1_cell(
    X_by_model: dict[str, np.ndarray],
    idx_hub: np.ndarray,
    idx_cal: np.ndarray,
    idx_ev: np.ndarray,
    pi_ev: np.ndarray,
    k: int,
    boot_idx: np.ndarray,
    extra_joiners: list[str],
    seed_base: int,
) -> dict[str, Any]:
    """Run full 5-fold leave-one-family-out T1 onboarding + compatibility screen + hub vs direct vs shuffled."""
    # Fit each model's own PCA-k strictly on hub_fit (for 4 core families) or joiner_cal (for the held-out joiner!)
    # Note: zero eval_test leakage!
    pca_on_hub = {m: fit_pca(X_by_model[m][idx_hub], k) for m in FAMILIES_5}
    pca_on_cal = {m: fit_pca(X_by_model[m][idx_cal], k) for m in list(FAMILIES_5) + extra_joiners}

    compat_screen: dict[str, Any] = {}
    pair_records: list[dict[str, Any]] = []
    # Accumulate per-item cosine arrays across all 40 directed held-out onboarding pairs for exact paired bootstrap
    hub_cos_k_list, dir_cos_k_list, shuf_cos_k_list = [], [], []
    hub_cos_nat_list, dir_cos_nat_list, shuf_cos_nat_list = [], [], []
    hub_err_k_list, dir_err_k_list = [], []
    role_buckets: dict[str, dict[str, list[np.ndarray]]] = {
        "joiner_as_donor": {"hub": [], "dir": [], "shuf": [], "hub_nat": [], "dir_nat": []},
        "joiner_as_recipient": {"hub": [], "dir": [], "shuf": [], "hub_nat": [], "dir_nat": []},
    }
    knn_hub_all, knn_dir_all, top1_hub_all, top1_dir_all = [], [], [], []

    for f_i, held_m in enumerate(FAMILIES_5):
        core_4 = [m for m in FAMILIES_5 if m != held_m]

        # 1. Fit & FREEZE 4-family GPA hub strictly on idx_hub (1,400 passages)
        Z_core_hub = [apply_pca(X_by_model[m][idx_hub], pca_on_hub[m]) for m in core_4]
        _, core_rots = fit_gpa_consensus(Z_core_hub, n_iters=10)
        core_rot_map = {m: r for m, r in zip(core_4, core_rots)}

        # 2. Project core 4 onto the DISJOINT joiner_cal split (1,200 passages) through their FROZEN hub maps
        U_cal_ref = np.mean(
            [apply_procrustes_map(apply_pca(X_by_model[m][idx_cal], pca_on_hub[m]), core_rot_map[m]) for m in core_4],
            axis=0,
        )

        # 3. Attach held_m strictly from DISJOINT joiner_cal (PCA + Procrustes to frozen U_cal_ref)
        pca_held = pca_on_cal[held_m]
        Z_held_cal = apply_pca(X_by_model[held_m][idx_cal], pca_held)
        rot_held_to_U = fit_procrustes_map(Z_held_cal, U_cal_ref)

        # Compatibility screen on eval_test: held_m mapped to frozen hub vs 4-family frozen hub on eval_test
        U_ev_ref = np.mean(
            [apply_procrustes_map(apply_pca(X_by_model[m][idx_ev], pca_on_hub[m]), core_rot_map[m]) for m in core_4],
            axis=0,
        )
        Z_held_ev = apply_pca(X_by_model[held_m][idx_ev], pca_held)
        U_held_ev = apply_procrustes_map(Z_held_ev, rot_held_to_U)
        scr_nb = local_neighbour_metrics(U_held_ev, U_ev_ref, k_nn=10)
        scr_cos = float(np.mean(row_cosines(U_held_ev, U_ev_ref)))
        compat_screen[held_m] = {
            "hub_eval_top1_retrieval": scr_nb["anchor_top1_retrieval"],
            "hub_eval_knn10_overlap": scr_nb["knn10_overlap"],
            "hub_eval_mean_cos": round(scr_cos, 6),
            "passes_screen_top1_ge_010": bool(scr_nb["anchor_top1_retrieval"] >= 0.10),
        }

        # 4. Score all 8 directed onboarding pairs involving held_m (4 as donor, 4 as recipient)
        for p_i, partner in enumerate(core_4):
            pca_part = pca_on_hub[partner]
            Z_part_cal = apply_pca(X_by_model[partner][idx_cal], pca_part)
            Z_part_ev = apply_pca(X_by_model[partner][idx_ev], pca_part)

            for role, src, dst, pca_s, pca_d, Zs_cal, Zd_cal, Zs_ev, Zd_ev, rot_s, rot_d in (
                ("joiner_as_donor", held_m, partner, pca_held, pca_part, Z_held_cal, Z_part_cal, Z_held_ev, Z_part_ev, rot_held_to_U, core_rot_map[partner]),
                ("joiner_as_recipient", partner, held_m, pca_part, pca_held, Z_part_cal, Z_held_cal, Z_part_ev, Z_held_ev, core_rot_map[partner], rot_held_to_U),
            ):
                # True held-out displacements in PCA-k and native R^{d_dst}
                dZs = Zs_ev - Zs_ev[pi_ev]
                dZd_true = Zd_ev - Zd_ev[pi_ev]
                Xd_ev = X_by_model[dst][idx_ev].astype(np.float64)
                dXd_true = Xd_ev - Xd_ev[pi_ev]

                # (A) Hub transport: src -> frozen U -> dst
                dU = apply_procrustes_delta(dZs, rot_s)
                dZd_hub = invert_procrustes_delta(dU, rot_d)
                dXd_hub = invert_pca_delta(dZd_hub, pca_d)
                # Point prediction for anchor retrieval / kNN@10 overlap
                Zd_ev_hub_pt = apply_procrustes_map(Zs_ev, rot_s)
                _, mu_b_d, R_d, s_d = rot_d
                Zd_ev_hub_pt = rot_d[0] + ((Zd_ev_hub_pt - mu_b_d) @ R_d) / max(1e-12, s_d)

                # (B) Rank-matched direct pairwise (same rank k, same 1,200 joiner_cal passages!)
                rot_dir = fit_procrustes_map(Zs_cal, Zd_cal)
                dZd_dir = apply_procrustes_delta(dZs, rot_dir)
                dXd_dir = invert_pca_delta(dZd_dir, pca_d)
                Zd_ev_dir_pt = apply_procrustes_map(Zs_ev, rot_dir)

                # (C) Shuffled correspondence control (5 seeds on joiner_cal)
                sh_cos_k_seeds = []
                sh_cos_nat_seeds = []
                for s_i in range(N_SHUF_SEEDS):
                    rng_sh = np.random.default_rng(seed_base + f_i * 1000 + p_i * 100 + s_i)
                    perm_c = rng_sh.permutation(len(Zs_cal))
                    rot_sh = fit_procrustes_map(Zs_cal[perm_c], Zd_cal)
                    dZd_sh = apply_procrustes_delta(dZs, rot_sh)
                    sh_cos_k_seeds.append(row_cosines(dZd_sh, dZd_true))
                    sh_cos_nat_seeds.append(row_cosines(invert_pca_delta(dZd_sh, pca_d), dXd_true))
                c_sh_k = np.mean(np.stack(sh_cos_k_seeds, axis=0), axis=0)
                c_sh_nat = np.mean(np.stack(sh_cos_nat_seeds, axis=0), axis=0)

                c_hub_k = row_cosines(dZd_hub, dZd_true)
                c_dir_k = row_cosines(dZd_dir, dZd_true)
                c_hub_nat = row_cosines(dXd_hub, dXd_true)
                c_dir_nat = row_cosines(dXd_dir, dXd_true)
                e_hub_k = normalized_dist_errors(dZd_hub, dZd_true)
                e_dir_k = normalized_dist_errors(dZd_dir, dZd_true)

                nb_hub = local_neighbour_metrics(Zd_ev_hub_pt, Zd_ev, k_nn=10)
                nb_dir = local_neighbour_metrics(Zd_ev_dir_pt, Zd_ev, k_nn=10)

                hub_cos_k_list.append(c_hub_k)
                dir_cos_k_list.append(c_dir_k)
                shuf_cos_k_list.append(c_sh_k)
                hub_cos_nat_list.append(c_hub_nat)
                dir_cos_nat_list.append(c_dir_nat)
                shuf_cos_nat_list.append(c_sh_nat)
                hub_err_k_list.append(e_hub_k)
                dir_err_k_list.append(e_dir_k)
                role_buckets[role]["hub"].append(c_hub_k)
                role_buckets[role]["dir"].append(c_dir_k)
                role_buckets[role]["shuf"].append(c_sh_k)
                role_buckets[role]["hub_nat"].append(c_hub_nat)
                role_buckets[role]["dir_nat"].append(c_dir_nat)
                knn_hub_all.append(nb_hub["knn10_overlap"])
                knn_dir_all.append(nb_dir["knn10_overlap"])
                top1_hub_all.append(nb_hub["anchor_top1_retrieval"])
                top1_dir_all.append(nb_dir["anchor_top1_retrieval"])

                pair_records.append({
                    "held_out_family": held_m,
                    "role": role,
                    "src": src,
                    "dst": dst,
                    "hub_dir_agree_k": round(float(c_hub_k.mean()), 6),
                    "direct_dir_agree_k": round(float(c_dir_k.mean()), 6),
                    "shuffled_dir_agree_k": round(float(c_sh_k.mean()), 6),
                    "retention_k": round(float(c_hub_k.mean() / max(1e-12, c_dir_k.mean())), 6),
                    "hub_dir_agree_native": round(float(c_hub_nat.mean()), 6),
                    "direct_dir_agree_native": round(float(c_dir_nat.mean()), 6),
                    "retention_native": round(float(c_hub_nat.mean() / max(1e-12, c_dir_nat.mean())), 6),
                    "hub_norm_dist_err_k": round(float(e_hub_k.mean()), 6),
                    "direct_norm_dist_err_k": round(float(e_dir_k.mean()), 6),
                    "hub_knn10": nb_hub["knn10_overlap"],
                    "direct_knn10": nb_dir["knn10_overlap"],
                    "hub_top1": nb_hub["anchor_top1_retrieval"],
                    "direct_top1": nb_dir["anchor_top1_retrieval"],
                })

    # Extra smaller base joiners compatibility screen (attached to 4-family hub excluding own family)
    for ej in extra_joiners:
        own_f = JOINER_OWN_FAMILY[ej]
        core_4 = [m for m in FAMILIES_5 if m != own_f]
        Z_core_hub = [apply_pca(X_by_model[m][idx_hub], pca_on_hub[m]) for m in core_4]
        _, core_rots = fit_gpa_consensus(Z_core_hub, n_iters=10)
        core_rot_map = {m: r for m, r in zip(core_4, core_rots)}
        U_cal_ref = np.mean([apply_procrustes_map(apply_pca(X_by_model[m][idx_cal], pca_on_hub[m]), core_rot_map[m]) for m in core_4], axis=0)
        U_ev_ref = np.mean([apply_procrustes_map(apply_pca(X_by_model[m][idx_ev], pca_on_hub[m]), core_rot_map[m]) for m in core_4], axis=0)
        Z_ej_cal = apply_pca(X_by_model[ej][idx_cal], pca_on_cal[ej])
        rot_ej = fit_procrustes_map(Z_ej_cal, U_cal_ref)
        U_ej_ev = apply_procrustes_map(apply_pca(X_by_model[ej][idx_ev], pca_on_cal[ej]), rot_ej)
        scr_nb = local_neighbour_metrics(U_ej_ev, U_ev_ref, k_nn=10)
        compat_screen[ej] = {
            "excluded_own_family": own_f,
            "hub_eval_top1_retrieval": scr_nb["anchor_top1_retrieval"],
            "hub_eval_knn10_overlap": scr_nb["knn10_overlap"],
            "hub_eval_mean_cos": round(float(np.mean(row_cosines(U_ej_ev, U_ev_ref))), 6),
            "passes_screen_top1_ge_010": bool(scr_nb["anchor_top1_retrieval"] >= 0.10),
        }

    # Aggregate across all 40 directed onboarding pairs using shared item-bootstrap
    def _agg(h_list, d_list, s_list):
        h_item = np.mean(np.stack(h_list, axis=0), axis=0)
        d_item = np.mean(np.stack(d_list, axis=0), axis=0)
        s_item = np.mean(np.stack(s_list, axis=0), axis=0)
        hb = h_item[boot_idx].mean(axis=1)
        db = d_item[boot_idx].mean(axis=1)
        sb = s_item[boot_idx].mean(axis=1)
        ret_b = hb / np.maximum(1e-12, db)
        diff_sh_b = hb - sb
        ret_pt = float(h_item.mean() / max(1e-12, d_item.mean()))
        sh_ci = ci95(diff_sh_b)
        passed = bool((ret_pt >= 0.80) and (sh_ci[0] > 0.0))
        return {
            "hub_mean": round(float(h_item.mean()), 6),
            "hub_ci95": ci95(hb),
            "direct_mean": round(float(d_item.mean()), 6),
            "direct_ci95": ci95(db),
            "shuffled_mean": round(float(s_item.mean()), 6),
            "hub_over_direct_retention": round(ret_pt, 6),
            "hub_over_direct_retention_ci95": ci95(ret_b),
            "hub_minus_shuffled": round(float(h_item.mean() - s_item.mean()), 6),
            "hub_minus_shuffled_ci95": sh_ci,
            "t1_pass_ge80pct_and_beats_shuffled": passed,
        }

    agg_k = _agg(hub_cos_k_list, dir_cos_k_list, shuf_cos_k_list)
    agg_nat = _agg(hub_cos_nat_list, dir_cos_nat_list, shuf_cos_nat_list)
    agg_roles = {
        r: _agg(role_buckets[r]["hub"], role_buckets[r]["dir"], role_buckets[r]["shuf"])
        for r in ("joiner_as_donor", "joiner_as_recipient")
    }

    return {
        "n_onboarding_pairs": len(pair_records),
        "compatibility_screen": compat_screen,
        "displacement_direction_agreement_pca_k": agg_k,
        "displacement_direction_agreement_native_space": agg_nat,
        "by_onboarding_role_pca_k": agg_roles,
        "normalized_distance_error_pca_k": {
            "hub_mean": round(float(np.mean([a.mean() for a in hub_err_k_list])), 6),
            "direct_mean": round(float(np.mean([a.mean() for a in dir_err_k_list])), 6),
        },
        "neighbour_overlap_separate": {
            "hub_knn10_mean": round(float(np.mean(knn_hub_all)), 6),
            "direct_knn10_mean": round(float(np.mean(knn_dir_all)), 6),
            "knn10_retention": round(float(np.mean(knn_hub_all) / max(1e-12, np.mean(knn_dir_all))), 6),
            "hub_anchor_top1_mean": round(float(np.mean(top1_hub_all)), 6),
            "direct_anchor_top1_mean": round(float(np.mean(top1_dir_all)), 6),
        },
        "per_pair": pair_records,
    }


def run_self_test() -> None:
    print("=== Running T1 --mode self_test (CPU only) ===")
    rng = np.random.default_rng(202612045)
    n_tot, d_lat = 600, 24
    doms = ["myth"] * 150 + ["gut"] * 150 + ["proc"] * 150 + ["chat"] * 150
    i1, i2, i3 = make_disjoint_3way_split(doms, seed=SEED_SPLIT)
    pi = make_within_domain_derangement([doms[i] for i in i3.tolist()])
    Z_true = rng.standard_normal((n_tot, d_lat))
    X_by_m = {}
    for fi, m in enumerate(FAMILIES_5):
        dim = 40 + fi * 8
        Q, _ = np.linalg.qr(rng.standard_normal((dim, d_lat)))
        X_by_m[m] = (Z_true @ Q.T) + 0.15 * rng.standard_normal((n_tot, dim))
    boot_i = rng.integers(0, len(i3), size=(300, len(i3)))
    res = eval_t1_cell(X_by_m, i1, i2, i3, pi, k=24, boot_idx=boot_i, extra_joiners=[], seed_base=11)
    ag = res["displacement_direction_agreement_pca_k"]
    assert ag["hub_over_direct_retention"] >= 0.95, ag
    assert ag["t1_pass_ge80pct_and_beats_shuffled"] is True, ag
    assert abs(ag["shuffled_mean"]) < 0.10, ag
    assert res["neighbour_overlap_separate"]["hub_anchor_top1_mean"] > 0.85
    print(
        f"  [PASS] Synthetic 5-family onboarding verified: hub={ag['hub_mean']:.4f} "
        f"direct={ag['direct_mean']:.4f} ret={ag['hub_over_direct_retention']:.4f} "
        f"shuf={ag['shuffled_mean']:.4f} knn10={res['neighbour_overlap_separate']['hub_knn10_mean']:.4f}"
    )
    print("SELF_TEST_ALL_PASSED_OK")


def run_t1(args: argparse.Namespace) -> None:
    t0 = time.time()
    pass_sha = sha256_file(args.passages_jsonl)
    assert pass_sha == EXPECTED_PASSAGES_SHA256, f"passages.jsonl SHA mismatch: {pass_sha}"
    pass_rows = [json.loads(l) for l in args.passages_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(pass_rows) == 3598
    domains = [str(r["domain"]) for r in pass_rows]

    idx_hub, idx_cal, idx_ev = make_disjoint_3way_split(domains, seed=SEED_SPLIT)
    pi_ev = make_within_domain_derangement([domains[i] for i in idx_ev.tolist()], seed=SEED_SPLIT + 7)
    boot_idx = np.random.default_rng(SEED_BOOT).integers(0, len(idx_ev), size=(args.n_boot, len(idx_ev)))

    avail_extra = [m for m in EXTRA_JOINERS_2 if (args.sec41_dir / f"sec41_states_{m}.npz").exists()]
    all_models = list(FAMILIES_5) + avail_extra
    state_hashes = {}
    for m in all_models:
        p = args.sec41_dir / f"sec41_states_{m}.npz"
        assert p.exists(), f"Missing {p}"
        state_hashes[m] = sha256_file(p)
    print(f"[T1] Loaded 5 core base families + {avail_extra} | split={len(idx_hub)}/{len(idx_cal)}/{len(idx_ev)}", flush=True)

    results: dict[str, Any] = {}
    headline_summary: dict[str, Any] = {}

    for read_name, pref in READS_2:
        results[read_name] = {}
        headline_summary[read_name] = {}
        for d in DEPTHS_4:
            X_by_m = {}
            for m in all_models:
                with np.load(args.sec41_dir / f"sec41_states_{m}.npz", allow_pickle=False) as ds:
                    assert bool(ds["tr_ok"].all()), f"{m} has false tr_ok rows!"
                    X_by_m[m] = ds[f"{pref}_{d}"].astype(np.float64)
            results[read_name][f"d{d}"] = {}
            headline_summary[read_name][f"d{d}"] = {}
            for k in WIDTHS_2:
                tc = time.time()
                cell = eval_t1_cell(
                    X_by_m, idx_hub, idx_cal, idx_ev, pi_ev, k=k, boot_idx=boot_idx,
                    extra_joiners=avail_extra, seed_base=SEED_BOOT + d * 100 + k,
                )
                results[read_name][f"d{d}"][f"k{k}"] = cell
                ak = cell["displacement_direction_agreement_pca_k"]
                an = cell["displacement_direction_agreement_native_space"]
                nb = cell["neighbour_overlap_separate"]
                headline_summary[read_name][f"d{d}"][f"k{k}"] = {
                    "hub_dir_agree_k": ak["hub_mean"],
                    "direct_dir_agree_k": ak["direct_mean"],
                    "shuffled_dir_agree_k": ak["shuffled_mean"],
                    "retention_k": ak["hub_over_direct_retention"],
                    "retention_k_ci95": ak["hub_over_direct_retention_ci95"],
                    "t1_pass_k": ak["t1_pass_ge80pct_and_beats_shuffled"],
                    "hub_dir_agree_native": an["hub_mean"],
                    "direct_dir_agree_native": an["direct_mean"],
                    "retention_native": an["hub_over_direct_retention"],
                    "t1_pass_native": an["t1_pass_ge80pct_and_beats_shuffled"],
                    "hub_knn10": nb["hub_knn10_mean"],
                    "direct_knn10": nb["direct_knn10_mean"],
                    "hub_top1": nb["hub_anchor_top1_mean"],
                    "direct_top1": nb["direct_anchor_top1_mean"],
                }
                print(
                    f"  [T1:{read_name:10s}:d{d}:k{k:3d}] hub={ak['hub_mean']:.4f} dir={ak['direct_mean']:.4f} "
                    f"ret={ak['hub_over_direct_retention']:.4f} {ak['hub_over_direct_retention_ci95']} "
                    f"shuf={ak['shuffled_mean']:.4f} PASS={ak['t1_pass_ge80pct_and_beats_shuffled']} | "
                    f"nat_ret={an['hub_over_direct_retention']:.4f} | knn10 hub={nb['hub_knn10_mean']:.4f} "
                    f"dir={nb['direct_knn10_mean']:.4f} top1={nb['hub_anchor_top1_mean']:.4f} ({time.time()-tc:.1f}s)",
                    flush=True,
                )

    report = {
        "status": "EXPLORATORY_HUB_T1_SEC41_ONBOARDING_COMPLETE",
        "authority_ref": "Author's Reply (2026-12-04 ~15:50 PT) Section D (T1) & Section F",
        "zero_passage_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "passages_sha256": pass_sha,
        "core_5_base_families": list(FAMILIES_5),
        "extra_base_joiners": avail_extra,
        "state_npz_sha256": state_hashes,
        "disjoint_split_counts": {"hub_fit": int(len(idx_hub)), "joiner_cal": int(len(idx_cal)), "eval_test": int(len(idx_ev))},
        "locked_t1_rule": "T1_PASS iff hub retains >= 80% of rank-matched direct's per-item direction agreement AND beats shuffled with paired 95% CI > 0; neighbour overlap reported separately.",
        "headline_summary": headline_summary,
        "detailed_results": results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[T1_DONE] {args.out_json.name} sha={sha256_file(args.out_json)[:12]} elapsed={report['elapsed_sec']}s", flush=True)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[5]
    ap = argparse.ArgumentParser(description="Universal Edit Hub T1: Cross-Family Onboarding on Cached Sec 4.1 Base States (CPU)")
    ap.add_argument("--mode", required=True, choices=("self_test", "run"))
    ap.add_argument("--passages-jsonl", type=Path, default=repo_root / "bench" / "archetypes" / "fluent" / "plato" / "passages.jsonl")
    ap.add_argument("--sec41-dir", type=Path, default=Path.home() / "systemone" / "partb_gpu_states" / "sec41_states")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out-json", type=Path, default=Path(__file__).resolve().parent.parent / "v4_reasoning_unlock" / "exploratory_hub_t1_sec41_onboarding_report.json")
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_t1(args)


if __name__ == "__main__":
    main()
