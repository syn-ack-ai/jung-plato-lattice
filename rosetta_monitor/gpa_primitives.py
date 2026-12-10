"""Rosetta Stone Monitor — Pure NumPy fp64 GPA & Semi-Orthogonal Procrustes Primitives.

Faithfully mirrors the verified `wide_first`, `band_8_384`, `source_ids`, `whiten_band`,
`fit_procrustes_wide`, and `_sattolo_derangement` alignment engine from `tinyarch/gemma/gpa_fit.py`
in a strictly self-contained module (zero cross-repo runtime dependency).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

SCALE_MODES = ("projected_rms", "donor_norm", "lsq")


def sattolo_derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform single-cycle zero-fixed-point permutation of 0..n-1 (Sattolo's algorithm)."""
    ni = int(n)
    if ni < 2:
        raise ValueError(f"sattolo_derangement requires n >= 2, got {ni}")
    perm = np.arange(ni, dtype=np.int64)
    for i in range(ni - 1, 0, -1):
        j = int(rng.integers(0, i))
        perm[i], perm[j] = perm[j], perm[i]
    assert not bool(np.any(perm == np.arange(ni, dtype=np.int64)))
    return perm


def _validate_2d(arr: np.ndarray, name: str) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
        raise ValueError(f"{name} must be 2D (n>=2, d>=1), got {x.shape}")
    if not bool(np.all(np.isfinite(x))):
        raise ValueError(f"{name} contains non-finite values")
    return x


def _validate_source_ids(source_ids: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sids = np.asarray(source_ids)
    if sids.ndim != 1 or sids.shape != (int(n),):
        raise ValueError(f"source_ids shape mismatch: {sids.shape} vs ({n},)")
    uniq, inv, counts = np.unique(sids, return_inverse=True, return_counts=True)
    if int(np.min(counts)) < 2:
        raise ValueError(f"every source_id needs >= 2 rows, got min={int(np.min(counts))}")
    return uniq, inv, counts


def within_source_cov(X: np.ndarray, source_ids: np.ndarray) -> tuple[np.ndarray, int]:
    """Pooled within-source covariance matrix (d, d) in fp64."""
    x = _validate_2d(X, "X")
    n, d = x.shape
    uniq, inv, counts = _validate_source_ids(source_ids, n)
    n_src = int(uniq.size)
    sums = np.zeros((n_src, d), dtype=np.float64)
    np.add.at(sums, inv, x)
    means = sums / counts[:, None].astype(np.float64)
    xc = x - means[inv]
    cov = (xc.T @ xc) / float(n)
    return 0.5 * (cov + cov.T), n_src


def top_band_pca(
    X: np.ndarray,
    k: int,
    drop_top: int = 0,
    source_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact fp64 band-pass PCA `PC [drop_top, k)` with deterministic eigenvector signs.

    When `source_ids` is provided, covariance is computed on within-source centered rows so
    inter-category mean offsets do not hijack PC 0..drop_top, while `rms_band` is the global RMS
    of `(X - mu) @ V_band` (matching `gpa_fit.py:_chunk_top_pca`).
    """
    x = _validate_2d(X, "X")
    n, d = x.shape
    ki = int(k)
    di = int(drop_top)
    if not (0 <= di < ki <= d):
        raise ValueError(f"invalid PCA band [{di}, {ki}) for d={d}")
    mu = x.mean(axis=0, keepdims=True)
    if source_ids is not None:
        cov, n_src = within_source_cov(x, source_ids)
        if ki > (n - n_src):
            raise ValueError(f"k={ki} exceeds within-source centered rank n-n_src={n - n_src}")
    else:
        if ki > (n - 1):
            raise ValueError(f"k={ki} exceeds centered rank n-1={n - 1}")
        xc = x - mu
        cov = (xc.T @ xc) / float(n)
        cov = 0.5 * (cov + cov.T)

    w, V = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1]
    w_pos = np.maximum(w[order], 0.0)
    tot_v = float(np.sum(w_pos))
    dropped_v = float(np.sum(w_pos[:di])) if di > 0 else 0.0
    kept_v = float(np.sum(w_pos[di:ki]))
    Vk = V[:, order[di:ki]].copy()
    band_dim = ki - di
    piv = np.argmax(np.abs(Vk), axis=0)
    signs = np.where(Vk[piv, np.arange(band_dim)] < 0.0, -1.0, 1.0)
    Vk *= signs[None, :]

    proj = (x - mu) @ Vk
    rms_band = float(np.sqrt(np.mean(proj * proj)))
    if rms_band <= 1e-12:
        raise ValueError(f"degenerate band RMS {rms_band:.3e}")
    return {
        "mu": mu.ravel(),
        "V_band": Vk,
        "rms_band": rms_band,
        "var_dropped_top": float(dropped_v / tot_v) if tot_v > 0.0 else 0.0,
        "var_kept_band": float(kept_v / tot_v) if tot_v > 0.0 else 0.0,
        "dim": band_dim,
    }


def fit_procrustes_wide(
    A: np.ndarray,
    B: np.ndarray,
    scale_mode: str = "projected_rms",
) -> dict[str, Any]:
    """Full-width thin-SVD semi-orthogonal Procrustes A -> B (matches `gpa_fit.py`).

    Supports unequal widths in BOTH directions:
      - da <= db: R (db, da) satisfies R.T @ R = I_da
      - da >  db: R (db, da) satisfies R @ R.T = I_db
    Maps x_mapped = mb + scale * ((x - ma) @ R.T) = (x - ma) @ M + mb, where M = scale * R.T.
    """
    if scale_mode not in SCALE_MODES:
        raise ValueError(f"unknown scale_mode {scale_mode!r}")
    a = _validate_2d(A, "A")
    b = _validate_2d(B, "B")
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"row mismatch: A={a.shape}, B={b.shape}")
    n, da = a.shape
    db = b.shape[1]
    ma = a.mean(axis=0, keepdims=True)
    mb = b.mean(axis=0, keepdims=True)
    ac = a - ma
    bc = b - mb

    cross = bc.T @ ac  # (db, da)
    U, S, Vt = np.linalg.svd(cross, full_matrices=False)
    R = U @ Vt  # (db, da)
    RT = R.T    # (da, db)

    na_sq = float(np.sum(ac * ac))
    nb_sq = float(np.sum(bc * bc))
    if da <= db:
        proj_sq = na_sq
    else:
        pr = ac @ RT
        proj_sq = float(np.sum(pr * pr))

    dot_bp = float(np.sum(S))
    deg = (na_sq <= 1e-28) or (nb_sq <= 1e-28) or (proj_sq <= 1e-28 * max(1.0, na_sq))
    if deg:
        scales = {"projected_rms": 0.0, "donor_norm": 0.0, "lsq": 0.0}
        cos_fit = 0.0
    else:
        scales = {
            "projected_rms": math.sqrt(nb_sq / proj_sq),
            "donor_norm": math.sqrt(nb_sq / na_sq),
            "lsq": dot_bp / proj_sq,
        }
        cos_fit = dot_bp / math.sqrt(nb_sq * proj_sq)
    scale = float(scales[scale_mode])
    M = scale * RT  # (da, db)
    b_aff = (mb - ma @ M).ravel()

    gram = (R.T @ R) if da <= db else (R @ R.T)
    orth_err = float(np.max(np.abs(gram - np.eye(gram.shape[0], dtype=np.float64))))
    min_dim = min(da, db)
    return {
        "mu_in": ma.ravel(),
        "mu_out": mb.ravel(),
        "R": R,
        "scale": scale,
        "M": M,
        "b_affine": b_aff,
        "cos_fit": float(cos_fit),
        "orth_err": orth_err,
        "underdetermined": bool((n - 1) < min_dim),
        "d_in": da,
        "d_out": db,
        "n_rows": n,
    }


def apply_centered(X: np.ndarray, mu_in: np.ndarray, M: np.ndarray, mu_out: np.ndarray) -> np.ndarray:
    x = np.asarray(X, dtype=np.float64)
    return (x - mu_in[None, :]) @ M + mu_out[None, :]


def linear_cka_centered(X: np.ndarray, Y: np.ndarray) -> float:
    """Memory-safe Kornblith et al. (2019) Linear CKA in fp64 (O(n*d^2) covariance form)."""
    x = _validate_2d(X, "X")
    y = _validate_2d(Y, "Y")
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"CKA row mismatch: {x.shape} vs {y.shape}")
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    cxy = xc.T @ yc
    cxx = xc.T @ xc
    cyy = yc.T @ yc
    num = float(np.sum(cxy * cxy))
    den = math.sqrt(max(1e-30, float(np.sum(cxx * cxx)) * float(np.sum(cyy * cyy))))
    return float(num / den)


def alignment_eval_metrics(X_mapped: np.ndarray, Y_ref: np.ndarray) -> dict[str, float]:
    """Compute held-out alignment Frobenius cosine, CKA, and R2 between mapped X and ref Y."""
    x = _validate_2d(X_mapped, "X_mapped")
    y = _validate_2d(Y_ref, "Y_ref")
    assert x.shape == y.shape, (x.shape, y.shape)
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    num = float(np.sum(xc * yc))
    nx = math.sqrt(max(1e-30, float(np.sum(xc * xc))))
    ny = math.sqrt(max(1e-30, float(np.sum(yc * yc))))
    frob_cos = num / max(1e-30, nx * ny)
    # Also mean per-sample cosine similarity
    rx = np.linalg.norm(xc, axis=1)
    ry = np.linalg.norm(yc, axis=1)
    row_cos = float(np.mean(np.sum(xc * yc, axis=1) / np.maximum(1e-12, rx * ry)))
    sse = float(np.sum((x - y) ** 2))
    sst = max(1e-30, float(np.sum(yc * yc)))
    r2 = 1.0 - sse / sst
    cka = linear_cka_centered(x, y)
    return {
        "frob_cos": float(frob_cos),
        "row_cos": float(row_cos),
        "cka": float(cka),
        "r2": float(r2),
    }


def gpa_consensus_wide_then_compress(
    Xs: list[np.ndarray],
    k: int = 384,
    n_rounds: int = 10,
    wide_k: int | None = None,
    scale_mode: str = "projected_rms",
    drop_top_pcs: int = 0,
    whiten_band: bool = False,
    source_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Multi-model (M >= 1) `wide_first` GPA consensus + band-pass compression (`gpa_fit.py` contract).

    Special clean handling for M == 1 (used in 2-way Chat-Instruct fold where 1 training family
    defines the reference frame directly before aligning the held-out 2nd chat family):
    normalizes to RMS 1 -> projects to `wide_k` (if needed) -> applies identical band-pass PCA &
    optional whitening so M==1 and M>=2 share the exact same output dictionary contract!
    """
    if len(Xs) < 1:
        raise ValueError("need at least 1 training family")
    arrs = [_validate_2d(X, f"X_{i}") for i, X in enumerate(Xs)]
    n_rows = arrs[0].shape[0]
    widths = [a.shape[1] for a in arrs]
    for i, a in enumerate(arrs):
        if a.shape[0] != n_rows:
            raise ValueError(f"row mismatch at {i}: {a.shape[0]} vs {n_rows}")

    min_d = min(widths)
    d_wide = min_d if (wide_k is None or int(wide_k) <= 0) else min(int(wide_k), min_d)
    k_eff = d_wide if (k is None or int(k) <= 0) else int(k)
    drop_i = int(drop_top_pcs)
    if not (0 <= drop_i < k_eff <= d_wide):
        raise ValueError(f"invalid band [{drop_i}, {k_eff}) for d_wide={d_wide}")
    d_out = k_eff - drop_i

    # Step 1: Center & RMS-normalize every training family at FULL width
    Zs: list[np.ndarray] = []
    mus_raw: list[np.ndarray] = []
    rmss_raw: list[float] = []
    for i, x in enumerate(arrs):
        mu_t = x.mean(axis=0, keepdims=True)
        xc = x - mu_t
        rms_t = float(np.sqrt(np.mean(xc * xc)))
        if rms_t <= 1e-12:
            raise ValueError(f"family {i} has zero variance")
        Zs.append(xc / rms_t)
        mus_raw.append(mu_t.ravel())
        rmss_raw.append(rms_t)

    # Step 2 & 3: Wide consensus at d_wide
    if len(Zs) == 1:
        Z0 = Zs[0]
        if Z0.shape[1] == d_wide:
            C_wide = Z0.copy()
            R_list = [np.eye(d_wide, dtype=np.float64)]
            ma_list = [np.zeros(d_wide, dtype=np.float64)]
            mb_list = [np.zeros(d_wide, dtype=np.float64)]
            sc_list = [1.0]
        else:
            p0 = top_band_pca(Z0, d_wide, drop_top=0, source_ids=None)
            C_wide = ((Z0 - p0["mu"][None, :]) @ p0["V_band"]) / p0["rms_band"]
            R_list = [p0["V_band"].T]
            ma_list = [p0["mu"]]
            mb_list = [np.zeros(d_wide, dtype=np.float64)]
            sc_list = [1.0 / p0["rms_band"]]
        mu_tr = C_wide.mean(axis=0, keepdims=True)
        C_wide = C_wide - mu_tr
        rms_tr = float(np.sqrt(np.mean(C_wide * C_wide)))
        C_wide = C_wide / rms_tr
        gpa_rel_change = 0.0
    else:
        anchor_idx = next((i for i, dt in enumerate(widths) if dt == d_wide), None)
        if anchor_idx is not None:
            C = Zs[anchor_idx].copy()
        else:
            p0 = top_band_pca(Zs[0], d_wide, drop_top=0, source_ids=None)
            C = ((Zs[0] - p0["mu"][None, :]) @ p0["V_band"]) / p0["rms_band"]
        inv_nt = 1.0 / float(len(Zs))
        for _ in range(int(n_rounds)):
            C_next = np.zeros((n_rows, d_wide), dtype=np.float64)
            for Z in Zs:
                pf = fit_procrustes_wide(Z, C, scale_mode=scale_mode)
                C_next += apply_centered(Z, pf["mu_in"], pf["M"], pf["mu_out"]) * inv_nt
            C_next -= C_next.mean(axis=0, keepdims=True)
            rc = float(np.sqrt(np.mean(C_next * C_next)))
            if rc <= 1e-12:
                raise ValueError("wide consensus collapsed")
            C = C_next / rc

        final_pfs = [fit_procrustes_wide(Z, C, scale_mode=scale_mode) for Z in Zs]
        tr = np.zeros((n_rows, d_wide), dtype=np.float64)
        for Z, pf in zip(Zs, final_pfs):
            tr += apply_centered(Z, pf["mu_in"], pf["M"], pf["mu_out"]) * inv_nt
        mu_tr = tr.mean(axis=0, keepdims=True)
        tr_c = tr - mu_tr
        rms_tr = float(np.sqrt(np.mean(tr_c * tr_c)))
        C_wide = tr_c / rms_tr
        gpa_rel_change = float(np.linalg.norm(C_wide - C) / max(1e-12, float(np.linalg.norm(C))))
        R_list = [pf["R"] for pf in final_pfs]
        ma_list = [pf["mu_in"] for pf in final_pfs]
        mb_list = [pf["mu_out"] for pf in final_pfs]
        sc_list = [pf["scale"] for pf in final_pfs]

    # Step 4: Compress LAST onto band [drop_top_pcs, k_eff)
    if (k_eff < d_wide) or (drop_i > 0) or (source_ids is not None):
        bp = top_band_pca(C_wide, k_eff, drop_top=drop_i, source_ids=source_ids)
        Vk = bp["V_band"]
        rms_k = bp["rms_band"]
        var_dropped = bp["var_dropped_top"]
        var_kept = bp["var_kept_band"]
        C_out = ((C_wide - bp["mu"][None, :]) @ Vk) / rms_k
        mu_cw_pca = bp["mu"]
    else:
        Vk = np.eye(d_wide, dtype=np.float64)
        rms_k = 1.0
        var_dropped = 0.0
        var_kept = 1.0
        mu_cw_pca = np.zeros(d_wide, dtype=np.float64)
        C_out = C_wide.copy()

    if bool(whiten_band):
        mu_cout = C_out.mean(axis=0, keepdims=True)
        C_out_c = C_out - mu_cout
        sd_band = np.sqrt(np.mean(C_out_c * C_out_c, axis=0))
        if float(np.min(sd_band)) <= 1e-6:
            raise ValueError(f"degenerate band SD {float(np.min(sd_band)):.3e}")
        inv_sd = 1.0 / sd_band
        C_out = C_out_c * inv_sd[None, :]
    else:
        mu_cout = np.zeros((1, d_out), dtype=np.float64)
        inv_sd = np.ones(d_out, dtype=np.float64)

    # Step 5: Fold exact linear maps X_raw -> C_out as (X_raw - mu_in) @ M + mu_out
    folded_maps: list[dict[str, Any]] = []
    wide_maps: list[dict[str, Any]] = []
    mu_tr_1d = mu_tr.ravel()
    for mu_raw, rms_raw, R, ma, mb, sc in zip(mus_raw, rmss_raw, R_list, ma_list, mb_list, sc_list):
        # X_raw -> Z = (X_raw - mu_raw) / rms_raw
        # Z -> W_wide = (mb + sc * (Z - ma) @ R.T - mu_tr) / rms_tr
        M_wide = (sc / (rms_raw * rms_tr)) * R.T  # (d_t, d_wide)
        b_wide = ((mb - sc * (ma @ R.T) - mu_tr_1d) / rms_tr).ravel()
        wide_maps.append({"mu_in": mu_raw, "M": M_wide, "mu_out": b_wide})

        # W_wide -> C_out = (((W_wide - mu_cw_pca) @ Vk) / rms_k - mu_cout) * inv_sd
        M_band = ((M_wide @ Vk) / rms_k) * inv_sd[None, :]  # (d_t, d_out)
        b_band = ((((b_wide - mu_cw_pca) @ Vk) / rms_k) - mu_cout.ravel()) * inv_sd
        folded_maps.append({
            "mu_in": mu_raw,
            "M": M_band,
            "mu_out": b_band,
            "b_affine": (b_band - mu_raw @ M_band).ravel(),
        })

    return {
        "C_out": C_out,
        "C_wide": C_wide,
        "folded_maps": folded_maps,
        "wide_maps": wide_maps,
        "band_proj": {
            "mu_cw_pca": mu_cw_pca,
            "V_k": Vk,
            "rms_k": rms_k,
            "mu_cout": mu_cout.ravel(),
            "inv_sd": inv_sd,
        },
        "stats": {
            "d_wide": int(d_wide),
            "k_eff": int(k_eff),
            "drop_top_pcs": int(drop_i),
            "d_out": int(d_out),
            "whiten_band": bool(whiten_band),
            "source_centered": bool(source_ids is not None),
            "var_dropped_top_pcs": float(var_dropped),
            "var_kept_band": float(var_kept),
            "gpa_rel_change": float(gpa_rel_change),
            "n_rows": int(n_rows),
        },
    }


def calibrate_unseen_family(
    X_unseen_cal: np.ndarray,
    consensus: dict[str, Any],
    method: str = "twostep_wide_vk",
    scale_mode: str = "projected_rms",
    shuffle_rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Strictly unlabeled one-time calibration of a brand-new unseen family into a frozen GPA space.

    Methods:
      - `direct_wide`: Single semi-orthogonal Procrustes `X_unseen_cal -> C_out` (d_u -> d_out).
      - `twostep_wide_vk`: Semi-orthogonal Procrustes `X_unseen_cal -> C_wide` (d_u -> d_wide),
          then frozen consensus band-pass `V_k / rms_k` (+ optional whitening). Guarantees PC 0..7
          of the unseen family are stripped in the exact same consensus basis!
      - `compress_first`: Unsupervised top-`k_eff` band PCA of `X_unseen_cal` -> square Procrustes
          into `C_out`.
    If `shuffle_rng` is given, applies an exact Sattolo zero-fixed-point derangement to calibration
    targets (null control).
    """
    x = _validate_2d(X_unseen_cal, "X_unseen_cal")
    n = x.shape[0]
    C_out = consensus["C_out"]
    C_wide = consensus["C_wide"]
    bp = consensus["band_proj"]
    st = consensus["stats"]
    assert C_out.shape[0] == n and C_wide.shape[0] == n

    if shuffle_rng is not None:
        perm = sattolo_derangement(n, shuffle_rng)
        C_out_tgt = C_out[perm]
        C_wide_tgt = C_wide[perm]
    else:
        C_out_tgt = C_out
        C_wide_tgt = C_wide

    mu_raw = x.mean(axis=0, keepdims=True)
    xc = x - mu_raw
    rms_raw = float(np.sqrt(np.mean(xc * xc)))
    if rms_raw <= 1e-12:
        raise ValueError("unseen calibration matrix has zero variance")
    Z_u = xc / rms_raw

    if method == "direct_wide":
        pf = fit_procrustes_wide(Z_u, C_out_tgt, scale_mode=scale_mode)
        M_tot = pf["M"] / rms_raw
        b_tot = pf["mu_out"] - pf["mu_in"] @ pf["M"]
        return {
            "mu_in": mu_raw.ravel(),
            "M": M_tot,
            "mu_out": b_tot.ravel(),
            "b_affine": (b_tot.ravel() - mu_raw.ravel() @ M_tot).ravel(),
            "fit_diag": {
                "method": method,
                "cos_fit": pf["cos_fit"],
                "orth_err": pf["orth_err"],
                "underdetermined": pf["underdetermined"],
            },
        }
    elif method == "twostep_wide_vk":
        pf = fit_procrustes_wide(Z_u, C_wide_tgt, scale_mode=scale_mode)
        M_wide = pf["M"] / rms_raw
        b_wide = pf["mu_out"] - pf["mu_in"] @ pf["M"]
        Vk = bp["V_k"]
        rms_k = bp["rms_k"]
        mu_cw_pca = bp["mu_cw_pca"]
        mu_cout = bp["mu_cout"]
        inv_sd = bp["inv_sd"]
        M_tot = ((M_wide @ Vk) / rms_k) * inv_sd[None, :]
        b_tot = ((((b_wide - mu_cw_pca) @ Vk) / rms_k) - mu_cout) * inv_sd
        return {
            "mu_in": mu_raw.ravel(),
            "M": M_tot,
            "mu_out": b_tot.ravel(),
            "b_affine": (b_tot.ravel() - mu_raw.ravel() @ M_tot).ravel(),
            "fit_diag": {
                "method": method,
                "cos_fit_wide": pf["cos_fit"],
                "orth_err": pf["orth_err"],
                "underdetermined": pf["underdetermined"],
            },
        }
    elif method == "compress_first":
        p_u = top_band_pca(Z_u, st["k_eff"], drop_top=st["drop_top_pcs"], source_ids=None)
        Z_band = ((Z_u - p_u["mu"][None, :]) @ p_u["V_band"]) / p_u["rms_band"]
        pf = fit_procrustes_wide(Z_band, C_out_tgt, scale_mode=scale_mode)
        M_pca = p_u["V_band"] / (rms_raw * p_u["rms_band"])
        b_pca = (-p_u["mu"] @ p_u["V_band"]) / p_u["rms_band"]
        M_tot = M_pca @ pf["M"]
        b_tot = pf["mu_out"] + (b_pca - pf["mu_in"]) @ pf["M"]
        return {
            "mu_in": mu_raw.ravel(),
            "M": M_tot,
            "mu_out": b_tot.ravel(),
            "b_affine": (b_tot.ravel() - mu_raw.ravel() @ M_tot).ravel(),
            "fit_diag": {
                "method": method,
                "cos_fit": pf["cos_fit"],
                "orth_err": pf["orth_err"],
                "underdetermined": pf["underdetermined"],
            },
        }
    else:
        raise ValueError(f"unknown calibration method {method!r}")
