"""5-Seed + 10,000-Resample Item-Bootstrap + By-Kind Breakdown for Pillar 1 on Dev-Selected `Proc 41-80`
(scored during autoresearch Iters 1, 2, 6, 7; verifier trained on `proc_held.jsonl` items `0..39` per kind = 200 Qs)."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = ROOT / "cache"
VAULT_OUT = ROOT / "results_vault"
sys.path.insert(0, str(ROOT))

import pillar1_compass as p1  # noqa: E402


def eval_proc_detail(depths=(50, 70, 85), space_mode="gpa", d_out=128, ridge_lam=200.0, clf_lam=50.0, subsample_frac=1.0, seed=101):
    s_d = dict(np.load(CACHE / "p1_proc_student_qwen06b.npz", allow_pickle=True))
    t_raw = {tk: dict(np.load(CACHE / f"p1_proc_teacher_{tk}.npz", allow_pickle=True)) for tk in p1.TEACHERS}
    rows = [json.loads(l) for l in open(DATA / "proc_compass_rows.jsonl") if l.strip()]

    is_test = s_d["is_test"].astype(bool)
    tr_idx_all = np.where(~is_test)[0]  # 800 rows = 200 train questions (items 0..39 per kind) x 4 options
    te_idx = np.where(is_test)[0]       # 800 rows = 200 dev-selected eval questions (items 40..79 per kind) x 4 options
    te_kinds = [rows[i]["kind"] for i in te_idx[::4]]

    # Optional 80% question-level subsample across 5 seeds to test stability to train-set perturbation
    if subsample_frac < 1.0:
        rng = np.random.default_rng(seed)
        q_keep = np.sort(rng.choice(200, size=int(round(200 * subsample_frac)), replace=False))
        local_keep = np.concatenate([np.arange(q * 4, q * 4 + 4) for q in q_keep])
        tr_idx = tr_idx_all[local_keep]
    else:
        local_keep = np.arange(800)
        tr_idx = tr_idx_all

    n_tr, n_seg = len(tr_idx), 4
    C_by_d, T_by_d, S_te_by_d, S_te_shuf_by_d = {}, {}, {}, {}
    for dep in depths:
        use_t = ("gemma4_31b",) if space_mode == "31b_only" else p1.TEACHERS
        whiten = (space_mode == "gcca")
        Z_t = {}
        for tk in use_t:
            X = t_raw[tk][f"h_{dep}"][local_keep].astype(np.float64).reshape(-1, t_raw[tk][f"h_{dep}"].shape[-1])
            Z, _ = p1._whiten_pca(X, X, d_out=d_out, reg=0.05, whiten=whiten)
            Z_t[tk] = Z
        if len(use_t) == 1:
            C_flat = Z_t[use_t[0]]
            T_al = {use_t[0]: C_flat.reshape(n_tr, n_seg, d_out)}
        elif space_mode == "gcca":
            M = np.concatenate([Z_t[tk] for tk in use_t], axis=1)
            vals, vecs = np.linalg.eigh(M.T @ M)
            idx = np.argsort(vals)[::-1][:d_out]
            C_flat = (M @ vecs[:, idx]) / np.sqrt(np.maximum(vals[idx], 1e-8))[None, :]
            T_al = {tk: p1._apply_procrustes(Z_t[tk], p1._fit_procrustes(Z_t[tk], C_flat)).reshape(n_tr, n_seg, d_out) for tk in use_t}
            C_flat = np.mean([T_al[tk].reshape(-1, d_out) for tk in use_t], axis=0)
        else:
            C_flat = Z_t[use_t[0]].copy()
            for _ in range(10):
                al = [p1._apply_procrustes(Z_t[tk], p1._fit_procrustes(Z_t[tk], C_flat)) for tk in use_t]
                C_flat = np.mean(al, axis=0)
                C_flat /= (np.sqrt(np.mean(np.sum(C_flat ** 2, axis=1))) + 1e-12)
            T_al = {tk: p1._apply_procrustes(Z_t[tk], p1._fit_procrustes(Z_t[tk], C_flat)).reshape(n_tr, n_seg, d_out) for tk in use_t}
            C_flat = np.mean([T_al[tk].reshape(-1, d_out) for tk in use_t], axis=0)
        C_by_d[dep] = C_flat.reshape(n_tr, n_seg, d_out)
        T_by_d[dep] = T_al

        Xs_tr = s_d[f"h_{dep}"][tr_idx].astype(np.float64).reshape(-1, 1024)
        Xs_te = s_d[f"h_{dep}"][te_idx].astype(np.float64).reshape(-1, 1024)
        rd = p1._fit_ridge(Xs_tr, C_flat, lam=ridge_lam)
        S_te_by_d[dep] = p1._apply_ridge(Xs_te, rd).reshape(len(te_idx), n_seg, d_out)
        C_sh = C_flat[np.random.default_rng(seed * 31 + dep).permutation(len(C_flat))]
        rd_sh = p1._fit_ridge(Xs_tr, C_sh, lam=ridge_lam)
        S_te_shuf_by_d[dep] = p1._apply_ridge(Xs_te, rd_sh).reshape(len(te_idx), n_seg, d_out)

    def proc_feats(Zd):
        parts = []
        for dep in depths:
            Z = Zd[dep]
            f = np.concatenate([Z[:, 2] - Z[:, 1], Z[:, 3] - Z[:, 2], Z[:, 2], Z[:, 3]], axis=1)
            f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)
            parts.append(f)
        return np.concatenate(parts, axis=1)

    q_tr = s_d["q_id"][tr_idx]
    y_tr = s_d["label"][tr_idx]
    tkeys = list(T_by_d[depths[0]].keys())
    F_views = [proc_feats({d: T_by_d[d][tk] for d in depths}) for tk in tkeys]
    if len(tkeys) > 1:
        F_views.append(proc_feats(C_by_d))
    diffs = []
    for q in np.unique(q_tr):
        iq = np.where(q_tr == q)[0]
        pos = iq[y_tr[iq] == 1][0]
        for ng in iq[y_tr[iq] == 0]:
            for Fv in F_views:
                diffs.append(Fv[pos] - Fv[ng])
    Dm = np.stack(diffs, axis=0)
    w_univ = np.linalg.solve(Dm.T @ Dm + clf_lam * np.eye(Dm.shape[1]), Dm.sum(axis=0))
    w_univ /= (np.linalg.norm(w_univ) + 1e-12)

    # Own-0.6B native supervised probe
    F_own_tr = proc_feats({d: s_d[f"h_{d}"][tr_idx].astype(np.float64) for d in depths})
    F_own_te = proc_feats({d: s_d[f"h_{d}"][te_idx].astype(np.float64) for d in depths})
    do = []
    for q in np.unique(q_tr):
        iq = np.where(q_tr == q)[0]
        pos = iq[y_tr[iq] == 1][0]
        for ng in iq[y_tr[iq] == 0]:
            do.append(F_own_tr[pos] - F_own_tr[ng])
    Do = np.stack(do, axis=0)
    w_own = Do.T @ np.linalg.solve(Do @ Do.T + clf_lam * np.eye(Do.shape[0]), np.ones(Do.shape[0]))
    w_own /= (np.linalg.norm(w_own) + 1e-12)

    y_te = s_d["label"][te_idx].reshape(200, 4)
    ans = np.argmax(y_te, axis=1)
    b_lp = (np.argmax(s_d["opt_mean_lp"][te_idx].reshape(200, 4), axis=1) == ans)
    b_comp = (np.argmax((proc_feats(S_te_by_d) @ w_univ).reshape(200, 4), axis=1) == ans)
    b_shuf = (np.argmax((proc_feats(S_te_shuf_by_d) @ w_univ).reshape(200, 4), axis=1) == ans)
    b_own = (np.argmax((F_own_te @ w_own).reshape(200, 4), axis=1) == ans)

    by_kind = {}
    for k in sorted(set(te_kinds)):
        m = np.array([tk == k for tk in te_kinds])
        by_kind[k] = {
            "n": int(m.sum()), "base_lp": int(b_lp[m].sum()), "own_06b": int(b_own[m].sum()),
            "shuf": int(b_shuf[m].sum()), "platonic_31b": int(b_comp[m].sum()),
        }
    return {
        "base_lp_hits": int(b_lp.sum()), "own_06b_hits": int(b_own.sum()),
        "shuf_hits": int(b_shuf.sum()), "platonic_31b_hits": int(b_comp.sum()),
        "boot_plato_vs_lp": p1.paired_bootstrap_bool(b_comp, b_lp),
        "boot_plato_vs_own06b": p1.paired_bootstrap_bool(b_comp, b_own),
        "boot_plato_vs_shuf": p1.paired_bootstrap_bool(b_comp, b_shuf),
        "by_kind": by_kind,
    }


def main():
    full_gpa = eval_proc_detail(depths=(50, 70, 85), space_mode="gpa", subsample_frac=1.0, seed=101)
    full_gcca = eval_proc_detail(depths=(30, 50, 70, 85), space_mode="gcca", subsample_frac=1.0, seed=101)
    # 5-seed 80% train-question bootstrap subsample stability check
    sub_runs = [eval_proc_detail(depths=(50, 70, 85), space_mode="gpa", subsample_frac=0.80, seed=s) for s in (101, 102, 103, 104, 105)]
    out = {
        "full_gpa_50_70_85": full_gpa,
        "full_gcca_30_50_70_85": full_gcca,
        "five_seed_80pct_subsample_gpa": {
            "platonic_hits": [r["platonic_31b_hits"] for r in sub_runs],
            "own06b_hits": [r["own_06b_hits"] for r in sub_runs],
            "shuf_hits": [r["shuf_hits"] for r in sub_runs],
            "platonic_mean_acc": round(float(np.mean([r["platonic_31b_hits"] / 200.0 for r in sub_runs])), 5),
            "own06b_mean_acc": round(float(np.mean([r["own_06b_hits"] / 200.0 for r in sub_runs])), 5),
            "shuf_mean_acc": round(float(np.mean([r["shuf_hits"] / 200.0 for r in sub_runs])), 5),
        },
    }
    (VAULT_OUT / "vault_stageA_proc41_80_detailed.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
