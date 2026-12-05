"""Surface Baseline for Code (`Exp 258`) and Prose (`Exp 264`) Lattices:
Predicts blind `Phi-4-mini` and `OLMo 3 7B` 256D PCA states solely from 8D surface token-count
and position features `[tok_idx, seq_len, rel_pos, pt_idx, n_pts, pt_frac, delta_tok, rel_pos^2]`
under the exact same 2-fold function/passage-grouped OOF evaluation (`seed=2588`).
"""
import json
import os
from pathlib import Path
import random

import numpy as np

DATA_ROOT = Path(os.environ.get("JPL_DATA_ROOT", str(Path(__file__).resolve().parents[6])))
JPL_V4 = Path(__file__).resolve().parent.parent / "v4_reasoning_unlock"


def eval_surface_baseline(npz_path: Path, depths: tuple) -> dict:
    d = np.load(npz_path, allow_pickle=True)
    ev_io, ev_po, ev_pf = d["ev_ids_off"], d["ev_pts_off"], d["ev_pts_flat"]
    grps = d["ev_pt_groups"].tolist()

    feats = []
    for i in range(len(ev_io) - 1):
        seq_len = int(ev_io[i + 1] - ev_io[i])
        pts = ev_pf[int(ev_po[i]) : int(ev_po[i + 1])]
        n_pts = len(pts)
        for j, pt in enumerate(pts):
            prev = int(pts[j - 1]) if j > 0 else 0
            feats.append([
                float(pt), float(seq_len), float(pt) / max(1.0, seq_len),
                float(j), float(n_pts), float(j) / max(1.0, n_pts - 1),
                float(pt - prev), (float(pt) / max(1.0, seq_len)) ** 2,
            ])
    X = np.array(feats, dtype=np.float64)
    X = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-8)

    uniq = sorted(set(grps))
    rng = random.Random(2588)
    rng.shuffle(uniq)
    gf = {g: (0 if ii < len(uniq) // 2 else 1) for ii, g in enumerate(uniq)}
    folds = np.array([gf[g] for g in grps], dtype=np.int32)

    out = {"n_pts": int(len(X)), "n_groups": int(len(uniq)), "by_depth": {}}
    for dep in depths:
        per_m = {}
        r2s, t1s = [], []
        for bk in ("phi4_mini", "olmo3_7b"):
            key = f"{bk}_{dep}_ev"
            if key not in d:
                continue
            Y = d[key].astype(np.float64)
            pa, ta = [], []
            for tf in (0, 1):
                tr, te = folds != tf, folds == tf
                mx, my = X[tr].mean(0, keepdims=True), Y[tr].mean(0, keepdims=True)
                Xc, Yc = X[tr] - mx, Y[tr] - my
                W = np.linalg.solve(Xc.T @ Xc + 1.0 * np.eye(Xc.shape[1]), Xc.T @ Yc)
                pa.append(my + (X[te] - mx) @ W)
                ta.append(Y[te])
            pc, tc = np.concatenate(pa), np.concatenate(ta)
            r2 = 1.0 - float(np.sum((tc - pc) ** 2)) / max(1e-12, float(np.sum((tc - tc.mean(0, keepdims=True)) ** 2)))
            pn = pc / (np.linalg.norm(pc, axis=1, keepdims=True) + 1e-12)
            tn = tc / (np.linalg.norm(tc, axis=1, keepdims=True) + 1e-12)
            sim = pn @ tn.T
            t1 = float(np.mean(np.argmax(sim, axis=1) == np.arange(len(sim))))
            per_m[bk] = {"r2_frob": round(r2, 5), "top1": round(t1, 5)}
            r2s.append(r2); t1s.append(t1)
        out["by_depth"][f"depth_{dep}"] = {
            **per_m,
            "mean_r2_frob": round(float(np.mean(r2s)), 5),
            "mean_top1": round(float(np.mean(t1s)), 5),
        }
    return out


def main():
    res = {
        "features": ["tok_idx", "seq_len", "rel_pos", "pt_idx", "n_pts", "pt_frac", "delta_tok", "rel_pos_sq"],
        "exp258_code_399fns": eval_surface_baseline(
            DATA_ROOT / "exp258_code_lattice" / "targets_qwen600m_code_lattice_30_50_70.npz", (30, 50, 70)
        ),
        "exp264_world_myth_eval": eval_surface_baseline(
            DATA_ROOT / "exp264_world_myth_jung" / "targets_world_myth_5fam_gcca_gpa.npz", (15, 30, 50, 70, 85, 90)
        ),
    }
    rep_p = JPL_V4 / "referee_f7_baselines_report.json"
    rep = json.loads(rep_p.read_text())
    rep["f7_lattice_surface_token_position_baselines"] = res
    rep_p.write_text(json.dumps(rep, indent=2))
    print("UPDATED referee_f7_baselines_report.json with surface baselines!")


if __name__ == "__main__":
    main()
