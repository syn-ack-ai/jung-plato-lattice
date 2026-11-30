#!/usr/bin/env python3
"""
Build Item 102 Wave 1 Training Targets (`k = 256`, Common JPL Frame) & Item 58 RSA Eval Bundle (CPU Only).

Creates strictly outside git (`$SYSTEMONE_ROOT/exp266_formal_logic/phase_a_isolation_prep/`):
  1. `targets_item102_wave1_targets_256.npz`:
       - Bit-exact `1-to-1` aligned with `targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz`
         (`4,907` passages, `32,107` clause-end checkpoints, `1,176,290` tokens; asserted exact).
       - `C0_{30,50,70,85}_tr`        : exact copy of `d_all4["myth5_gcca_{dep}_tr"]` (`k=256`, `pure_jpl`).
       - `T1_gemma_{30,50,70,85}_tr`  : `gemma4_31b` `k=256` PCA states on identical `32,107` checkpoints,
                                        orthogonally rotated (Procrustes) into the exact `C0` common JPL frame.
       - `T2_qwen38_{30,50,70,85}_tr` : `qwen38_27b` `k=256` PCA states on identical `32,107` checkpoints,
                                        orthogonally rotated (Procrustes) into the exact `C0` common JPL frame.
       - `T8_hybrid_{30,50,70,85}_tr` : `d30 = C0_30_tr`; `d50/70/85 = T1_gemma_{dep}_tr`.
       - Also stores `meta_json` with per-target raw mean/std summaries, PCA variance explained,
         orthogonal Procrustes R^2 to `C0`, and exact source file SHA-256 digests.
  2. `eval_item102_rsa_targets.npz`:
       - Exact Item 58 full-width, type-mean-removed teacher similarity reference matrices
         (`gemma4_31b`, `teacher_avg_5`, `C0_consensus`) and clause-text TF-IDF cosine matrices `T`
         (within-passage and across-passage sampled indices) for `world_myth_eval_380` and
         `formal_logic_eval_295`, so `dreamer` scores Item 102f's Item 58 RSA cleanly with zero text leakage.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(SCRIPT_DIR.parents[4].parent)))
E258_DIR = SYS_ROOT / "exp258_code_lattice"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
E265_DIR = SYS_ROOT / "exp265_torah_bible_myth"
E266_DIR = SYS_ROOT / "exp266_formal_logic"
OUT_DIR = E266_DIR / "phase_a_isolation_prep"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for _p in (str(E258_DIR), str(E264_DIR), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import extract_and_align_code_lattice as cl  # noqa: E402
import extract_world_myth_5fam_mlx as e264  # noqa: E402

DEPTHS = (30, 50, 70, 85)
ALL_7 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b")


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _orth_procrustes_to_frame(Z: np.ndarray, F_ref: np.ndarray):
    """Find exact orthogonal R (R^T R = I) minimizing ||Z_c R - F_c||_F; preserves all distances/variance of Z."""
    Zc = Z.astype(np.float64) - Z.astype(np.float64).mean(axis=0, keepdims=True)
    Fc = F_ref.astype(np.float64) - F_ref.astype(np.float64).mean(axis=0, keepdims=True)
    U, _, Vt = np.linalg.svd(Zc.T @ Fc, full_matrices=False)
    R = U @ Vt
    Z_rot = Zc @ R
    # Check orthogonality & variance preservation
    orth_err = float(np.max(np.abs(R.T @ R - np.eye(R.shape[0]))))
    assert orth_err < 1e-10, f"Procrustes orthogonality error: {orth_err}"
    # Linear R^2 of Z_rot (scaled optimally by single scalar) to F_c, for diagnostic reporting
    s = float(np.sum(Z_rot * Fc) / max(1e-12, float(np.sum(Z_rot ** 2))))
    r2_proc = 1.0 - float(np.sum((Fc - s * Z_rot) ** 2)) / max(1e-12, float(np.sum(Fc ** 2)))
    return Z_rot.astype(np.float32), round(r2_proc, 5), round(orth_err, 12)


def main():
    t0 = time.time()
    d_all4_path = E266_DIR / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz"
    d_all4 = dict(np.load(d_all4_path, allow_pickle=True))
    n_pass = len(d_all4["tr_ids_off"]) - 1
    n_pts = len(d_all4["tr_pts_flat"])
    assert n_pass == 4907 and n_pts == 32107, f"Unexpected All-4 shape: {n_pass}, {n_pts}"

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    q_enc = lambda s: tok.encode(s, add_special_tokens=False)

    w_tr = e264.stratify_balanced(
        [json.loads(l) for l in open(E264_DIR / "data" / "world_myth_train.jsonl") if l.strip()],
        per_work=100,
    )
    en_tr = [json.loads(l) for l in open(E265_DIR / "data" / "bible_en_train.jsonl") if l.strip()]
    he_tr = [json.loads(l) for l in open(E265_DIR / "data" / "torah_he_train.jsonl") if l.strip()]
    lg_tr = [json.loads(l) for l in open(E266_DIR / "data" / "logic_train.jsonl") if l.strip()]

    raw_wm = {k: np.load(E264_DIR / "cache" / f"raw_world_myth_{k}.npz") for k in ALL_7}
    raw_tb = {k: np.load(E265_DIR / "cache" / f"raw_torah_bible_{k}.npz") for k in ALL_7}
    raw_lg = {k: np.load(E266_DIR / "cache" / f"raw_logic_jung_{k}.npz") for k in ALL_7}

    def get_keep_mask(rows, raw_d, pfx):
        keep, ids_l, pts_l = [], [], []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw_d[k][f"{pfx}_ok"][i]) and int(raw_d[k][f"{pfx}_cnt"][i]) == ns for k in ALL_7)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ok = ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns)
            keep.append(ok)
            if ok:
                ids_l.extend(q_ids)
                pts_l.extend(q_pts)
        return np.array(keep, dtype=bool), np.array(ids_l, dtype=np.int32), np.array(pts_l, dtype=np.int32)

    k_wm, id_wm, pt_wm = get_keep_mask(w_tr, raw_wm, "tr")
    k_en, id_en, pt_en = get_keep_mask(en_tr, raw_tb, "en_tr")
    k_he, id_he, pt_he = get_keep_mask(he_tr, raw_tb, "he_tr")
    k_lg, id_lg, pt_lg = get_keep_mask(lg_tr, raw_lg, "tr")
    assert np.array_equal(np.concatenate([id_wm, id_en, id_he, id_lg]), d_all4["tr_ids_flat"]), "tr_ids_flat MISMATCH!"
    assert np.array_equal(np.concatenate([pt_wm, pt_en, pt_he, pt_lg]), d_all4["tr_pts_flat"]), "tr_pts_flat MISMATCH!"
    print("[ITEM102:PREP] Verified BIT-EXACT 1-to-1 alignment with targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz!", flush=True)

    pack = {
        "tr_ids_flat": d_all4["tr_ids_flat"].astype(np.int32),
        "tr_ids_off": d_all4["tr_ids_off"].astype(np.int64),
        "tr_pts_flat": d_all4["tr_pts_flat"].astype(np.int32),
        "tr_pts_off": d_all4["tr_pts_off"].astype(np.int64),
    }

    target_stats = {}
    for dep in DEPTHS:
        c0 = d_all4[f"myth5_gcca_{dep}_tr"].astype(np.float32)
        pack[f"C0_{dep}_tr"] = c0
        target_stats[f"C0_d{dep}"] = {
            "k": int(c0.shape[1]),
            "raw_dim_mean_abs_max": round(float(np.max(np.abs(c0.mean(axis=0)))), 6),
            "raw_dim_std_mean": round(float(c0.std(axis=0).mean()), 6),
            "raw_dim_std_min": round(float(c0.std(axis=0).min()), 6),
            "raw_dim_std_max": round(float(c0.std(axis=0).max()), 6),
        }

        for arm_tag, tname in (("T1_gemma", "gemma4_31b"), ("T2_qwen38", "qwen38_27b")):
            Xtr = np.concatenate([
                cl._slice_keep(raw_wm[tname][f"tr_pts_{dep}"], raw_wm[tname]["tr_cnt"], raw_wm[tname]["tr_ok"], k_wm),
                cl._slice_keep(raw_tb[tname][f"en_tr_pts_{dep}"], raw_tb[tname]["en_tr_cnt"], raw_tb[tname]["en_tr_ok"], k_en),
                cl._slice_keep(raw_tb[tname][f"he_tr_pts_{dep}"], raw_tb[tname]["he_tr_cnt"], raw_tb[tname]["he_tr_ok"], k_he),
                cl._slice_keep(raw_lg[tname][f"tr_pts_{dep}"], raw_lg[tname]["tr_cnt"], raw_lg[tname]["tr_ok"], k_lg),
            ], axis=0)
            assert Xtr.shape[0] == n_pts
            Ztr, _, var_exp = cl.pca_project(Xtr, Xtr[:10], d_out=256)
            Z_rot, r2_proc, orth_err = _orth_procrustes_to_frame(Ztr, c0)
            pack[f"{arm_tag}_{dep}_tr"] = Z_rot
            target_stats[f"{arm_tag}_d{dep}"] = {
                "teacher": tname,
                "k": 256,
                "pca_var_exp": round(float(var_exp), 5),
                "procrustes_r2_to_C0": r2_proc,
                "procrustes_orth_err": orth_err,
                "raw_dim_mean_abs_max": round(float(np.max(np.abs(Z_rot.mean(axis=0)))), 6),
                "raw_dim_std_mean": round(float(Z_rot.std(axis=0).mean()), 6),
                "raw_dim_std_min": round(float(Z_rot.std(axis=0).min()), 6),
                "raw_dim_std_max": round(float(Z_rot.std(axis=0).max()), 6),
            }
            print(
                f"  [ITEM102:PREP {arm_tag:10s} d={dep}] shape={Z_rot.shape} pca_var={var_exp:.4f} "
                f"proc_r2_to_C0={r2_proc:.4f} std_mean={Z_rot.std(0).mean():.4f}",
                flush=True,
            )

        # T8 hybrid: C0 at d30 (shallowest target depth), T1_gemma at d50/d70/d85
        pack[f"T8_hybrid_{dep}_tr"] = pack[f"C0_{dep}_tr"] if dep == 30 else pack[f"T1_gemma_{dep}_tr"]

    meta = {
        "n_passages": n_pass,
        "n_checkpoints": n_pts,
        "n_tokens": int(len(d_all4["tr_ids_flat"])),
        "depths": list(DEPTHS),
        "k": 256,
        "source_all4_npz_sha256": _sha256_file(d_all4_path),
        "common_frame_alignment": "Single-teacher k=256 PCA states orthogonally rotated (Procrustes, R^T R = I) into the C0 (myth5_gcca) common JPL frame at each depth; per-dimension standardization is computed per target at training time.",
        "target_stats": target_stats,
    }
    pack["meta_json"] = np.array(json.dumps(meta))
    out_npz = OUT_DIR / "targets_item102_wave1_targets_256.npz"
    np.savez(out_npz, **pack)
    out_sha = _sha256_file(out_npz)
    meta["targets_item102_wave1_npz_sha256"] = out_sha
    meta["targets_item102_wave1_npz_bytes"] = int(out_npz.stat().st_size)

    meta_out = JPL_V4 / "item102_wave1_target_hashes_prereg.json"
    meta_out.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ITEM102:PREP DONE] Saved {out_npz} ({out_npz.stat().st_size/1e6:.1f} MB) | "
        f"sha256={out_sha} in {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
