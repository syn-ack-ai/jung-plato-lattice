#!/usr/bin/env python3
"""
Build Item 117e Wide Single-Teacher Targets (`T1w512` at k=512, `T1w1024` at k=1,024) for Item 102a Grid Amendment (CPU Only).

Creates strictly outside git (`$SYSTEMONE_ROOT/exp266_formal_logic/phase_a_isolation_prep/targets_item102_wave1_wide_512_1024.npz`):
  - Exact bit-identical `1-to-1` passage/checkpoint alignment (`4,907` passages, `32,107` checkpoints) with
    `targets_item102_wave1_targets_256.npz` (asserted exact).
  - `T1w512_gemma_{30,50,70,85}_tr`  (`k = 512` PCA of `gemma4_31b` on All-4 `32,107` checkpoints)
  - `T1w1024_gemma_{30,50,70,85}_tr` (`k = 1,024` PCA of `gemma4_31b` on All-4 `32,107` checkpoints)
  - Computes & records the exact share of each teacher's full-width state variance kept at its `k` for EVERY
    Item 102 Wave 1 target (`C0` [all 5 consensus teachers at `k=256`], `T1` [`gemma4_31b` at `k=256`],
    `T2` [`qwen38_27b` at `k=256`], `T1w512` [`gemma4_31b` at `k=512`], `T1w1024` [`gemma4_31b` at `k=1,024`])
    and updates `item102_wave1_target_hashes_prereg.json` with the locked SHA-256 pre-run.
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

for _p in (str(E258_DIR), str(E264_DIR), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import extract_and_align_code_lattice as cl  # noqa: E402
import extract_world_myth_5fam_mlx as e264  # noqa: E402

DEPTHS = (30, 50, 70, 85)
ALL_7 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b")
CONSENSUS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pca_multi_k(Xtr: np.ndarray, ks=(256, 512, 1024)):
    """Compute top-max(ks) centered PCA scores & exact share of full-width state variance kept at each k."""
    X = Xtr.astype(np.float64)
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    tot_var = max(1e-12, float(np.sum(Xc ** 2)))
    # Fast eigendecomposition of D x D covariance (or SVD on Xc)
    D = Xc.shape[1]
    if D <= 6000:
        C = Xc.T @ Xc
        evals, evecs = np.linalg.eigh(C)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(0.0, evals[order])
        evecs = evecs[:, order]
        max_k = min(max(ks), D)
        scores_max = (Xc @ evecs[:, :max_k]).astype(np.float32)
        cum_var = np.cumsum(evals) / tot_var
    else:
        _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        evals = s ** 2
        max_k = min(max(ks), Vt.shape[0])
        scores_max = (Xc @ Vt[:max_k].T).astype(np.float32)
        cum_var = np.cumsum(evals) / tot_var

    out_scores = {}
    out_var = {}
    for k in ks:
        kk = min(k, scores_max.shape[1])
        out_scores[k] = scores_max[:, :kk].copy()
        out_var[k] = round(float(cum_var[kk - 1]), 5)
    return out_scores, out_var, int(D)


def main():
    t0 = time.time()
    p256 = OUT_DIR / "targets_item102_wave1_targets_256.npz"
    d256 = np.load(p256)
    n_pass = len(d256["tr_ids_off"]) - 1
    n_pts = len(d256["tr_pts_flat"])
    assert n_pass == 4907 and n_pts == 32107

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
    assert np.array_equal(np.concatenate([id_wm, id_en, id_he, id_lg]), d256["tr_ids_flat"])
    assert np.array_equal(np.concatenate([pt_wm, pt_en, pt_he, pt_lg]), d256["tr_pts_flat"])
    print("[ITEM117e] Verified bit-exact alignment with targets_item102_wave1_targets_256.npz!", flush=True)

    wide_pack = {
        "tr_ids_flat": d256["tr_ids_flat"].astype(np.int32),
        "tr_ids_off": d256["tr_ids_off"].astype(np.int64),
        "tr_pts_flat": d256["tr_pts_flat"].astype(np.int32),
        "tr_pts_off": d256["tr_pts_off"].astype(np.int64),
    }
    var_kept_report = {}
    wide_stats = {}

    for dep in DEPTHS:
        dk = f"d{dep}"
        var_kept_report[dk] = {}
        # 1. Exact state variance kept at k=256 for every one of the 5 consensus teachers (for C0, T1, T2)
        for tname in CONSENSUS_5:
            Xtr = np.concatenate([
                cl._slice_keep(raw_wm[tname][f"tr_pts_{dep}"], raw_wm[tname]["tr_cnt"], raw_wm[tname]["tr_ok"], k_wm),
                cl._slice_keep(raw_tb[tname][f"en_tr_pts_{dep}"], raw_tb[tname]["en_tr_cnt"], raw_tb[tname]["en_tr_ok"], k_en),
                cl._slice_keep(raw_tb[tname][f"he_tr_pts_{dep}"], raw_tb[tname]["he_tr_cnt"], raw_tb[tname]["he_tr_ok"], k_he),
                cl._slice_keep(raw_lg[tname][f"tr_pts_{dep}"], raw_lg[tname]["tr_cnt"], raw_lg[tname]["tr_ok"], k_lg),
            ], axis=0)
            ks_t = (256, 512, 1024) if tname == "gemma4_31b" else (256,)
            scores, vdict, d_full = _pca_multi_k(Xtr, ks=ks_t)
            var_kept_report[dk][tname] = {"d_full": d_full, **{f"k{k}_var_kept": vdict[k] for k in ks_t}}
            if tname == "gemma4_31b":
                for kw in (512, 1024):
                    arr = scores[kw].astype(np.float16)  # float16 keeps file ~1.1GB vs 2.2GB, cast to float32 at load
                    wide_pack[f"T1w{kw}_gemma_{dep}_tr"] = arr
                    arr32 = arr.astype(np.float32)
                    wide_stats[f"T1w{kw}_gemma_{dk}"] = {
                        "teacher": "gemma4_31b",
                        "k": int(kw),
                        "d_full": int(d_full),
                        "pca_var_exp": vdict[kw],
                        "raw_dim_std_mean": round(float(arr32.std(axis=0).mean()), 6),
                        "raw_dim_std_min": round(float(arr32.std(axis=0).min()), 6),
                        "raw_dim_std_max": round(float(arr32.std(axis=0).max()), 6),
                    }
        c5_mean_256 = round(float(np.mean([var_kept_report[dk][t]["k256_var_kept"] for t in CONSENSUS_5])), 5)
        var_kept_report[dk]["C0_5teacher_mean_k256_var_kept"] = c5_mean_256
        g_v = var_kept_report[dk]["gemma4_31b"]
        q_v = var_kept_report[dk]["qwen38_27b"]
        print(
            f"  [ITEM117e {dk}] C0(5t mean k256)={c5_mean_256:.4f} | T2_qwen38(k256)={q_v['k256_var_kept']:.4f} | "
            f"gemma4_31b: k256={g_v['k256_var_kept']:.4f}, k512={g_v['k512_var_kept']:.4f}, k1024={g_v['k1024_var_kept']:.4f}",
            flush=True,
        )

    out_wide = OUT_DIR / "targets_item102_wave1_wide_512_1024.npz"
    np.savez(out_wide, **wide_pack)
    wide_sha = _sha256_file(out_wide)

    prereg_p = JPL_V4 / "item102_wave1_target_hashes_prereg.json"
    prereg = json.loads(prereg_p.read_text(encoding="utf-8"))
    prereg["item117e_wide_targets_amendment"] = {
        "wide_targets_basename": out_wide.name,
        "wide_targets_bytes": int(out_wide.stat().st_size),
        "wide_targets_sha256": wide_sha,
        "secondary_wide_arms": ["T1w512", "T1w512s", "T1w1024", "T1w1024s"],
        "head_width_rule": "d_hid = max(512, k) so k=256 & k=512 use d_hid=512 and k=1,024 uses d_hid=1,024 (no rank-512 bottleneck)",
        "primary_contrasts_unchanged": "P1 and P2 remain strictly on T1 at k=256 (C0 width); T1w512 & T1w1024 are secondary.",
        "teacher_state_variance_kept_at_k": var_kept_report,
        "wide_target_stats": wide_stats,
        "builder_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    prereg_p.write_text(json.dumps(prereg, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM117e DONE] Saved {out_wide.name} ({out_wide.stat().st_size/1e6:.1f} MB, sha256={wide_sha}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
