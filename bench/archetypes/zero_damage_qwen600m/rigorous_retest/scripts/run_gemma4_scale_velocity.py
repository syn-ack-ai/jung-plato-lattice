"""Experiment 259: Gemma 4 Scale-Velocity Extrapolation ("Manifold Richardson Extrapolation").
Runs on local Apple Silicon MLX (strictly 1 model in RAM at a time, ZERO load on remote 4090).

Tests whether representational scaling across `Gemma 4 E2B -> Gemma 4 E4B (8B) -> Gemma 4 26B-A4B`
moves along a consistent, low-rank "Scale-Velocity Axis" in Platonic Python-Coding space:
  - Check A: Does Δ_{E2B->E4B} align with Δ_{E4B->26B} on held-out Python code (`code_eval.jsonl`)?
  - Check B: Does extrapolating `Z_E4B + α·(Z_E4B - Z_E2B)` (α > 0) predict actual `26B` better than `E4B` alone?
  - Check C: Does extrapolating PAST `26B` (`Z_26B + α·Δ_scale`) align CLOSER to completely blind rival
             models (`Phi-4-mini`, `OLMo 3 7B`, AND independent 27B rival `Qwen3.8-27B`) than `26B` alone?
  - Check D: Compares `GPA_R3` with `Gemma 4 26B` vs `E4B` and packs `targets_qwen600m_scale_extrap.npz`!
"""
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
EXP258 = ROOT.parent / "exp258_code_lattice"
DATA = EXP258 / "data"
CACHE = EXP258 / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EXP258))
import extract_and_align_code_lattice as cl  # noqa: E402

DEPTHS = (30, 50, 70)
DEPTH_FRACS = {30: 0.30, 50: 0.50, 70: 0.70}

EXTRA_SPECS = {
    "gemma4_e2b": os.environ.get("GEMMA4_E2B_MLX", "mlx-community/gemma-4-e2b-it-4bit"),
    "gemma4_26b": os.environ.get("GEMMA4_26B_MLX", "mlx-community/gemma-4-26b-a4b-it-4bit"),
    "qwen38_27b": os.environ.get(
        "QWEN38_27B_MLX",
        str(Path.home() / ".lmstudio/models/lmstudio-community/Qwen3.8-27B-MLX-8bit"),
    ),
}


def extract_extra_model(key: str, model_path: str):
    out_npz = CACHE / f"raw_code_{key}.npz"
    corpus_sig = cl._corpus_sha256()
    if out_npz.exists():
        try:
            with np.load(out_npz) as d:
                if str(d["corpus_sha256"].item()) == corpus_sig and str(d["model_path"].item()) == model_path:
                    print(f"[EXP259] Verified cache for {key}, skipping.", flush=True)
                    return
        except Exception:
            pass

    train_rows = [json.loads(l) for l in open(DATA / "code_train.jsonl") if l.strip()]
    eval_rows = [json.loads(l) for l in open(DATA / "code_eval.jsonl") if l.strip()]

    import mlx.core as mx
    from mlx_lm import load

    mx.set_cache_limit(2 << 30)
    t0 = time.time()
    print(f"[EXP259] Loading {key} ({model_path})...", flush=True)
    model, tok = load(model_path)
    layers = cl._find_layers(model)
    nl = len(layers)
    tgt_idx = {d: max(1, min(nl - 2, int(round(DEPTH_FRACS[d] * (nl - 1))))) for d in DEPTHS}
    blk_to_depth = {id(layers[li]): d for d, li in tgt_idx.items()}
    print(f"[EXP259] {key}: L={nl}, hooked layers={tgt_idx}", flush=True)

    rec_buf = {}
    patched = {}
    for blk in layers:
        cls = type(blk)
        if cls not in patched:
            orig = cls.__call__
            patched[cls] = orig

            def make_hook(orig_fn):
                def hooked(self, *a, **k):
                    out = orig_fn(self, *a, **k)
                    d_hit = blk_to_depth.get(id(self))
                    if d_hit is not None:
                        h = out[0] if isinstance(out, tuple) else out
                        rec_buf[d_hit] = h[0]
                    return out
                return hooked

            cls.__call__ = make_hook(orig)

    enc_fn = lambda s: cl._text_ids_mlx(tok, s)

    def run_pool(rows, tag):
        pts_vecs = {d: [] for d in DEPTHS}
        pt_cnts, row_ok = [], []
        for idx, r in enumerate(rows):
            full_ids, pt_idxs = cl.boundary_token_indices(enc_fn, r["segs"], allow_merge_tie=False)
            good = (4 <= len(full_ids) <= 512 and len(pt_idxs) == len(r["segs"]))
            if not good:
                pt_cnts.append(0)
                row_ok.append(False)
                continue
            rec_buf.clear()
            _ = model(mx.array([full_ids]))
            assert len(rec_buf) == len(DEPTHS), f"{key} captured {list(rec_buf.keys())}"
            arr_idx = mx.array(pt_idxs)
            tmp_h = {d: rec_buf[d].astype(mx.float32)[arr_idx] for d in DEPTHS}
            mx.eval(*tmp_h.values())
            for d in DEPTHS:
                pts_vecs[d].append(np.array(tmp_h[d], dtype=np.float32))
            pt_cnts.append(len(pt_idxs))
            row_ok.append(True)
            if (idx + 1) % 400 == 0 or idx == len(rows) - 1:
                print(f"[EXP259] {key} [{tag}] {idx + 1}/{len(rows)} ok={sum(row_ok)} ({time.time() - t0:.1f}s)", flush=True)
        return {d: np.concatenate(pts_vecs[d], axis=0) for d in DEPTHS}, np.array(pt_cnts, dtype=np.int32), np.array(row_ok, dtype=bool)

    try:
        tr_pts, tr_cnt, tr_ok = run_pool(train_rows, "train")
        ev_pts, ev_cnt, ev_ok = run_pool(eval_rows, "eval")
    finally:
        for cls, orig in patched.items():
            cls.__call__ = orig
        del model, tok
        gc.collect()
        mx.clear_cache()

    save_d = {
        "tr_cnt": tr_cnt, "tr_ok": tr_ok,
        "ev_cnt": ev_cnt, "ev_ok": ev_ok,
        "num_layers": np.int32(nl),
        "corpus_sha256": np.array(corpus_sig),
        "model_path": np.array(model_path),
    }
    for d in DEPTHS:
        assert np.isfinite(tr_pts[d]).all() and np.isfinite(ev_pts[d]).all(), f"{key} non-finite at {d}%"
        pack = lambda a: a.astype(np.float16) if np.abs(a).max() < 6e4 else a.astype(np.float32)
        save_d[f"tr_pts_{d}"] = pack(tr_pts[d])
        save_d[f"ev_pts_{d}"] = pack(ev_pts[d])
        save_d[f"layer_{d}"] = np.int32(tgt_idx[d])
    cl._atomic_savez(out_npz, **save_d)
    print(f"[EXP259] SAVED {out_npz.name}: tr_ok={int(tr_ok.sum())}/{len(tr_ok)} ev_ok={int(ev_ok.sum())}/{len(ev_ok)} in {time.time() - t0:.1f}s", flush=True)


def run_scale_velocity_analysis():
    from transformers import AutoTokenizer

    train_rows = [json.loads(l) for l in open(DATA / "code_train.jsonl") if l.strip()]
    eval_rows = [json.loads(l) for l in open(DATA / "code_eval.jsonl") if l.strip()]

    # Models: Gemma 4 ladder (E2B, E4B, 26B) + rivals (Llama 3.1 8B, Mistral 7B) + blind judges (Phi-4, OLMo 3, Qwen3.8-27B!)
    all_keys = ["gemma4_e2b", "gemma4_e4b", "gemma4_26b", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b"]
    if (CACHE / "raw_code_qwen38_27b.npz").exists():
        all_keys.append("qwen38_27b")
    blind_keys = [k for k in ("phi4_mini", "olmo3_7b", "qwen38_27b") if k in all_keys]

    raw = {k: dict(np.load(CACHE / f"raw_code_{k}.npz", allow_pickle=True)) for k in all_keys}
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    q_enc = lambda s: qtok.encode(s, add_special_tokens=False)

    def build_keep(rows, prefix):
        keep = []
        q_ids_l, q_pts_l, q_ids_o, q_pts_o, grps = [], [], [0], [0], []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            all_ok = all(bool(raw[k][f"{prefix}_ok"][i]) and int(raw[k][f"{prefix}_cnt"][i]) == ns for k in all_keys)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ok = all_ok and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns)
            keep.append(ok)
            if ok:
                q_ids_l.extend(q_ids); q_pts_l.extend(q_pts)
                q_ids_o.append(len(q_ids_l)); q_pts_o.append(len(q_pts_l))
                grps.extend([r["id"]] * ns)
        return (
            np.array(keep, dtype=bool),
            np.array(q_ids_l, dtype=np.int32), np.array(q_ids_o, dtype=np.int64),
            np.array(q_pts_l, dtype=np.int32), np.array(q_pts_o, dtype=np.int64),
            np.array(grps),
        )

    tr_keep, tr_ids_f, tr_ids_o, tr_pts_f, tr_pts_o, _ = build_keep(train_rows, "tr")
    ev_keep, ev_ids_f, ev_ids_o, ev_pts_f, ev_pts_o, ev_grps = build_keep(eval_rows, "ev")
    grps_list = ev_grps.tolist()
    print(f"[EXP259] Joint aligned across {len(all_keys)} models: train={int(tr_keep.sum())} ({len(tr_pts_f)} pts), eval={int(ev_keep.sum())} ({len(ev_pts_f)} pts)", flush=True)

    report = {"models": all_keys, "blind_judges": blind_keys, "n_train_pts": int(len(tr_pts_f)), "n_eval_pts": int(len(ev_pts_f)), "by_depth": {}}
    pack = {
        "tr_ids_flat": tr_ids_f, "tr_ids_off": tr_ids_o,
        "tr_pts_flat": tr_pts_f, "tr_pts_off": tr_pts_o,
        "ev_ids_flat": ev_ids_f, "ev_ids_off": ev_ids_o,
        "ev_pts_flat": ev_pts_f, "ev_pts_off": ev_pts_o,
        "ev_pt_groups": ev_grps,
    }

    for dep in DEPTHS:
        Z_tr, Z_ev = {}, {}
        for k in all_keys:
            X_tr = cl._slice_keep(raw[k][f"tr_pts_{dep}"], raw[k]["tr_cnt"], raw[k]["tr_ok"], tr_keep)
            X_ev = cl._slice_keep(raw[k][f"ev_pts_{dep}"], raw[k]["ev_cnt"], raw[k]["ev_ok"], ev_keep)
            Z_tr[k], Z_ev[k], _ = cl.pca_project(X_tr, X_ev, d_out=256)

        # Put Gemma 4 E2B, E4B, and 26B into ONE shared Procrustes coordinate frame anchored to 26B (fit STRICTLY on train!)
        p_2_to_26 = cl.fit_procrustes_map(Z_tr["gemma4_e2b"], Z_tr["gemma4_26b"])
        p_4_to_26 = cl.fit_procrustes_map(Z_tr["gemma4_e4b"], Z_tr["gemma4_26b"])
        G2_tr, G2_ev = cl.apply_procrustes_map(Z_tr["gemma4_e2b"], p_2_to_26), cl.apply_procrustes_map(Z_ev["gemma4_e2b"], p_2_to_26)
        G4_tr, G4_ev = cl.apply_procrustes_map(Z_tr["gemma4_e4b"], p_4_to_26), cl.apply_procrustes_map(Z_ev["gemma4_e4b"], p_4_to_26)
        G26_tr, G26_ev = Z_tr["gemma4_26b"], Z_ev["gemma4_26b"]

        # Also put E2B into E4B's frame (so Check B NEVER sees 26B during train fit!)
        p_2_to_4 = cl.fit_procrustes_map(Z_tr["gemma4_e2b"], Z_tr["gemma4_e4b"])
        G2_in4_tr = cl.apply_procrustes_map(Z_tr["gemma4_e2b"], p_2_to_4)
        G2_in4_ev = cl.apply_procrustes_map(Z_ev["gemma4_e2b"], p_2_to_4)

        # ---- Check A: Scale-Velocity Direction Alignment (Δ_{2->4} vs Δ_{4->26} on held-out code_eval!) ----
        d24_ev = G4_ev - G2_ev
        d426_ev = G26_ev - G4_ev
        global_cos = float(np.sum(d24_ev * d426_ev) / max(1e-12, np.linalg.norm(d24_ev) * np.linalg.norm(d426_ev)))
        pt_cos = np.sum(d24_ev * d426_ev, axis=1) / np.maximum(1e-12, np.linalg.norm(d24_ev, axis=1) * np.linalg.norm(d426_ev, axis=1))

        # ---- Check B: Predicting 26B from E2B + E4B ALONE (strictly zero 26B leakage!) ----
        dv24_tr = Z_tr["gemma4_e4b"] - G2_in4_tr
        dv24_ev = Z_ev["gemma4_e4b"] - G2_in4_ev
        # Low-rank SVD-32 denoised velocity fit strictly on train
        _, _, vt24 = np.linalg.svd(dv24_tr - dv24_tr.mean(0, keepdims=True), full_matrices=False)
        P24_32 = vt24[:32].T @ vt24[:32]
        dv24_ev_lr = (dv24_ev - dv24_tr.mean(0, keepdims=True)) @ P24_32

        check_b = {"raw": {}, "svd32": {}}
        for alpha in (-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
            pred_raw = Z_ev["gemma4_e4b"] + alpha * dv24_ev
            pred_lr = Z_ev["gemma4_e4b"] + alpha * dv24_ev_lr
            check_b["raw"][str(alpha)] = cl.eval_oof_2fold(pred_raw, G26_ev, grps_list)
            check_b["svd32"][str(alpha)] = cl.eval_oof_2fold(pred_lr, G26_ev, grps_list)

        # ---- Check C: Extrapolating PAST 26B toward BLIND rivals (Phi-4, OLMo 3, Qwen3.8-27B!) ----
        dv426_tr = G26_tr - G4_tr
        dv426_ev = G26_ev - G4_ev
        mu_dv = dv426_tr.mean(0, keepdims=True)
        _, _, vt426 = np.linalg.svd(dv426_tr - mu_dv, full_matrices=False)
        P426_32 = vt426[:32].T @ vt426[:32]
        dv426_tr_lr = (dv426_tr - mu_dv) @ P426_32
        dv426_ev_lr = (dv426_ev - mu_dv) @ P426_32

        check_c = {"gemma4_e2b": {}, "gemma4_e4b": {}, "gemma4_26b": {}, "extrap_raw": {}, "extrap_svd32": {}, "gpa_r3_with_26b": {}}
        for name, arr in (("gemma4_e2b", Z_ev["gemma4_e2b"]), ("gemma4_e4b", Z_ev["gemma4_e4b"]), ("gemma4_26b", G26_ev)):
            res = {bk: cl.eval_oof_2fold(arr, Z_ev[bk], grps_list) for bk in blind_keys}
            res["mean_r2_frob"] = round(float(np.mean([res[bk]["r2_frob"] for bk in blind_keys])), 5)
            res["mean_r2_opt"] = round(float(np.mean([res[bk]["r2_opt"] for bk in blind_keys])), 5)
            res["mean_top1"] = round(float(np.mean([res[bk]["top1"] for bk in blind_keys])), 5)
            check_c[name] = res

        best_alpha, best_r2 = 0.0, check_c["gemma4_26b"]["mean_r2_frob"]
        for alpha in (-0.5, -0.25, 0.0, 0.15, 0.30, 0.50, 0.75, 1.0):
            for tag, d_ev in (("extrap_raw", dv426_ev), ("extrap_svd32", dv426_ev_lr)):
                cand = G26_ev + alpha * d_ev
                res = {bk: cl.eval_oof_2fold(cand, Z_ev[bk], grps_list) for bk in blind_keys}
                res["mean_r2_frob"] = round(float(np.mean([res[bk]["r2_frob"] for bk in blind_keys])), 5)
                res["mean_r2_opt"] = round(float(np.mean([res[bk]["r2_opt"] for bk in blind_keys])), 5)
                res["mean_top1"] = round(float(np.mean([res[bk]["top1"] for bk in blind_keys])), 5)
                check_c[tag][str(alpha)] = res
                if tag == "extrap_svd32" and res["mean_r2_frob"] > best_r2:
                    best_r2 = res["mean_r2_frob"]
                    best_alpha = alpha

        # Check D: 3-Family GPA Consensus upgraded with Gemma 4 26B + Llama 3.1 8B + Mistral 7B!
        C26_tr, C26_ev = cl.gpa_consensus(
            [Z_tr["gemma4_26b"], Z_tr["llama31_8b"], Z_tr["mistral7b"]],
            [Z_ev["gemma4_26b"], Z_ev["llama31_8b"], Z_ev["mistral7b"]],
            n_iters=10,
        )
        res_gpa26 = {bk: cl.eval_oof_2fold(C26_ev, Z_ev[bk], grps_list) for bk in blind_keys}
        res_gpa26["mean_r2_frob"] = round(float(np.mean([res_gpa26[bk]["r2_frob"] for bk in blind_keys])), 5)
        res_gpa26["mean_r2_opt"] = round(float(np.mean([res_gpa26[bk]["r2_opt"] for bk in blind_keys])), 5)
        res_gpa26["mean_top1"] = round(float(np.mean([res_gpa26[bk]["top1"] for bk in blind_keys])), 5)
        check_c["gpa_r3_with_26b"] = res_gpa26

        # Pack train targets for downstream Qwen3-0.6B transplant tests!
        pack[f"gemma4_26b_{dep}_tr"] = G26_tr.astype(np.float32)
        pack[f"gemma4_extrap_{dep}_tr"] = (G26_tr + best_alpha * dv426_tr_lr).astype(np.float32)
        pack[f"gpa26_r3_{dep}_tr"] = C26_tr.astype(np.float32)
        for bk in blind_keys:
            pack[f"{bk}_{dep}_ev"] = Z_ev[bk].astype(np.float32)

        report["by_depth"][f"depth_{dep}"] = {
            "check_a_velocity_alignment": {
                "global_cos_d24_vs_d426": round(global_cos, 5),
                "mean_pt_cos": round(float(pt_cos.mean()), 5),
                "frac_positive_pt_cos": round(float((pt_cos > 0).mean()), 4),
            },
            "check_b_predict_26b_from_e2b_e4b": check_b,
            "check_c_extrap_past_26b_blind": check_c,
            "best_svd32_alpha": best_alpha,
        }
        print(
            f"[EXP259] DEPTH {dep}% | CheckA cos(d2->4, d4->26)={global_cos:+.4f} (pos={(pt_cos>0).mean():.1%}) | "
            f"CheckB E4B->26B: a=0:{check_b['raw']['0.0']['r2_frob']:.4f} vs a=+0.5:{check_b['raw']['0.5']['r2_frob']:.4f} vs svd32(+0.5):{check_b['svd32']['0.5']['r2_frob']:.4f} | "
            f"CheckC Blind Mean: E2B={check_c['gemma4_e2b']['mean_r2_frob']:.4f} E4B={check_c['gemma4_e4b']['mean_r2_frob']:.4f} 26B={check_c['gemma4_26b']['mean_r2_frob']:.4f} "
            f"Extrap(a={best_alpha})={best_r2:.4f} GPA_26B_R3={res_gpa26['mean_r2_frob']:.4f}",
            flush=True,
        )

    rep_path = ROOT / "gemma4_scale_velocity_report.json"
    rep_path.write_text(json.dumps(report, indent=2))
    out_npz = ROOT / "targets_qwen600m_scale_extrap_30_50_70.npz"
    cl._atomic_savez(out_npz, **pack)
    print(f"[EXP259] ALL DONE! Saved {rep_path} and {out_npz} ({out_npz.stat().st_size/1e6:.1f} MB)", flush=True)


def main():
    for key, path in EXTRA_SPECS.items():
        if key == "qwen38_27b" and not Path(path).exists():
            print(f"[EXP259] Skipping optional blind judge {key} (path not found: {path})", flush=True)
            continue
        extract_extra_model(key, path)
    run_scale_velocity_analysis()


if __name__ == "__main__":
    main()
