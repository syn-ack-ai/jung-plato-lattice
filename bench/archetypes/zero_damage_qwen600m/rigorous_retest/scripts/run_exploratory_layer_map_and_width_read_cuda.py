#!/usr/bin/env python3
"""
Exploratory GPU Forward-Only Study — AUTHOR'S NOTE 2026-12-06 ~10:00 PT, Items 2 & 3:
  - Item 2: LAYER MAP SWEEP (Qwen3-0.6B-Base 28L & Qwen3-1.7B-Base 28L, same Frame(ii) splits:
      cal_local=2,000, dev_local=1,000, eval_local=1,000; zero leakage):
      * Extracts ALL 28 post-layer read-point states (L0..L27) in ONE forward pass per model.
      * Saves held-out 2,000-passage read-point states at every layer in lossless native bf16 (.pt)
        to local cache_dir (no Mac, no HF; zero text stored) with logged SHA-256.
      * For every teacher depth d in {30, 50, 70} and every student layer l in 0..27:
        fits Procrustes bridge strictly on cal_local -> Frame(ii) T2_cal[d]; reports on dev_local:
        dev_z_shape_mse, band R^2 (1-5, 6-20, 21-64, 65-256, all_256), and 4-family code TCC
        a, b, E(4)=a+b/4, E(1)/E(4), E(4)/E(inf), ceiling (distance geometry only!).
      * Selects best layer per depth strictly on dev_local (both unconstrained & strictly monotone
        l30 < l50 < l70), then evaluates the dev-chosen triple strictly on eval_local (1,000)
        with 2,000-draw passage-clustered bootstrap TCC and dual-grid Ridge.
      * 0.6B reading: LEGACY_TRIPLE_OK if dev-best improves dev_z_shape_mse sum by < 5% over
        [5, 15, 22]; else LAYER_MAP_OFF (with exact per-depth improvement; triggers adding
        b_prime_dev_layers to CODE-AWARE SHAPE!).
      * Registered prediction (~10:00 PT): LAYER_MAP_OFF at d30 for 0.6B.

  - Item 3: WIDTH-MATCHED READ (Qwen3-1.7B-Base d=2048 & Qwen3-8B-Base d=4096 -> top 1,024 PCs
      fitted strictly on cal_local, so every size reads from 1,024 coordinates):
      * 1.7B evaluated directly from the Item 2 extracted cal/dev/eval tensors (zero extra pass)
        at matched [5, 15, 22] (like-for-like), nominal [8, 14, 19], and dev-best triple.
      * 8B extracted in ONE forward pass on [6, 11, 18, 19, 25, 29] (proportional [6, 19, 29]
        like-for-like + nominal [11, 18, 25] "best layers on dev").
      * Compares dual-grid spectral Ridge tail (65-256) R^2 (dev_local -> eval_local) against
        full-width (2048/4096) and 0.6B (1024; also checks exact 1024-PC rotation invariance on 0.6B!).
      * Reading: TAIL_GAIN_IS_NOT_WIDTH if width-matched tail R^2 keeps >= 80% of its rise over
        0.6B; else TAIL_GAIN_PARTLY_WIDTH.

Word locks (~10:00 PT Item 1): "distance geometry only" beside every TCC number; nominal / dev-best
kept strictly separate from like-for-like triples. Zero text stored. Zero PII. bf16, TF32 OFF.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_exploratory_code_shape_portrait_cpu as port_mod  # noqa: E402
import run_exploratory_live_shape_sync_qwen06b_cuda as sync_mod  # noqa: E402
import run_exploratory_portrait_items124_cpu as i124_mod  # noqa: E402
import run_exploratory_student_already_has_cuda as sah_mod  # noqa: E402
import run_exploratory_student_size_3a_3b_cuda as sz_mod  # noqa: E402
import run_exploratory_teacher_count_check_cpu as tcc_mod  # noqa: E402

DEPTHS = (30, 50, 70)
BANDS = sah_mod.BANDS
PCA_K = 256
WIDTH_K = 1024
N_BOOT = 2000
SEED_BOOT = 20261264

REV_Q06 = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
REV_Q17 = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
REV_Q8B = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def extract_all_layers_bf16_cpu(
    model: Any,
    pack: dict[str, Any],
    row_locals: np.ndarray,
    layer_indices: list[int],
    pad_id: int,
    batch_size: int,
) -> dict[int, Any]:
    """Memory-compact lossless torch.bfloat16 extraction on CPU matching sync_mod._extract_student_states_on_rows."""
    import torch

    ids_f, ids_o = pack["ids_flat"], pack["ids_off"]
    pts_f, pts_o = pack["pts_flat"], pack["pts_off"]
    row_list = row_locals.tolist()
    row_write_off = np.zeros(len(row_list) + 1, dtype=np.int64)
    for ir, r in enumerate(row_list):
        row_write_off[ir + 1] = row_write_off[ir] + int(pts_o[r + 1] - pts_o[r])
    n_pts_tot = int(row_write_off[-1])
    d_model = int(model.config.hidden_size)
    out_buf = {li: torch.empty((n_pts_tot, d_model), dtype=torch.bfloat16) for li in layer_indices}

    layers = model.model.layers
    cap: dict[int, Any] = {}
    hooks = [
        layers[li].register_forward_hook(
            lambda _m, _i, o, idx=li: cap.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach())
        )
        for li in layer_indices
    ]
    order = sorted(range(len(row_list)), key=lambda i: int(ids_o[row_list[i] + 1] - ids_o[row_list[i]]))
    try:
        with torch.inference_mode():
            for st in range(0, len(order), batch_size):
                chunk = order[st : st + batch_size]
                seqs = [ids_f[ids_o[row_list[ci]] : ids_o[row_list[ci] + 1]] for ci in chunk]
                max_l = max(len(s) for s in seqs)
                inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device="cuda")
                att = torch.zeros((len(chunk), max_l), dtype=torch.long, device="cuda")
                for bi, s in enumerate(seqs):
                    inp[bi, : len(s)] = torch.from_numpy(s)
                    att[bi, : len(s)] = 1
                cap.clear()
                _ = model.model(input_ids=inp, attention_mask=att, use_cache=False)
                # Gather read positions on GPU -> single compact bf16 copy to CPU per layer!
                b_idx_l, p_idx_l, w_slices = [], [], []
                for bi, ci in enumerate(chunk):
                    r = row_list[ci]
                    pts = pts_f[pts_o[r] : pts_o[r + 1]]
                    b_idx_l.append(np.full(len(pts), bi, dtype=np.int64))
                    p_idx_l.append(pts.astype(np.int64))
                    w_slices.append((int(row_write_off[ci]), int(row_write_off[ci + 1])))
                b_t = torch.from_numpy(np.concatenate(b_idx_l)).to("cuda")
                p_t = torch.from_numpy(np.concatenate(p_idx_l)).to("cuda")
                for li in layer_indices:
                    gathered = cap[li][b_t, p_t, :].to(torch.bfloat16).cpu()
                    off = 0
                    for w0, w1 in w_slices:
                        ln = w1 - w0
                        out_buf[li][w0:w1] = gathered[off : off + ln]
                        off += ln
    finally:
        for hh in hooks:
            hh.remove()
    return out_buf


def quick_tcc_point(ts: list[str], Y_teachers: dict[str, np.ndarray], Y_stu: np.ndarray, m: int) -> dict[str, Any]:
    """Exact point estimate of a, b, E(m), E1/Em, Em/Einf, ceiling (no bootstrap) for fast 84-cell layer sweep."""
    # Pairwise mean teacher squared Frobenius distance
    n_pairs = 0
    d_tt = 0.0
    for i in range(m):
        for j in range(i + 1, m):
            diff = Y_teachers[ts[i]] - Y_teachers[ts[j]]
            d_tt += float(np.sum(diff * diff))
            n_pairs += 1
    b = 0.5 * (d_tt / float(n_pairs))
    d_st = sum(float(np.sum((Y_stu - Y_teachers[t]) ** 2)) for t in ts) / float(m)
    a = d_st - b
    ceil = (1.0 + b / a) if a > 1e-12 else None
    em = a + b / float(m)
    e1 = a + b
    return {
        "a": round(a, 5),
        "b": round(b, 5),
        "a_minus_b": round(a - b, 5),
        "E_4": round(em, 5),
        "E1_over_E4": round(e1 / em, 5) if em > 1e-12 else None,
        "E4_over_Einf": round(1.0 + b / (float(m) * a), 5) if a > 1e-12 else None,
        "ceiling": round(ceil, 5) if ceil is not None else None,
    }


def pick_best_monotone_triple(mse_mat: dict[int, list[float]]) -> tuple[int, int, int, float]:
    """Return (l30, l50, l70, sum_mse) minimizing sum over strictly monotone l30 < l50 < l70."""
    L = len(mse_mat[30])
    best = (0, 1, 2, float("inf"))
    m30, m50, m70 = mse_mat[30], mse_mat[50], mse_mat[70]
    for a in range(L - 2):
        for b in range(a + 1, L - 1):
            ab = m30[a] + m50[b]
            if ab >= best[3]:
                continue
            for c in range(b + 1, L):
                s = ab + m70[c]
                if s < best[3]:
                    best = (a, b, c, s)
    return best


def decide_width_reading(r2_06: float, r2_full: float, r2_w1024: float) -> dict[str, Any]:
    gain_full = r2_full - r2_06
    gain_w = r2_w1024 - r2_06
    frac = (gain_w / gain_full) if abs(gain_full) > 1e-9 else None
    reading = "TAIL_GAIN_IS_NOT_WIDTH" if (frac is not None and gain_full > 0 and frac >= 0.80) else "TAIL_GAIN_PARTLY_WIDTH"
    return {
        "r2_06b_ref": round(r2_06, 5),
        "r2_full_width": round(r2_full, 5),
        "r2_width_1024": round(r2_w1024, 5),
        "gain_full_vs_06b": round(gain_full, 5),
        "gain_w1024_vs_06b": round(gain_w, 5),
        "retained_share": round(frac, 5) if frac is not None else None,
        "reading": reading,
    }


def mode_self_test() -> None:
    t0 = time.time()
    # Test monotone triple picker
    mm = {30: [2.0, 0.5, 1.0, 1.5], 50: [1.5, 0.4, 0.6, 1.2], 70: [1.8, 1.1, 0.3, 0.7]}
    a, b, c, sm = pick_best_monotone_triple(mm)
    assert (a, b, c) == (1, 2, 3) and abs(sm - (0.5 + 0.6 + 0.7)) < 1e-12
    # Test width reading
    assert decide_width_reading(0.40, 0.60, 0.56)["reading"] == "TAIL_GAIN_IS_NOT_WIDTH"
    assert decide_width_reading(0.40, 0.60, 0.55)["reading"] == "TAIL_GAIN_PARTLY_WIDTH"
    # Test rotation invariance of Ridge when projecting D=64 -> top-64 PCs
    rng = np.random.default_rng(2026)
    X_cal = rng.normal(size=(200, 48))
    X_tr = rng.normal(size=(200, 48))
    X_ev = rng.normal(size=(100, 48))
    Y_tr = rng.normal(size=(200, 256))
    Y_ev = rng.normal(size=(100, 256))
    mu, V, _, _ = sz_mod.fit_pca_topk_fast(X_cal, 48)
    r_raw = sz_mod.fit_eval_ridge_dual_grid(X_tr, Y_tr, X_ev, Y_ev)["extended_grid"]["bands"]["65_256"]["mean_r2"]
    r_rot = sz_mod.fit_eval_ridge_dual_grid((X_tr - mu) @ V, Y_tr, (X_ev - mu) @ V, Y_ev)["extended_grid"]["bands"]["65_256"]["mean_r2"]
    assert abs(r_raw - r_rot) < 2e-5, f"Rotation invariance drift: {r_raw} vs {r_rot}"
    # Test quick_tcc_point exact match vs tcc_mod
    Yt = {f"t{i}": rng.normal(size=(80, 16)) for i in range(4)}
    Ys = rng.normal(size=(80, 16))
    for k in Yt:
        Yt[k], _, _ = tcc_mod.center_and_unit_frob(Yt[k])
    Ys, _, _ = tcc_mod.center_and_unit_frob(Ys)
    qt = quick_tcc_point(list(Yt.keys()), Yt, Ys, 4)
    Yall = dict(Yt); Yall["stu"] = Ys
    ref = tcc_mod.eval_decomposition_and_bootstrap(list(Yt.keys()), "stu", Yall, np.array([0, 40, 80]), n_boot=10, seed=1, verify_subset_identity=False)
    assert abs(qt["a"] - ref["a"]) < 2e-5 and abs(qt["b"] - ref["b"]) < 2e-5
    print(json.dumps({
        "status": "SELF_TEST_PASS",
        "ridge_rot_diff": abs(r_raw - r_rot),
        "script_sha256": sha256_file(Path(__file__)),
        "elapsed_sec": round(time.time() - t0, 3),
    }))


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()

    hf_hub = Path(args.hf_hub_dir)
    pack_p = Path(args.frames_pack)
    cdir = Path(args.cache_dir)
    sdir = Path(args.scaleup_dir)
    out_p = Path(args.out_json)

    snap_06 = hf_hub / "models--Qwen--Qwen3-0.6B-Base" / "snapshots" / REV_Q06
    snap_17 = hf_hub / "models--Qwen--Qwen3-1.7B-Base" / "snapshots" / REV_Q17
    snap_8b = hf_hub / "models--Qwen--Qwen3-8B-Base" / "snapshots" / REV_Q8B
    tok = AutoTokenizer.from_pretrained(str(snap_06), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    # Load Frame (ii) pack & exact disjoint splits
    pack_npz = np.load(pack_p, allow_pickle=False)
    pack = {k: pack_npz[k] for k in ("kept_orig_rows", "train_local", "cal_local", "dev_local", "eval_local", "ids_flat", "ids_off", "pts_flat", "pts_off")}
    train_local = pack["train_local"].astype(np.int64)
    cal_local = pack["cal_local"].astype(np.int64)
    dev_local = pack["dev_local"].astype(np.int64)
    eval_local = pack["eval_local"].astype(np.int64)
    pts_off = pack["pts_off"].astype(np.int64)
    kept_rows = pack["kept_orig_rows"].astype(np.int64)
    n_pts_all = int(pack["pts_flat"].shape[0])
    held2k_local = np.concatenate([dev_local, eval_local])

    assert len(set(cal_local.tolist()) & set(held2k_local.tolist())) == 0
    assert len(set(dev_local.tolist()) & set(eval_local.tolist())) == 0
    assert len(set(train_local.tolist()) & set(held2k_local.tolist())) == 0

    def _chunks(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        chs = [np.arange(pts_off[r], pts_off[r + 1], dtype=np.int64) for r in rows.tolist()]
        return np.concatenate(chs), np.concatenate([[0], np.cumsum([len(c) for c in chs], dtype=np.int64)])

    tr_idx, _ = _chunks(train_local)
    cal_idx, _ = _chunks(cal_local)
    dev_idx, dev_offs = _chunks(dev_local)
    ev_idx, ev_offs = _chunks(eval_local)
    h2k_idx, _ = _chunks(held2k_local)
    n_dev_pts = len(dev_idx)

    f2_mu, f2_std, cons_mu, cons_V = {}, {}, {}, {}
    T2_cal, T2_dev, T2_ev, T2_h2k, P2_dev, P2_ev, P2_h2k, Tz_dev, Tz_ev = {}, {}, {}, {}, {}, {}, {}, {}, {}
    for d in DEPTHS:
        f2_mu[d] = pack_npz[f"frame2_mu_{d}"].astype(np.float64).reshape(1, -1)
        f2_std[d] = pack_npz[f"frame2_std_{d}"].astype(np.float64).reshape(1, -1)
        F2_tr = pack_npz[f"frame2_rms_{d}"][tr_idx].astype(np.float64)
        mu_c = F2_tr.mean(axis=0, keepdims=True)
        _, V_c = i124_mod.cov_top_eigbasis(F2_tr)
        cons_mu[d], cons_V[d] = mu_c, V_c
        T2_cal[d] = pack_npz[f"frame2_rms_{d}"][cal_idx].astype(np.float64)
        T2_h2k[d] = pack_npz[f"frame2_rms_{d}"][h2k_idx].astype(np.float64)
        T2_dev[d] = T2_h2k[d][:n_dev_pts]
        T2_ev[d] = T2_h2k[d][n_dev_pts:]
        P2_h2k[d] = (T2_h2k[d] - mu_c) @ V_c
        P2_dev[d] = P2_h2k[d][:n_dev_pts]
        P2_ev[d] = P2_h2k[d][n_dev_pts:]
        Tz_dev[d] = (T2_dev[d] - f2_mu[d]) / (f2_std[d] + 1e-6)
        Tz_ev[d] = (T2_ev[d] - f2_mu[d]) / (f2_std[d] + 1e-6)
        del F2_tr
    pack_npz.close()

    # Precompute 4-fam & 3-fam teacher GPA rotations strictly on train_local
    print("[INIT] Precomputing teacher GPA rotations on train_local ...", flush=True)
    code_4 = ["gemma4_31b", "olmo3_32b", "llama31_8b", "mistral7b"]
    code_3 = ["olmo3_32b", "llama31_8b", "mistral7b"]
    t_paths = {
        "gemma4_31b": sdir / "out_big_bf16" / "pca256_gemma4_31b_bf16.npz",
        "olmo3_32b": cdir / "pca256_olmo3_32b_bf16.npz",
        "llama31_8b": sdir / "cache_bf16_2fam" / "pca256_llama31_8b_bf16.npz",
        "mistral7b": sdir / "cache_bf16_2fam" / "pca256_mistral7b_bf16.npz",
    }
    t_npzs = {k: np.load(p, allow_pickle=False) for k, p in t_paths.items()}
    t_pre: dict[int, dict[str, Any]] = {}
    for d in DEPTHS:
        Xtr, Xcal, Xdev, Xev = {}, {}, {}, {}
        for tn in code_4:
            Za = port_mod.slice_teacher_z_compact(t_npzs[tn], d, kept_rows, pts_off, n_pts_all)
            Xtr[tn], _, _ = tcc_mod.center_and_unit_frob(Za[tr_idx])
            Xcal[tn], _, _ = tcc_mod.center_and_unit_frob(Za[cal_idx])
            Xdev[tn], _, _ = tcc_mod.center_and_unit_frob(Za[dev_idx])
            Xev[tn], _, _ = tcc_mod.center_and_unit_frob(Za[ev_idx])
            del Za
        grams = tcc_mod.precompute_gram_blocks(Xtr)
        di = {}
        for lbl, ts in [("all_4_teachers", code_4), ("no_gemma_3_teachers", code_3)]:
            Rt, _ = tcc_mod.fit_gpa_from_grams(ts, grams)
            mt = len(ts)
            C_cal = sum(Xcal[t] @ Rt[t] for t in ts) / float(mt)
            C_dev = sum(Xdev[t] @ Rt[t] for t in ts) / float(mt)
            Y_dev_raw = {t: Xdev[t] @ Rt[t] for t in ts}
            Y_ev_raw = {t: Xev[t] @ Rt[t] for t in ts}
            di[lbl] = {"teachers": ts, "C_cal": C_cal, "C_dev": C_dev, "Y_dev_raw": Y_dev_raw, "Y_ev_raw": Y_ev_raw}
        t_pre[d] = di
        del Xtr, Xcal, Xdev, Xev, grams
    for z in t_npzs.values():
        z.close()

    def _run_full_layer_sweep(mtag: str, snap_p: Path, bs: int, want_width_1024: bool) -> dict[str, Any]:
        tm0 = time.time()
        print(f"\n==================== [ITEM 2 SWEEP] {mtag} (all 28 layers) ====================", flush=True)
        torch.cuda.reset_peak_memory_stats()
        m = AutoModelForCausalLM.from_pretrained(str(snap_p), dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
        n_l = len(m.model.layers)
        d_mod = int(m.config.hidden_size)
        all_ls = list(range(n_l))
        tx = time.time()
        # Extract cal_local (2,000) and heldout 2,000 (dev+eval) in lossless native bf16!
        H_cal_bf = extract_all_layers_bf16_cpu(m, pack, cal_local, all_ls, pad_id, batch_size=bs)
        H_h2k_bf = extract_all_layers_bf16_cpu(m, pack, held2k_local, all_ls, pad_id, batch_size=bs)
        # Quick 1-batch parity check on L5 against sync_mod
        ref_chk = sync_mod._extract_student_states_on_rows(m, m.model.layers, pack, dev_local[:8], [5], pad_id, batch_size=8)[5]
        same_b = extract_all_layers_bf16_cpu(m, pack, dev_local[:8], [5], pad_id, batch_size=8)[5].float().numpy()
        par_err = float(np.max(np.abs(ref_chk - same_b)))
        assert par_err == 0.0, f"Same-batch extractor parity err {par_err}"
        got_chk = H_h2k_bf[5][: ref_chk.shape[0]].float().numpy()
        mean_cross_b = float(np.mean(np.abs(ref_chk - got_chk)))
        assert mean_cross_b < 0.02, f"Cross-batch mean diff {mean_cross_b}"
        peak_gb = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)
        ext_sec = round(time.time() - tx, 2)
        print(f"  [GPU {mtag}] extracted {n_l}L x 4,000 passages in {ext_sec}s (peak={peak_gb} GiB, parity={par_err:.1e})", flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()

        # Save heldout 2,000-passage read-point states at every layer in lossless native bf16 (.pt)
        cdir.mkdir(parents=True, exist_ok=True)
        save_p = cdir / f"{mtag}_all{n_l}L_heldout2000_frame2_bf16.pt"
        torch.save({
            "model_tag": mtag,
            "n_layers": n_l,
            "d_model": d_mod,
            "dtype": "bfloat16",
            "dev_local": torch.from_numpy(dev_local.astype(np.int32)),
            "eval_local": torch.from_numpy(eval_local.astype(np.int32)),
            "n_dev_pts": int(n_dev_pts),
            "layers_h2k_bf16": {li: H_h2k_bf[li] for li in all_ls},
        }, save_p)
        saved_meta = {"filename": save_p.name, "bytes": int(save_p.stat().st_size), "sha256": sha256_file(save_p)}
        print(f"  [SAVED] {save_p.name} ({saved_meta['bytes']/1e6:.1f} MB, sha={saved_meta['sha256'][:12]})", flush=True)

        # Sweep all 28 layers on dev_local ONLY (zero peek at eval_local for selection!)
        grid: dict[str, list[dict[str, Any]]] = {str(d): [] for d in DEPTHS}
        mse_mat: dict[int, list[float]] = {d: [] for d in DEPTHS}
        pca256_cal_cache: dict[int, tuple[np.ndarray, np.ndarray, float, np.ndarray]] = {}
        for li in all_ls:
            Hc_f = H_cal_bf[li].float().numpy().astype(np.float64)
            Hd_f = H_h2k_bf[li][:n_dev_pts].float().numpy().astype(np.float64)
            mu_c, V_c, rms_c, Z_cal = sz_mod.fit_pca_topk_fast(Hc_f, PCA_K)
            pca256_cal_cache[li] = (mu_c, V_c, rms_c, Z_cal)
            Xs_cal, _, _ = tcc_mod.center_and_unit_frob((Hc_f - mu_c) @ V_c)
            Xs_dev, _, _ = tcc_mod.center_and_unit_frob((Hd_f - mu_c) @ V_c)
            for d in DEPTHS:
                proc_c = sync_mod.fit_procrustes(Z_cal, T2_cal[d])
                A_c, b_c = sync_mod.compose_bridge_affine((mu_c, V_c, rms_c), proc_c, f2_mu[d], f2_std[d])
                yz_d, T_d = sah_mod.apply_saved_bridge_to_frame2_rms(Hd_f, A_c, b_c, f2_mu[d], f2_std[d])
                dmse = float(np.mean((yz_d - Tz_dev[d]) ** 2))
                mse_mat[d].append(dmse)
                P_d = (T_d - cons_mu[d]) @ cons_V[d]
                r2_d, c2_d, r_d = sah_mod.per_dir_r2_and_corr2(P2_dev[d], P_d)
                bd = sah_mod.summarize_bands(r2_d, c2_d, r_d)
                # 4-family TCC on dev_local (rotation fitted strictly on cal_local -> zero dev leakage!)
                tp4 = t_pre[d]["all_4_teachers"]
                Rs = tcc_mod.ortho_procrustes(Xs_cal.T @ tp4["C_cal"])
                qt = quick_tcc_point(tp4["teachers"], tp4["Y_dev_raw"], Xs_dev @ Rs, 4)
                grid[str(d)].append({
                    "layer": li,
                    "rel_depth_l_over_Lm1": round(li / float(n_l - 1), 4),
                    "dev_z_shape_mse": round(dmse, 5),
                    "dev_bridge_r2": {k: bd[k]["mean_r2"] for k in ("all_256", "1_5", "6_20", "21_64", "65_256")},
                    "dev_tcc_4fam_distance_geometry_only": qt,
                })
            del Hc_f, Hd_f

        unc_triple = tuple(int(np.argmin(mse_mat[d])) for d in DEPTHS)
        unc_sum = float(sum(mse_mat[d][unc_triple[i]] for i, d in enumerate(DEPTHS)))
        m_a, m_b, m_c, mon_sum = pick_best_monotone_triple(mse_mat)
        mon_triple = (m_a, m_b, m_c)
        leg_triple = (5, 15, 22)
        nom_triple = (8, 14, 19)
        leg_sum = float(sum(mse_mat[d][leg_triple[i]] for i, d in enumerate(DEPTHS)))
        nom_sum = float(sum(mse_mat[d][nom_triple[i]] for i, d in enumerate(DEPTHS)))
        rel_imp = (leg_sum - mon_sum) / leg_sum
        per_d_imp = {
            str(d): {
                "legacy_layer": leg_triple[i],
                "legacy_dev_mse": round(mse_mat[d][leg_triple[i]], 5),
                "dev_best_layer": mon_triple[i],
                "dev_best_mse": round(mse_mat[d][mon_triple[i]], 5),
                "abs_drop": round(mse_mat[d][leg_triple[i]] - mse_mat[d][mon_triple[i]], 5),
                "rel_drop_pct": round(100.0 * (mse_mat[d][leg_triple[i]] - mse_mat[d][mon_triple[i]]) / mse_mat[d][leg_triple[i]], 3),
            }
            for i, d in enumerate(DEPTHS)
        }
        reading_lm = "LEGACY_TRIPLE_OK" if rel_imp < 0.05 else "LAYER_MAP_OFF"
        print(
            f"  [SWEEP {mtag}] legacy[5,15,22]={leg_sum:.4f} | nominal[8,14,19]={nom_sum:.4f} | "
            f"dev_best_monotone{list(mon_triple)}={mon_sum:.4f} (unconstr={list(unc_triple)}:{unc_sum:.4f}) | "
            f"rel_drop={100*rel_imp:.2f}% -> [{reading_lm}]",
            flush=True,
        )
        for dp_s, pi in per_d_imp.items():
            print(f"    d{dp_s}: L{pi['legacy_layer']:02d}({pi['legacy_dev_mse']:.4f}) -> L{pi['dev_best_layer']:02d}({pi['dev_best_mse']:.4f}) [{pi['rel_drop_pct']:+.2f}%]", flush=True)

        # Evaluate legacy [5,15,22], nominal [8,14,19], and dev_best_monotone strictly on eval_local (1,000) + width-1024 Ridge!
        triples_eval = {"legacy_5_15_22": leg_triple, "nominal_8_14_19": nom_triple, "dev_best_monotone": mon_triple}
        eval_triples_out: dict[str, Any] = {}
        # Cache PCA-1024 basis per needed layer so we don't recompute
        needed_ls = sorted({li for tr in triples_eval.values() for li in tr})
        pca1024_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for li in needed_ls:
            if want_width_1024 or (d_mod == WIDTH_K and li in leg_triple):
                Hc_f = H_cal_bf[li].float().numpy().astype(np.float64)
                mu_w, V_w, _, _ = sz_mod.fit_pca_topk_fast(Hc_f, min(WIDTH_K, d_mod))
                pca1024_cache[li] = (mu_w, V_w)
                del Hc_f

        for tname, triple in triples_eval.items():
            by_d = {}
            for i, d in enumerate(DEPTHS):
                li = triple[i]
                mu_c, V_c, rms_c, Z_cal = pca256_cal_cache[li]
                proc_c = sync_mod.fit_procrustes(Z_cal, T2_cal[d])
                A_c, b_c = sync_mod.compose_bridge_affine((mu_c, V_c, rms_c), proc_c, f2_mu[d], f2_std[d])
                Hd_f = H_h2k_bf[li][:n_dev_pts].float().numpy().astype(np.float64)
                He_f = H_h2k_bf[li][n_dev_pts:].float().numpy().astype(np.float64)
                yz_e, T_e = sah_mod.apply_saved_bridge_to_frame2_rms(He_f, A_c, b_c, f2_mu[d], f2_std[d])
                ev_mse = float(np.mean((yz_e - Tz_ev[d]) ** 2))
                r2_e, c2_e, r_e = sah_mod.per_dir_r2_and_corr2(P2_ev[d], (T_e - cons_mu[d]) @ cons_V[d])
                rg_full = sz_mod.fit_eval_ridge_dual_grid(Hd_f, P2_dev[d], He_f, P2_ev[d])

                # Bootstrapped code TCC on eval_local (dev_local fit -> eval_local score; distance geometry only)
                mu_sd, V_sd, _, _ = sz_mod.fit_pca_topk_fast(Hd_f, PCA_K)
                Xs_d, _, _ = tcc_mod.center_and_unit_frob((Hd_f - mu_sd) @ V_sd)
                Xs_e, _, _ = tcc_mod.center_and_unit_frob((He_f - mu_sd) @ V_sd)
                tcc_e = {}
                for lbl, mt in [("all_4_teachers", 4), ("no_gemma_3_teachers", 3)]:
                    tpi = t_pre[d][lbl]
                    Rs = tcc_mod.ortho_procrustes(Xs_d.T @ tpi["C_dev"])
                    Ye = dict(tpi["Y_ev_raw"]); Ye[mtag] = Xs_e @ Rs
                    tcc_e[lbl] = sz_mod.enrich_tcc_ratios(
                        tcc_mod.eval_decomposition_and_bootstrap(tpi["teachers"], mtag, Ye, ev_offs, n_boot=N_BOOT, seed=SEED_BOOT + d * 10 + mt, verify_subset_identity=False),
                        mt,
                    )

                rec_d: dict[str, Any] = {
                    "layer": li,
                    "eval_z_shape_mse": round(ev_mse, 5),
                    "eval_bridge_bands": sah_mod.summarize_bands(r2_e, c2_e, r_e),
                    "eval_ridge_full_width": rg_full["extended_grid"],
                    "eval_tcc_distance_geometry_only": tcc_e,
                }
                if li in pca1024_cache:
                    mu_w, V_w = pca1024_cache[li]
                    rg_w = sz_mod.fit_eval_ridge_dual_grid((Hd_f - mu_w) @ V_w, P2_dev[d], (He_f - mu_w) @ V_w, P2_ev[d])
                    rec_d["eval_ridge_width_1024_cal_pcs"] = rg_w["extended_grid"]
                by_d[str(d)] = rec_d
                del Hd_f, He_f

            eval_triples_out[tname] = {
                "triple": list(triple),
                "eval_z_shape_mse_sum": round(sum(by_d[str(d)]["eval_z_shape_mse"] for d in DEPTHS), 5),
                "mean_3depth_eval_bridge_r2": {bn: round(float(np.mean([by_d[str(d)]["eval_bridge_bands"][bn]["mean_r2"] for d in DEPTHS])), 5) for bn, _, _ in BANDS},
                "mean_3depth_ridge_full_width": {bn: round(float(np.mean([by_d[str(d)]["eval_ridge_full_width"]["bands"][bn]["mean_r2"] for d in DEPTHS])), 5) for bn, _, _ in BANDS},
                "mean_3depth_ridge_width_1024": (
                    {bn: round(float(np.mean([by_d[str(d)]["eval_ridge_width_1024_cal_pcs"]["bands"][bn]["mean_r2"] for d in DEPTHS])), 5) for bn, _, _ in BANDS}
                    if all("eval_ridge_width_1024_cal_pcs" in by_d[str(d)] for d in DEPTHS) else None
                ),
                "by_depth": by_d,
            }

        del H_cal_bf, H_h2k_bf, pca256_cal_cache, pca1024_cache
        gc.collect()
        return {
            "n_layers": n_l,
            "d_model": d_mod,
            "peak_vram_gib": peak_gb,
            "gpu_extract_sec": ext_sec,
            "extractor_parity_max_abs_diff": par_err,
            "saved_all_layers_heldout2000_bf16": saved_meta,
            "dev_mse_sum_legacy_5_15_22": round(leg_sum, 5),
            "dev_mse_sum_nominal_8_14_19": round(nom_sum, 5),
            "dev_best_unconstrained_triple": list(unc_triple),
            "dev_mse_sum_unconstrained": round(unc_sum, 5),
            "dev_best_monotone_triple": list(mon_triple),
            "dev_mse_sum_monotone": round(mon_sum, 5),
            "rel_improvement_vs_legacy_pct": round(100.0 * rel_imp, 3),
            "per_depth_improvement_vs_legacy": per_d_imp,
            "reading": reading_lm,
            "full_28layer_dev_grid": grid,
            "eval_local_selected_triples": eval_triples_out,
            "elapsed_sec": round(time.time() - tm0, 2),
        }

    sw_06 = _run_full_layer_sweep("qwen3_06b_base", snap_06, args.bs_06b, want_width_1024=False)
    sw_17 = _run_full_layer_sweep("qwen3_17b_base", snap_17, args.bs_17b, want_width_1024=True)

    # =========================================================================
    # ITEM 3: Qwen3-8B-Base single forward pass -> top-1,024 cal_local PCs Ridge
    # =========================================================================
    print("\n==================== [ITEM 3 WIDTH-1024] Qwen3-8B-Base (6 layers) ====================", flush=True)
    t8 = time.time()
    q8_ls = [6, 11, 18, 19, 25, 29]
    torch.cuda.reset_peak_memory_stats()
    m8 = AutoModelForCausalLM.from_pretrained(str(snap_8b), dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    H8_cal_bf = extract_all_layers_bf16_cpu(m8, pack, cal_local, q8_ls, pad_id, batch_size=args.bs_8b)
    H8_h2k_bf = extract_all_layers_bf16_cpu(m8, pack, held2k_local, q8_ls, pad_id, batch_size=args.bs_8b)
    peak_8b = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)
    ext_8b = round(time.time() - t8, 2)
    print(f"  [GPU 8B] extracted 6L x 4,000 passages in {ext_8b}s (peak={peak_8b} GiB)", flush=True)
    del m8
    gc.collect()
    torch.cuda.empty_cache()

    q8_width_out: dict[str, Any] = {}
    for tname, triple in [("proportional_06b_6_19_29", (6, 19, 29)), ("nominal_11_18_25", (11, 18, 25))]:
        by_d = {}
        for i, d in enumerate(DEPTHS):
            li = triple[i]
            Hc = H8_cal_bf[li].float().numpy().astype(np.float64)
            Hd = H8_h2k_bf[li][:n_dev_pts].float().numpy().astype(np.float64)
            He = H8_h2k_bf[li][n_dev_pts:].float().numpy().astype(np.float64)
            mu_w, V_w, _, _ = sz_mod.fit_pca_topk_fast(Hc, WIDTH_K)
            # Variance share of top 1,024 out of 4,096 on cal_local
            Hc_c = Hc - mu_w
            tot_v = float(np.sum(Hc_c * Hc_c))
            proj_c = Hc_c @ V_w
            kept_v = float(np.sum(proj_c * proj_c))
            del Hc, Hc_c, proj_c
            rg_full = sz_mod.fit_eval_ridge_dual_grid(Hd, P2_dev[d], He, P2_ev[d])["extended_grid"]
            rg_1024 = sz_mod.fit_eval_ridge_dual_grid((Hd - mu_w) @ V_w, P2_dev[d], (He - mu_w) @ V_w, P2_ev[d])["extended_grid"]
            by_d[str(d)] = {
                "layer": li,
                "cal_top1024_var_share": round(kept_v / max(1e-30, tot_v), 5),
                "eval_ridge_full_width_4096": rg_full,
                "eval_ridge_width_1024_cal_pcs": rg_1024,
            }
            print(
                f"  [8B {tname:24s} d{d} L{li:02d}] var1024={kept_v/tot_v:.4f} | "
                f"tail(65-256): full4096={rg_full['bands']['65_256']['mean_r2']:.4f} (a={rg_full['best_alpha']:.0e}) "
                f"vs w1024={rg_1024['bands']['65_256']['mean_r2']:.4f} (a={rg_1024['best_alpha']:.0e})",
                flush=True,
            )
            del Hd, He
        q8_width_out[tname] = {
            "triple": list(triple),
            "mean_3depth_full_4096": {bn: round(float(np.mean([by_d[str(d)]["eval_ridge_full_width_4096"]["bands"][bn]["mean_r2"] for d in DEPTHS])), 5) for bn, _, _ in BANDS},
            "mean_3depth_width_1024": {bn: round(float(np.mean([by_d[str(d)]["eval_ridge_width_1024_cal_pcs"]["bands"][bn]["mean_r2"] for d in DEPTHS])), 5) for bn, _, _ in BANDS},
            "by_depth": by_d,
        }
    del H8_cal_bf, H8_h2k_bf
    gc.collect()

    # Width-matched 65-256 tail readings (both like-for-like AND nominal/best-on-dev kept strictly separate!)
    r06_leg_d = {d: sw_06["eval_local_selected_triples"]["legacy_5_15_22"]["by_depth"][str(d)]["eval_ridge_full_width"]["bands"]["65_256"]["mean_r2"] for d in DEPTHS}
    r06_leg_m = sw_06["eval_local_selected_triples"]["legacy_5_15_22"]["mean_3depth_ridge_full_width"]["65_256"]
    r06_nom_d = {d: sw_06["eval_local_selected_triples"]["nominal_8_14_19"]["by_depth"][str(d)]["eval_ridge_full_width"]["bands"]["65_256"]["mean_r2"] for d in DEPTHS}
    r06_nom_m = sw_06["eval_local_selected_triples"]["nominal_8_14_19"]["mean_3depth_ridge_full_width"]["65_256"]
    r06_dev_m = sw_06["eval_local_selected_triples"]["dev_best_monotone"]["mean_3depth_ridge_full_width"]["65_256"]

    # Check 0.6B rotation invariance
    r06_rot_m = sw_06["eval_local_selected_triples"]["legacy_5_15_22"]["mean_3depth_ridge_width_1024"]["65_256"]
    assert abs(r06_leg_m - r06_rot_m) < 2e-4, f"0.6B 1024-PC rotation drift: {r06_leg_m} vs {r06_rot_m}"

    r17_leg = sw_17["eval_local_selected_triples"]["legacy_5_15_22"]
    r17_nom = sw_17["eval_local_selected_triples"]["nominal_8_14_19"]
    r17_dev = sw_17["eval_local_selected_triples"]["dev_best_monotone"]

    width_readings = {
        "qwen06b_1024pc_rotation_invariance_check": {"full": r06_leg_m, "rot1024": r06_rot_m, "abs_diff": round(abs(r06_leg_m - r06_rot_m), 6)},
        "like_for_like_primary": {
            "17b_5_15_22_vs_06b_5_15_22": {
                "mean_3depth": decide_width_reading(r06_leg_m, r17_leg["mean_3depth_ridge_full_width"]["65_256"], r17_leg["mean_3depth_ridge_width_1024"]["65_256"]),
                "by_depth": {str(d): decide_width_reading(r06_leg_d[d], r17_leg["by_depth"][str(d)]["eval_ridge_full_width"]["bands"]["65_256"]["mean_r2"], r17_leg["by_depth"][str(d)]["eval_ridge_width_1024_cal_pcs"]["bands"]["65_256"]["mean_r2"]) for d in DEPTHS},
            },
            "8b_6_19_29_vs_06b_5_15_22": {
                "mean_3depth": decide_width_reading(r06_leg_m, q8_width_out["proportional_06b_6_19_29"]["mean_3depth_full_4096"]["65_256"], q8_width_out["proportional_06b_6_19_29"]["mean_3depth_width_1024"]["65_256"]),
                "by_depth": {str(d): decide_width_reading(r06_leg_d[d], q8_width_out["proportional_06b_6_19_29"]["by_depth"][str(d)]["eval_ridge_full_width_4096"]["bands"]["65_256"]["mean_r2"], q8_width_out["proportional_06b_6_19_29"]["by_depth"][str(d)]["eval_ridge_width_1024_cal_pcs"]["bands"]["65_256"]["mean_r2"]) for d in DEPTHS},
            },
        },
        "nominal_30_50_70_like_for_like_separate_column": {
            "17b_8_14_19_vs_06b_8_14_19": {
                "mean_3depth": decide_width_reading(r06_nom_m, r17_nom["mean_3depth_ridge_full_width"]["65_256"], r17_nom["mean_3depth_ridge_width_1024"]["65_256"]),
                "by_depth": {str(d): decide_width_reading(r06_nom_d[d], r17_nom["by_depth"][str(d)]["eval_ridge_full_width"]["bands"]["65_256"]["mean_r2"], r17_nom["by_depth"][str(d)]["eval_ridge_width_1024_cal_pcs"]["bands"]["65_256"]["mean_r2"]) for d in DEPTHS},
            },
            "8b_11_18_25_vs_06b_8_14_19": {
                "mean_3depth": decide_width_reading(r06_nom_m, q8_width_out["nominal_11_18_25"]["mean_3depth_full_4096"]["65_256"], q8_width_out["nominal_11_18_25"]["mean_3depth_width_1024"]["65_256"]),
                "by_depth": {str(d): decide_width_reading(r06_nom_d[d], q8_width_out["nominal_11_18_25"]["by_depth"][str(d)]["eval_ridge_full_width_4096"]["bands"]["65_256"]["mean_r2"], q8_width_out["nominal_11_18_25"]["by_depth"][str(d)]["eval_ridge_width_1024_cal_pcs"]["bands"]["65_256"]["mean_r2"]) for d in DEPTHS},
            },
        },
        "dev_best_17b_vs_dev_best_06b_separate_column": decide_width_reading(
            r06_dev_m, r17_dev["mean_3depth_ridge_full_width"]["65_256"], r17_dev["mean_3depth_ridge_width_1024"]["65_256"]
        ),
    }

    print("\n==================== ITEM 3 WIDTH-MATCHED HEADLINES (tail 65-256 Ridge R^2) ====================", flush=True)
    for k, v in width_readings["like_for_like_primary"].items():
        print(f"  LFL {k}: {v['mean_3depth']}", flush=True)
    for k, v in width_readings["nominal_30_50_70_like_for_like_separate_column"].items():
        print(f"  NOM {k}: {v['mean_3depth']}", flush=True)
    print(f"  DEV_BEST 1.7B vs 0.6B: {width_readings['dev_best_17b_vs_dev_best_06b_separate_column']}", flush=True)

    rep = {
        "status": "OK",
        "authority_ref": "AUTHOR'S NOTE 2026-12-06 ~10:00 PT, Items 2 (LAYER MAP SWEEP) & 3 (WIDTH-MATCHED READ)",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__)),
        "dtype": "bfloat16",
        "tf32_enabled": False,
        "tcc_note": "Distance geometry only; does not by itself show more teachers yield a better trained student.",
        "registered_prediction_item2": {
            "text": "LAYER_MAP_OFF at d30 for the 0.6B.",
            "qwen06b_reading": sw_06["reading"],
            "qwen06b_rel_improvement_pct": sw_06["rel_improvement_vs_legacy_pct"],
            "qwen06b_dev_best_monotone_triple": sw_06["dev_best_monotone_triple"],
            "qwen06b_d30_detail": sw_06["per_depth_improvement_vs_legacy"]["30"],
            "triggers_b_prime_dev_layers_arm_in_code_aware_shape": bool(sw_06["reading"] == "LAYER_MAP_OFF"),
            "qwen17b_dev_best_monotone_triple_for_item3c": sw_17["dev_best_monotone_triple"],
            "qwen17b_reading_vs_5_15_22": sw_17["reading"],
        },
        "item2_layer_map_sweep_qwen06b": sw_06,
        "item2_layer_map_sweep_qwen17b": sw_17,
        "item3_width_matched_qwen8b_raw": {"peak_vram_gib": peak_8b, "gpu_extract_sec": ext_8b, "triples": q8_width_out},
        "item3_width_matched_readings": width_readings,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2))
    print(f"\n[DONE] Wrote {out_p.name} ({out_p.stat().st_size/1024:.1f} KB, sha={sha256_file(out_p)[:12]}) in {rep['elapsed_sec']:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--hf-hub-dir", default="")
    ap.add_argument("--frames-pack", default="")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--scaleup-dir", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--bs-06b", type=int, default=16)
    ap.add_argument("--bs-17b", type=int, default=16)
    ap.add_argument("--bs-8b", type=int, default=4)
    args = ap.parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        for k in ("hf_hub_dir", "frames_pack", "cache_dir", "scaleup_dir", "out_json"):
            assert getattr(args, k), f"Missing --{k.replace('_','-')}"
        mode_run(args)


if __name__ == "__main__":
    main()
