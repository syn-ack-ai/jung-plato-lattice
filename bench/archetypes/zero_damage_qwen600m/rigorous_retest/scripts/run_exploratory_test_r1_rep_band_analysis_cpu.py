"""Exploratory Test R1-rep Band Analysis of the Structural Margin (CPU Post-Processing).

STATUS: EXPLORATORY_UNREGISTERED (Referee addition to Test R1-rep, Items 1-5; pre-run state dump & CPU script
committed BEFORE `--phase student-gpu` starts; secondary only; locked R1-rep primary endpoint unchanged).

Protocol:
  - Fixed bases (identical across every arm):
      * Student (`Qwen3-0.6B`, D=1,024): PCA of BASE model's read-position states on All-4 training passages
        at blocks `8, 14, 19, 23, 27` (`--phase extract-student-all4-pca` if not cached).
        Orthogonal bands spanning 100% of R^1024: `1-256`, `257-512`, `513-1024`.
      * Teachers (5 frontier families, `30/50/70/85%`): each teacher's `k = 1,024` training PCA fitted on
        `world_myth` (`exp264`) training passages (matching Spec 3 / Spec 5a).
        Bands: `1-256`, `257-512`, `513-1024`, plus orthogonal complement `1025-D` so the un-normalized
        inner-product margin `<q,a> - <q,d>` splits EXACTLY to full space (and within `1-1024`).
  - Per band, on centered states projected into that band:
      (1) Normalized cosine margin: `cos(q_b, a_b) - cos(q_b, d_b)`
      (2) Additive un-normalized inner-product margin: `ip_b = <q_b, a_b> - <q_b, d_b>` and exact additive
          share of the total (`mean(ip_b) / mean(ip_total)` + 10k paired item-bootstrap 95% CI).
  - Reported for `base`, each arm minus `base`, `pure_jpl - pure_shuf`, `pure_jpl - plain_ce_norm054`, and
    post hoc `only_G1_L2_8`, on BOTH `clean (n = 98)` AND `all (n = 254)` `far_vs_near` triples.
  - Secondary only. Pre-stated questions:
      (a) In teachers, what share of the structural margin lies outside top-256?
          Pre-stated reading: > 1/3 outside top-256 -> 256-dim target omits material relational signal,
          wider target goes on the HARD STOP agenda (no new training before review).
      (b) In the student, in which band does the `pure_jpl` gain sit?
      (c) At block 27, is there a band where the margin is positive?
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
EXP263_DIR = SCRIPT_DIR if (SCRIPT_DIR / "cache").exists() else SCRIPT_DIR.parent
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
for p in (str(SCRIPT_DIR), str(EXP263_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_exploratory_test_r_relational_structure_cuda as tr  # noqa: E402
import run_exploratory_test_r1_rep_arn_cuda_mlx as r1rep  # noqa: E402

MODEL_ID = "Qwen/Qwen3-0.6B"
BLOCKS = (8, 14, 19, 23, 27)
TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
DEPTHS_TEACHER = (30, 50, 70, 85)
BANDS_3 = (("1_256", 0, 256), ("257_512", 256, 512), ("513_1024", 512, 1024))
ARM_KEYS = list(r1rep.ARMS_STAGE1) + ["posthoc_only_G1_pure_jpl", "posthoc_only_G1_pure_shuf"]


def extract_student_all4_base_pca(all4_texts_jsonl: Path, out_pca_npz: Path, device: str = "cpu", batch_size: int = 8):
    """Fit full 1,024-dim orthogonal PCA basis on BASE `Qwen3-0.6B` read-position states over All-4 training passages."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    assert all4_texts_jsonl.exists(), f"Missing All-4 training texts: {all4_texts_jsonl}"
    rows = [json.loads(l) for l in open(all4_texts_jsonl, encoding="utf-8") if l.strip()]
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    dev = torch.device(device)
    print(f"[BAND:PCA] Loading base {MODEL_ID} FP32 on {dev} for {len(rows)} All-4 passages...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    # Read positions: exact clause-end points (`pts`) if provided in JSONL, otherwise clause-end fallback or last token
    seqs, pt_lists = [], []
    for r in rows:
        ids = tok.encode(r["text"], add_special_tokens=False)[:512]
        if len(ids) < 2:
            continue
        if "pts" in r and r["pts"]:
            pts = [int(p) for p in r["pts"] if 0 <= int(p) < len(ids)]
        else:
            # Split by sentence/clause punctuation tokens matching Stage 1 read positions
            pts = [
                ti
                for ti in range(len(ids))
                if any(ch in ".!?;:\n" for ch in tok.decode([int(ids[ti])], clean_up_tokenization_spaces=False))
            ]
            if not pts:
                pts = [len(ids) - 1]
            elif len(pts) > 12:
                idxs = np.linspace(0, len(pts) - 1, 12, dtype=int)
                pts = [pts[int(j)] for j in idxs]
        seqs.append(ids)
        pt_lists.append(pts)

    captured = {b: [] for b in BLOCKS}
    hooks = []
    for b in BLOCKS:
        def _mk(bi):
            def _hk(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[bi].append(h.detach())
            return _hk
        hooks.append(model.model.layers[b].register_forward_hook(_mk(b)))

    D = 1024
    sums = {b: np.zeros(D, dtype=np.float64) for b in BLOCKS}
    xxt = {b: np.zeros((D, D), dtype=np.float64) for b in BLOCKS}
    n_pts_total = 0

    try:
        with torch.no_grad():
            for st in range(0, len(seqs), batch_size):
                ed = min(len(seqs), st + batch_size)
                b_s = seqs[st:ed]
                b_p = pt_lists[st:ed]
                mx = max(len(s) for s in b_s)
                inp = torch.full((len(b_s), mx), pad_id, dtype=torch.long, device=dev)
                am = torch.zeros((len(b_s), mx), dtype=torch.long, device=dev)
                for bi, s in enumerate(b_s):
                    inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                    am[bi, : len(s)] = 1
                for b in BLOCKS:
                    captured[b].clear()
                _ = model(input_ids=inp, attention_mask=am, use_cache=False)
                for b in BLOCKS:
                    hb = captured[b][-1]
                    pts_cat = []
                    for bi, pts in enumerate(b_p):
                        pts_cat.append(hb[bi, pts, :].float().cpu().numpy().astype(np.float64))
                    X = np.concatenate(pts_cat, axis=0)
                    sums[b] += X.sum(axis=0)
                    xxt[b] += X.T @ X
                    if b == BLOCKS[0]:
                        n_pts_total += len(X)
                if (ed % 500) < batch_size or ed == len(seqs):
                    print(f"  [BAND:PCA] {ed}/{len(seqs)} passages, {n_pts_total} read pts ({time.time()-t0:.1f}s)", flush=True)
    finally:
        for hk in hooks:
            hk.remove()

    pack = {"n_passages": np.array([len(seqs)]), "n_read_pts": np.array([n_pts_total])}
    for b in BLOCKS:
        mu = sums[b] / float(n_pts_total)
        cov = (xxt[b] / float(n_pts_total)) - np.outer(mu, mu)
        cov = 0.5 * (cov + cov.T)
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(vals)[::-1]
        vals = np.maximum(0.0, vals[order])
        V = vecs[:, order]
        pack[f"mu_L{b}"] = mu.astype(np.float64)
        pack[f"V_L{b}"] = V.astype(np.float64)
        pack[f"evals_L{b}"] = vals.astype(np.float64)
        v256 = float(vals[:256].sum() / max(1e-12, vals.sum()))
        v512 = float(vals[:512].sum() / max(1e-12, vals.sum()))
        print(f"  [BAND:PCA L{b:2d}] var_256={v256:.4f} var_512={v512:.4f}", flush=True)

    out_pca_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_pca_npz.with_suffix(".tmp.npz")
    np.savez(tmp_p, **pack)
    tmp_p.replace(out_pca_npz)
    print(f"[BAND:PCA DONE] Saved -> {out_pca_npz} in {time.time()-t0:.1f}s", flush=True)


def _band_margins_from_triples(triples_3d: np.ndarray, V_1024: np.ndarray, include_rest: bool = False):
    """Given `(N, 3, D)` raw triple states `[query, analogy, distractor]` and orthonormal `V_1024 (D, 1024)`:
    center across all `3*N` vectors, project into orthogonal bands, and return exact normalized cosine margins
    AND additive un-normalized inner-product margins `<q_b, a_b> - <q_b, d_b>`."""
    N, _, D = triples_3d.shape
    H = triples_3d.astype(np.float64).reshape(3 * N, D)
    Hc = H - H.mean(axis=0, keepdims=True)
    Hc3 = Hc.reshape(N, 3, D)
    q_full, a_full, d_full = Hc3[:, 0, :], Hc3[:, 1, :], Hc3[:, 2, :]
    ip_total_full = np.sum(q_full * (a_full - d_full), axis=1)
    q_n = q_full / np.maximum(1e-12, np.linalg.norm(q_full, axis=1, keepdims=True))
    a_n = a_full / np.maximum(1e-12, np.linalg.norm(a_full, axis=1, keepdims=True))
    d_n = d_full / np.maximum(1e-12, np.linalg.norm(d_full, axis=1, keepdims=True))
    cos_full = np.sum(q_n * (a_n - d_n), axis=1)

    Z = Hc @ V_1024  # (3*N, 1024)
    Z3 = Z.reshape(N, 3, 1024)
    bands_cos = {}
    bands_ip = {}
    ip_sum_1024 = np.zeros(N, dtype=np.float64)
    for bname, lo, hi in BANDS_3:
        qb, ab, db = Z3[:, 0, lo:hi], Z3[:, 1, lo:hi], Z3[:, 2, lo:hi]
        ip_b = np.sum(qb * (ab - db), axis=1)
        bands_ip[bname] = ip_b
        ip_sum_1024 += ip_b
        qn = qb / np.maximum(1e-12, np.linalg.norm(qb, axis=1, keepdims=True))
        an = ab / np.maximum(1e-12, np.linalg.norm(ab, axis=1, keepdims=True))
        dn = db / np.maximum(1e-12, np.linalg.norm(db, axis=1, keepdims=True))
        bands_cos[bname] = np.sum(qn * (an - dn), axis=1)

    if include_rest and D > 1024:
        H_rec = Z @ V_1024.T
        R3 = (Hc - H_rec).reshape(N, 3, D)
        qr, ar, dr = R3[:, 0, :], R3[:, 1, :], R3[:, 2, :]
        ip_r = np.sum(qr * (ar - dr), axis=1)
        bands_ip["1025_D"] = ip_r
        qn = qr / np.maximum(1e-12, np.linalg.norm(qr, axis=1, keepdims=True))
        an = ar / np.maximum(1e-12, np.linalg.norm(ar, axis=1, keepdims=True))
        dn = dr / np.maximum(1e-12, np.linalg.norm(dr, axis=1, keepdims=True))
        bands_cos["1025_D"] = np.sum(qn * (an - dn), axis=1)
        assert float(np.max(np.abs((ip_sum_1024 + ip_r) - ip_total_full))) < 1e-6, "Exact orthogonal IP split failed!"
    else:
        assert float(np.max(np.abs(ip_sum_1024 - ip_total_full))) < 1e-6, "Exact 1024-dim orthogonal IP split failed!"

    return {
        "cos_full": cos_full,
        "ip_total_full": ip_total_full,
        "ip_total_1024": ip_sum_1024,
        "bands_cos": bands_cos,
        "bands_ip": bands_ip,
    }


def _boot_ratio_share(num_vec: np.ndarray, den_vec: np.ndarray, n_boot: int = 10000, seed: int = 44000) -> dict:
    """Point estimate + 10k item-bootstrap 95% CI for additive share `sum(num) / sum(den)`."""
    n = len(num_vec)
    num = np.asarray(num_vec, dtype=np.float64)
    den = np.asarray(den_vec, dtype=np.float64)
    den_m = float(den.mean())
    num_m = float(num.mean())
    share = (num_m / den_m) if abs(den_m) > 1e-12 else None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_num = num[idx].sum(axis=1)
    b_den = den[idx].sum(axis=1)
    valid = np.abs(b_den) > 1e-12
    if share is not None and valid.any():
        ratios = b_num[valid] / b_den[valid]
        lo, hi = np.percentile(ratios, [2.5, 97.5])
        ci = [round(float(lo), 5), round(float(hi), 5)]
    else:
        ci = [None, None]
    return {
        "mean_band_ip": round(num_m, 6),
        "mean_total_ip": round(den_m, 6),
        "additive_share": round(share, 5) if share is not None else None,
        "share_ci95": ci,
    }


def _summarize_student_band(base_b: np.ndarray, arm_b: dict, base_tot: np.ndarray, arm_tot: dict, seed_base: int, is_ip: bool = False):
    out = r1rep._summarize_arm_contrasts(base_b, arm_b, seed_base=seed_base)
    if is_ip:
        shares = {
            "base": _boot_ratio_share(base_b, base_tot, seed=seed_base + 500),
            "by_arm": {
                ak: _boot_ratio_share(arm_b[ak].mean(axis=0), arm_tot[ak].mean(axis=0), seed=seed_base + 510 + ai)
                for ai, ak in enumerate(ARM_KEYS)
            },
            "pure_jpl_minus_base": _boot_ratio_share(
                arm_b["pure_jpl_all4_mega_4d"].mean(axis=0) - base_b,
                arm_tot["pure_jpl_all4_mega_4d"].mean(axis=0) - base_tot,
                seed=seed_base + 550,
            ),
            "pure_jpl_minus_shuf": _boot_ratio_share(
                arm_b["pure_jpl_all4_mega_4d"].mean(axis=0) - arm_b["pure_shuf_all4_mega_4d"].mean(axis=0),
                arm_tot["pure_jpl_all4_mega_4d"].mean(axis=0) - arm_tot["pure_shuf_all4_mega_4d"].mean(axis=0),
                seed=seed_base + 551,
            ),
            "pure_jpl_minus_plain_ce_norm054": _boot_ratio_share(
                arm_b["pure_jpl_all4_mega_4d"].mean(axis=0) - arm_b["plain_ce_all4_norm054_matched"].mean(axis=0),
                arm_tot["pure_jpl_all4_mega_4d"].mean(axis=0) - arm_tot["plain_ce_all4_norm054_matched"].mean(axis=0),
                seed=seed_base + 552,
            ),
        }
        out["additive_share_of_total_ip"] = shares
    return out


def analyze_bands_cpu(student_states_npz: Path, student_pca_npz: Path, teacher_raw_npz: Path, out_json: Path):
    t0 = time.time()
    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "secondary_only": True,
        "test": "TEST_R1_REP_ARN_BAND_ANALYSIS",
        "pre_stated_questions": {
            "a": "In teachers, what share of the structural margin lies outside top-256? (>1/3 -> 256-dim target omits material relational signal -> wider target on HARD STOP agenda)",
            "b": "In the student, in which band (1-256, 257-512, 513-1024) does the pure_jpl gain sit?",
            "c": "At block 27, is there a band where the margin is positive?",
        },
        "student": None,
        "teachers": None,
    }

    # 1. Student band analysis
    if student_states_npz is not None and student_states_npz.exists() and student_pca_npz is not None and student_pca_npz.exists():
        st = np.load(student_states_npz, allow_pickle=True)
        pca = np.load(student_pca_npz)
        clean_mask = st["clean_mask"].astype(bool)
        all_mask = np.ones(len(clean_mask), dtype=bool)
        stu_out = {"n_clean": int(clean_mask.sum()), "n_all": int(len(clean_mask)), "by_stratum": {}}
        for s_idx, (sname, smask) in enumerate((("clean_98", clean_mask), ("all_254", all_mask))):
            by_blk = {}
            for bi, b in enumerate(BLOCKS):
                V = pca[f"V_L{b}"].astype(np.float64)
                base_r = _band_margins_from_triples(st[f"base_L{b}"][smask], V, include_rest=False)
                arm_cos_full = {}
                arm_ip_tot = {}
                arm_b_cos = {bn: {} for bn, _, _ in BANDS_3}
                arm_b_ip = {bn: {} for bn, _, _ in BANDS_3}
                for ak in ARM_KEYS:
                    arr5 = st[f"{ak}_L{b}"]  # (5, 254, 3, 1024)
                    cf5, it5 = [], []
                    bc5 = {bn: [] for bn, _, _ in BANDS_3}
                    bi5 = {bn: [] for bn, _, _ in BANDS_3}
                    for si in range(arr5.shape[0]):
                        rr = _band_margins_from_triples(arr5[si][smask], V, include_rest=False)
                        cf5.append(rr["cos_full"])
                        it5.append(rr["ip_total_full"])
                        for bn, _, _ in BANDS_3:
                            bc5[bn].append(rr["bands_cos"][bn])
                            bi5[bn].append(rr["bands_ip"][bn])
                    arm_cos_full[ak] = np.stack(cf5, axis=0)
                    arm_ip_tot[ak] = np.stack(it5, axis=0)
                    for bn, _, _ in BANDS_3:
                        arm_b_cos[bn][ak] = np.stack(bc5[bn], axis=0)
                        arm_b_ip[bn][ak] = np.stack(bi5[bn], axis=0)

                sb = 500000 + s_idx * 50000 + bi * 5000
                blk_node = {
                    "full_cos_margin": r1rep._summarize_arm_contrasts(base_r["cos_full"], arm_cos_full, seed_base=sb),
                    "full_ip_margin": r1rep._summarize_arm_contrasts(base_r["ip_total_full"], arm_ip_tot, seed_base=sb + 300),
                    "by_band": {},
                }
                for b_i, (bn, _, _) in enumerate(BANDS_3):
                    blk_node["by_band"][bn] = {
                        "cos_margin": _summarize_student_band(
                            base_r["bands_cos"][bn], arm_b_cos[bn], base_r["ip_total_full"], arm_ip_tot,
                            seed_base=sb + 1000 + b_i * 800, is_ip=False,
                        ),
                        "ip_margin": _summarize_student_band(
                            base_r["bands_ip"][bn], arm_b_ip[bn], base_r["ip_total_full"], arm_ip_tot,
                            seed_base=sb + 1400 + b_i * 800, is_ip=True,
                        ),
                    }
                by_blk[f"L{b}"] = blk_node
            stu_out["by_stratum"][sname] = by_blk
        report["student"] = stu_out
        print(f"[BAND:STUDENT DONE] analyzed {len(BLOCKS)} blocks x 2 strata", flush=True)

    # 2. Teacher band analysis (each teacher's k=1,024 training PCA on exp264 world_myth)
    if teacher_raw_npz is not None and teacher_raw_npz.exists():
        traw = np.load(teacher_raw_npz, allow_pickle=True)
        clean_mask = traw["clean_mask"].astype(bool)
        all_mask = np.ones(len(clean_mask), dtype=bool)
        wm_raw = {tn: np.load(E264_DIR / "cache" / f"raw_world_myth_{tn}.npz") for tn in TEACHERS_5}
        t_out = {"n_clean": int(clean_mask.sum()), "n_all": int(len(clean_mask)), "by_depth": {}, "outside_top256_gt_one_third_any": False}
        for d in DEPTHS_TEACHER:
            dep_node = {}
            for ti, tn in enumerate(TEACHERS_5):
                Xtr = wm_raw[tn][f"tr_pts_{d}"].astype(np.float64)
                mu = Xtr.mean(axis=0, keepdims=True)
                Xc = Xtr - mu
                cov = (Xc.T @ Xc) / float(len(Xc))
                vals, vecs = np.linalg.eigh(cov)
                V1024 = vecs[:, np.argsort(vals)[::-1][:1024]]
                tn_node = {}
                for s_idx, (sname, smask) in enumerate((("clean_98", clean_mask), ("all_254", all_mask))):
                    rr = _band_margins_from_triples(traw[f"{tn}_d{d}"][smask], V1024, include_rest=True)
                    outside_full = rr["ip_total_full"] - rr["bands_ip"]["1_256"]
                    outside_1024 = rr["bands_ip"]["257_512"] + rr["bands_ip"]["513_1024"]
                    sh_out_full = _boot_ratio_share(outside_full, rr["ip_total_full"], seed=700000 + d * 100 + ti * 10 + s_idx)
                    sh_out_1024 = _boot_ratio_share(outside_1024, rr["ip_total_1024"], seed=710000 + d * 100 + ti * 10 + s_idx)
                    if sh_out_full["additive_share"] is not None and sh_out_full["additive_share"] > (1.0 / 3.0) and rr["ip_total_full"].mean() > 0:
                        t_out["outside_top256_gt_one_third_any"] = True
                    by_b = {}
                    for bn in ("1_256", "257_512", "513_1024", "1025_D"):
                        if bn in rr["bands_cos"]:
                            by_b[bn] = {
                                "cos_margin": tr.paired_item_boot_ci(rr["bands_cos"][bn], None, seed=720000 + d * 100 + ti * 10 + s_idx),
                                "ip_share_of_full": _boot_ratio_share(rr["bands_ip"][bn], rr["ip_total_full"], seed=730000 + d * 100 + ti * 10 + s_idx),
                                "ip_share_of_1024": _boot_ratio_share(rr["bands_ip"][bn], rr["ip_total_1024"], seed=740000 + d * 100 + ti * 10 + s_idx) if bn != "1025_D" else None,
                            }
                    tn_node[sname] = {
                        "full_cos_margin": tr.paired_item_boot_ci(rr["cos_full"], None, seed=750000 + d * 100 + ti * 10 + s_idx),
                        "outside_top256_share_of_full": sh_out_full,
                        "outside_top256_share_of_1024": sh_out_1024,
                        "by_band": by_b,
                    }
                dep_node[tn] = tn_node
            t_out["by_depth"][f"depth_{d}"] = dep_node
            gc.collect()
        report["teachers"] = t_out
        print(f"[BAND:TEACHERS DONE] outside_top256_gt_one_third_any={t_out['outside_top256_gt_one_third_any']}", flush=True)

    report["elapsed_sec"] = round(time.time() - t0, 1)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(report, indent=2)
    if len(txt.encode("utf-8")) > 1_800_000:
        txt = json.dumps(report, separators=(",", ":"))
    out_json.write_text(txt)
    print(f"[BAND ANALYSIS DONE] Saved -> {out_json} in {report['elapsed_sec']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("extract-student-all4-pca", "analyze"), required=True)
    ap.add_argument("--all4-texts-jsonl", type=Path, default=EXP263_DIR / "cache" / "all4_train_texts.jsonl")
    ap.add_argument("--student-pca-npz", type=Path, default=SYS_ROOT / "exp266_formal_logic" / "cache_test_s_d22" / "all4_base_student_pca_blocks_8_14_19_23_27.npz")
    ap.add_argument("--student-states-npz", type=Path, default=EXP263_DIR / "cache" / "test_r1_rep_fvn_last_token_states.npz")
    ap.add_argument("--teacher-raw-npz", type=Path, default=E264_DIR / "cache" / "test_r1_rep_fvn_teachers_raw_states.npz")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_test_r1_rep_arn_band_analysis_report.json")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    if args.phase == "extract-student-all4-pca":
        extract_student_all4_base_pca(args.all4_texts_jsonl, args.student_pca_npz, device=args.device, batch_size=args.batch_size)
    else:
        analyze_bands_cpu(args.student_states_npz, args.student_pca_npz, args.teacher_raw_npz, args.out_json)


if __name__ == "__main__":
    main()
