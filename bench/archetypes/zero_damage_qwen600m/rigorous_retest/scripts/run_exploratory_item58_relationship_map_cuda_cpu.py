r"""Exploratory Item 58 — Relationship-Map (RSA) Comparison on Full-Width Read-Point States (CUDA Extract + CPU Analysis).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Item 58a–58d; dated pre-run amendment committed BEFORE execution).

Protocol (Referee Note Item 58a–58d):
  - (58a) Per model, at depths 30 / 50 / 70 / 85% (student blocks 8 / 14 / 19 / 23):
          similarity matrix S_m = cosine between every pair of read-point states on World Myth eval 380
          (2,750 read points) and Formal Logic eval 295 (1,983 read points), FULL WIDTH (no PCA cut:
          5376 / 5120 / 2304 / 4096 / 4096 / 3072 / 4096 for the 7 cached models; 1024 for all 21 student
          models), type-mean removed (grouped by stripped final surface character of each clause segment
          for types with count >= 2; global mean for singletons), token 0 strictly excluded (asserted
          min_pt >= 1). On World Myth, `inkling2_mini` uses Spec 7d structural rule loop-exit visits
          `v17 / v29 / v41 / v47` (linear visits noted on Formal Logic since Spec 7d has no FL extraction).
  - (58b) Agreement between two models = Spearman correlation of off-diagonal entries of S_A and S_B,
          reported SEPARATELY for:
            (i)  `within_passage`: pairs (a < b) inside the same passage;
            (ii) `across_passage`: pairs (a < b) across different passages.
  - (58c) Models: five teachers (`gemma4_31b`, `qwen38_27b`, `inkling2_mini`, `llama31_8b`, `mistral7b`),
          two held-out (`phi4_mini`, `olmo3_7b`), `base` student, and Stage 1 arms (`pure_jpl`, `pure_shuf`,
          `plain_ce_norm054`, `plain_ce_wt2`, seeds `101..105`).
  - (58d) Pre-stated question: is `pure_jpl`'s agreement with the 5-teacher-average relationship map
          `S_teacher_avg = mean_{t in 5 teachers} S_t` above `pure_shuf`'s AND above `plain_ce`'s
          (`plain_ce_norm054` and `plain_ce_wt2`, paired passage bootstrap, plus 5-seed t-CI) at blocks
          `8 / 14 / 19 / 23`?
          Surface control: repeat EVERY correlation and paired bootstrap as a partial Spearman correlation
          with the clause-text TF-IDF cosine similarity matrix `T` removed.
"""
import argparse
from collections import Counter
import gc
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import zlib

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(SCRIPT_DIR.parents[4].parent)))
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
E266_DIR = SYS_ROOT / "exp266_formal_logic"
SPEC7D_CACHE_DIR = SYS_ROOT / "exp_spec7d_inkling48_cache"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

ALL_7 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b")
TEACHERS_5 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b")
HELDOUT_2 = ("phi4_mini", "olmo3_7b")
DEPTHS = (30, 50, 70, 85)
DEPTH_TO_BLOCK = {30: 8, 50: 14, 70: 19, 85: 23}
INK_RULE_VISITS = {30: 17, 50: 29, 70: 41, 85: 47}
INK_LIN_VISITS = {30: 14, 50: 24, 70: 33, 85: 40}
SEEDS = (101, 102, 103, 104, 105)
STUDENT_ARMS = {
    "pure_jpl": "pure_jpl_all4_mega_4d",
    "pure_shuf": "pure_shuf_all4_mega_4d",
    "plain_ce_norm054": "plain_ce_all4_norm054_matched",
    "plain_ce_wt2": "plain_ce_all4_wt2_matched",
}
MODEL_ID_STUDENT = "Qwen/Qwen3-0.6B"
T_CRIT_DF4 = 2.7764451051977987
WORD_RE = re.compile(r"[a-z0-9]+")


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _five_seed_t_ci(vals: list) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    m = float(a.mean())
    sd = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    se = sd / math.sqrt(max(1, len(a)))
    lo = m - T_CRIT_DF4 * se
    hi = m + T_CRIT_DF4 * se
    return {
        "mean": round(m, 5),
        "sd": round(sd, 5),
        "t_ci95": [round(lo, 5), round(hi, 5)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "sig_gt_0": bool(lo > 0.0),
    }


def _phase_student_gpu(args):
    """Extract exact FP32 full-width (1024-d) read-point states at blocks 8/14/19/23 on WM 380 & FL 295
    for base + all 4 Stage 1 arms x 5 seeds (21 models total) under verify_lora_toggle_guard."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import run_phase_a_isolation_stage1_cuda as s1  # noqa: E402

    assert args.donors_npz.exists(), f"Missing frozen donor bundle: {args.donors_npz}"
    dt = np.load(args.donors_npz, allow_pickle=True)

    datasets = {}
    for ds_key, pfx in (("world_myth_eval_380", "wm"), ("formal_logic_eval_295", "lg")):
        ids_f, ids_o = dt[f"{pfx}_ev_ids_flat"], dt[f"{pfx}_ev_ids_off"]
        pts_f, pts_o = dt[f"{pfx}_ev_pts_flat"], dt[f"{pfx}_ev_pts_off"]
        assert int(pts_f.min()) >= 1, f"Token 0 found in {ds_key}: min_pt={int(pts_f.min())}"
        n_pass = len(ids_o) - 1
        seqs = [ids_f[int(ids_o[i]) : int(ids_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(n_pass)]
        pts_l = [np.clip(pts_f[int(pts_o[i]) : int(pts_o[i + 1])].astype(np.int64), 1, len(seqs[i]) - 1).tolist() for i in range(n_pass)]
        datasets[ds_key] = {"pfx": pfx, "seqs": seqs, "pts_l": pts_l, "n_pts": int(len(pts_f))}
        print(f"[ITEM58:GPU] Prepared {ds_key}: n_pass={n_pass}, n_pts={len(pts_f)}, min_pt={int(pts_f.min())}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[ITEM58:GPU] Device={dev} ({gpu_name}) | Loading {MODEL_ID_STUDENT} in exact FP32...", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID_STUDENT)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID_STUDENT, dtype=torch.float32).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    guard_seqs = [datasets["world_myth_eval_380"]["seqs"][i][:128] for i in range(4)]
    guard_tuple = s1.capture_unwrapped_guard_logits(model, guard_seqs, pad_id, dev)

    def _extract_ds(ds_info: dict):
        seqs, pts_l = ds_info["seqs"], ds_info["pts_l"]
        out_by_dep = {d: [] for d in DEPTHS}
        bs = args.batch_size
        with torch.no_grad():
            for st in range(0, len(seqs), bs):
                b_s = seqs[st : st + bs]
                b_p = pts_l[st : st + bs]
                B = len(b_s)
                mx_l = max(len(x) for x in b_s)
                inp = torch.full((B, mx_l), pad_id, dtype=torch.long, device=dev)
                am = torch.zeros((B, mx_l), dtype=torch.long, device=dev)
                for bi, s in enumerate(b_s):
                    inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                    am[bi, : len(s)] = 1
                out = model.model(input_ids=inp, attention_mask=am, output_hidden_states=True)
                for d in DEPTHS:
                    hs = out.hidden_states[DEPTH_TO_BLOCK[d] + 1].cpu().numpy()
                    for bi, p_idxs in enumerate(b_p):
                        arr = hs[bi, p_idxs, :]
                        assert np.all(np.isfinite(arr))
                        out_by_dep[d].append(arr.astype(np.float16))
        return {d: np.concatenate(out_by_dep[d], axis=0) for d in DEPTHS}

    save_pack = {}
    meta_tags = {}
    t_all = time.time()

    # 1. Base student (unwrapped)
    t0 = time.time()
    for ds_key, dinfo in datasets.items():
        ext = _extract_ds(dinfo)
        for d in DEPTHS:
            assert ext[d].shape == (dinfo["n_pts"], 1024)
            save_pack[f"{dinfo['pfx']}__base__d{d}"] = ext[d]
    meta_tags["base"] = {"toggle_guard_max_abs_diff": 0.0, "elapsed_sec": round(time.time() - t0, 2)}
    print(f"  [ITEM58:GPU] {'base':22s} done ({meta_tags['base']['elapsed_sec']}s)", flush=True)

    # 2. All 4 Stage 1 arms x 5 seeds via Stage 1 LoRA wrappers + verify_lora_toggle_guard
    wrappers = s1.attach_lora_wrappers(model, rank=16)
    try:
        for short, full in STUDENT_ARMS.items():
            for sd in SEEDS:
                tg = f"{short}_s{sd}"
                apath = args.adapters_dir / f"{full}_s{sd}.pt"
                assert apath.exists(), f"Missing adapter: {apath}"
                t0 = time.time()
                st_dict = torch.load(apath, map_location="cpu", weights_only=True)
                b_scales = s1.load_adapter_into_wrappers(wrappers, st_dict, dev)
                tgres = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"ITEM58:{tg}")
                tdiff = float(tgres["all_off_max_abs_diff_vs_unwrapped_fp32"])
                for wtag, _li, _, _, w in wrappers:
                    w.scale = float(b_scales[wtag])
                    w.enabled = True
                for ds_key, dinfo in datasets.items():
                    ext = _extract_ds(dinfo)
                    for d in DEPTHS:
                        assert ext[d].shape == (dinfo["n_pts"], 1024)
                        save_pack[f"{dinfo['pfx']}__{tg}__d{d}"] = ext[d]
                meta_tags[tg] = {"toggle_guard_max_abs_diff": float(f"{tdiff:.3e}"), "elapsed_sec": round(time.time() - t0, 2)}
                print(f"  [ITEM58:GPU] {tg:22s} done (toggle_diff={tdiff:.2e}, {meta_tags[tg]['elapsed_sec']}s)", flush=True)
    finally:
        s1.detach_lora_wrappers(wrappers)

    save_pack["meta_json"] = np.array(json.dumps({
        "gpu_name": gpu_name,
        "dtype": "float32",
        "hidden_width": 1024,
        "depth_to_block": DEPTH_TO_BLOCK,
        "tags": meta_tags,
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }))
    args.out_student_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_student_npz, **save_pack)
    print(f"[ITEM58:GPU SAVED] -> {args.out_student_npz} ({args.out_student_npz.stat().st_size / 1e6:.1f} MB) in {time.time()-t_all:.1f}s", flush=True)


def _build_clause_tfidf_sim(clauses: list) -> np.ndarray:
    """Own-corpus word TF-IDF cosine similarity matrix (N, N) for clause texts (Item 58d surface control)."""
    toks = [WORD_RE.findall(c.lower()) for c in clauses]
    n_docs = len(toks)
    df = Counter()
    for ws in toks:
        for w in set(ws):
            df[w] += 1
    vocab = {w: i for i, w in enumerate(sorted(df.keys()))}
    idf = np.array([math.log((1.0 + n_docs) / (1.0 + df[w])) + 1.0 for w in sorted(df.keys())], dtype=np.float32)
    V = np.zeros((n_docs, len(vocab)), dtype=np.float32)
    for i, ws in enumerate(toks):
        tf = Counter(ws)
        for w, c in tf.items():
            V[i, vocab[w]] = (1.0 + math.log(c)) * idf[vocab[w]]
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    V = V / np.maximum(1e-12, norms)
    return (V @ V.T).astype(np.float32)


def _type_mean_removed_cosine(X_raw: np.ndarray, type_keys: list) -> np.ndarray:
    """Item 58a: Full-width read-point states, per-type mean removed (count >= 2; global mean for singletons),
    L2-normalised, cosine similarity matrix (N, N)."""
    X = np.asarray(X_raw, dtype=np.float64).copy()
    assert np.all(np.isfinite(X)), "Non-finite state entry"
    counts = Counter(type_keys)
    g_mean = X.mean(axis=0, keepdims=True)
    by_type = {}
    for i, tk in enumerate(type_keys):
        by_type.setdefault(tk, []).append(i)
    for tk, idxs in by_type.items():
        if counts[tk] >= 2:
            mu = X[idxs].mean(axis=0, keepdims=True)
            X[idxs] -= mu
        else:
            X[idxs] -= g_mean
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.maximum(1e-12, norms)
    S = (X @ X.T).astype(np.float32)
    np.clip(S, -1.0, 1.0, out=S)
    return S


def _corr_and_partial_from_sums(sn, su, sv, sz, suu, svv, szz, suv, suz, svz):
    """Vectorised exact Pearson r(u, v) and partial r(u, v | z) from weighted sums."""
    sn = np.maximum(1.0, sn)
    mu, mv, mz = su / sn, sv / sn, sz / sn
    vu = np.maximum(1e-12, suu / sn - mu * mu)
    vv = np.maximum(1e-12, svv / sn - mv * mv)
    vz = np.maximum(1e-12, szz / sn - mz * mz)
    ruv = np.clip((suv / sn - mu * mv) / np.sqrt(vu * vv), -1.0, 1.0)
    ruz = np.clip((suz / sn - mu * mz) / np.sqrt(vu * vz), -1.0, 1.0)
    rvz = np.clip((svz / sn - mv * mz) / np.sqrt(vv * vz), -1.0, 1.0)
    denom = np.sqrt(np.maximum(1e-12, (1.0 - ruz * ruz) * (1.0 - rvz * rvz)))
    rp = np.clip((ruv - ruz * rvz) / denom, -1.0, 1.0)
    return ruv, rp


def _precompute_pair_geometry(pids: np.ndarray, T_tfidf: np.ndarray, n_pass: int):
    """Precompute exact within-passage and across-passage pair masks, passage indicator P, and TF-IDF ranks."""
    from scipy.stats import rankdata

    N = len(pids)
    iu, ju = np.triu_indices(N, k=1)
    same = (pids[iu] == pids[ju])
    wi_i, wi_j = iu[same], ju[same]
    ac_i, ac_j = iu[~same], ju[~same]
    wi_pid = pids[wi_i]

    def _std_rank(vec):
        r = rankdata(vec).astype(np.float64)
        r = (r - r.mean()) / max(1e-12, r.std())
        return r

    z_wi = _std_rank(T_tfidf[wi_i, wi_j])
    z_ac = _std_rank(T_tfidf[ac_i, ac_j])

    # Passage membership matrix P (N, G) for exact O(N^2 G) across-passage block sums
    P = np.zeros((N, n_pass), dtype=np.float64)
    P[np.arange(N), pids] = 1.0

    # Symmetric matrix of z_ac (zero on same-passage blocks)
    Z_ac_mat = np.zeros((N, N), dtype=np.float64)
    Z_ac_mat[ac_i, ac_j] = z_ac
    Z_ac_mat[ac_j, ac_i] = z_ac

    A_mask = (pids[:, None] != pids[None, :]).astype(np.float64)
    M_n_ac = P.T @ A_mask @ P
    M_z_ac = P.T @ Z_ac_mat @ P
    M_zz_ac = P.T @ (Z_ac_mat * Z_ac_mat) @ P
    np.fill_diagonal(M_n_ac, 0.0)
    np.fill_diagonal(M_z_ac, 0.0)
    np.fill_diagonal(M_zz_ac, 0.0)

    wi_n_g = np.bincount(wi_pid, minlength=n_pass).astype(np.float64)
    wi_z_g = np.bincount(wi_pid, weights=z_wi, minlength=n_pass).astype(np.float64)
    wi_zz_g = np.bincount(wi_pid, weights=z_wi * z_wi, minlength=n_pass).astype(np.float64)

    return {
        "N": N,
        "G": n_pass,
        "wi_i": wi_i,
        "wi_j": wi_j,
        "wi_pid": wi_pid,
        "ac_i": ac_i,
        "ac_j": ac_j,
        "z_wi": z_wi,
        "z_ac": z_ac,
        "P": P,
        "Z_ac_mat": Z_ac_mat,
        "M_n_ac": M_n_ac,
        "M_z_ac": M_z_ac,
        "M_zz_ac": M_zz_ac,
        "wi_n_g": wi_n_g,
        "wi_z_g": wi_z_g,
        "wi_zz_g": wi_zz_g,
    }


def _rank_sim_pair_vectors(S: np.ndarray, geom: dict):
    """Return standardised rank vectors on P_within and P_across (and symmetric R_ac matrix)."""
    from scipy.stats import rankdata

    def _sr(v):
        r = rankdata(v).astype(np.float64)
        return (r - r.mean()) / max(1e-12, r.std())
    r_wi = _sr(S[geom["wi_i"], geom["wi_j"]])
    r_ac = _sr(S[geom["ac_i"], geom["ac_j"]])
    return r_wi, r_ac


def _spearman_and_partial(r_u: np.ndarray, r_v: np.ndarray, r_z: np.ndarray) -> tuple:
    """Exact Spearman and TF-IDF partial Spearman from standardised rank vectors."""
    ruv = float(np.clip(np.mean(r_u * r_v), -1.0, 1.0))
    ruz = float(np.clip(np.mean(r_u * r_z), -1.0, 1.0))
    rvz = float(np.clip(np.mean(r_v * r_z), -1.0, 1.0))
    denom = math.sqrt(max(1e-12, (1.0 - ruz * ruz) * (1.0 - rvz * rvz)))
    rp = float(np.clip((ruv - ruz * rvz) / denom, -1.0, 1.0))
    return round(ruv, 5), round(rp, 5)


def _boot_student_vs_teacher(
    r_u_wi: np.ndarray, r_u_ac: np.ndarray,
    r_v_wi: np.ndarray, r_v_ac: np.ndarray,
    V_ac_mat: np.ndarray, M_v_ac: np.ndarray, M_vv_ac: np.ndarray, M_vz_ac: np.ndarray,
    wi_v_g: np.ndarray, wi_vv_g: np.ndarray, wi_vz_g: np.ndarray,
    geom: dict, W_boot: np.ndarray,
):
    """Exact paired passage-bootstrap vector (B,) for BOTH within_passage and across_passage (raw & TF-IDF partial)."""
    G = geom["G"]
    wi_pid = geom["wi_pid"]
    z_wi = geom["z_wi"]

    # Within-passage (exact passage-level sums)
    wi_u = np.bincount(wi_pid, weights=r_u_wi, minlength=G)
    wi_uu = np.bincount(wi_pid, weights=r_u_wi * r_u_wi, minlength=G)
    wi_uv = np.bincount(wi_pid, weights=r_u_wi * r_v_wi, minlength=G)
    wi_uz = np.bincount(wi_pid, weights=r_u_wi * z_wi, minlength=G)

    sn_w = W_boot @ geom["wi_n_g"]
    su_w = W_boot @ wi_u
    sv_w = W_boot @ wi_v_g
    sz_w = W_boot @ geom["wi_z_g"]
    suu_w = W_boot @ wi_uu
    svv_w = W_boot @ wi_vv_g
    szz_w = W_boot @ geom["wi_zz_g"]
    suv_w = W_boot @ wi_uv
    suz_w = W_boot @ wi_uz
    svz_w = W_boot @ wi_vz_g
    b_wi_raw, b_wi_part = _corr_and_partial_from_sums(sn_w, su_w, sv_w, sz_w, suu_w, svv_w, szz_w, suv_w, suz_w, svz_w)

    # Across-passage (exact passage-pair block quadratic form w^T M w, zero diagonal)
    N = geom["N"]
    P = geom["P"]
    U_mat = np.zeros((N, N), dtype=np.float64)
    U_mat[geom["ac_i"], geom["ac_j"]] = r_u_ac
    U_mat[geom["ac_j"], geom["ac_i"]] = r_u_ac
    M_u = P.T @ U_mat @ P
    M_uu = P.T @ (U_mat * U_mat) @ P
    M_uv = P.T @ (U_mat * V_ac_mat) @ P
    M_uz = P.T @ (U_mat * geom["Z_ac_mat"]) @ P
    for M in (M_u, M_uu, M_uv, M_uz):
        np.fill_diagonal(M, 0.0)

    def _qform(M):
        return np.sum((W_boot @ M) * W_boot, axis=1)

    sn_a = _qform(geom["M_n_ac"])
    su_a = _qform(M_u)
    sv_a = _qform(M_v_ac)
    sz_a = _qform(geom["M_z_ac"])
    suu_a = _qform(M_uu)
    svv_a = _qform(M_vv_ac)
    szz_a = _qform(geom["M_zz_ac"])
    suv_a = _qform(M_uv)
    suz_a = _qform(M_uz)
    svz_a = _qform(M_vz_ac)
    b_ac_raw, b_ac_part = _corr_and_partial_from_sums(sn_a, su_a, sv_a, sz_a, suu_a, svv_a, szz_a, suv_a, suz_a, svz_a)

    return b_wi_raw, b_wi_part, b_ac_raw, b_ac_part


def _summarize_boot_diff(obs_a: float, obs_b: float, boot_a: np.ndarray, boot_b: np.ndarray, seed_diffs: list = None) -> dict:
    bd = boot_a - boot_b
    lo, hi = np.percentile(bd, [2.5, 97.5])
    out = {
        "mean_a": round(float(obs_a), 5),
        "mean_b": round(float(obs_b), 5),
        "diff_a_minus_b": round(float(obs_a - obs_b), 5),
        "boot_ci95": [round(float(lo), 5), round(float(hi), 5)],
        "boot_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "boot_sig_gt_0": bool(lo > 0.0),
    }
    if seed_diffs is not None:
        out["seed_t"] = _five_seed_t_ci(seed_diffs)
    return out


def _phase_analyze_cpu(args):
    t0 = time.time()
    stu_npz = np.load(args.student_npz, allow_pickle=True)
    stu_meta = json.loads(str(stu_npz["meta_json"]))
    ink_s7d = np.load(SPEC7D_CACHE_DIR / "inkling2_mini_48visits_wm600_ev380.npz")
    assert np.array_equal(ink_s7d["ev_aligned"], np.arange(380)) and bool(ink_s7d["ev_ok"].all())

    ds_specs = [
        (
            "world_myth_eval_380",
            "wm",
            E264_DIR / "data" / "world_myth_eval.jsonl",
            {m: E264_DIR / "cache" / f"raw_world_myth_{m}.npz" for m in ALL_7},
            True,
        ),
        (
            "formal_logic_eval_295",
            "lg",
            E266_DIR / "data" / "logic_eval.jsonl",
            {m: E266_DIR / "cache" / f"raw_logic_jung_{m}.npz" for m in ALL_7},
            False,
        ),
    ]

    results_by_dataset = {}
    summary_58d_rows = []

    for ds_label, pfx, jsonl_path, raw_paths, use_ink_rule in ds_specs:
        td_ds = time.time()
        rows = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
        n_pass = len(rows)
        clauses = [s for r in rows for s in r["segs"]]
        pids = np.array([pi for pi, r in enumerate(rows) for _ in r["segs"]], dtype=np.int32)
        type_keys = [s.rstrip()[-1] if s.rstrip() else "" for s in clauses]
        type_counts = Counter(type_keys)

        T_tfidf = _build_clause_tfidf_sim(clauses)
        geom = _precompute_pair_geometry(pids, T_tfidf, n_pass)
        print(
            f"\n[ITEM58:CPU {ds_label}] n_pass={n_pass} n_pts={len(clauses)} | "
            f"n_within={len(geom['wi_i'])} n_across={len(geom['ac_i'])} | "
            f"n_types={len(type_counts)} (singletons={sum(1 for v in type_counts.values() if v < 2)})",
            flush=True,
        )

        # Shared paired passage bootstrap weight matrix (B, G) across all depths of this dataset
        rng_b = np.random.default_rng(_det_seed(f"item58|{ds_label}|boot"))
        b_idx = rng_b.integers(0, n_pass, size=(args.n_boot, n_pass))
        W_boot = np.zeros((args.n_boot, n_pass), dtype=np.float64)
        np.add.at(W_boot, (np.repeat(np.arange(args.n_boot), n_pass), b_idx.ravel()), 1.0)

        raw_loaded = {m: np.load(raw_paths[m]) for m in ALL_7}
        ds_out = {
            "n_passages": n_pass,
            "n_read_points": len(clauses),
            "n_within_passage_pairs": int(len(geom["wi_i"])),
            "n_across_passage_pairs": int(len(geom["ac_i"])),
            "n_unique_boundary_types": int(len(type_counts)),
            "n_singleton_boundary_types": int(sum(1 for v in type_counts.values() if v < 2)),
            "inkling_visits_used": (
                "Spec 7d structural rule loop-exit visits v17/v29/v41/v47"
                if use_ink_rule
                else "linear visits v14/v24/v33/v40 (Spec 7d has no Formal Logic extraction; Inkling's position noted)"
            ),
            "by_depth": {},
        }

        for dep in DEPTHS:
            t_dep = time.time()
            blk = DEPTH_TO_BLOCK[dep]
            dk = f"d{dep}_L{blk}"

            # 1. All 7 cached teachers & held-out at FULL WIDTH (zero PCA cut!)
            S_7 = {}
            R_7 = {}
            widths_7 = {}
            for m in ALL_7:
                if m == "inkling2_mini" and use_ink_rule:
                    X = ink_s7d["ev_48"][INK_RULE_VISITS[dep]]
                else:
                    assert bool(raw_loaded[m]["ev_ok"].all()), f"Unexpected ev_ok False on {ds_label} {m}"
                    X = raw_loaded[m][f"ev_pts_{dep}"]
                assert X.shape[0] == len(clauses)
                widths_7[m] = int(X.shape[1])
                S_7[m] = _type_mean_removed_cosine(X, type_keys)
                R_7[m] = _rank_sim_pair_vectors(S_7[m], geom)

            # 5-teacher-average relationship map
            S_tavg = np.mean([S_7[t] for t in TEACHERS_5], axis=0).astype(np.float32)
            r_tv_wi, r_tv_ac = _rank_sim_pair_vectors(S_tavg, geom)

            # Precompute teacher-average bootstrap helpers
            N = geom["N"]
            P = geom["P"]
            V_ac_mat = np.zeros((N, N), dtype=np.float64)
            V_ac_mat[geom["ac_i"], geom["ac_j"]] = r_tv_ac
            V_ac_mat[geom["ac_j"], geom["ac_i"]] = r_tv_ac
            M_v_ac = P.T @ V_ac_mat @ P
            M_vv_ac = P.T @ (V_ac_mat * V_ac_mat) @ P
            M_vz_ac = P.T @ (V_ac_mat * geom["Z_ac_mat"]) @ P
            for M in (M_v_ac, M_vv_ac, M_vz_ac):
                np.fill_diagonal(M, 0.0)
            wi_v_g = np.bincount(geom["wi_pid"], weights=r_tv_wi, minlength=n_pass)
            wi_vv_g = np.bincount(geom["wi_pid"], weights=r_tv_wi * r_tv_wi, minlength=n_pass)
            wi_vz_g = np.bincount(geom["wi_pid"], weights=r_tv_wi * geom["z_wi"], minlength=n_pass)

            # 7x7 model-kinship RSA agreement matrices (within & across, raw & TF-IDF partial)
            mat7 = {k: {m1: {} for m1 in ALL_7} for k in ("within_raw", "within_partial", "across_raw", "across_partial")}
            for m1 in ALL_7:
                for m2 in ALL_7:
                    if m1 == m2:
                        for k in mat7:
                            mat7[k][m1][m2] = 1.0
                        continue
                    wr, wp = _spearman_and_partial(R_7[m1][0], R_7[m2][0], geom["z_wi"])
                    ar, ap = _spearman_and_partial(R_7[m1][1], R_7[m2][1], geom["z_ac"])
                    mat7["within_raw"][m1][m2] = wr
                    mat7["within_partial"][m1][m2] = wp
                    mat7["across_raw"][m1][m2] = ar
                    mat7["across_partial"][m1][m2] = ap

            # Item 63b: For each of the 5 teachers, compare against the LEAVE-ONE-OUT average of the OTHER four
            # teachers (so the reference does not include the teacher itself); held-out models use the full 5-teacher avg.
            models7_vs_teacher_ref = {}
            for m in ALL_7:
                if m in TEACHERS_5:
                    S_ref = np.mean([S_7[o] for o in TEACHERS_5 if o != m], axis=0).astype(np.float32)
                    ref_wi, ref_ac = _rank_sim_pair_vectors(S_ref, geom)
                    ref_label = "leave_one_out_other_4_teachers"
                else:
                    ref_wi, ref_ac = r_tv_wi, r_tv_ac
                    ref_label = "full_5_teacher_avg"
                wr, wp = _spearman_and_partial(R_7[m][0], ref_wi, geom["z_wi"])
                ar, ap = _spearman_and_partial(R_7[m][1], ref_ac, geom["z_ac"])
                models7_vs_teacher_ref[m] = {
                    "reference": ref_label,
                    "within_raw": wr,
                    "within_partial": wp,
                    "across_raw": ar,
                    "across_partial": ap,
                }

            # 2. All 21 student models (base + 4 arms x 5 seeds) vs S_teacher_avg
            stu_obs = {}
            stu_boots = {}
            all_stu_tags = ["base"] + [f"{short}_s{sd}" for short in STUDENT_ARMS for sd in SEEDS]
            for tg in all_stu_tags:
                Xs = stu_npz[f"{pfx}__{tg}__d{dep}"]
                Ss = _type_mean_removed_cosine(Xs, type_keys)
                rs_wi, rs_ac = _rank_sim_pair_vectors(Ss, geom)
                wr, wp = _spearman_and_partial(rs_wi, r_tv_wi, geom["z_wi"])
                ar, ap = _spearman_and_partial(rs_ac, r_tv_ac, geom["z_ac"])
                stu_obs[tg] = {"within_raw": wr, "within_partial": wp, "across_raw": ar, "across_partial": ap}
                stu_boots[tg] = _boot_student_vs_teacher(
                    rs_wi, rs_ac, r_tv_wi, r_tv_ac,
                    V_ac_mat, M_v_ac, M_vv_ac, M_vz_ac,
                    wi_v_g, wi_vv_g, wi_vz_g, geom, W_boot,
                )

            # Aggregate by arm (mean across seeds 101..105) + exact paired contrasts for Item 58d
            metrics = ("within_raw", "within_partial", "across_raw", "across_partial")
            arm_means = {"base": stu_obs["base"]}
            arm_boots = {"base": stu_boots["base"]}
            for arm in STUDENT_ARMS:
                arm_means[arm] = {
                    mk: round(float(np.mean([stu_obs[f"{arm}_s{sd}"][mk] for sd in SEEDS])), 5)
                    for mk in metrics
                }
                arm_boots[arm] = tuple(
                    np.mean([stu_boots[f"{arm}_s{sd}"][mi] for sd in SEEDS], axis=0)
                    for mi in range(4)
                )

            contrasts_58d = {}
            for ctrl in ("pure_shuf", "plain_ce_norm054", "plain_ce_wt2", "base"):
                c_out = {}
                for mi, mk in enumerate(metrics):
                    s_diffs = (
                        [stu_obs[f"pure_jpl_s{sd}"][mk] - stu_obs[f"{ctrl}_s{sd}"][mk] for sd in SEEDS]
                        if ctrl != "base"
                        else [stu_obs[f"pure_jpl_s{sd}"][mk] - stu_obs["base"][mk] for sd in SEEDS]
                    )
                    c_out[mk] = _summarize_boot_diff(
                        arm_means["pure_jpl"][mk], arm_means[ctrl][mk],
                        arm_boots["pure_jpl"][mi], arm_boots[ctrl][mi],
                        seed_diffs=s_diffs,
                    )
                contrasts_58d[f"pure_jpl_minus_{ctrl}"] = c_out

            # Pre-stated 58d pass check per metric (pure_jpl > pure_shuf AND > plain_ce_norm054 AND > plain_ce_wt2 by paired boot)
            pass_58d = {}
            for mk in metrics:
                pass_58d[mk] = {
                    "beats_pure_shuf_boot": contrasts_58d["pure_jpl_minus_pure_shuf"][mk]["boot_sig_gt_0"],
                    "beats_plain_ce_norm054_boot": contrasts_58d["pure_jpl_minus_plain_ce_norm054"][mk]["boot_sig_gt_0"],
                    "beats_plain_ce_wt2_boot": contrasts_58d["pure_jpl_minus_plain_ce_wt2"][mk]["boot_sig_gt_0"],
                    "beats_all_three_boot": bool(
                        contrasts_58d["pure_jpl_minus_pure_shuf"][mk]["boot_sig_gt_0"]
                        and contrasts_58d["pure_jpl_minus_plain_ce_norm054"][mk]["boot_sig_gt_0"]
                        and contrasts_58d["pure_jpl_minus_plain_ce_wt2"][mk]["boot_sig_gt_0"]
                    ),
                }

            summary_58d_rows.append({
                "dataset": ds_label,
                "cell": dk,
                "arm_means": arm_means,
                "pass_58d": pass_58d,
            })

            ds_out["by_depth"][dk] = {
                "depth_pct": dep,
                "student_block": blk,
                "model_hidden_widths_full": {**widths_7, "student_qwen06b": 1024},
                "models7_vs_teacher_ref_63b": models7_vs_teacher_ref,
                "matrix_7x7_rsa": mat7,
                "student_arm_means_vs_teacher_avg": arm_means,
                "student_per_seed_vs_teacher_avg": stu_obs,
                "contrasts_58d": contrasts_58d,
                "pass_58d": pass_58d,
                "elapsed_sec": round(time.time() - t_dep, 2),
            }
            print(
                f"  [{ds_label[:10]} {dk}] WITHIN(part): base={arm_means['base']['within_partial']:.4f} "
                f"jpl={arm_means['pure_jpl']['within_partial']:.4f} shuf={arm_means['pure_shuf']['within_partial']:.4f} "
                f"ce054={arm_means['plain_ce_norm054']['within_partial']:.4f} ce_wt2={arm_means['plain_ce_wt2']['within_partial']:.4f} "
                f"(pass3={pass_58d['within_partial']['beats_all_three_boot']}) | "
                f"ACROSS(part): base={arm_means['base']['across_partial']:.4f} "
                f"jpl={arm_means['pure_jpl']['across_partial']:.4f} shuf={arm_means['pure_shuf']['across_partial']:.4f} "
                f"ce054={arm_means['plain_ce_norm054']['across_partial']:.4f} ce_wt2={arm_means['plain_ce_wt2']['across_partial']:.4f} "
                f"(pass3={pass_58d['across_partial']['beats_all_three_boot']}) ({time.time()-t_dep:.1f}s)",
                flush=True,
            )

        results_by_dataset[ds_label] = ds_out
        print(f"[ITEM58:CPU {ds_label} DONE] {time.time()-td_ds:.1f}s", flush=True)

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "test": "ITEM_58_RELATIONSHIP_MAP_RSA_FULL_WIDTH_READ_POINTS",
        "full_width_no_pca_cut": True,
        "type_mean_removed": True,
        "token_0_excluded": True,
        "student_extraction_meta": stu_meta,
        "n_passage_bootstrap_draws": int(args.n_boot),
        "summary_58d": summary_58d_rows,
        "results_by_dataset": results_by_dataset,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"\n[ITEM58:CPU ALL DONE] saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("student-gpu", "analyze-cpu"), required=True)
    ap.add_argument("--donors-npz", type=Path, default=None)
    ap.add_argument("--adapters-dir", type=Path, default=None)
    ap.add_argument("--out-student-npz", type=Path, default=None)
    ap.add_argument("--student-npz", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_item58_relationship_map_report.json")
    args = ap.parse_args()

    if args.phase == "student-gpu":
        assert args.donors_npz and args.adapters_dir and args.out_student_npz
        _phase_student_gpu(args)
    else:
        assert args.student_npz and args.student_npz.exists(), f"Missing --student-npz: {args.student_npz}"
        _phase_analyze_cpu(args)


if __name__ == "__main__":
    main()
