"""Section 2.1 — Lexical & Input-Embedding Baselines for Main Blind r² Score (Exp 258 Code & Exp 264 World Myth).

Exact same 2-fold group-aware OOF protocol as `run_f7_surface_lattice_baselines.py` (`seed = 2588`),
predicting blind `Phi-4-mini` and `OLMo 3 7B` 256-dim PCA states at every depth.

Feature sets (each alone AND each combined with the 8 position/length features):
  1. `pos_only`          : 8 position & length features (no words; reproduces F7 surface baseline)
  2. `bow_prefix`        : bag-of-words counts of text up to checkpoint (vocab fitted on train fold only)
  3. `tfidf_prefix`      : TF-IDF of text up to checkpoint (vocab + IDF fitted on train fold only)
  4. `emb_prefix`        : mean of Qwen3-0.6B input embeddings over prefix tokens [0..pt]
  5. `emb_last_clause`   : mean of Qwen3-0.6B input embeddings over last clause tokens (prev_pt..pt]
  + `...+pos`            : each lexical/embedding feature set concatenated with train-fold standardized 8D pos

Ridge strength `alpha` is chosen strictly on the train fold via inner 3-fold group-aware CV
(exact dual-kernel Ridge identity `(X^T X + a I)^-1 X^T = X^T (X X^T + a I)^-1`).
Reports `r2_frob` and `top1` per depth alongside the published consensus and position-only rows.
"""
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import time

import numpy as np
from transformers import AutoTokenizer

WORD_RE = re.compile(r"\w+")


def fit_bow_tfidf_grams(tr_txt, te_txt, max_features=20000):
    """Pure-NumPy exact BoW & smooth L2-normalized TF-IDF (matching sklearn CountVectorizer/TfidfVectorizer),
    vocabulary & IDF fitted strictly on train fold only."""
    tr_toks = [WORD_RE.findall(t.lower()) for t in tr_txt]
    te_toks = [WORD_RE.findall(t.lower()) for t in te_txt]
    tot_tf = Counter()
    df = Counter()
    for toks in tr_toks:
        tot_tf.update(toks)
        df.update(set(toks))
    vocab_terms = [w for w, _ in tot_tf.most_common(max_features)]
    v2i = {w: idx for idx, w in enumerate(vocab_terms)}
    V = len(vocab_terms)
    n_tr, n_te = len(tr_toks), len(te_toks)
    idf = np.array([math.log((1.0 + n_tr) / (1.0 + df[w])) + 1.0 for w in vocab_terms], dtype=np.float64)

    def _build(tok_lists):
        B = np.zeros((len(tok_lists), V), dtype=np.float64)
        for ri, toks in enumerate(tok_lists):
            c = Counter(toks)
            for w, cnt in c.items():
                vi = v2i.get(w)
                if vi is not None:
                    B[ri, vi] = float(cnt)
        T = B * idf[None, :]
        norms = np.linalg.norm(T, axis=1, keepdims=True)
        T = np.divide(T, np.maximum(1e-12, norms))
        return B, T

    B_tr, T_tr = _build(tr_toks)
    B_te, T_te = _build(te_toks)
    return B_tr, B_te, T_tr, T_te, V

DATA_ROOT = Path(os.environ.get("JPL_DATA_ROOT", str(Path(__file__).resolve().parents[6])))
REPO_ROOT = Path(__file__).resolve().parents[5]
RIG_DIR = Path(__file__).resolve().parent.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"

ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]


def load_qwen06b_embeddings():
    """Load exact `model.embed_tokens.weight` from local HF safetensors (pure CPU NumPy BF16 decode)."""
    from huggingface_hub import hf_hub_download
    st_path = Path(hf_hub_download("Qwen/Qwen3-0.6B", "model.safetensors"))
    with open(st_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        meta = hdr["model.embed_tokens.weight"]
        lo, hi = meta["data_offsets"]
        f.seek(8 + hdr_len + lo)
        raw = f.read(hi - lo)
    shape = tuple(meta["shape"])
    dtype = meta["dtype"]
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        W = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
    elif dtype == "F16":
        W = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    else:
        W = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    return W, tok


def dual_gram_centered(X_tr, X_te):
    """Compute exact centered Gram matrices `(Xc_tr @ Xc_tr.T, Xc_te @ Xc_tr.T)` for dense OR scipy sparse X."""
    n_tr = X_tr.shape[0]
    G_tr_raw = (X_tr @ X_tr.T)
    G_te_raw = (X_te @ X_tr.T)
    if hasattr(G_tr_raw, "toarray"):
        G_tr_raw = G_tr_raw.toarray()
        G_te_raw = G_te_raw.toarray()
    G_tr_raw = np.asarray(G_tr_raw, dtype=np.float64)
    G_te_raw = np.asarray(G_te_raw, dtype=np.float64)

    # Centering identity: Xc = X - 1*mu => Xc_a @ Xc_b.T = Xa Xb^T - (Xa mu^T)1^T - 1(mu Xb^T) + ||mu||^2
    tr_row_mean = G_tr_raw.mean(axis=1, keepdims=True)  # (n_tr, 1) = X_tr @ mu
    te_row_mean = G_te_raw.mean(axis=1, keepdims=True)  # (n_te, 1) = X_te @ mu
    mu_sq = float(G_tr_raw.mean())                       # ||mu||^2

    G_tr = G_tr_raw - tr_row_mean - tr_row_mean.T + mu_sq
    G_te = G_te_raw - te_row_mean - tr_row_mean.T + mu_sq
    return G_tr, G_te


def select_alpha_inner_cv(G_tr, Y_tr, grps_tr, alphas=ALPHAS):
    """Exact 3-fold group-aware inner CV strictly inside `tr` to pick Ridge strength `alpha`."""
    uniq = sorted(set(grps_tr))
    g_if = {g: (i % 3) for i, g in enumerate(uniq)}
    ifolds = np.array([g_if[g] for g in grps_tr], dtype=np.int32)
    best_a, best_r2 = alphas[0], -1e9

    for a in alphas:
        preds = np.zeros_like(Y_tr)
        for f in (0, 1, 2):
            m_i = ifolds != f
            m_v = ifolds == f
            Gii = G_tr[np.ix_(m_i, m_i)]
            Gvi = G_tr[np.ix_(m_v, m_i)]
            # Re-center inner fold in Gram space
            rm_i = Gii.mean(axis=1, keepdims=True)
            rm_v = Gvi.mean(axis=1, keepdims=True)
            m_sq = float(Gii.mean())
            Gii_c = Gii - rm_i - rm_i.T + m_sq
            Gvi_c = Gvi - rm_v - rm_i.T + m_sq
            Yi = Y_tr[m_i]
            my = Yi.mean(axis=0, keepdims=True)
            coef = np.linalg.solve(Gii_c + a * np.eye(Gii_c.shape[0], dtype=np.float64), Yi - my)
            preds[m_v] = my + Gvi_c @ coef
        ss_res = float(np.sum((Y_tr - preds) ** 2))
        ss_tot = float(np.sum((Y_tr - Y_tr.mean(0, keepdims=True)) ** 2))
        r2 = 1.0 - ss_res / max(1e-12, ss_tot)
        if r2 > best_r2:
            best_r2 = r2
            best_a = a
    return best_a


def eval_dataset(name: str, npz_path: Path, depths: tuple, W_emb: np.ndarray, tok, consensus_ref: dict, student_states: dict | None = None):
    t0 = time.time()
    d = np.load(npz_path, allow_pickle=True)
    ev_if, ev_io = d["ev_ids_flat"], d["ev_ids_off"]
    ev_pf, ev_po = d["ev_pts_flat"], d["ev_pts_off"]
    grps = [str(x) for x in d["ev_pt_groups"].tolist()]

    # Build per-checkpoint raw features: 8D pos/len, prefix texts, prefix emb means, last-clause emb means,
    # and order-preserving last-k token IDs (k=1..16, -1 = left pad -> zero vector)
    pos_list, pref_texts, emb_pref_list, emb_clause_list, last16_ids_list = [], [], [], [], []
    for i in range(len(ev_io) - 1):
        ids = ev_if[int(ev_io[i]):int(ev_io[i + 1])].astype(np.int64)
        seq_len = len(ids)
        pts = ev_pf[int(ev_po[i]):int(ev_po[i + 1])].astype(np.int64)
        n_pts = len(pts)
        for j, pt in enumerate(pts):
            pt_i = int(min(pt, seq_len - 1))
            prev = int(pts[j - 1]) if j > 0 else 0
            pos_list.append([
                float(pt_i), float(seq_len), float(pt_i) / max(1.0, seq_len),
                float(j), float(n_pts), float(j) / max(1.0, n_pts - 1),
                float(pt_i - prev), (float(pt_i) / max(1.0, seq_len)) ** 2,
            ])
            pref_ids = ids[: pt_i + 1]
            c_start = (int(pts[j - 1]) + 1) if j > 0 else 0
            clause_ids = ids[c_start : pt_i + 1]
            if len(clause_ids) == 0:
                clause_ids = ids[pt_i : pt_i + 1]
            pref_texts.append(tok.decode(pref_ids.tolist(), skip_special_tokens=True))
            emb_pref_list.append(W_emb[pref_ids].mean(axis=0))
            emb_clause_list.append(W_emb[clause_ids].mean(axis=0))
            # Order-preserving last 16 token IDs (offset m=0 is current token pt_i, m=1 is pt_i-1, ...)
            lk = [int(ids[pt_i - m]) if (pt_i - m) >= 0 else -1 for m in range(16)]
            last16_ids_list.append(lk)

    X_pos_raw = np.array(pos_list, dtype=np.float64)
    X_emb_pref = np.stack(emb_pref_list, axis=0).astype(np.float64)
    X_emb_clause = np.stack(emb_clause_list, axis=0).astype(np.float64)
    last16_ids = np.array(last16_ids_list, dtype=np.int64)  # (N, 16)
    N = len(grps)

    # Exact same 2-fold group split as `run_f7_surface_lattice_baselines.py` (`seed = 2588`)!
    uniq = sorted(set(grps))
    rng = random.Random(2588)
    rng.shuffle(uniq)
    gf = {g: (0 if ii < len(uniq) // 2 else 1) for ii, g in enumerate(uniq)}
    folds = np.array([gf[g] for g in grps], dtype=np.int32)

    # Precompute fold-specific Gram matrices ONCE (vocab/IDF/pos-scaling fitted strictly on train fold!)
    feat_names = [
        "pos_only",
        "bow_prefix", "bow_prefix+pos",
        "tfidf_prefix", "tfidf_prefix+pos",
        "emb_prefix", "emb_prefix+pos",
        "emb_last_clause", "emb_last_clause+pos",
        "last1_emb", "last1_emb+pos",
        "last4_emb", "last4_emb+pos",
        "last16_emb", "last16_emb+pos",
    ]
    grams = {fn: {} for fn in feat_names}
    vocab_sizes = {}
    for tf in (0, 1):
        tr, te = folds != tf, folds == tf
        # Train-fold standardized 8D position features
        mp, sp = X_pos_raw[tr].mean(0, keepdims=True), X_pos_raw[tr].std(0, keepdims=True) + 1e-8
        P_tr = (X_pos_raw[tr] - mp) / sp
        P_te = (X_pos_raw[te] - mp) / sp
        Gp_tr, Gp_te = dual_gram_centered(P_tr, P_te)
        grams["pos_only"][tf] = (Gp_tr, Gp_te)

        # BoW & TF-IDF (vocabulary + IDF fitted strictly on train fold)
        tr_txt = [pref_texts[i] for i in np.flatnonzero(tr)]
        te_txt = [pref_texts[i] for i in np.flatnonzero(te)]
        B_tr, B_te, T_tr, T_te, V = fit_bow_tfidf_grams(tr_txt, te_txt, max_features=20000)
        vocab_sizes[f"bow_fold{tf}"] = int(V)
        Gb_tr, Gb_te = dual_gram_centered(B_tr, B_te)
        grams["bow_prefix"][tf] = (Gb_tr, Gb_te)
        grams["bow_prefix+pos"][tf] = (Gb_tr + Gp_tr, Gb_te + Gp_te)

        Gt_tr, Gt_te = dual_gram_centered(T_tr, T_te)
        grams["tfidf_prefix"][tf] = (Gt_tr, Gt_te)
        grams["tfidf_prefix+pos"][tf] = (Gt_tr + Gp_tr, Gt_te + Gp_te)

        # Input embedding means (prefix & last clause)
        Gep_tr, Gep_te = dual_gram_centered(X_emb_pref[tr], X_emb_pref[te])
        grams["emb_prefix"][tf] = (Gep_tr, Gep_te)
        grams["emb_prefix+pos"][tf] = (Gep_tr + Gp_tr, Gep_te + Gp_te)

        Gec_tr, Gec_te = dual_gram_centered(X_emb_clause[tr], X_emb_clause[te])
        grams["emb_last_clause"][tf] = (Gec_tr, Gec_te)
        grams["emb_last_clause+pos"][tf] = (Gec_tr + Gp_tr, Gec_te + Gp_te)

        # Order-preserving concatenated last-k token embeddings (exact identity: G([X_0..X_{k-1}]) = sum_m G(X_m)!)
        d_emb = W_emb.shape[1]
        W_pad = np.vstack([W_emb, np.zeros((1, d_emb), dtype=np.float32)])  # index -1 -> zero vector!
        cum_tr = np.zeros_like(Gp_tr)
        cum_te = np.zeros_like(Gp_te)
        for m in range(16):
            idx_m = last16_ids[:, m]  # -1 hits last zero row in W_pad!
            Xm_tr = W_pad[idx_m[tr]].astype(np.float64)
            Xm_te = W_pad[idx_m[te]].astype(np.float64)
            Gm_tr, Gm_te = dual_gram_centered(Xm_tr, Xm_te)
            cum_tr = cum_tr + Gm_tr
            cum_te = cum_te + Gm_te
            k_now = m + 1
            if k_now in (1, 4, 16):
                grams[f"last{k_now}_emb"][tf] = (cum_tr.copy(), cum_te.copy())
                grams[f"last{k_now}_emb+pos"][tf] = (cum_tr + Gp_tr, cum_te + Gp_te)

    print(f"[2.1:{name}] Built fold Grams (N={N}, groups={len(uniq)}, vocab={vocab_sizes}) in {time.time()-t0:.1f}s", flush=True)

    by_depth = {}
    for dep in depths:
        by_feat = {}
        dep_feats = list(feat_names)
        # Optional Row (b): base Qwen3-0.6B student hidden states at matching depth under IDENTICAL Ridge protocol!
        stu_grams = None
        if student_states is not None and f"{name}_{dep}" in student_states:
            H_stu = student_states[f"{name}_{dep}"].astype(np.float64)
            assert H_stu.shape[0] == N, f"Student shape mismatch {H_stu.shape[0]} vs {N}"
            stu_grams = {}
            for tf in (0, 1):
                tr, te = folds != tf, folds == tf
                Gs_tr, Gs_te = dual_gram_centered(H_stu[tr], H_stu[te])
                stu_grams[tf] = (Gs_tr, Gs_te)
            dep_feats.append("student_qwen06b_hidden")

        for fn in dep_feats:
            per_m, r2s, t1s, chosen_a = {}, [], [], []
            for bk in ("phi4_mini", "olmo3_7b"):
                Y = d[f"{bk}_{dep}_ev"].astype(np.float64)
                pred_all = np.zeros_like(Y)
                for tf in (0, 1):
                    tr, te = folds != tf, folds == tf
                    G_tr, G_te = stu_grams[tf] if fn == "student_qwen06b_hidden" else grams[fn][tf]
                    grps_tr = [grps[i] for i in np.flatnonzero(tr)]
                    a_star = select_alpha_inner_cv(G_tr, Y[tr], grps_tr)
                    chosen_a.append(a_star)
                    my = Y[tr].mean(0, keepdims=True)
                    coef = np.linalg.solve(G_tr + a_star * np.eye(G_tr.shape[0], dtype=np.float64), Y[tr] - my)
                    pred_all[te] = my + G_te @ coef
                r2 = 1.0 - float(np.sum((Y - pred_all) ** 2)) / max(1e-12, float(np.sum((Y - Y.mean(0, keepdims=True)) ** 2)))
                pn = pred_all / (np.linalg.norm(pred_all, axis=1, keepdims=True) + 1e-12)
                tn = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)
                t1 = float(np.mean(np.argmax(pn @ tn.T, axis=1) == np.arange(N)))
                per_m[bk] = {"r2_frob": round(r2, 5), "top1": round(t1, 5)}
                r2s.append(r2); t1s.append(t1)
            by_feat[fn] = {
                **per_m,
                "mean_r2_frob": round(float(np.mean(r2s)), 5),
                "mean_top1": round(float(np.mean(t1s)), 5),
                "chosen_alphas": chosen_a,
            }
        by_feat["published_consensus_ref"] = consensus_ref[f"depth_{dep}"]
        by_depth[f"depth_{dep}"] = by_feat
        stu_str = (
            f" | stu={by_feat['student_qwen06b_hidden']['mean_r2_frob']:.3f}/{by_feat['student_qwen06b_hidden']['mean_top1']:.3f}"
            if "student_qwen06b_hidden" in by_feat else ""
        )
        print(
            f"[2.1:{name} d={dep:2d}%] pos={by_feat['pos_only']['mean_r2_frob']:.3f}/{by_feat['pos_only']['mean_top1']:.3f} | "
            f"clause+p={by_feat['emb_last_clause+pos']['mean_r2_frob']:.3f}/{by_feat['emb_last_clause+pos']['mean_top1']:.3f} | "
            f"k1+p={by_feat['last1_emb+pos']['mean_r2_frob']:.3f}/{by_feat['last1_emb+pos']['mean_top1']:.3f} | "
            f"k4+p={by_feat['last4_emb+pos']['mean_r2_frob']:.3f}/{by_feat['last4_emb+pos']['mean_top1']:.3f} | "
            f"k16+p={by_feat['last16_emb+pos']['mean_r2_frob']:.3f}/{by_feat['last16_emb+pos']['mean_top1']:.3f}{stu_str}",
            flush=True,
        )
    return {"n_pts": N, "n_groups": len(uniq), "vocab_sizes": vocab_sizes, "by_depth": by_depth}


def main():
    t0 = time.time()
    W_emb, tok = load_qwen06b_embeddings()

    # Optional Row (b) base Qwen3-0.6B student hidden states at matching depths
    stu_env = os.environ.get("STUDENT_STATES_NPZ", "")
    stu_p = Path(stu_env) if stu_env else (DATA_ROOT / "exp258_code_lattice" / "qwen06b_eval_states_code_and_myth.npz")
    student_states = dict(np.load(stu_p, allow_pickle=True)) if stu_p.exists() else None
    print(f"[2.1] student_states loaded={student_states is not None} ({stu_p})", flush=True)

    # Load published consensus & best single teacher reference rows directly from committed JSONs
    c258 = json.loads((RIG_DIR / "code_lattice_blind_oof_report.json").read_text())
    ref258 = {}
    for dep in (30, 50, 70):
        bd = c258["by_depth"][f"depth_{dep}"]["blind_oof"]
        k_gpa = "GPA_R3_Consensus"
        single_keys = [k for k in bd if k != k_gpa]
        best_s = max(single_keys, key=lambda k: bd[k]["mean_r2_frob"])
        ref258[f"depth_{dep}"] = {
            "source_key": k_gpa,
            "mean_r2_frob": bd[k_gpa]["mean_r2_frob"],
            "mean_top1": bd[k_gpa]["mean_top1"],
            "best_single_teacher": best_s,
            "best_single_mean_r2_frob": bd[best_s]["mean_r2_frob"],
            "best_single_mean_top1": bd[best_s]["mean_top1"],
            "llama31_8b_mean_r2_frob": bd["llama31_8b"]["mean_r2_frob"],
            "llama31_8b_mean_top1": bd["llama31_8b"]["mean_top1"],
        }

    c264 = json.loads((JPL_V4 / "world_myth_5fam_blind_oof_report.json").read_text())
    ref264 = {}
    t5 = c264["teachers_5fam"]
    for dep in (15, 30, 50, 70, 85, 90):
        bd = c264["by_depth"][f"depth_{dep}"]
        best_s = max(t5, key=lambda k: bd[k]["mean_r2_frob"])
        ref264[f"depth_{dep}"] = {
            "GPA_5Fam_mean_r2_frob": bd["GPA_5Fam"]["mean_r2_frob"],
            "GPA_5Fam_mean_top1": bd["GPA_5Fam"]["mean_top1"],
            "GCCA_5Fam_mean_r2_frob": bd["GCCA_5Fam"]["mean_r2_frob"],
            "GCCA_5Fam_mean_top1": bd["GCCA_5Fam"]["mean_top1"],
            "best_single_teacher": best_s,
            "best_single_mean_r2_frob": bd[best_s]["mean_r2_frob"],
            "best_single_mean_top1": bd[best_s]["mean_top1"],
        }

    report = {
        "protocol": "2-fold grouped OOF (seed=2588), Ridge alpha chosen strictly on train fold via 3-fold inner group CV, blind judges Phi-4-mini & OLMo 3 7B",
        "includes_order_preserving_last_k": [1, 4, 16],
        "includes_student_qwen06b_hidden": student_states is not None,
        "alphas_grid": ALPHAS,
        "exp258_code_399fns": eval_dataset(
            "exp258_code",
            DATA_ROOT / "exp258_code_lattice" / "targets_qwen600m_code_lattice_30_50_70.npz",
            (30, 50, 70), W_emb, tok, ref258, student_states=student_states,
        ),
        "exp264_world_myth_380passages": eval_dataset(
            "exp264_myth",
            DATA_ROOT / "exp264_world_myth_jung" / "targets_world_myth_5fam_gcca_gpa.npz",
            (15, 30, 50, 70, 85, 90), W_emb, tok, ref264, student_states=student_states,
        ),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = JPL_V4 / "section2_1_lexical_lattice_baselines_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[2.1] ALL DONE in {time.time()-t0:.1f}s! Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
