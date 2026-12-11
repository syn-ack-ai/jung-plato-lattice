"""Pure-CPU prep for Phase A Loss-Gain Isolation (Stages 1 & 2 Tier 1).

Runs locally with zero GPU usage:
  1. Stage 1 Leak Audit (Section 3 #6): 13-gram word overlap & non-sentence-initial
     capitalized-name overlap between the 4,907 All-4 training passages and all 5 held sets
     (`wikitext2`, `code_eval`, `held_myth`, `modern_noncanon`, `brand_new_unfamiliar`).
  2. Exports `brand_new_myths.jsonl` (40 Exp 262b original stories) with SHA-256 hash.
  3. Builds `all4_phase_a_isolation_aux.npz` aligned 1-to-1 with the 4,907 passages / 32,107
     checkpoints of `targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz`:
       - `passage_canon_id` (4907,), `pt_canon_id` (32107,), `pt_pos_idx` (32107,)
       - `single_teacher_mistral7b_{30,50,70,85}_tr` (exact 256-dim PCA of the #1 blind-r2
         teacher `mistral7b` on the identical 32,107 checkpoints)
       - `lexical_tfidf256_tr` (prefix TF-IDF up to each checkpoint projected to 256 dims via
         randomized SVD and column z-scored)
       - `gen_tok_counts` & `canon_tok_counts` (151,936-vocab Qwen3-0.6B token counts for
         Stage 1 #3 frequency-decile & domain-word breakdowns)
"""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[5]
V4_DIR = Path(__file__).resolve().parents[1] / "v4_reasoning_unlock"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))

E258_DIR = SYS_ROOT / "exp258_code_lattice"
E262_DIR = SYS_ROOT / "exp262_myth_epic"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
E265_DIR = SYS_ROOT / "exp265_torah_bible_myth"
E266_DIR = SYS_ROOT / "exp266_formal_logic"
PLATO_DIR = SYS_ROOT / "bench" / "archetypes" / "fluent" / "plato"
OUT_CACHE = E266_DIR / "phase_a_isolation_prep"
OUT_CACHE.mkdir(parents=True, exist_ok=True)

for p in (str(E258_DIR), str(E262_DIR), str(E264_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import extract_and_align_code_lattice as cl  # noqa: E402
import extract_world_myth_5fam_mlx as e264  # noqa: E402
import run_antimem_control as rac  # noqa: E402

WORD_RE = re.compile(r"[A-Za-z0-9_']+")
CAP_STOP = {
    "The", "And", "But", "For", "Not", "Yes", "Now", "When", "Then", "While", "After", "Before",
    "They", "This", "That", "There", "Here", "What", "Where", "Which", "Who", "With", "From",
    "Into", "Over", "Upon", "Under", "Through", "Between", "Among", "During", "Within", "Without",
    "Against", "Because", "Though", "Although", "Since", "Until", "Unless", "However", "Thus",
    "Therefore", "Moreover", "Nevertheless", "Meanwhile", "Furthermore", "Indeed", "Perhaps",
    "Once", "Still", "Yet", "Nor", "Too", "Very", "Just", "Even", "Also", "Only", "Such", "Some",
    "Many", "Most", "More", "Much", "Each", "Every", "Both", "All", "Any", "None", "One", "Two",
    "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "First", "Second", "Third",
    "His", "Her", "Its", "Our", "Your", "Their", "Him", "She", "You", "Can", "May", "Will",
    "Would", "Could", "Should", "Must", "Shall", "Might", "Did", "Does", "Had", "Has", "Have",
    "Was", "Were", "Are", "Being", "Been", "Let", "See", "Say", "Said", "Chapter", "Book", "Part",
    "Section", "Figure", "Table", "True", "False", "None", "Return", "Def", "Class", "Import",
}


def word_13grams(text: str):
    w = WORD_RE.findall(text.lower())
    if len(w) < 13:
        return []
    return [" ".join(w[i : i + 13]) for i in range(len(w) - 12)]


def extract_non_initial_cap_names(text: str):
    """Extract capitalized words (>= 3 alpha chars) NOT at sentence/line start."""
    names = []
    # Split rough sentences by . ! ? \n ; : " '
    for sent in re.split(r"(?:[.!?\n]+)", text):
        toks = re.findall(r"[A-Za-z][A-Za-z']*", sent)
        for idx, tok in enumerate(toks):
            if idx == 0:
                continue  # skip sentence-initial capitalization
            if len(tok) >= 3 and tok[0].isupper() and tok[1:].islower() and tok not in CAP_STOP:
                names.append(tok)
    return names


def run_leak_audit(all4_texts, held_sets_texts):
    all4_13 = set()
    all4_names = Counter()
    for t in all4_texts:
        all4_13.update(word_13grams(t))
        all4_names.update(extract_non_initial_cap_names(t))
    all4_name_set = set(all4_names.keys())

    audit = {
        "n_all4_train_passages": len(all4_texts),
        "n_unique_all4_13grams": len(all4_13),
        "n_unique_all4_cap_names": len(all4_name_set),
        "by_held_set": {},
    }
    for sname, texts in held_sets_texts.items():
        items_13_hit = 0
        tot_13_hits = 0
        max_13_item = 0
        hit_examples = []
        held_name_cnt = Counter()
        items_name_hit = 0
        for idx, t in enumerate(texts):
            g13 = word_13grams(t)
            hits = [g for g in g13 if g in all4_13]
            if hits:
                items_13_hit += 1
                tot_13_hits += len(hits)
                max_13_item = max(max_13_item, len(hits))
                if len(hit_examples) < 5:
                    hit_examples.append({"item_idx": idx, "n_13gram_hits": len(hits), "sample_13gram": hits[0]})
            ns = extract_non_initial_cap_names(t)
            held_name_cnt.update(ns)
            if any(n in all4_name_set for n in ns):
                items_name_hit += 1
        shared_names = {k: v for k, v in held_name_cnt.items() if k in all4_name_set}
        tot_name_occ = sum(held_name_cnt.values())
        shared_occ = sum(shared_names.values())
        top_shared = sorted(shared_names.items(), key=lambda kv: -kv[1])[:15]
        audit["by_held_set"][sname] = {
            "n_items": len(texts),
            "ngram13_items_with_hit": items_13_hit,
            "ngram13_frac_items_with_hit": round(items_13_hit / max(1, len(texts)), 5),
            "ngram13_total_hits": tot_13_hits,
            "ngram13_max_hits_single_item": max_13_item,
            "ngram13_sample_hits": hit_examples,
            "cap_names_unique_in_held": len(held_name_cnt),
            "cap_names_unique_shared_with_all4": len(shared_names),
            "cap_names_frac_unique_shared": round(len(shared_names) / max(1, len(held_name_cnt)), 5),
            "cap_names_total_occ_in_held": tot_name_occ,
            "cap_names_shared_occ_in_held": shared_occ,
            "cap_names_frac_occ_shared": round(shared_occ / max(1, tot_name_occ), 5),
            "cap_names_items_with_any_shared": items_name_hit,
            "cap_names_top15_shared": top_shared,
        }
        print(
            f"[LEAK:{sname:20s}] n={len(texts):4d} | 13-gram items={items_13_hit}/{len(texts)} "
            f"(tot={tot_13_hits}) | cap_names unique={len(shared_names)}/{len(held_name_cnt)} "
            f"({100*len(shared_names)/max(1,len(held_name_cnt)):.1f}%) occ={shared_occ}/{tot_name_occ} "
            f"({100*shared_occ/max(1,tot_name_occ):.1f}%)",
            flush=True,
        )
    return audit


def build_tfidf_svd_256(ids_flat, ids_off, pts_flat, pts_off, d_out=256, max_vocab=12000, seed=2588):
    """Exact prefix TF-IDF on Qwen3-0.6B token IDs up to each checkpoint, projected to 256 dims
       via randomized SVD and column z-scored."""
    t0 = time.time()
    n_pass = len(ids_off) - 1
    n_pts = len(pts_flat)
    df = Counter()
    prefixes = []
    for pi in range(n_pass):
        ids = ids_flat[int(ids_off[pi]):int(ids_off[pi + 1])]
        pts = pts_flat[int(pts_off[pi]):int(pts_off[pi + 1])]
        for pt in pts:
            sl = ids[: int(pt) + 1].tolist()
            prefixes.append(sl)
            for tid in set(sl):
                df[tid] += 1
    assert len(prefixes) == n_pts

    # Keep top max_vocab tokens with df >= 3
    vocab_items = [(tid, c) for tid, c in df.items() if c >= 3]
    vocab_items.sort(key=lambda kv: (-kv[1], kv[0]))
    vocab_items = vocab_items[:max_vocab]
    v2i = {tid: i for i, (tid, _) in enumerate(vocab_items)}
    V = len(v2i)
    idf = np.array([np.log((1.0 + n_pts) / (1.0 + c)) + 1.0 for _, c in vocab_items], dtype=np.float32)

    # Build CSR arrays (indptr, indices, data)
    indptr = np.zeros(n_pts + 1, dtype=np.int64)
    cur = 0
    idx_all, val_all = [], []
    for i, sl in enumerate(prefixes):
        cnt = Counter()
        for tid in sl:
            vi = v2i.get(tid)
            if vi is not None:
                cnt[vi] += 1
        if cnt:
            ks = np.fromiter(cnt.keys(), dtype=np.int32, count=len(cnt))
            vs = np.fromiter(cnt.values(), dtype=np.float32, count=len(cnt)) * idf[ks]
            nrm = float(np.linalg.norm(vs))
            if nrm > 0.0:
                vs /= nrm
            idx_all.append(ks); val_all.append(vs)
            cur += len(ks)
        indptr[i + 1] = cur
    indices = np.concatenate(idx_all) if idx_all else np.zeros(0, dtype=np.int32)
    data = np.concatenate(val_all) if val_all else np.zeros(0, dtype=np.float32)

    # Pure-NumPy / SciPy-free centered randomized SVD of sparse X (n_pts x V)!
    # Compute column mean mu (V,)
    mu = np.zeros(V, dtype=np.float64)
    np.add.at(mu, indices, data.astype(np.float64))
    mu /= float(n_pts)

    # Map row indices once for vectorized X @ M and X.T @ N via np.add.at or scipy.sparse if available
    try:
        from scipy.sparse import csr_matrix
        X_csr = csr_matrix((data, indices, indptr), shape=(n_pts, V), dtype=np.float32)

        def matvec_X(M):  # (V, k) -> (n_pts, k)
            return (X_csr @ M) - (mu @ M)[None, :]

        def matvec_XT(N):  # (n_pts, k) -> (V, k)
            return (X_csr.T @ N) - np.outer(mu, N.sum(axis=0))
        backend = "scipy_csr"
    except ImportError:
        row_ids = np.repeat(np.arange(n_pts, dtype=np.int32), np.diff(indptr))

        def matvec_X(M):
            out = np.zeros((n_pts, M.shape[1]), dtype=np.float64)
            np.add.at(out, row_ids, data[:, None] * M[indices])
            return out - (mu @ M)[None, :]

        def matvec_XT(N):
            out = np.zeros((V, N.shape[1]), dtype=np.float64)
            np.add.at(out, indices, data[:, None] * N[row_ids])
            return out - np.outer(mu, N.sum(axis=0))
        backend = "numpy_sparse"

    rng = np.random.default_rng(seed)
    k = d_out + 32
    Omega = rng.standard_normal((V, k))
    Y = matvec_X(Omega)
    Q, _ = np.linalg.qr(Y, mode="reduced")
    for _ in range(4):
        Z = matvec_XT(Q)
        Qz, _ = np.linalg.qr(Z, mode="reduced")
        Y = matvec_X(Qz)
        Q, _ = np.linalg.qr(Y, mode="reduced")
    B = matvec_XT(Q).T  # (k, V)
    Ub, S, _ = np.linalg.svd(B, full_matrices=False)
    proj = (Q @ Ub[:, :d_out]) * S[:d_out][None, :]  # exact top-256 PCA scores!
    proj = ((proj - proj.mean(axis=0, keepdims=True)) / (proj.std(axis=0, keepdims=True) + 1e-6)).astype(np.float32)
    print(f"[TFIDF-SVD256] backend={backend} V={V} nnz={len(data)} top5_S={np.round(S[:5], 2).tolist()} in {time.time()-t0:.1f}s", flush=True)
    return proj, V


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

    # 1. Load All-4 aligned training passages & target pack
    a4_rows = [json.loads(l) for l in open(E266_DIR / "data" / "all4_myth_bible_torah_logic_aligned_train.jsonl") if l.strip()]
    d_all4 = dict(np.load(E266_DIR / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True))
    n_pass = len(d_all4["tr_ids_off"]) - 1
    n_pts = len(d_all4["tr_pts_flat"])
    assert len(a4_rows) == n_pass == 4907, f"Mismatch {len(a4_rows)} vs {n_pass}"

    # 2. Export brand_new_myths.jsonl (40 Exp 262b stories)
    bn_path = OUT_CACHE / "brand_new_myths.jsonl"
    bn_lines = [json.dumps({"id": f"brand_new_{i:02d}", "text": txt}, ensure_ascii=False) for i, txt in enumerate(rac.BRAND_NEW_MYTHS)]
    bn_bytes = ("\n".join(bn_lines) + "\n").encode("utf-8")
    bn_path.write_bytes(bn_bytes)
    bn_sha = hashlib.sha256(bn_bytes).hexdigest()
    print(f"[BRAND_NEW] Wrote {len(bn_lines)} stories to {bn_path} sha256={bn_sha[:16]}", flush=True)

    # 3. Load all 5 held sets for Leak Audit & token frequency tables
    # 3a. WikiText-2 canonical 62 articles
    wt_lines = json.loads((E266_DIR / "data" / "wikitext2_raw_test.json").read_text())
    wt_arts, cur = [], []
    for line in wt_lines:
        if re.match(r"^\s*=\s[^=]+=\s*$", line) and cur:
            txt = "".join(cur).strip()
            if len(txt) >= 100:
                wt_arts.append(txt)
            cur = [line]
        else:
            cur.append(line)
    if cur:
        txt = "".join(cur).strip()
        if len(txt) >= 100:
            wt_arts.append(txt)

    # 3b. code_eval (399 unseen Exp 258 functions)
    d_c = np.load(E258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True)
    ev_f, ev_o = d_c["ev_ids_flat"], d_c["ev_ids_off"]
    code_texts = [tok.decode(ev_f[int(ev_o[i]):int(ev_o[i + 1])].tolist(), skip_special_tokens=True) for i in range(len(ev_o) - 1)]

    # 3c. held_myth (375 Odyssey + Phantastes passages)
    myth_ev_rows = [json.loads(l) for l in open(E262_DIR / "data" / "myth_eval.jsonl") if l.strip()]
    myth_texts = [r["text"] for r in myth_ev_rows]

    # 3d. modern_study_written (400 eval_passages.jsonl items3_mech)
    ev_plato = [json.loads(l) for l in open(PLATO_DIR / "eval_passages.jsonl") if l.strip()]
    mod_texts = [r["text"] for r in ev_plato if r["domain"] == "items3_mech"]

    # 3e. modern_natural_prose (300 BBC News Dec 2024 articles, if cached)
    nat_p = OUT_CACHE / "modern_natural_prose_bbc2024_12.jsonl"
    nat_texts = [json.loads(l)["text"] for l in open(nat_p) if l.strip()] if nat_p.exists() else []

    # 3f. brand_new_unfamiliar (40 Exp 262b stories)
    bn_texts = list(rac.BRAND_NEW_MYTHS)

    held_map = {
        "wikitext2": wt_arts,
        "code_eval": code_texts,
        "held_myth": myth_texts,
        "modern_study_written": mod_texts,
        "brand_new_unfamiliar": bn_texts,
    }
    if nat_texts:
        held_map["modern_natural_prose"] = nat_texts

    leak_audit = run_leak_audit([r["text"] for r in a4_rows], held_map)
    leak_audit["brand_new_myths_sha256"] = bn_sha
    if nat_p.exists():
        leak_audit["modern_natural_prose_source"] = "RealTimeData/bbc_news_alltime config=2024-12 (300 BBC News articles, Dec 2024)"
        leak_audit["modern_natural_prose_sha256"] = hashlib.sha256(nat_p.read_bytes()).hexdigest()[:16]
    leak_p = V4_DIR / "phase_a_stage1_leak_audit.json"
    leak_p.write_text(json.dumps(leak_audit, indent=2))
    print(f"[LEAK] Saved {leak_p}", flush=True)

    # 4. Exact All-4 canon boundaries & single-teacher `mistral7b` 256-dim PCA (1-to-1 with All-4!)
    q_enc = lambda s: tok.encode(s, add_special_tokens=False)
    w_tr = e264.stratify_balanced([json.loads(l) for l in open(E264_DIR / "data" / "world_myth_train.jsonl") if l.strip()], per_work=100)
    en_tr = [json.loads(l) for l in open(E265_DIR / "data" / "bible_en_train.jsonl") if l.strip()]
    he_tr = [json.loads(l) for l in open(E265_DIR / "data" / "torah_he_train.jsonl") if l.strip()]
    lg_tr = [json.loads(l) for l in open(E266_DIR / "data" / "logic_train.jsonl") if l.strip()]

    all_keys = ["gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b"]
    raw_wm = {k: np.load(E264_DIR / "cache" / f"raw_world_myth_{k}.npz") for k in all_keys}
    raw_tb = {k: np.load(E265_DIR / "cache" / f"raw_torah_bible_{k}.npz") for k in all_keys}
    raw_lg = {k: np.load(E266_DIR / "cache" / f"raw_logic_jung_{k}.npz") for k in all_keys}

    def get_keep_mask(rows, raw_d, pfx):
        keep, ids_l, pts_l = [], [], []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw_d[k][f"{pfx}_ok"][i]) and int(raw_d[k][f"{pfx}_cnt"][i]) == ns for k in all_keys)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ok = ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns)
            keep.append(ok)
            if ok:
                ids_l.extend(q_ids); pts_l.extend(q_pts)
        return np.array(keep, dtype=bool), np.array(ids_l, dtype=np.int32), np.array(pts_l, dtype=np.int32)

    k_wm, id_wm, pt_wm = get_keep_mask(w_tr, raw_wm, "tr")
    k_en, id_en, pt_en = get_keep_mask(en_tr, raw_tb, "en_tr")
    k_he, id_he, pt_he = get_keep_mask(he_tr, raw_tb, "he_tr")
    k_lg, id_lg, pt_lg = get_keep_mask(lg_tr, raw_lg, "tr")
    assert np.array_equal(np.concatenate([id_wm, id_en, id_he, id_lg]), d_all4["tr_ids_flat"]), "tr_ids_flat MISMATCH!"
    assert np.array_equal(np.concatenate([pt_wm, pt_en, pt_he, pt_lg]), d_all4["tr_pts_flat"]), "tr_pts_flat MISMATCH!"
    print("[ALIGN] Verified BIT-EXACT 1-to-1 alignment with targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz!", flush=True)

    n_wm, n_en, n_he, n_lg = int(k_wm.sum()), int(k_en.sum()), int(k_he.sum()), int(k_lg.sum())
    assert n_wm + n_en + n_he + n_lg == n_pass, f"Count mismatch: {n_wm}+{n_en}+{n_he}+{n_lg} != {n_pass}"
    passage_canon_id = np.concatenate([
        np.full(n_wm, 0, dtype=np.int32),
        np.full(n_en, 1, dtype=np.int32),
        np.full(n_he, 2, dtype=np.int32),
        np.full(n_lg, 3, dtype=np.int32),
    ])
    pts_off = d_all4["tr_pts_off"]
    pt_canon_id = np.zeros(n_pts, dtype=np.int32)
    pt_pos_idx = np.zeros(n_pts, dtype=np.int32)
    for pi in range(n_pass):
        a, b = int(pts_off[pi]), int(pts_off[pi + 1])
        pt_canon_id[a:b] = passage_canon_id[pi]
        pt_pos_idx[a:b] = np.arange(b - a, dtype=np.int32)
    print(f"[CANONS] wm={n_wm} en={n_en} he={n_he} lg={n_lg} | unique (canon,pos)={(len(set(zip(pt_canon_id.tolist(), pt_pos_idx.tolist()))))}", flush=True)

    # Single-teacher Tier 1 targets: `mistral7b` (#1 blind r2 on myth: 0.52645) AND `llama31_8b` (#1 on code: 0.63-0.69)!
    pack = {
        "passage_canon_id": passage_canon_id,
        "pt_canon_id": pt_canon_id,
        "pt_pos_idx": pt_pos_idx,
        "canon_names": np.array(["world_myth", "bible_en", "torah_he", "formal_logic"]),
    }
    for tname in ("mistral7b", "llama31_8b"):
        for dep in (30, 50, 70, 85):
            Xtr = np.concatenate([
                cl._slice_keep(raw_wm[tname][f"tr_pts_{dep}"], raw_wm[tname]["tr_cnt"], raw_wm[tname]["tr_ok"], k_wm),
                cl._slice_keep(raw_tb[tname][f"en_tr_pts_{dep}"], raw_tb[tname]["en_tr_cnt"], raw_tb[tname]["en_tr_ok"], k_en),
                cl._slice_keep(raw_tb[tname][f"he_tr_pts_{dep}"], raw_tb[tname]["he_tr_cnt"], raw_tb[tname]["he_tr_ok"], k_he),
                cl._slice_keep(raw_lg[tname][f"tr_pts_{dep}"], raw_lg[tname]["tr_cnt"], raw_lg[tname]["tr_ok"], k_lg),
            ], axis=0)
            assert Xtr.shape[0] == n_pts, f"Shape mismatch at dep {dep}: {Xtr.shape[0]} vs {n_pts}"
            Ztr, _, var_exp = cl.pca_project(Xtr, Xtr[:10], d_out=256)
            Ztr = ((Ztr - Ztr.mean(axis=0, keepdims=True)) / (Ztr.std(axis=0, keepdims=True) + 1e-6)).astype(np.float32)
            pack[f"single_{tname}_{dep}_tr"] = Ztr
            print(f"[SINGLE:{tname:10s} d={dep}] shape={Ztr.shape} pca_var_exp={var_exp:.4f} std={Ztr.std(0).mean():.4f}", flush=True)

    # 5. Lexical TF-IDF -> 256-dim z-scored targets
    lex256, lex_V = build_tfidf_svd_256(d_all4["tr_ids_flat"], d_all4["tr_ids_off"], d_all4["tr_pts_flat"], d_all4["tr_pts_off"])
    for dep in (30, 50, 70, 85):
        pack[f"lexical_tfidf256_{dep}_tr"] = lex256

    # 6. General-text vs. Canon token frequency counts (for Stage 1 #3 frequency deciles & domain-word ratio)
    vocab_n = max(len(tok), 152000)
    canon_cnt = np.bincount(d_all4["tr_ids_flat"].astype(np.int64), minlength=vocab_n).astype(np.int64)
    gen_ids = []
    for t in wt_arts + mod_texts:
        gen_ids.extend(tok.encode(t, add_special_tokens=False))
    # Also include Exp 258 train code tokens for general tech/code frequency coverage
    tr_cf = d_c["tr_ids_flat"].astype(np.int64)
    gen_cnt = np.bincount(np.concatenate([np.array(gen_ids, dtype=np.int64), tr_cf]), minlength=vocab_n).astype(np.int64)
    pack["canon_tok_counts"] = canon_cnt
    pack["gen_tok_counts"] = gen_cnt

    out_npz = OUT_CACHE / "all4_phase_a_isolation_aux.npz"
    np.savez(out_npz, **pack)
    print(f"[PREP] ALL DONE in {time.time()-t0:.1f}s! Saved {out_npz} ({out_npz.stat().st_size/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
