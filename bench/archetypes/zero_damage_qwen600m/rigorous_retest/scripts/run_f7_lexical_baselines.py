"""Referee F7 Lexical, Verse-Length, Position & Full-Condition Reporting Audit (Pure CPU, ~10s)."""
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
SYS1 = ROOT.parent
JPL_REPO = SYS1 / "jung-plato-lattice"


def tfidf_matrix(texts, char_ngrams=None):
    docs, df = [], Counter()
    for t in texts:
        tl = t.lower()
        if char_ngrams:
            n_lo, n_hi = char_ngrams
            toks = [tl[i:i+n] for n in range(n_lo, n_hi+1) for i in range(max(0, len(tl)-n+1))]
        else:
            ws = re.findall(r"[a-z0-9\u0590-\u05ff]+", tl)
            toks = ws + [f"{ws[i]}_{ws[i+1]}" for i in range(len(ws)-1)]
        c = Counter(toks)
        docs.append(c)
        for k in c:
            df[k] += 1
    vocab = {k: i for i, (k, _) in enumerate(df.items())}
    N = len(texts)
    X = np.zeros((N, len(vocab)), dtype=np.float32)
    for i, c in enumerate(docs):
        for k, cnt in c.items():
            X[i, vocab[k]] = (1.0 + math.log(cnt)) * math.log((N + 1.0) / (df[k] + 1.0) + 1.0)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def run_f7_archetypes_lexical():
    sys.path.insert(0, str(JPL_REPO / "bench" / "archetypes"))
    import items as arch_items

    out = {}
    for set_name, rows in (("SetA_Mythic_30", arch_items.A), ("SetB_Causal_30", arch_items.B)):
        texts = [x for _, _, anc, tru, srf in rows for x in (anc, tru, srf)]
        res_set = {}
        for mode, cg in (("tfidf_word_1_2gram", None), ("tfidf_char_3_5gram", (3, 5))):
            X = tfidf_matrix(texts, char_ngrams=cg)
            margins = [float(np.dot(X[3*i], X[3*i+1]) - np.dot(X[3*i], X[3*i+2])) for i in range(len(rows))]
            hits = sum(1 for m in margins if m > 0)
            res_set[mode] = {"hits": hits, "total": len(rows), "acc": round(hits / len(rows), 4), "mean_margin": round(float(np.mean(margins)), 4)}
        out[set_name] = res_set
    return out


def run_f7_hebrew_english_baselines():
    e265 = SYS1 / "exp265_torah_bible_myth" / "data"
    he_rows = {r["id"]: r for r in (json.loads(l) for l in open(e265 / "torah_he_eval.jsonl") if l.strip())}
    en_rows = [json.loads(l) for l in open(e265 / "bible_en_eval.jsonl") if l.strip()]
    he_segs, en_segs, pos_idx = [], [], []
    for er in en_rows:
        hid = er.get("parallel_he_id")
        if hid and hid in he_rows and len(he_rows[hid]["segs"]) == len(er["segs"]):
            for si, (hs, es) in enumerate(zip(he_rows[hid]["segs"], er["segs"])):
                he_segs.append(hs); en_segs.append(es); pos_idx.append(si)
    N = len(he_segs)
    hl = np.array([len(s) for s in he_segs], float)
    el = np.array([len(s) for s in en_segs], float)
    hw = np.array([len(s.split()) for s in he_segs], float)
    ew = np.array([len(s.split()) for s in en_segs], float)
    pi = np.array(pos_idx, float)
    z = lambda x: ((x - x.mean()) / (x.std() + 1e-8))[:, None]

    def eval_nn(A, B):
        ord_ = np.argsort(np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1), axis=1)
        idx = np.arange(len(A))
        return {"top1": round(float(np.mean(ord_[:, 0] == idx)), 4),
                "top5": round(float(np.mean([idx[i] in ord_[i, :5] for i in range(len(A))])), 4)}

    return {
        "n_parallel_verses": N,
        "random_chance_top1": round(1.0 / N, 5),
        "char_len_nn": eval_nn(z(hl), z(el)),
        "char_len_pearson_r": round(float(np.corrcoef(hl, el)[0, 1]), 4),
        "word_count_nn": eval_nn(z(hw), z(ew)),
        "word_count_pearson_r": round(float(np.corrcoef(hw, ew)[0, 1]), 4),
        "char_and_word_2d_nn": eval_nn(np.hstack([z(hl), z(hw)]), np.hstack([z(el), z(ew)])),
        "char_word_and_within_passage_pos_3d_nn": eval_nn(
            np.hstack([z(hl), z(hw), z(pi) * 5.0]), np.hstack([z(el), z(ew), z(pi) * 5.0])
        ),
        "shared_nonspace_chars": sorted(c for c in (set("".join(he_segs)) & set("".join(en_segs))) if not c.isspace()),
        "jpl_5fam_70pct_reported": {"top1": 0.6488, "top5": 0.8409},
    }


def main():
    v4 = JPL_REPO / "bench/archetypes/zero_damage_qwen600m/rigorous_retest/v4_reasoning_unlock"
    e266 = json.loads((v4 / "formal_logic_and_jung_5fam_report.json").read_text())
    e265 = json.loads((v4 / "torah_bible_myth_platonic_shape_report.json").read_text())
    e262b = json.loads((v4.parent / "exp262b_antimem_cross_myth_report.json").read_text())
    out = {
        "f7_archetypes_lexical_baselines": run_f7_archetypes_lexical(),
        "f7_hebrew_english_length_and_pos_baselines": run_f7_hebrew_english_baselines(),
        "f7_archetypes_all_12cells_jpl": e266["jung_archetype_5fam"],
        "f7_exp265_hebrew_r2_and_top1": {
            dep: {
                "GPA_5F_r2": dv["GPA_5Fam"]["mean_r2_frob"], "GPA_5F_top1": dv["GPA_5Fam"]["mean_top1"],
                "GCCA_5F_r2": dv["GCCA_5Fam"]["mean_r2_frob"], "GCCA_5F_top1": dv["GCCA_5Fam"]["mean_top1"],
            }
            for dep, dv in e265["torah_hebrew_separate"]["by_depth"].items()
        },
        "f7_exp262b_full_r2_and_top1": e262b["by_depth"],
    }
    for p in (ROOT / "referee_f7_baselines_report.json", v4 / "referee_f7_baselines_report.json"):
        p.write_text(json.dumps(out, indent=2))
    print("SAVED referee_f7_baselines_report.json cleanly!")


if __name__ == "__main__":
    main()
