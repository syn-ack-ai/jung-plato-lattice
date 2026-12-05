r"""Exploratory Item 57 & Item 61 — Token-Level & Content-Word Mutual Alignment Score (MAS, Lee et al. 2025, arXiv 2511.20344) on ARN (Forward Passes Only; Zero Training; Zero ARN Text Stored).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Item 57a–57e + Item 61a–61e pre-teacher amendment labelled
"added after the student preview, before any teacher MAS number"; committed strictly BEFORE `--phase teachers-mlx` runs).

Protocol:
  - (57a) Token-level MAS: encode each unique ARN story alone (Spec 8b BOS convention; token 0 strictly
          excluded `h[1:]`). At each depth (`emb` [embedding output before layer 0], `30/50/70/85%`), L2-normalise
          token states, compute cosine matrix `C = Q @ K.T`, count mutual nearest-neighbour pairs `(i, j)` where
          `argmax_j C[i, j] == j` AND `argmax_i C[i, j] == i`, divide by `min(len_q, len_c)`.
          `Relative MAS = MAS(query, analogy) - MAS(query, distractor)`.
  - (61b) Content-word MAS variant ("added after the student preview, before any teacher MAS number"):
          pool token states to non-punctuation words by exact tokenizer char offsets (mean over each word's
          overlapping `tok_idx >= 1` tokens), drop pure-punctuation words AND the 100 words with the highest
          document frequency across all unique ARN stories (fixed from data, saved as SHA-256 digest ONLY),
          L2-normalise pooled word states, and compute MAS identically. Report EVERY cell for BOTH versions
          side by side.
  - (61c) Pre-stated positive control at `emb` per (model, version):
          `far_vs_near (all)` hit rate < 50% (10k bootstrap 95% CI upper < 0.50) AND `near_vs_far (all)`
          hit rate > 50% (10k bootstrap 95% CI lower > 0.50). A version failing this for a model is marked
          `"insensitive for this model"` and its mid-layer cells are not read.
  - (57d / 61d) ONE REGISTERED PRIMARY CELL: `token_level`, `far_vs_near`, `clean` (`n = 98`), `50%` depth (`d50`),
          reported whatever happens; if `token_level` fails `61c` and `content_word` passes `61c`, state so plainly
          and report the `content_word` primary cell (`far_vs_near`, `clean`, `d50`) as the secondary result.
          Every other cell is descriptive.
  - (61e) Report exact tie share (`|rel_mas| <= 1e-12`) per cell, and the share of mutual pairs that are the
          same lower-cased word per depth.
  - (57e) Zero ARN text stored in git, JSON, or logs; outside-git cache holds numeric arrays & digests only.
"""
import argparse
from collections import Counter
import gc
import hashlib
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

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_test_r1_rep_arn_cuda_mlx as r1  # noqa: E402

PARTITIONS = ("near_vs_far", "near_vs_near", "far_vs_far", "far_vs_near")
DEPTH_TAGS = ("emb", "d30", "d50", "d70", "d85")
VERSIONS = ("token_level", "content_word")
STUDENT_DEPTH_BLOCKS = {"d30": 8, "d50": 14, "d70": 19, "d85": 23}
MODEL_ID_STUDENT = "Qwen/Qwen3-0.6B"
WORD_SPAN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*")
WORD_RE = re.compile(r"[a-z0-9]+")
TIE_EPS = 1e-12


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _dedup_stories(triples: list):
    """Map every unique story string in ARN triples to an integer index (encode each unique story ONCE)."""
    text_to_idx = {}
    uniq_texts = []
    q_idx, a_idx, d_idx = [], [], []
    for t in triples:
        for key, out_list in (("query", q_idx), ("analogy", a_idx), ("distractor", d_idx)):
            txt = t[key]
            idx = text_to_idx.get(txt)
            if idx is None:
                idx = len(uniq_texts)
                text_to_idx[txt] = idx
                uniq_texts.append(txt)
            out_list.append(idx)
    return uniq_texts, np.array(q_idx, dtype=np.int32), np.array(a_idx, dtype=np.int32), np.array(d_idx, dtype=np.int32)


def _build_top100_df_stopwords(uniq_texts: list):
    """Item 61b: Fixed top-100 highest document-frequency non-punctuation words across all unique ARN stories.
    Returns (stopword_set, metadata_digest_only) — ZERO words ever written to JSON or logs."""
    df = Counter()
    for txt in uniq_texts:
        words = {m.group(0).lower() for m in WORD_SPAN_RE.finditer(txt)}
        for w in words:
            df[w] += 1
    ordered = sorted(df.items(), key=lambda kv: (-kv[1], kv[0]))
    top100 = ordered[:100]
    sw_list = [w for w, _ in top100]
    sw_sha = hashlib.sha256("\n".join(sw_list).encode("utf-8")).hexdigest()
    meta = {
        "n_unique_stories": int(len(uniq_texts)),
        "n_vocab_words": int(len(df)),
        "n_stopwords_dropped": int(len(sw_list)),
        "max_df_in_top100": int(top100[0][1]) if top100 else 0,
        "min_df_in_top100": int(top100[-1][1]) if top100 else 0,
        "top100_list_sha256": sw_sha,
    }
    return set(sw_list), meta


def _prepare_story_token_and_word_maps(txt: str, hf_tok, bos_id, stopwords: set):
    """Tokenise a standalone story under Spec 8b BOS convention with exact char offsets, returning:
      - ids: list[int] (BOS prepended if bos_id defined)
      - tok_word_labels: list[str] of length len(ids)-1 (for tok_idx >= 1; lower-cased word overlapping token, "" if punct)
      - cw_groups: list[tuple[list[int], str]] of (list of 0-based indices into h[1:], lower-cased content word)
    """
    enc = hf_tok(txt, add_special_tokens=True, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    offs = list(enc["offset_mapping"])
    began_bos = False
    if bos_id is not None:
        if len(ids) == 0 or int(ids[0]) != int(bos_id):
            ids = [int(bos_id)] + ids
            offs = [(0, 0)] + offs
        began_bos = (int(ids[0]) == int(bos_id))

    # Extract all non-punctuation word spans (cs, ce, lower_word)
    word_spans = [(m.start(), m.end(), m.group(0).lower()) for m in WORD_SPAN_RE.finditer(txt)]

    # Per-token word label for token_level (tok_idx >= 1 -> shifted index ti - 1)
    n_kept = len(ids) - 1
    tok_word_labels = [""] * n_kept
    for ti in range(1, len(ids)):
        ts, te = int(offs[ti][0]), int(offs[ti][1])
        if te <= ts:
            continue
        best_w = ""
        best_ov = 0
        for cs, ce, wl in word_spans:
            ov = min(te, ce) - max(ts, cs)
            if ov > best_ov:
                best_ov = ov
                best_w = wl
        tok_word_labels[ti - 1] = best_w

    # Content-word token groups (tok_idx >= 1 overlapping each non-stopword span)
    cw_groups = []
    for cs, ce, wl in word_spans:
        if wl in stopwords:
            continue
        t_idxs = []
        for ti in range(1, len(ids)):
            ts, te = int(offs[ti][0]), int(offs[ti][1])
            if te > cs and ts < ce:
                t_idxs.append(ti - 1)  # 0-based index into h[1:]
        if t_idxs:
            cw_groups.append((t_idxs, wl))

    return ids, began_bos, tok_word_labels, cw_groups


def _mas_and_same_word_pair(Q: np.ndarray, K: np.ndarray, lbl_q: list, lbl_k: list) -> tuple:
    """Exact MAS (Lee et al. 2025) AND exact share of mutual pairs that are the same lower-cased word (Item 61e)."""
    Lq, Lk = int(Q.shape[0]), int(K.shape[0])
    if Lq == 0 or Lk == 0:
        return 0.0, 0.0, 0
    C = Q.astype(np.float32) @ K.astype(np.float32).T
    row_best = np.argmax(C, axis=1)
    col_best = np.argmax(C, axis=0)
    qi_idx = np.nonzero(col_best[row_best] == np.arange(Lq))[0]
    n_mut = int(len(qi_idx))
    mas = float(n_mut) / float(min(Lq, Lk))
    if n_mut == 0:
        return mas, 0.0, 0
    kj_idx = row_best[qi_idx]
    n_same = 0
    for ii, jj in zip(qi_idx.tolist(), kj_idx.tolist()):
        wq = lbl_q[ii]
        if wq and wq == lbl_k[jj]:
            n_same += 1
    return mas, float(n_same) / float(n_mut), n_mut


def _compute_both_mas_for_triples(
    tok_states_by_depth: dict,
    cw_states_by_depth: dict,
    tok_labels: list,
    cw_labels: list,
    q_idx: np.ndarray,
    a_idx: np.ndarray,
    d_idx: np.ndarray,
) -> dict:
    """Compute exact (N, 5) arrays for BOTH `token_level` and `content_word` versions (MAS + same-word share + n_mut)."""
    n = len(q_idx)
    out = {}
    for ver, st_map, lbls in (
        ("token_level", tok_states_by_depth, tok_labels),
        ("content_word", cw_states_by_depth, cw_labels),
    ):
        mas_qa = np.zeros((n, len(DEPTH_TAGS)), dtype=np.float32)
        mas_qd = np.zeros((n, len(DEPTH_TAGS)), dtype=np.float32)
        sw_qa = np.zeros((n, len(DEPTH_TAGS)), dtype=np.float32)
        sw_qd = np.zeros((n, len(DEPTH_TAGS)), dtype=np.float32)
        nm_qa = np.zeros((n, len(DEPTH_TAGS)), dtype=np.int32)
        nm_qd = np.zeros((n, len(DEPTH_TAGS)), dtype=np.int32)
        for di, dtg in enumerate(DEPTH_TAGS):
            st = st_map[dtg]
            for i in range(n):
                qi, ai, dd = int(q_idx[i]), int(a_idx[i]), int(d_idx[i])
                m_a, s_a, n_a = _mas_and_same_word_pair(st[qi], st[ai], lbls[qi], lbls[ai])
                m_d, s_d, n_d = _mas_and_same_word_pair(st[qi], st[dd], lbls[qi], lbls[dd])
                mas_qa[i, di], sw_qa[i, di], nm_qa[i, di] = m_a, s_a, n_a
                mas_qd[i, di], sw_qd[i, di], nm_qd[i, di] = m_d, s_d, n_d
        out[ver] = {
            "mas_qa": mas_qa,
            "mas_qd": mas_qd,
            "sw_qa": sw_qa,
            "sw_qd": sw_qd,
            "nm_qa": nm_qa,
            "nm_qd": nm_qd,
        }
    return out


def _pool_content_words(h_excl0: np.ndarray, cw_groups: list) -> np.ndarray:
    """Mean-pool unnormalised h[1:] over each content word's overlapping tokens, then L2-normalise."""
    if not cw_groups:
        return np.zeros((0, h_excl0.shape[1]), dtype=np.float16)
    D = h_excl0.shape[1]
    out = np.empty((len(cw_groups), D), dtype=np.float32)
    for wi, (t_idxs, _wl) in enumerate(cw_groups):
        if len(t_idxs) == 1:
            v = h_excl0[t_idxs[0]]
        else:
            v = h_excl0[t_idxs].mean(axis=0)
        out[wi] = v
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    out = out / np.maximum(1e-12, norms)
    return out.astype(np.float16)


def _phase_teachers_mlx(args):
    """Mac MLX forward passes ONLY for gemma4_31b, qwen38_27b, llama31_8b (BOTH token_level & content_word MAS)."""
    import mlx.core as mx
    from mlx_lm import load as mlx_load

    for p in (str(SYS_ROOT / "exp258_code_lattice"), str(SYS_ROOT / "exp264_world_myth_jung")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import extract_and_align_code_lattice as cl  # noqa: E402
    import extract_world_myth_5fam_mlx as e264  # noqa: E402

    triples, arn_meta = r1.load_arn_csv(args.arn_csv)
    uniq_texts, q_idx, a_idx, d_idx = _dedup_stories(triples)
    stopwords, sw_meta = _build_top100_df_stopwords(uniq_texts)
    print(f"[ITEM57/61:MLX] {len(triples)} ARN triples ({len(uniq_texts)} unique stories) | top100 DF stopwords sha={sw_meta['top100_list_sha256'][:16]}", flush=True)

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    out_npz = args.cache_dir / "mas_teachers_mlx.npz"
    save_pack = {
        "ids": np.array([t["id"] for t in triples], dtype=object),
        "depth_tags": np.array(list(DEPTH_TAGS), dtype=object),
    }
    meta_models = {}

    for mname in ("gemma4_31b", "qwen38_27b", "llama31_8b"):
        t0 = time.time()
        mpath = e264.MODEL_SPECS[mname]
        print(f"\n[ITEM57/61:MLX] Loading {mname} ({mpath})...", flush=True)
        model, tok = mlx_load(mpath)
        hf_tok = getattr(tok, "_tokenizer", tok)
        bos_id = getattr(hf_tok, "bos_token_id", None)

        layers = cl._find_layers(model)
        n_layers = len(layers)
        layer_ids = {id(blk) for blk in layers}
        tag_to_v = {
            f"d{dp}": max(1, min(n_layers - 2, int(round((dp / 100.0) * (n_layers - 1)))))
            for dp in (30, 50, 70, 85)
        }
        v_to_tags = {}
        for tg, vi in tag_to_v.items():
            v_to_tags.setdefault(vi, []).append(tg)

        rec_buf = {}
        visit_ctr = [0]
        patched_classes = {}
        for blk in layers:
            cls = type(blk)
            if cls not in patched_classes:
                orig_fn = cls.__call__
                patched_classes[cls] = orig_fn

                def _make_hk(fn):
                    def _hk(self, *a, **k):
                        is_mine = id(self) in layer_ids
                        vi = visit_ctr[0] if is_mine else -1
                        if is_mine and vi == 0:
                            x_in = a[0] if len(a) > 0 else k.get("x")
                            rec_buf["emb"] = x_in[0]
                        out = fn(self, *a, **k)
                        if is_mine:
                            visit_ctr[0] = vi + 1
                            tgs = v_to_tags.get(vi)
                            if tgs:
                                h = out[0] if isinstance(out, tuple) else out
                                h0 = h[0]
                                for tg in tgs:
                                    rec_buf[tg] = h0
                        return out
                    return _hk

                cls.__call__ = _make_hk(orig_fn)

        tok_states = {dtg: [None] * len(uniq_texts) for dtg in DEPTH_TAGS}
        cw_states = {dtg: [None] * len(uniq_texts) for dtg in DEPTH_TAGS}
        tok_labels = [None] * len(uniq_texts)
        cw_labels = [None] * len(uniq_texts)
        first_toks = set()
        n_began_bos = 0
        min_tok_excl0 = 10**9
        min_cw = 10**9
        cw_lens = []

        try:
            for si, txt in enumerate(uniq_texts):
                ids, b_bos, t_lbls, cw_grps = _prepare_story_token_and_word_maps(txt, hf_tok, bos_id, stopwords)
                first_toks.add(int(ids[0]))
                if b_bos:
                    n_began_bos += 1
                tok_labels[si] = t_lbls
                cw_labels[si] = [wl for _, wl in cw_grps]
                cw_lens.append(len(cw_grps))
                min_cw = min(min_cw, len(cw_grps))

                visit_ctr[0] = 0
                rec_buf.clear()
                _ = model(mx.array([ids], dtype=mx.int32))
                assert visit_ctr[0] == n_layers, f"Visit count mismatch on {mname}: {visit_ctr[0]} vs {n_layers}"
                mx.eval(*[rec_buf[dtg] for dtg in DEPTH_TAGS])

                for dtg in DEPTH_TAGS:
                    arr = np.asarray(rec_buf[dtg].astype(mx.float32), dtype=np.float32)
                    assert arr.shape[0] == len(ids) and np.all(np.isfinite(arr))
                    arr_ex0 = arr[1:]  # Token 0 strictly excluded!
                    min_tok_excl0 = min(min_tok_excl0, arr_ex0.shape[0])
                    cw_states[dtg][si] = _pool_content_words(arr_ex0, cw_grps)
                    norms = np.linalg.norm(arr_ex0, axis=1, keepdims=True)
                    tok_states[dtg][si] = (arr_ex0 / np.maximum(1e-12, norms)).astype(np.float16)

                if (si + 1) % 500 == 0 or (si + 1) == len(uniq_texts):
                    print(f"  [{mname}] encoded {si+1}/{len(uniq_texts)} stories ({time.time()-t0:.1f}s)", flush=True)
        finally:
            for cls, orig_fn in patched_classes.items():
                cls.__call__ = orig_fn
            del model, tok
            mx.clear_cache()
            gc.collect()

        if bos_id is not None and n_began_bos < len(uniq_texts):
            raise RuntimeError(
                f"Item 84f BOS gate FAILED on {mname}: bos_token_id={bos_id}, "
                f"n_texts_began_with_bos={n_began_bos}/{len(uniq_texts)} (<100%)"
            )
        print(
            f"  [84f BOS {mname}] tokenizer_bos_token_id={bos_id} | "
            f"n_texts_began_with_bos={n_began_bos} | n_texts={len(uniq_texts)}",
            flush=True,
        )

        t_mas = time.time()
        res_v = _compute_both_mas_for_triples(tok_states, cw_states, tok_labels, cw_labels, q_idx, a_idx, d_idx)
        del tok_states, cw_states
        gc.collect()

        for ver in VERSIONS:
            for k_arr, arr_v in res_v[ver].items():
                save_pack[f"{mname}__{ver}__{k_arr}"] = arr_v

        meta_models[mname] = {
            "n_layers": int(n_layers),
            "depth_layer_map": {"emb": "layer0_input", **tag_to_v},
            "tokenizer_bos_token_id": int(bos_id) if bos_id is not None else None,
            "n_texts_began_with_bos": int(n_began_bos),
            "n_texts": int(len(uniq_texts)),
            "n_unique_first_token_ids": int(len(first_toks)),
            "first_token_id_if_unique": next(iter(first_toks)) if len(first_toks) == 1 else None,
            "began_with_bos_all": bool(bos_id is not None and n_began_bos == len(uniq_texts)),
            "bos_84f_gate_passed": True,
            "min_story_tokens_excl_tok0": int(min_tok_excl0),
            "min_story_content_words": int(min_cw),
            "mean_story_content_words": round(float(np.mean(cw_lens)), 2),
            "elapsed_sec": round(time.time() - t0, 1),
            "mas_compute_sec": round(time.time() - t_mas, 2),
        }
        tk_r = res_v["token_level"]["mas_qa"] - res_v["token_level"]["mas_qd"]
        cw_r = res_v["content_word"]["mas_qa"] - res_v["content_word"]["mas_qd"]
        print(
            f"[ITEM57/61:MLX {mname} DONE] tok(emb/d50)={float((tk_r[:,0]>TIE_EPS).mean()):.4f}/{float((tk_r[:,2]>TIE_EPS).mean()):.4f} | "
            f"cw(emb/d50)={float((cw_r[:,0]>TIE_EPS).mean()):.4f}/{float((cw_r[:,2]>TIE_EPS).mean()):.4f} ({meta_models[mname]['elapsed_sec']}s)",
            flush=True,
        )

    save_pack["meta_json"] = np.array(json.dumps({"arn_meta": arn_meta, "stopwords_meta": sw_meta, "models": meta_models}))
    np.savez(out_npz, **save_pack)
    print(f"[ITEM57/61:MLX SAVED] -> {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB)", flush=True)


def _phase_student_gpu(args):
    """CUDA FP32 forward passes ONLY for base_student, pure_jpl_s101, pure_shuf_s101 (BOTH token_level & content_word)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import run_phase_a_isolation_stage1_cuda as s1  # noqa: E402

    triples, arn_meta = r1.load_arn_csv(args.arn_csv)
    uniq_texts, q_idx, a_idx, d_idx = _dedup_stories(triples)
    stopwords, sw_meta = _build_top100_df_stopwords(uniq_texts)
    print(f"[ITEM57/61:GPU] {len(triples)} ARN triples ({len(uniq_texts)} unique stories) | top100 DF stopwords sha={sw_meta['top100_list_sha256'][:16]}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[ITEM57/61:GPU] Device={dev} ({gpu_name}) | Loading {MODEL_ID_STUDENT} in exact FP32...", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID_STUDENT)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    bos_id = getattr(tok, "bos_token_id", None)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID_STUDENT, dtype=torch.float32).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    seqs = []
    tok_labels = []
    cw_groups_all = []
    cw_labels = []
    n_began_bos = 0
    for txt in uniq_texts:
        ids, b_bos, t_lbls, cw_grps = _prepare_story_token_and_word_maps(txt, tok, bos_id, stopwords)
        if b_bos:
            n_began_bos += 1
        seqs.append(ids)
        tok_labels.append(t_lbls)
        cw_groups_all.append(cw_grps)
        cw_labels.append([wl for _, wl in cw_grps])

    guard_seqs = [seqs[i][:128] for i in range(min(4, len(seqs)))]
    guard_tuple = s1.capture_unwrapped_guard_logits(model, guard_seqs, pad_id, dev)

    def _run_current_model(tag_name: str, toggle_diff: float):
        t0 = time.time()
        tok_states = {dtg: [None] * len(seqs) for dtg in DEPTH_TAGS}
        cw_states = {dtg: [None] * len(seqs) for dtg in DEPTH_TAGS}
        bs = args.batch_size
        with torch.no_grad():
            for st in range(0, len(seqs), bs):
                batch = seqs[st : st + bs]
                B = len(batch)
                mx_l = max(len(x) for x in batch)
                inp = torch.full((B, mx_l), pad_id, dtype=torch.long, device=dev)
                am = torch.zeros((B, mx_l), dtype=torch.long, device=dev)
                for bi, s in enumerate(batch):
                    inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                    am[bi, : len(s)] = 1
                out = model.model(input_ids=inp, attention_mask=am, output_hidden_states=True)
                hs_map = {
                    "emb": out.hidden_states[0],
                    "d30": out.hidden_states[STUDENT_DEPTH_BLOCKS["d30"] + 1],
                    "d50": out.hidden_states[STUDENT_DEPTH_BLOCKS["d50"] + 1],
                    "d70": out.hidden_states[STUDENT_DEPTH_BLOCKS["d70"] + 1],
                    "d85": out.hidden_states[STUDENT_DEPTH_BLOCKS["d85"] + 1],
                }
                for dtg in DEPTH_TAGS:
                    t_hs = hs_map[dtg].cpu().numpy()
                    for bi, s in enumerate(batch):
                        si = st + bi
                        arr_ex0 = t_hs[bi, 1 : len(s), :]  # Token 0 strictly excluded!
                        assert np.all(np.isfinite(arr_ex0))
                        cw_states[dtg][si] = _pool_content_words(arr_ex0, cw_groups_all[si])
                        norms = np.linalg.norm(arr_ex0, axis=1, keepdims=True)
                        tok_states[dtg][si] = (arr_ex0 / np.maximum(1e-12, norms)).astype(np.float16)

        res_v = _compute_both_mas_for_triples(tok_states, cw_states, tok_labels, cw_labels, q_idx, a_idx, d_idx)
        del tok_states, cw_states
        gc.collect()
        elapsed = round(time.time() - t0, 1)
        tk_r = res_v["token_level"]["mas_qa"] - res_v["token_level"]["mas_qd"]
        cw_r = res_v["content_word"]["mas_qa"] - res_v["content_word"]["mas_qd"]
        print(
            f"[ITEM57/61:GPU {tag_name} DONE] toggle={toggle_diff:.2e} | "
            f"tok(emb/d50)={float((tk_r[:,0]>TIE_EPS).mean()):.4f}/{float((tk_r[:,2]>TIE_EPS).mean()):.4f} | "
            f"cw(emb/d50)={float((cw_r[:,0]>TIE_EPS).mean()):.4f}/{float((cw_r[:,2]>TIE_EPS).mean()):.4f} ({elapsed}s)",
            flush=True,
        )
        return res_v, {
            "gpu_name": gpu_name,
            "dtype": "float32",
            "toggle_guard_max_abs_diff": float(f"{toggle_diff:.3e}"),
            "depth_block_map": {"emb": "embed_tokens", **STUDENT_DEPTH_BLOCKS},
            "tokenizer_bos_token_id": int(bos_id) if bos_id is not None else None,
            "began_with_bos_all": bool(bos_id is not None and n_began_bos == len(seqs)),
            "mean_story_content_words": round(float(np.mean([len(g) for g in cw_groups_all])), 2),
            "elapsed_sec": elapsed,
        }

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    out_npz = args.cache_dir / "mas_student_cuda.npz"
    save_pack = {
        "ids": np.array([t["id"] for t in triples], dtype=object),
        "depth_tags": np.array(list(DEPTH_TAGS), dtype=object),
    }
    meta_models = {}

    res_v, mm = _run_current_model("base_student", 0.0)
    for ver in VERSIONS:
        for k_arr, arr_v in res_v[ver].items():
            save_pack[f"base_student__{ver}__{k_arr}"] = arr_v
    meta_models["base_student"] = mm

    wrappers = s1.attach_lora_wrappers(model, rank=16)
    try:
        for tg, apath in (
            ("pure_jpl_s101", args.adapters_dir / "pure_jpl_all4_mega_4d_s101.pt"),
            ("pure_shuf_s101", args.adapters_dir / "pure_shuf_all4_mega_4d_s101.pt"),
        ):
            assert apath.exists(), f"Missing adapter: {apath}"
            st_dict = torch.load(apath, map_location="cpu", weights_only=True)
            b_scales = s1.load_adapter_into_wrappers(wrappers, st_dict, dev)
            tgres = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"ITEM57:{tg}")
            tdiff = float(tgres["all_off_max_abs_diff_vs_unwrapped_fp32"])
            for wtag, _li, _, _, w in wrappers:
                w.scale = float(b_scales[wtag])
                w.enabled = True
            res_v, mm = _run_current_model(tg, tdiff)
            for ver in VERSIONS:
                for k_arr, arr_v in res_v[ver].items():
                    save_pack[f"{tg}__{ver}__{k_arr}"] = arr_v
            meta_models[tg] = mm
    finally:
        s1.detach_lora_wrappers(wrappers)

    save_pack["meta_json"] = np.array(json.dumps({"arn_meta": arn_meta, "stopwords_meta": sw_meta, "models": meta_models}))
    np.savez(out_npz, **save_pack)
    print(f"[ITEM57/61:GPU SAVED] -> {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB)", flush=True)


def _boot_mean(vals: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    x = np.asarray(vals, dtype=np.float64)
    n = len(x)
    obs = float(x.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bs = x[idx].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"n": int(n), "mean": round(obs, 5), "ci95": [round(float(lo), 5), round(float(hi), 5)]}


def _boot_paired_diff(a: np.ndarray, b: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bs = d[idx].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {
        "n": int(n),
        "diff": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "sig_gt_0": bool(lo > 0.0),
    }


def _lexical_mas_and_tfidf(triples: list, stopwords: set) -> dict:
    """Compute exact lexical MAS (all words + content-word filtered) and own-corpus TF-IDF margin (ZERO text)."""
    docs = []
    tok_triples = []
    cw_triples = []
    for t in triples:
        wq = [m.group(0).lower() for m in WORD_SPAN_RE.finditer(t["query"])]
        wa = [m.group(0).lower() for m in WORD_SPAN_RE.finditer(t["analogy"])]
        wd = [m.group(0).lower() for m in WORD_SPAN_RE.finditer(t["distractor"])]
        docs.extend((wq, wa, wd))
        tok_triples.append((wq, wa, wd))
        cw_triples.append(([w for w in wq if w not in stopwords], [w for w in wa if w not in stopwords], [w for w in wd if w not in stopwords]))

    n_docs = len(docs)
    df = Counter()
    for d in docs:
        for w in set(d):
            df[w] += 1
    idf = {w: math.log((1.0 + n_docs) / (1.0 + c)) + 1.0 for w, c in df.items()}

    def _tfidf_vec(ws):
        tf = Counter(ws)
        v = {w: (1.0 + math.log(c)) * idf[w] for w, c in tf.items()}
        return v, math.sqrt(sum(x * x for x in v.values()))

    def _cos(v1, n1, v2, n2):
        if n1 <= 1e-12 or n2 <= 1e-12:
            return 0.0
        if len(v1) > len(v2):
            v1, v2 = v2, v1
        return sum(val * v2.get(k, 0.0) for k, val in v1.items()) / (n1 * n2)

    def _lex_mas_pair(ws1, ws2):
        if not ws1 or not ws2:
            return 0.0
        c1, c2 = Counter(ws1), Counter(ws2)
        return sum(min(c1[w], c2[w]) for w in (set(c1) & set(c2))) / float(min(len(ws1), len(ws2)))

    n = len(triples)
    lex_all = np.zeros(n, dtype=np.float64)
    lex_cw = np.zeros(n, dtype=np.float64)
    tfidf_margin = np.zeros(n, dtype=np.float64)
    for i in range(n):
        wq, wa, wd = tok_triples[i]
        cq, ca, cd = cw_triples[i]
        lex_all[i] = _lex_mas_pair(wq, wa) - _lex_mas_pair(wq, wd)
        lex_cw[i] = _lex_mas_pair(cq, ca) - _lex_mas_pair(cq, cd)
        vq, nq = _tfidf_vec(wq)
        va, na = _tfidf_vec(wa)
        vd, nd = _tfidf_vec(wd)
        tfidf_margin[i] = _cos(vq, nq, va, na) - _cos(vq, nq, vd, nd)
    return {"lex_all": lex_all, "lex_cw": lex_cw, "tfidf_margin": tfidf_margin}


def _phase_analyze_cpu(args):
    from scipy.stats import pearsonr, spearmanr

    t0 = time.time()
    triples, arn_meta = r1.load_arn_csv(args.arn_csv)
    uniq_texts, _, _, _ = _dedup_stories(triples)
    stopwords, sw_meta = _build_top100_df_stopwords(uniq_texts)
    leak = json.loads(args.leak_audit_json.read_text())
    dirty_ids = {str(r["id"]) for r in leak["dropped_triples"]}
    ids = [t["id"] for t in triples]
    cats = [t["category"] for t in triples]
    clean = np.array([tid not in dirty_ids for tid in ids], dtype=bool)
    lex_tf = _lexical_mas_and_tfidf(triples, stopwords)

    data_by_mv = {}  # (model, version) -> dict of arrays
    models_meta = {}
    for npz_name in ("mas_teachers_mlx.npz", "mas_student_cuda.npz"):
        p = args.cache_dir / npz_name
        if not p.exists():
            continue
        d = np.load(p, allow_pickle=True)
        npz_ids = [str(x) for x in d["ids"]]
        assert npz_ids == ids, f"ID alignment mismatch in {npz_name}"
        m_meta = json.loads(str(d["meta_json"]))
        assert m_meta["stopwords_meta"]["top100_list_sha256"] == sw_meta["top100_list_sha256"], "Stopword digest mismatch!"
        for mk, mv in m_meta["models"].items():
            models_meta[mk] = mv
            for ver in VERSIONS:
                qa = d[f"{mk}__{ver}__mas_qa"].astype(np.float64)
                qd = d[f"{mk}__{ver}__mas_qd"].astype(np.float64)
                data_by_mv[(mk, ver)] = {
                    "rel": qa - qd,
                    "qa": qa,
                    "qd": qd,
                    "sw_qa": d[f"{mk}__{ver}__sw_qa"].astype(np.float64),
                    "sw_qd": d[f"{mk}__{ver}__sw_qd"].astype(np.float64),
                }

    strata_masks = {}
    for st_name in ("all", "clean"):
        strata_masks[st_name] = {}
        for part in PARTITIONS + ("overall",):
            strata_masks[st_name][part] = np.array([
                (st_name == "all" or clean[i]) and (part == "overall" or cats[i] == part)
                for i in range(len(ids))
            ], dtype=bool)

    # Lexical MAS baselines (all words + content-word filtered)
    lexical_out = {}
    for st_name in ("all", "clean"):
        lexical_out[st_name] = {}
        for part in PARTITIONS + ("overall",):
            m = strata_masks[st_name][part]
            tf_m = lex_tf["tfidf_margin"][m]
            row = {"n": int(m.sum()), "tfidf_margin_hit_rate": _boot_mean((tf_m > TIE_EPS).astype(np.float64), _det_seed(f"57|tf|{st_name}|{part}"), args.n_boot)}
            for lkey, larr in (("all_words", lex_tf["lex_all"][m]), ("content_words_excl_top100", lex_tf["lex_cw"][m])):
                row[lkey] = {
                    "mean_rel_mas": _boot_mean(larr, _det_seed(f"57|{lkey}|{st_name}|{part}|m"), args.n_boot),
                    "hit_rate_gt0": _boot_mean((larr > TIE_EPS).astype(np.float64), _det_seed(f"57|{lkey}|{st_name}|{part}|h"), args.n_boot),
                    "tie_rate_eq0": round(float(np.mean(np.abs(larr) <= TIE_EPS)), 5),
                    "pearson_with_tfidf_margin": round(float(pearsonr(larr, tf_m)[0]), 5) if np.std(larr) > 0 else None,
                    "spearman_with_tfidf_margin": round(float(spearmanr(larr, tf_m)[0]), 5) if np.std(larr) > 0 else None,
                }
            lexical_out[st_name][part] = row

    # Item 61c positive control at emb per (model, version)
    m_fvn_all = strata_masks["all"]["far_vs_near"]
    m_nvf_all = strata_masks["all"]["near_vs_far"]
    di_emb, di_50 = DEPTH_TAGS.index("emb"), DEPTH_TAGS.index("d50")

    pos_ctrl_61c = {}
    models_out = {}
    same_word_by_depth_61e = {}
    all_models = sorted({mk for mk, _ in data_by_mv.keys()})

    for mk in all_models:
        pos_ctrl_61c[mk] = {}
        models_out[mk] = {}
        same_word_by_depth_61e[mk] = {}
        for ver in VERSIONS:
            dd = data_by_mv[(mk, ver)]
            rel = dd["rel"]

            # 61c positive control at embedding output
            fvn_h = _boot_mean((rel[m_fvn_all, di_emb] > TIE_EPS).astype(np.float64), _det_seed(f"61c|{mk}|{ver}|fvn"), args.n_boot)
            nvf_h = _boot_mean((rel[m_nvf_all, di_emb] > TIE_EPS).astype(np.float64), _det_seed(f"61c|{mk}|{ver}|nvf"), args.n_boot)
            fvn_lt50 = bool(fvn_h["ci95"][1] < 0.50)
            nvf_gt50 = bool(nvf_h["ci95"][0] > 0.50)
            passes_61c = bool(fvn_lt50 and nvf_gt50)
            pos_ctrl_61c[mk][ver] = {
                "emb_far_vs_near_all_hit": fvn_h,
                "emb_far_vs_near_all_tie_rate": round(float(np.mean(np.abs(rel[m_fvn_all, di_emb]) <= TIE_EPS)), 5),
                "emb_far_vs_near_ci_lt_50pct": fvn_lt50,
                "emb_near_vs_far_all_hit": nvf_h,
                "emb_near_vs_far_all_tie_rate": round(float(np.mean(np.abs(rel[m_nvf_all, di_emb]) <= TIE_EPS)), 5),
                "emb_near_vs_far_ci_gt_50pct": nvf_gt50,
                "passes_61c_positive_control": passes_61c,
                "status_61c": "PASSES_POSITIVE_CONTROL" if passes_61c else "insensitive for this model",
                "mid_layer_cells_read": passes_61c,
            }

            # 61e same-word mutual pair share per depth (across all 1,095 triples)
            same_word_by_depth_61e[mk][ver] = {
                dtg: {
                    "mean_same_word_share_analogy": round(float(dd["sw_qa"][:, di].mean()), 5),
                    "mean_same_word_share_distractor": round(float(dd["sw_qd"][:, di].mean()), 5),
                    "mean_same_word_share_combined": round(float(0.5 * (dd["sw_qa"][:, di].mean() + dd["sw_qd"][:, di].mean())), 5),
                }
                for di, dtg in enumerate(DEPTH_TAGS)
            }

            models_out[mk][ver] = {}
            for st_name in ("all", "clean"):
                models_out[mk][ver][st_name] = {}
                for di, dtg in enumerate(DEPTH_TAGS):
                    models_out[mk][ver][st_name][dtg] = {}
                    for part in PARTITIONS + ("overall",):
                        m = strata_masks[st_name][part]
                        r_sub = rel[m, di]
                        h_sub = (r_sub > TIE_EPS).astype(np.float64)
                        tie_rate = round(float(np.mean(np.abs(r_sub) <= TIE_EPS)), 5)
                        tf_sub = lex_tf["tfidf_margin"][m]
                        is_reg_prim = bool(ver == "token_level" and st_name == "clean" and part == "far_vs_near" and dtg == "d50")
                        is_cw_sec = bool(ver == "content_word" and st_name == "clean" and part == "far_vs_near" and dtg == "d50")
                        models_out[mk][ver][st_name][dtg][part] = {
                            "n": int(m.sum()),
                            "is_registered_primary_57d": is_reg_prim,
                            "is_content_word_secondary_61d": is_cw_sec,
                            "descriptive": not (is_reg_prim or is_cw_sec),
                            "mid_layer_not_read_due_to_61c": bool(dtg != "emb" and not passes_61c),
                            "mean_mas_analogy": round(float(dd["qa"][m, di].mean()), 5),
                            "mean_mas_distractor": round(float(dd["qd"][m, di].mean()), 5),
                            "mean_rel_mas": _boot_mean(r_sub, _det_seed(f"57|{mk}|{ver}|{st_name}|{dtg}|{part}|m"), args.n_boot),
                            "hit_rate_gt0": _boot_mean(h_sub, _det_seed(f"57|{mk}|{ver}|{st_name}|{dtg}|{part}|h"), args.n_boot),
                            "tie_rate_eq0": tie_rate,
                            "same_word_mutual_share_combined": round(float(0.5 * (dd["sw_qa"][m, di].mean() + dd["sw_qd"][m, di].mean())), 5),
                            "pearson_with_tfidf_margin": round(float(pearsonr(r_sub, tf_sub)[0]), 5) if np.std(r_sub) > 0 else None,
                            "spearman_with_tfidf_margin": round(float(spearmanr(r_sub, tf_sub)[0]), 5) if np.std(r_sub) > 0 else None,
                        }

    # Primary cell (57d registered token_level + 61d secondary content_word side by side)
    m_prim = strata_masks["clean"]["far_vs_near"]

    def _eval_primary_for_version(ver: str):
        p_out = {
            "version": ver,
            "cell": "far_vs_near | clean | d50 (50% depth)",
            "n_items": int(m_prim.sum()),
        }
        for mk in ("gemma4_31b", "base_student"):
            if (mk, ver) in data_by_mv:
                rel_m = data_by_mv[(mk, ver)]["rel"]
                h50 = (rel_m[m_prim, di_50] > TIE_EPS).astype(np.float64)
                hemb = (rel_m[m_prim, di_emb] > TIE_EPS).astype(np.float64)
                s50 = _boot_mean(h50, _det_seed(f"57d|{ver}|{mk}|h50"), args.n_boot)
                semb = _boot_mean(hemb, _det_seed(f"57d|{ver}|{mk}|hemb"), args.n_boot)
                vs_emb = _boot_paired_diff(h50, hemb, _det_seed(f"57d|{ver}|{mk}|vs_emb"), args.n_boot)
                vs_emb_m = _boot_paired_diff(rel_m[m_prim, di_50], rel_m[m_prim, di_emb], _det_seed(f"57d|{ver}|{mk}|vs_emb_m"), args.n_boot)
                above_50 = bool(s50["ci95"][0] > 0.50)
                above_emb = bool(vs_emb["sig_gt_0"])
                p_out[mk] = {
                    "passes_61c_positive_control": pos_ctrl_61c[mk][ver]["passes_61c_positive_control"],
                    "status_61c": pos_ctrl_61c[mk][ver]["status_61c"],
                    "hit_rate_d50": s50,
                    "tie_rate_d50": round(float(np.mean(np.abs(rel_m[m_prim, di_50]) <= TIE_EPS)), 5),
                    "hit_rate_emb": semb,
                    "tie_rate_emb": round(float(np.mean(np.abs(rel_m[m_prim, di_emb]) <= TIE_EPS)), 5),
                    "hit_rate_d50_minus_emb": vs_emb,
                    "mean_rel_mas_d50_minus_emb": vs_emb_m,
                    "hit_rate_gt_50pct_ci": above_50,
                    "hit_rate_gt_emb_paired_ci": above_emb,
                    "passes_both_57d_checks": bool(above_50 and above_emb),
                }
        if ("pure_jpl_s101", ver) in data_by_mv and ("pure_shuf_s101", ver) in data_by_mv:
            rj = data_by_mv[("pure_jpl_s101", ver)]["rel"][m_prim, di_50]
            rs = data_by_mv[("pure_shuf_s101", ver)]["rel"][m_prim, di_50]
            p_out["pure_jpl_s101_minus_pure_shuf_s101"] = {
                "pure_jpl_passes_61c": pos_ctrl_61c["pure_jpl_s101"][ver]["passes_61c_positive_control"],
                "pure_shuf_passes_61c": pos_ctrl_61c["pure_shuf_s101"][ver]["passes_61c_positive_control"],
                "pure_jpl_hit_rate_d50": _boot_mean((rj > TIE_EPS).astype(np.float64), _det_seed(f"57d|{ver}|jpl|h"), args.n_boot),
                "pure_shuf_hit_rate_d50": _boot_mean((rs > TIE_EPS).astype(np.float64), _det_seed(f"57d|{ver}|shuf|h"), args.n_boot),
                "hit_rate_diff_paired": _boot_paired_diff((rj > TIE_EPS).astype(np.float64), (rs > TIE_EPS).astype(np.float64), _det_seed(f"57d|{ver}|js|h"), args.n_boot),
                "mean_rel_mas_diff_paired": _boot_paired_diff(rj, rs, _det_seed(f"57d|{ver}|js|m"), args.n_boot),
            }
        return p_out

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "zero_arn_text_stored": True,
        "item61_amendment_label": "added after the student preview, before any teacher MAS number",
        "test": "ITEM_57_AND_61_ARN_MAS_TOKEN_LEVEL_AND_CONTENT_WORD",
        "model_stack_and_quantisation_78b": {
            "gemma4_31b": "MLX, 4-bit (mlx-community/gemma-4-31b-it-4bit)",
            "qwen38_27b": "MLX, 8-bit (lmstudio-community/Qwen3.8-27B-MLX-8bit)",
            "llama31_8b": "MLX, 4-bit (mlx-community/Meta-Llama-3.1-8B-Instruct-4bit)",
            "base_student": "PyTorch + Transformers CUDA, float32 (Qwen/Qwen3-0.6B)",
            "pure_jpl_s101": "PyTorch + Transformers CUDA, float32 (Qwen/Qwen3-0.6B + LoRA)",
            "pure_shuf_s101": "PyTorch + Transformers CUDA, float32 (Qwen/Qwen3-0.6B + LoRA)",
        },
        "method_citation": "Mutual Alignment Score (MAS), Lee et al. 2025 (arXiv 2511.20344); standalone encoding, token 0 excluded, Spec 8b BOS convention.",
        "arn_meta": arn_meta,
        "stopwords_meta_digest_only": sw_meta,
        "models_meta": models_meta,
        "positive_control_61c_emb": pos_ctrl_61c,
        "primary_cell_57d_registered_token_level": _eval_primary_for_version("token_level"),
        "secondary_cell_61d_content_word": _eval_primary_for_version("content_word"),
        "same_word_mutual_share_by_depth_61e": same_word_by_depth_61e,
        "lexical_mas_baseline": lexical_out,
        "by_model": models_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[ITEM57/61:ANALYZE DONE] models={all_models} | saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("teachers-mlx", "student-gpu", "analyze-cpu"), required=True)
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--leak-audit-json", type=Path, default=JPL_V4 / "exploratory_test_r1_rep_arn_leak_audit.json")
    ap.add_argument("--adapters-dir", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_item57_arn_mas_report.json")
    args = ap.parse_args()

    if args.phase == "teachers-mlx":
        _phase_teachers_mlx(args)
    elif args.phase == "student-gpu":
        assert args.adapters_dir is not None, "--adapters-dir required for --phase student-gpu"
        _phase_student_gpu(args)
    else:
        _phase_analyze_cpu(args)


if __name__ == "__main__":
    main()
