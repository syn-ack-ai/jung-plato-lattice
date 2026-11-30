r"""Exploratory Item 57 — Token-Level Mutual Alignment Score (MAS, Lee et al. 2025, arXiv 2511.20344) on ARN (Forward Passes Only; Zero Training; Zero ARN Text Stored).

STATUS: EXPLORATORY_UNREGISTERED (Referee Note Item 57a–57e; dated pre-run amendment committed BEFORE execution).

Protocol (Referee Note Item 57a–57e):
  - (57a) Method: Mutual Alignment Score (MAS), Lee et al. 2025 (arXiv 2511.20344).
          Encode each unique ARN story (`query`, `analogy`, `distractor`) alone.
          BOS as in Spec 8b (`bos_prepended`: explicitly prepend `bos_token_id` wherever the tokenizer
          defines one, logging `first_token_id` & `began_with_bos`); token 0 ALWAYS excluded (`h[1:]`).
          At each depth (`emb` [embedding output before layer 0], `30%`, `50%`, `70%`, `85%`), L2-normalise
          token states, compute cosine matrix `C = Q @ K.T`, count mutual nearest-neighbour token pairs
          `(i in query, j in candidate)` where `argmax_j C[i, j] == j` AND `argmax_i C[i, j] == i`, and
          divide by `min(len_q, len_c)`. `Relative MAS = MAS(query, analogy) - MAS(query, distractor)`.
  - (57b) Models:
          - `--phase teachers-mlx` (Mac MLX, after Part B): `gemma4_31b`, `qwen38_27b`, `llama31_8b`.
          - `--phase student-gpu` (CUDA FP32, `verify_lora_toggle_guard`): `base_student`, `pure_jpl_s101`,
            `pure_shuf_s101` (`Qwen/Qwen3-0.6B` blocks `emb`, `L8 [30%]`, `L14 [50%]`, `L19 [70%]`, `L23 [85%]`).
          - `--phase analyze-cpu`: combines saved numeric MAS arrays (zero ARN text) with lexical MAS &
            TF-IDF margin correlations and produces `exploratory_item57_arn_mas_report.json`.
  - (57c) Report per partition (`near_vs_far`, `near_vs_near`, `far_vs_far`, `far_vs_near`, `overall`),
          all (`1,095`) and clean (`394`: `84/93/119/98`): mean relative MAS and hit rate (`rel_mas > 0`)
          with 10,000-draw item-bootstrap 95% CIs; lexical MAS (same lower-cased word: multiset 1-to-1
          primary + unique-word mutual secondary); Pearson & Spearman correlation of relative MAS with
          own-corpus TF-IDF margin.
  - (57d) ONE PRIMARY CELL, FIXED PRE-RUN: `far_vs_near`, `clean` subset (`n = 98`), `50%` depth (`d50`).
          Pre-stated questions:
            1. `gemma4_31b`: hit rate > 50% (10k bootstrap CI > 0.50) AND > embedding-output hit rate
               (10k paired bootstrap CI > 0)?
            2. `base_student`: same two checks?
            3. `pure_jpl_s101 - pure_shuf_s101`: paired difference (10k paired bootstrap CI on hit rate & mean).
          Every other cell is explicitly marked `descriptive = True`.
  - (57e) ARN handling: outside-git cache stores ONLY numeric MAS arrays & SHA-256 digests; ZERO ARN text
          ever enters git, JSON reports, or logs.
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
STUDENT_DEPTH_BLOCKS = {"d30": 8, "d50": 14, "d70": 19, "d85": 23}
MODEL_ID_STUDENT = "Qwen/Qwen3-0.6B"
WORD_RE = re.compile(r"[a-z0-9]+")

LMS_MODELS = Path(os.environ.get("LMSTUDIO_MODELS_DIR", str(Path.home() / ".lmstudio" / "models")))
MLX_TEACHERS = {
    "gemma4_31b": str(LMS_MODELS / "mlx-community" / "gemma-4-31b-it-8bit"),
    "qwen38_27b": str(LMS_MODELS / "lmstudio-community" / "Qwen3.8-27B-MLX-8bit"),
    "llama31_8b": str(LMS_MODELS / "mlx-community" / "Meta-Llama-3.1-8B-Instruct-8bit"),
}


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _mas_pair_f32(Q: np.ndarray, K: np.ndarray) -> float:
    """Exact Mutual Alignment Score (Lee et al. 2025): mutual nearest neighbours by cosine / min(L_q, L_k).
    Inputs Q (L_q, D) and K (L_k, D) are already L2-normalised float16/float32 token states (token 0 excluded)."""
    Lq, Lk = int(Q.shape[0]), int(K.shape[0])
    if Lq == 0 or Lk == 0:
        return 0.0
    C = Q.astype(np.float32) @ K.astype(np.float32).T  # (Lq, Lk)
    row_best = np.argmax(C, axis=1)  # (Lq,)
    col_best = np.argmax(C, axis=0)  # (Lk,)
    n_mut = int(np.sum(col_best[row_best] == np.arange(Lq)))
    return float(n_mut) / float(min(Lq, Lk))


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


def _compute_mas_for_triples(norm_states_by_depth: dict, q_idx: np.ndarray, a_idx: np.ndarray, d_idx: np.ndarray) -> tuple:
    """Compute exact (N, 5) float32 mas_qa and mas_qd arrays across DEPTH_TAGS."""
    n = len(q_idx)
    mas_qa = np.zeros((n, len(DEPTH_TAGS)), dtype=np.float32)
    mas_qd = np.zeros((n, len(DEPTH_TAGS)), dtype=np.float32)
    for di, dtg in enumerate(DEPTH_TAGS):
        st = norm_states_by_depth[dtg]
        for i in range(n):
            q = st[int(q_idx[i])]
            mas_qa[i, di] = _mas_pair_f32(q, st[int(a_idx[i])])
            mas_qd[i, di] = _mas_pair_f32(q, st[int(d_idx[i])])
    return mas_qa, mas_qd


def _phase_teachers_mlx(args):
    """Mac MLX forward passes ONLY for gemma4_31b, qwen38_27b, llama31_8b (Spec 8b BOS, token 0 excluded)."""
    import mlx.core as mx
    from mlx_lm import load as mlx_load

    e258_dir = SYS_ROOT / "exp258_code_lattice"
    if str(e258_dir) not in sys.path:
        sys.path.insert(0, str(e258_dir))
    import extract_and_align_code_lattice as cl  # noqa: E402

    triples, arn_meta = r1.load_arn_csv(args.arn_csv)
    uniq_texts, q_idx, a_idx, d_idx = _dedup_stories(triples)
    print(f"[ITEM57:MLX] Loaded {len(triples)} ARN triples ({len(uniq_texts)} unique standalone stories).", flush=True)

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    out_npz = args.cache_dir / "mas_teachers_mlx.npz"
    save_pack = {
        "ids": np.array([t["id"] for t in triples], dtype=object),
        "depth_tags": np.array(list(DEPTH_TAGS), dtype=object),
    }
    meta_models = {}

    for mname in ("gemma4_31b", "qwen38_27b", "llama31_8b"):
        t0 = time.time()
        mpath = MLX_TEACHERS[mname]
        print(f"\n[ITEM57:MLX] Loading {mname} ({mpath})...", flush=True)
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
                            # Exact embedding output entering layer 0 (before block 0)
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

        norm_states = {dtg: [None] * len(uniq_texts) for dtg in DEPTH_TAGS}
        first_toks = set()
        n_began_bos = 0
        min_len_excl0 = 10**9
        max_len_tot = 0

        try:
            for si, txt in enumerate(uniq_texts):
                # Spec 8b BOS convention: encode with add_special_tokens=True and explicitly prepend bos_id if defined
                ids = list(hf_tok.encode(txt, add_special_tokens=True))
                if bos_id is not None and (len(ids) == 0 or int(ids[0]) != int(bos_id)):
                    ids = [int(bos_id)] + ids
                first_toks.add(int(ids[0]))
                if bos_id is not None and int(ids[0]) == int(bos_id):
                    n_began_bos += 1
                max_len_tot = max(max_len_tot, len(ids))

                visit_ctr[0] = 0
                rec_buf.clear()
                _ = model(mx.array([ids], dtype=mx.int32))
                assert visit_ctr[0] == n_layers, f"Visit count mismatch on {mname}: {visit_ctr[0]} vs {n_layers}"
                mx.eval(*[rec_buf[dtg] for dtg in DEPTH_TAGS])

                for dtg in DEPTH_TAGS:
                    arr = np.asarray(rec_buf[dtg].astype(mx.float32), dtype=np.float32)
                    assert arr.shape[0] == len(ids) and np.all(np.isfinite(arr)), f"Non-finite or shape error on {mname} {dtg}"
                    arr = arr[1:]  # Token 0 strictly excluded!
                    min_len_excl0 = min(min_len_excl0, arr.shape[0])
                    norms = np.linalg.norm(arr, axis=1, keepdims=True)
                    arr = arr / np.maximum(1e-12, norms)
                    norm_states[dtg][si] = arr.astype(np.float16)

                if (si + 1) % 500 == 0 or (si + 1) == len(uniq_texts):
                    print(f"  [{mname}] encoded {si+1}/{len(uniq_texts)} unique stories ({time.time()-t0:.1f}s)", flush=True)
        finally:
            for cls, orig_fn in patched_classes.items():
                cls.__call__ = orig_fn
            del model, tok
            mx.clear_cache()
            gc.collect()

        t_mas = time.time()
        mas_qa, mas_qd = _compute_mas_for_triples(norm_states, q_idx, a_idx, d_idx)
        del norm_states
        gc.collect()

        save_pack[f"{mname}__mas_qa"] = mas_qa
        save_pack[f"{mname}__mas_qd"] = mas_qd
        meta_models[mname] = {
            "n_layers": int(n_layers),
            "depth_layer_map": {"emb": "layer0_input", **tag_to_v},
            "tokenizer_bos_token_id": int(bos_id) if bos_id is not None else None,
            "n_unique_first_token_ids": int(len(first_toks)),
            "first_token_id_if_unique": next(iter(first_toks)) if len(first_toks) == 1 else None,
            "began_with_bos_all": bool(bos_id is not None and n_began_bos == len(uniq_texts)),
            "max_story_tokens_incl_tok0": int(max_len_tot),
            "min_story_tokens_excl_tok0": int(min_len_excl0),
            "elapsed_sec": round(time.time() - t0, 1),
            "mas_compute_sec": round(time.time() - t_mas, 2),
        }
        print(
            f"[ITEM57:MLX {mname} DONE] emb_hit={float(np.mean(mas_qa[:,0]>mas_qd[:,0])):.4f} | "
            f"d50_hit={float(np.mean(mas_qa[:,2]>mas_qd[:,2])):.4f} | elapsed={meta_models[mname]['elapsed_sec']}s",
            flush=True,
        )

    save_pack["meta_json"] = np.array(json.dumps({"arn_meta": arn_meta, "models": meta_models}))
    np.savez(out_npz, **save_pack)
    print(f"[ITEM57:MLX SAVED] -> {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB)", flush=True)


def _phase_student_gpu(args):
    """CUDA FP32 forward passes ONLY for base_student, pure_jpl_s101, pure_shuf_s101 under verify_lora_toggle_guard."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import run_phase_a_isolation_stage1_cuda as s1  # noqa: E402

    triples, arn_meta = r1.load_arn_csv(args.arn_csv)
    uniq_texts, q_idx, a_idx, d_idx = _dedup_stories(triples)
    print(f"[ITEM57:GPU] Loaded {len(triples)} ARN triples ({len(uniq_texts)} unique standalone stories).", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[ITEM57:GPU] Device={dev} ({gpu_name}) | Loading {MODEL_ID_STUDENT} in exact FP32...", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID_STUDENT)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    bos_id = getattr(tok, "bos_token_id", None)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID_STUDENT, dtype=torch.float32).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Pre-tokenize all unique stories with Spec 8b BOS convention (Qwen3-0.6B has bos_token_id=None)
    seqs = []
    first_toks = set()
    n_began_bos = 0
    for txt in uniq_texts:
        ids = list(tok.encode(txt, add_special_tokens=True))
        if bos_id is not None and (len(ids) == 0 or int(ids[0]) != int(bos_id)):
            ids = [int(bos_id)] + ids
        first_toks.add(int(ids[0]))
        if bos_id is not None and int(ids[0]) == int(bos_id):
            n_began_bos += 1
        seqs.append(ids)

    guard_seqs = [seqs[i][:128] for i in range(min(4, len(seqs)))]
    guard_tuple = s1.capture_unwrapped_guard_logits(model, guard_seqs, pad_id, dev)

    def _run_current_model(tag_name: str, toggle_diff: float):
        t0 = time.time()
        norm_states = {dtg: [None] * len(seqs) for dtg in DEPTH_TAGS}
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
                # hidden_states[0] = embed_tokens output; hidden_states[blk + 1] = output after block blk
                hs_map = {
                    "emb": out.hidden_states[0],
                    "d30": out.hidden_states[STUDENT_DEPTH_BLOCKS["d30"] + 1],
                    "d50": out.hidden_states[STUDENT_DEPTH_BLOCKS["d50"] + 1],
                    "d70": out.hidden_states[STUDENT_DEPTH_BLOCKS["d70"] + 1],
                    "d85": out.hidden_states[STUDENT_DEPTH_BLOCKS["d85"] + 1],
                }
                for dtg in DEPTH_TAGS:
                    t_hs = hs_map[dtg].cpu().numpy()  # (B, mx_l, 1024)
                    for bi, s in enumerate(batch):
                        arr = t_hs[bi, 1 : len(s), :]  # Token 0 strictly excluded!
                        assert np.all(np.isfinite(arr)), f"Non-finite on {tag_name} {dtg}"
                        arr = arr / np.maximum(1e-12, np.linalg.norm(arr, axis=1, keepdims=True))
                        norm_states[dtg][st + bi] = arr.astype(np.float16)

        mas_qa, mas_qd = _compute_mas_for_triples(norm_states, q_idx, a_idx, d_idx)
        del norm_states
        gc.collect()
        elapsed = round(time.time() - t0, 1)
        print(
            f"[ITEM57:GPU {tag_name} DONE] toggle_diff={toggle_diff:.2e} | "
            f"emb_hit={float(np.mean(mas_qa[:,0]>mas_qd[:,0])):.4f} | "
            f"d50_hit={float(np.mean(mas_qa[:,2]>mas_qd[:,2])):.4f} ({elapsed}s)",
            flush=True,
        )
        return mas_qa, mas_qd, {
            "gpu_name": gpu_name,
            "dtype": "float32",
            "toggle_guard_max_abs_diff": float(f"{toggle_diff:.3e}"),
            "depth_block_map": {"emb": "embed_tokens", **STUDENT_DEPTH_BLOCKS},
            "tokenizer_bos_token_id": int(bos_id) if bos_id is not None else None,
            "began_with_bos_all": bool(bos_id is not None and n_began_bos == len(seqs)),
            "elapsed_sec": elapsed,
        }

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    out_npz = args.cache_dir / "mas_student_cuda.npz"
    save_pack = {
        "ids": np.array([t["id"] for t in triples], dtype=object),
        "depth_tags": np.array(list(DEPTH_TAGS), dtype=object),
    }
    meta_models = {}

    # 1. Base student (unwrapped)
    qa, qd, mm = _run_current_model("base_student", 0.0)
    save_pack["base_student__mas_qa"] = qa
    save_pack["base_student__mas_qd"] = qd
    meta_models["base_student"] = mm

    # 2. pure_jpl_s101 & pure_shuf_s101 via Stage 1 LoRA wrappers + verify_lora_toggle_guard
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
            qa, qd, mm = _run_current_model(tg, tdiff)
            save_pack[f"{tg}__mas_qa"] = qa
            save_pack[f"{tg}__mas_qd"] = qd
            meta_models[tg] = mm
    finally:
        s1.detach_lora_wrappers(wrappers)

    save_pack["meta_json"] = np.array(json.dumps({"arn_meta": arn_meta, "models": meta_models}))
    np.savez(out_npz, **save_pack)
    print(f"[ITEM57:GPU SAVED] -> {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB)", flush=True)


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


def _lexical_mas_and_tfidf(triples: list) -> dict:
    """Compute exact lexical MAS (same lower-cased word: multiset 1-to-1 primary + unique-word secondary)
    and own-corpus word TF-IDF margin for every ARN triple (numeric outputs ONLY, zero text)."""
    docs = []
    tok_triples = []
    for t in triples:
        wq = WORD_RE.findall(t["query"].lower())
        wa = WORD_RE.findall(t["analogy"].lower())
        wd = WORD_RE.findall(t["distractor"].lower())
        docs.extend((wq, wa, wd))
        tok_triples.append((wq, wa, wd))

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
            return 0.0, 0.0
        c1, c2 = Counter(ws1), Counter(ws2)
        denom = float(min(len(ws1), len(ws2)))
        multiset = sum(min(c1[w], c2[w]) for w in (set(c1) & set(c2))) / denom
        uniq_mut = sum(1 for w in (set(c1) & set(c2)) if c1[w] == 1 and c2[w] == 1) / denom
        return float(multiset), float(uniq_mut)

    n = len(triples)
    lex_rel_multi = np.zeros(n, dtype=np.float64)
    lex_rel_uniq = np.zeros(n, dtype=np.float64)
    tfidf_margin = np.zeros(n, dtype=np.float64)
    for i, (wq, wa, wd) in enumerate(tok_triples):
        m_qa, u_qa = _lex_mas_pair(wq, wa)
        m_qd, u_qd = _lex_mas_pair(wq, wd)
        lex_rel_multi[i] = m_qa - m_qd
        lex_rel_uniq[i] = u_qa - u_qd
        vq, nq = _tfidf_vec(wq)
        va, na = _tfidf_vec(wa)
        vd, nd = _tfidf_vec(wd)
        tfidf_margin[i] = _cos(vq, nq, va, na) - _cos(vq, nq, vd, nd)
    return {
        "lex_rel_multi": lex_rel_multi,
        "lex_rel_uniq": lex_rel_uniq,
        "tfidf_margin": tfidf_margin,
    }


def _phase_analyze_cpu(args):
    from scipy.stats import pearsonr, spearmanr

    t0 = time.time()
    triples, arn_meta = r1.load_arn_csv(args.arn_csv)
    leak = json.loads(args.leak_audit_json.read_text())
    dirty_ids = {str(r["id"]) for r in leak["dropped_triples"]}
    ids = [t["id"] for t in triples]
    cats = [t["category"] for t in triples]
    clean = np.array([tid not in dirty_ids for tid in ids], dtype=bool)
    lex_tf = _lexical_mas_and_tfidf(triples)

    mas_by_model = {}  # model -> (rel_mas (N, 5), mas_qa (N, 5), mas_qd (N, 5))
    models_meta = {}
    for npz_name in ("mas_teachers_mlx.npz", "mas_student_cuda.npz"):
        p = args.cache_dir / npz_name
        if not p.exists():
            continue
        d = np.load(p, allow_pickle=True)
        npz_ids = [str(x) for x in d["ids"]]
        assert npz_ids == ids, f"ID alignment mismatch in {npz_name}"
        m_meta = json.loads(str(d["meta_json"]))
        for mk, mv in m_meta["models"].items():
            qa = d[f"{mk}__mas_qa"].astype(np.float64)
            qd = d[f"{mk}__mas_qd"].astype(np.float64)
            mas_by_model[mk] = (qa - qd, qa, qd)
            models_meta[mk] = mv

    # Index masks for all and clean strata across 4 partitions + overall
    strata_masks = {}
    for st_name in ("all", "clean"):
        strata_masks[st_name] = {}
        for part in PARTITIONS + ("overall",):
            strata_masks[st_name][part] = np.array([
                (st_name == "all" or clean[i]) and (part == "overall" or cats[i] == part)
                for i in range(len(ids))
            ], dtype=bool)

    # Lexical MAS baseline per stratum & partition
    lexical_out = {}
    for st_name in ("all", "clean"):
        lexical_out[st_name] = {}
        for part in PARTITIONS + ("overall",):
            m = strata_masks[st_name][part]
            lm = lex_tf["lex_rel_multi"][m]
            lu = lex_tf["lex_rel_uniq"][m]
            tf_m = lex_tf["tfidf_margin"][m]
            lexical_out[st_name][part] = {
                "n": int(m.sum()),
                "multiset_1to1_primary": {
                    "mean_rel_mas": _boot_mean(lm, _det_seed(f"57|lexm|{st_name}|{part}|mean"), args.n_boot),
                    "hit_rate_gt0": _boot_mean((lm > 0.0).astype(np.float64), _det_seed(f"57|lexm|{st_name}|{part}|hit"), args.n_boot),
                    "pearson_with_tfidf_margin": round(float(pearsonr(lm, tf_m)[0]), 5) if np.std(lm) > 0 else None,
                    "spearman_with_tfidf_margin": round(float(spearmanr(lm, tf_m)[0]), 5) if np.std(lm) > 0 else None,
                },
                "unique_word_mutual_secondary": {
                    "mean_rel_mas": _boot_mean(lu, _det_seed(f"57|lexu|{st_name}|{part}|mean"), args.n_boot),
                    "hit_rate_gt0": _boot_mean((lu > 0.0).astype(np.float64), _det_seed(f"57|lexu|{st_name}|{part}|hit"), args.n_boot),
                },
                "tfidf_margin_hit_rate": _boot_mean((tf_m > 0.0).astype(np.float64), _det_seed(f"57|tf|{st_name}|{part}|hit"), args.n_boot),
            }

    # Per-model results across all depths, strata, and partitions
    models_out = {}
    for mk, (rel, qa, qd) in mas_by_model.items():
        models_out[mk] = {}
        for st_name in ("all", "clean"):
            models_out[mk][st_name] = {}
            for di, dtg in enumerate(DEPTH_TAGS):
                models_out[mk][st_name][dtg] = {}
                for part in PARTITIONS + ("overall",):
                    m = strata_masks[st_name][part]
                    r_sub = rel[m, di]
                    h_sub = (r_sub > 0.0).astype(np.float64)
                    tf_sub = lex_tf["tfidf_margin"][m]
                    is_primary = bool(st_name == "clean" and part == "far_vs_near" and dtg == "d50")
                    models_out[mk][st_name][dtg][part] = {
                        "n": int(m.sum()),
                        "is_primary_cell_57d": is_primary,
                        "descriptive": not is_primary,
                        "mean_mas_analogy": round(float(qa[m, di].mean()), 5),
                        "mean_mas_distractor": round(float(qd[m, di].mean()), 5),
                        "mean_rel_mas": _boot_mean(r_sub, _det_seed(f"57|{mk}|{st_name}|{dtg}|{part}|mean"), args.n_boot),
                        "hit_rate_gt0": _boot_mean(h_sub, _det_seed(f"57|{mk}|{st_name}|{dtg}|{part}|hit"), args.n_boot),
                        "pearson_with_tfidf_margin": round(float(pearsonr(r_sub, tf_sub)[0]), 5) if np.std(r_sub) > 0 else None,
                        "spearman_with_tfidf_margin": round(float(spearmanr(r_sub, tf_sub)[0]), 5) if np.std(r_sub) > 0 else None,
                    }

    # ONE PRIMARY CELL (57d): far_vs_near, clean (n = 98), 50% depth (d50)
    m_prim = strata_masks["clean"]["far_vs_near"]
    di_emb, di_50 = DEPTH_TAGS.index("emb"), DEPTH_TAGS.index("d50")
    primary_57d = {
        "cell": "far_vs_near | clean | d50 (50% depth)",
        "n_items": int(m_prim.sum()),
        "lexical_mas_reference": lexical_out["clean"]["far_vs_near"]["multiset_1to1_primary"],
    }
    for mk in ("gemma4_31b", "base_student"):
        if mk in mas_by_model:
            rel_m = mas_by_model[mk][0]
            h50 = (rel_m[m_prim, di_50] > 0.0).astype(np.float64)
            hemb = (rel_m[m_prim, di_emb] > 0.0).astype(np.float64)
            s50 = _boot_mean(h50, _det_seed(f"57d|prim|{mk}|h50"), args.n_boot)
            semb = _boot_mean(hemb, _det_seed(f"57d|prim|{mk}|hemb"), args.n_boot)
            vs_emb = _boot_paired_diff(h50, hemb, _det_seed(f"57d|prim|{mk}|vs_emb"), args.n_boot)
            vs_emb_mean = _boot_paired_diff(rel_m[m_prim, di_50], rel_m[m_prim, di_emb], _det_seed(f"57d|prim|{mk}|vs_emb_m"), args.n_boot)
            above_50 = bool(s50["ci95"][0] > 0.50)
            above_emb = bool(vs_emb["sig_gt_0"])
            primary_57d[mk] = {
                "hit_rate_d50": s50,
                "hit_rate_emb": semb,
                "hit_rate_d50_minus_emb": vs_emb,
                "mean_rel_mas_d50_minus_emb": vs_emb_mean,
                "hit_rate_gt_50pct_ci": above_50,
                "hit_rate_gt_emb_paired_ci": above_emb,
                "passes_both_57d_checks": bool(above_50 and above_emb),
            }
    if "pure_jpl_s101" in mas_by_model and "pure_shuf_s101" in mas_by_model:
        rj = mas_by_model["pure_jpl_s101"][0][m_prim, di_50]
        rs = mas_by_model["pure_shuf_s101"][0][m_prim, di_50]
        primary_57d["pure_jpl_s101_minus_pure_shuf_s101"] = {
            "pure_jpl_hit_rate_d50": _boot_mean((rj > 0.0).astype(np.float64), _det_seed("57d|jpl|h"), args.n_boot),
            "pure_shuf_hit_rate_d50": _boot_mean((rs > 0.0).astype(np.float64), _det_seed("57d|shuf|h"), args.n_boot),
            "hit_rate_diff_paired": _boot_paired_diff((rj > 0.0).astype(np.float64), (rs > 0.0).astype(np.float64), _det_seed("57d|jpl_vs_shuf|h"), args.n_boot),
            "mean_rel_mas_diff_paired": _boot_paired_diff(rj, rs, _det_seed("57d|jpl_vs_shuf|m"), args.n_boot),
        }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "zero_arn_text_stored": True,
        "test": "ITEM_57_ARN_TOKEN_LEVEL_MUTUAL_ALIGNMENT_SCORE_MAS",
        "method_citation": "Mutual Alignment Score (MAS), Lee et al. 2025 (arXiv 2511.20344); standalone encoding, token 0 excluded, Spec 8b BOS convention.",
        "arn_meta": arn_meta,
        "models_meta": models_meta,
        "primary_cell_57d": primary_57d,
        "lexical_mas_baseline": lexical_out,
        "by_model": models_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"[ITEM57:ANALYZE DONE] models={list(mas_by_model.keys())} | saved -> {args.out_json} in {report['elapsed_sec']}s", flush=True)
    print("PRIMARY 57d:", json.dumps(primary_57d, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("teachers-mlx", "student-gpu", "analyze-cpu"), required=True)
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--leak-audit-json", type=Path, default=JPL_V4 / "exploratory_test_r1_rep_arn_leak_audit.json")
    ap.add_argument("--adapters-dir", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=16)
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
