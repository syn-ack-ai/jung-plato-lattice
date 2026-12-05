#!/usr/bin/env python3
"""Exploratory Item 134 — Reviewer Checks (129a & 130) Under the Whole-Story Word-Position Mean Read
(Mac Studio MLX Extract + CPU Score; Forward Passes Only, ZERO Training, ZERO paper/ Edits).

STATUS: EXPLORATORY_UNREGISTERED (Reviewer Checks Under the Whole-Story Read + Referee Note Point 5).

Protocol:
  - Enforces the exact Item 85 native-format BOS rule on EVERY model and BOTH neutral-corpus frames
    and probe states (`bos_rate == 1.0` asserted for `native: bos`: gemma4_31b, gemma4_e4b, llama31_8b,
    mistral7b; `bos_rate == 0.0` asserted for `native: none`: qwen38_27b, qwen35_9b, inkling2_mini,
    phi4_mini, olmo3_7b).
  - Part 129a (World Myth 600 train / 380 eval 7-model tree, 4 linkages, 1,000 resamples):
      * Same 7 models (`gemma4_31b, qwen38_27b, inkling2_mini, llama31_8b, mistral7b, phi4_mini, olmo3_7b`),
        same 6 depths (`15/30/50/70/85/90%`, `inkling2_mini` at structural rule loop-exit visits
        `v5/v17/v29/v41/v47/v47`), same `600 train / 380 eval` passage manifest (`s7d.build_subset_manifest`),
        same 2-fold train-CV Ridge fixed maps (`k=256` train PCA), same `d(i,j) = 1 - 0.5*(R^2_ij + R^2_ji)`,
        same 4 linkages (`average, complete, single, ward`) & 1,000 eval-passage resamples with exact recentering.
      * States read as `word_mean` (mean over last sub-token of every Unicode word `[^\\W_]+`, excl. tok 0;
        `all_tok_mean` `h[1:].mean(0)` also captured as zero-cost diagnostic), reported side by side with the
        existing Item 129a clause-end read at every depth.
  - Part 130 (Role clustering & Varimax vs. in-domain word-count family, 30% depth):
      * Shared-space frame explicitly stated: `C5_word_mean_30pct` fitted on the 2,398 neutral Sec. 4.1
        passages (`gut+proc+chat`, `passages.jsonl`) via top-256 PCA + 10-iter GPA + Procrustes across the
        exact 5 published C5 teachers (`gemma4_e4b, qwen35_9b, llama31_8b, mistral7b, inkling2_mini`),
        reported with BOTH `inkling2_mini @ v47` (matching published C5 final visit) AND `inkling2_mini @ v17`
        (30% structural rule loop-exit sensitivity), PLUS `C5_clause_end_30pct` (mean over clause-end read
        positions) beside the existing Item 130 published `C5` (`h[1:].mean` all-token mean) read!
      * Runs the exact Item 130b-130e in-domain PCA (`w = 8..256`) k-means clustering + Varimax pipeline on
        the 320 Jung-inspired (`named_arch235`) and 320 workplace (`nonjung_roles237`) role stories against
        the identical declared 130e lexical-baseline family.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
REPO_ARCH = REPO_ROOT / "bench" / "archetypes"
E258_DIR = SYS_ROOT / "exp258_code_lattice"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
SPEC7D_CACHE_DIR = SYS_ROOT / "exp_spec7d_inkling48_cache"
PLATO_DIR = SYS_ROOT / "bench" / "archetypes" / "fluent" / "plato"
CACHE_DIR = SYS_ROOT / "exp_item134_whole_story_reviewer_cache"

for _p in (str(REPO_ARCH), str(REPO_ARCH / "fluent"), str(E258_DIR), str(E264_DIR), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import arch_rot229 as AR  # noqa: E402
import extract_and_align_code_lattice as cl  # noqa: E402
import extract_prereg_item133_part_a_positive_control_mlx as ext133m  # noqa: E402
import extract_world_myth_5fam_mlx as e264  # noqa: E402
import named_arch235 as NA235  # noqa: E402
import nonjung_roles237 as NJ237  # noqa: E402
import plato_data as PD  # noqa: E402
import run_exploratory_item52c_wm_upgma_branch_support_cpu as i52c  # noqa: E402
import run_exploratory_item129_reviewer_checks_lyon_cpu as i129  # noqa: E402
import run_exploratory_item130_in_domain_pca_clustering_varimax_cpu as i130  # noqa: E402
import run_exploratory_spec7d_inkling_48visit_depth_map_mlx_cpu as s7d  # noqa: E402
import run_prereg_item119_pattern_privilege_p2_cpu as i119  # noqa: E402

ALL_7 = i129.ALL_7
C5_5 = tuple(PD.CONSENSUS_KEYS)  # ("gemma4_e4b", "qwen35_9b", "llama31_8b", "mistral7b", "inkling2_mini")
ALL_DEPTHS = (15, 30, 50, 70, 85, 90)
DEPTH_FRACS = {15: 0.15, 30: 0.30, 50: 0.50, 70: 0.70, 85: 0.85, 90: 0.90}
RULE_VISITS = {15: 5, 30: 17, 50: 29, 70: 41, 85: 47, 90: 47}
LINKAGES_4 = ("average", "complete", "single", "ward")
UNICODE_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)

DEFAULT_OUT_JSON = JPL_V4 / "exploratory_item129a_130_whole_story_read_report.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def resolve_model_paths() -> Dict[str, str]:
    home = Path.home()
    qwen35_lm = home / ".lmstudio/models/lmstudio-community/Qwen3.5-9B-MLX-8bit"
    qwen38_lm = home / ".lmstudio/models/lmstudio-community/Qwen3.8-27B-MLX-8bit"
    return {
        "gemma4_31b": os.environ.get("GEMMA4_31B_MLX", "mlx-community/gemma-4-31b-it-4bit"),
        "qwen38_27b": os.environ.get("QWEN38_27B_MLX", str(qwen38_lm) if qwen38_lm.exists() else "lmstudio-community/Qwen3.8-27B-MLX-8bit"),
        "gemma4_e4b": os.environ.get("GEMMA4_E4B_MLX", "mlx-community/gemma-4-E4B-it-bf16"),
        "qwen35_9b": os.environ.get("QWEN35_9B_MLX", str(qwen35_lm) if qwen35_lm.exists() else "lmstudio-community/Qwen3.5-9B-MLX-8bit"),
        "llama31_8b": os.environ.get("LLAMA31_MLX", "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"),
        "mistral7b": os.environ.get("MISTRAL7B_MLX", "mlx-community/Mistral-7B-Instruct-v0.3-4bit"),
        "inkling2_mini": os.environ.get("INKLING2_MLX", "mlx-community/Inkling-2-Mini-4bit"),
        "phi4_mini": os.environ.get("PHI4_MLX", "mlx-community/Phi-4-mini-instruct-4bit"),
        "olmo3_7b": os.environ.get("OLMO3_MLX", "mlx-community/Olmo-3-7B-Instruct-4bit"),
    }


def _split_clause_segs(text: str, n_pts: int = 8) -> List[str]:
    text = text.strip()
    if not text:
        return []
    cands = [m.end() for m in re.finditer(r"(?:[.!?;:]|\n)\s+", text)]
    if len(cands) < n_pts:
        cands = sorted(set(cands) | {m.end() for m in re.finditer(r",\s+", text)})
    L = len(text)
    if not cands:
        cands = [m.end() for m in re.finditer(r"\s+", text)]
    chosen = []
    for k in range(1, n_pts):
        tgt = int(round(L * k / n_pts))
        best = min(cands, key=lambda c: abs(c - tgt)) if cands else tgt
        if 15 <= best <= L - 15 and (not chosen or best - chosen[-1] >= 15):
            chosen.append(best)
    chosen.append(L)
    segs = []
    prev = 0
    for pos in chosen:
        if pos > prev:
            segs.append(text[prev:pos])
            prev = pos
    return segs


def _encode_word_and_clause(
    hf_tok,
    text: str,
    segs: Sequence[str],
    native_requires_bos: bool,
    bos_id: int | None,
    max_len: int = 512,
) -> Tuple[List[int], List[int], List[int], bool]:
    enc = hf_tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    offsets = list(enc["offset_mapping"])
    bos_added = False
    if native_requires_bos:
        assert bos_id is not None
        if not ids or ids[0] != bos_id:
            ids = [bos_id] + ids
            offsets = [(0, 0)] + offsets
        bos_added = True
    if len(ids) > max_len:
        ids = ids[:max_len]
        offsets = offsets[:max_len]
    T = len(ids)
    assert T >= 2
    min_tok = 1

    # Word-end token indices (last sub-token of every Unicode word [^\W_]+, excl tok 0)
    word_ends: List[int] = []
    ti = min_tok
    for m in UNICODE_WORD_RE.finditer(text):
        ws, we = m.span()
        while ti < T and offsets[ti][1] <= ws:
            ti += 1
        last_t = -1
        tj = ti
        while tj < T and offsets[tj][0] < we:
            if offsets[tj][1] > ws:
                last_t = tj
            tj += 1
        if last_t >= min_tok:
            word_ends.append(last_t)
    if not word_ends:
        word_ends = list(range(min_tok, T))

    # Clause-end token indices
    clause_ends: List[int] = []
    acc = 0
    for s in segs:
        acc += len(s)
        ce = -1
        for k in range(min_tok, T):
            if offsets[k][1] <= acc and offsets[k][1] > offsets[k][0]:
                ce = k
        if ce >= min_tok:
            clause_ends.append(ce)
    if not clause_ends:
        clause_ends = [T - 1]
    return ids, word_ends, clause_ends, bos_added


def _load_wm_600_380() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    tr_rows, ev_rows, chosen_tr, ev_aligned, meta = s7d.build_subset_manifest()
    ink_d = np.load(SPEC7D_CACHE_DIR / "inkling2_mini_48visits_wm600_ev380.npz")
    tr_ok_sub = ink_d["tr_ok"].astype(bool)
    ev_ok_sub = ink_d["ev_ok"].astype(bool)
    tr_sel = [tr_rows[ridx] for ii, ridx in enumerate(chosen_tr) if tr_ok_sub[ii]]
    ev_sel = [ev_rows[ridx] for ii, ridx in enumerate(ev_aligned) if ev_ok_sub[ii]]
    assert len(ev_sel) == 380, f"Expected 380 eval WM passages, got {len(ev_sel)}"
    return tr_sel, ev_sel, meta


def _load_sec41_neutral_and_roles() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    sec41_tr = [json.loads(l) for l in open(PLATO_DIR / "passages.jsonl", encoding="utf-8") if l.strip()]
    neutral_rows = [r for r in sec41_tr if str(r.get("domain", "")) in i119.NEUTRAL_DOMAINS]
    assert len(neutral_rows) == 2398
    j_rows = NA235.load_named_arch_data()
    w_rows = NJ237.load_nonjung_data()
    assert len(j_rows) == 320 and len(w_rows) == 320
    return neutral_rows, j_rows, w_rows


def _extract_model_mlx(
    model_key: str,
    model_path: str,
    do_129a: bool,
    do_130: bool,
    wm_tr: List[Dict[str, Any]],
    wm_ev: List[Dict[str, Any]],
    neutral_rows: List[Dict[str, Any]],
    j_rows: List[Dict[str, Any]],
    w_rows: List[Dict[str, Any]],
) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_129 = CACHE_DIR / f"item134_129a_wm_{model_key}.npz"
    out_130 = CACHE_DIR / f"item134_130_c5_{model_key}.npz"
    need_129 = do_129a and not out_129.exists()
    need_130 = do_130 and not out_130.exists()
    if not need_129 and not need_130:
        print(f"[ITEM134:EXT] {model_key}: all requested caches already exist — skipping.", flush=True)
        return

    import mlx.core as mx
    from mlx_lm import load as mlx_load
    from transformers import AutoTokenizer

    mx.set_cache_limit(2 << 30)
    t0 = time.time()
    print(f"[ITEM134:EXT] Loading {model_key} ({model_path}) need_129={need_129} need_130={need_130}...", flush=True)
    model, tok_mlx = mlx_load(model_path)
    hf_tok = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    native_req_bos, bos_id, bos_meta = ext133m._detect_native_bos_85(hf_tok, tok_mlx)
    print(f"[ITEM134:EXT] {model_key}: BOS={bos_meta['native_bos_status']} bos_id={bos_id} (meta={bos_meta})", flush=True)

    layers, n_visits = e264.find_layers_and_visits(model)
    if model_key == "inkling2_mini":
        assert n_visits == 48, f"Expected 48 visits for inkling2_mini, got {n_visits}"
        tgt_visit_6 = dict(RULE_VISITS)  # {15:5, 30:17, 50:29, 70:41, 85:47, 90:47}
        visits_needed = sorted(set(tgt_visit_6.values()) | {17, 47})
    else:
        tgt_visit_6 = {d: max(1, min(n_visits - 2, int(round(DEPTH_FRACS[d] * (n_visits - 1))))) for d in ALL_DEPTHS}
        visits_needed = sorted(set(tgt_visit_6.values()))
    visits_needed_set = set(visits_needed)
    print(f"[ITEM134:EXT] {model_key}: phys_L={len(layers)} n_visits={n_visits} tgt_visit_6={tgt_visit_6}", flush=True)

    rec_buf: Dict[int, Any] = {}
    visit_ctr = [0]
    layer_ids = {id(blk) for blk in layers}
    patched = {}
    for blk in layers:
        cls = type(blk)
        if cls not in patched:
            orig = cls.__call__
            patched[cls] = orig

            def make_hook(orig_fn):
                def hooked(self, *a, **k):
                    out = orig_fn(self, *a, **k)
                    if id(self) in layer_ids:
                        vi = visit_ctr[0]
                        visit_ctr[0] = vi + 1
                        if vi in visits_needed_set:
                            h = out[0] if isinstance(out, tuple) else out
                            rec_buf[vi] = h[0]
                    return out
                return hooked

            cls.__call__ = make_hook(orig)

    def _run_corpus(rows: List[Dict[str, Any]], segs_key: str | None, wanted_visits: Sequence[int], tag: str):
        N = len(rows)
        wm_acc: Dict[int, List[np.ndarray]] = {v: [] for v in wanted_visits}
        am_acc: Dict[int, List[np.ndarray]] = {v: [] for v in wanted_visits}
        ce_acc: Dict[int, List[np.ndarray]] = {v: [] for v in wanted_visits}
        bos_flags = np.zeros(N, dtype=np.int8)
        first_toks = np.zeros(N, dtype=np.int32)
        ts = time.time()
        for i, r in enumerate(rows):
            txt = str(r["text"])
            segs = r[segs_key] if (segs_key and segs_key in r and r[segs_key]) else _split_clause_segs(txt, n_pts=8)
            ids, w_idxs, c_idxs, b_add = _encode_word_and_clause(hf_tok, txt, segs, native_req_bos, bos_id, max_len=512)
            bos_flags[i] = 1 if b_add else 0
            first_toks[i] = int(ids[0])
            rec_buf.clear()
            visit_ctr[0] = 0
            _ = model(mx.array([ids], dtype=mx.int32))
            assert visit_ctr[0] == n_visits, f"{model_key}: expected {n_visits} visits, got {visit_ctr[0]}"
            w_mx = mx.array(w_idxs, dtype=mx.int32)
            c_mx = mx.array(c_idxs, dtype=mx.int32)
            eval_list = []
            triples = {}
            for v in wanted_visits:
                h = rec_buf[v].astype(mx.float32)
                w_vec = h[w_mx].mean(axis=0)
                a_vec = h[1:].mean(axis=0)
                c_vec = h[c_mx].mean(axis=0)
                triples[v] = (w_vec, a_vec, c_vec)
                eval_list.extend([w_vec, a_vec, c_vec])
            mx.eval(*eval_list)
            for v in wanted_visits:
                wv, av, cv = triples[v]
                wm_acc[v].append(np.array(wv, dtype=np.float32))
                am_acc[v].append(np.array(av, dtype=np.float32))
                ce_acc[v].append(np.array(cv, dtype=np.float32))
            if (i + 1) % 300 == 0 or (i + 1) == N:
                print(f"  [{model_key}:{tag}] {i + 1}/{N} ({time.time() - ts:.1f}s)", flush=True)
        bos_rate = float(np.mean(bos_flags))
        if native_req_bos:
            assert bos_rate == 1.0 and bool(np.all(first_toks == bos_id)), f"BOS GATE FAILED on {model_key}:{tag}"
        else:
            assert bos_rate == 0.0, f"NO-BOS GATE FAILED on {model_key}:{tag}"
        return (
            {v: np.stack(wm_acc[v], axis=0) for v in wanted_visits},
            {v: np.stack(am_acc[v], axis=0) for v in wanted_visits},
            {v: np.stack(ce_acc[v], axis=0) for v in wanted_visits},
            bos_flags,
            first_toks,
        )

    try:
        if need_129:
            w_vis = sorted(set(tgt_visit_6.values()))
            tr_wm, tr_am, _, tr_bos, tr_ft = _run_corpus(wm_tr, "segs", w_vis, "129a_tr")
            ev_wm, ev_am, _, ev_bos, ev_ft = _run_corpus(wm_ev, "segs", w_vis, "129a_ev")
            save_d: Dict[str, Any] = {
                "native_bos_status": np.array(bos_meta["native_bos_status"]),
                "bos_rate": np.array(float(np.mean(np.concatenate([tr_bos, ev_bos])))),
                "bos_id": np.array(-1 if bos_id is None else int(bos_id), dtype=np.int32),
                "n_visits": np.array(int(n_visits), dtype=np.int32),
            }
            for d in ALL_DEPTHS:
                v = tgt_visit_6[d]
                save_d[f"tr_word_mean_d{d}"] = tr_wm[v]
                save_d[f"ev_word_mean_d{d}"] = ev_wm[v]
                save_d[f"tr_all_tok_mean_d{d}"] = tr_am[v]
                save_d[f"ev_all_tok_mean_d{d}"] = ev_am[v]
                save_d[f"visit_d{d}"] = np.array(int(v), dtype=np.int32)
            tmp = out_129.with_suffix(".tmp.npz")
            np.savez(tmp, **save_d)
            os.replace(tmp, out_129)
            print(f"[ITEM134:EXT] Saved {out_129.name} ({time.time() - t0:.1f}s)", flush=True)

        if need_130:
            v30 = tgt_visit_6[30]
            w_vis130 = [17, 47] if model_key == "inkling2_mini" else [v30]
            neu_wm, neu_am, neu_ce, neu_bos, _ = _run_corpus(neutral_rows, "segs", w_vis130, "130_neu")
            j_wm, j_am, j_ce, j_bos, _ = _run_corpus(j_rows, None, w_vis130, "130_jung")
            w_wm, w_am, w_ce, w_bos, _ = _run_corpus(w_rows, None, w_vis130, "130_work")
            save_130: Dict[str, Any] = {
                "native_bos_status": np.array(bos_meta["native_bos_status"]),
                "bos_rate": np.array(float(np.mean(np.concatenate([neu_bos, j_bos, w_bos])))),
                "bos_id": np.array(-1 if bos_id is None else int(bos_id), dtype=np.int32),
                "v30": np.array(int(v30), dtype=np.int32),
            }
            if model_key == "inkling2_mini":
                for tag_v, vv in (("v47", 47), ("v17", 17)):
                    save_130[f"neu_word_mean_{tag_v}"] = neu_wm[vv]
                    save_130[f"neu_all_tok_mean_{tag_v}"] = neu_am[vv]
                    save_130[f"neu_clause_end_{tag_v}"] = neu_ce[vv]
                    save_130[f"jung_word_mean_{tag_v}"] = j_wm[vv]
                    save_130[f"jung_all_tok_mean_{tag_v}"] = j_am[vv]
                    save_130[f"jung_clause_end_{tag_v}"] = j_ce[vv]
                    save_130[f"work_word_mean_{tag_v}"] = w_wm[vv]
                    save_130[f"work_all_tok_mean_{tag_v}"] = w_am[vv]
                    save_130[f"work_clause_end_{tag_v}"] = w_ce[vv]
            else:
                save_130["neu_word_mean"] = neu_wm[v30]
                save_130["neu_all_tok_mean"] = neu_am[v30]
                save_130["neu_clause_end"] = neu_ce[v30]
                save_130["jung_word_mean"] = j_wm[v30]
                save_130["jung_all_tok_mean"] = j_am[v30]
                save_130["jung_clause_end"] = j_ce[v30]
                save_130["work_word_mean"] = w_wm[v30]
                save_130["work_all_tok_mean"] = w_am[v30]
                save_130["work_clause_end"] = w_ce[v30]
            tmp = out_130.with_suffix(".tmp.npz")
            np.savez(tmp, **save_130)
            os.replace(tmp, out_130)
            print(f"[ITEM134:EXT] Saved {out_130.name} ({time.time() - t0:.1f}s)", flush=True)
    finally:
        for cls, orig in patched.items():
            cls.__call__ = orig
        rec_buf.clear()
        del layers, model, tok_mlx, hf_tok
        gc.collect()
        mx.clear_cache()


def _score_129a_whole_story(
    wm_tr: List[Dict[str, Any]],
    wm_ev: List[Dict[str, Any]],
    read_key: str = "word_mean",
    n_boot: int = 1000,
) -> Dict[str, Any]:
    n_tr = len(wm_tr)
    n_ev = len(wm_ev)
    tr_ids = [str(r["id"]) for r in wm_tr]
    uniq_tr = sorted(set(tr_ids))
    rng_f = np.random.default_rng(2588)
    perm = rng_f.permutation(len(uniq_tr))
    g2fold = {uniq_tr[idx]: int(pos % 2) for pos, idx in enumerate(perm)}
    tr_folds = np.array([g2fold[g] for g in tr_ids], dtype=np.int32)

    ev_gids = np.arange(n_ev, dtype=np.int32)
    g_npts = np.ones(n_ev, dtype=np.float64)

    raw = {m: np.load(CACHE_DIR / f"item134_129a_wm_{m}.npz", allow_pickle=False) for m in ALL_7}
    bos_audit = {
        m: {
            "native_bos_status": str(raw[m]["native_bos_status"].item()),
            "bos_rate": round(float(raw[m]["bos_rate"].item()), 4),
            "bos_id": int(raw[m]["bos_id"].item()),
        }
        for m in ALL_7
    }

    by_depth: Dict[str, Any] = {}
    for dep in ALL_DEPTHS:
        dk = f"depth_{dep}"
        Z_tr, Z_ev = {}, {}
        for m in ALL_7:
            Xtr = raw[m][f"tr_{read_key}_d{dep}"].astype(np.float64)
            Xev = raw[m][f"ev_{read_key}_d{dep}"].astype(np.float64)
            ztr, zev, _ = cl.pca_project(Xtr, Xev, d_out=256)
            Z_tr[m], Z_ev[m] = ztr, zev

        n = len(ALL_7)
        g_sse_mat = np.zeros((n, n, n_ev), dtype=np.float64)
        g_ysum = np.zeros((n, n_ev, 256), dtype=np.float64)
        g_ysq = np.zeros((n, n_ev), dtype=np.float64)
        r2_full = np.ones((n, n), dtype=np.float64)

        for j, mj in enumerate(ALL_7):
            Yev = Z_ev[mj]
            g_ysum[j] = Yev
            g_ysq[j] = np.sum(Yev ** 2, axis=1)

        for i, mi in enumerate(ALL_7):
            for j, mj in enumerate(ALL_7):
                if i == j:
                    continue
                fit = i52c._fit_ridge_fixed_map(Z_tr[mi], Z_tr[mj], Z_ev[mi], Z_ev[mj], tr_folds, ev_gids, n_ev)
                r2_full[i, j] = fit["r2_frob"]
                g_sse_mat[i, j] = fit["g_sse"]

        dist_full = np.maximum(0.0, 1.0 - 0.5 * (r2_full + r2_full.T))
        np.fill_diagonal(dist_full, 0.0)

        seed_b = i129._det_seed(f"item52c|wm_rule_upgma|{dk}")
        rng = np.random.default_rng(seed_b)
        idx = rng.integers(0, n_ev, size=(n_boot, n_ev))
        W = np.zeros((n_boot, n_ev), dtype=np.float64)
        np.add.at(W, (np.repeat(np.arange(n_boot), n_ev), idx.ravel()), 1.0)
        N_pts_b = W @ g_npts
        ysq_b = W @ g_ysq.T
        sst_b = np.empty((n_boot, n), dtype=np.float64)
        for j in range(n):
            ysum_b_j = W @ g_ysum[j]
            sst_b[:, j] = ysq_b[:, j] - np.sum(ysum_b_j ** 2, axis=1) / np.maximum(1.0, N_pts_b)
        sst_b = np.maximum(1e-12, sst_b)

        r2_b = np.ones((n_boot, n, n), dtype=np.float64)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                r2_b[:, i, j] = 1.0 - (W @ g_sse_mat[i, j]) / sst_b[:, j]
        dist_b = np.maximum(0.0, 1.0 - 0.5 * (r2_b + np.swapaxes(r2_b, 1, 2)))
        for i in range(n):
            dist_b[:, i, i] = 0.0

        by_link = {}
        for link in LINKAGES_4:
            full_t = i129._decode_tree_any_linkage(dist_full, ALL_7, link)
            ratios = np.empty(n_boot, dtype=np.float64)
            sing_counts: Dict[str, int] = {}
            for b in range(n_boot):
                bt = i129._decode_tree_any_linkage(dist_b[b], ALL_7, link)
                ratios[b] = bt["last_to_penultimate_ratio"]
                rs = str(bt["root_singleton"])
                sing_counts[rs] = sing_counts.get(rs, 0) + 1
            rs_full = full_t["root_singleton"]
            rs_sup = sing_counts.get(str(rs_full), 0) / float(n_boot)
            by_link[link] = {
                "last_joining_model": rs_full,
                "last_joining_support": round(rs_sup, 4),
                "root_singleton_distribution": {k: round(v / float(n_boot), 4) for k, v in sorted(sing_counts.items(), key=lambda kv: -kv[1])[:4]},
                "last_join_distance_h": round(full_t["last_join_distance_h"], 5),
                "penultimate_join_distance_h": round(full_t["penultimate_join_distance_h"], 5),
                "last_to_penultimate_ratio": round(full_t["last_to_penultimate_ratio"], 4),
                "last_to_penultimate_ratio_ci95": [round(float(np.percentile(ratios, 2.5)), 4), round(float(np.percentile(ratios, 97.5)), 4)],
                "cophenetic_r": round(full_t["cophenetic_r"], 4),
                "merges": full_t["merges"],
                "non_euclidean_note": "dissimilarities are 1 - sym_R^2 (not Euclidean)" if link == "ward" else None,
            }
        by_depth[dk] = {
            "depth_pct": dep,
            "mean_offdiag_r2": round(float((r2_full.sum() - n) / (n * (n - 1))), 5),
            "by_linkage": by_link,
        }
    return {
        "read_position": read_key,
        "n_train_passages": n_tr,
        "n_eval_passages": n_ev,
        "n_boot": n_boot,
        "bos_audit": bos_audit,
        "by_depth": by_depth,
    }


def _build_c5_projected(
    raw130: Dict[str, Any],
    read_key: str,
    ink_visit_tag: str = "v47",
    d_plato: int = 256,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Fit neutral-text C5 frame (2,398 Sec. 4.1 passages, top-256 PCA + 10-iter GPA + Procrustes)
    strictly on the 5 C5 teachers under `read_key`, and project the 320 Jung & 320 workplace stories."""
    pca_params = {}
    Z_neu = {}
    for m in C5_5:
        sfx = f"_{ink_visit_tag}" if m == "inkling2_mini" else ""
        X_neu = raw130[m][f"neu_{read_key}{sfx}"].astype(np.float64)
        mu, V, rms, Z = AR.fit_pca_params(X_neu, d_out=d_plato)
        pca_params[m] = (mu, V, rms)
        Z_neu[m] = Z

    cons5_Z = [Z_neu[m] for m in C5_5]
    C5_tr, _, _, _, _ = PD.generalized_procrustes_consensus(cons5_Z, cons5_Z, n_iters=10)
    to_c5 = {m: PD.fit_procrustes_map(Z_neu[m], C5_tr) for m in C5_5}

    def _proj_set(prefix: str) -> np.ndarray:
        mapped = []
        for m in C5_5:
            sfx = f"_{ink_visit_tag}" if m == "inkling2_mini" else ""
            X = raw130[m][f"{prefix}_{read_key}{sfx}"].astype(np.float64)
            mu, V, rms = pca_params[m]
            Z = ((X - mu) @ V) / rms
            mapped.append(PD.apply_procrustes_map(Z, to_c5[m]))
        return np.mean(np.stack(mapped, axis=0), axis=0)

    meta = {
        "frame_name": f"C5_{read_key}_30pct_ink_{ink_visit_tag}",
        "teachers": list(C5_5),
        "neutral_corpus": "Sec. 4.1 passages.jsonl neutral domains (gut+proc+chat, n=2,398)",
        "read_position": read_key,
        "depth_pct": 30,
        "inkling_visit": ink_visit_tag,
        "pca_dim": d_plato,
        "gpa_iters": 10,
        "bos_audit": {
            m: {
                "native_bos_status": str(raw130[m]["native_bos_status"].item()),
                "bos_rate": round(float(raw130[m]["bos_rate"].item()), 4),
            }
            for m in C5_5
        },
    }
    return _proj_set("jung"), _proj_set("work"), meta


def _score_130_whole_story(
    neutral_rows: List[Dict[str, Any]],
    j_rows: List[Dict[str, Any]],
    w_rows: List[Dict[str, Any]],
    n_perm: int = 1000,
    n_boot: int = 2000,
) -> Dict[str, Any]:
    j_texts = [str(r["text"]) for r in j_rows]
    w_texts = [str(r["text"]) for r in w_rows]
    j_s = np.array([int(r["setting_id"]) for r in j_rows], dtype=np.int32)
    j_rn = sorted({str(r["archetype"]) for r in j_rows})
    j_r = np.array([j_rn.index(str(r["archetype"])) for r in j_rows], dtype=np.int32)
    w_s = np.array([int(r["setting_id"]) for r in w_rows], dtype=np.int32)
    w_rn = sorted({str(r["role"]) for r in w_rows})
    w_r = np.array([w_rn.index(str(r["role"])) for r in w_rows], dtype=np.int32)
    neutral_texts = [str(r["text"]) for r in neutral_rows]

    _, W_boot = i129._make_setting_boot_weights(40, n_boot, i130.BOOT_SEED_130)
    lex_j = i130._build_lexical_family_130e(j_texts, neutral_texts, j_r, j_s, "jung", W_boot, n_perm=n_perm)
    lex_w = i130._build_lexical_family_130e(w_texts, neutral_texts, w_r, w_s, "work", W_boot, n_perm=n_perm)

    raw130 = {m: np.load(CACHE_DIR / f"item134_130_c5_{m}.npz", allow_pickle=False) for m in C5_5}

    variants = [
        ("word_mean_ink_v47_primary", "word_mean", "v47"),
        ("word_mean_ink_v17_rule_sens", "word_mean", "v17"),
        ("clause_end_ink_v47_comparison", "clause_end", "v47"),
    ]
    out_vars: Dict[str, Any] = {}
    for vname, rk, iv in variants:
        print(f"[ITEM134:130] Scoring {vname} (read={rk}, ink={iv})...", flush=True)
        Xj, Xw, meta = _build_c5_projected(raw130, read_key=rk, ink_visit_tag=iv, d_plato=256)
        cj = i130._eval_in_domain_pca_curve(Xj, j_r, j_s, f"134|{vname}|jung", W_boot, n_perm=n_perm)
        cw = i130._eval_in_domain_pca_curve(Xw, w_r, w_s, f"134|{vname}|work", W_boot, n_perm=n_perm)
        comp = i130._score_model_against_lexical_130c(cj, cw, lex_j, lex_w, use_bonf3=False)
        vj = i130._varimax_130d_matched_spaces(Xj, j_r, j_rn, f"134|{vname}|jung")
        vw = i130._varimax_130d_matched_spaces(Xw, w_r, w_rn, f"134|{vname}|work")
        out_vars[vname] = {
            "frame_meta": meta,
            "jung_curve": i130._strip_curve(cj),
            "workplace_curve": i130._strip_curve(cw),
            "comparison_vs_lexical_130c_130e": comp,
            "varimax_130d": {"jung": vj, "workplace": vw},
        }
    return {
        "lexical_baseline_family_summary": {
            "jung_strongest_name": lex_j["strongest_lexical_role_k8_name"],
            "jung_strongest_role_ari": lex_j["strongest_lexical_role_k8_rec"]["role_k8"]["ari"],
            "workplace_strongest_name": lex_w["strongest_lexical_role_k8_name"],
            "workplace_strongest_role_ari": lex_w["strongest_lexical_role_k8_rec"]["role_k8"]["ari"],
        },
        "variants": out_vars,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 134: Reviewer Checks 129a & 130 under Whole-Story Word-Position Mean Read.")
    ap.add_argument("--phase", choices=("extract", "score", "all"), default="all")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()
    t0 = time.time()

    wm_tr, wm_ev, wm_meta = _load_wm_600_380()
    neutral_rows, j_rows, w_rows = _load_sec41_neutral_and_roles()
    mpaths = resolve_model_paths()

    if args.phase in ("extract", "all"):
        # Order: shared models first, then 130-only, then heavy 129a-only
        ext_plan = [
            ("llama31_8b", True, True),
            ("mistral7b", True, True),
            ("inkling2_mini", True, True),
            ("gemma4_e4b", False, True),
            ("qwen35_9b", False, True),
            ("phi4_mini", True, False),
            ("olmo3_7b", True, False),
            ("qwen38_27b", True, False),
            ("gemma4_31b", True, False),
        ]
        for mk, d129, d130 in ext_plan:
            _extract_model_mlx(mk, mpaths[mk], d129, d130, wm_tr, wm_ev, neutral_rows, j_rows, w_rows)

    if args.phase in ("score", "all"):
        print("[ITEM134] Scoring Part 129a (word_mean & all_tok_mean)...", flush=True)
        res_129a_wm = _score_129a_whole_story(wm_tr, wm_ev, read_key="word_mean", n_boot=1000)
        res_129a_am = _score_129a_whole_story(wm_tr, wm_ev, read_key="all_tok_mean", n_boot=1000)

        print("[ITEM134] Scoring Part 130 (C5_word_mean_30pct & C5_clause_end_30pct)...", flush=True)
        res_130 = _score_130_whole_story(neutral_rows, j_rows, w_rows, n_perm=1000, n_boot=2000)

        # Load existing Item 129 & Item 130 reports for direct side-by-side comparison
        ref129 = json.loads((JPL_V4 / "exploratory_item129_reviewer_checks_lyon_report.json").read_text(encoding="utf-8"))
        ref130 = json.loads((JPL_V4 / "exploratory_item130_in_domain_pca_clustering_varimax_report.json").read_text(encoding="utf-8"))

        # Check conclusion 1: Gemma 4 31B outlier from 50% depth across all 4 linkages
        gemma_all4_50_90_wm = all(
            res_129a_wm["by_depth"][f"depth_{d}"]["by_linkage"][lk]["last_joining_model"] == "gemma4_31b"
            for d in (50, 70, 85, 90)
            for lk in LINKAGES_4
        )
        gemma_avg_50_90_wm = all(
            res_129a_wm["by_depth"][f"depth_{d}"]["by_linkage"]["average"]["last_joining_model"] == "gemma4_31b"
            for d in (50, 70, 85, 90)
        )
        upgma_ratios_wm = {
            d: {
                "last": res_129a_wm["by_depth"][f"depth_{d}"]["by_linkage"]["average"]["last_joining_model"],
                "ratio": res_129a_wm["by_depth"][f"depth_{d}"]["by_linkage"]["average"]["last_to_penultimate_ratio"],
                "ci95": res_129a_wm["by_depth"][f"depth_{d}"]["by_linkage"]["average"]["last_to_penultimate_ratio_ci95"],
            }
            for d in ALL_DEPTHS
        }
        upgma_ratios_ce = {
            d: {
                "last": ref129["part_129a_family_tree_4linkages"]["by_depth"][f"depth_{d}"]["by_linkage"]["average"]["model_joining_last"],
                "ratio": ref129["part_129a_family_tree_4linkages"]["by_depth"][f"depth_{d}"]["by_linkage"]["average"]["last_to_penultimate_ratio"],
                "ci95": ref129["part_129a_family_tree_4linkages"]["by_depth"][f"depth_{d}"]["by_linkage"]["average"]["last_to_penultimate_ratio_boot1000_ci95"],
            }
            for d in ALL_DEPTHS
        }

        # Check conclusion 2: word counts matching shared space on role stories
        c130_wm = res_130["variants"]["word_mean_ink_v47_primary"]["comparison_vs_lexical_130c_130e"]
        c130_ref = ref130["published_neutral_C5_30pct"]["comparison_130c_130e"]
        jung_verdict_wm = c130_wm["jung"]["verdict_130c_130e"]
        work_verdict_wm = c130_wm["workplace"]["verdict_130c_130e"]

        conc1_changes = not gemma_all4_50_90_wm
        conc2_changes = (jung_verdict_wm != c130_ref["jung"]["verdict_130c_130e"]) or (
            work_verdict_wm != c130_ref["workplace"]["verdict_130c_130e"]
        )

        findings = [
            f"129a whole-story word_mean (Item 85 native-format BOS, 600/380 World Myth, 4 linkages x 6 depths): "
            f"gemma4_31b joins last across ALL 4 linkages at 50/70/85/90% = {gemma_all4_50_90_wm} "
            f"(UPGMA last & ratio 15/30/50/70/85/90%: "
            + ", ".join(f"{d}%={upgma_ratios_wm[d]['last']}:{upgma_ratios_wm[d]['ratio']}" for d in ALL_DEPTHS)
            + ").",
            f"130 whole-story C5_word_mean_30pct (ink_v47 frame, native BOS): "
            f"Jung best={c130_wm['jung']['own_best_width_comparison_130c']['model_best_role_ari']} "
            f"(w{c130_wm['jung']['own_best_width_comparison_130c']['model_best_width']}) vs word counts "
            f"{c130_wm['jung']['strongest_lexical_baseline_130e']['strongest_baseline_role_ari']} "
            f"(diff {c130_wm['jung']['strongest_lexical_baseline_130e']['diff_model_best_minus_strongest_lex']:+.5f}, "
            f"CI95 {c130_wm['jung']['strongest_lexical_baseline_130e']['paired_ci95']}, verdict='{jung_verdict_wm}'); "
            f"Workplace best={c130_wm['workplace']['own_best_width_comparison_130c']['model_best_role_ari']} "
            f"(w{c130_wm['workplace']['own_best_width_comparison_130c']['model_best_width']}) vs word counts "
            f"{c130_wm['workplace']['strongest_lexical_baseline_130e']['strongest_baseline_role_ari']} "
            f"(diff {c130_wm['workplace']['strongest_lexical_baseline_130e']['diff_model_best_minus_strongest_lex']:+.5f}, "
            f"CI95 {c130_wm['workplace']['strongest_lexical_baseline_130e']['paired_ci95']}, verdict='{work_verdict_wm}').",
            f"Reviewer conclusion 1 (Gemma 4 31B outlier from 50% depth) changes: {conc1_changes}. "
            f"Reviewer conclusion 2 (word counts matching shared space on role stories) changes: {conc2_changes}.",
        ]

        report = {
            "item": "129a_130_whole_story",
            "status": "COMPLETE",
            "exploratory_only": True,
            "bos_rule": "Item 85 native-format BOS (bos_rate == 1.0 asserted on gemma4/llama31/mistral, 0.0 on qwen/inkling/phi4/olmo3)",
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "wm_manifest_meta": wm_meta,
            "part_129a_word_mean": res_129a_wm,
            "part_129a_all_tok_mean_diag": res_129a_am,
            "part_129a_existing_clause_end_upgma_summary": upgma_ratios_ce,
            "part_130_whole_story_c5_30pct": res_130,
            "part_130_existing_published_c5_h1mean_summary": {
                "frame": "Published neutral C5 (30%, h[1:].mean all-token mean, native BOS)",
                "jung": c130_ref["jung"]["strongest_lexical_baseline_130e"],
                "jung_verdict": c130_ref["jung"]["verdict_130c_130e"],
                "workplace": c130_ref["workplace"]["strongest_lexical_baseline_130e"],
                "workplace_verdict": c130_ref["workplace"]["verdict_130c_130e"],
                "varimax_w8": {
                    "jung_c5": ref130["part_130d_varimax_in_domain_pca"]["published_neutral_C5_30pct"]["jung"]["in_domain_pca_w8"]["varimax_unnormalized_primary"]["hungarian_mean_abs_cos"],
                    "jung_tfidf": ref130["part_130d_varimax_in_domain_pca"]["tfidf_in_domain"]["jung"]["in_domain_pca_w8"]["varimax_unnormalized_primary"]["hungarian_mean_abs_cos"],
                    "work_c5": ref130["part_130d_varimax_in_domain_pca"]["published_neutral_C5_30pct"]["workplace"]["in_domain_pca_w8"]["varimax_unnormalized_primary"]["hungarian_mean_abs_cos"],
                    "work_tfidf": ref130["part_130d_varimax_in_domain_pca"]["tfidf_in_domain"]["workplace"]["in_domain_pca_w8"]["varimax_unnormalized_primary"]["hungarian_mean_abs_cos"],
                },
            },
            "conclusions_changed": {
                "gemma4_31b_outlier_from_50pct_all4_linkages_word_mean": gemma_all4_50_90_wm,
                "gemma4_31b_outlier_from_50pct_upgma_word_mean": gemma_avg_50_90_wm,
                "conclusion_1_gemma_outlier_changes": conc1_changes,
                "conclusion_2_word_counts_match_role_stories_changes": conc2_changes,
            },
            "findings": findings,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        tmp = args.out_json.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, args.out_json)
        print(f"ITEM134_WHOLE_STORY_REVIEWER_CHECKS_DONE saved={args.out_json} elapsed={report['elapsed_sec']}s", flush=True)
        for f in findings:
            print("  FINDING:", f, flush=True)


if __name__ == "__main__":
    main()
