"""Exploratory Measurement 1: Teacher NLL Ceiling & Student Gap Fraction Across Tokenizers.

STATUS: EXPLORATORY_UNREGISTERED. Committed prior to execution. Queued behind Phase A Tier 1.

On the four canonical evaluation sets:
  - `held_myth`             (375 Odyssey + Phantastes passages)
  - `held_gut_unseen_books` (427 Gutenberg passages from 162 completely unseen books)
  - `wikitext2`             (62 canonical articles)
  - `code_eval`             (399 unseen Python functions)

Computes exact 2-fold CV temperature-scaled (`cv2`) NLL (`T_GRID = 0.80..1.40`, item parity `i % 2`)
for each teacher model on the IDENTICAL reconstructed text strings, scored in:
  1. `nats_per_char`        (`total_cv2_nll / total_chars`) — directly comparable across tokenizers,
  2. `nats_per_word`        (`total_cv2_nll / total_words`) — directly comparable across tokenizers,
  3. `nats_per_qwen3_token` (`total_cv2_nll / total_qwen3_tokens`) — exact constant scaling on the
     same text stream (`nats_per_char * chars_per_qwen3_token`).

Three clean CLI phases (so CUDA same-tokenizer teachers & Mac M5 Max MLX cross-tokenizer teachers
can run on their respective hosts and merge losslessly):
  - `--phase export-and-cuda`: Exports the canonical 4-set text manifest (exact strings, char/word
    counts, Qwen3 token counts), evaluates `Qwen/Qwen3-0.6B` (base sanity check), `Qwen/Qwen3-1.7B`,
    and `Qwen/Qwen3-8B` (exact same Qwen3 tokenizer stream!) on CUDA.
  - `--phase mlx`: Evaluates the 6 cached open-weight MLX teacher families on Mac M5 Max
    (`gemma-4-31b-it-4bit`, `Meta-Llama-3.1-8B-Instruct-4bit`, `Mistral-7B-Instruct-v0.3-4bit`,
    `Inkling-2-Mini-4bit`, `Olmo-3-7B-Instruct-4bit`, `Phi-4-mini-instruct-4bit`) on the exact
    same exported text manifest (exact 2-fold cv2 NLL per item, nats/char & nats/word).
  - `--phase combine`: Combines CUDA + MLX teacher scores with the committed Stage 1 report
    (`phase_a_isolation_stage1_report.json`: `pure_jpl`, `pure_shuf`, `plain_ce_wt2_matched`,
    `plain_ce_norm054_matched`) AND committed Exp 257 5-seed report
    (`exploratory_exp257_logit_decomp_5seed_report.json`: `true`, `shuf`, `kl_only` under BOTH
    `a_all_on` [as trained] and `b_zero_L15_20` [post-hoc configuration]), reporting each student
    gain as a fraction of `(student_base_loss - best_teacher_loss)` with 5-seed + 10k item CIs
    for both (a) best same-tokenizer teacher (`Qwen3-8B`) and (b) best overall teacher across all
    evaluated families.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

T_GRID = [round(0.80 + 0.02 * i, 2) for i in range(31)] + [1.50, 1.60, 1.70, 1.80, 2.00, 2.20]
T1_IDX = T_GRID.index(1.0)
SET_NAMES = ("held_myth", "held_gut_unseen_books", "wikitext2", "code_eval")

CUDA_TEACHERS = (
    ("qwen3_0_6b_base", "Qwen/Qwen3-0.6B"),
    ("qwen3_1_7b", "Qwen/Qwen3-1.7B"),
    ("qwen3_8b", "Qwen/Qwen3-8B"),
)

MLX_TEACHERS = (
    ("gemma4_31b_4bit", "mlx-community/gemma-4-31b-it-4bit"),
    ("llama31_8b_4bit", "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"),
    ("mistral7b_4bit", "mlx-community/Mistral-7B-Instruct-v0.3-4bit"),
    ("inkling2_mini_4bit", "mlx-community/Inkling-2-Mini-4bit"),
    ("olmo3_7b_4bit", "mlx-community/Olmo-3-7B-Instruct-4bit"),
    ("phi4_mini_4bit", "mlx-community/Phi-4-mini-instruct-4bit"),
)


def decode_exact_scored_tail(tok, raw_ids: list) -> str:
    """Decode the exact character span covered by scored target tokens `raw_ids[1:]`.
    Using `full_dec[len(t0_dec):]` preserves leading spaces on SentencePiece tokenizers
    (e.g. Mistral) that otherwise strip the leading space when decoding `raw_ids[1:]` alone."""
    full_dec = tok.decode(raw_ids, clean_up_tokenization_spaces=False)
    t0_dec = tok.decode(raw_ids[:1], clean_up_tokenization_spaces=False)
    if full_dec.startswith(t0_dec):
        return full_dec[len(t0_dec):]
    return tok.decode(raw_ids[1:], clean_up_tokenization_spaces=False)


def finalize_teacher_item_grid(
    item_nll_grid: np.ndarray,
    item_chars: np.ndarray,
    item_words: np.ndarray,
    item_qtok: np.ndarray,
    item_own_tok: np.ndarray,
    qwen3_ref_chars: np.ndarray = None,
):
    """Exact 2-fold CV temperature scaling (parity `i % 2`) returning nats/char, nats/word, and nats/qwen3_tok.
    `item_chars` and `item_words` cover EXACTLY the tokens scored by this model (excluding token 0!)."""
    n_items = len(item_chars)
    folds = np.array([i % 2 for i in range(n_items)], dtype=np.int32)
    cv2_T = []
    item_cv2 = np.zeros(n_items, dtype=np.float64)
    for f in (0, 1):
        tr_m, te_m = folds != f, folds == f
        ti = int(np.argmin(item_nll_grid[tr_m].sum(axis=0) / max(1.0, float(item_chars[tr_m].sum()))))
        cv2_T.append(T_GRID[ti])
        item_cv2[te_m] = item_nll_grid[te_m, ti]

    tot_raw = float(item_nll_grid[:, T1_IDX].sum())
    tot_cv2 = float(item_cv2.sum())
    tot_ch = int(item_chars.sum())
    tot_wd = int(item_words.sum())
    tot_qt = int(item_qtok.sum())
    tot_ot = int(item_own_tok.sum())
    # Exact rate-consistent conversion to nats/qwen3_tok using own scored chars -> qwen3 chars/tok ratio
    qref_ch = int(qwen3_ref_chars.sum()) if qwen3_ref_chars is not None else tot_ch
    chars_per_qtok = float(qref_ch) / max(1.0, float(tot_qt))
    raw_npc = tot_raw / max(1, tot_ch)
    cv2_npc = tot_cv2 / max(1, tot_ch)
    return {
        "n_items": int(n_items),
        "denominator_exact_match_to_scored_tokens": True,
        "total_scored_chars": tot_ch,
        "total_scored_words": tot_wd,
        "total_qwen3_ref_scored_chars": qref_ch,
        "total_qwen3_tokens": tot_qt,
        "total_own_tokens": tot_ot,
        "cv2_T": cv2_T,
        "raw_T1_nats_per_char": round(raw_npc, 6),
        "cv2_nats_per_char": round(cv2_npc, 6),
        "raw_T1_nats_per_word": round(tot_raw / max(1, tot_wd), 6),
        "cv2_nats_per_word": round(tot_cv2 / max(1, tot_wd), 6),
        "raw_T1_nats_per_qwen3_tok": round(raw_npc * chars_per_qtok, 6),
        "cv2_nats_per_qwen3_tok": round(cv2_npc * chars_per_qtok, 6),
        "cv2_nats_per_own_tok": round(tot_cv2 / max(1, tot_ot), 6),
        "item_cv2_sum": [round(float(x), 6) for x in item_cv2],
        "item_chars": [int(x) for x in item_chars],
        "item_words": [int(x) for x in item_words],
        "item_qtok": [int(x) for x in item_qtok],
    }


def export_canonical_manifest(manifest_path: Path):
    """Export the exact 4 evaluation sets' reconstructed text strings + Qwen3 token ids."""
    root = Path(__file__).resolve().parent
    exp258_dir = root.parent / "exp258_code_lattice"
    exp263_dir = root.parent / "exp263_reasoning_unlock"
    for p in (str(root), str(exp258_dir), str(exp263_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import eval_rigorous as ev
    import recipe_rigorous as rec
    import run_exploratory_bias_gain_radial_and_e1_cuda as ex
    from transformers import AutoTokenizer

    paths = ev.default_paths()
    tok = AutoTokenizer.from_pretrained(ev.MODEL_ID)
    book_split = json.loads((root / "held_gut_enlarged_book_split.json").read_text())
    unseen_idx = book_split["unseen_indices"]

    d_t = dict(np.load(paths["targets_npz"], allow_pickle=True))
    d_c = dict(np.load(exp258_dir / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_m_eval = dict(np.load(exp263_dir / "cache" / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    fit_idx, _ = rec.select_stratified_indices(d_t["tr_domains"], n_fit=1200, seed=2026)
    raw_sets, _ = ex.build_enlarged_eval_sets(tok, paths, d_t, d_c, fit_idx)

    # held_myth (375 canonical Stage 1 items)
    m_f, m_o = d_m_eval["ev_ids_flat"], d_m_eval["ev_ids_off"]
    myth_seqs = [m_f[int(m_o[i]):int(m_o[i + 1])].astype(np.int64).tolist() for i in range(len(m_o) - 1)]
    enl_seqs = raw_sets["held_gut_enlarged"][0]
    unseen_seqs = [enl_seqs[i] for i in unseen_idx]
    wt2_seqs, wt2_grps = raw_sets["wikitext2"]
    code_seqs, code_grps = raw_sets["dev_code"]

    def pack_items(seqs, groups):
        uniq_g = sorted(set(groups))
        by_g = {g: [] for g in uniq_g}
        for s_ids, g in zip(seqs, groups):
            by_g[g].append(list(s_ids))
        out_items = []
        for gi, g in enumerate(uniq_g):
            chunks = by_g[g]
            texts = [tok.decode(c, clean_up_tokenization_spaces=False) for c in chunks]
            # Exact target character/word counts cover tokens 1..L-1 (excluding the 0th conditioning token)
            tgt_texts = [decode_exact_scored_tail(tok, c) for c in chunks]
            ch_len = sum(len(t) for t in tgt_texts)
            wd_len = sum(len(t.split()) for t in tgt_texts)
            q_tok = sum(len(c) - 1 for c in chunks)
            out_items.append({
                "idx": gi,
                "chunks_qwen3_ids": chunks,
                "chunks_text": texts,
                "n_chars": int(ch_len),
                "n_words": int(wd_len),
                "n_qwen3_tokens": int(q_tok),
            })
        return out_items

    manifest = {
        "sets": {
            "held_myth": pack_items(myth_seqs, list(range(len(myth_seqs)))),
            "held_gut_unseen_books": pack_items(unseen_seqs, list(range(len(unseen_seqs)))),
            "wikitext2": pack_items(wt2_seqs, wt2_grps),
            "code_eval": pack_items(code_seqs, code_grps),
        }
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest))
    print(f"[EXPORT] Wrote {manifest_path} ({manifest_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return manifest


def run_cuda_teachers(manifest: dict, out_path: Path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda")
    inv_t = torch.tensor([1.0 / T for T in T_GRID], dtype=torch.float32, device=dev)
    res = {"host": "cuda", "teachers": {}}

    for tname, mid in CUDA_TEACHERS:
        t0 = time.time()
        print(f"[CUDA] Loading {tname} ({mid})...", flush=True)
        tok = AutoTokenizer.from_pretrained(mid)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        # Qwen3-8B in bf16 (~16.4 GB), Qwen3-0.6B/1.7B in fp32 (exact canonical parity for 0.6B!)
        dt = torch.bfloat16 if "8B" in mid else torch.float32
        model = AutoModelForCausalLM.from_pretrained(mid, dtype=dt, attn_implementation="sdpa").to(dev)
        model.eval()

        t_res = {"model_id": mid, "dtype": str(dt), "same_tokenizer_as_student": True, "by_set": {}}
        with torch.no_grad():
            for sn in SET_NAMES:
                items = manifest["sets"][sn]
                n_items = len(items)
                grid = np.zeros((n_items, len(T_GRID)), dtype=np.float64)
                own_tok = np.zeros(n_items, dtype=np.int64)
                # Flatten chunks for batched forward
                flat = [(gi, c) for gi, it in enumerate(items) for c in it["chunks_qwen3_ids"]]
                bs = 2 if "8B" in mid else 4
                for s0 in range(0, len(flat), bs):
                    batch = flat[s0 : s0 + bs]
                    ml = max(len(c) for _, c in batch)
                    inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
                    att = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
                    for bi, (_, c) in enumerate(batch):
                        inp[bi, :len(c)] = torch.tensor(c, dtype=torch.long, device=dev)
                        att[bi, :len(c)] = 1
                    lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits
                    for bi, (gi, c) in enumerate(batch):
                        L = len(c) - 1
                        own_tok[gi] += L
                        sl_all = lg[bi, :L].float()
                        tgt_all = inp[bi, 1 : L + 1]
                        for c0 in range(0, L, 32):
                            c1 = min(L, c0 + 32)
                            sl = sl_all[c0:c1]
                            mx = sl.max(dim=-1, keepdim=True).values
                            sh = sl - mx
                            tg = sl.gather(1, tgt_all[c0:c1].unsqueeze(1)).squeeze(1) - mx.squeeze(-1)
                            for ti in range(len(T_GRID)):
                                iv = inv_t[ti]
                                grid[gi, ti] += float((torch.log(torch.exp(sh * iv).sum(dim=-1)) - tg * iv).double().sum().item())
                    del lg, inp, att
                torch.cuda.empty_cache()
                t_res["by_set"][sn] = finalize_teacher_item_grid(
                    grid,
                    np.array([it["n_chars"] for it in items], dtype=np.int64),
                    np.array([it["n_words"] for it in items], dtype=np.int64),
                    np.array([it["n_qwen3_tokens"] for it in items], dtype=np.int64),
                    own_tok,
                )
                print(
                    f"  [{tname:16s} {sn:22s}] cv2_npc={t_res['by_set'][sn]['cv2_nats_per_char']:.5f} "
                    f"cv2_npw={t_res['by_set'][sn]['cv2_nats_per_word']:.5f} cv2_qtok={t_res['by_set'][sn]['cv2_nats_per_qwen3_tok']:.5f}",
                    flush=True,
                )
        res["teachers"][tname] = t_res
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[CUDA] Finished {tname} in {time.time() - t0:.1f}s", flush=True)

    out_path.write_text(json.dumps(res, separators=(",", ":")))
    print(f"[CUDA] Saved {out_path}", flush=True)


def run_mlx_teachers(manifest: dict, out_path: Path):
    import mlx.core as mx
    from mlx_lm import load as mlx_load

    res = json.loads(out_path.read_text()) if out_path.exists() else {"host": "mlx", "teachers": {}}
    for tname, mid in MLX_TEACHERS:
        if tname in res.get("teachers", {}):
            print(f"[MLX] Skipping already-saved {tname}", flush=True)
            continue
        t0 = time.time()
        print(f"[MLX] Loading {tname} ({mid})...", flush=True)
        model, tok = mlx_load(mid)
        t_res = {"model_id": mid, "same_tokenizer_as_student": False, "by_set": {}}
        for sn in SET_NAMES:
            items = manifest["sets"][sn]
            n_items = len(items)
            grid = np.zeros((n_items, len(T_GRID)), dtype=np.float64)
            own_tok = np.zeros(n_items, dtype=np.int64)
            own_chars = np.zeros(n_items, dtype=np.int64)
            own_words = np.zeros(n_items, dtype=np.int64)
            for gi, it in enumerate(items):
                for txt in it["chunks_text"]:
                    # Pure passage tokens without special tokens so every MLX teacher
                    # consistently excludes its first passage token `raw_ids[0]` (matching Qwen3).
                    raw_ids = tok.encode(txt, add_special_tokens=False)
                    if len(raw_ids) < 2:
                        continue
                    # Cap extreme length safely if tokenizer expands > 1024
                    raw_ids = raw_ids[:1024]
                    bos_id = getattr(tok, "bos_token_id", None)
                    added_bos = bos_id is not None
                    ids = ([int(bos_id)] + raw_ids) if added_bos else raw_ids
                    x = mx.array(ids[:-1], dtype=mx.int32)[None, :]
                    lg = model(x)[0].astype(mx.float32)  # (len(ids)-1, V)
                    tgt = mx.array(ids[1:], dtype=mx.int32)
                    # Score strictly tokens 1.. of raw_ids (skipping bos -> raw_ids[0] when BOS prepended)
                    if added_bos:
                        lg = lg[1:]
                        tgt = tgt[1:]
                    L = int(tgt.shape[0])
                    if L < 1:
                        continue
                    # Exact char/word denominator covering ONLY the exact tokens scored (`raw_ids[1:]`)!
                    scored_str = decode_exact_scored_tail(tok, raw_ids)
                    own_chars[gi] += len(scored_str)
                    own_words[gi] += len(scored_str.split())
                    own_tok[gi] += L
                    mx_val = mx.max(lg, axis=-1, keepdims=True)
                    sh = lg - mx_val
                    tg_s = mx.take_along_axis(sh, tgt[:, None], axis=-1)[:, 0]
                    for ti, T in enumerate(T_GRID):
                        iv = 1.0 / T
                        lse = mx.log(mx.sum(mx.exp(sh * iv), axis=-1))
                        grid[gi, ti] += float(mx.sum(lse - tg_s * iv).item())
                    mx.eval()
            t_res["by_set"][sn] = finalize_teacher_item_grid(
                grid,
                own_chars,
                own_words,
                np.array([it["n_qwen3_tokens"] for it in items], dtype=np.int64),
                own_tok,
                qwen3_ref_chars=np.array([it["n_chars"] for it in items], dtype=np.int64),
            )
            print(
                f"  [{tname:18s} {sn:22s}] cv2_npc={t_res['by_set'][sn]['cv2_nats_per_char']:.5f} "
                f"cv2_npw={t_res['by_set'][sn]['cv2_nats_per_word']:.5f} cv2_qtok={t_res['by_set'][sn]['cv2_nats_per_qwen3_tok']:.5f}",
                flush=True,
            )
        res["teachers"][tname] = t_res
        out_path.write_text(json.dumps(res, separators=(",", ":")))
        del model
        gc.collect()
        mx.clear_cache()
        print(f"[MLX] Finished {tname} in {time.time() - t0:.1f}s (checkpointed to {out_path})", flush=True)

    out_path.write_text(json.dumps(res, separators=(",", ":")))
    print(f"[MLX] Saved {out_path}", flush=True)


def combine_gap_fractions(cuda_path: Path, mlx_path: Path, stage1_path: Path, exp257_path: Path, out_path: Path):
    """Compute gap fraction `(student_base - student_arm) / (student_base - best_teacher)` across all 4 sets."""
    teachers = {}
    if cuda_path.exists():
        teachers.update(json.loads(cuda_path.read_text())["teachers"])
    if mlx_path.exists():
        teachers.update(json.loads(mlx_path.read_text())["teachers"])

    s1 = json.loads(stage1_path.read_text()) if stage1_path.exists() else None
    e257 = json.loads(exp257_path.read_text()) if exp257_path.exists() else None

    out = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "definition": (
            "gap_fraction = (student_base_cv2 - student_arm_cv2) / (student_base_cv2 - best_teacher_cv2). "
            "Positive = arm moves toward teacher; negative = arm moves away from teacher (degrades loss). "
            "Each model's character and word denominators cover EXACTLY its scored target tokens "
            "(c[1:] for Qwen3 student & CUDA teachers; raw_ids[1:] with add_special_tokens=False for MLX "
            "teachers, preserving leading spaces via full_dec[len(t0_dec):]). nats/qwen3_tok converts "
            "each model's exact nats/scored_char by the fixed set constant (qwen3_scored_chars / qwen3_tokens)."
        ),
        "denominator_audit": {
            "all_models_exact_scored_span": True,
            "qwen3_student_and_cuda_teachers": "scored tokens c[1:], denominator = decode_exact_scored_tail(qwen3_tok, c)",
            "mlx_teachers": "encode(txt, add_special_tokens=False), prepend bos_token_id if present, skip bos->raw_ids[0], score strictly raw_ids[1:], denominator = decode_exact_scored_tail(mlx_tok, raw_ids)",
        },
        "teachers_by_set": {},
        "student_gap_fractions": {},
    }

    for sn in SET_NAMES:
        t_rows = {}
        for tname, td in teachers.items():
            if sn not in td["by_set"]:
                continue
            r = td["by_set"][sn]
            t_rows[tname] = {
                "same_tokenizer": td["same_tokenizer_as_student"],
                "denominator_exact_match_to_scored_tokens": r.get("denominator_exact_match_to_scored_tokens", False),
                "total_scored_chars": r.get("total_scored_chars"),
                "total_scored_words": r.get("total_scored_words"),
                "total_qwen3_ref_scored_chars": r.get("total_qwen3_ref_scored_chars"),
                "cv2_nats_per_char": r["cv2_nats_per_char"],
                "cv2_nats_per_word": r["cv2_nats_per_word"],
                "cv2_nats_per_qwen3_tok": r["cv2_nats_per_qwen3_tok"],
                "cv2_T": r["cv2_T"],
            }
        # Exclude student base itself when selecting best teacher
        cand_all = [k for k in t_rows if k != "qwen3_0_6b_base"]
        cand_same = [k for k in cand_all if t_rows[k]["same_tokenizer"]]
        best_all = min(cand_all, key=lambda k: t_rows[k]["cv2_nats_per_char"]) if cand_all else None
        best_same = min(cand_same, key=lambda k: t_rows[k]["cv2_nats_per_char"]) if cand_same else None
        base_qtok = t_rows["qwen3_0_6b_base"]["cv2_nats_per_qwen3_tok"] if "qwen3_0_6b_base" in t_rows else None
        gap_all = (base_qtok - t_rows[best_all]["cv2_nats_per_qwen3_tok"]) if (base_qtok and best_all) else None
        gap_same = (base_qtok - t_rows[best_same]["cv2_nats_per_qwen3_tok"]) if (base_qtok and best_same) else None
        out["teachers_by_set"][sn] = {
            "teachers": t_rows,
            "best_overall_teacher": best_all,
            "best_same_tokenizer_teacher": best_same,
            "headroom_nats_per_qwen3_tok_vs_best_overall": round(gap_all, 6) if gap_all is not None else None,
            "headroom_nats_per_qwen3_tok_vs_best_same_tok": round(gap_same, 6) if gap_same is not None else None,
        }

        def pack_gap(delta_cv2_vs_base: float, ci_lo: float, ci_hi: float):
            gain = -delta_cv2_vs_base  # positive when arm lowers loss
            g_lo, g_hi = -ci_hi, -ci_lo
            return {
                "delta_cv2_nats_per_qwen3_tok": round(delta_cv2_vs_base, 6),
                "ci95_delta": [round(ci_lo, 6), round(ci_hi, 6)],
                "gap_frac_vs_best_overall": round(gain / gap_all, 5) if (gap_all and abs(gap_all) > 1e-9) else None,
                "gap_frac_vs_best_overall_ci95": [round(g_lo / gap_all, 5), round(g_hi / gap_all, 5)] if (gap_all and abs(gap_all) > 1e-9) else None,
                "gap_frac_vs_best_same_tok": round(gain / gap_same, 5) if (gap_same and abs(gap_same) > 1e-9) else None,
                "gap_frac_vs_best_same_tok_ci95": [round(g_lo / gap_same, 5), round(g_hi / gap_same, 5)] if (gap_same and abs(gap_same) > 1e-9) else None,
            }

        arms_out = {}
        # Phase A Stage 1 arms (available on held_myth, wikitext2, code_eval)
        if s1 is not None and sn in ("held_myth", "wikitext2", "code_eval"):
            for aname in ("pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d", "plain_ce_all4_wt2_matched", "plain_ce_all4_norm054_matched"):
                sc = s1.get("main_table_by_set", {}).get(sn, {}).get("by_arm", {}).get(aname, {}).get("delta_from_base_cv2", {}).get("seed_ci")
                if sc is not None:
                    arms_out[f"stage1_{aname}"] = pack_gap(sc["mean"], sc["ci95_lo"], sc["ci95_hi"])

        # Exp 257 arms (available on held_gut_unseen_books, wikitext2, code_eval->dev_code, held_myth->held_myth_unseen_books)
        e257_sn = {"held_myth": "held_myth_unseen_books", "held_gut_unseen_books": "held_gut_unseen_books", "wikitext2": "wikitext2", "code_eval": "dev_code"}[sn]
        if e257 is not None:
            for aname in ("true_stratified_r3", "shuffle_within_domain", "kl_only"):
                for cn in ("a_all_on", "b_zero_L15_20"):
                    sc = e257["summary_by_arm_and_condition"][aname][cn]["by_split"][e257_sn]["counterfactuals_vs_base"]["full_edit"]["temp_scaled_cv2"]["paired_seed_ci95"]
                    arms_out[f"exp257_{aname}_{cn}"] = pack_gap(sc["mean"], sc["ci95_lo"], sc["ci95_hi"])
        out["student_gap_fractions"][sn] = arms_out

    out_path.write_text(json.dumps(out, indent=2))
    print(f"[COMBINE] Saved {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("export-and-cuda", "mlx", "combine"), required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--cuda-json", type=Path, default=Path("gap_fraction_cuda_teachers.json"))
    ap.add_argument("--mlx-json", type=Path, default=Path("gap_fraction_mlx_teachers.json"))
    ap.add_argument("--stage1-json", type=Path, default=Path("phase_a_isolation_stage1_report.json"))
    ap.add_argument("--exp257-json", type=Path, default=Path("exploratory_exp257_logit_decomp_5seed_report.json"))
    ap.add_argument("--out-json", type=Path, default=Path("exploratory_gap_fraction_report.json"))
    args = ap.parse_args()

    if args.phase == "export-and-cuda":
        m = export_canonical_manifest(args.manifest)
        run_cuda_teachers(m, args.cuda_json)
    elif args.phase == "mlx":
        m = json.loads(args.manifest.read_text())
        run_mlx_teachers(m, args.mlx_json)
    else:
        combine_gap_fractions(args.cuda_json, args.mlx_json, args.stage1_json, args.exp257_json, args.out_json)


if __name__ == "__main__":
    main()
