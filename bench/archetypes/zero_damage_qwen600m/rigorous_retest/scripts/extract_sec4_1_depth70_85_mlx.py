"""Section 4.1 Fixed-Family-Line-Up Repeat Across 30%, 50%, 70%, and 85% Depth (All 3 Maps, Same 3,192 Clauses).

Extracts exact 70% and 85% depth hidden states in ONE forward pass per MLX model across the fixed 6-model
Section 4.1 line-up:
  - 4 consensus families (C4): gemma4_e4b, qwen35_9b, llama31_8b, mistral7b
    (and 3 rival families C3_rival: qwen35_9b, llama31_8b, mistral7b)
  - 2 blind target families: phi4_mini, olmo3_7b
on the EXACT SAME 2,398 neutral train passages (`tr_neut_idx`, domain != "myth") and 1,000 eval passages
(3,192 clauses) used in `depth50_distill/raw50_*.npz`, using the exact same `plato_data.py` tokenization,
boundary alignment, and layer index formula `max(1, min(L - 2, int(round(frac * (L - 1)))))`.

Then evaluates ALL FOUR depths (30%, 50%, 70%, 85%) with the IDENTICAL fixed family line-ups (`C4` & `C3_rival`),
identical 2,398 neutral train passages, identical 3,192 eval clauses, and identical 2-fold domain-stratified
group split (`seed=2288`) under ALL THREE maps (`procrustes`, `procrustes_per_axis_scale`, `ridge`) with
10,000 paired group-bootstrap 95% CIs (deterministic `zlib.crc32` seeds) and both:
  (a) best single teacher per depth/map/target (in-sample max, favouring the single teacher)
  (b) fixed pre-selected teacher (`mistral7b`).

Strictly 1 MLX model loaded in RAM at a time. Saves standalone JSON:
  `bench/archetypes/zero_damage_qwen600m/rigorous_retest/v4_reasoning_unlock/paper_sec4_1_fixed_lineup_depth_30_50_70_85_report.json`
"""
import gc
import json
import os
from collections import defaultdict
from pathlib import Path
import random
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[5]
RIG_DIR = Path(__file__).resolve().parent.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
PLATO_DIR = SYS_ROOT / "bench" / "archetypes" / "fluent" / "plato"
D50_DIR = PLATO_DIR / "depth50_distill"
D70_85_DIR = PLATO_DIR / "depth70_85_sec41"
D70_85_DIR.mkdir(parents=True, exist_ok=True)

FLUENT_DIR = REPO_ROOT / "bench" / "archetypes" / "fluent"
SCRIPTS_DIR = Path(__file__).resolve().parent
for p in (str(FLUENT_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import plato_data as pd_mod  # noqa: E402
import run_unified_ridge_procrustes_ladder_cpu as ul  # noqa: E402

C4_KEYS = ("gemma4_e4b", "qwen35_9b", "llama31_8b", "mistral7b")
C3_RIVAL_KEYS = ("qwen35_9b", "llama31_8b", "mistral7b")
BLIND_KEYS = ("phi4_mini", "olmo3_7b")
ALL_6 = C4_KEYS + BLIND_KEYS


def extract_70_85_for_model(key: str, neut_train_rows: list, neut_idx: np.ndarray, eval_rows: list):
    """Extract 70% and 85% hidden states in one forward pass per passage for model `key`."""
    p70 = D70_85_DIR / f"raw70_{key}.npz"
    p85 = D70_85_DIR / f"raw85_{key}.npz"
    if p70.exists() and p85.exists():
        d70, d85 = np.load(p70), np.load(p85)
        if len(d70["tr_ok"]) == len(neut_train_rows) and len(d70["ev_ok"]) == len(eval_rows) and len(d85["ev_ok"]) == len(eval_rows):
            print(f"[SEC41_D70_85] Verified cache for {key} (70%: {d70['ev_pts'].shape}, 85%: {d85['ev_pts'].shape}), skipping.", flush=True)
            return

    import mlx.core as mx
    from mlx_lm import load as mlx_load

    mx.set_cache_limit(2 << 30)
    spec = pd_mod.MODEL_SPECS[key]
    t0 = time.time()
    print(f"[SEC41_D70_85] Loading {key} ({spec['path']})...", flush=True)
    model, tok = mlx_load(spec["path"])
    layers = pd_mod._find_layers(model)
    nl = len(layers)
    idx70 = max(1, min(nl - 2, int(round(0.70 * (nl - 1)))))
    idx85 = max(1, min(nl - 2, int(round(0.85 * (nl - 1)))))
    blk70, blk85 = layers[idx70], layers[idx85]
    print(f"[SEC41_D70_85] {key}: L={nl}, hooking 70%=L{idx70} ({idx70/(nl-1):.1%}) & 85%=L{idx85} ({idx85/(nl-1):.1%})", flush=True)

    rec = {}
    patched = {}
    for blk in layers:
        cls = type(blk)
        if cls not in patched:
            orig = cls.__call__
            patched[cls] = orig

            def make_hook(orig_fn):
                def hooked(self, *a, **kw):
                    out = orig_fn(self, *a, **kw)
                    if self is blk70:
                        h = out[0] if isinstance(out, tuple) else out
                        rec[70] = h[0]
                    if self is blk85:
                        h = out[0] if isinstance(out, tuple) else out
                        rec[85] = h[0]
                    return out
                return hooked

            cls.__call__ = make_hook(orig)

    enc_fn = lambda s: pd_mod._text_ids_mlx(tok, s)

    def run_pool(rows, tag):
        pts70, pts85, cnts, oks = [], [], [], []
        for i, r in enumerate(rows):
            full_ids, pt_idxs = pd_mod.boundary_token_indices(enc_fn, r["segs"])
            good = (2 <= len(full_ids) <= 512 and len(pt_idxs) == len(r["segs"]))
            if not good:
                cnts.append(0)
                oks.append(False)
                continue
            rec.clear()
            _ = model(mx.array([full_ids]))
            assert 70 in rec and 85 in rec, f"{key} missing hook capture on {tag} row {i}"
            ix = mx.array(pt_idxs)
            v70 = rec[70].astype(mx.float32)[ix]
            v85 = rec[85].astype(mx.float32)[ix]
            mx.eval(v70, v85)
            pts70.append(np.asarray(v70, dtype=np.float16))
            pts85.append(np.asarray(v85, dtype=np.float16))
            cnts.append(len(pt_idxs))
            oks.append(True)
            if (i + 1) % 500 == 0 or (i + 1) == len(rows):
                el = time.time() - t0
                print(f"[SEC41_D70_85:{key:10s} {tag:4s}] {i+1:4d}/{len(rows)} ok={sum(oks)} ({el:.0f}s)", flush=True)
        return (
            np.concatenate(pts70, axis=0),
            np.concatenate(pts85, axis=0),
            np.array(cnts, dtype=np.int32),
            np.array(oks, dtype=bool),
        )

    try:
        tr70, tr85, tr_cnt, tr_ok = run_pool(neut_train_rows, "tr")
        ev70, ev85, ev_cnt, ev_ok = run_pool(eval_rows, "ev")
    finally:
        for cls, orig_fn in patched.items():
            cls.__call__ = orig_fn
        del model, tok
        gc.collect()
        mx.clear_cache()

    pd_mod._atomic_savez(
        p70, tr_neut_idx=neut_idx, tr_pts=tr70, tr_cnt=tr_cnt, tr_ok=tr_ok,
        ev_pts=ev70, ev_cnt=ev_cnt, ev_ok=ev_ok,
        layer_idx=np.int32(idx70), num_layers=np.int32(nl),
    )
    pd_mod._atomic_savez(
        p85, tr_neut_idx=neut_idx, tr_pts=tr85, tr_cnt=tr_cnt, tr_ok=tr_ok,
        ev_pts=ev85, ev_cnt=ev_cnt, ev_ok=ev_ok,
        layer_idx=np.int32(idx85), num_layers=np.int32(nl),
    )
    print(f"[SEC41_D70_85] SAVED {p70.name} & {p85.name} (ev={ev70.shape}) in {(time.time()-t0)/60.0:.2f}m", flush=True)


def _slice_30_to_neutral_train(raw30: dict, train_rows: list, neut_set: set, eval_rows: list, bpe_enc):
    """Build exact neutral-only (2,398 rows) train mask & exact canonical 3,192-clause eval mask from 30% raw_*.npz."""
    tr_masks = {k: [] for k in ALL_6}
    for r_i, r in enumerate(train_rows):
        in_neut = (r_i in neut_set)
        n_seg = len(r["segs"])
        b_ids, b_pts = pd_mod.boundary_token_indices(bpe_enc, r["segs"])
        ok = (
            in_neut and 2 <= len(b_ids) <= 512 and len(b_pts) == n_seg
            and all(bool(raw30[k]["tr_ok"][r_i]) and int(raw30[k]["tr_cnt"][r_i]) == n_seg for k in ALL_6)
        )
        for k in ALL_6:
            tr_masks[k].extend([ok] * int(raw30[k]["tr_cnt"][r_i]))
    ev_masks = {k: [] for k in ALL_6}
    for r_i, r in enumerate(eval_rows):
        n_seg = len(r["segs"])
        b_ids, b_pts = pd_mod.boundary_token_indices(bpe_enc, r["segs"])
        ok = (
            2 <= len(b_ids) <= 512 and len(b_pts) == n_seg
            and all(bool(raw30[k]["ev_ok"][r_i]) and int(raw30[k]["ev_cnt"][r_i]) == n_seg for k in ALL_6)
        )
        for k in ALL_6:
            ev_masks[k].extend([ok] * int(raw30[k]["ev_cnt"][r_i]))
    return tr_masks, ev_masks


def _align_neut_depth_raw(raw_d: dict, eval_rows: list, bpe_enc, expected_ev_n: int):
    """Align neutral train & canonical 3,192-clause eval rows for 50%, 70%, or 85% raw packs."""
    n_tr = len(raw_d["mistral7b"]["tr_ok"])
    tr_keep = {k: [] for k in ALL_6}
    for i in range(n_tr):
        cnt0 = int(raw_d["mistral7b"]["tr_cnt"][i])
        ok = all(bool(raw_d[k]["tr_ok"][i]) and int(raw_d[k]["tr_cnt"][i]) == cnt0 for k in ALL_6)
        for k in ALL_6:
            tr_keep[k].extend([ok] * int(raw_d[k]["tr_cnt"][i]))
    ev_keep = {k: [] for k in ALL_6}
    for r_i, r in enumerate(eval_rows):
        n_seg = len(r["segs"])
        b_ids, b_pts = pd_mod.boundary_token_indices(bpe_enc, r["segs"])
        ok = (
            2 <= len(b_ids) <= 512 and len(b_pts) == n_seg
            and all(bool(raw_d[k]["ev_ok"][r_i]) and int(raw_d[k]["ev_cnt"][r_i]) == n_seg for k in ALL_6)
        )
        for k in ALL_6:
            ev_keep[k].extend([ok] * int(raw_d[k]["ev_cnt"][r_i]))
    Y_tr, Y_ev = {}, {}
    for k in ALL_6:
        m_tr = np.array(tr_keep[k], dtype=bool)
        m_ev = np.array(ev_keep[k], dtype=bool)
        ev_mat = raw_d[k]["ev_pts"][m_ev].astype(np.float64)
        assert ev_mat.shape[0] == expected_ev_n, f"{k} aligned ev count {ev_mat.shape[0]} != {expected_ev_n}"
        Y_tr[k], Y_ev[k], _ = pd_mod.pca_project(raw_d[k]["tr_pts"][m_tr].astype(np.float64), ev_mat, d_out=256)
    return Y_tr, Y_ev


def main():
    t0 = time.time()
    train_rows = [json.loads(l) for l in open(PLATO_DIR / "passages.jsonl")]
    eval_rows = [json.loads(l) for l in open(PLATO_DIR / "eval_passages.jsonl")]
    ref50 = np.load(D50_DIR / "raw50_gemma4_e4b.npz")
    neut_idx = ref50["tr_neut_idx"].astype(np.int32)
    neut_set = set(int(i) for i in neut_idx.tolist())
    neut_train_rows = [train_rows[int(i)] for i in neut_idx.tolist()]
    print(f"[SEC41_D70_85] Neutral train rows={len(neut_train_rows)} (from {len(train_rows)}), eval rows={len(eval_rows)}", flush=True)

    # Step 1: Extract 70% & 85% across all 6 fixed Section 4.1 MLX models (1 model in RAM at a time)
    for k in ALL_6:
        extract_70_85_for_model(k, neut_train_rows, neut_idx, eval_rows)

    # Step 2: Build canonical 3,192-clause eval metadata & exact domain-stratified 2-fold group split (seed=2288)
    tk = pd_mod.load_bpe8k()
    bpe_enc = lambda s: tk.encode(s).ids
    raw30_all7 = {
        k: {f: d[f] for f in d.files}
        for k, d in ((kk, np.load(PLATO_DIR / f"raw_{kk}.npz")) for kk in (list(pd_mod.CONSENSUS_KEYS) + list(BLIND_KEYS)))
    }
    ev_pt_groups, ev_pt_domains, ev_pt_ret_mask = [], [], []
    for r_i, r in enumerate(eval_rows):
        n_seg = len(r["segs"])
        b_ids, b_pts = pd_mod.boundary_token_indices(bpe_enc, r["segs"])
        ok = (
            2 <= len(b_ids) <= 512 and len(b_pts) == n_seg
            and all(bool(raw30_all7[k]["ev_ok"][r_i]) and int(raw30_all7[k]["ev_cnt"][r_i]) == n_seg for k in raw30_all7)
        )
        if ok:
            is_ret = (r.get("role", "") != "foil")
            for _ in range(n_seg):
                ev_pt_groups.append(r.get("group_id", ""))
                ev_pt_domains.append(r.get("domain", ""))
                ev_pt_ret_mask.append(is_ret)
    assert len(ev_pt_groups) == 3192, f"Expected 3192 clauses, got {len(ev_pt_groups)}"

    dom_groups = defaultdict(list)
    seen_g = set()
    for g, dm in zip(ev_pt_groups, ev_pt_domains):
        if g not in seen_g:
            seen_g.add(g)
            dom_groups[dm].append(g)
    g_fold = {}
    rng = random.Random(2288)
    for dm in sorted(dom_groups):
        gs = list(dom_groups[dm])
        rng.shuffle(gs)
        half = len(gs) // 2
        for i, g in enumerate(gs):
            g_fold[g] = 0 if i < half else 1
    folds = np.array([g_fold[g] for g in ev_pt_groups], dtype=np.int32)
    uniq_g = sorted(set(ev_pt_groups))
    g_to_idx = {g: i for i, g in enumerate(uniq_g)}
    g_ids = np.array([g_to_idx[g] for g in ev_pt_groups], dtype=np.int32)
    n_groups = len(uniq_g)
    ret_mask = np.asarray(ev_pt_ret_mask, dtype=bool)

    # Step 3: Evaluate ALL FOUR depths (30%, 50%, 70%, 85%) with IDENTICAL fixed C4 & C3_rival line-ups & 2,398 neutral train rows
    raw30_6 = {k: raw30_all7[k] for k in ALL_6}
    raw50_6 = {k: np.load(D50_DIR / f"raw50_{k}.npz") for k in ALL_6}
    raw70_6 = {k: np.load(D70_85_DIR / f"raw70_{k}.npz") for k in ALL_6}
    raw85_6 = {k: np.load(D70_85_DIR / f"raw85_{k}.npz") for k in ALL_6}

    tr30_m, ev30_m = _slice_30_to_neutral_train(raw30_6, train_rows, neut_set, eval_rows, bpe_enc)
    Y30_tr, Y30_ev = {}, {}
    for k in ALL_6:
        Y30_tr[k], Y30_ev[k], _ = pd_mod.pca_project(
            raw30_6[k]["tr_pts"][np.array(tr30_m[k], dtype=bool)].astype(np.float64),
            raw30_6[k]["ev_pts"][np.array(ev30_m[k], dtype=bool)].astype(np.float64),
            d_out=256,
        )
    Y50_tr, Y50_ev = _align_neut_depth_raw(raw50_6, eval_rows, bpe_enc, len(ev_pt_groups))
    Y70_tr, Y70_ev = _align_neut_depth_raw(raw70_6, eval_rows, bpe_enc, len(ev_pt_groups))
    Y85_tr, Y85_ev = _align_neut_depth_raw(raw85_6, eval_rows, bpe_enc, len(ev_pt_groups))

    layer_map = {}
    for dep, rdict in ((30, raw30_6), (50, raw50_6), (70, raw70_6), (85, raw85_6)):
        layer_map[f"depth_{dep}"] = {
            k: {"layer_idx": int(rdict[k]["layer_idx"]), "num_layers": int(rdict[k]["num_layers"])}
            for k in ALL_6
        }

    by_depth = {}
    summary_table = {}
    for dep, Y_tr, Y_ev in ((30, Y30_tr, Y30_ev), (50, Y50_tr, Y50_ev), (70, Y70_tr, Y70_ev), (85, Y85_tr, Y85_ev)):
        _, C4_ev, _, _, _ = pd_mod.generalized_procrustes_consensus([Y_tr[k] for k in C4_KEYS], [Y_ev[k] for k in C4_KEYS], n_iters=10)
        _, C3_ev, _, _, _ = pd_mod.generalized_procrustes_consensus([Y_tr[k] for k in C3_RIVAL_KEYS], [Y_ev[k] for k in C3_RIVAL_KEYS], n_iters=10)
        cands = [(k, Y_ev[k]) for k in C4_KEYS] + [("C4", C4_ev), ("C3_rival", C3_ev)]
        blk = ul._eval_sec41_depth_block(
            f"fixed_lineup_depth_{dep}", cands, {bk: Y_ev[bk] for bk in BLIND_KEYS},
            [("C4", list(C4_KEYS)), ("C3_rival", list(C3_RIVAL_KEYS))],
            ev_pt_groups, ev_pt_domains, ret_mask, folds, g_ids, n_groups, pd_mod, fixed_ref_teacher="mistral7b",
        )
        by_depth[f"depth_{dep}"] = blk
        # Compact two-rule summary (a = best single per depth/map/target; b = fixed mistral7b)
        sum_d = {}
        for cons_k, tlist in (("C4", C4_KEYS), ("C3_rival", C3_RIVAL_KEYS)):
            sum_d[cons_k] = {}
            for mode in ("procrustes", "procrustes_per_axis_scale", "ridge"):
                sum_d[cons_k][mode] = {}
                for bk in BLIND_KEYS:
                    best_t = max(tlist, key=lambda kk: blk[mode][kk][bk]["r2_frob"])
                    sum_d[cons_k][mode][bk] = {
                        "a_best_single_teacher": best_t,
                        "a_best_single_diff_r2_frob": blk["paired_boot_10k_consensus_minus_single_teacher"][f"{cons_k}_minus_{best_t}"][mode][bk]["r2_frob"],
                        "b_fixed_mistral7b_diff_r2_frob": blk["paired_boot_10k_consensus_minus_single_teacher"][f"{cons_k}_minus_mistral7b"][mode][bk]["r2_frob"],
                    }
        summary_table[f"depth_{dep}"] = sum_d

    report = {
        "description": (
            "Section 4.1 pure depth comparison across 30%, 50%, 70%, and 85% depth on the EXACT SAME 3,192 clauses, "
            "EXACT SAME 2,398 neutral train passages, and IDENTICAL fixed family line-ups (C4 = Gemma 4 E4B, Qwen3.5 9B, "
            "Llama 3.1 8B, Mistral 7B; C3_rival = Qwen3.5 9B, Llama 3.1 8B, Mistral 7B; blind targets = Phi-4-mini, OLMo 3 7B) "
            "under all three maps (procrustes, procrustes_per_axis_scale, ridge) with 10,000 paired group-bootstrap 95% CIs."
        ),
        "fixed_lineups": {
            "C4": list(C4_KEYS),
            "C3_rival": list(C3_RIVAL_KEYS),
            "blind_targets": list(BLIND_KEYS),
            "n_neutral_train_passages": len(neut_train_rows),
            "n_eval_clauses": len(ev_pt_groups),
            "n_eval_groups": n_groups,
            "fold_split_seed": 2288,
        },
        "layer_indices_by_depth": layer_map,
        "summary_two_selection_rules": summary_table,
        "by_depth": by_depth,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = JPL_V4 / "paper_sec4_1_fixed_lineup_depth_30_50_70_85_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[SEC41_D70_85] ALL DONE in {(time.time()-t0)/60.0:.2f}m -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
