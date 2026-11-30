#!/usr/bin/env python3
"""
Build Compact Item 58 Teacher RSA Reference Pack (`eval_item102_rsa_targets.npz`) for Item 102f on dreamer (CPU Only).

Computes exact Item 58 full-width, type-mean-removed cosine similarity matrices:
  - `S_gemma4_31b` (full 5,376-d)
  - `S_teacher_avg_5` (mean over all 5 teachers: gemma4_31b, qwen38_27b, inkling2_mini, llama31_8b, mistral7b)
  - `T_tfidf` (clause-text word TF-IDF cosine)
  - `pids` (passage index per read point) & `type_keys` (clause tail surface character per read point)
for `world_myth_eval_380` (2,750 pts) and `formal_logic_eval_295` (1,983 pts) across depths `30/50/70/85%`,
storing ONLY numeric similarity matrices / integer passage IDs / single punctuation characters (ZERO passage text).
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(SCRIPT_DIR.parents[4].parent)))
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"
E266_DIR = SYS_ROOT / "exp266_formal_logic"
SPEC7D_CACHE_DIR = SYS_ROOT / "exp_spec7d_inkling48_cache"
OUT_DIR = E266_DIR / "phase_a_isolation_prep"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_item58_relationship_map_cuda_cpu as i58  # noqa: E402

DEPTHS = (30, 50, 70, 85)
TEACHERS_5 = i58.TEACHERS_5


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _slice_keep(arr, cnt, ok, keep_mask):
    out = []
    cur = 0
    for i in range(len(ok)):
        c = int(cnt[i])
        if ok[i]:
            if keep_mask[i]:
                out.append(arr[cur : cur + c])
            cur += c
    return np.concatenate(out, axis=0)


def main():
    t0 = time.time()
    donors_npz = E266_DIR / "phase_a_isolation_prep" / "test_s_frozen_donors_22_30_50.npz"
    if not donors_npz.exists():
        donors_npz = SYS_ROOT / "bench/archetypes/exp263_reasoning_unlock/cache/test_s_frozen_donors_22_30_50.npz"
    if not donors_npz.exists():
        # Locate in systemone
        cands = list(SYS_ROOT.rglob("test_s_frozen_donors_22_30_50.npz"))
        assert cands, "Could not locate test_s_frozen_donors_22_30_50.npz"
        donors_npz = cands[0]
    dt = np.load(donors_npz, allow_pickle=True)

    # Load World Myth eval 380 & Formal Logic eval 295 using exact Item 58 loader
    wm_rows = [json.loads(l) for l in open(E264_DIR / "data" / "world_myth_eval.jsonl", encoding="utf-8") if l.strip()]
    lg_rows = [json.loads(l) for l in open(E266_DIR / "data" / "logic_eval.jsonl", encoding="utf-8") if l.strip()]

    raw_wm = {m: np.load(E264_DIR / "cache" / f"raw_world_myth_{m}.npz") for m in i58.ALL_7}
    raw_lg = {m: np.load(E266_DIR / "cache" / f"raw_logic_jung_{m}.npz") for m in i58.ALL_7}
    ink_d = np.load(SPEC7D_CACHE_DIR / "inkling2_mini_48visits_wm600_ev380.npz")

    pack = {}
    for ds_key, pfx, rows, raw_d in (
        ("world_myth_eval_380", "wm", wm_rows, raw_wm),
        ("formal_logic_eval_295", "lg", lg_rows, raw_lg),
    ):
        ev_pts_off = dt[f"{pfx}_ev_pts_off"]
        n_pass_expected = len(ev_pts_off) - 1
        n_pts_expected = int(ev_pts_off[-1])

        # Exact keep mask matching Item 58
        if pfx == "wm":
            ev_aligned = ink_d["ev_aligned"]
            ev_ok_sub = ink_d["ev_ok"].astype(bool)
            keep = np.zeros(len(rows), dtype=bool)
            for ii, ridx in enumerate(ev_aligned):
                if ev_ok_sub[ii]:
                    keep[int(ridx)] = True
        else:
            keep = np.ones(len(rows), dtype=bool)
            for m in i58.ALL_7:
                keep &= raw_d[m]["ev_ok"].astype(bool)
            # Match exact token length <= 512 check against dt[f"{pfx}_ev_pts_off"]
            kept_idxs = np.nonzero(keep)[0].tolist()
            assert len(kept_idxs) >= n_pass_expected
            if len(kept_idxs) != n_pass_expected:
                # Filter by exact Qwen3-0.6B length <= 512 using boundary counts
                from transformers import AutoTokenizer
                import extract_and_align_code_lattice as cl
                tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
                q_enc = lambda s: tok.encode(s, add_special_tokens=False)
                for idx in kept_idxs:
                    r = rows[idx]
                    q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
                    if not (4 <= len(q_ids) <= 512 and len(q_pts) == len(r["segs"])):
                        keep[idx] = False

        kept_rows = [rows[i] for i in range(len(rows)) if keep[i]]
        assert len(kept_rows) == n_pass_expected, f"{ds_key}: {len(kept_rows)} vs {n_pass_expected}"

        clauses, pids, type_keys = [], [], []
        for pi, r in enumerate(kept_rows):
            for seg in r["segs"]:
                clauses.append(seg)
                pids.append(pi)
                st = seg.rstrip()
                type_keys.append(st[-1] if st else "")
        assert len(clauses) == n_pts_expected, f"{ds_key} pts: {len(clauses)} vs {n_pts_expected}"

        T_tfidf = i58._build_clause_tfidf_sim(clauses)
        pack[f"{pfx}__T_tfidf"] = T_tfidf.astype(np.float16)
        pack[f"{pfx}__pids"] = np.array(pids, dtype=np.int32)
        pack[f"{pfx}__type_keys"] = np.array(type_keys)

        for dep in DEPTHS:
            S_teachers = []
            S_gemma = None
            for t in TEACHERS_5:
                if pfx == "wm" and t == "inkling2_mini":
                    v_ink = i58.INK_RULE_VISITS[dep]
                    X = ink_d["ev_48"][v_ink].astype(np.float64)
                else:
                    X = _slice_keep(raw_d[t][f"ev_pts_{dep}"], raw_d[t]["ev_cnt"], raw_d[t]["ev_ok"], keep)
                assert X.shape[0] == n_pts_expected
                S_t = i58._type_mean_removed_cosine(X, type_keys)
                S_teachers.append(S_t)
                if t == "gemma4_31b":
                    S_gemma = S_t
            S_avg = np.mean(S_teachers, axis=0).astype(np.float32)
            pack[f"{pfx}__d{dep}__S_gemma"] = S_gemma.astype(np.float16)
            pack[f"{pfx}__d{dep}__S_teacher_avg5"] = S_avg.astype(np.float16)
        print(f"[ITEM102:RSA_REF] Built {ds_key}: n_pass={n_pass_expected}, n_pts={n_pts_expected}", flush=True)

    out_npz = OUT_DIR / "eval_item102_rsa_targets.npz"
    np.savez(out_npz, **pack)
    sha = _sha256_file(out_npz)
    print(f"[ITEM102:RSA_REF DONE] Saved {out_npz} ({out_npz.stat().st_size/1e6:.1f} MB) sha256={sha} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
