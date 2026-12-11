#!/usr/bin/env python3
"""
Exploratory Item 110 Mechanism Readout on Saved Qwen3-0.6B-Base LoRA Adapters (NO TRAINING) —
Serves BOTH Referee Addition E.2 (Stage A `S1_base` saved `T1`/`T1s` at `x3`/`x4`) AND Referee Addition C.5
(Item 154 `Qwen3-0.6B-Base` saved `T1b`/`T1bs` [& `T1bw`/`T1bws`] at `x4`), 2026-11-30 23:50 PT.

STATUS: EXPLORATORY_UNREGISTERED (NO TRAINING; forward passes only on saved adapters; pre-committed BEFORE
running; zero story text stored in output JSON; stdout emits allow-listed `[ITEM110_READOUT ...]` &
`[TOGGLE_GUARD ...]` lines only).

Exact Specification (C.5 & E.2):
  - Base student: `Qwen/Qwen3-0.6B-Base` (`fp32`, identical to Stage A & Item 154).
  - Stories: Item 110 Jung (`320` stories, 40 settings x 8 roles) & workplace (`320` stories, 40 settings x 8 roles).
  - Read: `mean_excl_tok0` at `d50`, `d70`, `d85` (`layers[13], layers[19], layers[23]` for 28L Qwen3-0.6B, matching
    `PB._depth_to_layer_idx(28, d)` verbatim).
  - For untouched + each saved adapter arm (5 seeds, toggle guard verified on EVERY adapter):
      * Computes `far_vs_far_any_other_s` AND `far_vs_near` gaps `(Jung - TFIDF) - (Workplace - TFIDF)` paired
        by setting (`40` settings, 10k setting-bootstrap 95% CIs) + all 4 raw components (`Jung`, `Work`, `TFIDF_J`,
        `TFIDF_W`) + paired `arm - untouched` and `real - shuffled` contrasts.
  - Pre-stated guesses:
      * E.2 (Stage A chat `T1`/`T1s` on `S1_base`): `T1` lowers the `far_vs_far` gap at `d70` and `T1s` does not.
      * C.5 (Item 154 base `T1b`/`T1bs` on `Qwen3-0.6B-Base`): `T1b` does NOT lower the `far_vs_far` gap at `d70`.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import zlib

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[4]
REPO_ARCH = REPO_ROOT / "bench" / "archetypes"
for _p in (str(SCRIPT_DIR), str(REPO_ARCH), str(REPO_ARCH / "fluent")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import extract_partb_108_109_110_111_113b_cuda as PB  # noqa: E402
import run_exploratory_item102_teacher_dose_grid_cuda as I102  # noqa: E402

MODEL_ID = "Qwen/Qwen3-0.6B-Base"
DEPTHS = (50, 70, 85)
SEEDS = (101, 102, 103, 104, 105)


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _tfidf_cosine_matrix(texts: list[str]) -> np.ndarray:
    import re
    from collections import Counter
    toks = [re.findall(r"[a-z]+", t.lower()) for t in texts]
    df = Counter()
    for ws in toks:
        df.update(set(ws))
    vocab = sorted(df.keys())
    v2i = {w: i for i, w in enumerate(vocab)}
    n = len(texts)
    X = np.zeros((n, len(vocab)), dtype=np.float64)
    for i, ws in enumerate(toks):
        c = Counter(ws)
        for w, cnt in c.items():
            idf = np.log((1.0 + n) / (1.0 + df[w])) + 1.0
            X[i, v2i[w]] = cnt * idf
    X /= np.maximum(1e-12, np.linalg.norm(X, axis=1, keepdims=True))
    return X @ X.T


def _cosine_sim(X: np.ndarray) -> np.ndarray:
    Xn = X.astype(np.float64)
    Xn /= np.maximum(1e-12, np.linalg.norm(Xn, axis=1, keepdims=True))
    return Xn @ Xn.T


def _score_triplets_by_setting(S: np.ndarray, setting_ids: np.ndarray, role_ids: np.ndarray, tie_val: float = 0.5) -> dict:
    """Exact Item 107/110 setting-stratified triplet accuracy for `far_vs_far_any_other_s` and `far_vs_near`."""
    uniq_s = sorted(set(int(x) for x in setting_ids))
    n = len(setting_ids)
    out = {}
    for mode in ("far_vs_far_any_other_s", "far_vs_near"):
        acc_s = np.zeros(len(uniq_s), dtype=np.float64)
        for si, sv in enumerate(uniq_s):
            hits = 0.0
            cnt = 0
            idx_s = np.where(setting_ids == sv)[0]
            for a in idx_s:
                ra = role_ids[a]
                pos_idx = np.where((role_ids == ra) & (setting_ids != sv))[0]
                if mode == "far_vs_far_any_other_s":
                    neg_idx = np.where((role_ids != ra) & (setting_ids != sv))[0]
                else:
                    neg_idx = np.where((role_ids != ra) & (setting_ids == sv))[0]
                sp = S[a, pos_idx][:, None]
                sn = S[a, neg_idx][None, :]
                hits += float((sp > sn).sum()) + tie_val * float((sp == sn).sum())
                cnt += int(len(pos_idx) * len(neg_idx))
            acc_s[si] = hits / float(max(1, cnt))
        out[mode] = acc_s
    return out


@torch.no_grad()
def _extract_mean_excl_tok0(model, tok, texts: list[str], d2li: dict[int, int], dev) -> dict[int, np.ndarray]:
    model.eval()
    uniq_lis = sorted(set(d2li.values()))
    layers = model.model.layers
    d_model = int(model.get_input_embeddings().weight.shape[1])
    out = {d: np.zeros((len(texts), d_model), dtype=np.float32) for d in DEPTHS}
    cap = {}
    hooks = [
        layers[li].register_forward_hook(lambda _m, _i, o, idx=li: cap.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach()))
        for li in uniq_lis
    ]
    try:
        for i, txt in enumerate(texts):
            ids = tok.encode(txt, add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            cap.clear()
            model(input_ids=inp, use_cache=False)
            for d in DEPTHS:
                h = cap[d2li[d]][0].float()
                sl = h[1:] if h.shape[0] > 1 else h
                out[d][i] = sl.mean(dim=0).cpu().numpy()
            del inp
    finally:
        for hk in hooks:
            hk.remove()
    return out


def _boot_setting_ci(vec: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    v = np.asarray(vec, dtype=np.float64)
    obs = float(v.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    boots = v[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": round(obs, 5), "ci95": [round(float(lo), 5), round(float(hi), 5)], "sig_gt_0": bool(lo > 0.0), "sig_lt_0": bool(hi < 0.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", type=str, required=True, help="e.g. E2_stageA_S1_base or C5_item154_T1b")
    ap.add_argument("--adapters-dir", type=Path, required=True)
    ap.add_argument("--arm-prefixes", type=str, required=True, help="Comma-separated prefix before _s{seed}.pt, e.g. S1_base_x3_T1,S1_base_x3_T1s,S1_base_x4_T1,S1_base_x4_T1s")
    ap.add_argument("--jung-json", type=Path, required=True)
    ap.add_argument("--jobs-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s1 = I102.s1

    j_rows = json.loads(args.jung_json.read_text(encoding="utf-8"))
    w_rows = json.loads(args.jobs_json.read_text(encoding="utf-8"))
    if isinstance(j_rows, dict) and "stories" in j_rows:
        j_rows = j_rows["stories"]
    if isinstance(w_rows, dict) and "stories" in w_rows:
        w_rows = w_rows["stories"]
    j_texts = [str(r["text"]) for r in j_rows]
    w_texts = [str(r["text"]) for r in w_rows]
    j_s = np.array([int(r["setting_id"]) for r in j_rows], dtype=np.int32)
    j_names = sorted({str(r["archetype"]) for r in j_rows})
    j_r = np.array([j_names.index(str(r["archetype"])) for r in j_rows], dtype=np.int32)
    w_s = np.array([int(r["setting_id"]) for r in w_rows], dtype=np.int32)
    w_names = sorted({str(r["role"]) for r in w_rows})
    w_r = np.array([w_names.index(str(r["role"])) for r in w_rows], dtype=np.int32)

    rjt = _score_triplets_by_setting(_tfidf_cosine_matrix(j_texts), j_s, j_r)
    rwt = _score_triplets_by_setting(_tfidf_cosine_matrix(w_texts), w_s, w_r)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()
    n_layers = len(model.model.layers)
    d2li = {d: PB._depth_to_layer_idx(n_layers, d) for d in DEPTHS}
    guard_seqs = [tok.encode(t, add_special_tokens=False)[:256] for t in j_texts[:4]]
    guard_tuple = s1.capture_unwrapped_guard_logits(model, guard_seqs, pad_id, dev)

    def _eval_item110_current():
        ej = _extract_mean_excl_tok0(model, tok, j_texts, d2li, dev)
        ew = _extract_mean_excl_tok0(model, tok, w_texts, d2li, dev)
        res = {}
        for d in DEPTHS:
            rj = _score_triplets_by_setting(_cosine_sim(ej[d]), j_s, j_r)
            rw = _score_triplets_by_setting(_cosine_sim(ew[d]), w_s, w_r)
            res[f"d{d}"] = {
                mode: {
                    "jung_by_s": rj[mode],
                    "work_by_s": rw[mode],
                    "gap_by_s": (rj[mode] - rjt[mode]) - (rw[mode] - rwt[mode]),
                }
                for mode in ("far_vs_far_any_other_s", "far_vs_near")
            }
        return res

    base_r = _eval_item110_current()
    base_summary = {}
    for d in DEPTHS:
        dk = f"d{d}"
        base_summary[dk] = {}
        for mode in ("far_vs_far_any_other_s", "far_vs_near"):
            b = base_r[dk][mode]
            base_summary[dk][mode] = {
                "jung_acc": round(float(b["jung_by_s"].mean()), 5),
                "work_acc": round(float(b["work_by_s"].mean()), 5),
                "jung_tfidf": round(float(rjt[mode].mean()), 5),
                "work_tfidf": round(float(rwt[mode].mean()), 5),
                "gap": _boot_setting_ci(b["gap_by_s"], _det_seed(f"110ro|base|{dk}|{mode}")),
            }
    print(
        f"[ITEM110_READOUT] {args.label} BASE d70 fvf gap={base_summary['d70']['far_vs_far_any_other_s']['gap']['mean']:+.5f} "
        f"(J={base_summary['d70']['far_vs_far_any_other_s']['jung_acc']:.4f}, W={base_summary['d70']['far_vs_far_any_other_s']['work_acc']:.4f})",
        flush=True,
    )

    prefixes = [x.strip() for x in args.arm_prefixes.split(",") if x.strip()]
    arm_raw = {}
    arm_summaries = {}
    for pref in prefixes:
        seed_res = []
        tgs_ok = True
        for sd in SEEDS:
            pt = args.adapters_dir / f"{pref}_s{sd}.pt"
            assert pt.exists(), f"Missing adapter {pt}"
            st = torch.load(pt, map_location="cpu", weights_only=False)
            if isinstance(st, dict) and "adapter_state" in st:
                st = st["adapter_state"]
            wrappers = s1.attach_lora_wrappers(model, rank=16)
            try:
                b_scales = s1.load_adapter_into_wrappers(wrappers, st, dev)
                tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"110ro:{pref}_s{sd}")
                tgs_ok = tgs_ok and bool(tg["verified"])
                seed_res.append(_eval_item110_current())
            finally:
                s1.detach_lora_wrappers(wrappers)
                del wrappers, st
                gc.collect()
                torch.cuda.empty_cache()

        arm_raw[pref] = seed_res
        s_out = {"toggle_guards_all_passed": tgs_ok, "by_depth": {}}
        for d in DEPTHS:
            dk = f"d{d}"
            s_out["by_depth"][dk] = {}
            for mode in ("far_vs_far_any_other_s", "far_vs_near"):
                mj = np.mean([sr[dk][mode]["jung_by_s"] for sr in seed_res], axis=0)
                mw = np.mean([sr[dk][mode]["work_by_s"] for sr in seed_res], axis=0)
                mg = np.mean([sr[dk][mode]["gap_by_s"] for sr in seed_res], axis=0)
                bg = base_r[dk][mode]["gap_by_s"]
                s_out["by_depth"][dk][mode] = {
                    "jung_acc": round(float(mj.mean()), 5),
                    "work_acc": round(float(mw.mean()), 5),
                    "gap": _boot_setting_ci(mg, _det_seed(f"110ro|{pref}|{dk}|{mode}")),
                    "delta_vs_base_setting_boot": _boot_setting_ci(mg - bg, _det_seed(f"110ro|{pref}|{dk}|{mode}|vb")),
                    "delta_jung_vs_base": round(float((mj - base_r[dk][mode]["jung_by_s"]).mean()), 5),
                    "delta_work_vs_base": round(float((mw - base_r[dk][mode]["work_by_s"]).mean()), 5),
                    "per_seed_gap_means": [round(float(sr[dk][mode]["gap_by_s"].mean()), 5) for sr in seed_res],
                }
        arm_summaries[pref] = s_out
        r70 = s_out["by_depth"]["d70"]["far_vs_far_any_other_s"]
        print(
            f"[ITEM110_READOUT] {pref:22s} | d70 fvf gap={r70['gap']['mean']:+.5f} "
            f"(vs_base={r70['delta_vs_base_setting_boot']['mean']:+.5f} {r70['delta_vs_base_setting_boot']['ci95']} "
            f"dJ={r70['delta_jung_vs_base']:+.4f} dW={r70['delta_work_vs_base']:+.4f})",
            flush=True,
        )

    # Compute real-minus-shuffled contrasts for every matched pair (e.g. X_T1 vs X_T1s, X_T1b vs X_T1bs)
    twin_contrasts = {}
    for pref in prefixes:
        sh = pref + "s"
        if sh in arm_raw:
            twin_contrasts[f"{pref}_minus_{sh}"] = {}
            for d in DEPTHS:
                dk = f"d{d}"
                twin_contrasts[f"{pref}_minus_{sh}"][dk] = {}
                for mode in ("far_vs_far_any_other_s", "far_vs_near"):
                    mg1 = np.mean([sr[dk][mode]["gap_by_s"] for sr in arm_raw[pref]], axis=0)
                    mg2 = np.mean([sr[dk][mode]["gap_by_s"] for sr in arm_raw[sh]], axis=0)
                    twin_contrasts[f"{pref}_minus_{sh}"][dk][mode] = _boot_setting_ci(mg1 - mg2, _det_seed(f"110ro|tw|{pref}|{dk}|{mode}"))

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": f"Item 110 Readout on Saved Adapters ({args.label}, Qwen3-0.6B-Base, mean_excl_tok0, d50/d70/d85, NO TRAINING)",
        "model_id": MODEL_ID,
        "depth_to_layer_idx": {f"d{k}": int(v) for k, v in d2li.items()},
        "base_untouched": base_summary,
        "arms": arm_summaries,
        "twin_contrasts": twin_contrasts,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM110_READOUT] ALL_DONE label={args.label} saved -> {args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
