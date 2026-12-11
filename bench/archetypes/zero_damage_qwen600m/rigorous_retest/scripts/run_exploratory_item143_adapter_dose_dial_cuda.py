#!/usr/bin/env python3
"""
Exploratory Item 143 (Author Addition 1, 2026-11-30 19:43 PT; upgraded 2026-11-30 21:25 PT
with Referee's Trim + resume-safe per-setting checkpointing + 1 allow-listed line per setting)
— Adapter Dose Dial, No Training (FP32, saved Item 102 `120c` frozen adapters).

STATUS: EXPLORATORY_UNREGISTERED (Descriptive; zero training; pre-committed BEFORE running;
zero ARN/StoryAnalogy text stored in repo/JSON/logs; stdout emits allow-listed `[ITEM143 ...]`
and `[TOGGLE_GUARD ...]` lines only).

Protocol:
  - Saved adapters: `120c` frozen pass (`results_item102_wave1_primary_frozen/adapters/{dose}_{arm}_s{sd}.pt`)
    for `arm in (T1, T1s)`, `dose in (x4, x16)`, `seed in (101..105)` (20 adapters).
  - Scales: `s in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)` applied via `w.scale = base_scales[tag] * s`
    (toggle guard verified at `s = 1.0` on every adapter before scaling).
  - Referee's Trim (`--pass-mode trimmed`, default; `--pass-mode full` if struck by author):
      * Pass 1 (`pass1_s101_103_raw`): seeds `101-103`, ARN `raw` + StoryAnalogy + next-word loss
        (`wm234`, `fl295` conclusion) ONLY across all 6 scales.
      * Pass 2 (`pass2_s101_105_raw_chat`): rerun the full adapter (`s = 1.0`) AND the two best
        non-1.0 scales per `(dose, arm)` (ranked by Pass 1 raw ARN total delta vs base, tie-broken
        by lower `wm234` NLL delta) with seeds `101-105` AND BOTH `arn_raw` and `arn_chat`
        (`enable_thinking=False`) + StoryAnalogy + next-word loss.
      * Every reported record explicitly labels `pass_source` (`pass1_s101_103_raw` vs
        `pass2_s101_105_raw_chat`), `seeds`, and `includes_arn_chat`.
  - Resume-safe: saves per-setting JSON + NPZ checkpoints atomically in `--ckpt-dir` as each
    setting finishes, skips completed settings on restart, and prints one allow-listed `[ITEM143 ...]`
    line per setting.
  - Saves per-item hit & margin vectors strictly locally outside git (`--hits-cache-npz`).
"""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_item102_teacher_dose_grid_cuda as I102
import run_exploratory_item142_stage0_arn_all4_cuda as S0

MODEL_ID = "Qwen/Qwen3-0.6B"
SEEDS_PASS1 = (101, 102, 103)
SEEDS_PASS2 = (101, 102, 103, 104, 105)
DOSES = ("x4", "x16")
ARMS = ("T1", "T1s")
SCALES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
PARTITIONS = S0.PARTITIONS

T_CRIT_975 = {
    2: 12.706204736432095,
    3: 4.302652729911275,
    4: 3.182446305284263,
    5: 2.7764451051977987,
}


def _seed_t_ci(vals) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    m = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(max(1, n))
    tc = T_CRIT_975.get(n, 2.7764451051977987) if n > 1 else 0.0
    lo, hi = m - tc * se, m + tc * se
    return {
        "n": int(n),
        "df": int(max(0, n - 1)),
        "mean": round(m, 6),
        "sd": round(sd, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "sig_lt_0": bool(hi < 0.0),
        "sig_gt_0": bool(lo > 0.0),
        "values": [round(float(x), 6) for x in arr],
    }


def _atomic_write_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _save_evals_npz(path: Path, evs: list[dict], include_chat: bool):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "wm234_nll_cv2": np.array([e["wm234"]["nll_cv2"] for e in evs], dtype=np.float64),
        "wm234_item_cv2_sum": np.stack([e["wm234"]["item_cv2_sum"] for e in evs], axis=0).astype(np.float64),
        "fl_conc_nll_cv2": np.array([e["fl_conc"]["nll_cv2"] for e in evs], dtype=np.float64),
        "fl_conc_item_cv2_sum": np.stack([e["fl_conc"]["item_cv2_sum"] for e in evs], axis=0).astype(np.float64),
        "arn_raw_h": np.stack([e["arn_raw_h"] for e in evs], axis=0).astype(np.uint8),
        "arn_raw_m": np.stack([e["arn_raw_m"] for e in evs], axis=0).astype(np.float32),
        "sa_h": np.stack([e["sa_h"] for e in evs], axis=0).astype(np.uint8),
        "sa_m": np.stack([e["sa_m"] for e in evs], axis=0).astype(np.float32),
    }
    if include_chat:
        payload["arn_chat_h"] = np.stack([e["arn_chat_h"] for e in evs], axis=0).astype(np.uint8)
        payload["arn_chat_m"] = np.stack([e["arn_chat_m"] for e in evs], axis=0).astype(np.float32)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)


def _load_evals_npz(path: Path, include_chat: bool) -> list[dict]:
    d = np.load(path)
    n = int(d["wm234_nll_cv2"].shape[0])
    evs = []
    for i in range(n):
        rec = {
            "wm234": {"nll_cv2": float(d["wm234_nll_cv2"][i]), "item_cv2_sum": d["wm234_item_cv2_sum"][i]},
            "fl_conc": {"nll_cv2": float(d["fl_conc_nll_cv2"][i]), "item_cv2_sum": d["fl_conc_item_cv2_sum"][i]},
            "arn_raw_h": d["arn_raw_h"][i].astype(np.float64),
            "arn_raw_m": d["arn_raw_m"][i].astype(np.float64),
            "sa_h": d["sa_h"][i].astype(np.float64),
            "sa_m": d["sa_m"][i].astype(np.float64),
        }
        if include_chat:
            rec["arn_chat_h"] = d["arn_chat_h"][i].astype(np.float64)
            rec["arn_chat_m"] = d["arn_chat_m"][i].astype(np.float64)
        evs.append(rec)
    return evs


def _summarize_scale(
    evs: list[dict],
    base_ev: dict,
    masks: dict,
    dose: str,
    arm: str,
    sc: float,
    pass_label: str,
    seeds: tuple[int, ...],
    include_chat: bool,
) -> tuple[dict, list[dict]]:
    stag = f"s{sc:.2f}".replace(".", "p")
    s_rec = {
        "scale": float(sc),
        "pass_source": pass_label,
        "seeds": list(seeds),
        "includes_arn_chat": bool(include_chat),
    }
    for nkey in ("wm234", "fl_conc"):
        bs = base_ev[nkey]
        sd_d = [e[nkey]["nll_cv2"] - bs["nll_cv2"] for e in evs]
        mi_d = np.mean([e[nkey]["item_cv2_sum"] - bs["item_cv2_sum"] for e in evs], axis=0)
        s_rec[f"{nkey}_d"] = {
            "seed_t_ci": _seed_t_ci(sd_d),
            "passage_boot_ci": I102._boot_nll_diff_ci(mi_d, bs["item_tok"], I102._det_seed(f"143|{pass_label}|{dose}|{arm}|{stag}|{nkey}")),
        }

    sa_h = np.stack([e["sa_h"] for e in evs], axis=0)
    sa_m = np.stack([e["sa_m"] for e in evs], axis=0)
    s_rec["storyanalogy"] = {
        "acc_seed_t": _seed_t_ci([float(sa_h[i].mean()) for i in range(len(evs))]),
        "margin_seed_t": _seed_t_ci([float(sa_m[i].mean()) for i in range(len(evs))]),
        "delta_acc_vs_base_item_boot": S0._paired_boot_diff_ci(
            sa_h.mean(axis=0), base_ev["sa_h"], I102._det_seed(f"143|{pass_label}|{dose}|{arm}|{stag}|sa")
        ),
    }

    fmts = ("arn_raw", "arn_chat") if include_chat else ("arn_raw",)
    hits_marked = []
    for fmt in fmts:
        h_arr = np.stack([e[f"{fmt}_h"] for e in evs], axis=0)
        bh = base_ev[f"{fmt}_h"]
        mi_h = h_arr.mean(axis=0)
        f_rec = {}
        for pname in PARTITIONS:
            mk = masks[pname]
            sv = [float(h_arr[i, mk].mean()) for i in range(len(evs))]
            f_rec[pname] = {
                "acc_seed_t": _seed_t_ci(sv),
                "delta_vs_base_seed_t": _seed_t_ci([v - float(bh[mk].mean()) for v in sv]),
                "delta_vs_base_item_boot": S0._paired_boot_diff_ci(
                    mi_h[mk], bh[mk], I102._det_seed(f"143|{pass_label}|{dose}|{arm}|{stag}|{fmt}|{pname}")
                ),
            }
        tv = [float(h_arr[i].mean()) for i in range(len(evs))]
        tot_bt = S0._paired_boot_diff_ci(mi_h, bh, I102._det_seed(f"143|{pass_label}|{dose}|{arm}|{stag}|{fmt}|total"))
        f_rec["total"] = {
            "acc_seed_t": _seed_t_ci(tv),
            "delta_vs_base_seed_t": _seed_t_ci([v - float(bh.mean()) for v in tv]),
            "delta_vs_base_item_boot": tot_bt,
            "beats_base_item_ci_gt_0": bool(tot_bt["sig_gt_0"]),
        }
        slp_v = [float(h_arr[i, masks["near_vs_far"]].mean() - h_arr[i, masks["far_vs_near"]].mean()) for i in range(len(evs))]
        b_slp = float(bh[masks["near_vs_far"]].mean() - bh[masks["far_vs_near"]].mean())
        f_rec["surface_slope"] = {
            "slope_seed_t": _seed_t_ci(slp_v),
            "delta_vs_base_seed_t": _seed_t_ci([v - b_slp for v in slp_v]),
            "delta_vs_base_item_boot": S0._paired_boot_slope_diff_ci(
                mi_h[masks["near_vs_far"]], bh[masks["near_vs_far"]],
                mi_h[masks["far_vs_near"]], bh[masks["far_vs_near"]],
                I102._det_seed(f"143|{pass_label}|{dose}|{arm}|{stag}|{fmt}|slope"),
            ),
        }
        s_rec[fmt] = f_rec
        if tot_bt["sig_gt_0"]:
            hits_marked.append({
                "pass_source": pass_label,
                "dose": dose, "arm": arm, "scale": float(sc), "format": fmt,
                "total_acc": f_rec["total"]["acc_seed_t"]["mean"],
                "delta_vs_base": tot_bt["obs"], "item_boot_ci95": tot_bt["ci95"],
            })
    return s_rec, hits_marked


def _print_setting_line(pass_tag: str, dose: str, arm: str, sc: float, s_rec: dict, resumed: bool = False):
    r_tot = s_rec["arn_raw"]["total"]
    chat_part = ""
    if "arn_chat" in s_rec:
        c_tot = s_rec["arn_chat"]["total"]
        chat_part = f" chat_tot={c_tot['acc_seed_t']['mean']:.4f}(d={c_tot['delta_vs_base_item_boot']['obs']:+.4f},beat={c_tot['beats_base_item_ci_gt_0']})"
    res_tag = " [RESUMED]" if resumed else ""
    print(
        f"[ITEM143] {pass_tag} {dose} {arm:3s} s={sc:.2f} | "
        f"raw_tot={r_tot['acc_seed_t']['mean']:.4f}(d={r_tot['delta_vs_base_item_boot']['obs']:+.4f} {r_tot['delta_vs_base_item_boot']['ci95']} beat={r_tot['beats_base_item_ci_gt_0']}) "
        f"fvn={s_rec['arn_raw']['far_vs_near']['acc_seed_t']['mean']:.4f} "
        f"nvf={s_rec['arn_raw']['near_vs_far']['acc_seed_t']['mean']:.4f} "
        f"slp={s_rec['arn_raw']['surface_slope']['slope_seed_t']['mean']:+.4f}{chat_part} | "
        f"wm={s_rec['wm234_d']['seed_t_ci']['mean']:+.4f} fl={s_rec['fl_conc_d']['seed_t_ci']['mean']:+.4f} "
        f"SA={s_rec['storyanalogy']['acc_seed_t']['mean']:.4f}{res_tag}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp263-dir", type=Path, default=I102.EXP263_DIR)
    ap.add_argument("--storyanalogy-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--hits-cache-npz", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--pass-mode", choices=("trimmed", "full"), default="trimmed")
    ap.add_argument("--batch-size-nll", type=int, default=8)
    ap.add_argument("--batch-size-ab", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s1 = I102.s1
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    ckpt_dir = args.ckpt_dir if args.ckpt_dir is not None else (args.out_json.parent / f"{args.out_json.stem}_ckpt")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tok_A = tok.encode(" A", add_special_tokens=False)[-1]
    tok_B = tok.encode(" B", add_special_tokens=False)[-1]

    arn_cats, arn_raw_pairs, arn_chat_pairs = I102._load_arn_prompts(args.exp263_dir / "cache/arn_dataset.csv", tok)
    sa_pairs = I102._load_storyanalogy_prompts(args.storyanalogy_json, tok)
    masks = {p: (arn_cats == p) for p in PARTITIONS}

    dt = np.load(args.exp263_dir / "cache/test_s_frozen_donors_22_30_50.npz", allow_pickle=True)
    d_m_eval = dict(np.load(args.exp263_dir / "cache/targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    wm_f, wm_o = dt["wm_ev_ids_flat"], dt["wm_ev_ids_off"]
    wm_pf, wm_po = dt["wm_ev_pts_flat"], dt["wm_ev_pts_off"]
    wm380_seqs = [wm_f[int(wm_o[i]) : int(wm_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(len(wm_o) - 1)]
    wm380_pts = [np.clip(wm_pf[int(wm_po[i]) : int(wm_po[i + 1])].astype(np.int64), 1, len(wm380_seqs[i]) - 1).tolist() for i in range(len(wm_o) - 1)]
    hm_f, hm_o = d_m_eval["ev_ids_flat"], d_m_eval["ev_ids_off"]
    hm_set = {tuple(hm_f[int(hm_o[i]) : int(hm_o[i + 1])].astype(np.int64)[:512].tolist()) for i in range(len(hm_o) - 1)}
    c234_idx = [i for i, sq in enumerate(wm380_seqs) if tuple(sq) in hm_set]
    assert len(c234_idx) == 234
    wm234_seqs = [wm380_seqs[i] for i in c234_idx]
    wm234_pts = [wm380_pts[i] for i in c234_idx]
    wm234_slices = {"all_tokens": [np.ones(max(0, (len(sq) - 1) - int(pt[0])), dtype=bool) for sq, pt in zip(wm234_seqs, wm234_pts)]}

    lg_f, lg_o = dt["lg_ev_ids_flat"], dt["lg_ev_ids_off"]
    lg_pf, lg_po = dt["lg_ev_pts_flat"], dt["lg_ev_pts_off"]
    fl295_seqs = [lg_f[int(lg_o[i]) : int(lg_o[i + 1])].astype(np.int64)[:512].tolist() for i in range(len(lg_o) - 1)]
    fl295_pts = [np.clip(lg_pf[int(lg_po[i]) : int(lg_po[i + 1])].astype(np.int64), 1, len(fl295_seqs[i]) - 1).tolist() for i in range(len(lg_o) - 1)]
    fl_conc_masks, fl_conc_meta = I102.c234._build_formal_logic_conclusion_slices(fl295_seqs, fl295_pts, tok)
    assert fl_conc_meta["conclusion_mask_sha256"] == I102.EXPECTED_FL_MASK_SHA256
    fl295_slices = {
        "all_tokens": [np.ones(max(0, (len(sq) - 1) - int(pt[0])), dtype=bool) for sq, pt in zip(fl295_seqs, fl295_pts)],
        "conclusion_tokens": fl_conc_masks["conclusion_tokens"],
    }

    print(f"[ITEM143] mode={args.pass_mode} ARN={len(arn_cats)} SA={len(sa_pairs)} wm234=234 fl295=295 scales={SCALES}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()
    guard_tuple = s1.capture_unwrapped_guard_logits(model, wm234_seqs[:4], pad_id, dev)

    def _eval_one(include_chat: bool):
        wm = I102.eval_nll_slices_fp32(model, wm234_seqs, wm234_pts, wm234_slices, pad_id, dev, args.batch_size_nll)
        fl = I102.eval_nll_slices_fp32(model, fl295_seqs, fl295_pts, fl295_slices, pad_id, dev, args.batch_size_nll)
        _, rm, rh = I102.eval_ab_prompts_fp32(model, arn_raw_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        _, sm, sh = I102.eval_ab_prompts_fp32(model, sa_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        out = {
            "wm234": wm["slices"]["all_tokens"],
            "fl_conc": fl["slices"]["conclusion_tokens"],
            "arn_raw_h": rh, "arn_raw_m": rm,
            "sa_h": sh, "sa_m": sm,
        }
        if include_chat:
            _, cm, ch = I102.eval_ab_prompts_fp32(model, arn_chat_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
            out["arn_chat_h"] = ch
            out["arn_chat_m"] = cm
        return out

    # Resume-safe base reference (always computes both raw and chat once)
    base_npz = ckpt_dir / "base_ev.npz"
    base_json = ckpt_dir / "base_ref.json"
    if base_npz.exists() and base_json.exists():
        bd = np.load(base_npz)
        base_ev = {
            "wm234": {"nll_cv2": float(bd["wm234_nll_cv2"]), "item_cv2_sum": bd["wm234_item_cv2_sum"], "item_tok": bd["wm234_item_tok"]},
            "fl_conc": {"nll_cv2": float(bd["fl_conc_nll_cv2"]), "item_cv2_sum": bd["fl_conc_item_cv2_sum"], "item_tok": bd["fl_conc_item_tok"]},
            "arn_raw_h": bd["arn_raw_h"].astype(np.float64), "arn_raw_m": bd["arn_raw_m"].astype(np.float64),
            "arn_chat_h": bd["arn_chat_h"].astype(np.float64), "arn_chat_m": bd["arn_chat_m"].astype(np.float64),
            "sa_h": bd["sa_h"].astype(np.float64), "sa_m": bd["sa_m"].astype(np.float64),
        }
        base_ref = json.loads(base_json.read_text(encoding="utf-8"))
        print(f"[ITEM143] base raw_tot={base_ref['arn_raw']['total']:.4f} chat_tot={base_ref['arn_chat']['total']:.4f} wm234={base_ref['wm234_cv2']:.4f} [RESUMED]", flush=True)
    else:
        base_ev = _eval_one(include_chat=True)
        base_ref = {
            "wm234_cv2": base_ev["wm234"]["nll_cv2"],
            "fl_conc_cv2": base_ev["fl_conc"]["nll_cv2"],
            "storyanalogy_acc": round(float(base_ev["sa_h"].mean()), 5),
            "storyanalogy_margin": round(float(base_ev["sa_m"].mean()), 5),
        }
        for fmt in ("arn_raw", "arn_chat"):
            hv = base_ev[f"{fmt}_h"]
            base_ref[fmt] = {
                **{p: round(float(hv[masks[p]].mean()), 5) for p in PARTITIONS},
                "total": round(float(hv.mean()), 5),
                "surface_slope": round(float(hv[masks["near_vs_far"]].mean() - hv[masks["far_vs_near"]].mean()), 5),
            }
        np.savez_compressed(
            base_npz,
            wm234_nll_cv2=base_ev["wm234"]["nll_cv2"],
            wm234_item_cv2_sum=base_ev["wm234"]["item_cv2_sum"],
            wm234_item_tok=base_ev["wm234"]["item_tok"],
            fl_conc_nll_cv2=base_ev["fl_conc"]["nll_cv2"],
            fl_conc_item_cv2_sum=base_ev["fl_conc"]["item_cv2_sum"],
            fl_conc_item_tok=base_ev["fl_conc"]["item_tok"],
            arn_raw_h=base_ev["arn_raw_h"].astype(np.uint8),
            arn_raw_m=base_ev["arn_raw_m"].astype(np.float32),
            arn_chat_h=base_ev["arn_chat_h"].astype(np.uint8),
            arn_chat_m=base_ev["arn_chat_m"].astype(np.float32),
            sa_h=base_ev["sa_h"].astype(np.uint8),
            sa_m=base_ev["sa_m"].astype(np.float32),
        )
        _atomic_write_json(base_json, base_ref)
        print(
            f"[ITEM143] base raw_tot={base_ref['arn_raw']['total']:.4f} chat_tot={base_ref['arn_chat']['total']:.4f} "
            f"SA={base_ref['storyanalogy_acc']:.4f} wm234={base_ref['wm234_cv2']:.4f} fl_conc={base_ref['fl_conc_cv2']:.4f}",
            flush=True,
        )

    hits_cache = {
        "arn_cats": arn_cats,
        "base__arn_raw_hit": base_ev["arn_raw_h"].astype(np.uint8),
        "base__arn_raw_margin": base_ev["arn_raw_m"].astype(np.float32),
        "base__arn_chat_hit": base_ev["arn_chat_h"].astype(np.uint8),
        "base__arn_chat_margin": base_ev["arn_chat_m"].astype(np.float32),
        "base__sa_hit": base_ev["sa_h"].astype(np.uint8),
        "base__sa_margin": base_ev["sa_m"].astype(np.float32),
    }

    tg_json = ckpt_dir / "toggle_guards.json"
    tg_map = json.loads(tg_json.read_text(encoding="utf-8")) if tg_json.exists() else {}

    adir = args.exp263_dir / "results_item102_wave1_primary_frozen/adapters"
    results = {}
    marked_beats_base = []

    def _run_scale_setting(wrappers, states_by_sd: dict, dose: str, arm: str, sc: float, pass_label: str, seeds: tuple[int, ...], include_chat: bool):
        stag = f"s{sc:.2f}".replace(".", "p")
        ck_json = ckpt_dir / f"{pass_label}__{dose}__{arm}__{stag}.json"
        ck_npz = ckpt_dir / f"{pass_label}__{dose}__{arm}__{stag}.npz"
        if ck_json.exists() and ck_npz.exists():
            evs = _load_evals_npz(ck_npz, include_chat=include_chat)
            s_rec = json.loads(ck_json.read_text(encoding="utf-8"))
            _, mhits = _summarize_scale(evs, base_ev, masks, dose, arm, sc, pass_label, seeds, include_chat)
            _print_setting_line(pass_label, dose, arm, sc, s_rec, resumed=True)
            return evs, s_rec, mhits

        evs = []
        for sd in seeds:
            b_scales = s1.load_adapter_into_wrappers(wrappers, states_by_sd[sd], dev)
            tg_key = f"{dose}_{arm}_s{sd}"
            if tg_key not in tg_map:
                tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"143:{tg_key}")
                tg_map[tg_key] = bool(tg["verified"])
                _atomic_write_json(tg_json, tg_map)
            for tag, _, _, _, w in wrappers:
                w.scale = float(b_scales[tag]) * float(sc)
            evs.append(_eval_one(include_chat=include_chat))

        s_rec, mhits = _summarize_scale(evs, base_ev, masks, dose, arm, sc, pass_label, seeds, include_chat)
        _save_evals_npz(ck_npz, evs, include_chat=include_chat)
        _atomic_write_json(ck_json, s_rec)
        _print_setting_line(pass_label, dose, arm, sc, s_rec, resumed=False)
        return evs, s_rec, mhits

    for dose in DOSES:
        results[dose] = {}
        for arm in ARMS:
            states_by_sd = {}
            for sd in SEEDS_PASS2:
                pt_p = adir / f"{dose}_{arm}_s{sd}.pt"
                assert pt_p.exists(), f"Missing saved 120c adapter: {pt_p}"
                states_by_sd[sd] = torch.load(pt_p, map_location="cpu", weights_only=True)

            wrappers = s1.attach_lora_wrappers(model, rank=16)
            try:
                if args.pass_mode == "full":
                    p2_out = {}
                    for sc in SCALES:
                        evs, s_rec, mhits = _run_scale_setting(
                            wrappers, states_by_sd, dose, arm, sc, "pass2_s101_105_raw_chat", SEEDS_PASS2, True
                        )
                        p2_out[str(sc)] = s_rec
                        marked_beats_base.extend(mhits)
                        stag = f"s{sc:.2f}".replace(".", "p")
                        for fmt in ("arn_raw", "arn_chat"):
                            hits_cache[f"pass2__{dose}__{arm}__{stag}__{fmt}_hit"] = np.stack([e[f"{fmt}_h"] for e in evs], axis=0).astype(np.uint8)
                            hits_cache[f"pass2__{dose}__{arm}__{stag}__{fmt}_margin"] = np.stack([e[f"{fmt}_m"] for e in evs], axis=0).astype(np.float32)
                        hits_cache[f"pass2__{dose}__{arm}__{stag}__sa_hit"] = np.stack([e["sa_h"] for e in evs], axis=0).astype(np.uint8)
                    results[dose][arm] = {"pass2_s101_105_raw_chat": p2_out}
                else:
                    # Pass 1: seeds 101-103, ARN raw + SA + NLL across all 6 scales
                    p1_out = {}
                    for sc in SCALES:
                        evs, s_rec, mhits = _run_scale_setting(
                            wrappers, states_by_sd, dose, arm, sc, "pass1_s101_103_raw", SEEDS_PASS1, False
                        )
                        p1_out[str(sc)] = s_rec
                        marked_beats_base.extend(mhits)
                        stag = f"s{sc:.2f}".replace(".", "p")
                        hits_cache[f"pass1__{dose}__{arm}__{stag}__arn_raw_hit"] = np.stack([e["arn_raw_h"] for e in evs], axis=0).astype(np.uint8)
                        hits_cache[f"pass1__{dose}__{arm}__{stag}__arn_raw_margin"] = np.stack([e["arn_raw_m"] for e in evs], axis=0).astype(np.float32)
                        hits_cache[f"pass1__{dose}__{arm}__{stag}__sa_hit"] = np.stack([e["sa_h"] for e in evs], axis=0).astype(np.uint8)

                    # Select 2 best non-1.0 scales from Pass 1 for Pass 2 confirmation (5 seeds + chat)
                    non_full = [sc for sc in SCALES if abs(sc - 1.0) > 1e-6]
                    non_full.sort(
                        key=lambda sc: (
                            p1_out[str(sc)]["arn_raw"]["total"]["delta_vs_base_item_boot"]["obs"],
                            -p1_out[str(sc)]["wm234_d"]["seed_t_ci"]["mean"],
                        ),
                        reverse=True,
                    )
                    pass2_scales = [1.0] + non_full[:2]
                    print(f"[ITEM143] {dose} {arm} pass2_selected_scales={pass2_scales} (full=1.0 + top2_non_full={non_full[:2]})", flush=True)

                    p2_out = {}
                    for sc in pass2_scales:
                        evs, s_rec, mhits = _run_scale_setting(
                            wrappers, states_by_sd, dose, arm, sc, "pass2_s101_105_raw_chat", SEEDS_PASS2, True
                        )
                        p2_out[str(sc)] = s_rec
                        marked_beats_base.extend(mhits)
                        stag = f"s{sc:.2f}".replace(".", "p")
                        for fmt in ("arn_raw", "arn_chat"):
                            hits_cache[f"pass2__{dose}__{arm}__{stag}__{fmt}_hit"] = np.stack([e[f"{fmt}_h"] for e in evs], axis=0).astype(np.uint8)
                            hits_cache[f"pass2__{dose}__{arm}__{stag}__{fmt}_margin"] = np.stack([e[f"{fmt}_m"] for e in evs], axis=0).astype(np.float32)
                        hits_cache[f"pass2__{dose}__{arm}__{stag}__sa_hit"] = np.stack([e["sa_h"] for e in evs], axis=0).astype(np.uint8)

                    results[dose][arm] = {
                        "pass1_s101_103_raw": p1_out,
                        "pass2_selected_scales": pass2_scales,
                        "pass2_s101_105_raw_chat": p2_out,
                    }
            finally:
                s1.detach_lora_wrappers(wrappers)
                del wrappers, states_by_sd
                gc.collect()
                torch.cuda.empty_cache()

    args.hits_cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.hits_cache_npz, **hits_cache)

    tg_pass = sum(1 for v in tg_map.values() if v)
    tg_tot = len(tg_map)
    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "descriptive_only": True,
        "item": "Item 143 (Addition 1) — Adapter Dose Dial (No Training; 120c Frozen T1/T1s at x4/x16, s=0.25..1.5)",
        "referee_trim_protocol": {
            "pass_mode": args.pass_mode,
            "pass1_definition": "pass1_s101_103_raw: seeds 101-103, ARN raw + StoryAnalogy + wm234 + fl_conc only (all 6 scales).",
            "pass2_definition": "pass2_s101_105_raw_chat: seeds 101-105, ARN raw + ARN chat + StoryAnalogy + wm234 + fl_conc (s=1.0 full + top-2 non-1.0 scales per dose/arm).",
            "note": "Every setting record explicitly states pass_source, seeds, and includes_arn_chat.",
        },
        "sign_convention_nll": "arm_minus_base_cv2_NLL_negative_is_better",
        "zero_arn_text_stored": True,
        "script_sha256": script_sha,
        "scales": list(SCALES),
        "toggle_guards_passed": tg_pass,
        "toggle_guards_total": tg_tot,
        "base_reference": base_ref,
        "marked_scales_total_arn_beats_base_item_ci_gt_0": marked_beats_base,
        "by_dose": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    _atomic_write_json(args.out_json, rep)
    print(f"[ITEM143] ALL_DONE mode={args.pass_mode} tg={tg_pass}/{tg_tot} marked_hits={len(marked_beats_base)} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
