#!/usr/bin/env python3
"""
Exploratory Item 146 Parts 1-3 (Author Go-Ahead, 2026-11-30 20:05 PT; upgraded 2026-11-30 21:25 PT
with Referee's Trim + T1_x4->T8_x4->T1_x16 order + resume-safe per-setting checkpointing +
1 allow-listed line per setting) — Band Surgery & Module Split on Saved Frozen-Pass Adapters
T1 x4, T8 x4, and T1 x16 (FP32, ZERO Training).

STATUS: EXPLORATORY_UNREGISTERED (Pre-committed BEFORE running; zero training; zero ARN/StoryAnalogy text
stored in repo/JSON/logs; stdout emits allow-listed `[ITEM146_P123 ...]` and `[TOGGLE_GUARD ...]` lines only).

Protocol:
  - Saved `120c` frozen adapters (`results_item102_wave1_primary_frozen/adapters/`) in MANDATORY order:
      1. `T1_x4` (`x4_T1`)
      2. `T8_x4` (`x4_T8`)
      3. `T1_x16` (`x16_T1`)
  - Part 1 (Band Surgery, bands following trained read blocks 8/14/19/23):
      Bands: `L2_8` (2..8), `L9_14` (9..14), `L15_19` (15..19), `L20_23` (20..23), `L24_27` (24..27).
      Both directions: `only_<band>`, `except_<band>` (incl. `except_L24_27` = all-except-L24-27),
      plus `only_L2_19` and `full`.
  - Part 2 (Module Split, all layers L2..L27): `only_o_proj`, `only_down_proj`.
  - Referee's Trim (`--pass-mode trimmed`, default; `--pass-mode full` if struck by author):
      * Pass 1 (`pass1_s101_103_raw`): seeds `101-103`, ARN `raw` + StoryAnalogy + next-word loss
        (`wm234`, `fl295` conclusion, `brand_new`) ONLY across all 14 settings per adapter.
      * Pass 2 (`pass2_s101_105_raw_chat`): for EACH adapter, rerun `full` AND the two best non-full
        settings (selected from Pass 1 prioritizing non-full settings that strictly reduce `wm234`
        damage vs `full` if >= 2 exist, ranked by `(raw_tot_delta_vs_base, -wm234_delta_vs_base)`),
        with seeds `101-105` AND BOTH `arn_raw` and `arn_chat` (`enable_thinking=False`) + SA + NLL.
      * Part 3 Scale Follow-Up (`s = 0.5, 1.0, 1.5`): applied to the two best-looking non-full surgical
        settings overall (drawn from the Pass 2 confirmed pool!) with seeds `101-105` and BOTH `raw` + `chat`
        (`s = 1.0` reused directly from Pass 2).
      * Every reported record explicitly labels `pass_source`, `seeds`, and `includes_arn_chat`.
  - Resume-safe: saves per-setting JSON + NPZ checkpoints atomically in `--ckpt-dir` as each
    setting finishes, skips completed settings on restart, and prints one allow-listed
    `[ITEM146_P123 ...]` line per setting.
  - Part 4 Cautions embedded explicitly in report JSON.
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
# Mandatory order (Author Scheduling Change Point 5): T1 x4 first, then T8 x4, then T1 x16.
ADAPTER_SPECS = [
    ("T1_x4", "x4_T1"),
    ("T8_x4", "x4_T8"),
    ("T1_x16", "x16_T1"),
]
BANDS = {
    "L2_8": set(range(2, 9)),
    "L9_14": set(range(9, 15)),
    "L15_19": set(range(15, 20)),
    "L20_23": set(range(20, 24)),
    "L24_27": set(range(24, 28)),
}
ALL_ACTIVE_LAYERS = set(range(2, 28))
PARTITIONS = S0.PARTITIONS

SURGERY_SETTINGS = (
    [("full", ALL_ACTIVE_LAYERS, {"o_proj", "down_proj"})]
    + [(f"only_{b}", lays, {"o_proj", "down_proj"}) for b, lays in BANDS.items()]
    + [(f"except_{b}", ALL_ACTIVE_LAYERS - lays, {"o_proj", "down_proj"}) for b, lays in BANDS.items()]
    + [("only_L2_19", set(range(2, 20)), {"o_proj", "down_proj"})]
    + [("only_o_proj", ALL_ACTIVE_LAYERS, {"o_proj"})]
    + [("only_down_proj", ALL_ACTIVE_LAYERS, {"down_proj"})]
)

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
    payload = {}
    for nkey in ("wm234", "fl_conc", "brand_new"):
        payload[f"{nkey}_nll_cv2"] = np.array([e[nkey]["nll_cv2"] for e in evs], dtype=np.float64)
        payload[f"{nkey}_item_cv2_sum"] = np.stack([e[nkey]["item_cv2_sum"] for e in evs], axis=0).astype(np.float64)
    payload["arn_raw_h"] = np.stack([e["arn_raw_h"] for e in evs], axis=0).astype(np.uint8)
    payload["arn_raw_m"] = np.stack([e["arn_raw_m"] for e in evs], axis=0).astype(np.float32)
    payload["sa_h"] = np.stack([e["sa_h"] for e in evs], axis=0).astype(np.uint8)
    payload["sa_m"] = np.stack([e["sa_m"] for e in evs], axis=0).astype(np.float32)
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
        rec = {}
        for nkey in ("wm234", "fl_conc", "brand_new"):
            rec[nkey] = {"nll_cv2": float(d[f"{nkey}_nll_cv2"][i]), "item_cv2_sum": d[f"{nkey}_item_cv2_sum"][i]}
        rec["arn_raw_h"] = d["arn_raw_h"][i].astype(np.float64)
        rec["arn_raw_m"] = d["arn_raw_m"][i].astype(np.float64)
        rec["sa_h"] = d["sa_h"][i].astype(np.float64)
        rec["sa_m"] = d["sa_m"][i].astype(np.float64)
        if include_chat:
            rec["arn_chat_h"] = d["arn_chat_h"][i].astype(np.float64)
            rec["arn_chat_m"] = d["arn_chat_m"][i].astype(np.float64)
        evs.append(rec)
    return evs


def _parse_tag(tag: str) -> tuple[int, str]:
    lpart, mpart = tag.split(".", 1)
    return int(lpart[1:]), mpart


def _apply_mask_and_scale(wrappers, b_scales: dict, active_layers: set, active_mods: set, mult: float = 1.0):
    n_on = 0
    for tag, _, _, _, w in wrappers:
        li, mname = _parse_tag(tag)
        if (li in active_layers) and (mname in active_mods):
            w.scale = float(b_scales[tag]) * float(mult)
            n_on += 1
        else:
            w.scale = 0.0
    return n_on


def _summarize_setting(
    evs: list[dict],
    base_ev: dict,
    full_evs: list[dict] | None,
    masks: dict,
    seed_prefix: str,
    pass_label: str = "pass2_s101_105_raw_chat",
    seeds: tuple[int, ...] = SEEDS_PASS2,
    include_chat: bool = True,
) -> dict:
    n_sd = len(evs)
    rec = {
        "pass_source": pass_label,
        "seeds": list(seeds),
        "includes_arn_chat": bool(include_chat),
        "nll_vs_base": {},
        "nll_vs_full": {},
    }
    for nkey in ("wm234", "fl_conc", "brand_new"):
        bs = base_ev[nkey]
        sd_vb = [e[nkey]["nll_cv2"] - bs["nll_cv2"] for e in evs]
        mi_vb = np.mean([e[nkey]["item_cv2_sum"] - bs["item_cv2_sum"] for e in evs], axis=0)
        rec["nll_vs_base"][nkey] = {
            "seed_t_ci": _seed_t_ci(sd_vb),
            "passage_boot_ci": I102._boot_nll_diff_ci(mi_vb, bs["item_tok"], I102._det_seed(f"{seed_prefix}|vb|{nkey}")),
        }
        if full_evs is not None:
            sd_vf = [e[nkey]["nll_cv2"] - fe[nkey]["nll_cv2"] for e, fe in zip(evs, full_evs)]
            mi_vf = np.mean([e[nkey]["item_cv2_sum"] - fe[nkey]["item_cv2_sum"] for e, fe in zip(evs, full_evs)], axis=0)
            rec["nll_vs_full"][nkey] = {
                "seed_t_ci": _seed_t_ci(sd_vf),
                "passage_boot_ci": I102._boot_nll_diff_ci(mi_vf, bs["item_tok"], I102._det_seed(f"{seed_prefix}|vf|{nkey}")),
            }

    sa_h = np.stack([e["sa_h"] for e in evs], axis=0)
    sa_m = np.stack([e["sa_m"] for e in evs], axis=0)
    sa_rec = {
        "acc_seed_t": _seed_t_ci([float(sa_h[i].mean()) for i in range(n_sd)]),
        "margin_seed_t": _seed_t_ci([float(sa_m[i].mean()) for i in range(n_sd)]),
        "delta_vs_base_item_boot": S0._paired_boot_diff_ci(sa_h.mean(axis=0), base_ev["sa_h"], I102._det_seed(f"{seed_prefix}|vb|sa")),
    }
    if full_evs is not None:
        fsa_h = np.stack([fe["sa_h"] for fe in full_evs], axis=0)
        sa_rec["delta_vs_full_item_boot"] = S0._paired_boot_diff_ci(sa_h.mean(axis=0), fsa_h.mean(axis=0), I102._det_seed(f"{seed_prefix}|vf|sa"))
    rec["storyanalogy"] = sa_rec

    fmts = ("arn_raw", "arn_chat") if include_chat else ("arn_raw",)
    for fmt in fmts:
        h_arr = np.stack([e[f"{fmt}_h"] for e in evs], axis=0)
        bh = base_ev[f"{fmt}_h"]
        fh_arr = np.stack([fe[f"{fmt}_h"] for fe in full_evs], axis=0) if full_evs is not None else None
        mi_h = h_arr.mean(axis=0)
        fmi_h = fh_arr.mean(axis=0) if fh_arr is not None else None
        f_rec = {}
        for pname in PARTITIONS:
            mk = masks[pname]
            sv = [float(h_arr[i, mk].mean()) for i in range(n_sd)]
            p_rec = {
                "acc_seed_t": _seed_t_ci(sv),
                "delta_vs_base_seed_t": _seed_t_ci([v - float(bh[mk].mean()) for v in sv]),
                "delta_vs_base_item_boot": S0._paired_boot_diff_ci(mi_h[mk], bh[mk], I102._det_seed(f"{seed_prefix}|vb|{fmt}|{pname}")),
            }
            if fh_arr is not None:
                fsv = [float(fh_arr[i, mk].mean()) for i in range(n_sd)]
                p_rec["delta_vs_full_seed_t"] = _seed_t_ci([a - b for a, b in zip(sv, fsv)])
                p_rec["delta_vs_full_item_boot"] = S0._paired_boot_diff_ci(mi_h[mk], fmi_h[mk], I102._det_seed(f"{seed_prefix}|vf|{fmt}|{pname}"))
            f_rec[pname] = p_rec

        tv = [float(h_arr[i].mean()) for i in range(n_sd)]
        tot_rec = {
            "acc_seed_t": _seed_t_ci(tv),
            "delta_vs_base_seed_t": _seed_t_ci([v - float(bh.mean()) for v in tv]),
            "delta_vs_base_item_boot": S0._paired_boot_diff_ci(mi_h, bh, I102._det_seed(f"{seed_prefix}|vb|{fmt}|total")),
        }
        if fh_arr is not None:
            ftv = [float(fh_arr[i].mean()) for i in range(n_sd)]
            tot_rec["delta_vs_full_seed_t"] = _seed_t_ci([a - b for a, b in zip(tv, ftv)])
            tot_rec["delta_vs_full_item_boot"] = S0._paired_boot_diff_ci(mi_h, fmi_h, I102._det_seed(f"{seed_prefix}|vf|{fmt}|total"))
        f_rec["total"] = tot_rec

        slp_v = [float(h_arr[i, masks["near_vs_far"]].mean() - h_arr[i, masks["far_vs_near"]].mean()) for i in range(n_sd)]
        b_slp = float(bh[masks["near_vs_far"]].mean() - bh[masks["far_vs_near"]].mean())
        slp_rec = {
            "slope_seed_t": _seed_t_ci(slp_v),
            "delta_vs_base_seed_t": _seed_t_ci([v - b_slp for v in slp_v]),
            "delta_vs_base_item_boot": S0._paired_boot_slope_diff_ci(
                mi_h[masks["near_vs_far"]], bh[masks["near_vs_far"]],
                mi_h[masks["far_vs_near"]], bh[masks["far_vs_near"]],
                I102._det_seed(f"{seed_prefix}|vb|{fmt}|slope"),
            ),
        }
        if fh_arr is not None:
            fslp_v = [float(fh_arr[i, masks["near_vs_far"]].mean() - fh_arr[i, masks["far_vs_near"]].mean()) for i in range(n_sd)]
            slp_rec["delta_vs_full_seed_t"] = _seed_t_ci([a - b for a, b in zip(slp_v, fslp_v)])
            slp_rec["delta_vs_full_item_boot"] = S0._paired_boot_slope_diff_ci(
                mi_h[masks["near_vs_far"]], fmi_h[masks["near_vs_far"]],
                mi_h[masks["far_vs_near"]], fmi_h[masks["far_vs_near"]],
                I102._det_seed(f"{seed_prefix}|vf|{fmt}|slope"),
            )
        f_rec["surface_slope"] = slp_rec
        rec[fmt] = f_rec
    return rec


def _print_setting_line(pass_tag: str, akey: str, sn: str, s_rec: dict, resumed: bool = False):
    rt = s_rec["arn_raw"]["total"]
    wm_d = s_rec["nll_vs_base"]["wm234"]["seed_t_ci"]["mean"]
    fl_d = s_rec["nll_vs_base"]["fl_conc"]["seed_t_ci"]["mean"]
    bn_d = s_rec["nll_vs_base"]["brand_new"]["seed_t_ci"]["mean"]
    chat_part = ""
    if "arn_chat" in s_rec:
        ct = s_rec["arn_chat"]["total"]
        chat_part = f" chat_tot={ct['acc_seed_t']['mean']:.4f}(vb={ct['delta_vs_base_item_boot']['obs']:+.4f})"
    res_tag = " [RESUMED]" if resumed else ""
    print(
        f"[ITEM146_P123] {pass_tag} {akey:6s} {sn:14s} | raw_tot={rt['acc_seed_t']['mean']:.4f} "
        f"(vb={rt['delta_vs_base_item_boot']['obs']:+.4f} {rt['delta_vs_base_item_boot']['ci95']}) "
        f"fvn={s_rec['arn_raw']['far_vs_near']['acc_seed_t']['mean']:.4f} "
        f"nvf={s_rec['arn_raw']['near_vs_far']['acc_seed_t']['mean']:.4f} "
        f"slp={s_rec['arn_raw']['surface_slope']['slope_seed_t']['mean']:+.4f}{chat_part} | "
        f"wm={wm_d:+.4f} fl={fl_d:+.4f} bn={bn_d:+.4f} SA={s_rec['storyanalogy']['acc_seed_t']['mean']:.4f}{res_tag}",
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

    bn_rows = [json.loads(l) for l in open(args.exp263_dir / "cache/brand_new_myths.jsonl") if l.strip()]
    bn_seqs = [tok.encode(r["text"], add_special_tokens=False) for r in bn_rows]
    bn_slices = {"all_tokens": [np.ones(len(sq) - 1, dtype=bool) for sq in bn_seqs]}

    print(f"[ITEM146_P123] mode={args.pass_mode} order={[a for a, _ in ADAPTER_SPECS]} n_settings={len(SURGERY_SETTINGS)}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()
    guard_tuple = s1.capture_unwrapped_guard_logits(model, wm234_seqs[:4], pad_id, dev)

    def _eval_one(include_chat: bool):
        wm = I102.eval_nll_slices_fp32(model, wm234_seqs, wm234_pts, wm234_slices, pad_id, dev, args.batch_size_nll)
        fl = I102.eval_nll_slices_fp32(model, fl295_seqs, fl295_pts, fl295_slices, pad_id, dev, args.batch_size_nll)
        bn = I102.eval_nll_slices_fp32(model, bn_seqs, None, bn_slices, pad_id, dev, args.batch_size_nll)
        _, rm, rh = I102.eval_ab_prompts_fp32(model, arn_raw_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        _, sm, sh = I102.eval_ab_prompts_fp32(model, sa_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
        out = {
            "wm234": wm["slices"]["all_tokens"],
            "fl_conc": fl["slices"]["conclusion_tokens"],
            "brand_new": bn["slices"]["all_tokens"],
            "arn_raw_h": rh, "arn_raw_m": rm,
            "sa_h": sh, "sa_m": sm,
        }
        if include_chat:
            _, cm, ch = I102.eval_ab_prompts_fp32(model, arn_chat_pairs, tok_A, tok_B, pad_id, dev, args.batch_size_ab)
            out["arn_chat_h"] = ch
            out["arn_chat_m"] = cm
        return out

    # Resume-safe base reference (computes raw + chat once)
    base_npz = ckpt_dir / "base_ev.npz"
    base_json = ckpt_dir / "base_ref.json"
    if base_npz.exists() and base_json.exists():
        bd = np.load(base_npz)
        base_ev = {}
        for nkey in ("wm234", "fl_conc", "brand_new"):
            base_ev[nkey] = {
                "nll_cv2": float(bd[f"{nkey}_nll_cv2"]),
                "item_cv2_sum": bd[f"{nkey}_item_cv2_sum"],
                "item_tok": bd[f"{nkey}_item_tok"],
            }
        base_ev["arn_raw_h"] = bd["arn_raw_h"].astype(np.float64)
        base_ev["arn_raw_m"] = bd["arn_raw_m"].astype(np.float64)
        base_ev["arn_chat_h"] = bd["arn_chat_h"].astype(np.float64)
        base_ev["arn_chat_m"] = bd["arn_chat_m"].astype(np.float64)
        base_ev["sa_h"] = bd["sa_h"].astype(np.float64)
        base_ev["sa_m"] = bd["sa_m"].astype(np.float64)
        base_ref = json.loads(base_json.read_text(encoding="utf-8"))
        print(f"[ITEM146_P123] base raw_tot={base_ref['arn_raw']['total']:.4f} chat_tot={base_ref['arn_chat']['total']:.4f} wm234={base_ref['wm234_cv2']:.4f} [RESUMED]", flush=True)
    else:
        base_ev = _eval_one(include_chat=True)
        base_ref = {
            "wm234_cv2": base_ev["wm234"]["nll_cv2"],
            "fl_conc_cv2": base_ev["fl_conc"]["nll_cv2"],
            "brand_new_cv2": base_ev["brand_new"]["nll_cv2"],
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
        payload = {}
        for nkey in ("wm234", "fl_conc", "brand_new"):
            payload[f"{nkey}_nll_cv2"] = base_ev[nkey]["nll_cv2"]
            payload[f"{nkey}_item_cv2_sum"] = base_ev[nkey]["item_cv2_sum"]
            payload[f"{nkey}_item_tok"] = base_ev[nkey]["item_tok"]
        payload["arn_raw_h"] = base_ev["arn_raw_h"].astype(np.uint8)
        payload["arn_raw_m"] = base_ev["arn_raw_m"].astype(np.float32)
        payload["arn_chat_h"] = base_ev["arn_chat_h"].astype(np.uint8)
        payload["arn_chat_m"] = base_ev["arn_chat_m"].astype(np.float32)
        payload["sa_h"] = base_ev["sa_h"].astype(np.uint8)
        payload["sa_m"] = base_ev["sa_m"].astype(np.float32)
        np.savez_compressed(base_npz, **payload)
        _atomic_write_json(base_json, base_ref)
        print(
            f"[ITEM146_P123] base raw_tot={base_ref['arn_raw']['total']:.4f} chat_tot={base_ref['arn_chat']['total']:.4f} "
            f"wm234={base_ref['wm234_cv2']:.4f} fl_conc={base_ref['fl_conc_cv2']:.4f} bn={base_ref['brand_new_cv2']:.4f}",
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
    adapters_out = {}
    full_evals_p2_by_adapter = {}
    pass2_candidates_overall = []
    setting_lookup = {sn: (lays, mods) for sn, lays, mods in SURGERY_SETTINGS}

    def _run_surgery_setting(
        wrappers,
        states_by_sd: dict,
        akey: str,
        sn: str,
        lays: set,
        mods: set,
        mult: float,
        full_evs: list[dict] | None,
        pass_label: str,
        seeds: tuple[int, ...],
        include_chat: bool,
        ck_tag: str,
    ):
        ck_json = ckpt_dir / f"{ck_tag}.json"
        ck_npz = ckpt_dir / f"{ck_tag}.npz"
        if ck_json.exists() and ck_npz.exists():
            evs = _load_evals_npz(ck_npz, include_chat=include_chat)
            s_rec = json.loads(ck_json.read_text(encoding="utf-8"))
            _print_setting_line(pass_label, akey, f"{sn}@s{mult:.1f}" if abs(mult - 1.0) > 1e-6 else sn, s_rec, resumed=True)
            return evs, s_rec

        evs = []
        for sd in seeds:
            b_scales = s1.load_adapter_into_wrappers(wrappers, states_by_sd[sd], dev)
            tg_key = f"{akey}_s{sd}"
            if tg_key not in tg_map:
                tg = s1.verify_lora_toggle_guard(model, wrappers, b_scales, guard_tuple, dev, label=f"146p123:{tg_key}")
                tg_map[tg_key] = bool(tg["verified"])
                _atomic_write_json(tg_json, tg_map)
            _apply_mask_and_scale(wrappers, b_scales, lays, mods, mult=mult)
            evs.append(_eval_one(include_chat=include_chat))

        s_rec = _summarize_setting(
            evs, base_ev, full_evs, masks,
            seed_prefix=f"146p123|{ck_tag}",
            pass_label=pass_label,
            seeds=seeds,
            include_chat=include_chat,
        )
        s_rec["active_layers"] = sorted(list(lays))
        s_rec["active_modules"] = sorted(list(mods))
        s_rec["scale_mult"] = float(mult)
        if sn == "except_L24_27":
            s_rec["alias"] = "all_except_L24_27"
        _save_evals_npz(ck_npz, evs, include_chat=include_chat)
        _atomic_write_json(ck_json, s_rec)
        _print_setting_line(pass_label, akey, f"{sn}@s{mult:.1f}" if abs(mult - 1.0) > 1e-6 else sn, s_rec, resumed=False)
        return evs, s_rec

    for akey, fprefix in ADAPTER_SPECS:
        ta0 = time.time()
        states_by_sd = {}
        for sd in SEEDS_PASS2:
            pt_p = adir / f"{fprefix}_s{sd}.pt"
            assert pt_p.exists(), f"Missing adapter: {pt_p}"
            states_by_sd[sd] = torch.load(pt_p, map_location="cpu", weights_only=True)

        wrappers = s1.attach_lora_wrappers(model, rank=16)
        try:
            if args.pass_mode == "full":
                p2_out = {}
                full_evs_p2 = None
                for sn, lays, mods in SURGERY_SETTINGS:
                    evs, s_rec = _run_surgery_setting(
                        wrappers, states_by_sd, akey, sn, lays, mods, 1.0,
                        (None if sn == "full" else full_evs_p2),
                        "pass2_s101_105_raw_chat", SEEDS_PASS2, True, f"pass2__{akey}__{sn}",
                    )
                    if sn == "full":
                        full_evs_p2 = evs
                    p2_out[sn] = s_rec
                    for fmt in ("arn_raw", "arn_chat"):
                        hits_cache[f"pass2__{akey}__{sn}__{fmt}_hit"] = np.stack([e[f"{fmt}_h"] for e in evs], axis=0).astype(np.uint8)
                        hits_cache[f"pass2__{akey}__{sn}__{fmt}_margin"] = np.stack([e[f"{fmt}_m"] for e in evs], axis=0).astype(np.float32)
                    hits_cache[f"pass2__{akey}__{sn}__sa_hit"] = np.stack([e["sa_h"] for e in evs], axis=0).astype(np.uint8)
                    if sn != "full":
                        pass2_candidates_overall.append({
                            "adapter": akey, "file_prefix": fprefix, "setting": sn,
                            "raw_tot_delta_vs_base": s_rec["arn_raw"]["total"]["delta_vs_base_item_boot"]["obs"],
                            "chat_tot_delta_vs_base": s_rec["arn_chat"]["total"]["delta_vs_base_item_boot"]["obs"],
                            "wm234_delta_vs_base": s_rec["nll_vs_base"]["wm234"]["seed_t_ci"]["mean"],
                            "wm234_delta_vs_full": s_rec["nll_vs_full"]["wm234"]["seed_t_ci"]["mean"],
                        })
                full_evals_p2_by_adapter[akey] = full_evs_p2
                adapters_out[akey] = {
                    "pass2_s101_105_raw_chat": p2_out,
                    "elapsed_sec": round(time.time() - ta0, 1),
                }
            else:
                # Pass 1: seeds 101-103, ARN raw + SA + NLL across all 14 settings
                p1_out = {}
                full_evs_p1 = None
                p1_cands = []
                for sn, lays, mods in SURGERY_SETTINGS:
                    evs, s_rec = _run_surgery_setting(
                        wrappers, states_by_sd, akey, sn, lays, mods, 1.0,
                        (None if sn == "full" else full_evs_p1),
                        "pass1_s101_103_raw", SEEDS_PASS1, False, f"pass1__{akey}__{sn}",
                    )
                    if sn == "full":
                        full_evs_p1 = evs
                    p1_out[sn] = s_rec
                    hits_cache[f"pass1__{akey}__{sn}__arn_raw_hit"] = np.stack([e["arn_raw_h"] for e in evs], axis=0).astype(np.uint8)
                    hits_cache[f"pass1__{akey}__{sn}__arn_raw_margin"] = np.stack([e["arn_raw_m"] for e in evs], axis=0).astype(np.float32)
                    hits_cache[f"pass1__{akey}__{sn}__sa_hit"] = np.stack([e["sa_h"] for e in evs], axis=0).astype(np.uint8)
                    if sn != "full":
                        p1_cands.append({
                            "setting": sn,
                            "raw_tot_delta_vs_base": s_rec["arn_raw"]["total"]["delta_vs_base_item_boot"]["obs"],
                            "wm234_delta_vs_base": s_rec["nll_vs_base"]["wm234"]["seed_t_ci"]["mean"],
                            "wm234_delta_vs_full": s_rec["nll_vs_full"]["wm234"]["seed_t_ci"]["mean"],
                        })

                # Select two best non-full settings for THIS adapter (prefer strict wm234 reduction vs full)
                less_dmg = [c for c in p1_cands if c["wm234_delta_vs_full"] < 0.0]
                pool = less_dmg if len(less_dmg) >= 2 else p1_cands
                pool.sort(key=lambda c: (c["raw_tot_delta_vs_base"], -c["wm234_delta_vs_base"]), reverse=True)
                p2_settings = ["full", pool[0]["setting"], pool[1]["setting"]]
                print(f"[ITEM146_P123] {akey} pass2_selected={p2_settings}", flush=True)

                # Pass 2: rerun full + top-2 non-full for THIS adapter with seeds 101-105 + raw & chat
                p2_out = {}
                full_evs_p2 = None
                for sn in p2_settings:
                    lays, mods = setting_lookup[sn]
                    evs, s_rec = _run_surgery_setting(
                        wrappers, states_by_sd, akey, sn, lays, mods, 1.0,
                        (None if sn == "full" else full_evs_p2),
                        "pass2_s101_105_raw_chat", SEEDS_PASS2, True, f"pass2__{akey}__{sn}",
                    )
                    if sn == "full":
                        full_evs_p2 = evs
                    p2_out[sn] = s_rec
                    for fmt in ("arn_raw", "arn_chat"):
                        hits_cache[f"pass2__{akey}__{sn}__{fmt}_hit"] = np.stack([e[f"{fmt}_h"] for e in evs], axis=0).astype(np.uint8)
                        hits_cache[f"pass2__{akey}__{sn}__{fmt}_margin"] = np.stack([e[f"{fmt}_m"] for e in evs], axis=0).astype(np.float32)
                    hits_cache[f"pass2__{akey}__{sn}__sa_hit"] = np.stack([e["sa_h"] for e in evs], axis=0).astype(np.uint8)
                    if sn != "full":
                        pass2_candidates_overall.append({
                            "adapter": akey, "file_prefix": fprefix, "setting": sn,
                            "raw_tot_delta_vs_base": s_rec["arn_raw"]["total"]["delta_vs_base_item_boot"]["obs"],
                            "chat_tot_delta_vs_base": s_rec["arn_chat"]["total"]["delta_vs_base_item_boot"]["obs"],
                            "wm234_delta_vs_base": s_rec["nll_vs_base"]["wm234"]["seed_t_ci"]["mean"],
                            "wm234_delta_vs_full": s_rec["nll_vs_full"]["wm234"]["seed_t_ci"]["mean"],
                        })
                full_evals_p2_by_adapter[akey] = full_evs_p2
                adapters_out[akey] = {
                    "pass1_s101_103_raw": p1_out,
                    "pass2_selected_settings": p2_settings,
                    "pass2_s101_105_raw_chat": p2_out,
                    "elapsed_sec": round(time.time() - ta0, 1),
                }
        finally:
            s1.detach_lora_wrappers(wrappers)
            del wrappers, states_by_sd
            gc.collect()
            torch.cuda.empty_cache()

    # Part 3: Scale sweep (0.5, 1.0, 1.5) on the two best-looking non-full surgical settings overall (Pass 2 confirmed)
    less_dmg_all = [c for c in pass2_candidates_overall if c["wm234_delta_vs_full"] < 0.0]
    pool_all = less_dmg_all if len(less_dmg_all) >= 2 else pass2_candidates_overall
    pool_all.sort(key=lambda c: (c["raw_tot_delta_vs_base"], -c["wm234_delta_vs_base"]), reverse=True)
    top2 = pool_all[:2]
    print(f"[ITEM146_P123] top2_for_scale_sweep={[(c['adapter'], c['setting'], c['raw_tot_delta_vs_base'], c['wm234_delta_vs_base']) for c in top2]}", flush=True)

    top2_scales_out = []
    for cand in top2:
        akey, fprefix, sn = cand["adapter"], cand["file_prefix"], cand["setting"]
        lays, mods = setting_lookup[sn]
        states_by_sd = {sd: torch.load(adir / f"{fprefix}_s{sd}.pt", map_location="cpu", weights_only=True) for sd in SEEDS_PASS2}
        wrappers = s1.attach_lora_wrappers(model, rank=16)
        sc_rec = {
            "adapter": akey,
            "setting": sn,
            "pass_source": "pass2_s101_105_raw_chat",
            "selection_basis": cand,
            "scales": {
                "1.0": adapters_out[akey]["pass2_s101_105_raw_chat"][sn],
            },
        }
        try:
            for mult in (0.5, 1.5):
                mtag = f"s{mult:.1f}".replace(".", "p")
                evs, sr = _run_surgery_setting(
                    wrappers, states_by_sd, akey, sn, lays, mods, mult,
                    full_evals_p2_by_adapter[akey],
                    "pass2_s101_105_raw_chat", SEEDS_PASS2, True, f"top2__{akey}__{sn}__{mtag}",
                )
                sc_rec["scales"][str(mult)] = sr
                for fmt in ("arn_raw", "arn_chat"):
                    hits_cache[f"top2__{akey}__{sn}__{mtag}__{fmt}_hit"] = np.stack([e[f"{fmt}_h"] for e in evs], axis=0).astype(np.uint8)
                    hits_cache[f"top2__{akey}__{sn}__{mtag}__{fmt}_margin"] = np.stack([e[f"{fmt}_m"] for e in evs], axis=0).astype(np.float32)
                hits_cache[f"top2__{akey}__{sn}__{mtag}__sa_hit"] = np.stack([e["sa_h"] for e in evs], axis=0).astype(np.uint8)
        finally:
            s1.detach_lora_wrappers(wrappers)
            del wrappers, states_by_sd
            gc.collect()
            torch.cuda.empty_cache()
        top2_scales_out.append(sc_rec)

    args.hits_cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.hits_cache_npz, **hits_cache)

    tg_pass = sum(1 for v in tg_map.values() if v)
    tg_tot = len(tg_map)
    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": "Item 146 Parts 1-3 — Band Surgery & Module Split on Saved Frozen-Pass Adapters (T1 x4, T8 x4, T1 x16; Zero Training)",
        "adapter_order": [a for a, _ in ADAPTER_SPECS],
        "referee_trim_protocol": {
            "pass_mode": args.pass_mode,
            "pass1_definition": "pass1_s101_103_raw: seeds 101-103, ARN raw + StoryAnalogy + wm234 + fl_conc + brand_new only (all 14 settings per adapter).",
            "pass2_definition": "pass2_s101_105_raw_chat: seeds 101-105, ARN raw + ARN chat + StoryAnalogy + wm234 + fl_conc + brand_new (full + top-2 non-full per adapter, plus top-2 scale follow-up 0.5/1.0/1.5).",
            "note": "Every setting record explicitly states pass_source, seeds, and includes_arn_chat.",
        },
        "sign_convention_nll": "arm_minus_base_cv2_NLL_negative_is_better",
        "zero_arn_text_stored": True,
        "script_sha256": script_sha,
        "mandatory_cautions_part4": {
            "4a_joint_training_context": "The adapters were trained jointly, so switching a band off leaves the remaining bands outside their trained context. These results show where to aim selective training; they do not prove selective training will match them.",
            "4b_logit_lens_hypothesis_only": "The Item 139 logit-lens curve cannot show that L24-27 fail to decode a Gemma-shaped state: under the same lens plain_ce reads harm_first=L3 while being the best arm at L27. Treat it as a hypothesis; the prefix sweep and this surgery are the causal checks.",
            "4c_t1_x16_nll_correction": "Correction: T1 x16 wm234 delta is +0.308 (frozen) / +0.309 (trainable), not +0.44. Formal Logic conclusion delta is +0.457 (frozen) / +0.471 (trainable).",
        },
        "toggle_guards_passed": tg_pass,
        "toggle_guards_total": tg_tot,
        "base_reference": base_ref,
        "adapters": adapters_out,
        "top2_scale_sweep_0p5_1p0_1p5": top2_scales_out,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    _atomic_write_json(args.out_json, rep)
    print(f"[ITEM146_P123] ALL_DONE mode={args.pass_mode} tg={tg_pass}/{tg_tot} out={args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
