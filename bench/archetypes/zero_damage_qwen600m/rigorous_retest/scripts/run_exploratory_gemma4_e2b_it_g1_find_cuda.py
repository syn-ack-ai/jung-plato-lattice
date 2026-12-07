#!/usr/bin/env python3
"""Phase G1 (~08:20 PT): FIND — IS THE SAME FAULT IN GEMMA 4 E2B CHAT (forward-only).

Authority: AUTHOR'S NOTE (2026-12-07 ~08:20 PT) (paper agent), Section 3 / Phase G1.
Approved checkpoint: google/gemma-4-E2B-it@4adf15748de9e1a0097b6274cee9c15836c41c37
Compared against:    google/gemma-4-E2B@433813a669639fd7eaa83155828e9000ed357d53
-Base scores ref:    exploratory_2c_gemma4_e2b_guarded_mix_report.json (53050c00)

Parts:
  (a) Lineage gate (CPU safetensors, zero dual-GPU load): exact key/shape check,
      rel_l2 < 0.25 and global_cos > 0.95 (same thresholds as Item 2D), reported on
      both all 2,011 tensors and the 600 language_model tensors separately. Stops
      immediately with STOPPED_DIFFERENT_NETWORKS if gate fails. Also reports per-head
      Q relative change ranks across all 280 heads & cosine vs saved 53050c00 Q_only
      / CTRL_Q_only deltas.
  (b) Standard look-up, scope, helped, guard, and held-out slices (10,880 items / 40
      slices) in ALL THREE prompt forms beside -Base (53050c00):
        - primary: Gemma 4 chat template (enable_thinking=False), context + question
          in user turn, exact answer stem prefilled in assistant turn so the very next
          token is the target answer (exact 100% single-token boundary asserted).
        - raw:     raw prompt with single <bos>, identical to -Base (53050c00).
        - free:    Gemma 4 chat template (enable_thinking=False), NO assistant prefill,
          greedy decoding (max_new_tokens=16, eos=[1, 106]), score first number on
          digit slices (and first class-word match on word slices).
      Applies Section 3.1 floor rule (< 0.05 or > 0.95 -> flagged 'uninformative').
      Also records untouched chat bf16 WikiText-2 NLL as baseline for Phase G2.
  (c) Held versus said on three-value Python (s3a:py_nr, plus lk3_fresh:py_nr and
      s2a:py_nr companions) in both primary and raw forms: captures clean un-normed
      residual states after every layer L0..L34 on GPU, then STRICTLY UNLOADS GPU
      before fitting CPU linear probes (within-wording 4-fold stratified CV + 3-seed
      shuffled floor, same-wording s3a->lk3 transfer, cross-wording prose->py floor,
      10-digit logit-lens, and stale/first-value probe).
  (d) Where -Base choosing heads (L24H3, L29H1) and damper (L29H0) look in chat on
      code and prose, PLUS full 280-head screen (either_val, newest, first, mid, other)
      on s2a:py_nr, s3a:py_nr, s2a:pr_nr, s3a:pr_nr (primary & raw) + exact single-head
      zero-out d_acc/d_margin on the top 6 full-screen heads (s3a:py_nr primary).

Readings (primary form, s3a:python_assign_not_recent):
  - FAULT_ABSENT:  said >= 0.90
  - FAULT_PRESENT: said < 0.80 AND (held - said) >= 0.15
  - UNCLEAR:       otherwise.
Referee prediction: FAULT_PRESENT in raw form; primary higher than raw and < 0.90;
at least one of L24H3 and L29H1 in chat's top 5 choosing heads.

Exploratory. Zero paper/ edits. Zero raw prompt/reply text stored in JSON.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_cue_or_rule_cuda as cor_mod  # noqa: E402
import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402
import run_exploratory_selective_repair_part1_cuda as p1_mod  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REV_E2B_BASE = "433813a669639fd7eaa83155828e9000ed357d53"
REV_E2B_IT = "4adf15748de9e1a0097b6274cee9c15836c41c37"
BOS_ID = 2
EOS_IDS: tuple[int, int] = (1, 106)
PAD_ID = 0

LINEAGE_REL_L2_MAX = 0.25
LINEAGE_COS_MIN = 0.95

FLOOR_LO = 0.05
FLOOR_HI = 0.95

SEED_G1_PROBE = 20261327  # fresh disjoint seed (prior max: 20261326)

BASE_CHOOSERS: tuple[tuple[int, int], ...] = ((24, 3), (29, 1))
BASE_DAMPER: tuple[int, int] = (29, 0)
BASE_REPAIR_3: tuple[tuple[int, int], ...] = ((24, 3), (29, 1), (29, 0))
BASE_CTRL_3: tuple[tuple[int, int], ...] = ((24, 0), (29, 5), (29, 6))
FULL_ATTN_LAYERS: tuple[int, ...] = (4, 9, 14, 19, 24, 29, 34)

HELP_5_FAMS: tuple[str, ...] = (
    "lookup_2assign",
    "lookup_3assign",
    "dict_lookup",
    "instruction_override",
    "latest_status",
)
GUARD_3_FAMS: tuple[str, ...] = (
    "var_shadowing",
    "compute_inc",
    "pronoun_reference",
)
OTHER_4_FAMS: tuple[str, ...] = (
    "entity_in_box",
    "func_arg_binding",
    "list_indexing",
    "alias_chain",
)
WORD_FAMS: frozenset[str] = frozenset({"entity_in_box", "latest_status", "pronoun_reference"})

# Canonical Section 3.1 prompt format specification (shared with Phase G2!)
PRIMARY_USER_PREFIX = (
    "Complete the final prompt below with only the single missing value.\n\n"
)
STEM_SPACE = "Answer: "
STEM_NOSPACE = "Answer:"

FORMAT_SPECS: dict[str, dict[str, Any]] = {
    "primary": {
        "name": "gemma4_chat_template_prefill_nothink_v1",
        "enable_thinking": False,
        "add_generation_prompt": True,
        "user_rule": "PRIMARY_USER_PREFIX + raw_prompt.rstrip()",
        "user_prefix": PRIMARY_USER_PREFIX,
        "assistant_prefill_rule": (
            "'Answer: ' if raw_prompt.endswith(' ') else 'Answer:' "
            "(preserves exact Gemma 4 single-token boundary without Jinja trailing-space strip)"
        ),
        "add_special_tokens_on_encode": False,
        "readout": "fp32 next-token argmax after Gemma final_logit_softcapping=30.0",
    },
    "raw": {
        "name": "raw_single_bos_v1",
        "rule": "single <bos> (id=2) + tokenizer.encode(raw_prompt, add_special_tokens=False)",
        "readout": "fp32 next-token argmax after Gemma final_logit_softcapping=30.0",
    },
    "free": {
        "name": "gemma4_chat_template_free_nothink_16tok_v1",
        "enable_thinking": False,
        "add_generation_prompt": True,
        "user_rule": "PRIMARY_USER_PREFIX + raw_prompt.rstrip()",
        "user_prefix": PRIMARY_USER_PREFIX,
        "assistant_prefill": None,
        "decoding": "greedy (do_sample=False), max_new_tokens=16, eos_token_id=[1, 106]",
        "scoring_digit": "first integer match r'-?\\d+' == str(ans_val)",
        "scoring_word": "first case-insensitive whole-word match among classes_str == ans_str.strip().lower()",
    },
}

V4_DIR = SCRIPT_DIR.parent / "v4_reasoning_unlock"
BASE_53050_JSON = V4_DIR / "exploratory_2c_gemma4_e2b_guarded_mix_report.json"
OUT_JSON = V4_DIR / "exploratory_gemma4_e2b_it_g1_find_report.json"

DOWNLOAD_MANIFEST_REFS: dict[str, dict[str, Any]] = {
    "google/gemma-4-E2B-it": {
        "revision": REV_E2B_IT,
        "model_safetensors_sha256": "2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550",
        "chat_template_sha256": "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5",
        "config_sha256": "1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330",
    },
    "openai/openai_humaneval": {
        "revision": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
        "n_rows": 164,
        "file_sha256": "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6",
    },
    "google-research-datasets/mbpp": {
        "revision": "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
        "config": "full",
        "split": "test",
        "n_rows": 500,
        "file_sha256": "566fd53060ffba5766dace1d1e2f4c38906781526de222b0dfbdbc325b696c77",
    },
    "cruxeval-org/cruxeval": {
        "revision": "b96af0450242eb4da433032b90998f25588a5d0f",
        "n_rows": 800,
        "file_sha256": "8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96",
    },
}

FP32_NOTE = (
    "Single-token accuracy uses the fp32 read-out with Gemma final_logit_softcapping=30.0 "
    "(on 0.6B, fp32 matches fp64 on 400 of 400 items; bf16 matches on 379, bs=32)."
)
SELF_REPAIR_NOTE = (
    "Single-head zeroing effects are lower bounds on direct contribution whenever "
    "downstream layers partially self-repair."
)
OPEN_BOOK_NOTE = (
    "OPEN-BOOK SCORES ONLY: exploratory Gemma-4-E2B-it run, stays out of paper/. "
    "Never report open-book look-up scores as coding results."
)
REFEREE_PRED = (
    "FAULT_PRESENT in raw form. In the primary form the score is higher than raw and "
    "still under 0.90. At least one of L24H3 and L29H1 is among chat's top five choosing heads."
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def format_spec_hashes() -> dict[str, str]:
    return {
        k: hashlib.sha256(json.dumps(v, sort_keys=True).encode("utf-8")).hexdigest()
        for k, v in FORMAT_SPECS.items()
    }


def render_free_text(gtok: Any, raw_prompt: str) -> str:
    user_text = PRIMARY_USER_PREFIX + raw_prompt.rstrip()
    return str(
        gtok.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )


def render_primary_text(gtok: Any, raw_prompt: str) -> str:
    stem = STEM_SPACE if raw_prompt.endswith(" ") else STEM_NOSPACE
    return render_free_text(gtok, raw_prompt) + stem


def encode_primary(gtok: Any, raw_prompt: str) -> list[int]:
    txt = render_primary_text(gtok, raw_prompt)
    ids = [int(x) for x in gtok.encode(txt, add_special_tokens=False)]
    assert ids[0] == BOS_ID and (len(ids) < 2 or ids[1] != BOS_ID), f"Bad BOS in primary: {ids[:3]}"
    return ids


def encode_free(gtok: Any, raw_prompt: str) -> list[int]:
    txt = render_free_text(gtok, raw_prompt)
    ids = [int(x) for x in gtok.encode(txt, add_special_tokens=False)]
    assert ids[0] == BOS_ID and (len(ids) < 2 or ids[1] != BOS_ID), f"Bad BOS in free: {ids[:3]}"
    return ids


def encode_raw(gtok: Any, raw_prompt: str) -> list[int]:
    # gemma-4-E2B-it tokenizer sets add_bos_token=False (BOS is inside chat_template.jinja),
    # whereas -Base sets add_bos_token=True. Explicitly prepend single BOS=2 so raw IDs are
    # bit-identical to -Base (53050c00).
    ids = [int(x) for x in gtok.encode(raw_prompt, add_special_tokens=False)]
    if not ids or ids[0] != BOS_ID:
        ids = [BOS_ID] + ids
    assert ids[0] == BOS_ID and (len(ids) < 2 or ids[1] != BOS_ID)
    return ids


def locate_char_span_token(
    gtok: Any, full_text: str, char_s: int, char_e: int, expected_tid: int, prepend_bos: bool
) -> int:
    """Map exact [char_s, char_e) in full_text to exact token index in encoded sequence."""
    enc = gtok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    shift = 0
    if prepend_bos:
        if not ids or int(ids[0]) != BOS_ID:
            shift = 1
    for i, (s, e) in enumerate(offs):
        if s <= char_s < e or (s == char_s and e == char_e):
            if int(ids[i]) == expected_tid:
                return i + shift
    # Fallback: scan overlapping tokens matching expected_tid
    for i, (s, e) in enumerate(offs):
        if e > char_s and s < char_e and int(ids[i]) == expected_tid:
            return i + shift
    raise ValueError(
        f"Could not map span [{char_s},{char_e}) -> tid={expected_tid}; "
        f"near={[(i, offs[i], ids[i]) for i in range(len(ids)) if offs[i][1] >= char_s - 2 and offs[i][0] <= char_e + 2]}"
    )


def score_free_digit(reply: str, ans_str: str, comp_str: str, mid_str: str | None = None) -> str:
    m = re.search(r"-?\d+", reply)
    if m is None:
        return "no_number"
    val = m.group(0)
    if val == ans_str.strip():
        return "ans"
    if val == comp_str.strip():
        return "comp"
    if mid_str is not None and val == mid_str.strip():
        return "mid"
    return "other_num"


def score_free_word(
    reply: str, ans_str: str, comp_str: str, classes_str: list[str]
) -> str:
    norm_cls = sorted({c.strip().lower() for c in classes_str if c.strip()}, key=len, reverse=True)
    pat = r"\b(?:" + "|".join(re.escape(c) for c in norm_cls) + r")\b"
    m = re.search(pat, reply.lower())
    if m is None:
        return "no_match"
    got = m.group(0)
    if got == ans_str.strip().lower():
        return "ans"
    if got == comp_str.strip().lower():
        return "comp"
    return "other_cls"


def is_floor_uninformative(acc: float) -> bool:
    return (acc < FLOOR_LO - 1e-12) or (acc > FLOOR_HI + 1e-12)


def decide_g1_verdict(said: float, held: float) -> dict[str, Any]:
    """Registered Phase G1 reading rule (primary form, 3-val Python)."""
    gap = held - said
    if said + 1e-12 >= 0.90:
        label = "FAULT_ABSENT"
    elif (said < 0.80 - 1e-12) and (gap + 1e-12 >= 0.15):
        label = "FAULT_PRESENT"
    else:
        label = "UNCLEAR"
    return {
        "label": label,
        "said": round(float(said), 5),
        "held": round(float(held), 5),
        "gap": round(float(gap), 5),
        "clause_said_lt_080": bool(said < 0.80 - 1e-12),
        "clause_said_ge_090": bool(said + 1e-12 >= 0.90),
        "clause_gap_ge_015": bool(gap + 1e-12 >= 0.15),
    }


def run_lineage_gate_cpu(
    snap_base: Path, snap_it: Path, delta_dir: Path
) -> dict[str, Any]:
    """G1(a): CPU-only safetensors comparison of gemma-4-E2B-it vs gemma-4-E2B."""
    import torch
    from safetensors import safe_open

    t0 = time.time()
    sb = snap_base / "model.safetensors"
    si = snap_it / "model.safetensors"
    assert sb.exists() and si.exists()

    with safe_open(str(sb), framework="pt", device="cpu") as fb, safe_open(str(si), framework="pt", device="cpu") as fi:
        kb = set(fb.keys())
        ki = set(fi.keys())
        only_b = sorted(kb - ki)
        only_i = sorted(ki - kb)
        if only_b or only_i:
            return {
                "same_network": False,
                "reason": "key_mismatch",
                "only_base": only_b[:20],
                "only_it": only_i[:20],
            }
        keys = sorted(kb)
        all_d2 = all_b2 = all_i2 = all_dot = 0.0
        lm_d2 = lm_b2 = lm_i2 = lm_dot = 0.0
        n_all_params = n_lm_params = 0
        per_prefix: dict[str, list[float]] = {}
        head_q_changes: list[dict[str, Any]] = []
        q_diffs_for_cos: dict[str, np.ndarray] = {}
        shape_mismatch: list[str] = []

        for k in keys:
            sb_sl = fb.get_slice(k)
            si_sl = fi.get_slice(k)
            sh_b = tuple(sb_sl.get_shape())
            sh_i = tuple(si_sl.get_shape())
            if sh_b != sh_i:
                shape_mismatch.append(f"{k}: {sh_b} vs {sh_i}")
                continue
            np_k = 1
            for _x in sh_b:
                np_k *= int(_x)
            if np_k > 16_000_000 and len(sh_b) >= 2:
                # Stream dim-0 chunks to keep exact float64 sums under ~200 MB peak RAM
                b2 = i2 = d2 = dt = 0.0
                row_step = max(1, 8_000_000 // max(1, np_k // sh_b[0]))
                for r0 in range(0, sh_b[0], row_step):
                    r1 = min(sh_b[0], r0 + row_step)
                    cb = sb_sl[r0:r1].to(torch.float64)
                    ci = si_sl[r0:r1].to(torch.float64)
                    cd = ci - cb
                    b2 += float((cb * cb).sum().item())
                    i2 += float((ci * ci).sum().item())
                    d2 += float((cd * cd).sum().item())
                    dt += float((cb * ci).sum().item())
                    del cb, ci, cd
                tb = ti = vb = vi = dv = None
            else:
                tb = fb.get_tensor(k)
                ti = fi.get_tensor(k)
                vb = tb.to(torch.float64)
                vi = ti.to(torch.float64)
                dv = vi - vb
                b2 = float((vb * vb).sum().item())
                i2 = float((vi * vi).sum().item())
                d2 = float((dv * dv).sum().item())
                dt = float((vb * vi).sum().item())

            all_b2 += b2; all_i2 += i2; all_d2 += d2; all_dot += dt
            n_all_params += np_k
            pf = ".".join(k.split(".")[:2])
            acc_p = per_prefix.setdefault(pf, [0.0, 0.0, 0.0, 0.0, 0.0])
            acc_p[0] += b2; acc_p[1] += i2; acc_p[2] += d2; acc_p[3] += dt; acc_p[4] += np_k

            if k.startswith("model.language_model."):
                lm_b2 += b2; lm_i2 += i2; lm_d2 += d2; lm_dot += dt
                n_lm_params += np_k
                m = re.match(r"^model\.language_model\.layers\.(\d+)\.self_attn\.q_proj\.weight$", k)
                if m:
                    li = int(m.group(1))
                    hd = tb.shape[0] // 8
                    assert tb.shape[0] == 8 * hd
                    for h in range(8):
                        r0, r1 = h * hd, (h + 1) * hd
                        hb = vb[r0:r1, :]
                        hdv = dv[r0:r1, :]
                        rel = math.sqrt(float((hdv * hdv).sum().item())) / max(1e-12, math.sqrt(float((hb * hb).sum().item())))
                        head_q_changes.append(
                            {
                                "head": f"L{li}H{h}",
                                "layer": li,
                                "h": h,
                                "is_full_attn": li in FULL_ATTN_LAYERS,
                                "head_dim": hd,
                                "rel_l2": round(rel, 6),
                                "diff_l2": round(math.sqrt(float((hdv * hdv).sum().item())), 5),
                            }
                        )
                        if (li, h) in set(BASE_REPAIR_3) | set(BASE_CTRL_3):
                            q_diffs_for_cos[f"{li}:{h}"] = hdv.numpy().reshape(-1)
            del tb, ti, vb, vi, dv

    if shape_mismatch:
        return {"same_network": False, "reason": "shape_mismatch", "details": shape_mismatch[:20]}

    def _ratio(b2: float, i2: float, d2: float, dt: float) -> dict[str, float]:
        rl2 = math.sqrt(d2) / max(1e-12, math.sqrt(b2))
        cos = dt / max(1e-12, math.sqrt(b2) * math.sqrt(i2))
        return {"rel_l2": round(rl2, 6), "cos": round(cos, 6)}

    all_m = _ratio(all_b2, all_i2, all_d2, all_dot)
    lm_m = _ratio(lm_b2, lm_i2, lm_d2, lm_dot)
    same_all = (all_m["rel_l2"] < LINEAGE_REL_L2_MAX) and (all_m["cos"] > LINEAGE_COS_MIN)
    same_lm = (lm_m["rel_l2"] < LINEAGE_REL_L2_MAX) and (lm_m["cos"] > LINEAGE_COS_MIN)

    # Rank all 280 heads by Q rel_l2 (1 = largest)
    head_q_changes.sort(key=lambda r: r["rel_l2"], reverse=True)
    for rk, row in enumerate(head_q_changes, 1):
        row["rank_of_280"] = rk
        row["pct_rank"] = round(100.0 * rk / len(head_q_changes), 2)
    by_h = {r["head"]: r for r in head_q_changes}

    # Cosine vs saved 53050c00 Q_only and CTRL_Q_only deltas (exact float64)
    delta_cos: dict[str, Any] = {}
    for arm_tag, hlist in (("Q_only", BASE_REPAIR_3), ("CTRL_Q_only", BASE_CTRL_3)):
        per_seed = {}
        it_vec = np.concatenate([q_diffs_for_cos[f"{l}:{h}"] for l, h in sorted(hlist)])
        it_n = float(np.linalg.norm(it_vec))
        for sd in (101, 102, 103):
            dp = delta_dir / f"delta_{arm_tag}_s{sd}.pt"
            if not dp.exists():
                continue
            pl = torch.load(dp, map_location="cpu", weights_only=True)
            dv_vec = np.concatenate([pl["dq"][f"{l}:{h}"].to(torch.float64).numpy().reshape(-1) for l, h in sorted(hlist)])
            cs = float(np.dot(it_vec, dv_vec) / max(1e-12, it_n * float(np.linalg.norm(dv_vec))))
            per_seed[f"s{sd}"] = round(cs, 6)
        delta_cos[arm_tag] = {
            "per_seed": per_seed,
            "mean": round(float(np.mean(list(per_seed.values()))), 6) if per_seed else None,
        }

    return {
        "same_network": bool(same_all and same_lm),
        "thresholds": {"rel_l2_lt": LINEAGE_REL_L2_MAX, "cos_gt": LINEAGE_COS_MIN},
        "n_keys_base": len(kb),
        "n_keys_it": len(ki),
        "n_all_params": n_all_params,
        "n_language_model_params": n_lm_params,
        "all_2011_tensors": all_m,
        "language_model_600_tensors": lm_m,
        "by_prefix": {
            pf: {**_ratio(v[0], v[1], v[2], v[3]), "n_params": int(v[4])}
            for pf, v in sorted(per_prefix.items())
        },
        "spotlight_q_ranks": {
            f"L{l}H{h}": by_h[f"L{l}H{h}"] for l, h in (BASE_REPAIR_3 + BASE_CTRL_3)
        },
        "top10_q_changed_heads": head_q_changes[:10],
        "cosine_it_minus_base_vs_53050c00_deltas": delta_cos,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def batch_greedy_generate_gemma(
    model: Any,
    gtok: Any,
    id_lists: list[list[int]],
    max_new_tokens: int = 16,
    batch_size: int = 64,
    device: Any = None,
) -> list[str]:
    """Left-padded length-bucketed greedy decoding (eos=[1, 106], do_sample=False)."""
    import torch

    n = len(id_lists)
    order = sorted(range(n), key=lambda i: len(id_lists[i]))
    replies = [""] * n
    eos_list = list(EOS_IDS)
    eos_set = set(EOS_IDS)

    with torch.inference_mode():
        for b0 in range(0, n, batch_size):
            bidxs = order[b0 : b0 + batch_size]
            mb = len(bidxs)
            ml = max(len(id_lists[i]) for i in bidxs)
            inp = torch.full((mb, ml), PAD_ID, dtype=torch.long, device=device)
            att = torch.zeros((mb, ml), dtype=torch.long, device=device)
            for j, ii in enumerate(bidxs):
                seq = id_lists[ii]
                L = len(seq)
                inp[j, ml - L :] = torch.tensor(seq, dtype=torch.long, device=device)
                att[j, ml - L :] = 1
            out = model.generate(
                input_ids=inp,
                attention_mask=att,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                eos_token_id=eos_list,
                pad_token_id=PAD_ID,
                use_cache=True,
            )
            gen = out[:, ml:].cpu().tolist()
            for j, ii in enumerate(bidxs):
                toks = []
                for t in gen[j]:
                    if int(t) in eos_set:
                        break
                    toks.append(int(t))
                replies[ii] = gtok.decode(toks, skip_special_tokens=True)
            del inp, att, out
    return replies


def capture_layer_residuals_gemma(
    lm: Any,
    layers: Any,
    id_lists: list[list[int]],
    device: Any,
    batch_size: int = 32,
) -> np.ndarray:
    """Capture clean un-normed residual at answer_pos after each layer L0..L34 -> [35, N, D] fp32."""
    import torch

    n_layers = len(layers)
    n = len(id_lists)
    d = int(lm.config.hidden_size)
    buf = np.empty((n_layers, n, d), dtype=np.float32)

    cur_last: Any = None
    cur_s = 0
    cur_e = 0
    hooks = []
    for li in range(n_layers):
        def _mk(layer_i: int):
            def _hk(_m: Any, _inp: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                bi = torch.arange(h.shape[0], device=h.device)
                buf[layer_i, cur_s:cur_e, :] = h[bi, cur_last, :].float().cpu().numpy()
            return _hk
        hooks.append(layers[li].register_forward_hook(_mk(li)))

    try:
        with torch.inference_mode():
            for b0 in range(0, n, batch_size):
                b1 = min(n, b0 + batch_size)
                cur_s, cur_e = b0, b1
                sub = id_lists[b0:b1]
                inp, att = gp_mod.make_padded_batch(sub, PAD_ID, device)
                cur_last = torch.tensor([len(s) - 1 for s in sub], dtype=torch.long, device=device)
                lm(input_ids=inp, attention_mask=att, use_cache=False)
                del inp, att
    finally:
        for hk in hooks:
            hk.remove()
    return buf


def run_full_280head_screen(
    model: Any,
    lm: Any,
    id_lists: list[list[int]],
    pos_new: list[int],
    pos_fst: list[int],
    pos_mid: list[int] | None,
    device: Any,
    batch_size: int = 8,
) -> dict[str, np.ndarray]:
    """Eager attention at answer_pos across ALL 35 x 8 = 280 heads."""
    import torch

    n_layers = len(lm.layers)
    n_heads = 8
    n = len(id_lists)
    s_new = np.zeros((n_layers, n_heads), dtype=np.float64)
    s_fst = np.zeros((n_layers, n_heads), dtype=np.float64)
    s_mid = np.zeros((n_layers, n_heads), dtype=np.float64)
    row_sum_err = 0.0

    prev = gp_mod.set_gemma_attn_impl(model, "eager")
    try:
        with torch.inference_mode():
            for b0 in range(0, n, batch_size):
                b1 = min(n, b0 + batch_size)
                sub = id_lists[b0:b1]
                mb = len(sub)
                inp, att = gp_mod.make_padded_batch(sub, PAD_ID, device)
                last = torch.tensor([len(s) - 1 for s in sub], dtype=torch.long, device=device)
                bi = torch.arange(mb, device=device)
                pn = torch.tensor(pos_new[b0:b1], dtype=torch.long, device=device)
                pf = torch.tensor(pos_fst[b0:b1], dtype=torch.long, device=device)
                pm = torch.tensor(pos_mid[b0:b1], dtype=torch.long, device=device) if pos_mid is not None else None
                out = lm(input_ids=inp, attention_mask=att, output_attentions=True, use_cache=False)
                for li in range(n_layers):
                    aw = out.attentions[li][bi, :, last, :].float()  # [B, 8, T]
                    if b0 == 0 and li in (0, 24, 29, 34):
                        row_sum_err = max(row_sum_err, float((aw.sum(dim=-1) - 1.0).abs().max().item()))
                    s_new[li] += aw[bi, :, pn].sum(dim=0).cpu().numpy()
                    s_fst[li] += aw[bi, :, pf].sum(dim=0).cpu().numpy()
                    if pm is not None:
                        s_mid[li] += aw[bi, :, pm].sum(dim=0).cpu().numpy()
                del inp, att, out
    finally:
        gp_mod.set_gemma_attn_impl(model, prev[2] or "sdpa")

    assert row_sum_err < 2e-2, f"Eager attention row sum err too high: {row_sum_err}"
    s_new /= n
    s_fst /= n
    s_mid /= n
    s_either = s_new + s_fst + (s_mid if pos_mid is not None else 0.0)
    s_other = np.clip(1.0 - s_either, 0.0, 1.0)
    return {
        "newest": s_new,
        "first": s_fst,
        "mid": s_mid,
        "either": s_either,
        "other": s_other,
        "row_sum_max_err": np.array([row_sum_err]),
    }


def eval_single_head_zeroout_s3a(
    lm: Any,
    layers: Any,
    W_lm: Any,
    softcap: float | None,
    id_lists: list[list[int]],
    ans_tids: np.ndarray,
    comp_tids: np.ndarray,
    heads: list[tuple[int, int]],
    device: Any,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Exact single-head o_proj zero-out (all positions) on s3a:py_nr."""
    import torch

    d_tids_u = sorted(set(int(x) for x in ans_tids) | set(int(x) for x in comp_tids))
    t2i = {t: i for i, t in enumerate(d_tids_u)}
    ai = np.array([t2i[int(t)] for t in ans_tids])
    ci = np.array([t2i[int(t)] for t in comp_tids])
    n = len(id_lists)
    ar = np.arange(n)

    def _score(zero_h: tuple[int, int] | None) -> dict[str, float]:
        hk = None
        if zero_h is not None:
            li, hh = zero_h
            hd = int(layers[li].self_attn.head_dim)
            def _pre(_m: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
                z = args[0].clone()
                z[:, :, hh * hd : (hh + 1) * hd] = 0
                return (z,) + args[1:]
            hk = layers[li].self_attn.o_proj.register_forward_pre_hook(_pre)
        try:
            t1, clg = gp_mod.eval_fp32_readout_batched(lm, W_lm, softcap, id_lists, PAD_ID, d_tids_u, batch_size=batch_size)
        finally:
            if hk is not None:
                hk.remove()
        sn = float((t1 == ans_tids).mean())
        sf = float((t1 == comp_tids).mean())
        so = float(((t1 != ans_tids) & (t1 != comp_tids)).mean())
        mg = float((clg[ar, ai] - clg[ar, ci]).mean())
        la = float(clg[ar, ai].mean())
        lc = float(clg[ar, ci].mean())
        return {"said_newest": sn, "said_first": sf, "said_other": so, "margin": mg, "lg_ans": la, "lg_first": lc}

    base = _score(None)
    out: dict[str, Any] = {"base": {k: round(v, 5) for k, v in base.items()}, "per_head": {}}
    for li, hh in heads:
        r = _score((li, hh))
        d_sn = r["said_newest"] - base["said_newest"]
        d_sf = r["said_first"] - base["said_first"]
        d_mg = r["margin"] - base["margin"]
        d_la = r["lg_ans"] - base["lg_ans"]
        d_lf = r["lg_first"] - base["lg_first"]
        out["per_head"][f"L{li}H{hh}"] = {
            **{k: round(v, 5) for k, v in r.items()},
            "d_said_newest": round(d_sn, 5),
            "d_said_first": round(d_sf, 5),
            "d_margin": round(d_mg, 5),
            "d_lg_ans": round(d_la, 5),
            "d_lg_first": round(d_lf, 5),
            "role_hint": "damper_like" if (d_la > 0.05 and d_sn >= 0) else ("chooser_like" if d_mg < -0.10 or d_la < -0.10 else "mild_or_mixed"),
        }
    return out


def fit_cpu_probes_10d(
    H_py: np.ndarray,
    y_py_new: np.ndarray,
    y_py_fst: np.ndarray,
    H_pr: np.ndarray,
    y_pr_new: np.ndarray,
    H_lk: np.ndarray | None,
    y_lk_new: np.ndarray | None,
    norm_w: np.ndarray,
    norm_eps: float,
    norm_add_one: bool,
    W_d10: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    """Run CPU-only 10-class linear probes (within 4-fold CV + shuf, s3a->lk3, prose->py, logit-lens)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    n_layers = H_py.shape[0]
    rng = np.random.default_rng(seed)
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    folds = list(skf.split(H_py[0], y_py_new))
    scale_w = (1.0 + norm_w) if norm_add_one else norm_w

    within_new = []
    within_shuf = []
    within_fst = []
    transfer_lk = []
    cross_pr_to_py = []
    lens_new = []
    lens_fst = []

    for li in range(n_layers):
        X = H_py[li]
        # 10-digit logit lens (RMSNorm -> W_d10)
        inv_r = 1.0 / np.sqrt(np.mean(X * X, axis=-1, keepdims=True) + norm_eps)
        lg10 = (X * inv_r * scale_w[None, :]) @ W_d10.T
        p_lens = np.argmax(lg10, axis=-1)
        lens_new.append(round(float((p_lens == y_py_new).mean()), 5))
        lens_fst.append(round(float((p_lens == y_py_fst).mean()), 5))

        # Within-wording 4-fold CV (newest)
        preds = np.empty_like(y_py_new)
        for tr, va in folds:
            sc = StandardScaler()
            Xtr = sc.fit_transform(X[tr])
            Xva = sc.transform(X[va])
            clf = LogisticRegression(C=0.5, max_iter=400, random_state=seed)
            clf.fit(Xtr, y_py_new[tr])
            preds[va] = clf.predict(Xva)
        within_new.append(round(float((preds == y_py_new).mean()), 5))

        # Within-wording 4-fold CV (first/stale)
        skf_f = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + 1)
        pf = np.empty_like(y_py_fst)
        for tr, va in skf_f.split(X, y_py_fst):
            sc = StandardScaler()
            Xtr = sc.fit_transform(X[tr])
            Xva = sc.transform(X[va])
            clf = LogisticRegression(C=0.5, max_iter=400, random_state=seed + 1)
            clf.fit(Xtr, y_py_fst[tr])
            pf[va] = clf.predict(Xva)
        within_fst.append(round(float((pf == y_py_fst).mean()), 5))

        # Same-wording transfer s3a -> lk3
        if H_lk is not None and y_lk_new is not None:
            sc = StandardScaler()
            Xtr = sc.fit_transform(X)
            Xte = sc.transform(H_lk[li])
            clf = LogisticRegression(C=0.5, max_iter=400, random_state=seed + 2)
            clf.fit(Xtr, y_py_new)
            transfer_lk.append(round(float((clf.predict(Xte) == y_lk_new).mean()), 5))

        # Cross-wording floor: fit on prose, test on Python
        sc_c = StandardScaler()
        Xpr = sc_c.fit_transform(H_pr[li])
        Xpy = sc_c.transform(X)
        clf_c = LogisticRegression(C=0.5, max_iter=400, random_state=seed + 3)
        clf_c.fit(Xpr, y_pr_new)
        cross_pr_to_py.append(round(float((clf_c.predict(Xpy) == y_py_new).mean()), 5))

        # Shuffled floor on peak candidate layers (every full_attn + every 5th layer, plus peak after loop)
        within_shuf.append(None)

    def _peak(arr: list[float]) -> dict[str, Any]:
        bi = int(np.argmax(arr))
        return {"layer": bi, "is_full_attn": bi in FULL_ATTN_LAYERS, "rel_depth": round(bi / (n_layers - 1), 4), "acc": arr[bi]}

    pk_w = _peak(within_new)
    # 3-seed shuffled-label control at within_new peak layer
    shuf_accs = []
    Xp = H_py[pk_w["layer"]]
    for ss in range(3):
        ys = rng.permutation(y_py_new)
        ps = np.empty_like(ys)
        for tr, va in folds:
            sc = StandardScaler()
            clf = LogisticRegression(C=0.5, max_iter=400, random_state=seed + 100 + ss)
            clf.fit(sc.fit_transform(Xp[tr]), ys[tr])
            ps[va] = clf.predict(sc.transform(Xp[va]))
        shuf_accs.append(round(float((ps == ys).mean()), 5))

    return {
        "peak_within_4fold_new": pk_w,
        "within_peak_shuffled_3seed": {"per_seed": shuf_accs, "mean": round(float(np.mean(shuf_accs)), 5)},
        "peak_within_4fold_first": _peak(within_fst),
        "peak_same_wording_transfer_lk": _peak(transfer_lk) if transfer_lk else None,
        "peak_cross_prose_to_py": _peak(cross_pr_to_py),
        "peak_logit_lens_10d_new": _peak(lens_new),
        "peak_logit_lens_10d_first": _peak(lens_fst),
        "by_layer_within_4fold_new": within_new,
        "by_layer_within_4fold_first": within_fst,
        "by_layer_transfer_lk": transfer_lk if transfer_lk else None,
        "by_layer_cross_prose_to_py": cross_pr_to_py,
        "by_layer_logit_lens_10d_new": lens_new,
        "by_layer_logit_lens_10d_first": lens_fst,
    }


def mode_self_test() -> None:
    # Verdict boundaries
    assert decide_g1_verdict(0.90, 0.99)["label"] == "FAULT_ABSENT"
    assert decide_g1_verdict(0.95, 0.95)["label"] == "FAULT_ABSENT"
    assert decide_g1_verdict(0.79, 0.94)["label"] == "FAULT_PRESENT"
    assert decide_g1_verdict(0.79, 0.939)["label"] == "UNCLEAR"
    assert decide_g1_verdict(0.80, 0.99)["label"] == "UNCLEAR"
    assert decide_g1_verdict(0.85, 0.99)["label"] == "UNCLEAR"
    assert decide_g1_verdict(0.08, 0.85)["label"] == "FAULT_PRESENT"

    # Floor rule boundaries
    assert is_floor_uninformative(0.049) is True
    assert is_floor_uninformative(0.050) is False
    assert is_floor_uninformative(0.950) is False
    assert is_floor_uninformative(0.951) is True

    # Free scorers
    assert score_free_digit("The answer is 7.", "7", "3") == "ans"
    assert score_free_digit("3 (updated to 7)", "7", "3") == "comp"
    assert score_free_digit("5", "7", "3", "5") == "mid"
    assert score_free_digit("none here", "7", "3") == "no_number"
    assert score_free_digit("9", "7", "3") == "other_num"
    assert score_free_word("It was Alice!", " Alice", " Bob", [" Alice", " Bob", " Carol"]) == "ans"
    assert score_free_word("Bob helped Alice", " Alice", " Bob", [" Alice", " Bob", " Carol"]) == "comp"
    assert score_free_word("unknown", " Alice", " Bob", [" Alice", " Bob"]) == "no_match"

    # Format hashes deterministic
    fh = format_spec_hashes()
    assert len(fh) == 3 and all(len(v) == 64 for v in fh.values())

    # Offline tokenizer single-token boundary check if snapshot exists
    snap_it = (
        Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    )
    if snap_it.exists():
        from transformers import AutoTokenizer
        gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
        for p, a in [
            ("x = 2\ny = 3\nx = 7\nassert x == ", "7"),
            ("Alice set x to 2. Now the value of x is ", "2"),
            ("Question: Who helped? Answer:", " Alice"),
        ]:
            pt = render_primary_text(gtok, p)
            ids_p = encode_primary(gtok, p)
            atid = gtok.encode(a, add_special_tokens=False)
            assert len(atid) == 1, (a, atid)
            ids_full = gtok.encode(pt + a, add_special_tokens=False)
            assert ids_full == ids_p + atid, (p, a, ids_p[-3:], ids_full[-4:], atid)

    print("SELF_TEST_PASS")


def mode_run(args: argparse.Namespace) -> None:
    t_all = time.time()
    import torch
    from transformers import AutoTokenizer

    home = Path.home()
    snap_base = home / ".cache/huggingface/hub/models--google--gemma-4-E2B/snapshots" / REV_E2B_BASE
    snap_it = home / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    delta_dir = home / "systemone/saved_livesync_ckpts/gemma4_e2b_guarded_mix"
    data_dir = home / "systemone/saved_livesync_ckpts/dreamer_data_backup/data"
    assert snap_base.exists() and snap_it.exists()

    # ---- PART (a): CPU LINEAGE GATE (ZERO GPU LOAD) ----
    print("[G1(a)] Running CPU safetensors lineage gate (E2B-it vs E2B)...", flush=True)
    lineage = run_lineage_gate_cpu(snap_base, snap_it, delta_dir)
    print(
        f"  [LINEAGE] same={lineage['same_network']} "
        f"all_rel_l2={lineage.get('all_2011_tensors', {}).get('rel_l2')} "
        f"all_cos={lineage.get('all_2011_tensors', {}).get('cos')} | "
        f"lm_rel_l2={lineage.get('language_model_600_tensors', {}).get('rel_l2')} "
        f"lm_cos={lineage.get('language_model_600_tensors', {}).get('cos')} "
        f"({lineage.get('elapsed_sec')}s)",
        flush=True,
    )
    if not lineage["same_network"]:
        stop_rep = {
            "status": "STOPPED_DIFFERENT_NETWORKS",
            "experiment": "GEMMA4_E2B_IT_G1_FIND",
            "lineage_gate": lineage,
            "download_refs": DOWNLOAD_MANIFEST_REFS,
            "zero_text_stored": True,
        }
        OUT_JSON.write_text(json.dumps(stop_rep, indent=2) + "\n", encoding="utf-8")
        print(">>> STOPPED_DIFFERENT_NETWORKS", flush=True)
        return

    # ---- BUILD ALL 40 EVAL SLICES + HASH ALL 3 FORMATS BEFORE ANY SCORING ----
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)
    assert gtok.bos_token_id == BOS_ID and gtok.pad_token_id == PAD_ID
    d10_tids = [int(gtok.encode(str(d), add_special_tokens=False)[0]) for d in range(10)]
    d10_set = set(d10_tids)

    _, ev = p1_mod.collect_all_eval_prompts()
    c2, scope_eval = ev["c2"], ev["scope_eval"]
    lk2_fresh, lk3_fresh = ev["lk2_fresh"], ev["lk3_fresh"]
    s2_scr = gc_mod.ch_mod.generate_lookup_dataset(seed=gc_mod.SEED_SCREEN_2A, n_per_cell=160)
    s3_scr = gc_mod.pa_mod.generate_three_assign_dataset(seed=gc_mod.SEED_SCREEN_3A, n_per_cell=160)

    # Load -Base reference numbers from 53050c00
    base_ref_raw = json.loads(BASE_53050_JSON.read_text(encoding="utf-8"))
    base_unt = base_ref_raw["per_arm_results"]["untouched"]
    base_qonly_3s = base_ref_raw["family_3seed_summary"]["Q_only"]

    # Flat item registry across all 40 slices (zero text stored in report!)
    records: list[dict[str, Any]] = []
    slice_indices: dict[str, list[int]] = {}
    all_cls_set: set[int] = set(d10_tids)

    def _add_slice(
        sname: str,
        raw_ps: list[str],
        ans_ss: list[str],
        comp_ss: list[str],
        cls_ss: list[str],
        is_digit: bool,
        mid_ss: list[str] | None = None,
    ) -> None:
        idxs = []
        cls_tids = [int(gtok.encode(str(c), add_special_tokens=False)[0]) for c in cls_ss]
        all_cls_set.update(cls_tids)
        for j, rp in enumerate(raw_ps):
            as_ = str(ans_ss[j])
            cs_ = str(comp_ss[j])
            ms_ = str(mid_ss[j]) if mid_ss is not None else None
            at_l = gtok.encode(as_, add_special_tokens=False)
            ct_l = gtok.encode(cs_, add_special_tokens=False)
            assert len(at_l) == 1 and len(ct_l) == 1, (sname, as_, at_l, cs_, ct_l)
            at, ct = int(at_l[0]), int(ct_l[0])
            mt = int(gtok.encode(ms_, add_special_tokens=False)[0]) if ms_ is not None else -1

            p_txt = render_primary_text(gtok, rp)
            ids_pri = [int(x) for x in gtok.encode(p_txt, add_special_tokens=False)]
            assert ids_pri[0] == BOS_ID and ids_pri[1] != BOS_ID
            # Strict single-token boundary invariance on EVERY item!
            assert [int(x) for x in gtok.encode(p_txt + as_, add_special_tokens=False)] == ids_pri + [at], (
                f"Boundary merge in primary {sname} idx={j}"
            )
            ids_raw = encode_raw(gtok, rp)
            ids_fre = encode_free(gtok, rp)
            idxs.append(len(records))
            records.append(
                {
                    "slice": sname,
                    "is_digit": is_digit,
                    "ans_str": as_,
                    "comp_str": cs_,
                    "mid_str": ms_,
                    "classes_str": list(cls_ss),
                    "ans_tid": at,
                    "comp_tid": ct,
                    "mid_tid": mt,
                    "ids_pri": ids_pri,
                    "ids_raw": ids_raw,
                    "ids_fre": ids_fre,
                }
            )
        slice_indices[sname] = idxs

    # Look-up 2-val & 3-val (by layout x r/nr)
    for dtag, dlist, is3 in (
        ("s2a", s2_scr, False),
        ("s3a", s3_scr, True),
        ("lk2_fresh", lk2_fresh, False),
        ("lk3_fresh", lk3_fresh, True),
    ):
        for ly in ("python_assign", "prose_ledger", "kv_log", "table_rows"):
            for rc in (False, True):
                sub = [x for x in dlist if x["layout"] == ly and bool(x["is_recent"]) == rc]
                sn = f"{dtag}:{ly}_{'recent' if rc else 'not_recent'}"
                _add_slice(
                    sn,
                    [x["prompt"] for x in sub],
                    [str(x["ans_val"]) for x in sub],
                    [str(x["val_first"] if is3 else x["stale_vals"][0]) for x in sub],
                    gc_mod.DIGITS_10,
                    is_digit=True,
                    mid_ss=[str(x["val_mid"]) for x in sub] if is3 else None,
                )

    # All 12 census_confirm2 families
    for fam in gc_mod.FAMILIES_12:
        is_d = fam not in WORD_FAMS
        for fm in ("A", "B"):
            its = c2[fam][fm]
            _add_slice(
                f"c2:{fam}:{fm}",
                [x["prompt"] for x in its],
                [x["ans_str"] for x in its],
                [x["comp_str"] for x in its],
                its[0]["classes_str"],
                is_digit=is_d,
            )
        if fam in p1_mod.FAMS_3:
            its = c2[fam]["A"]
            _add_slice(
                f"c2:{fam}:A2",
                [cor_mod.cw_mod.to_form_a2(x["prompt"]) for x in its],
                [x["ans_str"] for x in its],
                [x["comp_str"] for x in its],
                its[0]["classes_str"],
                is_digit=True,
            )
            _add_slice(
                f"c2:{fam}:A3",
                [cor_mod.cw_mod.to_form_a3(x["prompt"]) for x in its],
                [x["ans_str"] for x in its],
                [x["comp_str"] for x in its],
                its[0]["classes_str"],
                is_digit=True,
            )

    # Scope V1/V2 (py_cmt, py_nocmt, prose)
    for v in ("V1", "V2"):
        ia = scope_eval[v]["A"]
        ib = scope_eval[v]["B"]
        _add_slice(f"scope_{v}:py_cmt", [x["prompt"] for x in ia], [x["ans_str"] for x in ia], [x["comp_str"] for x in ia], ia[0]["classes_str"], is_digit=True)
        _add_slice(f"scope_{v}:py_nocmt", [p1_mod.strip_scope_comment_py(x["prompt"]) for x in ia], [x["ans_str"] for x in ia], [x["comp_str"] for x in ia], ia[0]["classes_str"], is_digit=True)
        _add_slice(f"scope_{v}:prose", [x["prompt"] for x in ib], [x["ans_str"] for x in ib], [x["comp_str"] for x in ib], ib[0]["classes_str"], is_digit=True)

    # Hash ALL tokenized prompts per form BEFORE ANY SCORING
    prompt_hashes: dict[str, str] = {}
    for fk, key in (("primary", "ids_pri"), ("raw", "ids_raw"), ("free", "ids_fre")):
        hh = hashlib.sha256()
        for r in records:
            hh.update(bytes(f"{r['slice']}|{r[key]}|{r['ans_tid']}|{r['comp_tid']}\n", "utf-8"))
        prompt_hashes[fk] = hh.hexdigest()
    spec_hashes = format_spec_hashes()
    all_cls = sorted(all_cls_set)
    print(
        f"[DATA OK] total_items={len(records)} base_slices={len(slice_indices)} "
        f"boundary_checks=100% | spec_hashes={ {k: v[:10] for k, v in spec_hashes.items()} }",
        flush=True,
    )
    print(f"  prompt_hashes_prefix: { {k: v[:16] for k, v in prompt_hashes.items()} }", flush=True)

    # Prepare exact candidate value token indices for G1(d) full head screen
    def _build_screen_positions(dlist: list[dict[str, Any]], ly: str, is3: bool, mode: str) -> dict[str, Any]:
        sub = [x for x in dlist if x["layout"] == ly and not bool(x["is_recent"])]
        ids_out, pn_out, pf_out = [], [], []
        pm_out = [] if is3 else None
        for x in sub:
            rp = x["prompt"]
            if mode == "primary":
                ft = render_primary_text(gtok, rp)
                off = ft.index(rp.rstrip())
                ids = [int(t) for t in gtok.encode(ft, add_special_tokens=False)]
                pbos = False
            else:
                ft = rp
                off = 0
                ids = encode_raw(gtok, rp)
                pbos = True
            sa = x["spans"][x["k_ans"]]
            sf_idx = x["k_first"] if is3 else x["stale_stmt_idxs"][0]
            sf = x["spans"][sf_idx]
            an_tid = d10_tids[int(x["ans_val"])]
            fs_val = int(x["val_first"] if is3 else x["stale_vals"][0])
            fs_tid = d10_tids[fs_val]
            pn = locate_char_span_token(gtok, ft, off + sa["val_s"], off + sa["val_e"], an_tid, pbos)
            pf = locate_char_span_token(gtok, ft, off + sf["val_s"], off + sf["val_e"], fs_tid, pbos)
            assert ids[pn] == an_tid and ids[pf] == fs_tid and pn != pf
            ids_out.append(ids); pn_out.append(pn); pf_out.append(pf)
            if is3:
                sm = x["spans"][x["k_mid"]]
                mt = d10_tids[int(x["val_mid"])]
                pm = locate_char_span_token(gtok, ft, off + sm["val_s"], off + sm["val_e"], mt, pbos)
                assert ids[pm] == mt and pm != pn and pm != pf
                pm_out.append(pm)
        return {
            "ids": ids_out,
            "pos_new": pn_out,
            "pos_fst": pf_out,
            "pos_mid": pm_out,
            "ans_vals": np.array([int(x["ans_val"]) for x in sub], dtype=np.int64),
            "fst_vals": np.array([int(x["val_first"] if is3 else x["stale_vals"][0]) for x in sub], dtype=np.int64),
            "ans_tids": np.array([d10_tids[int(x["ans_val"])] for x in sub], dtype=np.int64),
            "fst_tids": np.array([d10_tids[int(x["val_first"] if is3 else x["stale_vals"][0])] for x in sub], dtype=np.int64),
        }

    scr_pos: dict[str, dict[str, Any]] = {}
    for fm in ("primary", "raw"):
        scr_pos[fm] = {
            "s2a:py_nr": _build_screen_positions(s2_scr, "python_assign", False, fm),
            "s2a:pr_nr": _build_screen_positions(s2_scr, "prose_ledger", False, fm),
            "s3a:py_nr": _build_screen_positions(s3_scr, "python_assign", True, fm),
            "s3a:pr_nr": _build_screen_positions(s3_scr, "prose_ledger", True, fm),
            "lk3:py_nr": _build_screen_positions(lk3_fresh, "python_assign", True, fm),
        }
    print("[SPAN POS OK] 100% exact digit token mapping on all primary & raw screen sets.", flush=True)

    wt2_lines = json.loads((data_dir / "wikitext2_raw_test.json").read_text(encoding="utf-8"))

    # ---- LOAD SINGLE GPU MODEL: google/gemma-4-E2B-it ----
    print("[GPU] Loading google/gemma-4-E2B-it (bf16, single model on GPU)...", flush=True)
    model, lm, layers, norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    W_lm = lm_head.weight.detach()
    assert softcap is not None and abs(float(softcap) - 30.0) < 1e-6, softcap

    # Detect exact Gemma RMSNorm convention (1+w vs w) on a real vector!
    with torch.inference_mode():
        ps2 = [records[0]["ids_pri"], records[1]["ids_pri"]]
        pi, pa = gp_mod.make_padded_batch(ps2, PAD_ID, dev)
        pl = torch.tensor([len(s) - 1 for s in ps2], dtype=torch.long, device=dev)
        b2 = torch.arange(2, device=dev)
        rl = model(input_ids=pi, attention_mask=pa, use_cache=False).logits[b2, pl, :]
        hl = lm(input_ids=pi, attention_mask=pa, use_cache=False).last_hidden_state[b2, pl, :]
        ml = gp_mod.apply_softcap(torch.nn.functional.linear(hl, W_lm), softcap)
        bf16_parity = float((rl - ml).abs().max().item())
        assert bf16_parity < 1e-3, f"Startup bf16 parity failed: {bf16_parity}"

        # Check norm(x) convention directly
        xr_bf = torch.randn(2, int(lm.config.hidden_size), dtype=torch.float32, device=dev).to(W_lm.dtype)
        xr = xr_bf.float()
        y_true = norm(xr_bf).float()
        nw_f = norm.weight.detach().float()
        neps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))
        ir = torch.rsqrt(xr.pow(2).mean(dim=-1, keepdim=True) + neps)
        err_w = float((y_true - (xr * ir * nw_f).to(W_lm.dtype).float()).abs().max().item())
        err_1w = float((y_true - (xr * ir * (1.0 + nw_f)).to(W_lm.dtype).float()).abs().max().item())
        norm_add_one = err_1w < err_w
        y_scale = max(1.0, float(y_true.abs().max().item()))
        assert min(err_w, err_1w) / y_scale < 0.02 and max(err_w, err_1w) > 5.0 * max(1e-6, min(err_w, err_1w)), (err_w, err_1w, y_scale)
        norm_w_cpu = nw_f.cpu().numpy()
        W_d10_cpu = W_lm.float()[torch.tensor(d10_tids, dtype=torch.long, device=dev)].cpu().numpy()
        del pi, pa, pl, rl, hl, ml, xr, y_true
    print(f"[STARTUP PARITY OK] bf16_max={bf16_parity:.6f} softcap={softcap} norm_add_one={norm_add_one}", flush=True)

    # ---- PART (b): SCORE ALL 10,880 ITEMS IN ALL 3 PROMPT FORMS ----
    def _summarize_single_tok(top1: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for sn, idxs in slice_indices.items():
            sub_t = top1[idxs]
            n = len(idxs)
            at = np.array([records[i]["ans_tid"] for i in idxs])
            ct = np.array([records[i]["comp_tid"] for i in idxs])
            mt = np.array([records[i]["mid_tid"] for i in idxs])
            is_d = records[idxs[0]]["is_digit"]
            acc = float((sub_t == at).mean())
            sc = float((sub_t == ct).mean())
            so = float(((sub_t != at) & (sub_t != ct)).mean())
            rec: dict[str, Any] = {
                "n": n,
                "acc": round(acc, 5),
                "said_comp": round(sc, 5),
                "said_other": round(so, 5),
                "uninformative": is_floor_uninformative(acc),
            }
            if is_d:
                rec["non_digit"] = round(float(np.mean([int(t) not in d10_set for t in sub_t])), 5)
            if mt[0] >= 0:
                rec["said_mid"] = round(float((sub_t == mt).mean()), 5)
            out[sn] = rec
        # Pooled 1,280 lookup summaries
        for dtag in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
            ks = [k for k in slice_indices if k.startswith(f"{dtag}:")]
            a_m = float(np.mean([out[k]["acc"] for k in ks]))
            c_m = float(np.mean([out[k]["said_comp"] for k in ks]))
            o_m = float(np.mean([out[k]["said_other"] for k in ks]))
            out[f"{dtag}:all_1280"] = {
                "n": 1280,
                "acc": round(a_m, 5),
                "said_comp": round(c_m, 5),
                "said_other": round(o_m, 5),
                "uninformative": is_floor_uninformative(a_m),
            }
        return out

    tb0 = time.time()
    print("[G1(b)] Scoring primary (chat template + prefill, fp32 readout)...", flush=True)
    t1_pri, _ = gp_mod.eval_fp32_readout_batched(
        lm, W_lm, softcap, [r["ids_pri"] for r in records], PAD_ID, all_cls, batch_size=32
    )
    sc_pri = _summarize_single_tok(t1_pri)
    print(
        f"  [primary] {time.time()-tb0:.1f}s | s2a_py={sc_pri['s2a:python_assign_not_recent']['acc']:.4f} "
        f"s3a_py={sc_pri['s3a:python_assign_not_recent']['acc']:.4f} "
        f"s2a_pr={sc_pri['s2a:prose_ledger_not_recent']['acc']:.4f} "
        f"s3a_pr={sc_pri['s3a:prose_ledger_not_recent']['acc']:.4f} "
        f"lk2={sc_pri['lk2_fresh:all_1280']['acc']:.4f} lk3={sc_pri['lk3_fresh:all_1280']['acc']:.4f}",
        flush=True,
    )

    tb1 = time.time()
    print("[G1(b)] Scoring companion 1: raw (fp32 readout)...", flush=True)
    t1_raw, _ = gp_mod.eval_fp32_readout_batched(
        lm, W_lm, softcap, [r["ids_raw"] for r in records], PAD_ID, all_cls, batch_size=32
    )
    sc_raw = _summarize_single_tok(t1_raw)
    print(
        f"  [raw    ] {time.time()-tb1:.1f}s | s2a_py={sc_raw['s2a:python_assign_not_recent']['acc']:.4f} "
        f"s3a_py={sc_raw['s3a:python_assign_not_recent']['acc']:.4f} "
        f"s2a_pr={sc_raw['s2a:prose_ledger_not_recent']['acc']:.4f} "
        f"s3a_pr={sc_raw['s3a:prose_ledger_not_recent']['acc']:.4f} "
        f"lk2={sc_raw['lk2_fresh:all_1280']['acc']:.4f} lk3={sc_raw['lk3_fresh:all_1280']['acc']:.4f}",
        flush=True,
    )

    tb2 = time.time()
    print("[G1(b)] Scoring companion 2: free (template no prefill, greedy 16 new toks)...", flush=True)
    replies_free = batch_greedy_generate_gemma(
        model, gtok, [r["ids_fre"] for r in records], max_new_tokens=16, batch_size=64, device=dev
    )
    # Hash replies (zero reply text stored!)
    h_rep = hashlib.sha256()
    for rp in replies_free:
        h_rep.update(rp.encode("utf-8", errors="replace") + b"\x00")
    free_replies_sha = h_rep.hexdigest()

    sc_free: dict[str, Any] = {}
    for sn, idxs in slice_indices.items():
        n = len(idxs)
        is_d = records[idxs[0]]["is_digit"]
        c_ans = c_cmp = c_mid = c_nom = c_oth = 0
        for i in idxs:
            rr = records[i]
            if is_d:
                tag = score_free_digit(replies_free[i], rr["ans_str"], rr["comp_str"], rr["mid_str"])
                if tag == "ans": c_ans += 1
                elif tag == "comp": c_cmp += 1
                elif tag == "mid": c_mid += 1
                elif tag == "no_number": c_nom += 1
                else: c_oth += 1
            else:
                tag = score_free_word(replies_free[i], rr["ans_str"], rr["comp_str"], rr["classes_str"])
                if tag == "ans": c_ans += 1
                elif tag == "comp": c_cmp += 1
                elif tag == "no_match": c_nom += 1
                else: c_oth += 1
        acc = c_ans / n
        rec_f: dict[str, Any] = {
            "n": n,
            "acc": round(acc, 5),
            "said_comp": round(c_cmp / n, 5),
            "said_other": round((n - c_ans - c_cmp) / n, 5),
            "no_parse_rate": round(c_nom / n, 5),
            "uninformative": is_floor_uninformative(acc),
        }
        if records[idxs[0]]["mid_str"] is not None:
            rec_f["said_mid"] = round(c_mid / n, 5)
        sc_free[sn] = rec_f
    for dtag in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
        ks = [k for k in slice_indices if k.startswith(f"{dtag}:")]
        a_m = float(np.mean([sc_free[k]["acc"] for k in ks]))
        sc_free[f"{dtag}:all_1280"] = {
            "n": 1280,
            "acc": round(a_m, 5),
            "said_comp": round(float(np.mean([sc_free[k]["said_comp"] for k in ks])), 5),
            "said_other": round(float(np.mean([sc_free[k]["said_other"] for k in ks])), 5),
            "no_parse_rate": round(float(np.mean([sc_free[k]["no_parse_rate"] for k in ks])), 5),
            "uninformative": is_floor_uninformative(a_m),
        }
    del replies_free
    print(
        f"  [free   ] {time.time()-tb2:.1f}s | s2a_py={sc_free['s2a:python_assign_not_recent']['acc']:.4f} "
        f"s3a_py={sc_free['s3a:python_assign_not_recent']['acc']:.4f} "
        f"s2a_pr={sc_free['s2a:prose_ledger_not_recent']['acc']:.4f} "
        f"s3a_pr={sc_free['s3a:prose_ledger_not_recent']['acc']:.4f} "
        f"lk2={sc_free['lk2_fresh:all_1280']['acc']:.4f} lk3={sc_free['lk3_fresh:all_1280']['acc']:.4f}",
        flush=True,
    )

    # WikiText-2 bf16 baseline NLL for G2 reference (fp32 NLL stays held)
    tw0 = time.time()
    wt2_all_ids = gtok.encode("\n\n".join(x for x in wt2_lines if str(x).strip()), add_special_tokens=False)
    wt2_chunks = [
        wt2_all_ids[i : i + gp_mod.WT2_SEQ_LEN]
        for i in range(
            0,
            min(len(wt2_all_ids) - gp_mod.WT2_SEQ_LEN, gp_mod.WT2_MAX_CHUNKS * gp_mod.WT2_SEQ_LEN),
            gp_mod.WT2_SEQ_LEN,
        )
    ]
    wt2_nll = float(gp_mod.eval_wt2_nll_gemma(lm, W_lm, softcap, wt2_chunks, 64))
    print(f"  [WT2 bf16] chat={wt2_nll:.6f} (-Base ref={base_unt['wt2_nll']:.6f}) ({time.time()-tw0:.1f}s)", flush=True)

    # ---- PART (c) GPU CAPTURE: RESIDUALS L0..L34 -> CPU ----
    tc0 = time.time()
    print("[G1(c)] Capturing clean L0..L34 residuals to CPU (primary & raw)...", flush=True)
    res_cpu: dict[str, dict[str, np.ndarray]] = {}
    for fm in ("primary", "raw"):
        res_cpu[fm] = {}
        for sk in ("s3a:py_nr", "s3a:pr_nr", "lk3:py_nr", "s2a:py_nr", "s2a:pr_nr"):
            res_cpu[fm][sk] = capture_layer_residuals_gemma(lm, layers, scr_pos[fm][sk]["ids"], dev, batch_size=32)
    print(f"  [G1(c) capture OK] {time.time()-tc0:.1f}s", flush=True)

    # ---- PART (d): FULL 280-HEAD ATTENTION SCREEN (primary & raw) ----
    td0 = time.time()
    print("[G1(d)] Running full 280-head eager attention screen (primary & raw)...", flush=True)
    attn_screen: dict[str, Any] = {}
    top_heads_for_zeroout: list[tuple[int, int]] = []
    for fm in ("primary", "raw"):
        per_sl: dict[str, Any] = {}
        for sk in ("s2a:py_nr", "s2a:pr_nr", "s3a:py_nr", "s3a:pr_nr"):
            sp = scr_pos[fm][sk]
            per_sl[sk] = run_full_280head_screen(
                model, lm, sp["ids"], sp["pos_new"], sp["pos_fst"], sp["pos_mid"], dev, batch_size=8
            )

        # Build ranking tables (matching a3080870: rank by either_val on s2a:py_nr, s3a:py_nr, and pooled)
        def _rank_table(mat_key: str, sl_names: tuple[str, ...], top_k: int = 15) -> list[dict[str, Any]]:
            en = np.mean([per_sl[s]["newest"] for s in sl_names], axis=0)
            ef = np.mean([per_sl[s]["first"] for s in sl_names], axis=0)
            em = np.mean([per_sl[s]["mid"] for s in sl_names], axis=0)
            ee = np.mean([per_sl[s]["either"] for s in sl_names], axis=0)
            eo = np.mean([per_sl[s]["other"] for s in sl_names], axis=0)
            rows = []
            for li in range(35):
                for hh in range(8):
                    rows.append(
                        {
                            "head": f"L{li}H{hh}",
                            "layer": li,
                            "h": hh,
                            "is_full_attn": li in FULL_ATTN_LAYERS,
                            "either": round(float(ee[li, hh]), 5),
                            "newest": round(float(en[li, hh]), 5),
                            "first": round(float(ef[li, hh]), 5),
                            "mid": round(float(em[li, hh]), 5),
                            "other": round(float(eo[li, hh]), 5),
                        }
                    )
            rows.sort(key=lambda r: r[mat_key], reverse=True)
            for rk, r in enumerate(rows, 1):
                r["rank"] = rk
            return rows[:top_k]

        r_s2py = _rank_table("either", ("s2a:py_nr",), 20)
        r_s3py = _rank_table("either", ("s3a:py_nr",), 20)
        r_pool_py = _rank_table("either", ("s2a:py_nr", "s3a:py_nr"), 20)
        r_pool_all = _rank_table("either", ("s2a:py_nr", "s3a:py_nr", "s2a:pr_nr", "s3a:pr_nr"), 20)

        # Exact ranks of L24H3, L29H1, L29H0
        def _exact_ranks(sl_names: tuple[str, ...]) -> dict[str, Any]:
            ee = np.mean([per_sl[s]["either"] for s in sl_names], axis=0)
            flat = sorted([(float(ee[l, h]), l, h) for l in range(35) for h in range(8)], reverse=True)
            rk_map = {(l, h): idx + 1 for idx, (_, l, h) in enumerate(flat)}
            return {f"L{l}H{h}": rk_map[(l, h)] for l, h in (BASE_REPAIR_3 + BASE_CTRL_3)}

        spotlight: dict[str, Any] = {}
        for sk in ("s2a:py_nr", "s2a:pr_nr", "s3a:py_nr", "s3a:pr_nr"):
            spotlight[sk] = {}
            for li, hh in (BASE_REPAIR_3 + BASE_CTRL_3):
                spotlight[sk][f"L{li}H{hh}"] = {
                    "newest": round(float(per_sl[sk]["newest"][li, hh]), 5),
                    "first": round(float(per_sl[sk]["first"][li, hh]), 5),
                    "mid": round(float(per_sl[sk]["mid"][li, hh]), 5),
                    "either": round(float(per_sl[sk]["either"][li, hh]), 5),
                    "other": round(float(per_sl[sk]["other"][li, hh]), 5),
                }

        top5_s2 = [r["head"] for r in r_s2py[:5]]
        top5_s3 = [r["head"] for r in r_s3py[:5]]
        top5_pool = [r["head"] for r in r_pool_all[:5]]
        n_ge050_s2 = int((per_sl["s2a:py_nr"]["either"] >= 0.50).sum())
        n_ge050_s2_full = int(sum(int((per_sl["s2a:py_nr"]["either"][l] >= 0.50).sum()) for l in FULL_ATTN_LAYERS))
        attn_screen[fm] = {
            "base_heads_spotlight": spotlight,
            "n_heads_either_ge_050_s2a_py_nr": {"total": n_ge050_s2, "on_full_attn": n_ge050_s2_full},
            "top20_either_s2a_py_nr": r_s2py,
            "top20_either_s3a_py_nr": r_s3py,
            "top20_either_pooled_py": r_pool_py,
            "top20_either_pooled_all4": r_pool_all,
            "base_heads_exact_ranks": {
                "s2a_py_nr": _exact_ranks(("s2a:py_nr",)),
                "s3a_py_nr": _exact_ranks(("s3a:py_nr",)),
                "pooled_py": _exact_ranks(("s2a:py_nr", "s3a:py_nr")),
                "pooled_all4": _exact_ranks(("s2a:py_nr", "s3a:py_nr", "s2a:pr_nr", "s3a:pr_nr")),
            },
            "referee_base_in_top5": {
                "s2a_py_nr": any(h in top5_s2 for h in ("L24H3", "L29H1")),
                "s3a_py_nr": any(h in top5_s3 for h in ("L24H3", "L29H1")),
                "pooled_all4": any(h in top5_pool for h in ("L24H3", "L29H1")),
            },
            "row_sum_max_err": {sk: round(float(per_sl[sk]["row_sum_max_err"][0]), 6) for sk in per_sl},
        }
        if fm == "primary":
            seen = set()
            for r in r_s3py[:8] + r_s2py[:6]:
                t = (r["layer"], r["h"])
                if t not in seen:
                    seen.add(t)
                    top_heads_for_zeroout.append(t)
            for t in BASE_REPAIR_3:
                if t not in seen:
                    seen.add(t)
                    top_heads_for_zeroout.append(t)
    print(f"  [G1(d) screen OK] {time.time()-td0:.1f}s | pri top5(s3py)={[r['head'] for r in attn_screen['primary']['top20_either_s3a_py_nr'][:5]]}", flush=True)

    # Exact single-head zero-out on top screen heads + BASE_REPAIR_3 (s3a:py_nr primary & raw)
    tz0 = time.time()
    zeroout_s3 = {
        fm: eval_single_head_zeroout_s3a(
            lm, layers, W_lm, softcap,
            scr_pos[fm]["s3a:py_nr"]["ids"],
            scr_pos[fm]["s3a:py_nr"]["ans_tids"],
            scr_pos[fm]["s3a:py_nr"]["fst_tids"],
            top_heads_for_zeroout[:10],
            dev,
            batch_size=32,
        )
        for fm in ("primary", "raw")
    }
    print(f"  [G1(d) zeroout OK] {time.time()-tz0:.1f}s (n_heads={len(top_heads_for_zeroout[:10])})", flush=True)

    # ---- STRICT RULE (b): UNLOAD GPU BEFORE CPU LINEAR PROBES ----
    del model, lm, layers, norm, lm_head, W_lm
    gc.collect()
    torch.cuda.empty_cache()

    print("[G1(c)] Running CPU linear probes (GPU strictly unloaded)...", flush=True)
    tp0 = time.time()
    probes: dict[str, Any] = {}
    for fi, fm in enumerate(("primary", "raw")):
        probes[fm] = {
            "s3a_py_nr": fit_cpu_probes_10d(
                res_cpu[fm]["s3a:py_nr"],
                scr_pos[fm]["s3a:py_nr"]["ans_vals"],
                scr_pos[fm]["s3a:py_nr"]["fst_vals"],
                res_cpu[fm]["s3a:pr_nr"],
                scr_pos[fm]["s3a:pr_nr"]["ans_vals"],
                res_cpu[fm]["lk3:py_nr"],
                scr_pos[fm]["lk3:py_nr"]["ans_vals"],
                norm_w_cpu, neps, norm_add_one, W_d10_cpu,
                seed=SEED_G1_PROBE + fi * 1000,
            ),
            "s2a_py_nr": fit_cpu_probes_10d(
                res_cpu[fm]["s2a:py_nr"],
                scr_pos[fm]["s2a:py_nr"]["ans_vals"],
                scr_pos[fm]["s2a:py_nr"]["fst_vals"],
                res_cpu[fm]["s2a:pr_nr"],
                scr_pos[fm]["s2a:pr_nr"]["ans_vals"],
                None, None,
                norm_w_cpu, neps, norm_add_one, W_d10_cpu,
                seed=SEED_G1_PROBE + fi * 1000 + 500,
            ),
        }
    del res_cpu
    print(f"  [G1(c) probes OK] {time.time()-tp0:.1f}s", flush=True)

    # ---- SIDE-BY-SIDE -BASE COMPARISON TABLE (from 53050c00) ----
    def _base_val(sn: str) -> float | None:
        for dtag in ("s2a", "s3a", "lk2_fresh", "lk3_fresh"):
            if sn == f"{dtag}:all_1280":
                return float(base_unt[dtag]["all_1280"]["said_newest"])
            if sn.startswith(f"{dtag}:"):
                sub = sn.split(":", 1)[1]
                if sub in base_unt[dtag]["by_cell"]:
                    return float(base_unt[dtag]["by_cell"][sub]["said_newest"])
        if sn in base_unt["c2_any"]:
            v = base_unt["c2_any"][sn]
            return float(v["acc"] if isinstance(v, dict) else v)
        if sn in base_unt["scope_outer"]:
            v = base_unt["scope_outer"][sn]
            return float(v["acc"] if isinstance(v, dict) else v)
        return None

    comparison_table: dict[str, Any] = {}
    all_report_keys = sorted(sc_pri.keys())
    for sn in all_report_keys:
        bv = _base_val(sn)
        comparison_table[sn] = {
            "base_53050c00": round(bv, 5) if bv is not None else None,
            "chat_primary": sc_pri[sn]["acc"],
            "chat_primary_uninf": sc_pri[sn]["uninformative"],
            "chat_raw": sc_raw[sn]["acc"],
            "chat_raw_uninf": sc_raw[sn]["uninformative"],
            "chat_free": sc_free[sn]["acc"],
            "chat_free_uninf": sc_free[sn]["uninformative"],
            "chat_free_no_parse": sc_free[sn]["no_parse_rate"],
        }

    # Family summaries per prompt form
    def _fam_means(sc_d: dict[str, Any]) -> dict[str, Any]:
        h5 = {f: sc_d[f"c2:{f}:{'A3' if f in p1_mod.FAMS_3 else 'A'}"]["acc"] for f in HELP_5_FAMS}
        g3 = {f: sc_d[f"c2:{f}:{'A3' if f == 'compute_inc' else 'A'}"]["acc"] for f in GUARD_3_FAMS}
        o4 = {f: sc_d[f"c2:{f}:A"]["acc"] for f in OTHER_4_FAMS}
        return {
            "help5_primary_A3": h5,
            "help5_mean": round(float(np.mean(list(h5.values()))), 5),
            "guard3_primary": g3,
            "guard3_uninformative": [k for k, v in g3.items() if is_floor_uninformative(v)],
            "other4_primary": o4,
            "other4_uninformative": [k for k, v in o4.items() if is_floor_uninformative(v)],
        }

    # Verdicts (primary form + all companions)
    s3_pri_said = sc_pri["s3a:python_assign_not_recent"]["acc"]
    s3_raw_said = sc_raw["s3a:python_assign_not_recent"]["acc"]
    s3_fre_said = sc_free["s3a:python_assign_not_recent"]["acc"]
    lk3_pri_said = sc_pri["lk3_fresh:python_assign_not_recent"]["acc"]

    p_pri = probes["primary"]["s3a_py_nr"]
    p_raw = probes["raw"]["s3a_py_nr"]

    verdicts = {
        "primary_s3a_py_nr_within4fold": decide_g1_verdict(s3_pri_said, p_pri["peak_within_4fold_new"]["acc"]),
        "primary_s3a_py_nr_transfer_lk3": decide_g1_verdict(s3_pri_said, p_pri["peak_same_wording_transfer_lk"]["acc"]),
        "primary_s3a_py_nr_cross_prose_to_py": decide_g1_verdict(s3_pri_said, p_pri["peak_cross_prose_to_py"]["acc"]),
        "primary_s3a_py_nr_logit_lens": decide_g1_verdict(s3_pri_said, p_pri["peak_logit_lens_10d_new"]["acc"]),
        "primary_lk3_py_nr_transfer": decide_g1_verdict(lk3_pri_said, p_pri["peak_same_wording_transfer_lk"]["acc"]),
        "companion_raw_s3a_py_nr_within4fold": decide_g1_verdict(s3_raw_said, p_raw["peak_within_4fold_new"]["acc"]),
        "companion_raw_s3a_py_nr_cross_prose_to_py": decide_g1_verdict(s3_raw_said, p_raw["peak_cross_prose_to_py"]["acc"]),
        "companion_free_s3a_py_nr_vs_pri_within": decide_g1_verdict(s3_fre_said, p_pri["peak_within_4fold_new"]["acc"]),
        "referee_prediction": REFEREE_PRED,
        "referee_checks": {
            "raw_fault_present_within": decide_g1_verdict(s3_raw_said, p_raw["peak_within_4fold_new"]["acc"])["label"] == "FAULT_PRESENT",
            "raw_fault_present_cross": decide_g1_verdict(s3_raw_said, p_raw["peak_cross_prose_to_py"]["acc"])["label"] == "FAULT_PRESENT",
            "primary_higher_than_raw": bool(s3_pri_said > s3_raw_said),
            "primary_under_090": bool(s3_pri_said < 0.90),
            "base_chooser_in_top5_primary_s3a": attn_screen["primary"]["referee_base_in_top5"]["s3a_py_nr"],
            "base_chooser_in_top5_primary_s2a": attn_screen["primary"]["referee_base_in_top5"]["s2a_py_nr"],
            "base_chooser_in_top5_raw_s2a": attn_screen["raw"]["referee_base_in_top5"]["s2a_py_nr"],
        },
        "skip_g2_if_fault_absent_primary": bool(s3_pri_said + 1e-12 >= 0.90),
    }

    report: dict[str, Any] = {
        "status": "OK",
        "experiment": "GEMMA4_E2B_IT_G1_FIND",
        "authority_ref": "AUTHOR'S NOTE (2026-12-07 ~08:20 PT) (paper agent), Section 3 / Phase G1",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "model_base_ref": f"google/gemma-4-E2B@{REV_E2B_BASE}",
        "base_report_ref": "53050c00 (exploratory_2c_gemma4_e2b_guarded_mix_report.json)",
        "download_manifest_refs": DOWNLOAD_MANIFEST_REFS,
        "fp32_readout_note": FP32_NOTE,
        "self_repair_note": SELF_REPAIR_NOTE,
        "open_book_disclaimer": OPEN_BOOK_NOTE,
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "startup_bf16_parity_max_abs_diff": bf16_parity,
        "softcap": float(softcap),
        "norm_add_one": norm_add_one,
        "probe_seed": SEED_G1_PROBE,
        "prompt_format_specs": FORMAT_SPECS,
        "prompt_format_spec_sha256s": spec_hashes,
        "tokenized_prompt_sha256s": prompt_hashes,
        "free_replies_sha256": free_replies_sha,
        "n_total_items": len(records),
        "n_base_slices": len(slice_indices),
        "floor_rule": {"lo": FLOOR_LO, "hi": FLOOR_HI, "label": "uninformative"},
        "wt2_nll_bf16": {
            "chat_untouched": round(wt2_nll, 6),
            "base_untouched_53050c00": base_unt["wt2_nll"],
            "base_qonly_3seed_dwt2_53050c00": base_qonly_3s.get("d_wt2_nll_mean"),
        },
        "primary_verdict": verdicts["primary_s3a_py_nr_within4fold"],
        "verdicts": verdicts,
        "g1a_lineage_gate": lineage,
        "g1b_family_summaries": {
            "primary": _fam_means(sc_pri),
            "raw": _fam_means(sc_raw),
            "free": _fam_means(sc_free),
        },
        "g1b_comparison_table": comparison_table,
        "g1b_detailed": {
            "primary": sc_pri,
            "raw": sc_raw,
            "free": sc_free,
        },
        "g1c_held_vs_said_probes": probes,
        "g1d_full_280head_screen": attn_screen,
        "g1d_base_attn_ref_53050c00": base_unt.get("attn_not_recent"),
        "g1d_single_head_zeroout_s3a_py_nr": zeroout_s3,
        "elapsed_sec": round(time.time() - t_all, 2),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    rsha = sha256_file(OUT_JSON)
    print(
        f"\n>>> [G1 VERDICT (primary s3a:py_nr)]: "
        f"within={verdicts['primary_s3a_py_nr_within4fold']['label']} "
        f"(said={s3_pri_said:.4f}, held_w={p_pri['peak_within_4fold_new']['acc']:.4f}@L{p_pri['peak_within_4fold_new']['layer']}, "
        f"held_x={p_pri['peak_cross_prose_to_py']['acc']:.4f}@L{p_pri['peak_cross_prose_to_py']['layer']}) | "
        f"cross={verdicts['primary_s3a_py_nr_cross_prose_to_py']['label']} | "
        f"raw={verdicts['companion_raw_s3a_py_nr_within4fold']['label']} (said={s3_raw_said:.4f}) | "
        f"free said={s3_fre_said:.4f}",
        flush=True,
    )
    print(
        f"[WROTE] {OUT_JSON.name} bytes={OUT_JSON.stat().st_size} "
        f"sha256={rsha} elapsed={report['elapsed_sec']:.2f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("self-test", "run"), required=True)
    args = ap.parse_args()
    if args.mode == "self-test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
