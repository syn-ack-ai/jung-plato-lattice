#!/usr/bin/env python3
"""
Exploratory Item 142 Stages B & C — S2 (`Llama-3.1-8B` Chat & Base) and S3 (`Qwen/Qwen3.8-27B` Chat)
Trained Toward Gemma 4 31B (`T1`) vs Shuffled (`T1s`) with Frozen Pre-Warmed Heads in BF16,
Plus Direct Post-Training ARN (All 4 Partitions), StoryAnalogy & NLL Scoring at Training Precision.

STATUS: EXPLORATORY_UNREGISTERED (Author Direction 2026-11-30 19:09 PT + 19:13 PT Amendment +
19:43 PT ARN-on-G4 Rule Change; pre-committed BEFORE running; narrow approved training for Item 142 ONLY;
zero ARN/StoryAnalogy text stored in repo/JSON/logs; stdout emits allow-listed `[ITEM142_SB ...]`,
`[ITEM142_SC ...]`, and `[TOGGLE_GUARD ...]` lines only).

Exact Specification:
  - Students (`--student`):
      * `S2_chat`: `meta-llama/Llama-3.1-8B-Instruct` (is_chat=True, native: bos id=128000)
      * `S2_base`: `meta-llama/Llama-3.1-8B` (is_chat=False, native: bos id=128000)
      * `S3_chat`: `Qwen/Qwen3.8-27B` (is_chat=True, native: none; base absent -> skipped)
  - Arms, Dose & Seeds: Untouched, `T1` (Gemma `85e357c6...`), `T1s` (passage-shuffled twin);
    `x4 = 240` steps, warmup `32`, seeds `101..103`.
  - Recipe: exact Item 102 `120c` (`freeze_heads_after_prewarm=True`, LoRA rank 16 on attention output + MLP
    down projections across `L2..L(n_layers-1)`, `lr=1.5e-4`, `jpl_w=0.40`, `batch=4`, `4,907` passages,
    depths `30/50/70/85%` mapped to student blocks `round(frac*(n_layers-1))`, heads sized to student width,
    char-offset re-aligned read points reporting exact matched count vs `32,107`, Item 84f/85 native BOS,
    `bf16` with `PAD_GUARD`, toggle guard on EVERY run, `fro` and `kl_on` recorded in JSON).
  - Measures (scored directly at `bf16` training precision right after training per 19:43 PT rule):
      a. ARN all 4 partitions (1,095 items: hard, easy, far_vs_far, near_vs_near, total, surface_slope),
         raw format (+ chat `enable_thinking=False` for chat students).
      b. StoryAnalogy (360 items: accuracy, margin, paired item-boot CI vs untouched).
      c. Damage: next-word `cv2` NLL (`arm - base`, negative = better) on `wm234`, `fl295` conclusion
         (char-offset aligned to student tokenizer), `brand_new`, and `code_eval`.
      d. `fro`, `kl_on`, Reading Rule `T1 - T1s` & `T1 - untouched` (paired item-boot CI + 3-seed t CI + MDE).
  - Saves LoRA `.pt` adapters and per-item hit & margin vectors strictly outside git (`--out-dir`).
"""
import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_partb_108_109_110_111_113b_cuda as PB

EXPECTED_TARGETS_SHA = "85e357c64fdfce9fc5b85f92b96a0a26dab9ef95d41e7db4c27ebd13d273b798"
REF_TOKENIZER_ID = "Qwen/Qwen3-0.6B"
DEPTHS = (30, 50, 70, 85)
SEEDS = (101, 102, 103)
STEPS_X4 = 240
WARMUP_X4 = 32
T_CRIT_DF2 = 4.302652729911275
T_GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0)
T1_IDX = T_GRID.index(1.0)
PARTITIONS = ("far_vs_near", "near_vs_far", "far_vs_far", "near_vs_near")

R2_PROMPT_TEMPLATE = (
    "Read the reference passage and the two candidate passages below. "
    "Which candidate shares the same underlying structure or pattern as the reference passage, "
    "Option A or Option B?\n\n"
    "Reference: {anchor}\n\n"
    "Option A: {cand_a}\n\n"
    "Option B: {cand_b}\n\n"
    "Answer: Option"
)

STUDENT_CONFIGS = {
    "S2_chat": {"hf_id": "meta-llama/Llama-3.1-8B-Instruct", "is_chat": True, "stage_tag": "ITEM142_SB"},
    "S2_base": {"hf_id": "meta-llama/Llama-3.1-8B", "is_chat": False, "stage_tag": "ITEM142_SB"},
    "S3_chat": {"hf_id": "Qwen/Qwen3.8-27B", "is_chat": True, "stage_tag": "ITEM142_SC"},
}


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _seed_t_ci(vals) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    m = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(max(1, n))
    tc = T_CRIT_DF2 if n == 3 else (2.7764451051977987 if n == 5 else 2.0)
    lo, hi = m - tc * se, m + tc * se
    return {
        "n": int(n),
        "mean": round(m, 6),
        "sd": round(sd, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "sig_lt_0": bool(hi < 0.0),
        "sig_gt_0": bool(lo > 0.0),
        "values": [round(float(x), 6) for x in arr],
    }


def _paired_boot_diff_ci(a_vec: np.ndarray, b_vec: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    d = np.asarray(a_vec, dtype=np.float64) - np.asarray(b_vec, dtype=np.float64)
    n = len(d)
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    se = float(np.std(boots, ddof=1))
    return {
        "n_items": int(n),
        "obs": round(obs, 5),
        "se_boot": round(se, 5),
        "mde_80pct_alpha05": round(2.8 * se, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _paired_boot_slope_diff_ci(a_nvf, b_nvf, a_fvn, b_fvn, seed: int, n_boot: int = 10000) -> dict:
    dn = np.asarray(a_nvf, dtype=np.float64) - np.asarray(b_nvf, dtype=np.float64)
    df = np.asarray(a_fvn, dtype=np.float64) - np.asarray(b_fvn, dtype=np.float64)
    obs = float(dn.mean() - df.mean())
    rng = np.random.default_rng(seed)
    in_ = rng.integers(0, len(dn), size=(n_boot, len(dn)))
    if_ = rng.integers(0, len(df), size=(n_boot, len(df)))
    boots = dn[in_].mean(axis=1) - df[if_].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"obs": round(obs, 5), "ci95": [round(float(lo), 5), round(float(hi), 5)], "sig_gt_0": bool(lo > 0.0), "sig_lt_0": bool(hi < 0.0)}


def _boot_nll_diff_ci(item_diff_vec: np.ndarray, item_tok: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    d = np.asarray(item_diff_vec, dtype=np.float64)
    t = np.asarray(item_tok, dtype=np.float64)
    keep = t > 0
    d, t = d[keep], t[keep]
    n = len(d)
    obs = float(d.sum() / max(1.0, t.sum()))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].sum(axis=1) / np.maximum(1.0, t[idx].sum(axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n_passages": int(n), "n_tokens": int(t.sum()), "obs": round(obs, 6), "ci95": [round(float(lo), 6), round(float(hi), 6)], "sig_lt_0": bool(hi < 0.0), "sig_gt_0": bool(lo > 0.0)}


class BF16ToggleLoRALinear(nn.Module):
    """Exact rank-r LoRA wrapper supporting bf16 base linear + fp32 LoRA parameters + instant zero-diff toggle."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.r = int(r)
        self.scale = float(alpha) / float(r)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        if self.scale == 0.0:
            return out
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


class TransitionMLP(nn.Module):
    def __init__(self, d_in: int, d_hid: int = 512, d_out: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, d_hid),
            nn.GELU(),
            nn.Linear(d_hid, d_out),
        )

    def forward(self, x):
        return self.net(x)


def _attach_lora_layers(layers, rank: int = 16):
    """Attach LoRA rank-16 to attention output (`o_proj` or `linear_attn.out_proj`) & `mlp.down_proj` on L2..L(N-1)."""
    wrappers, lora_params = [], []
    n_self_attn = n_lin_attn = n_mlp = 0
    for li in range(2, len(layers)):
        layer = layers[li]
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "o_proj"):
            w = BF16ToggleLoRALinear(layer.self_attn.o_proj, r=rank, alpha=float(rank))
            layer.self_attn.o_proj = w
            wrappers.append((f"L{li}.self_attn.o_proj", layer.self_attn, "o_proj", w))
            lora_params.extend([w.lora_A, w.lora_B])
            n_self_attn += 1
        elif hasattr(layer, "linear_attn") and hasattr(layer.linear_attn, "out_proj"):
            w = BF16ToggleLoRALinear(layer.linear_attn.out_proj, r=rank, alpha=float(rank))
            layer.linear_attn.out_proj = w
            wrappers.append((f"L{li}.linear_attn.out_proj", layer.linear_attn, "out_proj", w))
            lora_params.extend([w.lora_A, w.lora_B])
            n_lin_attn += 1
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "down_proj"):
            w = BF16ToggleLoRALinear(layer.mlp.down_proj, r=rank, alpha=float(rank))
            layer.mlp.down_proj = w
            wrappers.append((f"L{li}.mlp.down_proj", layer.mlp, "down_proj", w))
            lora_params.extend([w.lora_A, w.lora_B])
            n_mlp += 1
    return wrappers, lora_params, {"self_attn_o_proj": n_self_attn, "linear_attn_out_proj": n_lin_attn, "mlp_down_proj": n_mlp}


def _detach_lora_layers(wrappers):
    for _, parent, attr, w in wrappers:
        setattr(parent, attr, w.base)


def _realign_training_passages_by_char_offset(t_npz: dict, tok_ref, tok_stu, student_key: str) -> tuple[list, dict]:
    """Re-tokenize the 4,907 public training passages into `tok_stu` with native BOS and map all 32,107
    reference read points via exact character end offsets. Returns list of `(stu_ids, stu_pts, tgt_rows)`."""
    native_bos, bos_id, _, _, _ = PB._detect_native_bos_85(tok_stu)
    ids_f, ids_o = t_npz["tr_ids_flat"], t_npz["tr_ids_off"]
    pts_f, pts_o = t_npz["tr_pts_flat"], t_npz["tr_pts_off"]
    n_pass = len(ids_o) - 1
    n_pts_ref = len(pts_f)
    assert n_pass == 4907 and n_pts_ref == 32107

    passages = []
    exact_matched = 0
    span_matched = 0
    dropped_pts = 0
    all_stu_seqs = []

    for pi in range(n_pass):
        q_ids = ids_f[int(ids_o[pi]) : int(ids_o[pi + 1])].astype(np.int64).tolist()
        p0, p1 = int(pts_o[pi]), int(pts_o[pi + 1])
        q_pts = pts_f[p0:p1].astype(np.int64).tolist()
        full_txt = tok_ref.decode(q_ids, skip_special_tokens=False)
        char_ends = [len(tok_ref.decode(q_ids[: pt + 1], skip_special_tokens=False)) for pt in q_pts]

        enc = tok_stu(full_txt, add_special_tokens=False, return_offsets_mapping=True)
        s_ids = [int(x) for x in enc["input_ids"]]
        offsets = list(enc["offset_mapping"])
        shift = 0
        if native_bos and bos_id is not None:
            s_ids = [int(bos_id)] + s_ids
            shift = 1
        # Enforce max length 512 (matching Item 102)
        if len(s_ids) > 512:
            s_ids = s_ids[:512]
            offsets = offsets[: 512 - shift]
        all_stu_seqs.append(s_ids)

        end_to_tok = {}
        for ti, (cs, ce) in enumerate(offsets):
            if ce > cs:
                end_to_tok[ce] = ti + shift

        s_pts, tgt_rows = [], []
        for local_k, c_end in enumerate(char_ends):
            row_i = p0 + local_k
            if c_end in end_to_tok:
                s_pts.append(end_to_tok[c_end])
                tgt_rows.append(row_i)
                exact_matched += 1
                span_matched += 1
            else:
                found = -1
                for ti, (cs, ce) in enumerate(offsets):
                    if cs < c_end <= ce:
                        found = ti + shift
                        break
                if found >= 0:
                    s_pts.append(found)
                    tgt_rows.append(row_i)
                    span_matched += 1
                else:
                    dropped_pts += 1

        if len(s_ids) >= 8 and len(s_pts) >= 3:
            passages.append((
                np.array(s_ids, dtype=np.int64),
                np.array(s_pts, dtype=np.int64),
                np.array(tgt_rows, dtype=np.int64),
            ))

    bos_audit = PB._check_native_bos_84f_85(student_key, tok_stu, all_stu_seqs)
    align_meta = {
        "n_passages_ref": n_pass,
        "n_passages_usable": len(passages),
        "n_read_points_ref": n_pts_ref,
        "matched_exact_char_end": int(exact_matched),
        "matched_total_vs_32107": int(span_matched),
        "matched_frac": round(float(span_matched / float(n_pts_ref)), 5),
        "dropped_read_points": int(dropped_pts),
        "bos_audit": bos_audit,
    }
    return passages, align_meta


def _encode_native(tok, text: str) -> list[int]:
    native_bos, bos_id, _, _, _ = PB._detect_native_bos_85(tok)
    ids = tok.encode(text, add_special_tokens=False)
    if native_bos and bos_id is not None and (not ids or ids[0] != bos_id):
        ids = [int(bos_id)] + ids
    return ids


def _load_arn_prompts_native(arn_csv: Path, tok, is_chat: bool):
    rows = []
    with arn_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            # Support standard ARN columns
            q = r.get("query_narrative") or r.get("query")
            cat = r.get("category") or r.get("partition")
            # Determine analogy vs distractor
            if "analogy" in r and "distractor" in r:
                a_txt, d_txt = r["analogy"], r["distractor"]
            else:
                lab = str(r.get("label", "")).strip()
                c1, c2 = r["first_choice"], r["second_choice"]
                a_txt, d_txt = (c1, c2) if lab in ("0", "1", "A", "first") and lab != "2" else (c2, c1)
            rows.append({"category": cat, "query": q, "analogy": a_txt, "distractor": d_txt})

    cats = np.array([r["category"] for r in rows])
    raw_pairs, chat_pairs = [], []
    for r in rows:
        p_ab = R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["analogy"], cand_b=r["distractor"])
        p_ba = R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["distractor"], cand_b=r["analogy"])
        raw_pairs.append((_encode_native(tok, p_ab), _encode_native(tok, p_ba)))
        if is_chat:
            def _mk_chat(ptxt):
                msg = [{"role": "user", "content": ptxt.replace("\nAnswer: Option", "\nRespond with only A or B.")}]
                try:
                    cs = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False) + "Option"
                except TypeError:
                    cs = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) + "Option"
                return tok.encode(cs, add_special_tokens=False)
            chat_pairs.append((_mk_chat(p_ab), _mk_chat(p_ba)))
    return cats, raw_pairs, (chat_pairs if is_chat else None)


def _load_storyanalogy_native(sa_json: Path, tok):
    data = json.loads(sa_json.read_text(encoding="utf-8"))
    pairs = []
    for item in data:
        if "choices" in item and "types" in item and "answer" in item:
            choices = item["choices"]
            types = item["types"]
            ans = int(item["answer"])
            assert types[ans] == "target", f"Unexpected StoryAnalogy answer type: {types[ans]}"
            noun_i = [j for j, t in enumerate(types) if t == "noun"][0]
            q = str(item["source"]).strip()
            pos = str(choices[ans]).strip()
            neg = str(choices[noun_i]).strip()
        else:
            q = item["query"]
            pos = item["positive"] if "positive" in item else item["analogy"]
            neg = item["negative"] if "negative" in item else item["distractor"]
        p_ab = R2_PROMPT_TEMPLATE.format(anchor=q, cand_a=pos, cand_b=neg)
        p_ba = R2_PROMPT_TEMPLATE.format(anchor=q, cand_a=neg, cand_b=pos)
        pairs.append((_encode_native(tok, p_ab), _encode_native(tok, p_ba)))
    assert len(pairs) == 360, f"Expected 360 StoryAnalogy pairs, got {len(pairs)}"
    return pairs


@torch.no_grad()
def _check_pad_guard(model, seqs: list, pad_id: int, dev, requested_bs: int) -> tuple[int, dict]:
    """Verify B>1 padding matches B=1 within 1e-2 in bf16; fall back to B=1 if exceeded."""
    if requested_bs <= 1 or len(seqs) < 2:
        return 1, {"triggered": False, "eff_bs": 1, "max_abs_diff": 0.0}
    s0 = seqs[0]
    s1 = next((s for s in seqs[1:20] if len(s) != len(s0)), seqs[1])
    ml = max(len(s0), len(s1))
    inp = torch.full((2, ml), pad_id, dtype=torch.long, device=dev)
    att = torch.zeros((2, ml), dtype=torch.long, device=dev)
    inp[0, : len(s0)] = torch.tensor(s0, dtype=torch.long, device=dev); att[0, : len(s0)] = 1
    inp[1, : len(s1)] = torch.tensor(s1, dtype=torch.long, device=dev); att[1, : len(s1)] = 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg_b = model(input_ids=inp, attention_mask=att, use_cache=False).logits
        lg_0 = model(input_ids=inp[:1, : len(s0)], attention_mask=att[:1, : len(s0)], use_cache=False).logits
        lg_1 = model(input_ids=inp[1:2, : len(s1)], attention_mask=att[1:2, : len(s1)], use_cache=False).logits
    d0 = float((lg_b[0, len(s0) - 1].float() - lg_0[0, -1].float()).abs().max().item())
    d1 = float((lg_b[1, len(s1) - 1].float() - lg_1[0, -1].float()).abs().max().item())
    md = max(d0, d1)
    trig = md > 0.05  # bf16 tolerance (bf16 ULP near logits ~15 is ~0.0625; catches true pad-bleed ~1-5)
    eff_bs = 1 if trig else int(requested_bs)
    return eff_bs, {"triggered": bool(trig), "eff_bs": eff_bs, "max_abs_diff": round(md, 5)}


@torch.no_grad()
def _capture_guard_logits(model, guard_seqs: list, dev) -> list:
    model.eval()
    ref = []
    for sq in guard_seqs:
        inp = torch.tensor([sq], dtype=torch.long, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_ids=inp, use_cache=False).logits[0, -1].float().cpu()
        ref.append(lg)
    return ref


@torch.no_grad()
def _verify_toggle_guard(model, wrappers, orig_scales, guard_seqs, ref_logits, dev, label: str) -> dict:
    model.eval()
    for _, _, _, w in wrappers:
        w.scale = 0.0
    max_off = 0.0
    kl_off_l = []
    for sq, rlg in zip(guard_seqs, ref_logits):
        inp = torch.tensor([sq], dtype=torch.long, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_ids=inp, use_cache=False).logits[0, -1].float().cpu()
        max_off = max(max_off, float((lg - rlg).abs().max().item()))
        p = F.softmax(rlg, dim=-1)
        kl_off_l.append(float((p * (F.log_softmax(rlg, dim=-1) - F.log_softmax(lg, dim=-1))).sum().item()))

    for (_, _, _, w), sc0 in zip(wrappers, orig_scales):
        w.scale = sc0
    kl_on_l = []
    for sq, rlg in zip(guard_seqs, ref_logits):
        inp = torch.tensor([sq], dtype=torch.long, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_ids=inp, use_cache=False).logits[0, -1].float().cpu()
        p = F.softmax(rlg, dim=-1)
        kl_on_l.append(float((p * (F.log_softmax(rlg, dim=-1) - F.log_softmax(lg, dim=-1))).sum().item()))

    kl_off = float(np.mean(kl_off_l))
    kl_on = float(np.mean(kl_on_l))
    ok = (max_off < 1e-4) and (abs(kl_off) < 1e-6) and (kl_on > 0.0)
    tag = "PASS" if ok else "FAIL"
    print(f"[TOGGLE_GUARD {tag}:{label}] off_max_diff={max_off:.2e} | kl_off={kl_off:.2e} | kl_on={kl_on:.6f}", flush=True)
    assert ok, f"Toggle guard failed for {label}"
    return {"verified": ok, "off_max_diff": max_off, "kl_off": kl_off, "kl_on": kl_on}


@torch.no_grad()
def _eval_ab_bf16(model, pairs: list, tok_A: int, tok_B: int, pad_id: int, dev, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    flat = [x for ab, ba in pairs for x in (ab, ba)]
    diffs = np.empty(len(flat), dtype=np.float64)
    order = np.argsort([len(x) for x in flat])
    for st in range(0, len(order), batch_size):
        idxs = order[st : st + batch_size]
        b = [flat[i] for i in idxs]
        ml = max(len(x) for x in b)
        inp = torch.full((len(b), ml), pad_id, dtype=torch.long, device=dev)
        att = torch.zeros((len(b), ml), dtype=torch.long, device=dev)
        lens = []
        for bi, ids in enumerate(b):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            att[bi, : len(ids)] = 1
            lens.append(len(ids) - 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits
        for bi, (oi, lp) in enumerate(zip(idxs, lens)):
            diffs[oi] = float(lg[bi, lp, tok_A].float().item() - lg[bi, lp, tok_B].float().item())
        del inp, att, lg
    ab = diffs[0::2]
    ba = diffs[1::2]
    margins = 0.5 * (ab - ba)
    hits = (margins > 0.0).astype(np.float64)
    return margins, hits


@torch.no_grad()
def _eval_nll_bf16(model, seqs: list, start_pos_list: list, pad_id: int, dev, batch_size: int) -> dict:
    model.eval()
    n = len(seqs)
    nT = len(T_GRID)
    item_nll = np.zeros((n, nT), dtype=np.float64)
    item_tok = np.zeros(n, dtype=np.int64)
    for st in range(0, n, batch_size):
        b = seqs[st : st + batch_size]
        ml = max(len(x) for x in b)
        inp = torch.full((len(b), ml), pad_id, dtype=torch.long, device=dev)
        att = torch.zeros((len(b), ml), dtype=torch.long, device=dev)
        for bi, ids in enumerate(b):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            att[bi, : len(ids)] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits
        for bi, ids in enumerate(b):
            gi = st + bi
            L = len(ids)
            fp = int(start_pos_list[gi]) if start_pos_list is not None else 0
            L_sc = max(0, (L - 1) - fp)
            if L_sc <= 0:
                continue
            lg = logits[bi, fp : L - 1].float()
            tgt = inp[bi, fp + 1 : L]
            tgt_lg = lg.gather(1, tgt.unsqueeze(1)).squeeze(1)
            item_tok[gi] = L_sc
            for ti, T in enumerate(T_GRID):
                invT = 1.0 / T
                item_nll[gi, ti] = float((torch.logsumexp(lg * invT, dim=-1) - tgt_lg * invT).sum().item())
        del logits, inp, att
    folds = np.array([i % 2 for i in range(n)], dtype=np.int32)
    cv2_sums = np.zeros(n, dtype=np.float64)
    for f in (0, 1):
        tr_m = folds != f
        ti = int(np.argmin(item_nll[tr_m].sum(axis=0) / max(1, int(item_tok[tr_m].sum()))))
        cv2_sums[folds == f] = item_nll[folds == f, ti]
    tot_tok = int(item_tok.sum())
    return {
        "n_tokens": tot_tok,
        "nll_cv2": round(float(cv2_sums.sum() / max(1, tot_tok)), 6),
        "nll_raw": round(float(item_nll[:, T1_IDX].sum() / max(1, tot_tok)), 6),
        "item_cv2_sum": cv2_sums,
        "item_tok": item_tok,
    }


def _train_one_seed_bf16(model, layers, d_model: int, passages: list, t_npz: dict, arm: str, seed: int, pad_id: int, dev, grad_ckpt: bool):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    d2li = {d: PB._depth_to_layer_idx(len(layers), d) for d in DEPTHS}

    for prm in model.parameters():
        prm.requires_grad_(False)
    wrappers, lora_params, mod_counts = _attach_lora_layers(layers, rank=16)

    # Build standardized Gemma T1 / T1s targets (exact Item 102 convention)
    is_shuf = arm.endswith("s")
    jpl_tgts = {}
    for dep in DEPTHS:
        raw = t_npz[f"T1_gemma_{dep}_tr"].astype(np.float32)
        am = (raw - raw.mean(axis=0, keepdims=True)) / (raw.std(axis=0, keepdims=True) + 1e-6)
        if is_shuf:
            perm = np.random.default_rng(seed + dep + 500).permutation(len(am))
            am = am[perm]
        jpl_tgts[dep] = am

    jpl_mlps = {dep: TransitionMLP(d_in=d_model, d_hid=512, d_out=256).to(dev) for dep in DEPTHS}

    # Exact Item 102 pre-warm (240 passages, 250 AdamW steps lr=2.5e-3, adapters OFF, then FROZEN!)
    for _, _, _, w in wrappers:
        w.scale = 0.0
    sub_idx = np.random.default_rng(seed + 888).choice(len(passages), size=min(240, len(passages)), replace=False)
    pw_dh = {d: [] for d in DEPTHS}
    pw_dz = {d: [] for d in DEPTHS}
    cap = {}
    hks = [
        layers[d2li[d]].register_forward_hook(lambda _m, _i, out, idx=d2li[d]: cap.__setitem__(idx, (out[0] if isinstance(out, tuple) else out).detach()))
        for d in DEPTHS
    ]
    model.eval()
    try:
        with torch.no_grad():
            for st in range(0, len(sub_idx), 8):
                chunk = [passages[int(i)] for i in sub_idx[st : st + 8]]
                ml = max(len(x[0]) for x in chunk)
                inp = torch.full((len(chunk), ml), pad_id, dtype=torch.long, device=dev)
                att = torch.zeros((len(chunk), ml), dtype=torch.long, device=dev)
                for bi, (s_ids, _, _) in enumerate(chunk):
                    inp[bi, : len(s_ids)] = torch.from_numpy(s_ids).to(dev)
                    att[bi, : len(s_ids)] = 1
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    PB._forward_hidden_only(model, inp, att)
                for dep in DEPTHS:
                    li = d2li[dep]
                    for bi, (_, s_pts, t_rows) in enumerate(chunk):
                        hs = cap[li][bi, s_pts, :].float()
                        zs = torch.from_numpy(jpl_tgts[dep][t_rows]).to(dev)
                        pw_dh[dep].append(hs[1:] - hs[:-1])
                        pw_dz[dep].append(zs[1:] - zs[:-1])
                cap.clear()
                del inp, att
    finally:
        for hk in hks:
            hk.remove()

    pw_opt = torch.optim.AdamW([p for m in jpl_mlps.values() for p in m.parameters()], lr=2.5e-3, weight_decay=0.01)
    prewarm_cos = {}
    for dep in DEPTHS:
        X_pw = torch.cat(pw_dh[dep], dim=0)
        Y_pw = torch.cat(pw_dz[dep], dim=0)
        for _ in range(250):
            ii = torch.randint(0, len(X_pw), (min(256, len(X_pw)),), device=dev)
            pr = jpl_mlps[dep](X_pw[ii])
            l_pw = (1.0 - F.cosine_similarity(pr, Y_pw[ii], dim=-1).mean()) + F.mse_loss(F.normalize(pr, dim=-1), F.normalize(Y_pw[ii], dim=-1))
            pw_opt.zero_grad()
            l_pw.backward()
            pw_opt.step()
        with torch.no_grad():
            prewarm_cos[f"d{dep}"] = round(float(F.cosine_similarity(jpl_mlps[dep](X_pw), Y_pw, dim=-1).mean().item()), 5)
        jpl_mlps[dep].eval()
        for prm in jpl_mlps[dep].parameters():
            prm.requires_grad_(False)
    del pw_dh, pw_dz, pw_opt
    torch.cuda.empty_cache()

    # Re-enable adapters and train LoRA (exact Item 102 120c x4: 240 steps, warmup 32, lr=1.5e-4, jpl_w=0.40)
    for _, _, _, w in wrappers:
        w.scale = 1.0
    if grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    opt = torch.optim.AdamW(lora_params, lr=1.5e-4, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed)
    j_perm = rng.permutation(len(passages))
    j_cur = 0
    loss_step0 = loss_final = None

    try:
        model.train()
        for step in range(STEPS_X4):
            frac = step / max(1, STEPS_X4 - 1)
            lr_mul = min(1.0, (step + 1) / float(WARMUP_X4)) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = 1.5e-4 * lr_mul
            opt.zero_grad(set_to_none=True)

            batch = []
            while len(batch) < 4:
                if j_cur >= len(j_perm):
                    j_perm, j_cur = rng.permutation(len(passages)), 0
                batch.append(passages[int(j_perm[j_cur])])
                j_cur += 1

            ml = max(len(x[0]) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
            for bi, (s_ids, _, _) in enumerate(batch):
                inp[bi, : len(s_ids)] = torch.from_numpy(s_ids).to(dev)
                att[bi, : len(s_ids)] = 1

            cap = {}
            hks = [
                layers[d2li[dep]].register_forward_hook(lambda _m, _i, out, idx=d2li[dep]: cap.__setitem__(idx, out[0] if isinstance(out, tuple) else out))
                for dep in DEPTHS
            ]
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    PB._forward_hidden_only(model, inp, att)
                loss = inp.new_tensor(0.0, dtype=torch.float32)
                for dep in DEPTHS:
                    li = d2li[dep]
                    dh = torch.cat([cap[li][bi, s_pts, :].float()[1:] - cap[li][bi, s_pts, :].float()[:-1] for bi, (_, s_pts, _) in enumerate(batch)], dim=0)
                    dz = torch.cat([torch.from_numpy(jpl_tgts[dep][t_rows]).to(dev)[1:] - torch.from_numpy(jpl_tgts[dep][t_rows]).to(dev)[:-1] for _, _, t_rows in batch], dim=0)
                    pred = jpl_mlps[dep](dh)
                    loss = loss + (
                        (1.0 - F.cosine_similarity(pred, dz, dim=-1).mean())
                        + F.mse_loss(F.normalize(pred, dim=-1), F.normalize(dz, dim=-1))
                    ) / float(len(DEPTHS))
                lval = float(loss.item())
                (0.40 * loss).backward()
            finally:
                for hk in hks:
                    hk.remove()
            del inp, att, cap

            if step == 0:
                loss_step0 = round(lval, 6)
            loss_final = round(lval, 6)
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()

        if grad_ckpt and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()

        state, fro_sq = {}, 0.0
        for tag, _, _, w in wrappers:
            with torch.no_grad():
                dw = ((w.lora_B @ w.lora_A) * w.scale).detach().float()
                fro_sq += float(torch.linalg.matrix_norm(dw).item() ** 2)
                state[tag] = {
                    "lora_A": w.lora_A.detach().cpu().clone(),
                    "lora_B": w.lora_B.detach().cpu().clone(),
                    "scale": float(w.scale),
                }
        diag = {
            "arm": arm, "seed": int(seed), "steps": STEPS_X4, "warmup_steps": WARMUP_X4,
            "depth_to_layer_idx": {str(k): int(v) for k, v in d2li.items()},
            "lora_module_counts": mod_counts,
            "prewarm_cos": prewarm_cos,
            "loss_step0": loss_step0, "loss_final": loss_final,
            "fro": round(math.sqrt(fro_sq), 5),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        return wrappers, state, diag
    except Exception:
        _detach_lora_layers(wrappers)
        raise
    finally:
        del jpl_mlps, opt
        gc.collect()
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", type=str, required=True, choices=tuple(STUDENT_CONFIGS.keys()))
    ap.add_argument("--targets-npz", type=Path, required=True)
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--storyanalogy-json", type=Path, required=True)
    ap.add_argument("--eval-donors-npz", type=Path, required=True, help="test_s_frozen_donors_22_30_50.npz for wm/fl text decoding")
    ap.add_argument("--brand-new-jsonl", type=Path, required=True)
    ap.add_argument("--code-npz", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--batch-size-ab", type=int, default=16)
    ap.add_argument("--batch-size-nll", type=int, default=4)
    ap.add_argument("--grad-ckpt", action="store_true")
    args = ap.parse_args()

    t0_all = time.time()
    cfg = STUDENT_CONFIGS[args.student]
    stag = cfg["stage_tag"]
    is_chat = cfg["is_chat"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "adapters").mkdir(parents=True, exist_ok=True)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    t_sha = _sha256_file(args.targets_npz)
    assert t_sha == EXPECTED_TARGETS_SHA, f"Targets SHA mismatch: {t_sha}"
    t_npz = dict(np.load(args.targets_npz, allow_pickle=True))

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    tok_ref = AutoTokenizer.from_pretrained(REF_TOKENIZER_ID, token=hf_token)
    print(f"[{stag}] loading student={args.student} repo={cfg['hf_id']} grad_ckpt={args.grad_ckpt}", flush=True)
    model, tok, rev_sha = PB._load_model_bf16(cfg["hf_id"], hf_token=hf_token)
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id)
    layers, emb_layer = PB._find_decoder_layers_and_embed(model)
    d_model = int(emb_layer.weight.shape[1])

    # Verified single-token A/B IDs after "Answer: Option"
    ids_p = tok.encode("Answer: Option", add_special_tokens=False)
    ids_pA = tok.encode("Answer: Option A", add_special_tokens=False)
    ids_pB = tok.encode("Answer: Option B", add_special_tokens=False)
    assert len(ids_pA) == len(ids_p) + 1 and len(ids_pB) == len(ids_p) + 1
    tok_A, tok_B = int(ids_pA[-1]), int(ids_pB[-1])

    # Re-align 4,907 training passages & 32,107 read points to student tokenizer with native BOS
    passages, align_meta = _realign_training_passages_by_char_offset(t_npz, tok_ref, tok, args.student)
    print(f"[{stag}] char_realign matched={align_meta['matched_total_vs_32107']}/32107 (exact={align_meta['matched_exact_char_end']}) bos={align_meta['bos_audit']['native_bos_status']}", flush=True)

    # Load ARN, StoryAnalogy & NLL evals in student's native tokenizer & BOS
    arn_cats, arn_raw_pairs, arn_chat_pairs = _load_arn_prompts_native(args.arn_csv, tok, is_chat)
    sa_pairs = _load_storyanalogy_native(args.storyanalogy_json, tok)
    masks = {p: (arn_cats == p) for p in PARTITIONS}

    dt = np.load(args.eval_donors_npz, allow_pickle=True)
    wm_f, wm_o = dt["wm_ev_ids_flat"], dt["wm_ev_ids_off"]
    wm_seqs = [_encode_native(tok, tok_ref.decode(wm_f[int(wm_o[i]) : int(wm_o[i + 1])].astype(np.int64)[:512].tolist()))[:512] for i in range(len(wm_o) - 1)]
    lg_f, lg_o = dt["lg_ev_ids_flat"], dt["lg_ev_ids_off"]
    fl_seqs = [_encode_native(tok, tok_ref.decode(lg_f[int(lg_o[i]) : int(lg_o[i + 1])].astype(np.int64)[:512].tolist()))[:512] for i in range(len(lg_o) - 1)]
    bn_rows = [json.loads(l) for l in args.brand_new_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    bn_seqs = [_encode_native(tok, r["text"])[:512] for r in bn_rows]
    dc = np.load(args.code_npz, allow_pickle=True)
    cf, co = dc["ev_ids_flat"], dc["ev_ids_off"]
    code_seqs = [_encode_native(tok, tok_ref.decode(cf[int(co[i]) : int(co[i + 1])].astype(np.int64)[:512].tolist()))[:512] for i in range(len(co) - 1)]

    # PAD_GUARD check in bf16
    eff_bs_ab, pg_ab = _check_pad_guard(model, [p[0] for p in arn_raw_pairs[:20]], pad_id, dev, args.batch_size_ab)
    eff_bs_nll, pg_nll = _check_pad_guard(model, wm_seqs[:20], pad_id, dev, args.batch_size_nll)
    print(f"[{stag}] PAD_GUARD ab={pg_ab} nll={pg_nll}", flush=True)

    guard_seqs = wm_seqs[:4]
    ref_guard_logits = _capture_guard_logits(model, guard_seqs, dev)

    def _eval_all():
        res = {
            "wm380": _eval_nll_bf16(model, wm_seqs, None, pad_id, dev, eff_bs_nll),
            "fl295": _eval_nll_bf16(model, fl_seqs, None, pad_id, dev, eff_bs_nll),
            "brand_new": _eval_nll_bf16(model, bn_seqs, None, pad_id, dev, eff_bs_nll),
            "code_eval": _eval_nll_bf16(model, code_seqs, None, pad_id, dev, eff_bs_nll),
        }
        sm, sh = _eval_ab_bf16(model, sa_pairs, tok_A, tok_B, pad_id, dev, eff_bs_ab)
        rm, rh = _eval_ab_bf16(model, arn_raw_pairs, tok_A, tok_B, pad_id, dev, eff_bs_ab)
        res["storyanalogy"] = {"hit": sh, "margin": sm}
        res["arn_raw"] = {"hit": rh, "margin": rm}
        if is_chat and arn_chat_pairs is not None:
            cm, ch = _eval_ab_bf16(model, arn_chat_pairs, tok_A, tok_B, pad_id, dev, eff_bs_ab)
            res["arn_chat"] = {"hit": ch, "margin": cm}
        return res

    base_ev = _eval_all()
    base_ref = {
        "wm380_cv2": base_ev["wm380"]["nll_cv2"],
        "fl295_cv2": base_ev["fl295"]["nll_cv2"],
        "brand_new_cv2": base_ev["brand_new"]["nll_cv2"],
        "code_eval_cv2": base_ev["code_eval"]["nll_cv2"],
        "storyanalogy_acc": round(float(base_ev["storyanalogy"]["hit"].mean()), 5),
        "storyanalogy_margin": round(float(base_ev["storyanalogy"]["margin"].mean()), 5),
    }
    fmts = ("arn_raw", "arn_chat") if is_chat else ("arn_raw",)
    for fmt in fmts:
        hv = base_ev[fmt]["hit"]
        base_ref[fmt] = {
            **{p: round(float(hv[masks[p]].mean()), 5) for p in PARTITIONS},
            "total": round(float(hv.mean()), 5),
            "surface_slope": round(float(hv[masks["near_vs_far"]].mean() - hv[masks["far_vs_near"]].mean()), 5),
        }
    print(f"[{stag}] base {args.student} raw_tot={base_ref['arn_raw']['total']:.4f} SA={base_ref['storyanalogy_acc']:.4f} wm380={base_ref['wm380_cv2']:.4f}", flush=True)

    hits_cache = {"arn_cats": arn_cats, "base__sa_hit": base_ev["storyanalogy"]["hit"].astype(np.uint8), "base__sa_margin": base_ev["storyanalogy"]["margin"].astype(np.float32)}
    for fmt in fmts:
        hits_cache[f"base__{fmt}_hit"] = base_ev[fmt]["hit"].astype(np.uint8)
        hits_cache[f"base__{fmt}_margin"] = base_ev[fmt]["margin"].astype(np.float32)

    arm_evals, arm_diags, arm_summaries = {}, {}, {}
    for arm in ("T1", "T1s"):
        arm_evals[arm], arm_diags[arm] = [], []
        for sd in SEEDS:
            wrappers, state, dg = _train_one_seed_bf16(model, layers, d_model, passages, t_npz, arm, sd, pad_id, dev, args.grad_ckpt)
            try:
                orig_scales = [float(w.scale) for _, _, _, w in wrappers]
                tg = _verify_toggle_guard(model, wrappers, orig_scales, guard_seqs, ref_guard_logits, dev, label=f"{stag}:{args.student}_{arm}_s{sd}")
                ev = _eval_all()
                dg["kl_on"] = round(float(tg["kl_on"]), 6)
                dg["kl_off"] = round(float(tg["kl_off"]), 6)
                dg["off_max_diff"] = float(tg["off_max_diff"])
                dg["toggle_verified"] = bool(tg["verified"])
                torch.save(state, args.out_dir / "adapters" / f"{args.student}_x4_{arm}_s{sd}.pt")
                (args.out_dir / "adapters" / f"{args.student}_x4_{arm}_s{sd}.json").write_text(json.dumps(dg, indent=2) + "\n", encoding="utf-8")
            finally:
                _detach_lora_layers(wrappers)
                del wrappers, state
                gc.collect()
                torch.cuda.empty_cache()
            arm_evals[arm].append(ev)
            arm_diags[arm].append(dg)

        evs, dgs = arm_evals[arm], arm_diags[arm]
        s_rec = {
            "fro": _seed_t_ci([d["fro"] for d in dgs]),
            "kl_on": _seed_t_ci([d["kl_on"] for d in dgs]),
            "toggle_guards_all_passed": all(bool(d["toggle_verified"]) for d in dgs),
            "per_seed_fro_kl": [{"seed": d["seed"], "fro": d["fro"], "kl_on": d["kl_on"]} for d in dgs],
            "nll_damage_vs_base": {},
        }
        for nkey in ("wm380", "fl295", "brand_new", "code_eval"):
            bs = base_ev[nkey]
            sd_d = [e[nkey]["nll_cv2"] - bs["nll_cv2"] for e in evs]
            mi_d = np.mean([e[nkey]["item_cv2_sum"] - bs["item_cv2_sum"] for e in evs], axis=0)
            s_rec["nll_damage_vs_base"][nkey] = {
                "seed_t_ci": _seed_t_ci(sd_d),
                "passage_boot_ci": _boot_nll_diff_ci(mi_d, bs["item_tok"], _det_seed(f"142bc|{args.student}|{arm}|{nkey}")),
            }
        sa_h = np.stack([e["storyanalogy"]["hit"] for e in evs], axis=0)
        sa_m = np.stack([e["storyanalogy"]["margin"] for e in evs], axis=0)
        hits_cache[f"{arm}__sa_hit"] = sa_h.astype(np.uint8)
        hits_cache[f"{arm}__sa_margin"] = sa_m.astype(np.float32)
        s_rec["storyanalogy"] = {
            "acc_seed_t": _seed_t_ci([float(sa_h[i].mean()) for i in range(len(SEEDS))]),
            "margin_seed_t": _seed_t_ci([float(sa_m[i].mean()) for i in range(len(SEEDS))]),
            "delta_vs_base_item_boot": _paired_boot_diff_ci(sa_h.mean(axis=0), base_ev["storyanalogy"]["hit"], _det_seed(f"142bc|{args.student}|{arm}|sa")),
        }
        for fmt in fmts:
            h_arr = np.stack([e[fmt]["hit"] for e in evs], axis=0)
            m_arr = np.stack([e[fmt]["margin"] for e in evs], axis=0)
            bh = base_ev[fmt]["hit"]
            hits_cache[f"{arm}__{fmt}_hit"] = h_arr.astype(np.uint8)
            hits_cache[f"{arm}__{fmt}_margin"] = m_arr.astype(np.float32)
            mi_h = h_arr.mean(axis=0)
            f_rec = {}
            for pname in PARTITIONS:
                mk = masks[pname]
                sv = [float(h_arr[i, mk].mean()) for i in range(len(SEEDS))]
                f_rec[pname] = {
                    "acc_seed_t": _seed_t_ci(sv),
                    "delta_vs_base_seed_t": _seed_t_ci([v - float(bh[mk].mean()) for v in sv]),
                    "delta_vs_base_item_boot": _paired_boot_diff_ci(mi_h[mk], bh[mk], _det_seed(f"142bc|{args.student}|{arm}|{fmt}|{pname}")),
                }
            tv = [float(h_arr[i].mean()) for i in range(len(SEEDS))]
            f_rec["total"] = {
                "acc_seed_t": _seed_t_ci(tv),
                "delta_vs_base_seed_t": _seed_t_ci([v - float(bh.mean()) for v in tv]),
                "delta_vs_base_item_boot": _paired_boot_diff_ci(mi_h, bh, _det_seed(f"142bc|{args.student}|{arm}|{fmt}|total")),
            }
            slp_v = [float(h_arr[i, masks["near_vs_far"]].mean() - h_arr[i, masks["far_vs_near"]].mean()) for i in range(len(SEEDS))]
            b_slp = float(bh[masks["near_vs_far"]].mean() - bh[masks["far_vs_near"]].mean())
            f_rec["surface_slope"] = {
                "slope_seed_t": _seed_t_ci(slp_v),
                "delta_vs_base_seed_t": _seed_t_ci([v - b_slp for v in slp_v]),
                "delta_vs_base_item_boot": _paired_boot_slope_diff_ci(
                    mi_h[masks["near_vs_far"]], bh[masks["near_vs_far"]],
                    mi_h[masks["far_vs_near"]], bh[masks["far_vs_near"]],
                    _det_seed(f"142bc|{args.student}|{arm}|{fmt}|slope"),
                ),
            }
            s_rec[fmt] = f_rec
        arm_summaries[arm] = s_rec

    reading = {}
    for fmt in fmts:
        t1_a = np.stack([e[fmt]["hit"] for e in arm_evals["T1"]], axis=0)
        t1s_a = np.stack([e[fmt]["hit"] for e in arm_evals["T1s"]], axis=0)
        st_ci = _seed_t_ci([float(t1_a[i].mean() - t1s_a[i].mean()) for i in range(len(SEEDS))])
        bt_ci = _paired_boot_diff_ci(t1_a.mean(axis=0), t1s_a.mean(axis=0), _det_seed(f"142bc|rr|{args.student}|{fmt}"))
        reading[fmt] = {
            "T1_minus_T1s_total": {
                "seed_t_ci": st_ci, "item_boot_ci": bt_ci,
                "gemma_specific_gain_both_cis_gt_0": bool(st_ci["sig_gt_0"] and bt_ci["sig_gt_0"]),
            },
            "T1_minus_untouched_total": {
                "seed_t_ci": arm_summaries["T1"][fmt]["total"]["delta_vs_base_seed_t"],
                "item_boot_ci": arm_summaries["T1"][fmt]["total"]["delta_vs_base_item_boot"],
            },
        }
    rr = reading["arn_raw"]["T1_minus_T1s_total"]
    print(
        f"[{stag}] DONE {args.student} | T1_raw_tot={arm_summaries['T1']['arn_raw']['total']['acc_seed_t']['mean']:.4f} "
        f"(vs_base={arm_summaries['T1']['arn_raw']['total']['delta_vs_base_item_boot']['obs']:+.4f}) "
        f"T1-T1s={rr['item_boot_ci']['obs']:+.4f} boot={rr['item_boot_ci']['ci95']} "
        f"gemma_gain={rr['gemma_specific_gain_both_cis_gt_0']}",
        flush=True,
    )

    np.savez_compressed(args.out_dir / f"item142_{args.student}_hits_local.npz", **hits_cache)
    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "item": f"Item 142 Stage B/C — {args.student} ({cfg['hf_id']}, bf16, x4, seeds 101-103, Direct Precision-Matched Scoring)",
        "sign_convention_nll": "arm_minus_base_cv2_NLL_negative_is_better",
        "zero_arn_text_stored": True,
        "student_key": args.student,
        "hf_id": cfg["hf_id"],
        "hf_revision_sha": rev_sha,
        "precision": "bfloat16_base_fp32_lora",
        "targets_sha256": t_sha,
        "script_sha256": script_sha,
        "char_offset_realignment": align_meta,
        "pad_guard": {"ab": pg_ab, "nll": pg_nll},
        "base_reference": base_ref,
        "arms": arm_summaries,
        "reading_rule_total": reading,
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[{stag}] ALL_DONE student={args.student} out={args.out_json.name} elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
