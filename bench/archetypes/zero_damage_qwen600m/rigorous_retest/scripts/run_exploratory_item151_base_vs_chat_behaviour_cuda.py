#!/usr/bin/env python3
"""
Exploratory Item 151 (Author Addition, 2026-11-30 22:05 PT) — Base vs Chat Behaviour
on ARN (all 4 partitions, 1,095 items) and StoryAnalogy (360 items), Evaluation Only (G4 `partb1`, BF16).

STATUS: EXPLORATORY_UNREGISTERED (Pre-committed BEFORE running; evaluation only; zero ARN/StoryAnalogy text
stored in repo/JSON/logs; stdout emits allow-listed `[ITEM151 ...]` lines only; `84f/85` native BOS +
identical raw-token verification across every base/chat pair; never requests access to any gated model).

Protocol (Points 1-4):
  1. Models: the 6 open base/chat pairs of Item 114 / 133z:
       - `gemma4_31b`:  `google/gemma-4-31B` vs `google/gemma-4-31B-it`
       - `gemma4_e4b`:  `google/gemma-4-E4B` vs `google/gemma-4-E4B-it`
       - `qwen35_9b`:   `Qwen/Qwen3.5-9B-Base` vs `Qwen/Qwen3.5-9B`
       - `qwen3_06b`:   `Qwen/Qwen3-0.6B-Base` vs `Qwen/Qwen3-0.6B`
       - `mistral7b`:   `mistralai/Mistral-7B-v0.3` vs `mistralai/Mistral-7B-Instruct-v0.3`
       - `olmo3_7b`:    `allenai/Olmo-3-1025-7B` vs `allenai/Olmo-3-7B-Instruct`
     Plus `llama31_8b` (`meta-llama/Llama-3.1-8B` vs `meta-llama/Llama-3.1-8B-Instruct`) ONLY if already
     accessible with the existing read-only token/cache (never requests access; skips cleanly if gated/absent).
  2. Tasks: ARN (1,095 items across all 4 partitions: `far_vs_near`, `near_vs_far`, `far_vs_far`,
     `near_vs_near`, `total`, `surface_slope = near_vs_far - far_vs_near`) and StoryAnalogy (360 items),
     forced choice, both option orders (`AB` and `BA`), order-averaged margin and accuracy.
     Raw format uses native BOS identically for base and chat alike (asserting exact raw token-ID equality
     between base and chat on probe items so the pair differs ONLY in weights). Chat models are also
     scored in their native chat format (`enable_thinking=False` when supported) as a second row.
  3. Per-pair contrasts (`base_raw - chat_raw` primary; plus `base_raw - chat_chat` and `chat_chat - chat_raw`),
     with 10,000-draw paired item-bootstrap 95% CIs on:
       total accuracy, far_vs_near, near_vs_far, far_vs_far, near_vs_near, surface_slope,
       StoryAnalogy accuracy & margin, and P(A) position bias per order (`P(A|AB)`, `P(A|BA)`, overall `P(A)`).
  4. Descriptive reading (on the 6 open pairs, primary `base_raw - chat_raw` surface slope):
       - `"base less surface-driven"` iff surface_slope(base - chat) CI < 0 in `gemma4_31b` AND >= 4 of the 5 other open pairs.
       - `"chat less surface-driven"` iff surface_slope(base - chat) CI > 0 in `gemma4_31b` AND >= 4 of the 5 other open pairs.
       - Otherwise `"mixed"`. (`llama31_8b` reported alongside when available.)
"""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

PARTITIONS = ("far_vs_near", "near_vs_far", "far_vs_far", "near_vs_near")

OPEN_PAIRS_6 = [
    ("gemma4_31b", "google/gemma-4-31B", "google/gemma-4-31B-it", 4),
    ("gemma4_e4b", "google/gemma-4-E4B", "google/gemma-4-E4B-it", 8),
    ("qwen35_9b",  "Qwen/Qwen3.5-9B-Base", "Qwen/Qwen3.5-9B", 8),
    ("qwen3_06b",  "Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-0.6B", 32),
    ("mistral7b",  "mistralai/Mistral-7B-v0.3", "mistralai/Mistral-7B-Instruct-v0.3", 8),
    ("olmo3_7b",   "allenai/Olmo-3-1025-7B", "allenai/Olmo-3-7B-Instruct", 8),
]
OPTIONAL_LLAMA_PAIR = ("llama31_8b", "meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct", 8)

R2_PROMPT_TEMPLATE = (
    "Read the reference passage and the two candidate passages below. "
    "Which candidate shares the same underlying structure or pattern as the reference passage, "
    "Option A or Option B?\n\n"
    "Reference: {anchor}\n\n"
    "Option A: {cand_a}\n\n"
    "Option B: {cand_b}\n\n"
    "Answer: Option"
)


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _atomic_write_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _boot_mean_ci(vals: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    v = np.asarray(vals, dtype=np.float64)
    n = len(v)
    obs = float(v.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bs = v[idx].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {
        "n": int(n),
        "mean": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
    }


def _paired_boot_diff_ci(a: np.ndarray, b: np.ndarray, seed: int, n_boot: int = 10000) -> dict:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return _boot_mean_ci(d, seed, n_boot=n_boot)


def _paired_boot_slope_diff_ci(
    a_nvf: np.ndarray, b_nvf: np.ndarray, a_fvn: np.ndarray, b_fvn: np.ndarray, seed: int, n_boot: int = 10000
) -> dict:
    d_nvf = np.asarray(a_nvf, dtype=np.float64) - np.asarray(b_nvf, dtype=np.float64)
    d_fvn = np.asarray(a_fvn, dtype=np.float64) - np.asarray(b_fvn, dtype=np.float64)
    obs = float(d_nvf.mean() - d_fvn.mean())
    rng = np.random.default_rng(seed)
    i1 = rng.integers(0, len(d_nvf), size=(n_boot, len(d_nvf)))
    i2 = rng.integers(0, len(d_fvn), size=(n_boot, len(d_fvn)))
    bs = d_nvf[i1].mean(axis=1) - d_fvn[i2].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {
        "mean": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
    }


def _load_arn_rows(arn_csv: Path) -> list[dict]:
    rows = []
    with arn_csv.open("r", encoding="utf-8", newline="") as f:
        for idx, r in enumerate(csv.DictReader(f)):
            q = r.get("query") or r.get("Query") or r.get("query_narrative") or ""
            a = r.get("analogy") or r.get("Analogy") or r.get("analogy_narrative") or ""
            d = r.get("distractor") or r.get("Distractor") or r.get("distractor_narrative") or ""
            cat = r.get("category") or r.get("Category") or ""
            if not cat:
                q_dom = (r.get("query_domain") or "").strip().lower()
                a_dom = (r.get("analogy_domain") or "").strip().lower()
                d_dom = (r.get("distractor_domain") or "").strip().lower()
                cat = f"{'near' if (a_dom and a_dom == q_dom) else 'far'}_vs_{'near' if (d_dom and d_dom == q_dom) else 'far'}"
            rows.append({"idx": idx, "query": q.strip(), "analogy": a.strip(), "distractor": d.strip(), "category": cat})
    return rows


def _load_storyanalogy_rows(sa_json: Path) -> list[dict]:
    raw = json.loads(sa_json.read_text(encoding="utf-8"))
    out = []
    for row in raw:
        choices = row["choices"]
        types = row["types"]
        ans = int(row["answer"])
        assert types[ans] == "target"
        noun_i = [j for j, t in enumerate(types) if t == "noun"][0]
        out.append({
            "query": str(row["source"]).strip(),
            "analogy": str(choices[ans]).strip(),
            "distractor": str(choices[noun_i]).strip(),
        })
    return out


def _detect_native_bos_pair(tok_base, tok_chat, pair_key: str) -> tuple[bool, int | None]:
    """Determine shared native BOS policy for a base/chat pair so raw prompts are 100% identical in token IDs."""
    def _one(tok):
        bos_id = getattr(tok, "bos_token_id", None)
        eos_id = getattr(tok, "eos_token_id", None)
        bos_eq_eos = (bos_id is not None) and (bos_id in eos_id if isinstance(eos_id, (list, tuple)) else bos_id == eos_id)
        p_def = tok.encode("Hello world.", add_special_tokens=True)
        enc_bos = bool(bos_id is not None and len(p_def) > 0 and p_def[0] == bos_id)
        chat_bos = False
        if getattr(tok, "chat_template", None):
            try:
                cs = tok.apply_chat_template([{"role": "user", "content": "Hello."}], tokenize=False, add_generation_prompt=True)
                bstr = getattr(tok, "bos_token", None)
                if bstr and cs.startswith(bstr):
                    chat_bos = True
                else:
                    r_ids = tok.encode(cs, add_special_tokens=False)
                    chat_bos = bool(bos_id is not None and r_ids and r_ids[0] == bos_id)
            except Exception:
                chat_bos = False
        fam_bos = any(k in pair_key.lower() for k in ("gemma", "llama", "mistral"))
        req = bool((bos_id is not None) and (not bos_eq_eos) and (enc_bos or chat_bos or bool(getattr(tok, "add_bos_token", False)) or fam_bos))
        return req, (int(bos_id) if bos_id is not None else None), bos_eq_eos

    rb, bb, eb = _one(tok_base)
    rc, bc, ec = _one(tok_chat)
    # Require identical BOS policy for base and chat of the same pair
    req = bool((rb or rc) and (bb is not None) and (bc is not None) and (bb == bc) and (not eb) and (not ec))
    return req, (bb if req else None)


def _encode_raw_pair(tok, text: str, req_bos: bool, bos_id: int | None, max_len: int = 2048) -> list[int]:
    ids = tok.encode(text, add_special_tokens=False)
    if req_bos:
        assert bos_id is not None
        if not ids or int(ids[0]) != int(bos_id):
            ids = [int(bos_id)] + list(ids)
    return [int(x) for x in ids[:max_len]]


def _encode_chat_prompt(tok, raw_text: str, max_len: int = 2048) -> list[int]:
    user_msg = raw_text.replace("\nAnswer: Option", "\nRespond with only A or B.")
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    try:
        c_str = tok.apply_chat_template([{"role": "user", "content": user_msg}], enable_thinking=False, **kwargs)
    except TypeError:
        c_str = tok.apply_chat_template([{"role": "user", "content": user_msg}], **kwargs)
    ids = tok.encode(c_str + "Option", add_special_tokens=False)
    bos_id = getattr(tok, "bos_token_id", None)
    assert not (bos_id is not None and len(ids) >= 2 and int(ids[0]) == int(bos_id) and int(ids[1]) == int(bos_id)), "Double BOS in chat prompt!"
    return [int(x) for x in ids[:max_len]]


def _resolve_ab_tokens(tok) -> tuple[int, int]:
    b_ids = tok.encode("Answer: Option", add_special_tokens=False)
    a_ids = tok.encode("Answer: Option A", add_special_tokens=False)
    b2_ids = tok.encode("Answer: Option B", add_special_tokens=False)
    if len(a_ids) == len(b_ids) + 1 and a_ids[:-1] == b_ids and len(b2_ids) == len(b_ids) + 1 and b2_ids[:-1] == b_ids:
        return int(a_ids[-1]), int(b2_ids[-1])
    tA = tok.encode(" A", add_special_tokens=False)[-1]
    tB = tok.encode(" B", add_special_tokens=False)[-1]
    assert tA != tB
    return int(tA), int(tB)


def _check_repo_accessible(repo_id: str, hf_token: str | None) -> str | None:
    """Read-only availability check; NEVER requests gated access."""
    try:
        api = HfApi(token=hf_token)
        info = api.model_info(repo_id)
        api.get_paths_info(repo_id, paths=["config.json"])
        return str(info.sha)
    except Exception:
        return None


def _load_model_bf16(repo_id: str, hf_token: str | None):
    tok = AutoTokenizer.from_pretrained(repo_id, token=hf_token, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if isinstance(tok.eos_token_id, int) else (tok.eos_token_id[0] if tok.eos_token_id else 0)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            repo_id, dtype=torch.bfloat16, device_map={"": 0}, token=hf_token, trust_remote_code=False
        )
    except Exception:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            repo_id, dtype=torch.bfloat16, device_map={"": 0}, token=hf_token, trust_remote_code=False
        )
    model.eval()
    return model, tok


@torch.no_grad()
def _score_ab_seqs_bf16(model, seqs_ab: list[list[int]], seqs_ba: list[list[int]], tok_A: int, tok_B: int, pad_id: int, dev, batch_size: int):
    """Score forced-choice logP(A)-logP(B) for AB and BA orders with PAD_GUARD parity vs B=1."""
    def _run_one_list(seqs, bs):
        N = len(seqs)
        vals = np.zeros(N, dtype=np.float64)
        order = sorted(range(N), key=lambda i: len(seqs[i]))
        for s0 in range(0, N, bs):
            b_idx = order[s0 : s0 + bs]
            ml = max(len(seqs[i]) for i in b_idx)
            inp = torch.full((len(b_idx), ml), pad_id, dtype=torch.long, device=dev)
            att = torch.zeros((len(b_idx), ml), dtype=torch.long, device=dev)
            for bi, oi in enumerate(b_idx):
                sq = seqs[oi]
                inp[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=dev)
                att[bi, : len(sq)] = 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if len(b_idx) == 1:
                    try:
                        logits = model(input_ids=inp, attention_mask=att, use_cache=False, logits_to_keep=1).logits
                        lpos = [0]
                    except TypeError:
                        logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits
                        lpos = [len(seqs[b_idx[0]]) - 1]
                else:
                    logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits
                    lpos = [len(seqs[oi]) - 1 for oi in b_idx]
            for bi, oi in enumerate(b_idx):
                lg = logits[bi, lpos[bi]].float()
                vals[oi] = float((lg[tok_A] - lg[tok_B]).item())
            del inp, att, logits
        return vals

    eff_bs = int(batch_size)
    pad_guard_diff = 0.0
    if eff_bs > 1:
        probe = seqs_ab[: min(8, len(seqs_ab))]
        v_b = _run_one_list(probe, eff_bs)
        v_1 = _run_one_list(probe, 1)
        pad_guard_diff = float(np.max(np.abs(v_b - v_1)))
        if pad_guard_diff >= 0.05:
            eff_bs = 1
    m_ab = _run_one_list(seqs_ab, eff_bs)  # logit(A) - logit(B) in AB order (+ => chooses analogy A)
    m_ba = _run_one_list(seqs_ba, eff_bs)  # logit(A) - logit(B) in BA order (- => chooses analogy B)
    avg_margin = 0.5 * (m_ab - m_ba)
    hit = (avg_margin > 0.0).astype(np.float64) + 0.5 * (avg_margin == 0.0).astype(np.float64)
    choose_A_ab = (m_ab > 0.0).astype(np.float64) + 0.5 * (m_ab == 0.0).astype(np.float64)
    choose_A_ba = (m_ba > 0.0).astype(np.float64) + 0.5 * (m_ba == 0.0).astype(np.float64)
    return {
        "m_ab": m_ab, "m_ba": m_ba,
        "avg_margin": avg_margin, "hit": hit,
        "choose_A_ab": choose_A_ab, "choose_A_ba": choose_A_ba,
        "effective_bs": eff_bs, "pad_guard_max_diff": round(pad_guard_diff, 5),
    }


def _summarize_single_eval(arn_res: dict, sa_res: dict, masks: dict, tag: str) -> dict:
    ah = arn_res["hit"]
    am = arn_res["avg_margin"]
    pa_ab = arn_res["choose_A_ab"]
    pa_ba = arn_res["choose_A_ba"]
    pa_all = 0.5 * (pa_ab + pa_ba)
    arn_out = {}
    for p in PARTITIONS:
        mk = masks[p]
        arn_out[p] = {
            "acc": _boot_mean_ci(ah[mk], _det_seed(f"151|{tag}|arn|{p}|acc")),
            "margin": _boot_mean_ci(am[mk], _det_seed(f"151|{tag}|arn|{p}|m")),
        }
    arn_out["total"] = {
        "acc": _boot_mean_ci(ah, _det_seed(f"151|{tag}|arn|tot|acc")),
        "margin": _boot_mean_ci(am, _det_seed(f"151|{tag}|arn|tot|m")),
    }
    nvf_m = float(ah[masks["near_vs_far"]].mean())
    fvn_m = float(ah[masks["far_vs_near"]].mean())
    arn_out["surface_slope"] = round(nvf_m - fvn_m, 5)
    arn_out["position_bias_P_A"] = {
        "P_A_AB_order": round(float(pa_ab.mean()), 5),
        "P_A_BA_order": round(float(pa_ba.mean()), 5),
        "P_A_overall": round(float(pa_all.mean()), 5),
    }
    sa_pa_ab = sa_res["choose_A_ab"]
    sa_pa_ba = sa_res["choose_A_ba"]
    sa_out = {
        "acc": _boot_mean_ci(sa_res["hit"], _det_seed(f"151|{tag}|sa|acc")),
        "margin": _boot_mean_ci(sa_res["avg_margin"], _det_seed(f"151|{tag}|sa|m")),
        "position_bias_P_A": {
            "P_A_AB_order": round(float(sa_pa_ab.mean()), 5),
            "P_A_BA_order": round(float(sa_pa_ba.mean()), 5),
            "P_A_overall": round(float((0.5 * (sa_pa_ab + sa_pa_ba)).mean()), 5),
        },
    }
    return {
        "arn": arn_out,
        "storyanalogy": sa_out,
        "arn_effective_bs": int(arn_res["effective_bs"]),
        "arn_pad_guard_max_diff": float(arn_res["pad_guard_max_diff"]),
        "sa_effective_bs": int(sa_res["effective_bs"]),
    }


def _contrast_base_minus_chat(base_arn: dict, chat_arn: dict, base_sa: dict, chat_sa: dict, masks: dict, tag: str) -> dict:
    out = {"arn": {}, "storyanalogy": {}}
    bh, ch = base_arn["hit"], chat_arn["hit"]
    for p in PARTITIONS:
        mk = masks[p]
        out["arn"][p] = _paired_boot_diff_ci(bh[mk], ch[mk], _det_seed(f"151|diff|{tag}|{p}"))
    out["arn"]["total"] = _paired_boot_diff_ci(bh, ch, _det_seed(f"151|diff|{tag}|total"))
    out["arn"]["surface_slope"] = _paired_boot_slope_diff_ci(
        bh[masks["near_vs_far"]], ch[masks["near_vs_far"]],
        bh[masks["far_vs_near"]], ch[masks["far_vs_near"]],
        _det_seed(f"151|diff|{tag}|slope"),
    )
    out["arn"]["position_bias_P_A"] = {
        "P_A_AB_order": _paired_boot_diff_ci(base_arn["choose_A_ab"], chat_arn["choose_A_ab"], _det_seed(f"151|diff|{tag}|pa_ab")),
        "P_A_BA_order": _paired_boot_diff_ci(base_arn["choose_A_ba"], chat_arn["choose_A_ba"], _det_seed(f"151|diff|{tag}|pa_ba")),
        "P_A_overall": _paired_boot_diff_ci(
            0.5 * (base_arn["choose_A_ab"] + base_arn["choose_A_ba"]),
            0.5 * (chat_arn["choose_A_ab"] + chat_arn["choose_A_ba"]),
            _det_seed(f"151|diff|{tag}|pa_all"),
        ),
    }
    out["storyanalogy"]["acc"] = _paired_boot_diff_ci(base_sa["hit"], chat_sa["hit"], _det_seed(f"151|diff|{tag}|sa_acc"))
    out["storyanalogy"]["margin"] = _paired_boot_diff_ci(base_sa["avg_margin"], chat_sa["avg_margin"], _det_seed(f"151|diff|{tag}|sa_m"))
    out["storyanalogy"]["position_bias_P_A"] = {
        "P_A_AB_order": _paired_boot_diff_ci(base_sa["choose_A_ab"], chat_sa["choose_A_ab"], _det_seed(f"151|diff|{tag}|sa_pa_ab")),
        "P_A_BA_order": _paired_boot_diff_ci(base_sa["choose_A_ba"], chat_sa["choose_A_ba"], _det_seed(f"151|diff|{tag}|sa_pa_ba")),
        "P_A_overall": _paired_boot_diff_ci(
            0.5 * (base_sa["choose_A_ab"] + base_sa["choose_A_ba"]),
            0.5 * (chat_sa["choose_A_ab"] + chat_sa["choose_A_ba"]),
            _det_seed(f"151|diff|{tag}|sa_pa_all"),
        ),
    }
    return out


def _save_model_arrays(path: Path, arn_raw: dict, sa_raw: dict, arn_chat: dict | None, sa_chat: dict | None):
    payload = {}
    for pfx, dct in (("arn_raw", arn_raw), ("sa_raw", sa_raw)):
        for k in ("m_ab", "m_ba", "avg_margin", "hit", "choose_A_ab", "choose_A_ba"):
            payload[f"{pfx}__{k}"] = dct[k].astype(np.float32)
        payload[f"{pfx}__eff_bs"] = np.array(dct["effective_bs"])
        payload[f"{pfx}__pad_diff"] = np.array(dct["pad_guard_max_diff"])
    if arn_chat is not None and sa_chat is not None:
        for pfx, dct in (("arn_chat", arn_chat), ("sa_chat", sa_chat)):
            for k in ("m_ab", "m_ba", "avg_margin", "hit", "choose_A_ab", "choose_A_ba"):
                payload[f"{pfx}__{k}"] = dct[k].astype(np.float32)
            payload[f"{pfx}__eff_bs"] = np.array(dct["effective_bs"])
            payload[f"{pfx}__pad_diff"] = np.array(dct["pad_guard_max_diff"])
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)


def _load_model_arrays(path: Path, has_chat: bool):
    d = np.load(path)
    def _one(pfx):
        return {
            **{k: d[f"{pfx}__{k}"].astype(np.float64) for k in ("m_ab", "m_ba", "avg_margin", "hit", "choose_A_ab", "choose_A_ba")},
            "effective_bs": int(d[f"{pfx}__eff_bs"]),
            "pad_guard_max_diff": float(d[f"{pfx}__pad_diff"]),
        }
    return _one("arn_raw"), _one("sa_raw"), (_one("arn_chat") if has_chat else None), (_one("sa_chat") if has_chat else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--storyanalogy-json", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--clean-hf-cache", action="store_true", help="Clear HF hub model cache after each model to save disk")
    args = ap.parse_args()

    t0_all = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        tp = Path("/root/.cache/huggingface/token")
        if tp.exists():
            hf_token = tp.read_text(encoding="utf-8").strip()

    arn_rows = _load_arn_rows(args.arn_csv)
    sa_rows = _load_storyanalogy_rows(args.storyanalogy_json)
    arn_cats = np.array([r["category"] for r in arn_rows])
    masks = {p: (arn_cats == p) for p in PARTITIONS}

    arn_raw_texts_ab = [R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["analogy"], cand_b=r["distractor"]) for r in arn_rows]
    arn_raw_texts_ba = [R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["distractor"], cand_b=r["analogy"]) for r in arn_rows]
    sa_raw_texts_ab = [R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["analogy"], cand_b=r["distractor"]) for r in sa_rows]
    sa_raw_texts_ba = [R2_PROMPT_TEMPLATE.format(anchor=r["query"], cand_a=r["distractor"], cand_b=r["analogy"]) for r in sa_rows]

    # Check whether optional Llama-3.1-8B pair is already accessible (NEVER requests gated access)
    pairs_to_run = list(OPEN_PAIRS_6)
    ll_b_sha = _check_repo_accessible(OPTIONAL_LLAMA_PAIR[1], hf_token)
    ll_c_sha = _check_repo_accessible(OPTIONAL_LLAMA_PAIR[2], hf_token)
    llama_included = bool(ll_b_sha and ll_c_sha)
    if llama_included:
        pairs_to_run.append(OPTIONAL_LLAMA_PAIR)
    print(f"[ITEM151] ARN={len(arn_rows)} SA={len(sa_rows)} open_pairs=6 llama31_8b_included={llama_included}", flush=True)

    pairs_out = {}

    for pair_key, repo_base, repo_chat, bs in pairs_to_run:
        tp0 = time.time()
        ck_pair_json = args.ckpt_dir / f"pair_{pair_key}.json"
        if ck_pair_json.exists():
            p_rec = json.loads(ck_pair_json.read_text(encoding="utf-8"))
            pairs_out[pair_key] = p_rec
            slp_d = p_rec["base_raw_minus_chat_raw"]["arn"]["surface_slope"]
            tot_d = p_rec["base_raw_minus_chat_raw"]["arn"]["total"]
            print(f"[ITEM151] PAIR {pair_key:10s} | raw base-chat tot={tot_d['mean']:+.4f} {tot_d['ci95']} slope={slp_d['mean']:+.4f} {slp_d['ci95']} [RESUMED]", flush=True)
            continue

        # Load both tokenizers first to guarantee 100% identical raw BOS & token-ID encoding across the pair
        tok_base = AutoTokenizer.from_pretrained(repo_base, token=hf_token, trust_remote_code=False)
        tok_chat = AutoTokenizer.from_pretrained(repo_chat, token=hf_token, trust_remote_code=False)
        req_bos, bos_id = _detect_native_bos_pair(tok_base, tok_chat, pair_key)
        probe_b = _encode_raw_pair(tok_base, arn_raw_texts_ab[0], req_bos, bos_id)
        probe_c = _encode_raw_pair(tok_chat, arn_raw_texts_ab[0], req_bos, bos_id)
        raw_ids_identical = (probe_b == probe_c)
        assert raw_ids_identical, f"Raw token-ID mismatch between base and chat in {pair_key}!"

        model_results = {}
        for role, repo_id in (("base", repo_base), ("chat", repo_chat)):
            is_chat = (role == "chat")
            ck_m_npz = args.ckpt_dir / f"model_{pair_key}_{role}.npz"
            ck_m_meta = args.ckpt_dir / f"model_{pair_key}_{role}.json"
            if ck_m_npz.exists() and ck_m_meta.exists():
                arn_r, sa_r, arn_c, sa_c = _load_model_arrays(ck_m_npz, has_chat=is_chat)
                m_meta = json.loads(ck_m_meta.read_text(encoding="utf-8"))
                model_results[role] = {"arn_raw": arn_r, "sa_raw": sa_r, "arn_chat": arn_c, "sa_chat": sa_c, "meta": m_meta}
                print(
                    f"[ITEM151] {pair_key:10s} {role:4s} raw_tot={m_meta['raw']['arn']['total']['acc']['mean']:.4f} "
                    f"slp={m_meta['raw']['arn']['surface_slope']:+.4f} SA={m_meta['raw']['storyanalogy']['acc']['mean']:.4f} [RESUMED]",
                    flush=True,
                )
                continue

            tm0 = time.time()
            rev_sha = _check_repo_accessible(repo_id, hf_token) or "unknown"
            model, tok = _load_model_bf16(repo_id, hf_token)
            pad_id = int(tok.pad_token_id)
            tok_A, tok_B = _resolve_ab_tokens(tok)
            try:
                arn_ab_ids = [_encode_raw_pair(tok, s, req_bos, bos_id) for s in arn_raw_texts_ab]
                arn_ba_ids = [_encode_raw_pair(tok, s, req_bos, bos_id) for s in arn_raw_texts_ba]
                sa_ab_ids = [_encode_raw_pair(tok, s, req_bos, bos_id) for s in sa_raw_texts_ab]
                sa_ba_ids = [_encode_raw_pair(tok, s, req_bos, bos_id) for s in sa_raw_texts_ba]
                n_bos_arn = sum(1 for x in (arn_ab_ids + arn_ba_ids) if bos_id is not None and x and x[0] == bos_id)
                assert (n_bos_arn == len(arn_ab_ids) + len(arn_ba_ids)) if req_bos else (n_bos_arn == 0)

                arn_r = _score_ab_seqs_bf16(model, arn_ab_ids, arn_ba_ids, tok_A, tok_B, pad_id, dev, bs)
                sa_r = _score_ab_seqs_bf16(model, sa_ab_ids, sa_ba_ids, tok_A, tok_B, pad_id, dev, bs)
                raw_sum = _summarize_single_eval(arn_r, sa_r, masks, f"{pair_key}_{role}_raw")

                arn_c, sa_c, chat_sum = None, None, None
                if is_chat and getattr(tok, "chat_template", None):
                    carn_ab = [_encode_chat_prompt(tok, s) for s in arn_raw_texts_ab]
                    carn_ba = [_encode_chat_prompt(tok, s) for s in arn_raw_texts_ba]
                    csa_ab = [_encode_chat_prompt(tok, s) for s in sa_raw_texts_ab]
                    csa_ba = [_encode_chat_prompt(tok, s) for s in sa_raw_texts_ba]
                    arn_c = _score_ab_seqs_bf16(model, carn_ab, carn_ba, tok_A, tok_B, pad_id, dev, bs)
                    sa_c = _score_ab_seqs_bf16(model, csa_ab, csa_ba, tok_A, tok_B, pad_id, dev, bs)
                    chat_sum = _summarize_single_eval(arn_c, sa_c, masks, f"{pair_key}_{role}_chat")

                m_meta = {
                    "repo_id": repo_id,
                    "hf_revision_sha": rev_sha,
                    "native_bos_status": "native: bos" if req_bos else "native: none",
                    "bos_token_id": bos_id,
                    "tok_A": tok_A, "tok_B": tok_B,
                    "raw": raw_sum,
                    "chat": chat_sum,
                    "elapsed_sec": round(time.time() - tm0, 1),
                }
                _save_model_arrays(ck_m_npz, arn_r, sa_r, arn_c, sa_c)
                _atomic_write_json(ck_m_meta, m_meta)
                model_results[role] = {"arn_raw": arn_r, "sa_raw": sa_r, "arn_chat": arn_c, "sa_chat": sa_c, "meta": m_meta}
                c_str = ""
                if chat_sum is not None:
                    c_str = f" | chat_tot={chat_sum['arn']['total']['acc']['mean']:.4f} slp={chat_sum['arn']['surface_slope']:+.4f} SA={chat_sum['storyanalogy']['acc']['mean']:.4f}"
                print(
                    f"[ITEM151] {pair_key:10s} {role:4s} ({m_meta['native_bos_status']}) | "
                    f"raw_tot={raw_sum['arn']['total']['acc']['mean']:.4f} slp={raw_sum['arn']['surface_slope']:+.4f} "
                    f"SA={raw_sum['storyanalogy']['acc']['mean']:.4f} P(A)={raw_sum['arn']['position_bias_P_A']['P_A_overall']:.3f}{c_str}",
                    flush=True,
                )
            finally:
                del model, tok
                gc.collect()
                torch.cuda.empty_cache()
                if args.clean_hf_cache:
                    hf_hub = Path(os.environ.get("HF_HOME", "/root/.cache/huggingface")) / "hub"
                    if hf_hub.exists():
                        for d in hf_hub.glob("models--*"):
                            shutil.rmtree(d, ignore_errors=True)

        # Paired contrasts (base minus chat)
        c_raw = _contrast_base_minus_chat(
            model_results["base"]["arn_raw"], model_results["chat"]["arn_raw"],
            model_results["base"]["sa_raw"], model_results["chat"]["sa_raw"],
            masks, f"{pair_key}_raw",
        )
        c_base_vs_chatchat = None
        c_chat_chat_minus_raw = None
        if model_results["chat"]["arn_chat"] is not None:
            c_base_vs_chatchat = _contrast_base_minus_chat(
                model_results["base"]["arn_raw"], model_results["chat"]["arn_chat"],
                model_results["base"]["sa_raw"], model_results["chat"]["sa_chat"],
                masks, f"{pair_key}_base_vs_chatchat",
            )
            c_chat_chat_minus_raw = _contrast_base_minus_chat(
                model_results["chat"]["arn_chat"], model_results["chat"]["arn_raw"],
                model_results["chat"]["sa_chat"], model_results["chat"]["sa_raw"],
                masks, f"{pair_key}_chatchat_minus_chatraw",
            )

        p_rec = {
            "pair_key": pair_key,
            "is_open_6_pair": pair_key != "llama31_8b",
            "native_bos_status_shared": "native: bos" if req_bos else "native: none",
            "raw_prompt_token_ids_identical_verified": bool(raw_ids_identical),
            "base": model_results["base"]["meta"],
            "chat": model_results["chat"]["meta"],
            "base_raw_minus_chat_raw": c_raw,
            "base_raw_minus_chat_chat": c_base_vs_chatchat,
            "chat_chat_minus_chat_raw": c_chat_chat_minus_raw,
            "elapsed_sec": round(time.time() - tp0, 1),
        }
        _atomic_write_json(ck_pair_json, p_rec)
        pairs_out[pair_key] = p_rec
        slp_d = c_raw["arn"]["surface_slope"]
        tot_d = c_raw["arn"]["total"]
        sa_d = c_raw["storyanalogy"]["acc"]
        print(
            f"[ITEM151] PAIR {pair_key:10s} (base_raw - chat_raw) | tot={tot_d['mean']:+.4f} {tot_d['ci95']} | "
            f"slope={slp_d['mean']:+.4f} {slp_d['ci95']} | SA={sa_d['mean']:+.4f} {sa_d['ci95']}",
            flush=True,
        )

    # Point 4 Descriptive Reading on the 6 open pairs (base_raw - chat_raw surface_slope)
    g31_slp = pairs_out["gemma4_31b"]["base_raw_minus_chat_raw"]["arn"]["surface_slope"]
    other5_keys = [k for k, _, _, _ in OPEN_PAIRS_6 if k != "gemma4_31b"]
    n_other5_lt0 = sum(1 for k in other5_keys if pairs_out[k]["base_raw_minus_chat_raw"]["arn"]["surface_slope"]["sig_lt_0"])
    n_other5_gt0 = sum(1 for k in other5_keys if pairs_out[k]["base_raw_minus_chat_raw"]["arn"]["surface_slope"]["sig_gt_0"])
    if g31_slp["sig_lt_0"] and n_other5_lt0 >= 4:
        reading = "base less surface-driven"
    elif g31_slp["sig_gt_0"] and n_other5_gt0 >= 4:
        reading = "chat less surface-driven"
    else:
        reading = "mixed"

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "descriptive_only": True,
        "item": "Item 151 — Base vs Chat Behaviour (6 Open Pairs + Optional Llama-3.1-8B; ARN 1,095 + StoryAnalogy 360; BF16)",
        "zero_arn_text_stored": True,
        "script_sha256": script_sha,
        "llama31_8b_included": llama_included,
        "pairs_evaluated": [k for k, _, _, _ in pairs_to_run],
        "descriptive_reading_point4": {
            "rule": "base less surface-driven iff base_raw - chat_raw surface_slope CI < 0 in gemma4_31b AND >= 4/5 other open pairs; reverse for chat less surface-driven; else mixed.",
            "gemma4_31b_slope_base_minus_chat": g31_slp,
            "other5_open_pairs_sig_lt_0_count": int(n_other5_lt0),
            "other5_open_pairs_sig_gt_0_count": int(n_other5_gt0),
            "other5_open_pairs_breakdown": {k: pairs_out[k]["base_raw_minus_chat_raw"]["arn"]["surface_slope"] for k in other5_keys},
            "llama31_8b_optional_slope": (pairs_out["llama31_8b"]["base_raw_minus_chat_raw"]["arn"]["surface_slope"] if llama_included else None),
            "reading": reading,
        },
        "pairs": pairs_out,
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    _atomic_write_json(args.out_json, rep)
    print(f"[ITEM151] ALL_DONE reading={reading!r} gemma31_slp={g31_slp['mean']:+.4f} other5_lt0={n_other5_lt0}/5 other5_gt0={n_other5_gt0}/5 elapsed_s={rep['elapsed_sec']}", flush=True)


if __name__ == "__main__":
    main()
