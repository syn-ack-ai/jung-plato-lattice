#!/usr/bin/env python3
"""
Exploratory Item 151 (Author Addition 2026-11-30 22:05 PT + Reorientation Direction Section B 22:35 PT) —
Base vs Chat Behaviour on ARN (all 4 partitions, 1,095 items), StoryAnalogy (360 items), and
Item 108d ATU Folktale Triplets (locked 600 triplets, 90 ATU types, 300 lexically adversarial / 300 aligned),
Evaluation Only (G4 `partb1`, BF16).

STATUS: EXPLORATORY_UNREGISTERED (Pre-committed BEFORE running; evaluation only; zero ARN/StoryAnalogy/folktale
text stored in repo/JSON/logs; stdout emits allow-listed `[ITEM151 ...]` lines only; `84f/85` native BOS +
identical raw-token verification across every base/chat pair; never requests access to any gated model).

Protocol:
  1. Models (gemma4_31b pair FIRST per Section B):
       - `gemma4_31b`:  `google/gemma-4-31B` vs `google/gemma-4-31B-it`
       - `gemma4_e4b`:  `google/gemma-4-E4B` vs `google/gemma-4-E4B-it`
       - `qwen35_9b`:   `Qwen/Qwen3.5-9B-Base` vs `Qwen/Qwen3.5-9B`
       - `qwen3_06b`:   `Qwen/Qwen3-0.6B-Base` vs `Qwen/Qwen3-0.6B`
       - `mistral7b`:   `mistralai/Mistral-7B-v0.3` vs `mistralai/Mistral-7B-Instruct-v0.3`
       - `olmo3_7b`:    `allenai/Olmo-3-1025-7B` vs `allenai/Olmo-3-7B-Instruct`
     Plus `llama31_8b` (`meta-llama/Llama-3.1-8B` vs `meta-llama/Llama-3.1-8B-Instruct`) ONLY if already
     accessible with the existing read-only token/cache (never requests access; skips cleanly if gated/absent).
  2. Tasks (forced choice, both option orders AB and BA, order-averaged margin and accuracy):
       - ARN (1,095 items, 4 partitions + total + surface_slope = near_vs_far - far_vs_near + P(A) per order)
       - StoryAnalogy (360 items, acc + margin + P(A) per order)
       - Item 108d ATU Folktale Triplets (600 triplets: all_600, lexically_adversarial, lexically_aligned,
         match_diff_prov_group, match_same_prov_group, dist_same_division, dist_diff_division,
         adversarial_drop = lex_adv - lex_aln, P(A) per order; exact Item 108d prompt + 10k ATU-type cluster
         bootstrap CIs AND paired base-minus-chat ATU-type cluster & item bootstrap CIs).
     Raw format uses identical native BOS & verified identical token IDs for base and chat alike, so each pair
     differs ONLY in weights. Chat models are also scored in their native chat format (`enable_thinking=False`
     when supported) as a second row.
  3. Per-pair contrasts (`base_raw - chat_raw` primary; plus `base_raw - chat_chat` and `chat_chat - chat_raw`)
     with 10,000-draw paired bootstrap 95% CIs on every measure.
  4. Descriptive reading (Point 4, on the 6 open pairs, primary `base_raw - chat_raw` ARN surface_slope):
       - `"base less surface-driven"` iff surface_slope(base - chat) CI < 0 in `gemma4_31b` AND >= 4/5 other open pairs.
       - `"chat less surface-driven"` iff surface_slope(base - chat) CI > 0 in `gemma4_31b` AND >= 4/5 other open pairs.
       - Otherwise `"mixed"`. (`llama31_8b` reported alongside when available.)
  5. Section E.2 helper: reports exact Item 134 jointly content-driven count on `near_vs_far` (`(m_ab>0)!=(m_ba>0)`)
     for `(gemma4_31b_base, qwen35_9b_base)` (and `>= 100` gate check) directly from the saved ARN arrays.
"""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import zlib

import numpy as np
import torch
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


def _cluster_boot_mean_ci(vals: np.ndarray, t_idx: np.ndarray, n_types_total: int, seed: int, n_boot: int = 10000) -> dict:
    """ATU-type cluster bootstrap matching Item 108d exact ratio estimator."""
    v = np.asarray(vals, dtype=np.float64)
    ti = np.asarray(t_idx, dtype=np.int32)
    s_by_t = np.bincount(ti, weights=v, minlength=n_types_total).astype(np.float64)
    c_by_t = np.bincount(ti, minlength=n_types_total).astype(np.float64)
    keep = c_by_t > 0
    sk, ck = s_by_t[keep], c_by_t[keep]
    obs = float(sk.sum() / max(1.0, ck.sum()))
    rng = np.random.default_rng(seed)
    bi = rng.integers(0, len(sk), size=(n_boot, len(sk)))
    bs = sk[bi].sum(axis=1) / np.maximum(1.0, ck[bi].sum(axis=1))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {
        "n_triplets": int(len(v)),
        "n_types": int(len(sk)),
        "mean": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "ci95_gt_050": bool(lo > 0.50),
        "sig_gt_0": bool(lo > 0.0),
        "sig_lt_0": bool(hi < 0.0),
    }


CAT_MAP = {
    ("far", "high"): "far_vs_near",
    ("far", "low"): "far_vs_far",
    ("near", "high"): "near_vs_near",
    ("near", "low"): "near_vs_far",
}


def _load_arn_rows(arn_csv: Path) -> list[dict]:
    """Load CC-BY-4.0 ARN CSV matching load_arn_csv verbatim, with fail-fast non-empty assertions."""
    rows = []
    with arn_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for idx, r in enumerate(csv.DictReader(f)):
            al = r["analogy_level"].strip().lower()
            ds = r["distractor_similarity"].strip().lower()
            cat = CAT_MAP[(al, ds)]
            ans = r["correct_answer"].strip()
            assert ans in ("1", "2"), f"Unexpected correct_answer={ans!r} at row {idx}"
            c1 = r["first_choice"].strip()
            c2 = r["second_choice"].strip()
            q = r["query_narrative"].strip()
            a = c1 if ans == "1" else c2
            d = c2 if ans == "1" else c1
            assert len(q) > 20 and len(a) > 20 and len(d) > 20, f"Empty ARN text at row {idx}"
            rows.append({"idx": idx, "id": str(r["id"]).strip(), "query": q, "analogy": a, "distractor": d, "category": cat})
    assert len(rows) == 1095, f"Expected 1095 ARN rows, got {len(rows)}"
    cats = [x["category"] for x in rows]
    for p in PARTITIONS:
        assert cats.count(p) > 200, f"ARN partition {p} unexpectedly small: {cats.count(p)}"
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


def _load_item108d_data(man_json: Path, aft_json: Path, aft_clean_json: Path) -> tuple[list[str], dict, np.ndarray, int, dict]:
    man = json.loads(man_json.read_text(encoding="utf-8"))
    aft_all = json.loads(aft_json.read_text(encoding="utf-8"))
    clean = json.loads(aft_clean_json.read_text(encoding="utf-8"))
    aft_480_texts = [str(r["text"]) for r, m in zip(aft_all, clean) if bool(m["included"])]
    assert len(aft_480_texts) == 480, f"Expected 480 clean AFT tales, got {len(aft_480_texts)}"
    triplets = man["triplets"]
    atu_types = [str(tr["atu_type"]) for tr in triplets]
    uniq_t = sorted(set(atu_types))
    t2i = {t: i for i, t in enumerate(uniq_t)}
    t_idx = np.array([t2i[t] for t in atu_types], dtype=np.int32)
    strata_masks = {
        "all_600": np.ones(len(triplets), dtype=bool),
        "lexically_adversarial": np.array([bool(tr["lexically_adversarial"]) for tr in triplets], dtype=bool),
        "lexically_aligned": np.array([not bool(tr["lexically_adversarial"]) for tr in triplets], dtype=bool),
        "match_diff_prov_group": np.array([bool(tr["match_diff_prov_group"]) for tr in triplets], dtype=bool),
        "match_same_prov_group": np.array([not bool(tr["match_diff_prov_group"]) for tr in triplets], dtype=bool),
        "dist_same_division": np.array([bool(tr["dist_same_division"]) for tr in triplets], dtype=bool),
        "dist_diff_division": np.array([not bool(tr["dist_same_division"]) for tr in triplets], dtype=bool),
    }
    return aft_480_texts, man, t_idx, len(uniq_t), strata_masks


def _raw_prompt_108d(q_txt: str, optA: str, optB: str) -> str:
    return (
        "Which of the two folktales below belongs to the same underlying tale type "
        "(shared plot structure and narrative pattern, regardless of surface wording or setting) as the Target Folktale?\n\n"
        f"Target Folktale:\n{q_txt.strip()}\n\n"
        f"Option A:\n{optA.strip()}\n\n"
        f"Option B:\n{optB.strip()}\n\n"
        "Answer with a single letter (A or B).\nAnswer: "
    )


def _encode_chat_prompt_108d(tok, q_txt: str, optA: str, optB: str, max_len: int = 2048) -> list[int]:
    """Exact Item 108d chat prompt (single-letter A or B after generation prompt)."""
    user_msg = (
        "Which of the two folktales below belongs to the same underlying tale type "
        "(shared plot structure and narrative pattern, regardless of surface wording or setting) as the Target Folktale? "
        "Respond with only the single letter A or B.\n\n"
        f"Target Folktale:\n{q_txt.strip()}\n\n"
        f"Option A:\n{optA.strip()}\n\n"
        f"Option B:\n{optB.strip()}"
    )
    kwargs = dict(tokenize=True, add_generation_prompt=True)
    try:
        ids = tok.apply_chat_template([{"role": "user", "content": user_msg}], enable_thinking=False, **kwargs)
    except TypeError:
        ids = tok.apply_chat_template([{"role": "user", "content": user_msg}], **kwargs)
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    ids = [int(x) for x in ids[:max_len]]
    bos_id = getattr(tok, "bos_token_id", None)
    assert not (bos_id is not None and len(ids) >= 2 and ids[0] == int(bos_id) and ids[1] == int(bos_id)), "Double BOS in 108d chat prompt!"
    return ids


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
    req = bool((rb or rc) and (bb is not None) and (bc is not None) and (bb == bc) and (not eb) and (not ec))
    return req, (bb if req else None)


def _encode_raw_pair(tok, text: str, req_bos: bool, bos_id: int | None, max_len: int = 2048) -> list[int]:
    ids = tok.encode(text, add_special_tokens=False)
    if req_bos:
        assert bos_id is not None
        if not ids or int(ids[0]) != int(bos_id):
            ids = [int(bos_id)] + list(ids)
    return [int(x) for x in ids[:max_len]]


def _encode_chat_prompt_r2(tok, raw_text: str, max_len: int = 2048) -> list[int]:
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


def _resolve_ab_tokens_r2(tok) -> tuple[int, int]:
    b_ids = tok.encode("Answer: Option", add_special_tokens=False)
    a_ids = tok.encode("Answer: Option A", add_special_tokens=False)
    b2_ids = tok.encode("Answer: Option B", add_special_tokens=False)
    if len(a_ids) == len(b_ids) + 1 and a_ids[:-1] == b_ids and len(b2_ids) == len(b_ids) + 1 and b2_ids[:-1] == b_ids:
        return int(a_ids[-1]), int(b2_ids[-1])
    tA = tok.encode(" A", add_special_tokens=False)[-1]
    tB = tok.encode(" B", add_special_tokens=False)[-1]
    assert tA != tB
    return int(tA), int(tB)


def _resolve_ab_tokens_108d(tok) -> tuple[int, int]:
    """Exact Item 108d bare 'A' / 'B' token IDs (matching extract_partb_108_109_110_111_113b_cuda.py)."""
    cand_a = tok.encode("A", add_special_tokens=False)
    cand_b = tok.encode("B", add_special_tokens=False)
    assert len(cand_a) >= 1 and len(cand_b) >= 1 and int(cand_a[-1]) != int(cand_b[-1])
    return int(cand_a[-1]), int(cand_b[-1])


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
    m_ab = _run_one_list(seqs_ab, eff_bs)
    m_ba = _run_one_list(seqs_ba, eff_bs)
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


def _summarize_108d(f_res: dict, t_idx: np.ndarray, n_types: int, strata_masks: dict, tag: str) -> dict:
    hits = f_res["hit"]
    marg = f_res["avg_margin"]
    pa_ab = f_res["choose_A_ab"]
    pa_ba = f_res["choose_A_ba"]
    strata = {}
    for sn, mk in strata_masks.items():
        c_acc = _cluster_boot_mean_ci(hits[mk], t_idx[mk], n_types, _det_seed(f"151|108d|{tag}|{sn}|cl"))
        i_acc = _boot_mean_ci(hits[mk], _det_seed(f"151|108d|{tag}|{sn}|it"))
        strata[sn] = {
            "n_triplets": int(mk.sum()),
            "n_types": int(c_acc["n_types"]),
            "order_avg_acc": c_acc["mean"],
            "ci95_atu_cluster": c_acc["ci95"],
            "ci95_gt_050_cluster": c_acc["ci95_gt_050"],
            "ci95_item": i_acc["ci95"],
            "mean_order_avg_margin": round(float(marg[mk].mean()), 5),
            "acc_AB_order": round(float((f_res["m_ab"][mk] > 0.0).mean()), 5),
            "acc_BA_order": round(float((f_res["m_ba"][mk] < 0.0).mean()), 5),
        }
    adv_m = strata["lexically_adversarial"]["order_avg_acc"]
    aln_m = strata["lexically_aligned"]["order_avg_acc"]
    return {
        "strata": strata,
        "adversarial_drop_adv_minus_aln": round(adv_m - aln_m, 5),
        "position_bias_P_A": {
            "P_A_AB_order": round(float(pa_ab.mean()), 5),
            "P_A_BA_order": round(float(pa_ba.mean()), 5),
            "P_A_overall": round(float((0.5 * (pa_ab + pa_ba)).mean()), 5),
        },
        "effective_bs": int(f_res["effective_bs"]),
        "pad_guard_max_diff": float(f_res["pad_guard_max_diff"]),
    }


def _summarize_single_eval(
    arn_res: dict, sa_res: dict, masks: dict, tag: str,
    f108_res: dict | None = None, t_idx: np.ndarray | None = None, n_types: int = 0, strata_108: dict | None = None
) -> dict:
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
    out = {
        "arn": arn_out,
        "storyanalogy": sa_out,
        "arn_effective_bs": int(arn_res["effective_bs"]),
        "arn_pad_guard_max_diff": float(arn_res["pad_guard_max_diff"]),
        "sa_effective_bs": int(sa_res["effective_bs"]),
    }
    if f108_res is not None and t_idx is not None and strata_108 is not None:
        out["item108d_folktales_600"] = _summarize_108d(f108_res, t_idx, n_types, strata_108, tag)
    return out


def _contrast_108d(base_f: dict, chat_f: dict, t_idx: np.ndarray, n_types: int, strata_masks: dict, tag: str) -> dict:
    bh, ch = base_f["hit"], chat_f["hit"]
    d_hit = bh - ch
    out = {"strata": {}}
    for sn, mk in strata_masks.items():
        out["strata"][sn] = {
            "item_boot": _paired_boot_diff_ci(bh[mk], ch[mk], _det_seed(f"151|108d_diff|{tag}|{sn}|it")),
            "atu_cluster_boot": _cluster_boot_mean_ci(d_hit[mk], t_idx[mk], n_types, _det_seed(f"151|108d_diff|{tag}|{sn}|cl")),
        }
    mk_adv = strata_masks["lexically_adversarial"]
    mk_aln = strata_masks["lexically_aligned"]
    out["adversarial_drop_diff_base_minus_chat"] = _paired_boot_slope_diff_ci(
        bh[mk_adv], ch[mk_adv], bh[mk_aln], ch[mk_aln], _det_seed(f"151|108d_diff|{tag}|adv_drop")
    )
    out["position_bias_P_A"] = {
        "P_A_AB_order": _paired_boot_diff_ci(base_f["choose_A_ab"], chat_f["choose_A_ab"], _det_seed(f"151|108d_diff|{tag}|pa_ab")),
        "P_A_BA_order": _paired_boot_diff_ci(base_f["choose_A_ba"], chat_f["choose_A_ba"], _det_seed(f"151|108d_diff|{tag}|pa_ba")),
        "P_A_overall": _paired_boot_diff_ci(
            0.5 * (base_f["choose_A_ab"] + base_f["choose_A_ba"]),
            0.5 * (chat_f["choose_A_ab"] + chat_f["choose_A_ba"]),
            _det_seed(f"151|108d_diff|{tag}|pa_all"),
        ),
    }
    return out


def _contrast_base_minus_chat(
    base_arn: dict, chat_arn: dict, base_sa: dict, chat_sa: dict, masks: dict, tag: str,
    base_108: dict | None = None, chat_108: dict | None = None,
    t_idx: np.ndarray | None = None, n_types: int = 0, strata_108: dict | None = None,
) -> dict:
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
    if base_108 is not None and chat_108 is not None and t_idx is not None and strata_108 is not None:
        out["item108d_folktales_600"] = _contrast_108d(base_108, chat_108, t_idx, n_types, strata_108, tag)
    return out


def _save_model_arrays(path: Path, blocks: dict[str, dict | None]):
    payload = {}
    for pfx, dct in blocks.items():
        if dct is None:
            continue
        for k in ("m_ab", "m_ba", "avg_margin", "hit", "choose_A_ab", "choose_A_ba"):
            payload[f"{pfx}__{k}"] = dct[k].astype(np.float32)
        payload[f"{pfx}__eff_bs"] = np.array(dct["effective_bs"])
        payload[f"{pfx}__pad_diff"] = np.array(dct["pad_guard_max_diff"])
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)


def _load_model_arrays(path: Path, prefixes: tuple[str, ...]) -> dict[str, dict | None]:
    d = np.load(path)
    out = {}
    for pfx in prefixes:
        if f"{pfx}__hit" in d.files:
            out[pfx] = {
                **{k: d[f"{pfx}__{k}"].astype(np.float64) for k in ("m_ab", "m_ba", "avg_margin", "hit", "choose_A_ab", "choose_A_ba")},
                "effective_bs": int(d[f"{pfx}__eff_bs"]),
                "pad_guard_max_diff": float(d[f"{pfx}__pad_diff"]),
            }
        else:
            out[pfx] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arn-csv", type=Path, required=True)
    ap.add_argument("--storyanalogy-json", type=Path, required=True)
    ap.add_argument("--item108d-manifest", type=Path, default=None, help="item108d_600_triplets_manifest.json")
    ap.add_argument("--aft-json", type=Path, default=None, help="aft_real_myths_500.json")
    ap.add_argument("--aft-clean-manifest", type=Path, default=None, help="aft_clean248_manifest.json")
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--pairs", type=str, default="", help="Optional comma-separated subset of pair keys")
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

    use_108d = bool(args.item108d_manifest and args.aft_json and args.aft_clean_manifest)
    aft_480_texts, man_108d, t_idx_108, n_types_108, strata_108 = (None, None, None, 0, None)
    f108_raw_ab, f108_raw_ba, f108_triplets = [], [], []
    if use_108d:
        aft_480_texts, man_108d, t_idx_108, n_types_108, strata_108 = _load_item108d_data(
            args.item108d_manifest, args.aft_json, args.aft_clean_manifest
        )
        f108_triplets = man_108d["triplets"]
        for tr in f108_triplets:
            qt = aft_480_texts[tr["q_row480"]]
            mt = aft_480_texts[tr["m_row480"]]
            dt = aft_480_texts[tr["d_row480"]]
            f108_raw_ab.append(_raw_prompt_108d(qt, mt, dt))
            f108_raw_ba.append(_raw_prompt_108d(qt, dt, mt))

    pairs_to_run = list(OPEN_PAIRS_6)
    ll_b_sha = _check_repo_accessible(OPTIONAL_LLAMA_PAIR[1], hf_token)
    ll_c_sha = _check_repo_accessible(OPTIONAL_LLAMA_PAIR[2], hf_token)
    llama_included = bool(ll_b_sha and ll_c_sha)
    if llama_included:
        pairs_to_run.append(OPTIONAL_LLAMA_PAIR)
    if args.pairs.strip():
        want = {x.strip() for x in args.pairs.split(",") if x.strip()}
        pairs_to_run = [p for p in pairs_to_run if p[0] in want]
    print(
        f"[ITEM151] ARN={len(arn_rows)} SA={len(sa_rows)} i108d={len(f108_triplets)} "
        f"pairs={[p[0] for p in pairs_to_run]} llama31_8b_included={llama_included}",
        flush=True,
    )

    pairs_out = {}
    base_arn_arrays = {}

    for pair_key, repo_base, repo_chat, bs in pairs_to_run:
        tp0 = time.time()
        ck_pair_json = args.ckpt_dir / f"pair_{pair_key}.json"
        if ck_pair_json.exists():
            p_rec = json.loads(ck_pair_json.read_text(encoding="utf-8"))
            has_req_108 = (not use_108d) or ("item108d_folktales_600" in p_rec.get("base", {}).get("raw", {}))
            if has_req_108:
                pairs_out[pair_key] = p_rec
                ck_b_npz = args.ckpt_dir / f"model_{pair_key}_base.npz"
                if ck_b_npz.exists():
                    base_arn_arrays[pair_key] = _load_model_arrays(ck_b_npz, ("arn_raw",))["arn_raw"]
                slp_d = p_rec["base_raw_minus_chat_raw"]["arn"]["surface_slope"]
                tot_d = p_rec["base_raw_minus_chat_raw"]["arn"]["total"]
                print(
                    f"[ITEM151] PAIR {pair_key:10s} | raw base-chat tot={tot_d['mean']:+.4f} {tot_d['ci95']} "
                    f"slope={slp_d['mean']:+.4f} {slp_d['ci95']} [RESUMED]",
                    flush=True,
                )
                continue

        # Load both tokenizers first to guarantee 100% identical raw BOS & token-ID encoding across the pair
        tok_base = AutoTokenizer.from_pretrained(repo_base, token=hf_token, trust_remote_code=False)
        tok_chat = AutoTokenizer.from_pretrained(repo_chat, token=hf_token, trust_remote_code=False)
        req_bos, bos_id = _detect_native_bos_pair(tok_base, tok_chat, pair_key)
        probe_b = _encode_raw_pair(tok_base, arn_raw_texts_ab[0], req_bos, bos_id)
        probe_c = _encode_raw_pair(tok_chat, arn_raw_texts_ab[0], req_bos, bos_id)
        raw_ids_identical = (probe_b == probe_c)
        assert raw_ids_identical, f"Raw ARN token-ID mismatch between base and chat in {pair_key}!"
        if use_108d:
            p108_b = _encode_raw_pair(tok_base, f108_raw_ab[0], req_bos, bos_id)
            p108_c = _encode_raw_pair(tok_chat, f108_raw_ab[0], req_bos, bos_id)
            assert p108_b == p108_c, f"Raw 108d token-ID mismatch between base and chat in {pair_key}!"

        model_results = {}
        for role, repo_id in (("base", repo_base), ("chat", repo_chat)):
            is_chat = (role == "chat")
            ck_m_npz = args.ckpt_dir / f"model_{pair_key}_{role}.npz"
            ck_m_meta = args.ckpt_dir / f"model_{pair_key}_{role}.json"
            if ck_m_npz.exists() and ck_m_meta.exists():
                m_meta = json.loads(ck_m_meta.read_text(encoding="utf-8"))
                has_req_108 = (not use_108d) or ("item108d_folktales_600" in m_meta.get("raw", {}))
                if has_req_108:
                    arrs = _load_model_arrays(ck_m_npz, ("arn_raw", "sa_raw", "f108_raw", "arn_chat", "sa_chat", "f108_chat"))
                    model_results[role] = {**arrs, "meta": m_meta}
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
            tok_A, tok_B = _resolve_ab_tokens_r2(tok)
            tok108_A, tok108_B = _resolve_ab_tokens_108d(tok)
            try:
                arn_ab_ids = [_encode_raw_pair(tok, s, req_bos, bos_id) for s in arn_raw_texts_ab]
                arn_ba_ids = [_encode_raw_pair(tok, s, req_bos, bos_id) for s in arn_raw_texts_ba]
                sa_ab_ids = [_encode_raw_pair(tok, s, req_bos, bos_id) for s in sa_raw_texts_ab]
                sa_ba_ids = [_encode_raw_pair(tok, s, req_bos, bos_id) for s in sa_raw_texts_ba]
                n_bos_arn = sum(1 for x in (arn_ab_ids + arn_ba_ids) if bos_id is not None and x and x[0] == bos_id)
                assert (n_bos_arn == len(arn_ab_ids) + len(arn_ba_ids)) if req_bos else (n_bos_arn == 0)

                arn_r = _score_ab_seqs_bf16(model, arn_ab_ids, arn_ba_ids, tok_A, tok_B, pad_id, dev, bs)
                sa_r = _score_ab_seqs_bf16(model, sa_ab_ids, sa_ba_ids, tok_A, tok_B, pad_id, dev, bs)
                f108_r = None
                if use_108d:
                    f_ab = [_encode_raw_pair(tok, s, req_bos, bos_id) for s in f108_raw_ab]
                    f_ba = [_encode_raw_pair(tok, s, req_bos, bos_id) for s in f108_raw_ba]
                    f108_r = _score_ab_seqs_bf16(model, f_ab, f_ba, tok108_A, tok108_B, pad_id, dev, min(bs, 4))

                raw_sum = _summarize_single_eval(arn_r, sa_r, masks, f"{pair_key}_{role}_raw", f108_r, t_idx_108, n_types_108, strata_108)

                arn_c, sa_c, f108_c, chat_sum = None, None, None, None
                if is_chat and getattr(tok, "chat_template", None):
                    carn_ab = [_encode_chat_prompt_r2(tok, s) for s in arn_raw_texts_ab]
                    carn_ba = [_encode_chat_prompt_r2(tok, s) for s in arn_raw_texts_ba]
                    csa_ab = [_encode_chat_prompt_r2(tok, s) for s in sa_raw_texts_ab]
                    csa_ba = [_encode_chat_prompt_r2(tok, s) for s in sa_raw_texts_ba]
                    arn_c = _score_ab_seqs_bf16(model, carn_ab, carn_ba, tok_A, tok_B, pad_id, dev, bs)
                    sa_c = _score_ab_seqs_bf16(model, csa_ab, csa_ba, tok_A, tok_B, pad_id, dev, bs)
                    if use_108d:
                        cf_ab = [_encode_chat_prompt_108d(tok, aft_480_texts[tr["q_row480"]], aft_480_texts[tr["m_row480"]], aft_480_texts[tr["d_row480"]]) for tr in f108_triplets]
                        cf_ba = [_encode_chat_prompt_108d(tok, aft_480_texts[tr["q_row480"]], aft_480_texts[tr["d_row480"]], aft_480_texts[tr["m_row480"]]) for tr in f108_triplets]
                        f108_c = _score_ab_seqs_bf16(model, cf_ab, cf_ba, tok108_A, tok108_B, pad_id, dev, min(bs, 4))
                    chat_sum = _summarize_single_eval(arn_c, sa_c, masks, f"{pair_key}_{role}_chat", f108_c, t_idx_108, n_types_108, strata_108)

                m_meta = {
                    "repo_id": repo_id,
                    "hf_revision_sha": rev_sha,
                    "native_bos_status": "native: bos" if req_bos else "native: none",
                    "bos_token_id": bos_id,
                    "tok_A_r2": tok_A, "tok_B_r2": tok_B,
                    "tok_A_108d": tok108_A, "tok_B_108d": tok108_B,
                    "raw": raw_sum,
                    "chat": chat_sum,
                    "elapsed_sec": round(time.time() - tm0, 1),
                }
                _save_model_arrays(ck_m_npz, {
                    "arn_raw": arn_r, "sa_raw": sa_r, "f108_raw": f108_r,
                    "arn_chat": arn_c, "sa_chat": sa_c, "f108_chat": f108_c,
                })
                _atomic_write_json(ck_m_meta, m_meta)
                model_results[role] = {
                    "arn_raw": arn_r, "sa_raw": sa_r, "f108_raw": f108_r,
                    "arn_chat": arn_c, "sa_chat": sa_c, "f108_chat": f108_c,
                    "meta": m_meta,
                }
                f_str = ""
                if use_108d:
                    f108s = raw_sum["item108d_folktales_600"]["strata"]
                    f_str = f" | 108d_raw all={f108s['all_600']['order_avg_acc']:.4f} adv={f108s['lexically_adversarial']['order_avg_acc']:.4f} aln={f108s['lexically_aligned']['order_avg_acc']:.4f}"
                c_str = ""
                if chat_sum is not None:
                    c_str = f" | chat_tot={chat_sum['arn']['total']['acc']['mean']:.4f} slp={chat_sum['arn']['surface_slope']:+.4f} SA={chat_sum['storyanalogy']['acc']['mean']:.4f}"
                    if use_108d:
                        cf108s = chat_sum["item108d_folktales_600"]["strata"]
                        c_str += f" 108d_all={cf108s['all_600']['order_avg_acc']:.4f} 108d_adv={cf108s['lexically_adversarial']['order_avg_acc']:.4f}"
                print(
                    f"[ITEM151] {pair_key:10s} {role:4s} ({m_meta['native_bos_status']}) | "
                    f"raw_tot={raw_sum['arn']['total']['acc']['mean']:.4f} slp={raw_sum['arn']['surface_slope']:+.4f} "
                    f"SA={raw_sum['storyanalogy']['acc']['mean']:.4f} P(A)={raw_sum['arn']['position_bias_P_A']['P_A_overall']:.3f}{f_str}{c_str}",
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

        base_arn_arrays[pair_key] = model_results["base"]["arn_raw"]

        # Paired contrasts (base minus chat)
        c_raw = _contrast_base_minus_chat(
            model_results["base"]["arn_raw"], model_results["chat"]["arn_raw"],
            model_results["base"]["sa_raw"], model_results["chat"]["sa_raw"],
            masks, f"{pair_key}_raw",
            model_results["base"]["f108_raw"], model_results["chat"]["f108_raw"],
            t_idx_108, n_types_108, strata_108,
        )
        c_base_vs_chatchat = None
        c_chat_chat_minus_raw = None
        if model_results["chat"]["arn_chat"] is not None:
            c_base_vs_chatchat = _contrast_base_minus_chat(
                model_results["base"]["arn_raw"], model_results["chat"]["arn_chat"],
                model_results["base"]["sa_raw"], model_results["chat"]["sa_chat"],
                masks, f"{pair_key}_base_vs_chatchat",
                model_results["base"]["f108_raw"], model_results["chat"]["f108_chat"],
                t_idx_108, n_types_108, strata_108,
            )
            c_chat_chat_minus_raw = _contrast_base_minus_chat(
                model_results["chat"]["arn_chat"], model_results["chat"]["arn_raw"],
                model_results["chat"]["sa_chat"], model_results["chat"]["sa_raw"],
                masks, f"{pair_key}_chatchat_minus_chatraw",
                model_results["chat"]["f108_chat"], model_results["chat"]["f108_raw"],
                t_idx_108, n_types_108, strata_108,
            )

        p_rec = {
            "pair_key": pair_key,
            "is_open_6_pair": pair_key != "llama31_8b",
            "native_bos_status_shared": "native: bos" if req_bos else "native: none",
            "raw_prompt_token_ids_identical_verified": bool(raw_ids_identical),
            "item108d_included": use_108d,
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
        f_d_str = ""
        if use_108d:
            fd_all = c_raw["item108d_folktales_600"]["strata"]["all_600"]["atu_cluster_boot"]
            fd_adv = c_raw["item108d_folktales_600"]["strata"]["lexically_adversarial"]["atu_cluster_boot"]
            f_d_str = f" | 108d_all={fd_all['mean']:+.4f} {fd_all['ci95']} 108d_adv={fd_adv['mean']:+.4f} {fd_adv['ci95']}"
        print(
            f"[ITEM151] PAIR {pair_key:10s} (base_raw - chat_raw) | tot={tot_d['mean']:+.4f} {tot_d['ci95']} | "
            f"slope={slp_d['mean']:+.4f} {slp_d['ci95']} | SA={sa_d['mean']:+.4f} {sa_d['ci95']}{f_d_str}",
            flush=True,
        )

    # Point 4 Descriptive Reading on the 6 open pairs (base_raw - chat_raw ARN surface_slope)
    reading = "PARTIAL_SUBSET"
    g31_slp = None
    n_other5_lt0 = 0
    n_other5_gt0 = 0
    other5_keys = [k for k, _, _, _ in OPEN_PAIRS_6 if k != "gemma4_31b"]
    if all(k in pairs_out for k, _, _, _ in OPEN_PAIRS_6):
        g31_slp = pairs_out["gemma4_31b"]["base_raw_minus_chat_raw"]["arn"]["surface_slope"]
        n_other5_lt0 = sum(1 for k in other5_keys if pairs_out[k]["base_raw_minus_chat_raw"]["arn"]["surface_slope"]["sig_lt_0"])
        n_other5_gt0 = sum(1 for k in other5_keys if pairs_out[k]["base_raw_minus_chat_raw"]["arn"]["surface_slope"]["sig_gt_0"])
        if g31_slp["sig_lt_0"] and n_other5_lt0 >= 4:
            reading = "base less surface-driven"
        elif g31_slp["sig_gt_0"] and n_other5_gt0 >= 4:
            reading = "chat less surface-driven"
        else:
            reading = "mixed"

    # Section E.2 helper: jointly content-driven count for (gemma4_31b_base, qwen35_9b_base)
    e2_gate = None
    if "gemma4_31b" in base_arn_arrays and "qwen35_9b" in base_arn_arrays:
        gb = base_arn_arrays["gemma4_31b"]
        qb = base_arn_arrays["qwen35_9b"]
        mk_nvf = masks["near_vs_far"]
        g_cd_nvf = mk_nvf & ((gb["m_ab"] > 0.0) != (gb["m_ba"] > 0.0))
        q_cd_nvf = mk_nvf & ((qb["m_ab"] > 0.0) != (qb["m_ba"] > 0.0))
        both_cd_nvf = g_cd_nvf & q_cd_nvf
        both_corr_nvf = mk_nvf & (gb["m_ab"] > 0.0) & (gb["m_ba"] < 0.0) & (qb["m_ab"] > 0.0) & (qb["m_ba"] < 0.0)
        both_cd_m0125 = both_cd_nvf & (np.abs(gb["m_ab"]) > 0.125) & (np.abs(gb["m_ba"]) > 0.125) & (np.abs(qb["m_ab"]) > 0.125) & (np.abs(qb["m_ba"]) > 0.125)
        both_cd_all = ((gb["m_ab"] > 0.0) != (gb["m_ba"] > 0.0)) & ((qb["m_ab"] > 0.0) != (qb["m_ba"] > 0.0))
        e2_gate = {
            "definition": "Exact Item 134 near_vs_far content-driven: (m_ab > 0) != (m_ba > 0)",
            "gemma4_31b_base_nvf_cd": int(g_cd_nvf.sum()),
            "qwen35_9b_base_nvf_cd": int(q_cd_nvf.sum()),
            "jointly_content_driven_nvf": int(both_cd_nvf.sum()),
            "jointly_correct_both_orders_nvf": int(both_corr_nvf.sum()),
            "jointly_content_driven_nvf_margin_gt_0125": int(both_cd_m0125.sum()),
            "jointly_content_driven_all1095": int(both_cd_all.sum()),
            "qualifies_ge_100_for_items_134_150": bool(int(both_cd_nvf.sum()) >= 100),
        }
        print(
            f"[ITEM151] SECTION_E2_GATE gemma4_31b_base+qwen35_9b_base | nvf_joint_cd={e2_gate['jointly_content_driven_nvf']} "
            f"(gemma={e2_gate['gemma4_31b_base_nvf_cd']}, qwen={e2_gate['qwen35_9b_base_nvf_cd']}, both_corr={e2_gate['jointly_correct_both_orders_nvf']}, "
            f"m>0.125={e2_gate['jointly_content_driven_nvf_margin_gt_0125']}) -> qualifies>=100: {e2_gate['qualifies_ge_100_for_items_134_150']}",
            flush=True,
        )

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "descriptive_only": True,
        "item": "Item 151 — Base vs Chat Behaviour (6 Open Pairs + Optional Llama-3.1-8B; ARN 1,095 + StoryAnalogy 360 + Item 108d Folktales 600; BF16)",
        "zero_arn_or_folktale_text_stored": True,
        "script_sha256": script_sha,
        "item108d_included": use_108d,
        "llama31_8b_included": llama_included,
        "pairs_evaluated": [k for k, _, _, _ in pairs_to_run],
        "descriptive_reading_point4": {
            "rule": "base less surface-driven iff base_raw - chat_raw surface_slope CI < 0 in gemma4_31b AND >= 4/5 other open pairs; reverse for chat less surface-driven; else mixed.",
            "gemma4_31b_slope_base_minus_chat": g31_slp,
            "other5_open_pairs_sig_lt_0_count": int(n_other5_lt0),
            "other5_open_pairs_sig_gt_0_count": int(n_other5_gt0),
            "other5_open_pairs_breakdown": {k: pairs_out[k]["base_raw_minus_chat_raw"]["arn"]["surface_slope"] for k in other5_keys if k in pairs_out},
            "llama31_8b_optional_slope": (pairs_out["llama31_8b"]["base_raw_minus_chat_raw"]["arn"]["surface_slope"] if "llama31_8b" in pairs_out else None),
            "reading": reading,
        },
        "section_e2_content_driven_gate_base_pair": e2_gate,
        "pairs": pairs_out,
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    _atomic_write_json(args.out_json, rep)
    print(
        f"[ITEM151] ALL_DONE reading={reading!r} "
        f"gemma31_slp={(g31_slp['mean'] if g31_slp else 0.0):+.4f} "
        f"other5_lt0={n_other5_lt0}/5 other5_gt0={n_other5_gt0}/5 elapsed_s={rep['elapsed_sec']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
