"""Frozen Vault Scoring Script for Pre-Registered Pillar 3 Scale-Up (`prereg_pillar3_scaleup.md`).

Committed alongside `v4_reasoning_unlock/scaleup_split_hashes.json` BEFORE any model ever scores
`fresh_code_vault_1000`. Verifies exact SHA-256 hashes of all splits at load time, computes
exact FP32 token-weighted NLL per function and overall on:
  - Primary:   `fresh_code_vault_1000` (1,000 never-scored functions, per-function NLL + token counts)
  - Validation:`fresh_code_val_500`    (500 functions)
  - Secondary: `code_eval`             (399 functions from Exp 258, cross-source check)
  - Guardrail: `WikiText-2 Raw Test`   (62 articles, exact canonical `eval_rigorous.py` 512-tok chunking)

Also provides exact paired statistical tests matching Pre-Registration Amendments 1 & 2:
  - 5-seed paired `t`-test (`df=4`, `ddof=1`) 95% CI
  - 10,000-resample paired item-level bootstrap 95% CI over the 1,000 functions in `fresh_code_vault_1000`
  - Exhaustive Tier 1 / Tier 2 / Tier 3 classification & `±0.02`-nat secondary verdicts.
"""
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch
import torch.nn.functional as F

T_CRIT_DF4_95 = 2.7764451051977987  # exact Student-t 97.5th percentile for df=4


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_split_hashes(data_dir: Path, hashes_json: Path) -> dict:
    """Hard-fail if any split file differs by even 1 byte from the committed pre-registration hash."""
    manifest = json.loads(hashes_json.read_text(encoding="utf-8"))
    for name, info in manifest["splits"].items():
        p = data_dir / info["filename"]
        if not p.exists():
            raise FileNotFoundError(f"Missing pre-registered split: {p}")
        got = file_sha256(p)
        exp = info["sha256"]
        if got != exp:
            raise ValueError(f"SHA-256 MISMATCH for {name}: expected {exp}, got {got}")
    return manifest


@torch.no_grad()
def score_token_sequences_fp32(model, id_lists, dev, max_len: int = 1024):
    """Exact token-weighted NLL in float32, returning aggregate NLL plus per-item (nll_sum, n_tok)."""
    model.eval()
    per_nll = np.zeros(len(id_lists), dtype=np.float64)
    per_tok = np.zeros(len(id_lists), dtype=np.int64)
    for i, ids in enumerate(id_lists):
        arr = np.asarray(ids[:max_len], dtype=np.int64)
        if len(arr) < 2:
            continue
        inp = torch.from_numpy(arr).unsqueeze(0).to(dev)
        logits, _ = model(inp)
        L = len(arr) - 1
        loss_sum = float(F.cross_entropy(logits[0, :L].float(), inp[0, 1 : L + 1], reduction="sum").item())
        per_nll[i] = loss_sum
        per_tok[i] = L
    tot_nll = float(per_nll.sum())
    tot_tok = int(per_tok.sum())
    return {
        "nll": round(tot_nll / max(1, tot_tok), 6),
        "n_items": int(len(id_lists)),
        "total_tokens": tot_tok,
        "per_item_nll_sum": [round(float(x), 6) for x in per_nll],
        "per_item_tokens": [int(x) for x in per_tok],
    }


@torch.no_grad()
def score_wikitext2_canonical_fp32(model, tok, wt2_json_path: Path, dev, chunk_len: int = 512):
    """Exact canonical WikiText-2 62-article 512-token chunked evaluator matching eval_rigorous.py."""
    model.eval()
    lines = json.loads(wt2_json_path.read_text(encoding="utf-8"))
    articles, cur = [], []
    for line in lines:
        if re.match(r"^\s*=\s[^=]+=\s*$", line) and cur:
            txt = "".join(cur).strip()
            if len(txt) >= 100:
                articles.append(txt)
            cur = [line]
        else:
            cur.append(line)
    if cur:
        txt = "".join(cur).strip()
        if len(txt) >= 100:
            articles.append(txt)

    tot_nll, tot_tok = 0.0, 0
    for art in articles:
        ids = tok.encode(art, add_special_tokens=False)
        for st in range(0, len(ids), chunk_len):
            ch = ids[st : st + chunk_len]
            if len(ch) < 2:
                continue
            inp = torch.tensor([ch], dtype=torch.long, device=dev)
            logits, _ = model(inp)
            L = len(ch) - 1
            tot_nll += float(F.cross_entropy(logits[0, :L].float(), inp[0, 1 : L + 1], reduction="sum").item())
            tot_tok += L
    return {
        "nll": round(tot_nll / max(1, tot_tok), 6),
        "n_articles": len(articles),
        "total_tokens": tot_tok,
    }


def paired_contrast_dual_ci(arm_a_runs: list, arm_b_runs: list, n_boot: int = 10000, boot_seed: int = 2680):
    """Compute BOTH 5-seed paired t-CI (df=4) AND 10,000-resample 1,000-fn paired item-bootstrap 95% CI.

    Each element in `arm_a_runs` / `arm_b_runs` is a dict returned by `score_token_sequences_fp32`
    aligned by paired seed order (101..105). Returns `a - b` (negative = arm A has lower/better NLL).
    """
    assert len(arm_a_runs) == len(arm_b_runs) >= 2
    n_seeds = len(arm_a_runs)
    a_vals = np.array([r["nll"] for r in arm_a_runs], dtype=np.float64)
    b_vals = np.array([r["nll"] for r in arm_b_runs], dtype=np.float64)
    diffs = a_vals - b_vals
    mean_d = float(diffs.mean())
    sd_d = float(diffs.std(ddof=1))
    se_d = sd_d / np.sqrt(n_seeds)
    t_crit = T_CRIT_DF4_95 if n_seeds == 5 else 2.776445
    seed_lo, seed_hi = mean_d - t_crit * se_d, mean_d + t_crit * se_d
    t_stat = mean_d / max(1e-12, se_d)

    # Exact token-weighted item-level bootstrap over functions (averaged across paired seeds)
    tok_vec = np.asarray(arm_a_runs[0]["per_item_tokens"], dtype=np.float64)
    a_mat = np.asarray([r["per_item_nll_sum"] for r in arm_a_runs], dtype=np.float64)  # (S, N)
    b_mat = np.asarray([r["per_item_nll_sum"] for r in arm_b_runs], dtype=np.float64)  # (S, N)
    d_item_sum = (a_mat - b_mat).mean(axis=0)  # mean across seeds per item (N,)
    N = len(tok_vec)

    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, N, size=(n_boot, N))
    boot_num = d_item_sum[idx].sum(axis=1)
    boot_den = tok_vec[idx].sum(axis=1)
    boot_d = boot_num / np.maximum(1.0, boot_den)
    boot_lo, boot_hi = float(np.percentile(boot_d, 2.5)), float(np.percentile(boot_d, 97.5))
    boot_p = min(1.0, 2.0 * min(float(np.mean(boot_d <= 0.0)), float(np.mean(boot_d >= 0.0))))

    seed_excl0 = (seed_hi < 0.0) or (seed_lo > 0.0)
    boot_excl0 = (boot_hi < 0.0) or (boot_lo > 0.0)
    return {
        "mean_a": round(float(a_vals.mean()), 6),
        "sd_a": round(float(a_vals.std(ddof=1)), 6),
        "mean_b": round(float(b_vals.mean()), 6),
        "sd_b": round(float(b_vals.std(ddof=1)), 6),
        "diff_mean": round(mean_d, 6),
        "diff_sd": round(sd_d, 6),
        "t_stat": round(float(t_stat), 4),
        "seed_ci95": [round(float(seed_lo), 6), round(float(seed_hi), 6)],
        "item_boot_ci95": [round(boot_lo, 6), round(boot_hi, 6)],
        "item_boot_p": round(max(boot_p, 1.0 / n_boot), 5),
        "dual_ci95_excludes_zero": bool(seed_excl0 and boot_excl0),
        "dual_ci95_strictly_negative": bool(seed_hi < 0.0 and boot_hi < 0.0),
        "dual_ci95_strictly_positive": bool(seed_lo > 0.0 and boot_lo > 0.0),
    }


def classify_20k_verdict(
    c_ce: dict,
    c_pos_shuf: dict,
    c_cm: dict,
    c_llama: dict,
    c_kd: dict,
    c_kdc_vs_kd: dict = None,
    c_kdc_vs_kds: dict = None,
) -> dict:
    """Exact mutually exclusive & exhaustive Tier 1-3 + Secondary & Exp-B verdicts."""
    if (
        c_ce["diff_mean"] <= -0.05 and c_ce["dual_ci95_strictly_negative"]
        and c_pos_shuf["diff_mean"] <= -0.05 and c_pos_shuf["dual_ci95_strictly_negative"]
        and c_cm["diff_mean"] <= -0.03 and c_cm["dual_ci95_strictly_negative"]
    ):
        tier = "Tier 1: Practically Useful Persistent Scaffold Gain"
    elif (
        c_ce["diff_mean"] <= -0.02 and c_ce["dual_ci95_strictly_negative"]
        and c_pos_shuf["diff_mean"] <= -0.02 and c_pos_shuf["dual_ci95_strictly_negative"]
        and c_cm["diff_mean"] < 0.0 and c_cm["dual_ci95_strictly_negative"]
    ):
        tier = "Tier 2: Small Residual Benefit"
    else:
        tier = "Tier 3: Transient Early-Training Regularizer Only / Falsified at Scale"

    if c_llama["diff_mean"] <= -0.02 and c_llama["dual_ci95_strictly_negative"]:
        vs_llama = "consensus adds over one teacher"
    elif c_llama["diff_mean"] >= 0.02 and c_llama["dual_ci95_strictly_positive"]:
        vs_llama = "single teacher Llama-only beats 3-family consensus"
    else:
        vs_llama = "a single teacher suffices"

    if c_kd["diff_mean"] <= -0.02 and c_kd["dual_ci95_strictly_negative"]:
        vs_kd = "true_consensus_3fam beats qwen8b_logit_kd"
    elif c_kd["diff_mean"] >= 0.02 and c_kd["dual_ci95_strictly_positive"]:
        vs_kd = "qwen8b_logit_kd beats true_consensus_3fam"
    else:
        vs_kd = "indistinguishable at 0.02-nat threshold"

    exp_b_kd_plus = None
    if c_kdc_vs_kd is not None and c_kdc_vs_kds is not None:
        if (
            c_kdc_vs_kd["diff_mean"] <= -0.02 and c_kdc_vs_kd["dual_ci95_strictly_negative"]
            and c_kdc_vs_kds["diff_mean"] <= -0.02 and c_kdc_vs_kds["dual_ci95_strictly_negative"]
        ):
            exp_b_kd_plus = "alignment adds on top of logit distillation"
        else:
            exp_b_kd_plus = "alignment does not add beyond logit distillation (at 0.02-nat threshold)"

    return {
        "scope": (
            "30.53M parameters only; train (scaleup_train_48000) and primary test (fresh_code_vault_1000) "
            "are drawn from the same upstream source (KodCode/KodCode-V1); code_eval (399 functions from "
            "iamtarun) is the only cross-source check."
        ),
        "primary_tier_20k": tier,
        "secondary_consensus_vs_llama_20k": vs_llama,
        "secondary_consensus_vs_qwen8b_kd_20k": vs_kd,
        "secondary_expB_kd_plus_consensus_20k": exp_b_kd_plus,
    }
