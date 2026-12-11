"""Bet 2 Phase 1b: Always-On Lens 1 Scale-Up Autoresearch (Zero-Shot Paragraph vs Audited Natural-Train).

STRICT ZERO-SEALED-TEST EVALUATION:
  Never encodes or scores sealed NevIR test (1,383), PAWS-Wiki test (8,000), SciFact test (300/5,183),
  or Official HF MTEB-10 test splits during training or selection!
  All comparison and keep/discard selection happen strictly on:
    - NevIR validation (225 real Wikipedia negation quads, ret & sts)
    - PAWS-Wiki validation (8,000 real Wikipedia word-order pairs, sts)
    - Track 1 synthetic dev (1,000 items)
    - 640 strictly disjoint neutral anchor holdouts (128x3 + 256 Mouse replay)
    - 200 train-only SciFact hard-negative triples

Fail-Closed Leakage Firewall (when using NevIR_train / PAWS_train):
  Reads NevIR val/test, PAWS val/test, SciFact corpus/queries, and Official HF MTEB-10 splits strictly
  read-only solely to construct normalized-text + 8-gram exclusion sets, removing ANY NevIR_train or
  PAWS_train row that shares an exact normalized string or any 8-gram with ANY eval text!

Modes:
  --mode self_test      Verifies leakage firewall, paragraph wrapper, PAWS pairwise AUC loss, step-0
                        zero live anchor drift, frozen stay-out/emb_proj 0.0 diff, Stage 2 checkpoint
                        round-trip, & <= 32 MB post-run VRAM.
  --mode eval_baseline  Scores Base and banked Phase 1a winner (0dc7f540) on the Phase 1b val suite.
  --mode run_exp        Runs one specified Phase 1b experiment variant (--variant) on locked 250 W cap:
                          - zs_para_5050      : 100% zero-shot (Track 1 + neutral Dolly paragraph wrapping
                                                + 50/50 Ret/STS negation prompts + STSB-weighted live replay)
                          - nat_core10        : Audited NevIR_train + PAWS_train + Track 1 on LENS1_CORE_10
                          - nat_head12        : Same on LENS1_12 (+L15H1, L17H0)
                          - nat_head14        : Same on LENS1_SUPERSET_14 (+L19H3, L21H1)
                        Saves a compact ~557-780 KB folded r=16 .pt adapter (exact bet2_eg2_lens1_r16_adapter_v1
                        schema compatible with Stage 2 sealed MTEB grid & Mouse Mac loader!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import mteb
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from eg2_model_utils import (
    EG2_DEFAULT_LOCAL_DIR,
    EG2_DEFAULT_PARQUET_DIR,
    EG2_OUT_DIM,
    EG2_WT_SHA256,
    MRL_DIM,
    PROMPT_DOCUMENT_NONE,
    PROMPT_FACT_QUERY,
    PROMPT_SEARCH_QUERY,
    PROMPT_STS,
    assert_no_raw_text_or_path_leaks,
    check_gpu_power_cap,
    clear_cuda_cache_and_assert_vram,
    encode_texts_fp32,
    enforce_tf32_off,
    load_eg2_text_fp32,
    save_json_atomic,
    sha256_file,
    truncate_mrl_l2,
)
from phase0_before_mteb_and_wov_census_cuda import (
    OFFICIAL_MTEB_TASKS,
    load_nevir_split,
    load_paws_split,
    load_scifact_split,
    score_nevir_embeddings,
    score_paws_embeddings,
)
from phase0c_multiko_and_kfac_prep_cuda import (
    DEFAULT_DOLLY_PARQUET,
    DEFAULT_KFAC_OUT as KFAC_3POOL_PATH,
    LENS1_CORE_10,
    LENS1_SUPERSET_14,
    PROTECTED_STAYOUT_10,
    SEED_KFAC,
    _norm_text,
    assert_rosters_disjoint,
    build_neutral_kfac_pools,
    parse_head,
)
from phase1a_pilot_and_select_cuda import (
    ANCHOR_REPLAY_MAX_LEN,
    DEFAULT_ADAPTER_DIR,
    DEFAULT_KFAC_4POOL_OUT,
    DEFAULT_LAMBDA_FROB_REPLAY,
    DEFAULT_LR_REPLAY,
    DEFAULT_SEED307_DIR,
    DEFAULT_WARMUP_REPLAY,
    EXPECTED_SEED307_SHAS,
    LENS1_12,
    SEED_PILOT,
    DirectLowRankQRowAdapter,
    PreloadedDualKFACPenalty,
    apply_deltas_temporarily,
    build_live_anchor_replay_bank,
    build_or_load_4pool_kfac,
    build_stage1_eval_bundle,
    evaluate_model_on_stage1_bundle,
    forward_pool_dualdim,
    revert_deltas,
    save_r16_adapter_checkpoint,
    symmetric_2x2_quad_loss,
    symmetric_order_4tuple_loss,
    verify_and_load_jsonl,
)
from phase1a_sealed_mteb_grid_cuda import (
    assert_protected_weights_untouched,
    load_r16_adapter_dense,
    load_verified_oos_axes,
    project_embeddings,
    snapshot_protected_weights,
)

_WORD_RE = re.compile(r"[a-z0-9]+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_MTEB_TEXT_KEYS = frozenset(
    ("text", "title", "body", "sentence", "sentences", "sentence1", "sentence2", "sent1", "sent2", "query", "positive", "negative")
)
_MTEB_SKIP_KEYS = frozenset(
    ("relevant_docs", "qrels", "top_ranked", "score", "scores", "label", "labels", "id", "_id", "sid", "split", "genre", "dataset", "year")
)


def _alnum_norm(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def _strip_eg2_prefix(text: str) -> str:
    return text.split("| text: ", 1)[-1].split("| query: ", 1)[-1].strip()


def _word_8grams(text: str) -> set[tuple[str, ...]]:
    toks = _WORD_RE.findall(text.lower())
    if len(toks) < 8:
        return set()
    return {tuple(toks[i : i + 8]) for i in range(len(toks) - 7)}


def _backup_if_exists(path: Path) -> Path | None:
    """Non-clobber guard: preserve any existing file under {stem}.prev_{sha12}{suffix} before overwriting."""
    if not path.exists():
        return None
    old_sha = sha256_file(path)[:12]
    bak = path.with_name(f"{path.stem}.prev_{old_sha}{path.suffix}")
    if not bak.exists():
        shutil.copy2(path, bak)
    return bak


def _fmt_float_tag(val: float) -> str:
    if val == 0.0:
        return "0"
    if abs(val) >= 1.0 and abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:g}".replace("-", "m").replace(".", "p")


def _extract_t1_dev_texts(dev_rows: Sequence[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for r in dev_rows:
        for k in ("q_a", "q_b", "d_a", "d_b", "anchor", "paraphrase_pos", "hard_swap_neg", "swapped_paraphrase"):
            v = r.get(k)
            if isinstance(v, str) and v.strip():
                out.append(v)
    return out


def _flatten_holdout_anchor_texts(anchor_texts: Sequence[str] | dict[str, Sequence[str]]) -> list[str]:
    out: list[str] = []
    groups: Sequence[Sequence[str]] = list(anchor_texts.values()) if isinstance(anchor_texts, dict) else [anchor_texts]
    for texts in groups:
        for t in texts:
            st = _strip_eg2_prefix(str(t))
            if st:
                out.append(st)
    return out


def build_eval_exclusion_firewall(
    parquet_dir: Path,
    extra_eval_texts: dict[str, Sequence[str]] | None = None,
) -> tuple[set[str], set[str], set[tuple[str, ...]], dict[str, int]]:
    """Build strict normalized-string + alnum-string + 8-gram firewall across ALL val/test/SciFact/MTEB-10/dev/anchor texts."""
    norm_set: set[str] = set()
    alnum_set: set[str] = set()
    ng8_set: set[tuple[str, ...]] = set()
    counts: dict[str, int] = {}

    def _add(name: str, texts: Sequence[str]) -> None:
        c = 0
        for t in texts:
            if not t:
                continue
            nt = _norm_text(str(t))
            if nt:
                norm_set.add(nt)
                an = _alnum_norm(nt)
                if an:
                    alnum_set.add(an)
                ng8_set.update(_word_8grams(nt))
                c += 1
        counts[name] = c

    # 1. NevIR val + test
    for sp in ("validation", "test"):
        nv = load_nevir_split(parquet_dir, sp)
        _add(f"nevir_{sp}", nv["q1"] + nv["q2"] + nv["doc1"] + nv["doc2"])
    # 2. PAWS val + test
    for sp in ("validation", "test"):
        pw = load_paws_split(parquet_dir, sp)
        _add(f"paws_{sp}", pw["s1"] + pw["s2"])
    # 3. SciFact ALL queries (train + test + unjudged) + corpus titles, bodies, and mouse concatenations
    sf = load_scifact_split(parquet_dir, "test")
    sf_all_q = pq.read_table(parquet_dir / "beir_scifact" / "queries.parquet").to_pydict()
    sf_q_texts = [str(tx or "") for tx in sf_all_q["text"]]
    _add("scifact_all", sf_q_texts + sf["doc_titles"] + sf["doc_bodies"] + sf["doc_texts_mouse"])
    # 4. Extra eval sets (t1_dev, 640 holdout anchors, etc.)
    if extra_eval_texts:
        for k, tseq in extra_eval_texts.items():
            _add(str(k), tseq)
    # 5. Official HF MTEB-10 tasks (from local offline cache, strictly read-only, fail-closed >0 strings/task!)
    tasks = mteb.get_tasks(tasks=[name for name, _ in OFFICIAL_MTEB_TASKS])
    mteb_texts = 0
    for task in tasks:
        task.load_data()
        t_list: list[str] = []

        def _walk(x: Any, allow_bare_str: bool = False) -> None:
            if isinstance(x, str):
                if allow_bare_str and len(x.strip()) >= 4:
                    t_list.append(x)
            elif isinstance(x, dict):
                # Check dict BEFORE hasattr(..., "column_names") because HuggingFace DatasetDict inherits dict!
                for k, v in x.items():
                    ks = str(k)
                    if ks in _MTEB_SKIP_KEYS:
                        continue
                    if ks in _MTEB_TEXT_KEYS:
                        _walk(v, allow_bare_str=True)
                    elif ks == "queries":
                        _walk(v, allow_bare_str=True)
                    elif isinstance(v, str):
                        if allow_bare_str and len(v.strip()) >= 4:
                            t_list.append(v)
                    elif isinstance(v, (dict, list, tuple)) or hasattr(v, "column_names"):
                        _walk(v, allow_bare_str=allow_bare_str)
            elif hasattr(x, "column_names"):
                cols = list(x.column_names)
                for col in cols:
                    if col in _MTEB_TEXT_KEYS:
                        _walk(list(x[col]), allow_bare_str=True)
                body_col = "text" if "text" in cols else ("body" if "body" in cols else None)
                if "title" in cols and body_col is not None:
                    for ti, tx in zip(x["title"], x[body_col]):
                        if isinstance(ti, str) and isinstance(tx, str):
                            comb = f"{ti.strip()} {tx.strip()}".strip()
                            if len(comb) >= 4:
                                t_list.append(comb)
            elif isinstance(x, (list, tuple)):
                for it in x:
                    _walk(it, allow_bare_str=allow_bare_str)

        for attr in ("corpus", "queries", "dataset"):
            obj = getattr(task, attr, None)
            if obj is not None:
                _walk(obj, allow_bare_str=(attr == "queries"))

        if len(t_list) == 0:
            raise AssertionError(f"MTEB firewall extracted 0 strings from task {task.metadata.name}!")
        _add(f"mteb_{task.metadata.name}", t_list)
        mteb_texts += len(t_list)
    counts["mteb_total_strings"] = mteb_texts
    return norm_set, alnum_set, ng8_set, counts


def _text_is_clean(text: str, norm_fw: set[str], alnum_fw: set[str], ng8_fw: set[tuple[str, ...]]) -> bool:
    nt = _norm_text(text)
    if nt in norm_fw:
        return False
    an = _alnum_norm(nt)
    if an and an in alnum_fw:
        return False
    if not _word_8grams(nt).isdisjoint(ng8_fw):
        return False
    return True


def filter_natural_train_splits(
    parquet_dir: Path,
    norm_fw: set[str],
    alnum_fw: set[str],
    ng8_fw: set[tuple[str, ...]],
) -> tuple[list[dict[str, str]], list[tuple[str, str]], list[tuple[str, str]], dict[str, Any]]:
    """Load NevIR_train & PAWS_train and drop ANY row colliding with norm_fw, alnum_fw, or ng8_fw (0/0 fail-closed!)."""
    def _is_clean(texts: Sequence[str]) -> bool:
        return all(_text_is_clean(t, norm_fw, alnum_fw, ng8_fw) for t in texts)

    nv_tr = load_nevir_split(parquet_dir, "train")
    nv_clean: list[dict[str, str]] = []
    nv_dropped = 0
    for q1, q2, d1, d2 in zip(nv_tr["q1"], nv_tr["q2"], nv_tr["doc1"], nv_tr["doc2"]):
        if _is_clean((q1, q2, d1, d2)):
            nv_clean.append({"q_a": q1, "q_b": q2, "d_a": d1, "d_b": d2})
        else:
            nv_dropped += 1

    pw_tr = load_paws_split(parquet_dir, "train")
    pw_pos_clean: list[tuple[str, str]] = []
    pw_neg_clean: list[tuple[str, str]] = []
    pw_dropped = 0
    for s1, s2, y in zip(pw_tr["s1"], pw_tr["s2"], pw_tr["labels"]):
        if _is_clean((s1, s2)):
            if int(y) == 1:
                pw_pos_clean.append((s1, s2))
            else:
                pw_neg_clean.append((s1, s2))
        else:
            pw_dropped += 1

    if len(nv_clean) < 100 or len(pw_pos_clean) < 1000 or len(pw_neg_clean) < 1000:
        raise AssertionError(
            f"Too few clean natural train items after firewall: nv={len(nv_clean)}, pw_pos={len(pw_pos_clean)}, pw_neg={len(pw_neg_clean)}"
        )

    sha_nv = hashlib.sha256(
        "\n".join(f"{r['q_a']}|{r['q_b']}|{r['d_a']}|{r['d_b']}" for r in nv_clean).encode("utf-8")
    ).hexdigest()
    sha_pw = hashlib.sha256(
        "\n".join(f"{a}|{b}" for a, b in (pw_pos_clean + pw_neg_clean)).encode("utf-8")
    ).hexdigest()
    audit = {
        "nevir_train_raw": len(nv_tr["q1"]),
        "nevir_train_clean": len(nv_clean),
        "nevir_train_dropped": nv_dropped,
        "nevir_train_clean_sha256": sha_nv,
        "paws_train_raw": len(pw_tr["s1"]),
        "paws_train_pos_clean": len(pw_pos_clean),
        "paws_train_neg_clean": len(pw_neg_clean),
        "paws_train_dropped": pw_dropped,
        "paws_train_clean_sha256": sha_pw,
    }
    return nv_clean, pw_pos_clean, pw_neg_clean, audit


def extract_disjoint_background_sentences(
    dolly_fit_texts: Sequence[str],
    norm_fw: set[str] | None = None,
    alnum_fw: set[str] | None = None,
    ng8_fw: set[tuple[str, ...]] | None = None,
) -> list[str]:
    """Extract clean neutral single sentences from disjoint cal_dolly_1024 fit texts (firewall-checked if provided)."""
    sents: list[str] = []
    for raw in dolly_fit_texts:
        body = _strip_eg2_prefix(raw)
        for s in _SENT_SPLIT_RE.split(body):
            s = s.strip()
            wc = len(s.split())
            if 10 <= wc <= 32 and s.endswith((".", "!", "?")) and "not " not in s.lower() and "never " not in s.lower():
                if norm_fw is not None and alnum_fw is not None and ng8_fw is not None:
                    if not _text_is_clean(s, norm_fw, alnum_fw, ng8_fw):
                        continue
                sents.append(s)
    if len(sents) < 200:
        raise AssertionError(f"Insufficient neutral Dolly background sentences: {len(sents)}")
    return sents


def load_and_firewall_seed315_jsonl(
    neg_path: Path,
    ord_path: Path,
    norm_fw: set[str],
    alnum_fw: set[str],
    ng8_fw: set[tuple[str, ...]],
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    """Load Mouse SEED=315 100%-OOD JSONLs (negation quads + order 3/4-tuples) & double-check against our 621k firewall."""
    if not neg_path.exists() or not ord_path.exists():
        raise FileNotFoundError(f"Missing SEED=315 JSONL(s): {neg_path.name}, {ord_path.name}")
    neg_file_sha = sha256_file(neg_path)
    ord_file_sha = sha256_file(ord_path)

    neg_clean: list[dict[str, str]] = []
    neg_raw_n = 0
    neg_dropped = 0
    with neg_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            neg_raw_n += 1
            r = json.loads(line)
            for k in ("q_a", "q_b", "d_a", "d_b"):
                if not isinstance(r.get(k), str) or not r[k].strip():
                    raise ValueError(f"SEED=315 neg row missing non-empty {k!r}")
            vals = (r["q_a"], r["q_b"], r["d_a"], r["d_b"])
            if all(_text_is_clean(t, norm_fw, alnum_fw, ng8_fw) for t in vals):
                neg_clean.append({"q_a": vals[0], "q_b": vals[1], "d_a": vals[2], "d_b": vals[3]})
            else:
                neg_dropped += 1

    ord_clean: list[dict[str, str]] = []
    ord_raw_n = 0
    ord_dropped = 0
    n_with_sp = 0
    with ord_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ord_raw_n += 1
            r = json.loads(line)
            anc = r.get("anchor")
            p_pos = r.get("paraphrase_pos")
            para = p_pos if (isinstance(p_pos, str) and p_pos.strip()) else r.get("paraphrase")
            h_neg = r.get("hard_swap_neg")
            swap = h_neg if (isinstance(h_neg, str) and h_neg.strip()) else r.get("hard_swap")
            sp = r.get("swapped_paraphrase")
            if not all(isinstance(v, str) and v.strip() for v in (anc, para, swap)):
                raise ValueError("SEED=315 ord row missing anchor / paraphrase_pos(or paraphrase) / hard_swap_neg(or hard_swap)")
            check_vals = [anc, para, swap] + ([sp] if isinstance(sp, str) and sp.strip() else [])
            if all(_text_is_clean(t, norm_fw, alnum_fw, ng8_fw) for t in check_vals):
                row_norm: dict[str, str] = {"anchor": anc, "paraphrase_pos": para, "hard_swap_neg": swap}
                if isinstance(sp, str) and sp.strip():
                    row_norm["swapped_paraphrase"] = sp
                    n_with_sp += 1
                ord_clean.append(row_norm)
            else:
                ord_dropped += 1

    if len(neg_clean) < 100 or len(ord_clean) < 100:
        raise AssertionError(f"Too few clean SEED=315 rows after firewall: neg={len(neg_clean)}, ord={len(ord_clean)}")

    audit = {
        "seed315_neg_filename": neg_path.name,
        "seed315_neg_file_sha256": neg_file_sha,
        "seed315_neg_raw": neg_raw_n,
        "seed315_neg_clean": len(neg_clean),
        "seed315_neg_dropped": neg_dropped,
        "seed315_ord_filename": ord_path.name,
        "seed315_ord_file_sha256": ord_file_sha,
        "seed315_ord_raw": ord_raw_n,
        "seed315_ord_clean": len(ord_clean),
        "seed315_ord_dropped": ord_dropped,
        "seed315_ord_with_swapped_paraphrase": n_with_sp,
    }
    return neg_clean, ord_clean, audit


def paws_pairwise_auroc_loss(
    e_pos1: torch.Tensor,
    e_pos2: torch.Tensor,
    e_neg1: torch.Tensor,
    e_neg2: torch.Tensor,
    tau: float = 0.05,
) -> torch.Tensor:
    """Smooth pairwise AUROC loss: push cos(paraphrase) above cos(hard word-swap) WITHOUT collapsing STS cosine scale."""
    if tau <= 0.0:
        raise ValueError(f"tau must be > 0, got {tau}")
    if e_pos1.shape[0] == 0 or e_neg1.shape[0] == 0:
        raise ValueError(f"Empty batch in paws_pairwise_auroc_loss: pos={e_pos1.shape[0]}, neg={e_neg1.shape[0]}")
    c_pos = (e_pos1 * e_pos2).sum(dim=-1)  # (Bp,)
    c_neg = (e_neg1 * e_neg2).sum(dim=-1)  # (Bn,)
    diff = (c_neg.unsqueeze(1) - c_pos.unsqueeze(0)) / tau
    return F.softplus(diff).mean()


@torch.no_grad()
def evaluate_phase1b_val_suite(
    model: Any,
    tokenizer: Any,
    stage1_bundle: dict[str, Any],
    nv_val: dict[str, Any],
    pw_val: dict[str, Any],
    axes: dict[str, np.ndarray],
    device: str | torch.device,
) -> dict[str, Any]:
    """Score Stage 1 bundle (t1_dev + 640 holdout anchors + train SciFact) + real NevIR_val (225) & PAWS_val (8,000)."""
    st1 = evaluate_model_on_stage1_bundle(model, tokenizer, stage1_bundle, device)

    n_nv = len(nv_val["q1"])
    nv_ret_texts = (
        [f"{PROMPT_SEARCH_QUERY}{x}" for x in nv_val["q1"]]
        + [f"{PROMPT_SEARCH_QUERY}{x}" for x in nv_val["q2"]]
        + [f"{PROMPT_DOCUMENT_NONE}{x}" for x in nv_val["doc1"]]
        + [f"{PROMPT_DOCUMENT_NONE}{x}" for x in nv_val["doc2"]]
    )
    nv_sts_texts = (
        [f"{PROMPT_STS}{x}" for x in nv_val["q1"]]
        + [f"{PROMPT_STS}{x}" for x in nv_val["q2"]]
        + [f"{PROMPT_STS}{x}" for x in nv_val["doc1"]]
        + [f"{PROMPT_STS}{x}" for x in nv_val["doc2"]]
    )
    n_pw = len(pw_val["s1"])
    pw_texts = [f"{PROMPT_STS}{x}" for x in pw_val["s1"]] + [f"{PROMPT_STS}{x}" for x in pw_val["s2"]]

    e_nvr_768 = encode_texts_fp32(model, tokenizer, nv_ret_texts, device=device, max_length=512)
    e_nvs_768 = encode_texts_fp32(model, tokenizer, nv_sts_texts, device=device, max_length=512)
    e_pw_768 = encode_texts_fp32(model, tokenizer, pw_texts, device=device, max_length=512)

    real_val: dict[str, dict[str, Any]] = {}
    for smode in ("raw", "band_1"):
        real_val[smode] = {}
        for dkey, dim in [("d768", EG2_OUT_DIM), ("mrl256", MRL_DIM)]:
            enr = project_embeddings(e_nvr_768, axes, domain="doc", dim=dim, spectral_mode=smode)
            ens = project_embeddings(e_nvs_768, axes, domain="sts", dim=dim, spectral_mode=smode)
            epw = project_embeddings(e_pw_768, axes, domain="sts", dim=dim, spectral_mode=smode)
            sc_nvr = score_nevir_embeddings(enr[:n_nv], enr[n_nv : 2 * n_nv], enr[2 * n_nv : 3 * n_nv], enr[3 * n_nv :])
            sc_nvs = score_nevir_embeddings(ens[:n_nv], ens[n_nv : 2 * n_nv], ens[2 * n_nv : 3 * n_nv], ens[3 * n_nv :])
            sc_pw = score_paws_embeddings(epw[:n_pw], epw[n_pw:], pw_val["labels"])
            comp = 0.25 * sc_nvr["pair_acc"] + 0.25 * sc_nvs["pair_acc"] + 0.50 * sc_pw["auroc"]
            real_val[smode][dkey] = {
                "nevir_val_ret": sc_nvr,
                "nevir_val_sts": sc_nvs,
                "paws_val_sts": sc_pw,
                "val_composite": float(comp),
            }
    return {"stage1_bundle": st1, "real_val": real_val}


def train_phase1b_variant(
    model: Any,
    tokenizer: Any,
    *,
    variant: str,
    target_heads: Sequence[str],
    neg_rows: Sequence[dict[str, Any]],
    ord_rows: Sequence[dict[str, Any]],
    bg_sents: Sequence[str],
    nv_clean: Sequence[dict[str, str]] | None,
    pw_pos_clean: Sequence[tuple[str, str]] | None,
    pw_neg_clean: Sequence[tuple[str, str]] | None,
    kfac_pen: PreloadedDualKFACPenalty,
    anchor_bank: dict[str, dict[str, Any]],
    mu_kfac: float = 100.0,
    lambda_anc: float = 30.0,
    lambda_frob: float = DEFAULT_LAMBDA_FROB_REPLAY,
    stsb_replay_boost: bool = True,
    steps: int = 500,
    lr: float = DEFAULT_LR_REPLAY,
    warmup_steps: int = DEFAULT_WARMUP_REPLAY,
    rank: int = 16,
    tau: float = 0.05,
    tau_neg: float = 0.05,
    neg_weight: float = 0.50,
    nevir_batch_n: int = 4,
    seed: int = SEED_PILOT,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """Train a Phase 1b Always-On Lens 1 r=16 adapter with Dual-KFAC + Live Anchor Replay."""
    if tau <= 0.0 or tau_neg <= 0.0:
        raise ValueError(f"tau and tau_neg must be > 0, got tau={tau}, tau_neg={tau_neg}")
    if not (0.0 < neg_weight < 1.0):
        raise ValueError(f"neg_weight must be in (0, 1), got {neg_weight}")
    if not (1 <= nevir_batch_n <= 8):
        raise ValueError(f"nevir_batch_n must be in 1..8, got {nevir_batch_n}")
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    anc_rng = np.random.default_rng(seed + 7919)

    use_nat = variant.startswith("nat_")
    use_s315 = variant == "zs_seed315"
    if use_nat and (not nv_clean or not pw_pos_clean or not pw_neg_clean):
        raise ValueError(f"Variant {variant} requires clean natural train splits!")
    if use_s315 and (len(neg_rows) < 8 or len(ord_rows) < 8):
        raise ValueError(f"Variant {variant} requires >=8 SEED=315 neg & ord rows!")

    model.requires_grad_(False)
    model.eval()
    adapter = DirectLowRankQRowAdapter(
        model, target_heads, device=device, rank=rank, init_row_norm=1.0, seed=seed
    )
    adapter.attach(model)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0)

    def _Stream(n: int):
        return [rng.permutation(n), 0, n]

    def _take(st: list[Any], k: int) -> np.ndarray:
        if k <= 0 or k > st[2]:
            raise ValueError(f"Invalid stream batch size k={k} for pool size n={st[2]}")
        if st[1] + k > st[2]:
            st[0] = rng.permutation(st[2])
            st[1] = 0
        out = st[0][st[1] : st[1] + k]
        st[1] += k
        return out

    s_neg = _Stream(len(neg_rows))
    s_ord = _Stream(len(ord_rows))
    s_bg = _Stream(len(bg_sents))
    s_nv = _Stream(len(nv_clean)) if use_nat and nv_clean else None
    s_pwp = _Stream(len(pw_pos_clean)) if use_nat and pw_pos_clean else None
    s_pwn = _Stream(len(pw_neg_clean)) if use_nat and pw_neg_clean else None

    # Per-pool live anchor counts (sum=16; stsb_replay_boost allocates 5 STSB, 5 Mouse, 3 Dolly, 3 SciFact)
    anc_pool_names = sorted(anchor_bank.keys())
    if stsb_replay_boost and set(anc_pool_names) == {
        "cal_dolly_1024", "cal_mouse_replay_2048", "cal_scifact_train_512", "cal_stsb_train_1024"
    }:
        anc_k_by_pool = {
            "cal_dolly_1024": 3,
            "cal_scifact_train_512": 3,
            "cal_stsb_train_1024": 5,
            "cal_mouse_replay_2048": 5,
        }
    else:
        anc_k_by_pool = {pn: 4 for pn in anc_pool_names}
    anc_orders = {pn: anc_rng.permutation(int(anchor_bank[pn]["n"])) for pn in anc_pool_names}
    anc_ptrs = {pn: 0 for pn in anc_pool_names}

    def _lr_at(step_i: int) -> float:
        if step_i < warmup_steps:
            return lr * float(step_i + 1) / float(max(1, warmup_steps))
        prog = float(step_i - warmup_steps) / float(max(1, steps - warmup_steps))
        return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    trace_log: list[dict[str, float]] = []
    step0_loss_anc = 0.0
    last_loss_anc = 0.0
    try:
        for step_i in range(steps):
            cur_lr = _lr_at(step_i)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)

            if use_s315:
                # 100%-OOD Mouse SEED=315 Naturalistic Multi-Sentence Negation + Syntax/Order Swap!
                bn = 8
                b_neg = [neg_rows[int(i)] for i in _take(s_neg, bn)]
                b_ord = [ord_rows[int(i)] for i in _take(s_ord, bn)]
                neg_qa, neg_qb, neg_da, neg_db = [], [], [], []
                for j, r in enumerate(b_neg):
                    mod4 = (step_i * bn + j) % 4
                    if mod4 == 0:
                        qp, dp = PROMPT_SEARCH_QUERY, PROMPT_DOCUMENT_NONE
                    elif mod4 == 1:
                        qp, dp = PROMPT_FACT_QUERY, PROMPT_DOCUMENT_NONE
                    else:
                        qp, dp = PROMPT_STS, PROMPT_STS
                    neg_qa.append(f"{qp}{r['q_a']}")
                    neg_qb.append(f"{qp}{r['q_b']}")
                    neg_da.append(f"{dp}{r['d_a']}")
                    neg_db.append(f"{dp}{r['d_b']}")

                # Pass 1: 32 multi-sentence negation texts (max_length=384)
                inp_n = tokenizer(
                    neg_qa + neg_qb + neg_da + neg_db,
                    padding=True, truncation=True, max_length=384, return_tensors="pt",
                ).to(device)
                en7, en2 = forward_pool_dualdim(model, inp_n["input_ids"], inp_n["attention_mask"])
                l_neg7 = symmetric_2x2_quad_loss(en7[0:bn], en7[bn:2*bn], en7[2*bn:3*bn], en7[3*bn:4*bn], tau=tau_neg)
                l_neg2 = symmetric_2x2_quad_loss(en2[0:bn], en2[bn:2*bn], en2[2*bn:3*bn], en2[3*bn:4*bn], tau=tau_neg)

                # Pass 2: 8 order 3-tuples or 4-tuples (100% PROMPT_STS so pairwise AUROC compares identical prompt scale!)
                has_sp = all("swapped_paraphrase" in r for r in b_ord)
                o_a, o_p, o_s, o_sp = [], [], [], []
                for r in b_ord:
                    o_a.append(f"{PROMPT_STS}{r['anchor']}")
                    o_p.append(f"{PROMPT_STS}{r['paraphrase_pos']}")
                    o_s.append(f"{PROMPT_STS}{r['hard_swap_neg']}")
                    if has_sp:
                        o_sp.append(f"{PROMPT_STS}{r['swapped_paraphrase']}")
                ord_batch = o_a + o_p + o_s + (o_sp if has_sp else [])
                inp_o = tokenizer(
                    ord_batch, padding=True, truncation=True, max_length=160, return_tensors="pt",
                ).to(device)
                eo7, eo2 = forward_pool_dualdim(model, inp_o["input_ids"], inp_o["attention_mask"])
                ea7, ep7, es7 = eo7[0:bn], eo7[bn:2*bn], eo7[2*bn:3*bn]
                ea2, ep2, es2 = eo2[0:bn], eo2[bn:2*bn], eo2[2*bn:3*bn]
                l_tri7 = F.softplus(((ea7 * es7).sum(dim=-1) - (ea7 * ep7).sum(dim=-1)) / tau).mean()
                l_tri2 = F.softplus(((ea2 * es2).sum(dim=-1) - (ea2 * ep2).sum(dim=-1)) / tau).mean()
                l_auc7 = paws_pairwise_auroc_loss(ea7, ep7, ea7, es7, tau=tau)
                l_auc2 = paws_pairwise_auroc_loss(ea2, ep2, ea2, es2, tau=tau)
                if has_sp:
                    esp7, esp2 = eo7[3*bn:4*bn], eo2[3*bn:4*bn]
                    l_q7 = symmetric_order_4tuple_loss(ea7, ep7, es7, esp7, tau=tau)
                    l_q2 = symmetric_order_4tuple_loss(ea2, ep2, es2, esp2, tau=tau)
                    l_ord7 = (l_tri7 + l_auc7 + l_q7) / 3.0
                    l_ord2 = (l_tri2 + l_auc2 + l_q2) / 3.0
                else:
                    l_ord7 = 0.5 * (l_tri7 + l_auc7)
                    l_ord2 = 0.5 * (l_tri2 + l_auc2)
                loss_task = 0.5 * (neg_weight * (l_neg7 + l_neg2) + (1.0 - neg_weight) * (l_ord7 + l_ord2))
            elif not use_nat:
                # Pure Zero-Shot Paragraph-Wrapped + 50/50 Ret/STS Negation Prompts!
                bn = 8
                b_neg = [neg_rows[int(i)] for i in _take(s_neg, bn)]
                b_ord = [ord_rows[int(i)] for i in _take(s_ord, bn)]
                neg_qa, neg_qb, neg_da, neg_db = [], [], [], []
                for j, r in enumerate(b_neg):
                    # Exact 50/50 asymmetric Retrieval/Fact vs symmetric STS/STS!
                    mod4 = (step_i * bn + j) % 4
                    if mod4 == 0:
                        qp, dp = PROMPT_SEARCH_QUERY, PROMPT_DOCUMENT_NONE
                    elif mod4 == 1:
                        qp, dp = PROMPT_FACT_QUERY, PROMPT_DOCUMENT_NONE
                    else:
                        qp, dp = PROMPT_STS, PROMPT_STS
                    da, db = r["d_a"], r["d_b"]
                    # Wrap 60% of docs in identical neutral Dolly background sentences (100-180w paragraphs!)
                    if ((step_i * bn + j) % 5) < 3:
                        bgs = [bg_sents[int(k)] for k in _take(s_bg, 3)]
                        da = f"{bgs[0]} {da} {bgs[1]} {bgs[2]}"
                        db = f"{bgs[0]} {db} {bgs[1]} {bgs[2]}"
                    neg_qa.append(f"{qp}{r['q_a']}")
                    neg_qb.append(f"{qp}{r['q_b']}")
                    neg_da.append(f"{dp}{da}")
                    neg_db.append(f"{dp}{db}")

                ord_a, ord_p, ord_s, ord_sp = [], [], [], []
                for j, r in enumerate(b_ord):
                    pref = PROMPT_STS if ((step_i * bn + j) % 4) < 3 else PROMPT_SEARCH_QUERY
                    ord_a.append(f"{pref}{r['anchor']}")
                    ord_p.append(f"{pref}{r['paraphrase_pos']}")
                    ord_s.append(f"{pref}{r['hard_swap_neg']}")
                    ord_sp.append(f"{pref}{r['swapped_paraphrase']}")

                all_batch = neg_qa + neg_qb + neg_da + neg_db + ord_a + ord_p + ord_s + ord_sp
                inp = tokenizer(all_batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
                e7, e2 = forward_pool_dualdim(model, inp["input_ids"], inp["attention_mask"])
                l_neg7 = symmetric_2x2_quad_loss(e7[0:bn], e7[bn:2*bn], e7[2*bn:3*bn], e7[3*bn:4*bn], tau=tau_neg)
                l_ord7 = symmetric_order_4tuple_loss(e7[4*bn:5*bn], e7[5*bn:6*bn], e7[6*bn:7*bn], e7[7*bn:8*bn], tau=tau)
                l_neg2 = symmetric_2x2_quad_loss(e2[0:bn], e2[bn:2*bn], e2[2*bn:3*bn], e2[3*bn:4*bn], tau=tau_neg)
                l_ord2 = symmetric_order_4tuple_loss(e2[4*bn:5*bn], e2[5*bn:6*bn], e2[6*bn:7*bn], e2[7*bn:8*bn], tau=tau)
                loss_task = 0.5 * (neg_weight * (l_neg7 + l_neg2) + (1.0 - neg_weight) * (l_ord7 + l_ord2))
            else:
                # Audited Natural-Train + Track 1 Mix:
                #   1) nevir_batch_n clean NevIR_train quads + (8 - nevir_batch_n) Track 1 neg quads = 8 neg quads (32 texts, 50/50 Ret & STS)
                #   2) 8 clean PAWS_train pos + 8 clean PAWS_train hard-swap neg pairs (32 texts, pairwise AUROC loss!)
                #   3) 4 Track 1 synthetic order 4-tuples (16 texts, within-4-tuple swap contrast)
                assert s_nv is not None and s_pwp is not None and s_pwn is not None
                assert nv_clean is not None and pw_pos_clean is not None and pw_neg_clean is not None
                n_real_nv = int(nevir_batch_n)
                n_syn_nv = 8 - n_real_nv
                b_nv = [nv_clean[int(i)] for i in _take(s_nv, n_real_nv)]
                b_sn = [neg_rows[int(i)] for i in _take(s_neg, n_syn_nv)] if n_syn_nv > 0 else []
                # Exact 25/25/50 Search/Fact/STS balance on BOTH sub-streams for any nevir_batch_n in 1..8
                neg_items = [((step_i * n_real_nv + j) % 4, r) for j, r in enumerate(b_nv)] + [
                    ((step_i * n_syn_nv + j) % 4, r) for j, r in enumerate(b_sn)
                ]
                neg_qa, neg_qb, neg_da, neg_db = [], [], [], []
                for mod4, r in neg_items:
                    if mod4 == 0:
                        qp, dp = PROMPT_SEARCH_QUERY, PROMPT_DOCUMENT_NONE
                    elif mod4 == 1:
                        qp, dp = PROMPT_FACT_QUERY, PROMPT_DOCUMENT_NONE
                    else:
                        qp, dp = PROMPT_STS, PROMPT_STS
                    neg_qa.append(f"{qp}{r['q_a']}")
                    neg_qb.append(f"{qp}{r['q_b']}")
                    neg_da.append(f"{dp}{r['d_a']}")
                    neg_db.append(f"{dp}{r['d_b']}")

                b_pwp = [pw_pos_clean[int(i)] for i in _take(s_pwp, 8)]
                b_pwn = [pw_neg_clean[int(i)] for i in _take(s_pwn, 8)]
                pw_p1 = [f"{PROMPT_STS}{a}" for a, _ in b_pwp]
                pw_p2 = [f"{PROMPT_STS}{b}" for _, b in b_pwp]
                pw_n1 = [f"{PROMPT_STS}{a}" for a, _ in b_pwn]
                pw_n2 = [f"{PROMPT_STS}{b}" for _, b in b_pwn]

                b_ord = [ord_rows[int(i)] for i in _take(s_ord, 4)]
                o_a = [f"{PROMPT_STS}{r['anchor']}" for r in b_ord]
                o_p = [f"{PROMPT_STS}{r['paraphrase_pos']}" for r in b_ord]
                o_s = [f"{PROMPT_STS}{r['hard_swap_neg']}" for r in b_ord]
                o_sp = [f"{PROMPT_STS}{r['swapped_paraphrase']}" for r in b_ord]

                # Pass 1: 32 negation texts (max_length=384 for real multi-sentence NevIR paragraphs!)
                inp_n = tokenizer(
                    neg_qa + neg_qb + neg_da + neg_db,
                    padding=True, truncation=True, max_length=384, return_tensors="pt",
                ).to(device)
                en7, en2 = forward_pool_dualdim(model, inp_n["input_ids"], inp_n["attention_mask"])
                l_neg7 = symmetric_2x2_quad_loss(en7[0:8], en7[8:16], en7[16:24], en7[24:32], tau=tau_neg)
                l_neg2 = symmetric_2x2_quad_loss(en2[0:8], en2[8:16], en2[16:24], en2[24:32], tau=tau_neg)

                # Pass 2: 48 order texts (32 PAWS + 16 Track 1 order, short max_length=128!)
                inp_o = tokenizer(
                    pw_p1 + pw_p2 + pw_n1 + pw_n2 + o_a + o_p + o_s + o_sp,
                    padding=True, truncation=True, max_length=128, return_tensors="pt",
                ).to(device)
                eo7, eo2 = forward_pool_dualdim(model, inp_o["input_ids"], inp_o["attention_mask"])
                l_pw7 = paws_pairwise_auroc_loss(eo7[0:8], eo7[8:16], eo7[16:24], eo7[24:32], tau=tau)
                l_pw2 = paws_pairwise_auroc_loss(eo2[0:8], eo2[8:16], eo2[16:24], eo2[24:32], tau=tau)
                l_so7 = symmetric_order_4tuple_loss(eo7[32:36], eo7[36:40], eo7[40:44], eo7[44:48], tau=tau)
                l_so2 = symmetric_order_4tuple_loss(eo2[32:36], eo2[36:40], eo2[40:44], eo2[44:48], tau=tau)

                # Configurable negation vs order weighting (default 50/50)
                l_ord7 = 0.7 * l_pw7 + 0.3 * l_so7
                l_ord2 = 0.7 * l_pw2 + 0.3 * l_so2
                loss_task = 0.5 * (neg_weight * (l_neg7 + l_neg2) + (1.0 - neg_weight) * (l_ord7 + l_ord2))

            dmap = adapter.delta_map()
            pen_kfac = kfac_pen.compute(dmap)
            pen_frob = torch.stack([(dW * dW).sum() for dW in dmap.values()]).sum()
            loss_total = loss_task + mu_kfac * pen_kfac
            if lambda_frob > 0.0:
                loss_total = loss_total + lambda_frob * pen_frob

            loss_anc_val = 0.0
            if lambda_anc > 0.0:
                anc_texts_b: list[str] = []
                anc_b7_list: list[torch.Tensor] = []
                anc_b2_list: list[torch.Tensor] = []
                for pn in anc_pool_names:
                    pinfo = anchor_bank[pn]
                    k_p = anc_k_by_pool[pn]
                    if anc_ptrs[pn] + k_p > int(pinfo["n"]):
                        anc_orders[pn] = anc_rng.permutation(int(pinfo["n"]))
                        anc_ptrs[pn] = 0
                    idx_p = anc_orders[pn][anc_ptrs[pn] : anc_ptrs[pn] + k_p]
                    anc_ptrs[pn] += k_p
                    for ii in idx_p:
                        anc_texts_b.append(pinfo["texts"][int(ii)])
                    idx_t = torch.as_tensor(idx_p, dtype=torch.long)
                    anc_b7_list.append(pinfo["base_e768"][idx_t])
                    anc_b2_list.append(pinfo["base_e256"][idx_t])
                anc_inp = tokenizer(
                    anc_texts_b, padding=True, truncation=True, max_length=ANCHOR_REPLAY_MAX_LEN, return_tensors="pt"
                ).to(device)
                b_e7 = torch.cat(anc_b7_list, dim=0).to(device=device, dtype=torch.float32)
                b_e2 = torch.cat(anc_b2_list, dim=0).to(device=device, dtype=torch.float32)
                e7_anc, e2_anc = forward_pool_dualdim(model, anc_inp["input_ids"], anc_inp["attention_mask"])
                d7_anc = 0.5 * ((e7_anc - b_e7) ** 2).sum(dim=-1).mean()
                d2_anc = 0.5 * ((e2_anc - b_e2) ** 2).sum(dim=-1).mean()
                loss_anc = 0.5 * (d7_anc + d2_anc)
                loss_total = loss_total + lambda_anc * loss_anc
                loss_anc_val = float(loss_anc.detach().item())
                if step_i == 0:
                    step0_loss_anc = loss_anc_val
                last_loss_anc = loss_anc_val

            loss_total.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0).item())
            opt.step()

            if step_i in (0, 99, steps // 2 - 1, steps - 1):
                trace_log.append(
                    {
                        "step": float(step_i + 1),
                        "lr": cur_lr,
                        "loss_task": float(loss_task.detach().item()),
                        "pen_kfac": float(pen_kfac.detach().item()),
                        "mu_x_pen": float((mu_kfac * pen_kfac).detach().item()),
                        "loss_anc": loss_anc_val,
                        "lam_anc_x_loss": float(lambda_anc * loss_anc_val),
                        "gnorm_raw": gnorm,
                    }
                )
    finally:
        adapter.detach()

    full_map, svd_map, head_stats = adapter.export_full_and_svd_r16(rank=rank)
    lm = model.language_model
    rel_frobs_r16: list[float] = []
    for hname in target_heads:
        li, hi = parse_head(hname)
        sa = lm.layers[li].self_attn
        dh = int(sa.head_dim)
        base_f = float(
            torch.linalg.norm(sa.q_proj.weight[hi * dh : (hi + 1) * dh].detach().to(torch.float64)).item()
        )
        rel_f = float(head_stats[hname]["frob_r16"]) / max(base_f, 1e-12)
        head_stats[hname]["base_frob"] = base_f
        head_stats[hname]["rel_frob_r16"] = rel_f
        rel_frobs_r16.append(rel_f)
    head_frobs_r16 = [float(v["frob_r16"]) for v in head_stats.values()]
    max_svd_recon_err = float(max(float(v["svd_recon_max_err"]) for v in head_stats.values()))
    if max_svd_recon_err >= 1e-4:
        raise AssertionError(f"Phase 1b direct r={rank} SVD recon err too high: {max_svd_recon_err:.3e}")

    with torch.no_grad():
        r16_gpu = {h: svd_map[h]["dense_r16"].to(device) for h in target_heads}
        final_pen_r16 = float(kfac_pen.compute(r16_gpu).item())
        del r16_gpu
    del adapter, opt
    torch.cuda.empty_cache()

    return {
        "param_mode": f"phase1b_{variant}",
        "variant": variant,
        "rank": int(rank),
        "lambda_frob": float(lambda_frob),
        "lambda_anc": float(lambda_anc),
        "mu_kfac": float(mu_kfac),
        "lr": float(lr),
        "tau": float(tau),
        "tau_neg": float(tau_neg),
        "neg_weight": float(neg_weight),
        "nevir_batch_n": int(nevir_batch_n),
        "warmup_steps": int(warmup_steps),
        "steps": int(steps),
        "seed": int(seed),
        "target_heads": list(target_heads),
        "protected_stayout_10": list(PROTECTED_STAYOUT_10),
        "elapsed_sec": round(time.time() - t0, 2),
        "final_pen_kfac_r16": final_pen_r16,
        "step0_loss_anc": step0_loss_anc,
        "final_loss_anc": last_loss_anc,
        "max_head_frob": float(max(head_frobs_r16)),
        "mean_head_frob": float(np.mean(head_frobs_r16)),
        "max_rel_head_frob": float(max(rel_frobs_r16)),
        "mean_rel_head_frob": float(np.mean(rel_frobs_r16)),
        "total_frob": float(math.sqrt(sum(x * x for x in head_frobs_r16))),
        "max_svd_recon_err": max_svd_recon_err,
        "trace": trace_log,
        "head_stats": head_stats,
        "full_map": full_map,
        "svd_map": svd_map,
    }


def _select_heads_for_variant(variant: str) -> tuple[str, ...]:
    if variant in ("zs_para_5050", "nat_core10"):
        return LENS1_CORE_10
    if variant == "nat_head12":
        return LENS1_12
    if variant in ("nat_head14", "zs_seed315"):
        return LENS1_SUPERSET_14
    raise ValueError(f"Unknown Phase 1b variant: {variant!r}")


def _assert_pools3_matches_cache4(pools3: dict[str, dict[str, Any]], cache4: dict[str, Any]) -> None:
    for pname in ("cal_dolly_1024", "cal_scifact_train_512", "cal_stsb_train_1024"):
        got = pools3[pname]["fit_ids_sha256"]
        exp = cache4["pool_summaries"][pname]["fit_ids_sha256"]
        if got != exp:
            raise AssertionError(f"Pool fit_ids_sha256 mismatch for {pname}: {got} vs {exp}")


def run_self_test(
    model_dir: Path,
    parquet_dir: Path,
    dolly_parquet: Path,
    seed307_dir: Path,
    kfac_4pool_out: Path,
    device: str,
) -> dict[str, Any]:
    t0 = time.time()
    assert_rosters_disjoint()
    gpu_info = check_gpu_power_cap(300.0)

    # 1. Verify PAWS pairwise AUC loss ordering, gradient flow, & error guards (seeded!)
    g = torch.Generator().manual_seed(7)
    ep1_raw = torch.randn(4, 16, generator=g, requires_grad=True)
    ep1 = F.normalize(ep1_raw, dim=-1)
    ep2 = F.normalize(ep1.detach() + 0.1 * torch.randn(4, 16, generator=g), dim=-1)
    en1 = F.normalize(torch.randn(4, 16, generator=g), dim=-1)
    en2 = F.normalize(torch.randn(4, 16, generator=g), dim=-1)
    loss_good_t = paws_pairwise_auroc_loss(ep1, ep2, en1, en2)
    loss_good_t.backward()
    assert ep1_raw.grad is not None and torch.isfinite(ep1_raw.grad).all() and float(ep1_raw.grad.abs().max().item()) > 0.0
    l_good = float(loss_good_t.detach().item())
    l_bad = float(paws_pairwise_auroc_loss(en1, en2, ep1.detach(), ep2).item())
    assert l_good < l_bad, f"PAWS pairwise loss ordering broken: good={l_good} vs bad={l_bad}"
    for bad_call in (
        lambda: paws_pairwise_auroc_loss(ep1[:0], ep2[:0], en1, en2),
        lambda: paws_pairwise_auroc_loss(ep1.detach(), ep2, en1, en2, tau=0.0),
    ):
        caught = False
        try:
            bad_call()
        except ValueError:
            caught = True
        assert caught, "paws_pairwise_auroc_loss guard failed to raise ValueError"

    # 2. Load model, pools3, cached 4-pool K-FAC, and verify fit_ids_sha256 parity
    model, tokenizer, _cfg, _meta = load_eg2_text_fp32(model_dir, device=device, verify_sha=True)
    jdir = seed307_dir / "jsonl"
    neg_rows, _ = verify_and_load_jsonl(jdir / "track1_lens1_negation_train.jsonl", EXPECTED_SEED307_SHAS["track1_lens1_negation_train.jsonl"])
    ord_rows, _ = verify_and_load_jsonl(jdir / "track1_lens1_order_train.jsonl", EXPECTED_SEED307_SHAS["track1_lens1_order_train.jsonl"])
    dev_rows, _ = verify_and_load_jsonl(jdir / "track1_lens1_dev.jsonl", EXPECTED_SEED307_SHAS["track1_lens1_dev.jsonl"])
    rep_rows, _ = verify_and_load_jsonl(jdir / "kfac_stayout_anchor_replay.jsonl", EXPECTED_SEED307_SHAS["kfac_stayout_anchor_replay.jsonl"])
    cache4, rep_pool, sha4 = build_or_load_4pool_kfac(
        model, tokenizer, KFAC_3POOL_PATH, kfac_4pool_out, rep_rows, device,
        n_fit_replay=2048, n_holdout_replay=256, save_cache=False, reuse_existing_4pool=True,
    )
    pools3 = build_neutral_kfac_pools(
        dolly_parquet, parquet_dir,
        n_dolly=1024, n_scifact_train=512, n_stsb_train=1024, n_val_holdout_per_pool=128, seed=SEED_KFAC,
    )
    _assert_pools3_matches_cache4(pools3, cache4)
    holdout_anchor_map = {pn: list(pools3[pn]["holdout_texts"]) for pn in ("cal_dolly_1024", "cal_scifact_train_512", "cal_stsb_train_1024")}
    holdout_anchor_map["cal_mouse_replay_2048"] = list(rep_pool["holdout_texts"])

    # 3. Verify fail-closed firewall across NevIR/PAWS/SciFact/MTEB-10/t1_dev/640 holdout anchors + collision canaries
    extra_eval = {
        "t1_dev": _extract_t1_dev_texts(dev_rows),
        "neutral_holdout_640": _flatten_holdout_anchor_texts(holdout_anchor_map),
    }
    norm_fw, alnum_fw, ng8_fw, fw_counts = build_eval_exclusion_firewall(parquet_dir, extra_eval_texts=extra_eval)
    for tname, _ in OFFICIAL_MTEB_TASKS:
        assert fw_counts.get(f"mteb_{tname}", 0) > 0, f"Zero MTEB strings indexed for {tname}"
    # Collision canaries: must reject verbatim/punctuation/substring hits from MTEB, NevIR, PAWS, t1_dev, holdout anchors
    stsb_task = mteb.get_tasks(tasks=["STSBenchmark"])[0]
    stsb_task.load_data()
    canary_mteb = str(stsb_task.dataset["test"][0]["sentence1"])
    canary_t1dev = extra_eval["t1_dev"][0]
    canary_anchor = extra_eval["neutral_holdout_640"][0]
    nv_val_c = load_nevir_split(parquet_dir, "validation")
    pw_val_c = load_paws_split(parquet_dir, "validation")
    for cname, ctxt in (
        ("mteb_stsb", canary_mteb),
        ("t1_dev", canary_t1dev),
        ("holdout_anchor", canary_anchor),
        ("nevir_val", nv_val_c["doc1"][0]),
        ("paws_val", pw_val_c["s1"][0]),
    ):
        assert not _text_is_clean(ctxt, norm_fw, alnum_fw, ng8_fw), f"Firewall failed canary: {cname}"
    nv_clean, pw_pos_clean, pw_neg_clean, nat_audit = filter_natural_train_splits(parquet_dir, norm_fw, alnum_fw, ng8_fw)
    # Full zero-overlap verification on ALL clean rows!
    for r in nv_clean:
        for k in ("q_a", "q_b", "d_a", "d_b"):
            assert _text_is_clean(r[k], norm_fw, alnum_fw, ng8_fw)
    for a, b in pw_pos_clean:
        assert _text_is_clean(a, norm_fw, alnum_fw, ng8_fw) and _text_is_clean(b, norm_fw, alnum_fw, ng8_fw)
    for a, b in pw_neg_clean:
        assert _text_is_clean(a, norm_fw, alnum_fw, ng8_fw) and _text_is_clean(b, norm_fw, alnum_fw, ng8_fw)

    bg_sents = extract_disjoint_background_sentences(pools3["cal_dolly_1024"]["fit_texts"], norm_fw, alnum_fw, ng8_fw)
    assert len(bg_sents) >= 200

    # 4. Run 2-step mini trains for BOTH zs_para_5050 (CORE_10) AND nat_head14 (SUPERSET_14), checking ALL 10 protected heads + emb_proj + weights_only=True
    mini_texts = list(rep_pool["fit_texts"][:32])
    me7 = encode_texts_fp32(model, tokenizer, mini_texts, device=device, max_length=ANCHOR_REPLAY_MAX_LEN)
    me2 = truncate_mrl_l2(me7, MRL_DIM)
    mini_bank = {
        "p_a": {"texts": mini_texts[:16], "base_e768": torch.from_numpy(me7[:16].copy()), "base_e256": torch.from_numpy(me2[:16].copy()), "n": 16},
        "p_b": {"texts": mini_texts[16:32], "base_e768": torch.from_numpy(me7[16:32].copy()), "base_e256": torch.from_numpy(me2[16:32].copy()), "n": 16},
    }
    prot_snaps = snapshot_protected_weights(model)

    kfac_pen10 = PreloadedDualKFACPenalty(cache4, LENS1_CORE_10, device=device)
    mini_zs = train_phase1b_variant(
        model, tokenizer, variant="zs_para_5050", target_heads=LENS1_CORE_10,
        neg_rows=neg_rows[:32], ord_rows=ord_rows[:32], bg_sents=bg_sents[:64],
        nv_clean=None, pw_pos_clean=None, pw_neg_clean=None,
        kfac_pen=kfac_pen10, anchor_bank=mini_bank, mu_kfac=100.0, lambda_anc=30.0,
        steps=2, warmup_steps=1, seed=SEED_PILOT, device=device,
    )
    prot_diff_zs = assert_protected_weights_untouched(model, prot_snaps)

    kfac_pen14 = PreloadedDualKFACPenalty(cache4, LENS1_SUPERSET_14, device=device)
    mini_nat14 = train_phase1b_variant(
        model, tokenizer, variant="nat_head14", target_heads=LENS1_SUPERSET_14,
        neg_rows=neg_rows[:32], ord_rows=ord_rows[:32], bg_sents=bg_sents[:64],
        nv_clean=nv_clean[:32], pw_pos_clean=pw_pos_clean[:32], pw_neg_clean=pw_neg_clean[:32],
        kfac_pen=kfac_pen14, anchor_bank=mini_bank, mu_kfac=100.0, lambda_anc=30.0,
        tau_neg=0.015, neg_weight=0.65, nevir_batch_n=6,
        steps=2, warmup_steps=1, seed=SEED_PILOT, device=device,
    )
    prot_diff_nat14 = assert_protected_weights_untouched(model, prot_snaps)
    # Also assert protected weights untouched while r16_dense is folded into model
    r16_dense14 = {h: mini_nat14["svd_map"][h]["dense_r16"] for h in LENS1_SUPERSET_14}
    saved = apply_deltas_temporarily(model, r16_dense14)
    try:
        prot_diff_folded = assert_protected_weights_untouched(model, prot_snaps)
    finally:
        revert_deltas(model, saved)
        del saved

    # Also test load_and_firewall_seed315_jsonl (alias keys + canary drop + leak check) AND zs_seed315 3-tuple path!
    with tempfile.TemporaryDirectory() as td_s315:
        p_s315_neg = Path(td_s315) / "s315_neg.jsonl"
        p_s315_ord = Path(td_s315) / "s315_ord.jsonl"
        with p_s315_neg.open("w", encoding="utf-8") as f:
            for r in neg_rows[:150]:
                f.write(json.dumps({"q_a": r["q_a"], "q_b": r["q_b"], "d_a": r["d_a"], "d_b": r["d_b"]}) + "\n")
            f.write(json.dumps({"q_a": canary_mteb, "q_b": "other q", "d_a": "doc a", "d_b": "doc b"}) + "\n")
        with p_s315_ord.open("w", encoding="utf-8") as f:
            for r in ord_rows[:150]:
                f.write(json.dumps({"anchor": r["anchor"], "paraphrase": r["paraphrase_pos"], "hard_swap": r["hard_swap_neg"]}) + "\n")
            f.write(json.dumps({"anchor": canary_mteb, "paraphrase": "para", "hard_swap": "swap"}) + "\n")
        s315_neg_c, s315_ord_c, s315_aud = load_and_firewall_seed315_jsonl(
            p_s315_neg, p_s315_ord, norm_fw, alnum_fw, ng8_fw
        )
        assert s315_aud["seed315_neg_dropped"] >= 1 and s315_aud["seed315_ord_dropped"] >= 1
        assert len(s315_neg_c) >= 100 and len(s315_ord_c) >= 100
        assert_no_raw_text_or_path_leaks(s315_aud)
    mini_s315 = train_phase1b_variant(
        model, tokenizer, variant="zs_seed315", target_heads=LENS1_SUPERSET_14,
        neg_rows=s315_neg_c[:32], ord_rows=s315_ord_c[:32], bg_sents=bg_sents[:64],
        nv_clean=None, pw_pos_clean=None, pw_neg_clean=None,
        kfac_pen=kfac_pen14, anchor_bank=mini_bank, mu_kfac=100.0, lambda_anc=40.0,
        tau_neg=0.010, neg_weight=0.60, steps=2, warmup_steps=1, seed=SEED_PILOT, device=device,
    )
    prot_diff_s315 = assert_protected_weights_untouched(model, prot_snaps)
    if mini_zs["step0_loss_anc"] >= 1e-8 or mini_nat14["step0_loss_anc"] >= 1e-8 or mini_s315["step0_loss_anc"] >= 1e-8:
        raise AssertionError(
            f"Step-0 anchor drift non-zero: zs={mini_zs['step0_loss_anc']}, nat14={mini_nat14['step0_loss_anc']}, s315={mini_s315['step0_loss_anc']}"
        )

    # 5. Checkpoint round-trip with BOTH load_r16_adapter_dense AND Mouse weights_only=True
    realistic_eval = {"d768": {"anchor_drift_macro_4pool": 0.001}, "mrl256": {"anchor_drift_macro_4pool": 0.001}}
    with tempfile.TemporaryDirectory() as td:
        pt_p = Path(td) / "test.pt"
        save_r16_adapter_checkpoint(pt_p, mini_nat14, realistic_eval, realistic_eval, sha4, tag="phase1b_test")
        ck_wo = torch.load(pt_p, map_location="cpu", weights_only=True)
        assert ck_wo["schema_version"] == "bet2_eg2_lens1_r16_adapter_v1" and len(ck_wo["factors_r16"]) == 14
        ck, dense, _ = load_r16_adapter_dense(pt_p)
        rt_err = max(float((dense[h] - mini_nat14["full_map"][h]).abs().max().item()) for h in LENS1_SUPERSET_14)
        assert rt_err < 1e-5 and ck["schema_version"] == "bet2_eg2_lens1_r16_adapter_v1"

    payload = {
        "mode": "self_test",
        "gpu_info": gpu_info,
        "firewall_counts": fw_counts,
        "natural_train_audit": nat_audit,
        "n_bg_sents": len(bg_sents),
        "parity": {
            "paws_loss_good_lt_bad": l_good < l_bad,
            "protected_and_emb_proj_max_diff": max(prot_diff_zs, prot_diff_nat14, prot_diff_folded, prot_diff_s315),
            "zs_step0_loss_anc": mini_zs["step0_loss_anc"],
            "nat14_step0_loss_anc": mini_nat14["step0_loss_anc"],
            "s315_step0_loss_anc": mini_s315["step0_loss_anc"],
            "nat14_max_rel_head_frob": mini_nat14["max_rel_head_frob"],
            "stage2_roundtrip_err": rt_err,
            "weights_only_true_ok": True,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    payload["leak_check"] = assert_no_raw_text_or_path_leaks(payload)
    del mini_zs, mini_nat14, mini_s315, r16_dense14, mini_bank, kfac_pen10, kfac_pen14, cache4, prot_snaps, model, tokenizer
    post_mb = clear_cuda_cache_and_assert_vram(32.0)
    payload["post_vram_mb"] = post_mb
    payload["self_test_passed"] = True
    return payload


def run_phase1b_command(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    assert_rosters_disjoint()
    gpu_info = check_gpu_power_cap(300.0)
    print(f"[Phase1b:{args.mode}] GPU verified: {gpu_info}", flush=True)

    axes, axes_sha = load_verified_oos_axes(args.seed307_dir)
    jdir = args.seed307_dir / "jsonl"
    neg_rows, neg_sha = verify_and_load_jsonl(jdir / "track1_lens1_negation_train.jsonl", EXPECTED_SEED307_SHAS["track1_lens1_negation_train.jsonl"])
    ord_rows, ord_sha = verify_and_load_jsonl(jdir / "track1_lens1_order_train.jsonl", EXPECTED_SEED307_SHAS["track1_lens1_order_train.jsonl"])
    dev_rows, dev_sha = verify_and_load_jsonl(jdir / "track1_lens1_dev.jsonl", EXPECTED_SEED307_SHAS["track1_lens1_dev.jsonl"])
    rep_rows, rep_sha = verify_and_load_jsonl(jdir / "kfac_stayout_anchor_replay.jsonl", EXPECTED_SEED307_SHAS["kfac_stayout_anchor_replay.jsonl"])

    nv_val = load_nevir_split(args.parquet_dir, "validation")
    pw_val = load_paws_split(args.parquet_dir, "validation")

    model, tokenizer, _cfg, _meta = load_eg2_text_fp32(args.model_dir, device=args.device, verify_sha=True)
    cache4, replay_pool, kfac_4pool_sha = build_or_load_4pool_kfac(
        model, tokenizer, KFAC_3POOL_PATH, args.kfac_4pool_out, rep_rows, args.device,
        n_fit_replay=2048, n_holdout_replay=256, save_cache=False, reuse_existing_4pool=True,
    )
    pools3 = build_neutral_kfac_pools(
        args.dolly_parquet, args.parquet_dir,
        n_dolly=1024, n_scifact_train=512, n_stsb_train=1024, n_val_holdout_per_pool=128, seed=SEED_KFAC,
    )
    _assert_pools3_matches_cache4(pools3, cache4)
    st1_bundle = build_stage1_eval_bundle(model, tokenizer, dev_rows, pools3, replay_pool, args.parquet_dir, args.device)
    prot_snaps = snapshot_protected_weights(model)

    base_ev = evaluate_phase1b_val_suite(model, tokenizer, st1_bundle, nv_val, pw_val, axes, args.device)
    print(
        f"[Phase1b] BASE val: raw768 comp={base_ev['real_val']['raw']['d768']['val_composite']:.4f} "
        f"(nvR={base_ev['real_val']['raw']['d768']['nevir_val_ret']['pair_acc']:.4f}, "
        f"nvS={base_ev['real_val']['raw']['d768']['nevir_val_sts']['pair_acc']:.4f}, "
        f"pw={base_ev['real_val']['raw']['d768']['paws_val_sts']['auroc']:.4f}) | "
        f"b1_256 comp={base_ev['real_val']['band_1']['mrl256']['val_composite']:.4f}",
        flush=True,
    )

    if args.mode == "eval_baseline":
        ck, dense_l1a, sha_l1a = load_r16_adapter_dense(args.baseline_adapter)
        saved = apply_deltas_temporarily(model, dense_l1a)
        try:
            prot_diff = assert_protected_weights_untouched(model, prot_snaps)
            l1a_ev = evaluate_phase1b_val_suite(model, tokenizer, st1_bundle, nv_val, pw_val, axes, args.device)
        finally:
            revert_deltas(model, saved)
            del saved
        print(
            f"[Phase1b] LENS1a ({sha_l1a[:12]}) val: raw768 comp={l1a_ev['real_val']['raw']['d768']['val_composite']:.4f} "
            f"(nvR={l1a_ev['real_val']['raw']['d768']['nevir_val_ret']['pair_acc']:.4f}, "
            f"nvS={l1a_ev['real_val']['raw']['d768']['nevir_val_sts']['pair_acc']:.4f}, "
            f"pw={l1a_ev['real_val']['raw']['d768']['paws_val_sts']['auroc']:.4f}) | "
            f"b1_256 comp={l1a_ev['real_val']['band_1']['mrl256']['val_composite']:.4f}",
            flush=True,
        )
        del cache4, st1_bundle, dense_l1a, prot_snaps, model, tokenizer
        post_mb = clear_cuda_cache_and_assert_vram(32.0)
        rep = {
            "experiment": "bet2_eg2_phase1b_val_baseline",
            "zero_text_stored": True,
            "sealed_test_touched": False,
            "protected_and_emb_proj_max_diff": prot_diff,
            "gpu_info": gpu_info,
            "post_vram_mb": post_mb,
            "elapsed_total_sec": round(time.time() - t0, 2),
            "baseline_adapter_sha256": sha_l1a,
            "base_val": base_ev,
            "lens1a_val": l1a_ev,
        }
        out_json = args.out_json if args.out_json is not None else Path("reports/bet2_eg2_phase1b_val_baseline.json")
        _backup_if_exists(out_json)
        save_json_atomic(out_json, rep)
        return rep

    # mode == run_exp
    target_heads = _select_heads_for_variant(args.variant)
    extra_eval = {
        "t1_dev": _extract_t1_dev_texts(dev_rows),
        "neutral_holdout_640": _flatten_holdout_anchor_texts(st1_bundle["anchor_texts"]),
    }
    norm_fw, alnum_fw, ng8_fw, fw_counts = build_eval_exclusion_firewall(args.parquet_dir, extra_eval_texts=extra_eval)
    bg_sents = extract_disjoint_background_sentences(pools3["cal_dolly_1024"]["fit_texts"], norm_fw, alnum_fw, ng8_fw)
    train_neg_rows = neg_rows
    train_ord_rows = ord_rows
    nv_clean = pw_pos_clean = pw_neg_clean = None
    nat_audit: dict[str, Any] = {"firewall_counts": fw_counts, "n_bg_sents_clean": len(bg_sents)}
    if args.variant == "zs_seed315":
        if args.seed315_neg_jsonl is None or args.seed315_ord_jsonl is None:
            raise ValueError("--variant zs_seed315 requires --seed315_neg_jsonl and --seed315_ord_jsonl!")
        train_neg_rows, train_ord_rows, s315_audit = load_and_firewall_seed315_jsonl(
            args.seed315_neg_jsonl, args.seed315_ord_jsonl, norm_fw, alnum_fw, ng8_fw
        )
        nat_audit.update(s315_audit)
        print(
            f"[Phase1b:zs_seed315] Firewall clean SEED=315: neg={s315_audit['seed315_neg_clean']}/{s315_audit['seed315_neg_raw']} "
            f"(dropped {s315_audit['seed315_neg_dropped']}), ord={s315_audit['seed315_ord_clean']}/{s315_audit['seed315_ord_raw']} "
            f"(dropped {s315_audit['seed315_ord_dropped']}, with_sp={s315_audit['seed315_ord_with_swapped_paraphrase']}), "
            f"mteb_indexed={fw_counts['mteb_total_strings']}",
            flush=True,
        )
    elif args.variant.startswith("nat_"):
        nv_clean, pw_pos_clean, pw_neg_clean, split_audit = filter_natural_train_splits(
            args.parquet_dir, norm_fw, alnum_fw, ng8_fw
        )
        nat_audit.update(split_audit)
        print(
            f"[Phase1b:{args.variant}] Firewall clean train: NevIR={nat_audit['nevir_train_clean']}/{nat_audit['nevir_train_raw']} "
            f"(dropped {nat_audit['nevir_train_dropped']}), PAWS={nat_audit['paws_train_pos_clean']}+{nat_audit['paws_train_neg_clean']}/{nat_audit['paws_train_raw']} "
            f"(dropped {nat_audit['paws_train_dropped']}), mteb_indexed={fw_counts['mteb_total_strings']}",
            flush=True,
        )

    anchor_bank = build_live_anchor_replay_bank(
        model, tokenizer, pools3, replay_pool, st1_bundle["anchor_texts"], args.device,
        max_length=ANCHOR_REPLAY_MAX_LEN,
    )
    kfac_pen = PreloadedDualKFACPenalty(cache4, target_heads, device=args.device)

    stsb_replay_boost = True
    run_res = train_phase1b_variant(
        model, tokenizer,
        variant=args.variant, target_heads=target_heads,
        neg_rows=train_neg_rows, ord_rows=train_ord_rows, bg_sents=bg_sents,
        nv_clean=nv_clean, pw_pos_clean=pw_pos_clean, pw_neg_clean=pw_neg_clean,
        kfac_pen=kfac_pen, anchor_bank=anchor_bank,
        mu_kfac=args.mu_kfac, lambda_anc=args.lambda_anc, lambda_frob=args.lambda_frob,
        stsb_replay_boost=stsb_replay_boost, steps=args.steps, lr=args.lr, warmup_steps=DEFAULT_WARMUP_REPLAY,
        tau_neg=args.tau_neg, neg_weight=args.neg_weight, nevir_batch_n=args.nevir_batch_n,
        rank=16, seed=SEED_PILOT, device=args.device,
    )
    prot_diff_train = assert_protected_weights_untouched(model, prot_snaps)
    r16_dense = {h: run_res["svd_map"][h]["dense_r16"] for h in target_heads}
    saved = apply_deltas_temporarily(model, r16_dense)
    try:
        prot_diff_folded = assert_protected_weights_untouched(model, prot_snaps)
        cand_ev = evaluate_phase1b_val_suite(model, tokenizer, st1_bundle, nv_val, pw_val, axes, args.device)
    finally:
        revert_deltas(model, saved)
        del saved
    prot_diff_max = max(prot_diff_train, prot_diff_folded)

    # Compute exact validation gains & safety guard verdict
    c_raw7 = cand_ev["real_val"]["raw"]["d768"]
    c_raw2 = cand_ev["real_val"]["raw"]["mrl256"]
    c_b1_7 = cand_ev["real_val"]["band_1"]["d768"]
    c_b1_2 = cand_ev["real_val"]["band_1"]["mrl256"]
    b_raw7 = base_ev["real_val"]["raw"]["d768"]
    b_raw2 = base_ev["real_val"]["raw"]["mrl256"]

    d_comp_raw7 = c_raw7["val_composite"] - b_raw7["val_composite"]
    d_comp_raw2 = c_raw2["val_composite"] - b_raw2["val_composite"]
    d_comp_avg = 0.5 * (d_comp_raw7 + d_comp_raw2)

    s_c7 = cand_ev["stage1_bundle"]["d768"]
    s_c2 = cand_ev["stage1_bundle"]["mrl256"]
    s_b7 = base_ev["stage1_bundle"]["d768"]
    s_b2 = base_ev["stage1_bundle"]["mrl256"]
    dr7 = float(s_c7["anchor_drift_macro_4pool"])
    dr2 = float(s_c2["anchor_drift_macro_4pool"])
    mr7 = float(s_c7["anchor_drift_by_pool"]["cal_mouse_replay_2048"])
    mr2 = float(s_c2["anchor_drift_by_pool"]["cal_mouse_replay_2048"])
    stsb7 = float(s_c7["anchor_drift_by_pool"]["cal_stsb_train_1024"])
    sf_dr7 = float(s_c7["anchor_drift_by_pool"]["cal_scifact_train_512"])
    sf_dr2 = float(s_c2["anchor_drift_by_pool"]["cal_scifact_train_512"])
    sf_d7 = float(s_c7["scifact_train_dev"]["pair_acc"] - s_b7["scifact_train_dev"]["pair_acc"])
    sf_d2 = float(s_c2["scifact_train_dev"]["pair_acc"] - s_b2["scifact_train_dev"]["pair_acc"])

    passes_guard = bool(
        dr7 <= 0.0020
        and dr2 <= 0.0020
        and mr7 <= 0.0030
        and mr2 <= 0.0030
        and sf_dr7 <= 0.0008
        and sf_dr2 <= 0.0008
        and sf_d7 >= -0.005
        and sf_d2 >= -0.005
        and run_res["max_rel_head_frob"] <= 0.45
    )

    extra_tag = ""
    if abs(args.tau_neg - 0.05) > 1e-9:
        extra_tag += f"_tn{_fmt_float_tag(args.tau_neg)}"
    if abs(args.neg_weight - 0.50) > 1e-9:
        extra_tag += f"_nw{_fmt_float_tag(args.neg_weight)}"
    if args.nevir_batch_n != 4:
        extra_tag += f"_nv{args.nevir_batch_n}"
    tag = (
        f"phase1b_{args.variant}_mu{_fmt_float_tag(args.mu_kfac)}"
        f"_anc{_fmt_float_tag(args.lambda_anc)}_frob{_fmt_float_tag(args.lambda_frob)}"
        f"_lr{_fmt_float_tag(args.lr)}_st{args.steps}{extra_tag}"
    )
    ad_path = args.adapter_dir / f"eg2_{tag}_r16_s{SEED_PILOT}.pt"
    _backup_if_exists(ad_path)
    ad_sha = save_r16_adapter_checkpoint(
        ad_path, run_res, cand_ev["stage1_bundle"], cand_ev["stage1_bundle"], kfac_4pool_sha, tag=tag
    )
    # Fail-closed verify Mouse weights_only=True compatibility on saved checkpoint
    ck_wo = torch.load(ad_path, map_location="cpu", weights_only=True)
    assert ck_wo["schema_version"] == "bet2_eg2_lens1_r16_adapter_v1"
    del ck_wo
    print(
        f"[Phase1b:{tag}] val_comp_raw 768={c_raw7['val_composite']:.4f} ({d_comp_raw7:+.4f}) "
        f"[nvR={c_raw7['nevir_val_ret']['pair_acc']:.4f}, nvS={c_raw7['nevir_val_sts']['pair_acc']:.4f}, pw={c_raw7['paws_val_sts']['auroc']:.4f}] | "
        f"b1_256={c_b1_2['val_composite']:.4f} [nvR={c_b1_2['nevir_val_ret']['pair_acc']:.4f}, nvS={c_b1_2['nevir_val_sts']['pair_acc']:.4f}, pw={c_b1_2['paws_val_sts']['auroc']:.4f}] | "
        f"dr7={dr7:.5f} mr7={mr7:.5f} stsb7={stsb7:.5f} sf_dr7={sf_dr7:.5f} sf_dr2={sf_dr2:.5f} sf_d7={sf_d7:+.3f} relF={run_res['max_rel_head_frob']:.3f} | "
        f"GUARD={passes_guard} | sha={ad_sha[:12]}",
        flush=True,
    )

    del kfac_pen, anchor_bank, cache4, st1_bundle, prot_snaps, r16_dense, model, tokenizer
    post_mb = clear_cuda_cache_and_assert_vram(32.0)

    rep = {
        "experiment": f"bet2_eg2_{tag}",
        "variant": args.variant,
        "tag": tag,
        "zero_text_stored": True,
        "sealed_test_touched": False,
        "protected_and_emb_proj_max_diff": prot_diff_max,
        "gpu_info": gpu_info,
        "post_vram_mb": post_mb,
        "elapsed_total_sec": round(time.time() - t0, 2),
        "verified_inputs": {
            "weights_sha256": EG2_WT_SHA256,
            "oos_axes_sha256": axes_sha,
            "kfac_4pool_sha256": kfac_4pool_sha,
            "t1_neg_sha256": neg_sha,
            "t1_ord_sha256": ord_sha,
            "t1_dev_sha256": dev_sha,
            "kfac_replay_sha256": rep_sha,
        },
        "natural_train_firewall_audit": nat_audit,
        "adapter_filename": ad_path.name,
        "adapter_sha256": ad_sha,
        "adapter_size_mb": round(ad_path.stat().st_size / (1024.0 * 1024.0), 3),
        "target_heads": list(target_heads),
        "protected_stayout_10": list(PROTECTED_STAYOUT_10),
        "hyperparams": {
            "mu_kfac": args.mu_kfac,
            "lambda_anc": args.lambda_anc,
            "lambda_frob": args.lambda_frob,
            "tau_neg": args.tau_neg,
            "neg_weight": args.neg_weight,
            "nevir_batch_n": args.nevir_batch_n,
            "stsb_replay_boost": stsb_replay_boost,
            "steps": args.steps,
            "lr": args.lr,
        },
        "summary": {
            "val_composite_raw_768": c_raw7["val_composite"],
            "val_composite_raw_256": c_raw2["val_composite"],
            "val_composite_gain_raw_avg": d_comp_avg,
            "val_composite_b1_768": c_b1_7["val_composite"],
            "val_composite_b1_256": c_b1_2["val_composite"],
            "dr7": dr7,
            "dr2": dr2,
            "mr7": mr7,
            "mr2": mr2,
            "stsb7": stsb7,
            "sf_dr7": sf_dr7,
            "sf_dr2": sf_dr2,
            "sf_d7": sf_d7,
            "sf_d2": sf_d2,
            "max_head_frob": run_res["max_head_frob"],
            "max_rel_head_frob": run_res["max_rel_head_frob"],
            "passes_guard": passes_guard,
        },
        "base_val": base_ev,
        "cand_val": cand_ev,
        "head_stats": run_res["head_stats"],
        "trace": run_res["trace"],
    }
    out_json = args.out_json if args.out_json is not None else Path(f"reports/bet2_eg2_{tag}.json")
    _backup_if_exists(out_json)
    save_json_atomic(out_json, rep)
    return rep


def main() -> None:
    parser = argparse.ArgumentParser(description="Bet 2 Phase 1b: Always-On Lens 1 Scale-Up Autoresearch")
    parser.add_argument("--mode", choices=("self_test", "eval_baseline", "run_exp"), required=True)
    parser.add_argument("--variant", choices=("zs_para_5050", "zs_seed315", "nat_core10", "nat_head12", "nat_head14"), default="zs_para_5050")
    parser.add_argument("--seed315_neg_jsonl", type=Path, default=None)
    parser.add_argument("--seed315_ord_jsonl", type=Path, default=None)
    parser.add_argument("--mu_kfac", type=float, default=100.0)
    parser.add_argument("--lambda_anc", type=float, default=30.0)
    parser.add_argument("--lambda_frob", type=float, default=DEFAULT_LAMBDA_FROB_REPLAY)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR_REPLAY)
    parser.add_argument("--tau_neg", type=float, default=0.05)
    parser.add_argument("--neg_weight", type=float, default=0.50)
    parser.add_argument("--nevir_batch_n", type=int, default=4)
    parser.add_argument("--model_dir", type=Path, default=EG2_DEFAULT_LOCAL_DIR)
    parser.add_argument("--parquet_dir", type=Path, default=EG2_DEFAULT_PARQUET_DIR)
    parser.add_argument("--dolly_parquet", type=Path, default=DEFAULT_DOLLY_PARQUET)
    parser.add_argument("--seed307_dir", type=Path, default=DEFAULT_SEED307_DIR)
    parser.add_argument("--kfac_4pool_out", type=Path, default=DEFAULT_KFAC_4POOL_OUT)
    parser.add_argument("--adapter_dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--baseline_adapter", type=Path, default=DEFAULT_ADAPTER_DIR / "eg2_lens1_winner_r16_s101.pt")
    parser.add_argument("--out_json", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    enforce_tf32_off()
    if args.mode == "self_test":
        res = run_self_test(
            args.model_dir, args.parquet_dir, args.dolly_parquet, args.seed307_dir, args.kfac_4pool_out, args.device
        )
        print("SELF_TEST_PASSED:", res["self_test_passed"])
        print("PARITY:", res["parity"])
        print("NAT_AUDIT:", res["natural_train_audit"])
        print("POST_VRAM_MB:", res["post_vram_mb"], "ELAPSED_SEC:", res["elapsed_sec"])
        return

    run_phase1b_command(args)


if __name__ == "__main__":
    main()
