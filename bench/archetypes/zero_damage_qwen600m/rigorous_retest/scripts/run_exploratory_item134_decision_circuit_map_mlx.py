#!/usr/bin/env python3
"""Exploratory Item 134 — Decision-Circuit Coarse/Fine Map & Label-Swap Test in qwen38_27b and gemma4_31b
(Mac Studio MLX, Forward Passes Only, ZERO Training, ZERO paper/ Edits, ZERO ARN Text Stored).

STATUS: EXPLORATORY_UNREGISTERED (Pre-registered script committed BEFORE running MLX patching;
Mac MLX forward passes only, one model loaded at a time, ARN stays strictly on the Mac and out of git,
nothing sent to g4, Item 84f/85 native-format BOS gate, Item 94 parity guards, Item 134b active stop guards).

Parts:
  - 134a Coarse map (content-driven near_vs_far partition, opposite-order donor AB <-> BA):
      Patch whole blocks at once at the embedding output (`emb_out`) and every 4th layer
      (Qwen 64L: emb_out + L0,4,8,...,60; Gemma 60L: emb_out + L0,4,8,...,56):
        1. `block1_option_block`: first token differing between AB and BA through last option token `p_b`
        2. `block2_tail_no_final`: every position after `p_b` except `final_pos` (`p_b+1 .. T-2`)
        3. `block3_final_pos`: `T-1`
        4. `block4_whole_tail`: `p_b+1 .. T-1` (`2 + 3`)
        5. `block5_opt_plus_tail`: `first_diff .. T-1` (`1 + 2 + 3`)
      Reports flip rate with 10,000-draw item-bootstrap 95% CI per cell.
  - 134b Active Stop Guards:
      Block 5 must reproduce the donor run at every coarse layer (flip rate == 1.000).
      Block 1 at the embedding output must also give flip rate == 1.000.
      If either fails, HALT immediately and report.
  - 134c Fine scan:
      Patch `final_pos` from opposite-order A/B donor at every layer from d50 to d85
      (Qwen L32..L54; Gemma L30..L50). Report flip rate + 95% CI per layer and earliest layer >= 0.50.
  - 134d Label swap & 134e Plain statement:
      (i) Literal 1/2 prompt check: confirms equal token counts and reports exact count qualifying
          (0/220 Qwen, 0/239 Gemma because ' 1'/' 2' split into [' ', '1']/[' ', '2'], adding +4 tokens
          and predicting ' ' after 'Answer: Option'). Also runs tail-aligned 1/2 sensitivity
          (donor `final_pos` from 'Answer: Option ' where donor predicts '1'/'2', and literal 1/2 4-token
          `block 4`), clearly labelled as unequal total prompt length (+4/+5 tokens).
      (ii) Exact equal-token-count label swap (`Option X` / `Option Y`, 100% equal token count & identical
          4-token tail on 220/220 Qwen & 239/239 Gemma): patches `final_pos` and `block 4` from
          opposite-order X/Y donor into A/B recipient at every layer of 134c.
      Reports all three rates per layer (under both 4-symbol argmax `{A, B, sym1, sym2}` and full-vocab
      greedy argmax): matching A/B letter rate, donor's own symbol rate, and unchanged rate.
      134e states plainly whether any layer reaches matching-letter rate >= 0.50.
  - 134f Cross-model alignment audit (DO NOT RUN cross-model patching):
      Reports exact item counts allowing 1-to-1 word-end alignment between Qwen and Gemma tokenizers
      inside the tail and the option block.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(SCRIPT_DIR.parents[4].parent)))
E258_DIR = SYS_ROOT / "exp258_code_lattice"
E264_DIR = SYS_ROOT / "exp264_world_myth_jung"

for _p in (str(SCRIPT_DIR), str(E258_DIR), str(E264_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bos_gate_84f_native as bg85  # noqa: E402
import extract_and_align_code_lattice as cl  # noqa: E402
import extract_world_myth_5fam_mlx as wm5  # noqa: E402
import run_exploratory_item94_decision_site_mlx as i94  # noqa: E402
from run_exploratory_test_r1_rep_arn_cuda_mlx import load_arn_csv  # noqa: E402

MODELS_2 = ("qwen38_27b", "gemma4_31b")
FINE_RANGE = {
    "qwen38_27b": (32, 54),  # d50=L32 .. d85=L54 (64L)
    "gemma4_31b": (30, 50),  # d50=L30 .. d85=L50 (60L)
}
BLOCKS_5 = (
    "block1_option_block",
    "block2_tail_no_final",
    "block3_final_pos",
    "block4_whole_tail",
    "block5_opt_plus_tail",
)
WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
WS_RE = re.compile(r"\S+")

DEFAULT_ARN_CSV = SYS_ROOT / "datasets/arn_zenodo_11044026/arn_dataset.csv"
DEFAULT_RUNG1_DIR = SYS_ROOT / "datasets/arn_zenodo_11044026/arn_census_rung1_states"
DEFAULT_OUT_JSON = JPL_V4 / "exploratory_item134_decision_circuit_map_report.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def _boot_ci(vals: np.ndarray, seed: int, n_boot: int = 10000) -> Dict[str, Any]:
    v = np.asarray(vals, dtype=np.float64)
    n = len(v)
    if n == 0:
        return {"n_items": 0, "n_prompts": 0, "mean": None, "ci95": [None, None]}
    obs = float(v.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bs = v[idx].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {
        "n_items": int(n),
        "n_prompts": int(2 * n),
        "mean": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
    }


def _build_prompt_labelled(anchor: str, cand_1: str, cand_2: str, lbl1: str, lbl2: str, trailing_space: bool = False):
    p0 = (
        "Read the reference passage and the two candidate passages below. "
        "Which candidate shares the same underlying structure or pattern as the reference passage, "
        f"Option {lbl1} or Option {lbl2}?\n\nReference: "
    )
    p1 = f"\n\nOption {lbl1}: "
    p2 = f"\n\nOption {lbl2}: "
    p3 = "\n\nAnswer: Option " if trailing_space else "\n\nAnswer: Option"
    a_s = len(p0)
    a_e = a_s + len(anchor)
    c1_s = a_e + len(p1)
    c1_e = c1_s + len(cand_1)
    c2_s = c1_e + len(p2)
    c2_e = c2_s + len(cand_2)
    return p0 + anchor + p1 + cand_1 + p2 + cand_2 + p3, (a_s, a_e), (c1_s, c1_e), (c2_s, c2_e)


def _tokenize_prompt_spans(hf_tok, bos_id, native_bos: bool, anchor: str, c1: str, c2: str, lbl1: str, lbl2: str, trailing_space: bool = False):
    text, sp_ref, sp_1, sp_2 = _build_prompt_labelled(anchor, c1, c2, lbl1, lbl2, trailing_space=trailing_space)
    enc = hf_tok(text, add_special_tokens=True, return_offsets_mapping=True, truncation=False)
    ids = list(enc["input_ids"])
    offsets = list(enc["offset_mapping"])
    shift = 0
    if native_bos and bos_id is not None:
        if len(ids) == 0 or int(ids[0]) != int(bos_id):
            ids = [int(bos_id)] + ids
            shift = 1
    p_ref = i94._locate_last_token_in_span(offsets, sp_ref[0], sp_ref[1], shift)
    p_1 = i94._locate_last_token_in_span(offsets, sp_1[0], sp_1[1], shift)
    p_2 = i94._locate_last_token_in_span(offsets, sp_2[0], sp_2[1], shift)
    p_fin = len(ids) - 1
    assert 0 < p_ref < p_1 < p_2 < p_fin
    return ids, (p_ref, p_1, p_2, p_fin)


def _resolve_single_tokens(hf_tok, base_txt: str, syms: Sequence[str], prefix_space: bool = True) -> Dict[str, int]:
    b_ids = hf_tok(base_txt, add_special_tokens=False)["input_ids"]
    out = {}
    for sym in syms:
        cand = base_txt + (" " if prefix_space else "") + sym
        c_ids = hf_tok(cand, add_special_tokens=False)["input_ids"]
        assert len(c_ids) == len(b_ids) + 1 and c_ids[:-1] == b_ids, f"Token resolution failed for {cand!r}: {c_ids} vs {b_ids}"
        out[sym] = int(c_ids[-1])
    return out


# ---------------------------------------------------------------------------
# Part 134f — Cross-tokenizer word-end alignment audit (CPU-only, NO patching)
# ---------------------------------------------------------------------------

def compute_134f_alignment_audit(triples: list, rung1_dir: Path) -> Dict[str, Any]:
    from transformers import AutoTokenizer

    nvf_idxs = [i for i, t in enumerate(triples) if t["category"] == "near_vs_far"]
    toks = {m: AutoTokenizer.from_pretrained(wm5.MODEL_SPECS[m], use_fast=True, local_files_only=True) for m in MODELS_2}
    cd_sets = {}
    for m in MODELS_2:
        unp = np.load(rung1_dir / f"arn_census_rung1_states_{m}.npz")["cond1__diff_ab_orders"].astype(np.float64)
        cd_sets[m] = set(i for i in nvf_idxs if (unp[i, 0] > 0.0) != (unp[i, 1] > 0.0))
    both_cd = sorted(cd_sets["qwen38_27b"] & cd_sets["gemma4_31b"])

    def _check_tok(tok, txt: str, spans: List[Tuple[int, int]]):
        enc = tok(txt, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        t_idxs = []
        exact_end = True
        for ws, we in spans:
            lt = -1
            for ti, (ts, te) in enumerate(offs):
                if te > ws and ts < we:
                    lt = ti
            if lt < 0:
                return False, False, 0
            if offs[lt][1] != we:
                exact_end = False
            t_idxs.append(lt)
        u = len(set(t_idxs)) == len(t_idxs)
        return u, (u and exact_end), len(t_idxs)

    # Verify tail tokenization parity
    q_tail_toks = [toks["qwen38_27b"].decode([i]) for i in toks["qwen38_27b"]("\n\nAnswer: Option", add_special_tokens=False)["input_ids"]]
    g_tail_toks = [toks["gemma4_31b"].decode([i]) for i in toks["gemma4_31b"]("\n\nAnswer: Option", add_special_tokens=False)["input_ids"]]

    summary: Dict[str, Any] = {
        "cross_model_step_executed": False,
        "tail_exact_token_pieces_qwen": q_tail_toks,
        "tail_exact_token_pieces_gemma": g_tail_toks,
        "tail_exact_4tok_parity": bool(q_tail_toks == g_tail_toks and len(q_tail_toks) == 4),
        "by_subset": {},
    }
    for sub_name, idxs in (
        ("near_vs_far_all", nvf_idxs),
        ("content_driven_both_models", both_cd),
        ("content_driven_qwen38_27b", sorted(cd_sets["qwen38_27b"])),
        ("content_driven_gemma4_31b", sorted(cd_sets["gemma4_31b"])),
    ):
        sub_rec = {"n_items": len(idxs)}
        for pname, pat in (("unicode_word", WORD_RE), ("whitespace_word", WS_RE)):
            n_opt_1to1 = n_opt_exact = n_tail_1to1 = n_tail_exact = n_both_exact = 0
            cov_q, cov_g = [], []
            for gi in idxs:
                it = triples[gi]
                ao_u = ao_e = at_u = at_e = True
                for ca, cb in ((it["analogy"], it["distractor"]), (it["distractor"], it["analogy"])):
                    txt, _, sp_a, sp_b = i94._build_prompt_and_spans(it["query"], ca, cb)
                    w_opt = [m.span() for m in pat.finditer(txt) if m.start() >= sp_a[0] and m.end() <= sp_b[1]]
                    w_tail = [m.span() for m in pat.finditer(txt) if m.start() >= sp_b[1] and m.end() <= len(txt)]
                    qu_o, qe_o, qn_o = _check_tok(toks["qwen38_27b"], txt, w_opt)
                    gu_o, ge_o, gn_o = _check_tok(toks["gemma4_31b"], txt, w_opt)
                    qu_t, qe_t, _ = _check_tok(toks["qwen38_27b"], txt, w_tail)
                    gu_t, ge_t, _ = _check_tok(toks["gemma4_31b"], txt, w_tail)
                    ao_u &= (qu_o and gu_o)
                    ao_e &= (qe_o and ge_o)
                    at_u &= (qu_t and gu_t)
                    at_e &= (qe_t and ge_t)
                    if ca == it["analogy"]:
                        nq = len(toks["qwen38_27b"](txt[sp_a[0]:sp_b[1]], add_special_tokens=False)["input_ids"])
                        ng = len(toks["gemma4_31b"](txt[sp_a[0]:sp_b[1]], add_special_tokens=False)["input_ids"])
                        cov_q.append(qn_o / max(1, nq))
                        cov_g.append(gn_o / max(1, ng))
                n_opt_1to1 += int(ao_u)
                n_opt_exact += int(ao_e)
                n_tail_1to1 += int(at_u)
                n_tail_exact += int(at_e)
                n_both_exact += int(ao_e and at_e)
            sub_rec[pname] = {
                "option_block_1to1": n_opt_1to1,
                "option_block_exact_char_end": n_opt_exact,
                "tail_1to1": n_tail_1to1,
                "tail_exact_char_end": n_tail_exact,
                "both_option_and_tail_exact": n_both_exact,
                "mean_option_word_end_token_fraction_qwen": round(float(np.mean(cov_q)), 4) if cov_q else None,
                "mean_option_word_end_token_fraction_gemma": round(float(np.mean(cov_g)), 4) if cov_g else None,
            }
        summary["by_subset"][sub_name] = sub_rec
    return summary


# ---------------------------------------------------------------------------
# Fast, Exact Prefix-Cache + Suffix-Layer MLX Execution Engine
# ---------------------------------------------------------------------------

class FastExactSuffixRunner:
    """Bit-for-bit exact suffix-layer + prefix-cache runner for `qwen3_5` (Qwen 3.8 27B)
    and `gemma4_text` (Gemma 4 31B, zero PLE, zero KV-sharing). Verified against full
    `model(inp)` before any item is scored."""

    def __init__(self, mname: str, model):
        import mlx.core as mx
        from mlx_lm.models import cache as mlc

        self.mx = mx
        self.mlc = mlc
        self.mname = mname
        self.model = model

        if mname == "qwen38_27b":
            self.kind = "qwen3_5"
            self.lm = model.model.language_model
            self.layers = list(self.lm.layers)
            self.n_layers = len(self.layers)
            self.norm = self.lm.norm
            self.tie_emb = bool(model.args.text.tie_word_embeddings)
            self.lm_head = None if self.tie_emb else model.lm_head
        elif mname == "gemma4_31b":
            self.kind = "gemma4"
            # Handle both Gemma4 multimodal wrapper (model.model.language_model) and direct text model
            if hasattr(getattr(model, "model", None), "language_model"):
                self.lm = model.model.language_model
                self.tie_emb = bool(model.args.text.tie_word_embeddings)
                self.lm_head = None if self.tie_emb else model.lm_head
                self.softcap = getattr(model.args.text, "final_logit_softcapping", None)
            else:
                top = getattr(model, "language_model", model)
                self.lm = top.model
                self.tie_emb = bool(top.tie_word_embeddings)
                self.lm_head = None if self.tie_emb else top.lm_head
                self.softcap = getattr(top, "final_logit_softcapping", None)
            self.layers = list(self.lm.layers)
            self.n_layers = len(self.layers)
            assert not getattr(self.lm, "hidden_size_per_layer_input", 0), "Gemma4 PLE must be 0!"
            assert all(p == i for i, p in enumerate(self.lm.previous_kvs)) or len(set(self.lm.previous_kvs)) == self.n_layers, "Gemma4 KV sharing detected!"
            self.norm = self.lm.norm
        else:
            raise ValueError(f"Unsupported model {mname}")

    def _embed(self, inp):
        h = self.lm.embed_tokens(inp)
        if self.kind == "gemma4":
            h = h * self.lm.embed_scale
        return h

    def _logits_last(self, h_all):
        out = self.norm(h_all[:, -1:, :])
        if self.tie_emb:
            logits = self.lm.embed_tokens.as_linear(out)
        else:
            logits = self.lm_head(out)
        if self.kind == "gemma4" and self.softcap is not None:
            from mlx_lm.models.gemma4_text.model import logit_softcap
            logits = logit_softcap(self.softcap, logits)
        return logits[:, 0, :].astype(self.mx.float32)

    def _make_masks(self, h, cache_list):
        if self.kind == "qwen3_5":
            try:
                from mlx_lm.layers.attention import create_attention_mask
                from mlx_lm.layers.recurrent import create_ssm_mask
            except ImportError:
                from mlx_lm.models.base import create_attention_mask, create_ssm_mask
            fa = create_attention_mask(h, cache_list[self.lm.fa_idx]) if self.lm.fa_idx is not None else None
            sm = create_ssm_mask(h, cache_list[self.lm.ssm_idx]) if self.lm.ssm_idx is not None else None
            return [sm if lyr.is_linear else fa for lyr in self.layers]
        else:
            return self.lm._make_masks(h, cache_list)

    def _run_layer(self, idx: int, h, mask, c):
        if self.kind == "qwen3_5":
            return self.layers[idx](h, mask=mask, cache=c)
        else:
            h_out, _, _ = self.layers[idx](h, mask, c, per_layer_input=None, shared_kv=None, offset=None)
            return h_out

    def capture_states(self, ids_seq: List[int], wanted_layers: Sequence[int], slice_start: int = 0) -> Tuple[Any, Dict[int, Any]]:
        """Single forward pass: returns `(logits_last_f32 (V,), states_dict)` where
        `states_dict[-1]` is `emb_out[:, slice_start:, :]` and `states_dict[L]` is
        output of layer `L` at `[:, slice_start:, :]` (kept on MLX device in model dtype)."""
        mx = self.mx
        inp = mx.array([ids_seq], dtype=mx.int32)
        h = self._embed(inp)
        want_set = set(wanted_layers)
        caps: Dict[int, Any] = {}
        if -1 in want_set:
            caps[-1] = h[:, slice_start:, :]
        cache_none = [None] * self.n_layers
        masks = self._make_masks(h, cache_none)
        for idx in range(self.n_layers):
            h = self._run_layer(idx, h, masks[idx], None)
            if idx in want_set:
                caps[idx] = h[:, slice_start:, :]
        logits = self._logits_last(h)[0]
        mx.eval(logits, *caps.values())
        return logits, caps

    def prefill_prefix_cache(self, prefix_ids: List[int]):
        """Run prefix tokens `0 .. P-1` ONCE and return populated batch-1 cache list for all layers."""
        mx = self.mx
        cache = self.mlc.make_prompt_cache(self.model)
        assert len(cache) == self.n_layers
        inp = mx.array([prefix_ids], dtype=mx.int32)
        h = self._embed(inp)
        masks = self._make_masks(h, cache)
        for idx in range(self.n_layers):
            h = self._run_layer(idx, h, masks[idx], cache[idx])
        # Evaluate all cache tensors so they are materialized and read-only
        to_eval = []
        for c in cache:
            if isinstance(c, self.mlc.ArraysCache):
                to_eval.extend([a for a in c.cache if a is not None])
            else:
                if c.keys is not None:
                    to_eval.append(c.keys)
                if c.values is not None:
                    to_eval.append(c.values)
        mx.eval(*to_eval)
        return cache

    def _clone_cache_for_batch(self, base_cache: list, start_idx: int, B: int) -> list:
        mx = self.mx
        mlc = self.mlc
        out = [None] * self.n_layers
        for idx in range(start_idx, self.n_layers):
            c = base_cache[idx]
            if isinstance(c, mlc.ArraysCache):
                nc = mlc.ArraysCache(len(c.cache))
                nc.cache = [mx.repeat(a, B, axis=0) if a is not None else None for a in c.cache]
                out[idx] = nc
            elif isinstance(c, mlc.RotatingKVCache):
                nc = mlc.RotatingKVCache(c.max_size, c.keep)
                nc.offset = c.offset
                nc._idx = c._idx
                # Unwrap in temporal order (for P < max_size, keys[:, :, :_idx, :] is exact!)
                assert c.offset <= c.max_size, f"Prefix {c.offset} > RotatingKVCache max_size {c.max_size}"
                nc.keys = mx.repeat(c.keys[:, :, : c._idx, :], B, axis=0)
                nc.values = mx.repeat(c.values[:, :, : c._idx, :], B, axis=0)
                out[idx] = nc
            elif isinstance(c, mlc.KVCache):
                nc = mlc.KVCache()
                nc.offset = c.offset
                nc.keys = mx.repeat(c.keys[:, :, : c.offset, :], B, axis=0)
                nc.values = mx.repeat(c.values[:, :, : c.offset, :], B, axis=0)
                out[idx] = nc
            else:
                raise TypeError(f"Unknown cache type {type(c)} at layer {idx}")
        return out

    def run_suffix_with_prefix_cache(self, h_suffix_batch, start_idx: int, prefix_cache: list):
        """Execute layers `start_idx .. n_layers - 1` on `h_suffix_batch` `(B, T_suf, D)`
        using cloned prefix cache from tokens `0 .. P-1`. Returns `logits_last_f32 (B, V)`."""
        mx = self.mx
        B = int(h_suffix_batch.shape[0])
        c_batch = self._clone_cache_for_batch(prefix_cache, start_idx, B)
        # Build masks for layers start_idx..n_layers-1 using a valid cached layer
        if self.kind == "qwen3_5":
            try:
                from mlx_lm.layers.attention import create_attention_mask
                from mlx_lm.layers.recurrent import create_ssm_mask
            except ImportError:
                from mlx_lm.models.base import create_attention_mask, create_ssm_mask
            fa_c = next((c_batch[i] for i in range(start_idx, self.n_layers) if not self.layers[i].is_linear), None)
            sm_c = next((c_batch[i] for i in range(start_idx, self.n_layers) if self.layers[i].is_linear), None)
            fa_m = create_attention_mask(h_suffix_batch, fa_c) if fa_c is not None else None
            sm_m = create_ssm_mask(h_suffix_batch, sm_c) if sm_c is not None else None
            h = h_suffix_batch
            for idx in range(start_idx, self.n_layers):
                mask = sm_m if self.layers[idx].is_linear else fa_m
                h = self.layers[idx](h, mask=mask, cache=c_batch[idx])
        else:
            # Build exact per-layer sliding/full masks using cloned caches for start_idx..n_layers-1
            try:
                from mlx_lm.layers.attention import create_attention_mask
            except ImportError:
                from mlx_lm.models.base import create_attention_mask
            h = h_suffix_batch
            fa_c = next((c_batch[i] for i in range(start_idx, self.n_layers) if self.layers[i].layer_type == "full_attention"), None)
            sw_c = next((c_batch[i] for i in range(start_idx, self.n_layers) if self.layers[i].layer_type != "full_attention"), None)
            fa_m = create_attention_mask(h, fa_c) if fa_c is not None else None
            win_sz = getattr(self.lm, "window_size", getattr(getattr(self.lm, "config", None), "sliding_window", 1024))
            sw_m = create_attention_mask(h, sw_c, window_size=win_sz) if sw_c is not None else None
            for idx in range(start_idx, self.n_layers):
                mask = fa_m if self.layers[idx].layer_type == "full_attention" else sw_m
                h, _, _ = self.layers[idx](h, mask, c_batch[idx], per_layer_input=None, shared_kv=None, offset=None)
        logits = self._logits_last(h)
        mx.eval(logits)
        return logits

    def run_from_layer_exact(self, h_full_b1, start_idx: int):
        """Bit-for-bit exact (0.000000 diff vs capture_states) single-sequence continuation
        from layer `start_idx .. n_layers - 1` with `cache=None` (eliminates ALL bf16
        prefix-cache chunking and B>1 batch-GEMM drift, including on 0.0000-margin ties)."""
        mx = self.mx
        masks = self._make_masks(h_full_b1, [None] * self.n_layers)
        h = h_full_b1
        for idx in range(start_idx, self.n_layers):
            h = self._run_layer(idx, h, masks[idx], None)
        logits = self._logits_last(h)[0]
        mx.eval(logits)
        return logits

    def verify_exact_parity(self, ids_seq: List[int], p_split: int, test_layers: Sequence[int]) -> Dict[str, float]:
        """Verify bit-for-bit (0.000000) parity between `capture_states` and `run_from_layer_exact`."""
        mx = self.mx
        inp = mx.array([ids_seq], dtype=mx.int32)
        ref_full = self.model(inp)[0, -1, :].astype(mx.float32)
        h_ref = self.lm(inp)
        if self.tie_emb:
            ref_last = self.lm.embed_tokens.as_linear(h_ref[:, -1:, :])[0, 0, :]
        else:
            ref_last = self.lm_head(h_ref[:, -1:, :])[0, 0, :]
        if self.kind == "gemma4" and self.softcap is not None:
            from mlx_lm.models.gemma4_text.model import logit_softcap
            ref_last = logit_softcap(self.softcap, ref_last)
        ref_last = ref_last.astype(mx.float32)
        mx.eval(ref_full, ref_last)
        ref_full_np = np.asarray(ref_full, dtype=np.float64)
        ref_last_np = np.asarray(ref_last, dtype=np.float64)

        cap_logits, caps = self.capture_states(ids_seq, [-1] + list(test_layers), slice_start=0)
        cap_np = np.asarray(cap_logits, dtype=np.float64)
        cap_exact_diff = float(np.max(np.abs(ref_last_np - cap_np)))
        cap_gemm_diff = float(np.max(np.abs(ref_full_np - cap_np)))

        max_cont_diff = 0.0
        for lv in [-1] + list(test_layers):
            c_log = self.run_from_layer_exact(caps[lv], lv + 1)
            c_np = np.asarray(c_log, dtype=np.float64)
            max_cont_diff = max(max_cont_diff, float(np.max(np.abs(cap_np - c_np))))
        assert cap_exact_diff < 1e-5, f"Exact capture parity failed on {self.mname}: {cap_exact_diff}"
        assert cap_gemm_diff < 0.5, f"GEMM/GEMV parity failed on {self.mname}: {cap_gemm_diff}"
        assert max_cont_diff < 1e-5, f"Bit-for-bit exact continuation parity failed on {self.mname}: {max_cont_diff}"
        return {
            "capture_exact_max_abs_logit_diff": round(cap_exact_diff, 6),
            "capture_vs_gemm_max_abs_logit_diff": round(cap_gemm_diff, 6),
            "exact_continuation_max_abs_logit_diff": round(max_cont_diff, 6),
        }


# ---------------------------------------------------------------------------
# Per-Model Full Item 134 Runner
# ---------------------------------------------------------------------------

def _run_model_134(
    mname: str,
    triples: list,
    rung1_dir: Path,
    max_items: int | None = None,
) -> Dict[str, Any]:
    import mlx.core as mx
    from mlx_lm import load as mlx_load

    mx.set_cache_limit(2 << 30)
    t0 = time.time()
    mpath = wm5.MODEL_SPECS[mname]
    print(f"\n================ [ITEM134 LOAD: {mname}] ================", flush=True)
    model, tok = mlx_load(mpath)
    hf_tok = getattr(tok, "_tokenizer", tok)
    assert getattr(hf_tok, "is_fast", False)

    native_info = bg85.inspect_native_bos_format(tok)
    bos_id = native_info["tokenizer_bos_token_id"]
    native_bos = bool(native_info["native_format_begins_with_bos"])

    ab_toks = _resolve_single_tokens(hf_tok, "Answer: Option", ("A", "B"), prefix_space=True)
    xy_toks = _resolve_single_tokens(hf_tok, "Answer: Option", ("X", "Y"), prefix_space=True)
    d12_toks = _resolve_single_tokens(hf_tok, "Answer: Option ", ("1", "2"), prefix_space=False)
    tok_A, tok_B = ab_toks["A"], ab_toks["B"]
    tok_X, tok_Y = xy_toks["X"], xy_toks["Y"]
    tok_1, tok_2 = d12_toks["1"], d12_toks["2"]
    tok_space = int(hf_tok("Answer: Option ", add_special_tokens=False)["input_ids"][-1])

    z_cen = np.load(rung1_dir / f"arn_census_rung1_states_{mname}.npz")
    unp_ab_all = z_cen["cond1__diff_ab_orders"].astype(np.float64)
    nvf_cd = [
        i for i, t in enumerate(triples)
        if t["category"] == "near_vs_far" and ((unp_ab_all[i, 0] > 0.0) != (unp_ab_all[i, 1] > 0.0))
    ]
    if max_items is not None:
        nvf_cd = nvf_cd[:max_items]
    N = len(nvf_cd)

    # Tokenize A/B, literal 1/2, trailing-space 1/2, and X/Y; check BOS + token-count equality
    items_tok = []
    n_began_bos = 0
    n_12_equal_len = 0
    n_xy_equal_len = 0
    for gi in nvf_cd:
        it = triples[gi]
        ids_ab, pos_ab = _tokenize_prompt_spans(hf_tok, bos_id, native_bos, it["query"], it["analogy"], it["distractor"], "A", "B")
        ids_ba, pos_ba = _tokenize_prompt_spans(hf_tok, bos_id, native_bos, it["query"], it["distractor"], it["analogy"], "A", "B")
        assert len(ids_ab) == len(ids_ba) and pos_ab[2] == pos_ba[2], f"AB/BA length mismatch on item {gi}"
        first_diff = next(k for k in range(len(ids_ab)) if ids_ab[k] != ids_ba[k])
        assert first_diff > pos_ab[0] and first_diff <= pos_ab[2]
        assert ids_ab[pos_ab[2] + 1 :] == ids_ba[pos_ba[2] + 1 :], "Tail tokens differ between AB and BA!"

        ids_xy, pos_xy = _tokenize_prompt_spans(hf_tok, bos_id, native_bos, it["query"], it["analogy"], it["distractor"], "X", "Y")
        ids_yx, pos_yx = _tokenize_prompt_spans(hf_tok, bos_id, native_bos, it["query"], it["distractor"], it["analogy"], "X", "Y")
        xy_eq = (len(ids_xy) == len(ids_ab) and len(ids_yx) == len(ids_ab) and pos_xy[2] == pos_ab[2] and pos_yx[2] == pos_ab[2])
        n_xy_equal_len += int(xy_eq)

        ids_12, pos_12 = _tokenize_prompt_spans(hf_tok, bos_id, native_bos, it["query"], it["analogy"], it["distractor"], "1", "2", trailing_space=False)
        ids_21, pos_21 = _tokenize_prompt_spans(hf_tok, bos_id, native_bos, it["query"], it["distractor"], it["analogy"], "1", "2", trailing_space=False)
        n_12_equal_len += int(len(ids_12) == len(ids_ab) and len(ids_21) == len(ids_ab) and pos_12[2] == pos_ab[2])

        ids_12sp, pos_12sp = _tokenize_prompt_spans(hf_tok, bos_id, native_bos, it["query"], it["analogy"], it["distractor"], "1", "2", trailing_space=True)
        ids_21sp, pos_21sp = _tokenize_prompt_spans(hf_tok, bos_id, native_bos, it["query"], it["distractor"], it["analogy"], "1", "2", trailing_space=True)
        assert (len(ids_12) - 1 - pos_12[2]) == (len(ids_ab) - 1 - pos_ab[2]) == 4, "4-token tail mismatch!"

        if bos_id is not None:
            n_began_bos += int(ids_ab[0] == bos_id) + int(ids_ba[0] == bos_id)

        items_tok.append({
            "gi": gi,
            "ids_ab": ids_ab, "ids_ba": ids_ba, "p_b": pos_ab[2], "first_diff": first_diff, "T": len(ids_ab),
            "ids_xy": ids_xy, "ids_yx": ids_yx, "xy_eq": xy_eq,
            "ids_12": ids_12, "ids_21": ids_21, "p_b_12": pos_12[2],
            "ids_12sp": ids_12sp, "ids_21sp": ids_21sp,
        })

    bos_gate = bg85.enforce_native_bos_gate_84f(mname, tok, 2 * N, n_began_bos)
    print(f"  [84f/85 BOS {mname}] {bos_gate['native_bos_status']} ({bos_gate['n_texts_began_with_bos']}/{bos_gate['n_texts']})", flush=True)
    print(f"  [134d TOKEN COUNTS {mname}] AB==BA: {N}/{N} | literal 1/2 equal len: {n_12_equal_len}/{N} | X/Y equal len: {n_xy_equal_len}/{N}", flush=True)

    runner = FastExactSuffixRunner(mname, model)
    n_layers = runner.n_layers
    coarse_layers = [-1] + list(range(0, n_layers, 4))  # -1 = emb_out
    fine_lo, fine_hi = FINE_RANGE[mname]
    fine_layers = list(range(fine_lo, fine_hi + 1))
    all_wanted_ab = sorted(set(coarse_layers) | set(fine_layers))

    # Parity verification on item 0 BEFORE scoring anything
    it0 = items_tok[0]
    par_opt = runner.verify_exact_parity(it0["ids_ab"], it0["first_diff"], [0, fine_lo, fine_hi])
    par_tail = runner.verify_exact_parity(it0["ids_ab"], it0["p_b"] + 1, [0, fine_lo, fine_hi])
    print(f"  [PARITY {mname}] opt_split={par_opt} | tail_split={par_tail}", flush=True)

    # Storage arrays: shape (N, 2) per cell [AB, BA]
    unp_margins = np.zeros((N, 2), dtype=np.float64)
    coarse_flips = {(lv, blk): np.zeros((N, 2), dtype=np.float64) for lv in coarse_layers for blk in BLOCKS_5}
    guard_b5_max_diff = {lv: 0.0 for lv in coarse_layers}
    guard_b1_emb_max_diff = 0.0

    fine_flips = {lv: np.zeros((N, 2), dtype=np.float64) for lv in fine_layers}

    # 134d X/Y equal-token-count arrays: per layer, per patch_site ('final_pos', 'block4'), per (item, order)
    # Outcomes: 0=match_AB, 1=donor_own_sym, 2=unchanged_AB, 3=other_sym (for 4-way & full-vocab)
    d_xy_valid = np.zeros(N, dtype=bool)  # content-driven in X/Y AND agrees with A/B content choice
    d_xy_4way = {(lv, st): np.full((N, 2), -1, dtype=np.int8) for lv in fine_layers for st in ("final_pos", "block4")}
    d_xy_full = {(lv, st): np.full((N, 2), -1, dtype=np.int8) for lv in fine_layers for st in ("final_pos", "block4")}
    d_xy_ab_flip = {(lv, st): np.zeros((N, 2), dtype=np.float64) for lv in fine_layers for st in ("final_pos", "block4")}

    # 134d literal 1/2 tail-aligned sensitivity arrays (unequal total prompt length +4/+5 tokens)
    d_12_valid = np.zeros(N, dtype=bool)
    d_12_4way = {(lv, st): np.full((N, 2), -1, dtype=np.int8) for lv in fine_layers for st in ("final_pos_sp", "block4_lit")}
    d_12_full = {(lv, st): np.full((N, 2), -1, dtype=np.int8) for lv in fine_layers for st in ("final_pos_sp", "block4_lit")}
    d_12_ab_flip = {(lv, st): np.zeros((N, 2), dtype=np.float64) for lv in fine_layers for st in ("final_pos_sp", "block4_lit")}

    max_unp_census_diff = 0.0
    n_unp_letter_agree = 0
    n_xy_cd = 0
    n_12_cd = 0

    for idx_i, it in enumerate(items_tok):
        gi = it["gi"]
        fd = it["first_diff"]
        p_b = it["p_b"]
        T = it["T"]
        opt_len = p_b - fd + 1
        tail_start_rel = opt_len  # inside [fd..T-1]
        tail_len = T - 1 - p_b
        assert tail_len == 4

        # 1. Capture unpatched AB and BA across all coarse + fine layers (full 0..T-1 for bit-for-bit exact B=1 continuation!)
        log_ab, caps_ab = runner.capture_states(it["ids_ab"], all_wanted_ab, slice_start=0)
        log_ba, caps_ba = runner.capture_states(it["ids_ba"], all_wanted_ab, slice_start=0)
        dab_ab = float((log_ab[tok_A] - log_ab[tok_B]).item())
        dab_ba = float((log_ba[tok_A] - log_ba[tok_B]).item())
        unp_margins[idx_i, 0] = dab_ab
        unp_margins[idx_i, 1] = dab_ba
        max_unp_census_diff = max(max_unp_census_diff, abs(dab_ab - unp_ab_all[gi, 0]), abs(dab_ba - unp_ab_all[gi, 1]))
        n_unp_letter_agree += int((dab_ab > 0) == (unp_ab_all[gi, 0] > 0)) + int((dab_ba > 0) == (unp_ab_all[gi, 1] > 0))
        assert (dab_ab > 0) != (dab_ba > 0), f"Item {gi} not content-driven on live run!"

        # 2. Capture X/Y (opposite-order donors at fine_layers, slice tail only p_b+1..T-1)
        log_xy, caps_xy = runner.capture_states(it["ids_xy"], fine_layers, slice_start=p_b + 1)
        log_yx, caps_yx = runner.capture_states(it["ids_yx"], fine_layers, slice_start=p_b + 1)
        dxy_0 = float((log_xy[tok_X] - log_xy[tok_Y]).item())
        dxy_1 = float((log_yx[tok_X] - log_yx[tok_Y]).item())
        xy_cd = (dxy_0 > 0) != (dxy_1 > 0)
        n_xy_cd += int(xy_cd)
        # Valid if content-driven in X/Y AND agrees with A/B on which slot holds the chosen content
        xy_ok = bool(it["xy_eq"] and xy_cd and ((dxy_0 > 0) == (dab_ab > 0)) and ((dxy_1 > 0) == (dab_ba > 0)))
        d_xy_valid[idx_i] = xy_ok

        # 3. Capture 1/2 trailing-space (for final_pos predicting 1/2) & literal 1/2 (for 4-token block4)
        log_12sp, caps_12sp = runner.capture_states(it["ids_12sp"], fine_layers, slice_start=len(it["ids_12sp"]) - 1)
        log_21sp, caps_21sp = runner.capture_states(it["ids_21sp"], fine_layers, slice_start=len(it["ids_21sp"]) - 1)
        d12_0 = float((log_12sp[tok_1] - log_12sp[tok_2]).item())
        d12_1 = float((log_21sp[tok_1] - log_21sp[tok_2]).item())
        c12_cd = (d12_0 > 0) != (d12_1 > 0)
        n_12_cd += int(c12_cd)
        c12_ok = bool(c12_cd and ((d12_0 > 0) == (dab_ab > 0)) and ((d12_1 > 0) == (dab_ba > 0)))
        d_12_valid[idx_i] = c12_ok
        if c12_ok:
            _, caps_12lit = runner.capture_states(it["ids_12"], fine_layers, slice_start=it["p_b_12"] + 1)
            _, caps_21lit = runner.capture_states(it["ids_21"], fine_layers, slice_start=it["p_b_12"] + 1)
        else:
            caps_12lit = caps_21lit = None

        for oi in (0, 1):
            rec_caps = caps_ab if oi == 0 else caps_ba
            don_caps = caps_ba if oi == 0 else caps_ab
            rec_diff = dab_ab if oi == 0 else dab_ba
            don_diff = dab_ba if oi == 0 else dab_ab
            rec_orig_A = (rec_diff > 0.0)
            rec_tok_orig = tok_A if rec_orig_A else tok_B
            rec_tok_match = tok_B if rec_orig_A else tok_A  # opposite order -> donor chose the OTHER letter!

            # --- 134a + 134b Coarse map (bit-for-bit exact B=1 full-sequence continuation!) ---
            for lv in coarse_layers:
                hr = rec_caps[lv]  # (1, T, D)
                hd = don_caps[lv]  # (1, T, D)
                h_pref = hr[:, :fd, :]
                h_rec_tail = hr[:, p_b + 1 :, :]  # (1, 4, D)
                h_don_tail = hd[:, p_b + 1 :, :]  # (1, 4, D)

                h_b1 = mx.concatenate([h_pref, hd[:, fd : p_b + 1, :], h_rec_tail], axis=1)
                h_b5 = mx.concatenate([h_pref, hd[:, fd:, :]], axis=1)
                log_b1 = runner.run_from_layer_exact(h_b1, lv + 1)
                log_b5 = runner.run_from_layer_exact(h_b5, lv + 1)
                diff_b1 = float((log_b1[tok_A] - log_b1[tok_B]).item())
                diff_b5 = float((log_b5[tok_A] - log_b5[tok_B]).item())
                fl_b1 = float((diff_b1 > 0.0) != rec_orig_A)
                fl_b5 = float((diff_b5 > 0.0) != rec_orig_A)
                coarse_flips[(lv, "block1_option_block")][idx_i, oi] = fl_b1
                coarse_flips[(lv, "block5_opt_plus_tail")][idx_i, oi] = fl_b5

                # 134b ACTIVE STOP GUARDS!
                guard_b5_max_diff[lv] = max(guard_b5_max_diff[lv], abs(diff_b5 - don_diff))
                if fl_b5 < 1.0:
                    raise RuntimeError(
                        f"134b STOP GUARD FAILED: Block 5 did NOT reproduce donor on {mname} item={gi} oi={oi} lv={lv} "
                        f"(patched_diff={diff_b5:.4f}, don_diff={don_diff:.4f}, rec_diff={rec_diff:.4f})"
                    )
                if lv == -1:
                    guard_b1_emb_max_diff = max(guard_b1_emb_max_diff, abs(diff_b1 - don_diff))
                    if fl_b1 < 1.0:
                        raise RuntimeError(
                            f"134b STOP GUARD FAILED: Block 1 at emb_out did NOT reproduce donor on {mname} item={gi} oi={oi} "
                            f"(patched_diff={diff_b1:.4f}, don_diff={don_diff:.4f}, rec_diff={rec_diff:.4f})"
                        )

                # Tail-only blocks (exact B=1 continuation -> ZERO bf16 prefix-cache drift!)
                h_rec_upto_opt = hr[:, : p_b + 1, :]
                h_b2 = mx.concatenate([h_rec_upto_opt, h_don_tail[:, :3, :], h_rec_tail[:, 3:, :]], axis=1)
                h_b3 = mx.concatenate([h_rec_upto_opt, h_rec_tail[:, :3, :], h_don_tail[:, 3:, :]], axis=1)
                h_b4 = mx.concatenate([h_rec_upto_opt, h_don_tail], axis=1)
                log_b2 = runner.run_from_layer_exact(h_b2, lv + 1)
                log_b3 = runner.run_from_layer_exact(h_b3, lv + 1)
                log_b4 = runner.run_from_layer_exact(h_b4, lv + 1)
                coarse_flips[(lv, "block2_tail_no_final")][idx_i, oi] = float((float((log_b2[tok_A] - log_b2[tok_B]).item()) > 0.0) != rec_orig_A)
                coarse_flips[(lv, "block3_final_pos")][idx_i, oi] = float((float((log_b3[tok_A] - log_b3[tok_B]).item()) > 0.0) != rec_orig_A)
                coarse_flips[(lv, "block4_whole_tail")][idx_i, oi] = float((float((log_b4[tok_A] - log_b4[tok_B]).item()) > 0.0) != rec_orig_A)

            # --- 134c Fine scan + 134d Label swap (ALL batched on 4-token tail per layer!) ---
            don_xy_caps = caps_yx if oi == 0 else caps_xy  # opposite-order X/Y donor
            don_xy_sym = tok_Y if rec_orig_A else tok_X    # if rec chose A (slot0), opp-order donor chose slot1 = Y!
            don_xy_other = tok_X if rec_orig_A else tok_Y

            don_12sp_caps = caps_21sp if oi == 0 else caps_12sp
            don_12lit_caps = (caps_21lit if oi == 0 else caps_12lit) if c12_ok else None
            don_12_sym = tok_2 if rec_orig_A else tok_1
            don_12_other = tok_1 if rec_orig_A else tok_2

            def _classify(logit_row, match_t, don_t, orig_t, other_don_t):
                # 4-way over {match_t, don_t, orig_t, other_don_t}
                vals4 = [float(logit_row[match_t]), float(logit_row[don_t]), float(logit_row[orig_t]), float(logit_row[other_don_t])]
                c4 = int(np.argmax(vals4))  # 0=match_AB, 1=donor_sym, 2=unchanged, 3=other_don_sym
                top_v = int(np.argmax(logit_row))
                if top_v == match_t:
                    cf = 0
                elif top_v == don_t:
                    cf = 1
                elif top_v == orig_t:
                    cf = 2
                else:
                    cf = 3
                ab_fl = float(float(logit_row[match_t]) > float(logit_row[orig_t]))
                return c4, cf, ab_fl

            for lv in fine_layers:
                hr = rec_caps[lv]  # (1, T, D)
                hd = don_caps[lv]  # (1, T, D)
                h_rec_upto_opt = hr[:, : p_b + 1, :]
                h_rec_pre_fin = hr[:, : T - 1, :]

                # 134c final_pos
                log_134c = runner.run_from_layer_exact(mx.concatenate([h_rec_pre_fin, hd[:, T - 1 :, :]], axis=1), lv + 1)
                fine_flips[lv][idx_i, oi] = float((float((log_134c[tok_A] - log_134c[tok_B]).item()) > 0.0) != rec_orig_A)

                if xy_ok:
                    hxy_t = don_xy_caps[lv]  # (1, 4, D)
                    row_fp = np.asarray(runner.run_from_layer_exact(mx.concatenate([h_rec_pre_fin, hxy_t[:, 3:, :]], axis=1), lv + 1), dtype=np.float32)
                    c4, cf, fl = _classify(row_fp, rec_tok_match, don_xy_sym, rec_tok_orig, don_xy_other)
                    d_xy_4way[(lv, "final_pos")][idx_i, oi] = c4
                    d_xy_full[(lv, "final_pos")][idx_i, oi] = cf
                    d_xy_ab_flip[(lv, "final_pos")][idx_i, oi] = fl

                    row_b4 = np.asarray(runner.run_from_layer_exact(mx.concatenate([h_rec_upto_opt, hxy_t], axis=1), lv + 1), dtype=np.float32)
                    c4, cf, fl = _classify(row_b4, rec_tok_match, don_xy_sym, rec_tok_orig, don_xy_other)
                    d_xy_4way[(lv, "block4")][idx_i, oi] = c4
                    d_xy_full[(lv, "block4")][idx_i, oi] = cf
                    d_xy_ab_flip[(lv, "block4")][idx_i, oi] = fl

                if c12_ok:
                    h12_fp = don_12sp_caps[lv]  # (1, 1, D)
                    row_12fp = np.asarray(runner.run_from_layer_exact(mx.concatenate([h_rec_pre_fin, h12_fp], axis=1), lv + 1), dtype=np.float32)
                    c4, cf, fl = _classify(row_12fp, rec_tok_match, don_12_sym, rec_tok_orig, don_12_other)
                    d_12_4way[(lv, "final_pos_sp")][idx_i, oi] = c4
                    d_12_full[(lv, "final_pos_sp")][idx_i, oi] = cf
                    d_12_ab_flip[(lv, "final_pos_sp")][idx_i, oi] = fl

                    h12_b4 = don_12lit_caps[lv]  # (1, 4, D)
                    row_12b4 = np.asarray(runner.run_from_layer_exact(mx.concatenate([h_rec_upto_opt, h12_b4], axis=1), lv + 1), dtype=np.float32)
                    c4, cf, fl = _classify(row_12b4, rec_tok_match, don_12_sym, rec_tok_orig, don_12_other)
                    d_12_4way[(lv, "block4_lit")][idx_i, oi] = c4
                    d_12_full[(lv, "block4_lit")][idx_i, oi] = cf
                    d_12_ab_flip[(lv, "block4_lit")][idx_i, oi] = fl

        del caps_ab, caps_ba, caps_xy, caps_yx, caps_12sp, caps_21sp, caps_12lit, caps_21lit
        if (idx_i + 1) % 10 == 0 or (idx_i + 1) == N:
            mx.clear_cache()
            print(
                f"  [ITEM134 {mname}] {idx_i + 1}/{N} items done ({time.time() - t0:.1f}s) | "
                f"guards_ok=True | xy_ok={int(d_xy_valid[:idx_i+1].sum())} | 12_ok={int(d_12_valid[:idx_i+1].sum())}",
                flush=True,
            )

    # Aggregate 134a, 134b, 134c, 134d, 134e (plus Referee Note Point 4 margin > 0.125 sensitivity)
    def _agg_label_swap(valid_mask, arr_4way, arr_full, arr_ab_flip, sites, tag_pfx):
        v_idx = np.flatnonzero(valid_mask)
        out_s = {"n_qualifying_items": int(len(v_idx)), "by_site": {}}
        any_ge_050_4way = False
        any_ge_050_full = False
        max_match_4way = (None, None, -1.0)
        max_match_full = (None, None, -1.0)
        for st in sites:
            by_l = {}
            for lv in fine_layers:
                m4 = arr_4way[(lv, st)][v_idx]  # (n_v, 2)
                mf = arr_full[(lv, st)][v_idx]
                ab = arr_ab_flip[(lv, st)][v_idx]
                r_match4 = _boot_ci((m4 == 0).mean(axis=1), _det_seed(f"134d|{tag_pfx}|{mname}|{st}|L{lv}|m4"))
                r_don4 = _boot_ci((m4 == 1).mean(axis=1), _det_seed(f"134d|{tag_pfx}|{mname}|{st}|L{lv}|d4"))
                r_unc4 = _boot_ci((m4 == 2).mean(axis=1), _det_seed(f"134d|{tag_pfx}|{mname}|{st}|L{lv}|u4"))
                r_oth4 = round(float((m4 == 3).mean()), 5) if len(v_idx) else None

                r_matchf = _boot_ci((mf == 0).mean(axis=1), _det_seed(f"134d|{tag_pfx}|{mname}|{st}|L{lv}|mf"))
                r_donf = _boot_ci((mf == 1).mean(axis=1), _det_seed(f"134d|{tag_pfx}|{mname}|{st}|L{lv}|df"))
                r_uncf = _boot_ci((mf == 2).mean(axis=1), _det_seed(f"134d|{tag_pfx}|{mname}|{st}|L{lv}|uf"))
                r_othf = round(float((mf == 3).mean()), 5) if len(v_idx) else None

                r_ab = _boot_ci(ab.mean(axis=1), _det_seed(f"134d|{tag_pfx}|{mname}|{st}|L{lv}|ab"))

                if r_match4["mean"] is not None:
                    if r_match4["mean"] >= 0.50:
                        any_ge_050_4way = True
                    if r_match4["mean"] > max_match_4way[2]:
                        max_match_4way = (st, f"L{lv}", r_match4["mean"])
                if r_matchf["mean"] is not None:
                    if r_matchf["mean"] >= 0.50:
                        any_ge_050_full = True
                    if r_matchf["mean"] > max_match_full[2]:
                        max_match_full = (st, f"L{lv}", r_matchf["mean"])

                by_l[f"L{lv}"] = {
                    "n_qualifying_items": int(len(v_idx)),
                    "four_symbol_argmax": {
                        "matching_ab_letter": r_match4,
                        "donor_own_symbol": r_don4,
                        "unchanged": r_unc4,
                        "other_donor_symbol_mean": r_oth4,
                    },
                    "full_vocab_argmax": {
                        "matching_ab_letter": r_matchf,
                        "donor_own_symbol": r_donf,
                        "unchanged": r_uncf,
                        "other_vocab_token_mean": r_othf,
                    },
                    "binary_ab_flip_rate": r_ab,
                }
            out_s["by_site"][st] = by_l
        out_s["any_layer_matching_ab_ge_050_4way"] = any_ge_050_4way
        out_s["any_layer_matching_ab_ge_050_full_vocab"] = any_ge_050_full
        out_s["max_matching_ab_4way"] = {"site": max_match_4way[0], "layer": max_match_4way[1], "rate": max_match_4way[2]}
        out_s["max_matching_ab_full_vocab"] = {"site": max_match_full[0], "layer": max_match_full[1], "rate": max_match_full[2]}
        return out_s

    def _agg_all_for_mask(item_mask: np.ndarray, seed_pfx: str) -> Dict[str, Any]:
        c_out = {}
        for lv in coarse_layers:
            lkey = "emb_out" if lv == -1 else f"L{lv}"
            c_out[lkey] = {
                blk: _boot_ci(
                    coarse_flips[(lv, blk)][item_mask].mean(axis=1),
                    _det_seed(f"{seed_pfx}134a|{mname}|{lkey}|{blk}"),
                )
                for blk in BLOCKS_5
            }
        f_out = {}
        e_ge_050 = None
        for lv in fine_layers:
            rec = _boot_ci(
                fine_flips[lv][item_mask].mean(axis=1),
                _det_seed(f"{seed_pfx}134c|{mname}|L{lv}"),
            )
            f_out[f"L{lv}"] = rec
            if e_ge_050 is None and rec["mean"] is not None and rec["mean"] >= 0.50:
                e_ge_050 = f"L{lv}"
        xy_out = _agg_label_swap(
            d_xy_valid & item_mask, d_xy_4way, d_xy_full, d_xy_ab_flip, ("final_pos", "block4"), f"{seed_pfx}xy"
        )
        d12_out = _agg_label_swap(
            d_12_valid & item_mask, d_12_4way, d_12_full, d_12_ab_flip, ("final_pos_sp", "block4_lit"), f"{seed_pfx}12"
        )
        return {
            "coarse": c_out,
            "fine": f_out,
            "earliest_ge_050": e_ge_050,
            "xy": xy_out,
            "d12": d12_out,
        }

    all_mask = np.ones(N, dtype=bool)
    prim_agg = _agg_all_for_mask(all_mask, "")
    coarse_out = prim_agg["coarse"]
    fine_out = prim_agg["fine"]
    earliest_ge_050 = prim_agg["earliest_ge_050"]
    d134_xy = prim_agg["xy"]
    d134_12 = prim_agg["d12"]

    guards_134b = {
        "block5_all_coarse_layers_eq_1": all(coarse_out["emb_out" if lv == -1 else f"L{lv}"]["block5_opt_plus_tail"]["mean"] == 1.0 for lv in coarse_layers),
        "block1_emb_out_eq_1": bool(coarse_out["emb_out"]["block1_option_block"]["mean"] == 1.0),
        "block5_max_abs_diff_vs_donor_by_layer": {("emb_out" if lv == -1 else f"L{lv}"): round(v, 5) for lv, v in guard_b5_max_diff.items()},
        "block1_emb_out_max_abs_diff_vs_donor": round(guard_b1_emb_max_diff, 5),
        "passed": True,
    }

    # Referee Note on 1b9550b & 161a47c (Point 4): sensitivity excluding items with |unpatched A-B margin| <= 0.125 in either order
    excl_bf16_mask = (np.abs(unp_margins[:, 0]) <= 0.125 + 1e-9) | (np.abs(unp_margins[:, 1]) <= 0.125 + 1e-9)
    excl_zero_mask = (np.abs(unp_margins[:, 0]) <= 1e-9) | (np.abs(unp_margins[:, 1]) <= 1e-9)
    keep_gt_0125_mask = ~excl_bf16_mask
    sens_agg = _agg_all_for_mask(keep_gt_0125_mask, "sens_gt0125|")
    sensitivity_gt_0125 = {
        "rule": "Exclude items whose unpatched |logit(A) - logit(B)| is within one bf16 step (<= 0.125) of zero in either AB or BA order",
        "threshold_bf16_step": 0.125,
        "n_total_items": int(N),
        "n_excluded_within_one_bf16_step_0125": int(excl_bf16_mask.sum()),
        "n_excluded_exact_zero_tie": int(excl_zero_mask.sum()),
        "n_retained_gt_0125": int(keep_gt_0125_mask.sum()),
        "part_134a_coarse_map": sens_agg["coarse"],
        "part_134c_fine_scan": {
            "layer_range": [f"L{fine_lo}", f"L{fine_hi}"],
            "earliest_layer_ge_050": sens_agg["earliest_ge_050"],
            "by_layer": sens_agg["fine"],
        },
        "part_134d_label_swap": {
            "xy_equal_token_count_swap": sens_agg["xy"],
            "literal_1_2_tail_aligned_sensitivity": sens_agg["d12"],
        },
    }

    if max_items is None:
        _npz_payload: Dict[str, Any] = {
            "nvf_cd_idx": np.asarray(nvf_cd, dtype=np.int32),
            "unp_margins": unp_margins.astype(np.float32),
            "d_xy_valid": d_xy_valid,
            "d_12_valid": d_12_valid,
        }
        for (lv, blk), arr in coarse_flips.items():
            _npz_payload[f"coarse__{'emb' if lv == -1 else f'L{lv}'}__{blk}"] = arr.astype(np.int8)
        for lv, arr in fine_flips.items():
            _npz_payload[f"fine__L{lv}"] = arr.astype(np.int8)
        for (lv, st), arr in d_xy_4way.items():
            _npz_payload[f"xy4__L{lv}__{st}"] = arr
            _npz_payload[f"xyf__L{lv}__{st}"] = d_xy_full[(lv, st)]
            _npz_payload[f"xyab__L{lv}__{st}"] = d_xy_ab_flip[(lv, st)].astype(np.int8)
        for (lv, st), arr in d_12_4way.items():
            _npz_payload[f"d12_4__L{lv}__{st}"] = arr
            _npz_payload[f"d12_f__L{lv}__{st}"] = d_12_full[(lv, st)]
            _npz_payload[f"d12_ab__L{lv}__{st}"] = d_12_ab_flip[(lv, st)].astype(np.int8)
        np.savez_compressed(rung1_dir / f"item134_per_item_outcomes_{mname}.npz", **_npz_payload)

    del model, tok, runner
    gc.collect()
    mx.clear_cache()

    return {
        "model": mname,
        "stack_quant": i94.STACK_QUANT_78B[mname],
        "n_layers": n_layers,
        "n_content_driven_near_vs_far_items": N,
        "bos_gate_84f_85": bos_gate,
        "parity_checks": {
            "unpatched_max_abs_diff_vs_partb_census": round(max_unp_census_diff, 5),
            "unpatched_letter_agreement": f"{n_unp_letter_agree}/{2 * N}",
            "suffix_cache_parity_opt_split": par_opt,
            "suffix_cache_parity_tail_split": par_tail,
        },
        "part_134a_coarse_map": coarse_out,
        "part_134b_guards": guards_134b,
        "part_134c_fine_scan": {
            "layer_range": [f"L{fine_lo}", f"L{fine_hi}"],
            "earliest_layer_ge_050": earliest_ge_050,
            "by_layer": fine_out,
        },
        "part_134d_label_swap": {
            "literal_1_2_equal_total_token_count_qualifying": f"{n_12_equal_len}/{N}",
            "literal_1_2_tokenization_note": (
                "Both tokenizers split ' 1' and ' 2' into two tokens ([' ', '1'] and [' ', '2']), whereas ' A' and ' B' "
                "are single tokens; thus literal 1/2 prompts are +4 tokens longer on every item and predict ' ' (space) "
                "after 'Answer: Option'. Tail-aligned 1/2 sensitivity is reported below alongside the exact equal-token-count X/Y swap."
            ),
            "xy_equal_total_token_count_qualifying": f"{n_xy_equal_len}/{N}",
            "xy_content_driven_count": n_xy_cd,
            "xy_equal_token_count_swap": d134_xy,
            "literal_1_2_content_driven_trailing_space_count": n_12_cd,
            "literal_1_2_tail_aligned_sensitivity": d134_12,
        },
        "sensitivity_exclude_margin_le_0125": sensitivity_gt_0125,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Item 134: Decision-circuit coarse/fine map & label-swap test (Mac MLX).")
    ap.add_argument("--arn-csv", type=Path, default=DEFAULT_ARN_CSV)
    ap.add_argument("--rung1-dir", type=Path, default=DEFAULT_RUNG1_DIR)
    ap.add_argument("--models", default="qwen38_27b,gemma4_31b")
    ap.add_argument("--max-items", type=int, default=None, help="Optional cap for calibration smoke run.")
    ap.add_argument("--self-test", action="store_true", help="CPU-only self-test + 134f alignment check (zero GPU).")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()
    t0 = time.time()

    res = load_arn_csv(args.arn_csv)
    triples = res[0] if isinstance(res, tuple) else res
    audit_134f = compute_134f_alignment_audit(triples, args.rung1_dir)

    if args.self_test:
        b = _boot_ci(np.array([1.0, 1.0, 0.0, 1.0]), 12345, n_boot=500)
        assert b["mean"] == 0.75 and b["n_items"] == 4
        assert audit_134f["tail_exact_4tok_parity"] is True
        # Verify Point 4 bf16-step (<= 0.125) margin exclusion counts on cached rung1 unpatched diffs
        for _m, _exp_excl in (("qwen38_27b", 36), ("gemma4_31b", 0)):
            _zp = args.rung1_dir / f"arn_census_rung1_states_{_m}.npz"
            if _zp.exists():
                _ua = np.load(_zp)["cond1__diff_ab_orders"].astype(np.float64)
                _cd = [i for i, t in enumerate(triples) if t["category"] == "near_vs_far" and ((_ua[i, 0] > 0.0) != (_ua[i, 1] > 0.0))]
                _m_arr = _ua[_cd]
                _n_ex = int(((np.abs(_m_arr[:, 0]) <= 0.125 + 1e-9) | (np.abs(_m_arr[:, 1]) <= 0.125 + 1e-9)).sum())
                assert _n_ex == _exp_excl, f"Expected {_exp_excl} margin<=0.125 items for {_m}, got {_n_ex}"
        print("ITEM134_SELF_TEST_OK 134f_both_cd=", audit_134f["by_subset"]["content_driven_both_models"]["unicode_word"], flush=True)
        return

    models_req = [m.strip() for m in args.models.split(",") if m.strip()]
    models_out: Dict[str, Any] = {}
    for m in models_req:
        models_out[m] = _run_model_134(m, triples, args.rung1_dir, max_items=args.max_items)

    # Part 134e plain summary statements
    plain_134e = {}
    findings = []
    for m, md in models_out.items():
        c134 = md["part_134c_fine_scan"]
        d_xy = md["part_134d_label_swap"]["xy_equal_token_count_swap"]
        d_12 = md["part_134d_label_swap"]["literal_1_2_tail_aligned_sensitivity"]
        s0125 = md["sensitivity_exclude_margin_le_0125"]
        s_xy = s0125["part_134d_label_swap"]["xy_equal_token_count_swap"]
        plain_134e[m] = {
            "xy_n_qualifying_items": d_xy["n_qualifying_items"],
            "xy_any_layer_matching_ab_ge_050_4way": d_xy["any_layer_matching_ab_ge_050_4way"],
            "xy_any_layer_matching_ab_ge_050_full_vocab": d_xy["any_layer_matching_ab_ge_050_full_vocab"],
            "xy_max_matching_ab_4way": d_xy["max_matching_ab_4way"],
            "xy_max_matching_ab_full_vocab": d_xy["max_matching_ab_full_vocab"],
            "literal_1_2_equal_token_count_qualifying": md["part_134d_label_swap"]["literal_1_2_equal_total_token_count_qualifying"],
            "literal_1_2_sens_n_qualifying_items": d_12["n_qualifying_items"],
            "literal_1_2_sens_any_layer_matching_ab_ge_050_4way": d_12["any_layer_matching_ab_ge_050_4way"],
            "literal_1_2_sens_max_matching_ab_4way": d_12["max_matching_ab_4way"],
            "sensitivity_gt_0125_n_excluded": s0125["n_excluded_within_one_bf16_step_0125"],
            "sensitivity_gt_0125_n_retained": s0125["n_retained_gt_0125"],
            "sensitivity_gt_0125_earliest_134c_ge_050": s0125["part_134c_fine_scan"]["earliest_layer_ge_050"],
            "sensitivity_gt_0125_xy_n_qualifying": s_xy["n_qualifying_items"],
            "sensitivity_gt_0125_xy_max_matching_ab_4way": s_xy["max_matching_ab_4way"],
            "plain_statement": (
                f"In {m}: literal 1/2 has {md['part_134d_label_swap']['literal_1_2_equal_total_token_count_qualifying']} equal-token-count items; "
                f"under the exact equal-token-count X/Y swap (n={d_xy['n_qualifying_items']}/{md['n_content_driven_near_vs_far_items']}), "
                + (
                    f"YES — matching A/B letter rate reaches >= 0.50 (peak 4-way {d_xy['max_matching_ab_4way']['rate']:.4f} at {d_xy['max_matching_ab_4way']['site']} {d_xy['max_matching_ab_4way']['layer']}; "
                    f"peak full-vocab {d_xy['max_matching_ab_full_vocab']['rate']:.4f} at {d_xy['max_matching_ab_full_vocab']['site']} {d_xy['max_matching_ab_full_vocab']['layer']})."
                    if d_xy["any_layer_matching_ab_ge_050_4way"]
                    else f"NO layer shows a matching A/B letter rate >= 0.50 (peak 4-way {d_xy['max_matching_ab_4way']['rate']:.4f} at {d_xy['max_matching_ab_4way']['site']} {d_xy['max_matching_ab_4way']['layer']}; "
                         f"peak full-vocab {d_xy['max_matching_ab_full_vocab']['rate']:.4f})."
                )
            ),
        }
        findings.append(
            f"{m}: 134b guards PASSED (Block 5 = 1.000 at all coarse layers, Block 1 emb_out = 1.000); "
            f"134c earliest final_pos layer >= 0.50 = {c134['earliest_layer_ge_050']} "
            f"(sensitivity margin>0.125: excl {s0125['n_excluded_within_one_bf16_step_0125']}/{s0125['n_total_items']}, "
            f"earliest = {s0125['part_134c_fine_scan']['earliest_layer_ge_050']}, X/Y valid = {s_xy['n_qualifying_items']}); "
            f"134e: {plain_134e[m]['plain_statement']}"
        )
    findings.append(
        f"134f cross-model word-end alignment (NOT run): {audit_134f['by_subset']['content_driven_both_models']['unicode_word']['both_option_and_tail_exact']}/"
        f"{audit_134f['by_subset']['content_driven_both_models']['n_items']} jointly content-driven near_vs_far items "
        f"({audit_134f['by_subset']['near_vs_far_all']['unicode_word']['both_option_and_tail_exact']}/294 all near_vs_far) "
        f"allow exact 1-to-1 word-end alignment in both option block and tail (tail has exact 4-token parity)."
    )

    report = {
        "item": "134_decision_circuit_coarse_fine_and_label_swap",
        "status": "COMPLETE" if args.max_items is None else f"SMOKE_MAX_ITEMS_{args.max_items}",
        "exploratory_only": True,
        "stated_limit_referee_point3": (
            "An 'unchanged' outcome does not distinguish 'no decision at this site' from 'decision held as a pointer to content'. "
            "This map times when the slot is fixed in the tail, not when the comparison is made."
        ),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "models": models_out,
        "part_134e_plain_statements": plain_134e,
        "part_134f_cross_model_alignment_audit": audit_134f,
        "findings": findings,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    tmp = args.out_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, args.out_json)
    print(f"ITEM134_DECISION_CIRCUIT_DONE saved={args.out_json} elapsed={report['elapsed_sec']}s", flush=True)
    for f in findings:
        print("  FINDING:", f, flush=True)


if __name__ == "__main__":
    main()
