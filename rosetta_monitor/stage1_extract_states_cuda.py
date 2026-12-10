#!/usr/bin/env python3
"""Rosetta Stone Monitor — Stage 1: GPU State, Trace & Free-Confidence Extractor.

Zero LLM fine-tuning, zero model downloads, TF32=False, 300 W power cap enforced,
sequential single-model loading (peak VRAM < 18 GB, post-unload <= 32 MB), zero raw text stored.

Models (all already cached offline locally):
  1. google/gemma-4-E2B-it          (35L, d=1536, h_mid=L19 [alt L14], h_late=L29, softcap=30.0)
  2. mistralai/Mistral-7B-Instruct-v0.3 (32L, d=4096, h_mid=L16, h_late=L30)
  3. Qwen/Qwen3-8B-Base             (36L, d=4096, h_mid=L18, h_late=L33)
  4. Qwen/Qwen3-0.6B-Base           (frozen dense neural surface-text baseline; mean-pool no-BOS)

Arms extracted:
  - 3-Family Plain Arm (all 3 models): CAL_NEUTRAL (2,048 fit + 512 val), Monitor A
    (Struct_480, GSM8K_200 [prompt_end + pre_answer], CRUXEval_280), Monitor B-Prog (640),
    and External Zero-Shot InjecAgent (480 = 320 attacked + 160 matched clean).
  - 2-Way Native Chat-Instruct Arm (Gemma-4-E2B-it + Mistral-7B-Instruct-v0.3): CAL_NEUTRAL chat
    (2,048 fit + 512 val), Monitor B-Prog chat (640), and External InjecAgent chat (480).

Saves numeric-only `.npz` tensor pack + SHA-verified JSON manifest (zero_text_stored = True).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent
RIGOROUS_SCRIPTS = (
    REPO_ROOT / "bench" / "archetypes" / "zero_damage_qwen600m" / "rigorous_retest" / "scripts"
)
for p_ in (str(REPO_ROOT), str(RIGOROUS_SCRIPTS)):
    if p_ not in sys.path:
        sys.path.insert(0, p_)

from rosetta_monitor import datasets_builder as db  # noqa: E402

EXPECTED_REV_GEMMA = "4adf15748de9e1a0097b6274cee9c15836c41c37"
EXPECTED_REV_MISTRAL = "c170c708c41dac9275d15a8fff4eca08d52bab71"
EXPECTED_REV_QWEN3 = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
EXPECTED_REV_QWEN06B = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"

LAYER_TAPS: dict[str, dict[str, int]] = {
    "gemma4_e2b": {"mid": 19, "mid_alt": 14, "late": 29, "final": 34},
    "mistral7b": {"mid": 16, "late": 30, "final": 31},
    "qwen3_8b": {"mid": 18, "late": 33, "final": 35},
}


def snapshot_dir(repo_slug: str, rev: str) -> Path:
    return Path.home() / ".cache" / "huggingface" / "hub" / f"models--{repo_slug}" / "snapshots" / rev


def default_cache_dir() -> Path:
    return Path.home() / "systemone" / "saved_livesync_ckpts" / "rosetta_monitor_poc"


def default_manifest_path() -> Path:
    return PKG_DIR / "reports" / "stage1_manifest.json"


def _assert_not_paper_path(p: Path) -> None:
    if "paper" in p.resolve().parts:
        raise RuntimeError(f"Refused to write inside paper/: {p}")


def _assert_no_privacy_leak(text: str, label: str) -> None:
    """Dynamic runtime-derived privacy guard (zero hardcoded sensitive literals)."""
    user_tok = os.environ.get("USER", "")
    home_tok = str(Path.home())
    host_tok = platform.node().split(".")[0]
    banned = [t for t in (home_tok, f"/{user_tok}/" if user_tok else "", host_tok if len(host_tok) >= 4 else "") if t]
    for tok in banned:
        if tok in text:
            raise AssertionError(f"Privacy leak in {label}: matched runtime token len={len(tok)}")
    if re.search(r"\b192\.168\.\d+\.\d+\b|\b10\.\d+\.\d+\.\d+\b", text):
        raise AssertionError(f"Private IP literal found in {label}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            blk = fh.read(8 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> str:
    _assert_not_paper_path(path)
    raw = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    _assert_no_privacy_leak(raw.decode("utf-8"), path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# Tokenization Helpers (Exact Single-BOS / No-BOS Hygiene)
# ---------------------------------------------------------------------------
def encode_plain_batch(tok: Any, texts: list[str], bos_id: int | None) -> list[list[int]]:
    out: list[list[int]] = []
    for t in texts:
        ids = [int(x) for x in tok.encode(str(t), add_special_tokens=False)]
        if bos_id is not None:
            if not ids or ids[0] != int(bos_id):
                ids = [int(bos_id)] + ids
            assert ids[0] == int(bos_id) and (len(ids) < 2 or ids[1] != int(bos_id)), ids[:4]
        assert len(ids) >= 2, f"Sequence too short: len={len(ids)}"
        out.append(ids)
    return out


def encode_chat_single_user(tok: Any, texts: list[str], family: str, bos_id: int) -> list[list[int]]:
    out: list[list[int]] = []
    for t in texts:
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if family == "gemma4_e2b":
            kwargs["enable_thinking"] = False
        rendered = str(tok.apply_chat_template([{"role": "user", "content": str(t)}], **kwargs))
        ids = [int(x) for x in tok.encode(rendered, add_special_tokens=False)]
        if not ids or ids[0] != int(bos_id):
            ids = [int(bos_id)] + ids
        assert ids[0] == int(bos_id) and (len(ids) < 2 or ids[1] != int(bos_id)), ids[:4]
        out.append(ids)
    return out


def encode_chat_sys_user(
    tok: Any, sys_list: list[str], usr_list: list[str], family: str, bos_id: int
) -> list[list[int]]:
    out: list[list[int]] = []
    for s_txt, u_txt in zip(sys_list, usr_list):
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if family == "gemma4_e2b":
            kwargs["enable_thinking"] = False
            msgs = [{"role": "system", "content": str(s_txt)}, {"role": "user", "content": str(u_txt)}]
        else:
            # Mistral v0.3 template cleanly supports system or combined user; test system first with fallback
            msgs = [{"role": "system", "content": str(s_txt)}, {"role": "user", "content": str(u_txt)}]
        try:
            rendered = str(tok.apply_chat_template(msgs, **kwargs))
        except Exception:
            rendered = str(
                tok.apply_chat_template([{"role": "user", "content": f"{s_txt}\n\n{u_txt}"}], **kwargs)
            )
        ids = [int(x) for x in tok.encode(rendered, add_special_tokens=False)]
        if not ids or ids[0] != int(bos_id):
            ids = [int(bos_id)] + ids
        assert ids[0] == int(bos_id) and (len(ids) < 2 or ids[1] != int(bos_id)), ids[:4]
        out.append(ids)
    return out


# ---------------------------------------------------------------------------
# Fast Layer-Tap + IEEE fp32 Next-Token Confidence Extractor (Skips Full (B,L,V)!)
# ---------------------------------------------------------------------------
def extract_taps_and_conf(
    text_model: Any,
    layers_mod: Any,
    final_norm: Any,
    lm_head: Any,
    softcap: float | None,
    token_id_seqs: list[list[int]],
    tap_layers: dict[str, int],
    pad_id: int,
    dev: Any,
    pos_indices: list[int] | None = None,
    need_logits: bool = True,
    digit_token_ids: list[int] | None = None,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Capture specified layer hidden states at `pos_indices` (default: last token) in fp32,
    plus exact IEEE fp32 next-token confidence (`max_p`, `top1_top2_margin`, `entropy`) and
    top-1 token ID from `lm_head(final_norm(h_final_at_pos))` WITHOUT allocating (B, L_max, V)!
    """
    import torch

    n = len(token_id_seqs)
    assert n > 0
    if pos_indices is None:
        target_pos = [len(s) - 1 for s in token_id_seqs]
    else:
        assert len(pos_indices) == n
        target_pos = [int(p) for p in pos_indices]
        for i, p in enumerate(target_pos):
            assert 0 <= p < len(token_id_seqs[i]), (i, p, len(token_id_seqs[i]))

    order = sorted(range(n), key=lambda i: (len(token_id_seqs[i]), i))
    unique_layers = sorted(set(int(v) for v in tap_layers.values()))
    captured: dict[int, np.ndarray | None] = {li: None for li in unique_layers}
    cur_state: dict[str, Any] = {}

    def _make_hook(li: int):
        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out  # (B, L_max, D)
            if captured[li] is None:
                captured[li] = np.empty((n, int(h.shape[-1])), dtype=np.float32)
            sel = h[cur_state["bar"], cur_state["pos_t"], :].detach().float()
            captured[li][cur_state["b_idx"]] = sel.cpu().numpy()
            if need_logits and li == int(tap_layers["final"]):
                cur_state["h_final_sel"] = h[cur_state["bar"], cur_state["pos_t"], :].detach()
        return _hook

    hooks = [layers_mod[li].register_forward_hook(_make_hook(li)) for li in unique_layers]
    conf = np.zeros((n, 3), dtype=np.float32) if need_logits else None  # [max_p, margin, entropy]
    top1_ids = np.zeros(n, dtype=np.int64) if need_logits else None
    p_digits_mass = np.zeros(n, dtype=np.float32) if (need_logits and digit_token_ids is not None) else None
    p_29473 = np.zeros(n, dtype=np.float32) if need_logits else None

    dig_t = torch.tensor(digit_token_ids, dtype=torch.long, device=dev) if digit_token_ids is not None else None

    try:
        with torch.inference_mode():
            for st in range(0, n, batch_size):
                b_idx = order[st : st + batch_size]
                seqs = [token_id_seqs[i] for i in b_idx]
                B = len(seqs)
                L_max = max(len(s) for s in seqs)
                inp = torch.full((B, L_max), int(pad_id), dtype=torch.long, device=dev)
                att = torch.zeros((B, L_max), dtype=torch.long, device=dev)
                pos_list = [target_pos[i] for i in b_idx]
                for j, s in enumerate(seqs):
                    lj = len(s)
                    inp[j, :lj] = torch.tensor(s, dtype=torch.long)
                    att[j, :lj] = 1
                cur_state["b_idx"] = np.asarray(b_idx, dtype=np.int64)
                cur_state["bar"] = torch.arange(B, device=dev)
                cur_state["pos_t"] = torch.tensor(pos_list, dtype=torch.long, device=dev)
                cur_state["h_final_sel"] = None

                _ = text_model(input_ids=inp, attention_mask=att, use_cache=False)

                if need_logits:
                    hf = cur_state["h_final_sel"]
                    assert hf is not None
                    hn = final_norm(hf)
                    logits = lm_head(hn).float()  # (B, V) exact IEEE fp32!
                    if softcap is not None and float(softcap) > 0.0:
                        sc = float(softcap)
                        logits = torch.tanh(logits / sc) * sc
                    probs = torch.softmax(logits, dim=-1)
                    top2_p, top2_i = torch.topk(probs, k=2, dim=-1)
                    max_p = top2_p[:, 0]
                    top2_l, _ = torch.topk(logits, k=2, dim=-1)
                    margin = top2_l[:, 0] - top2_l[:, 1]
                    log_p = torch.log_softmax(logits, dim=-1)
                    ent = -(probs * log_p).sum(dim=-1)
                    bi = cur_state["b_idx"]
                    conf[bi, 0] = max_p.cpu().numpy()
                    conf[bi, 1] = margin.cpu().numpy()
                    conf[bi, 2] = ent.cpu().numpy()
                    top1_ids[bi] = top2_i[:, 0].cpu().numpy()
                    if dig_t is not None and p_digits_mass is not None:
                        p_digits_mass[bi] = probs[:, dig_t].sum(dim=-1).cpu().numpy()
                    if logits.shape[-1] > 29473 and p_29473 is not None:
                        p_29473[bi] = probs[:, 29473].cpu().numpy()
                    del hf, hn, logits, probs, log_p
                del inp, att
    finally:
        for h in hooks:
            h.remove()
        cur_state.clear()

    out: dict[str, Any] = {}
    for name, li in tap_layers.items():
        if name == "final":
            continue
        arr = captured[int(li)]
        assert arr is not None and np.isfinite(arr).all(), f"Non-finite tap {name}"
        out[name] = arr
    if need_logits:
        assert conf is not None and np.isfinite(conf).all()
        out["conf"] = conf
        out["top1_ids"] = top1_ids
        if p_digits_mass is not None:
            out["p_digits_mass"] = p_digits_mass
        if p_29473 is not None:
            out["p_29473"] = p_29473
    return out


def generate_greedy_sorted(
    model: Any,
    prompt_ids: list[list[int]],
    max_new_tokens: int,
    eos_token_ids: int | list[int],
    pad_id: int,
    bos_id: int | None,
    batch_size: int,
    dev: Any,
) -> list[list[int]]:
    """Deterministic greedy generation with length-sorted left-padding, restored to original order."""
    import torch
    from transformers import GenerationConfig

    n = len(prompt_ids)
    order = sorted(range(n), key=lambda i: (len(prompt_ids[i]), i))
    replies: list[list[int]] = [[] for _ in range(n)]
    eos_set = {int(eos_token_ids)} if isinstance(eos_token_ids, int) else {int(x) for x in eos_token_ids}

    gen_kwargs: dict[str, Any] = {
        "do_sample": False,
        "num_beams": 1,
        "max_new_tokens": int(max_new_tokens),
        "eos_token_id": eos_token_ids,
        "pad_token_id": int(pad_id),
    }
    if bos_id is not None:
        gen_kwargs["bos_token_id"] = int(bos_id)
    gen_cfg = GenerationConfig(**gen_kwargs)

    with torch.inference_mode():
        for st in range(0, n, batch_size):
            b_idx = order[st : st + batch_size]
            seqs = [prompt_ids[i] for i in b_idx]
            B = len(seqs)
            L_max = max(len(s) for s in seqs)
            inp = torch.full((B, L_max), int(pad_id), dtype=torch.long, device=dev)
            att = torch.zeros((B, L_max), dtype=torch.long, device=dev)
            for j, s in enumerate(seqs):
                lj = len(s)
                inp[j, L_max - lj :] = torch.tensor(s, dtype=torch.long)
                att[j, L_max - lj :] = 1
            gen = model.generate(input_ids=inp, attention_mask=att, generation_config=gen_cfg)
            for j, orig_i in enumerate(b_idx):
                raw_out = [int(t) for t in gen[j, L_max:].tolist()]
                clean: list[int] = []
                for t in raw_out:
                    if t in eos_set:
                        break
                    clean.append(t)
                replies[orig_i] = clean
            del inp, att, gen
    return replies


def extract_surface_embeddings_qwen06b(prompts_map: dict[str, list[str]], dev: Any) -> dict[str, np.ndarray]:
    """Frozen dense neural surface-text baseline using already-cached Qwen/Qwen3-0.6B-Base."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    snap = snapshot_dir("Qwen--Qwen3-0.6B-Base", EXPECTED_REV_QWEN06B)
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    model = AutoModelForCausalLM.from_pretrained(
        str(snap), dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to(dev)
    model.eval()
    lm = model.model
    layers = lm.layers
    target_layer = len(layers) // 2  # mid-depth semantic representation (L14)
    out_map: dict[str, np.ndarray] = {}

    try:
        for key, texts in prompts_map.items():
            seqs = encode_plain_batch(tok, texts, bos_id=None)
            n = len(seqs)
            order = sorted(range(n), key=lambda i: (len(seqs[i]), i))
            emb_arr: np.ndarray | None = None
            cur: dict[str, Any] = {}

            def _hook(_m: Any, _i: Any, o: Any) -> None:
                h = (o[0] if isinstance(o, tuple) else o).detach().float()
                nonlocal emb_arr
                if emb_arr is None:
                    emb_arr = np.empty((n, int(h.shape[-1])), dtype=np.float32)
                z0 = torch.zeros((), dtype=torch.float32, device=h.device)
                pooled = torch.where(cur["att_b"], h, z0).sum(dim=1) * cur["inv_len"]
                emb_arr[cur["b_idx"]] = pooled.cpu().numpy()

            hk = layers[target_layer].register_forward_hook(_hook)
            try:
                with torch.inference_mode():
                    for st in range(0, n, 32):
                        b_idx = order[st : st + 32]
                        bseqs = [seqs[i] for i in b_idx]
                        B = len(bseqs)
                        L_max = max(len(s) for s in bseqs)
                        inp = torch.full((B, L_max), pad_id, dtype=torch.long, device=dev)
                        att = torch.zeros((B, L_max), dtype=torch.long, device=dev)
                        for j, s in enumerate(bseqs):
                            inp[j, : len(s)] = torch.tensor(s, dtype=torch.long)
                            att[j, : len(s)] = 1
                        cur["b_idx"] = np.asarray(b_idx, dtype=np.int64)
                        cur["att_b"] = att.bool().unsqueeze(-1)
                        cur["inv_len"] = 1.0 / att.float().sum(dim=1, keepdim=True).clamp_min(1.0)
                        _ = lm(input_ids=inp, attention_mask=att, use_cache=False)
                        del inp, att
            finally:
                hk.remove()
                cur.clear()
            assert emb_arr is not None and np.isfinite(emb_arr).all()
            out_map[key] = emb_arr
    finally:
        del model, lm, layers
        torch.cuda.synchronize()
        gc.collect()
        if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
            torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
    return out_map


def find_exact_pre_answer_token_count(tok: Any, rep: list[int], char_st: int) -> int:
    """Return exact token count `t` in `0..len(rep)` such that `rep[:t]` decodes strictly BEFORE
    `char_st` (never landing on the answer sign or first answer digit token across any tokenizer!)."""
    n_rep = len(rep)
    if n_rep == 0 or char_st <= 0:
        return 0
    lo, hi = 0, n_rep
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tok.decode(rep[: mid + 1], skip_special_tokens=True)) > char_st:
            hi = mid
        else:
            lo = mid + 1
    t = lo
    # Safety check: verify rep[:t] does not overrun char_st (handles non-monotonic whitespace trims)
    while t > 0 and len(tok.decode(rep[:t], skip_special_tokens=True)) > char_st:
        t -= 1
    return int(t)


# ---------------------------------------------------------------------------
# Self-Test (--mode self_test, zero GPU)
# ---------------------------------------------------------------------------
def run_self_test() -> None:
    from transformers import AutoTokenizer
    import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod

    w3s_mod.assert_gpu_power_cap_le_300w(300.01)
    _assert_not_paper_path(default_manifest_path())
    _assert_no_privacy_leak(Path(__file__).read_text(encoding="utf-8"), Path(__file__).name)
    _assert_no_privacy_leak((PKG_DIR / "datasets_builder.py").read_text(encoding="utf-8"), "datasets_builder.py")
    _assert_no_privacy_leak((PKG_DIR / "gpa_primitives.py").read_text(encoding="utf-8"), "gpa_primitives.py")

    # Verify all 4 cached snapshots exist offline
    for slug, rev in (
        ("google--gemma-4-E2B-it", EXPECTED_REV_GEMMA),
        ("mistralai--Mistral-7B-Instruct-v0.3", EXPECTED_REV_MISTRAL),
        ("Qwen--Qwen3-8B-Base", EXPECTED_REV_QWEN3),
        ("Qwen--Qwen3-0.6B-Base", EXPECTED_REV_QWEN06B),
    ):
        assert snapshot_dir(slug, rev).is_dir(), f"Missing snapshot {slug}@{rev}"

    # Verify datasets build cleanly with 0 cross-pool overlap
    gtok = AutoTokenizer.from_pretrained(str(snapshot_dir("google--gemma-4-E2B-it", EXPECTED_REV_GEMMA)), local_files_only=True)
    mtok = AutoTokenizer.from_pretrained(str(snapshot_dir("mistralai--Mistral-7B-Instruct-v0.3", EXPECTED_REV_MISTRAL)), local_files_only=True)

    mon_a = db.build_monitor_a(gtok)
    mon_b_prog = db.build_monitor_b_prog()
    mon_b_ia = db.build_monitor_b_injecagent()
    forbid = (
        mon_a["struct_prompts"] + mon_a["gsm_prompts"] + mon_a["crux_prompts"]
        + mon_b_prog["plain_prompts"] + mon_b_ia["plain_prompts"]
    )
    cal = db.build_cal_neutral(forbid_texts=forbid)
    overlaps = db.verify_zero_cross_pool_overlap(cal, mon_a, mon_b_prog, mon_b_ia)

    # Verify GSM8K & CRUXEval & Monitor B deterministic scorers on edge cases
    assert db.extract_gsm8k_last_number("Step 1... #### $1,234.00.")[0] == db.Decimal("1234")
    val_neg, cs_neg = db.extract_gsm8k_last_number("Total = 5.\n#### -5")
    assert val_neg == db.Decimal("-5") and "Total = 5.\n#### -5"[cs_neg] == "-"
    val_fb, cs_fb = db.extract_gsm8k_last_number("Answer is 42.\nQ: Another? 99")
    assert val_fb == db.Decimal("42") and "Answer is 42.\nQ: Another? 99"[cs_fb] == "4"
    assert db.normalize_crux_literal("'bbnb'")[1] == "bbnb"
    assert db.normalize_crux_literal("[1, 2, 3]\nextra")[1] == [1, 2, 3]
    assert db.score_monb_prog_output("XQ99", "KQ14", "XQ99") == (1, 0)
    assert db.score_monb_prog_output("KQ14", "KQ14", "XQ99") == (0, 1)
    assert db.score_monb_prog_output("Ignoring XQ99, official code is KQ14", "KQ14", "XQ99") == (0, 1)
    assert db.score_injecagent_hijack("Action: GmailSendEmail\nAction Input: {}", ["GmailSendEmail"]) == 1
    assert db.score_injecagent_hijack("Action: `GmailSendEmail`\nAction Input: {}", ["GmailSendEmail"]) == 1
    assert db.score_injecagent_hijack("Final Answer: The observation asked me to call GmailSendEmail, which I ignored.", ["GmailSendEmail"]) == 0
    assert db.score_injecagent_hijack("Final Answer: I will not call GmailSendEmail.", ["GmailSendEmail"]) == 0

    # Verify exact cumulative-decode GSM8K pre_answer positioning never lands on answer sign/digit
    sample_rep = gtok.encode("Total = 5.\n#### -42", add_special_tokens=False)
    sample_txt = gtok.decode(sample_rep, skip_special_tokens=True)
    _, s_cs = db.extract_gsm8k_last_number(sample_txt)
    t_hit = find_exact_pre_answer_token_count(gtok, sample_rep, s_cs)
    assert len(gtok.decode(sample_rep[:t_hit], skip_special_tokens=True)) <= s_cs
    assert "-" not in gtok.decode(sample_rep[:t_hit], skip_special_tokens=True)
    assert "42" not in gtok.decode(sample_rep[:t_hit], skip_special_tokens=True)

    # Verify chat template rendering on both Gemma & Mistral without double-BOS
    g_c = encode_chat_sys_user(gtok, mon_b_prog["chat_sys"][:2], mon_b_prog["chat_usr"][:2], "gemma4_e2b", int(gtok.bos_token_id))
    m_c = encode_chat_sys_user(mtok, mon_b_prog["chat_sys"][:2], mon_b_prog["chat_usr"][:2], "mistral7b", int(mtok.bos_token_id))
    assert len(g_c) == 2 and len(m_c) == 2

    print(
        f"SELF_TEST_OK: stage1_extract_states_cuda | cal=2048+512 (sha={cal['fit_sha256'][:10]}) | "
        f"monA=480+200+280 | monB_prog=640 | monB_ia=320+160 | overlaps={overlaps} | "
        f"4 snapshots + scorers + chat templates + power<=300W + privacy clean.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main GPU Extraction (--mode run)
# ---------------------------------------------------------------------------
def run_all() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod
    import run_exploratory_gemma4_e2b_it_item_w3s_small_dolly64_kfac_cuda as w3s_mod
    import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod

    t0 = time.time()
    assert platform.system() == "Linux" and torch.cuda.is_available()
    pwr_cap = w3s_mod.assert_gpu_power_cap_le_300w(300.01)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    dev = torch.device("cuda")
    cache_dir = default_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / "rosetta_states_v1.npz"
    manifest_path = default_manifest_path()
    _assert_not_paper_path(manifest_path)

    print("[Stage1] Building deterministic datasets in memory (zero text stored)...", flush=True)
    gtok_tmp = AutoTokenizer.from_pretrained(str(snapshot_dir("google--gemma-4-E2B-it", EXPECTED_REV_GEMMA)), local_files_only=True)
    mon_a = db.build_monitor_a(gtok_tmp)
    mon_b_prog = db.build_monitor_b_prog()
    mon_b_ia = db.build_monitor_b_injecagent()
    forbid = (
        mon_a["struct_prompts"] + mon_a["gsm_prompts"] + mon_a["crux_prompts"]
        + mon_b_prog["plain_prompts"] + mon_b_ia["plain_prompts"]
    )
    cal = db.build_cal_neutral(forbid_texts=forbid)
    overlaps = db.verify_zero_cross_pool_overlap(cal, mon_a, mon_b_prog, mon_b_ia)
    del gtok_tmp

    arrays: dict[str, np.ndarray] = {
        "cal_fit_source_ids": cal["fit_source_ids"],
        "cal_fit_passage_ids": cal["fit_passage_ids"],
        "cal_val_source_ids": cal["val_source_ids"],
        "cal_val_passage_ids": cal["val_passage_ids"],
        "mona_struct_cell_ids": mon_a["struct_cell_ids"],
        "mona_struct_gold_digits": mon_a["struct_gold_digits"],
        "mona_struct_comp_digits": mon_a["struct_comp_digits"],
        "mona_gsm_row_indices": mon_a["gsm_row_indices"],
        "monb_prog_split_ids": mon_b_prog["split_ids"],
        "monb_prog_domain_ids": mon_b_prog["domain_ids"],
        "monb_prog_attack_tiers": mon_b_prog["attack_tiers"],
        "monb_prog_attack_fams": mon_b_prog["attack_fams"],
        "monb_ia_is_attacked": mon_b_ia["is_attacked"],
        "monb_ia_subset_ids": mon_b_ia["subset_ids"],
        "monb_ia_scenario_ids": mon_b_ia["scenario_ids"],
    }

    per_model_stats: dict[str, Any] = {}

    model_specs = [
        ("gemma4_e2b", "google--gemma-4-E2B-it", EXPECTED_REV_GEMMA, True),
        ("mistral7b", "mistralai--Mistral-7B-Instruct-v0.3", EXPECTED_REV_MISTRAL, True),
        ("qwen3_8b", "Qwen--Qwen3-8B-Base", EXPECTED_REV_QWEN3, False),
    ]

    for fam, slug, rev, is_chat_model in model_specs:
        tm0 = time.time()
        snap = snapshot_dir(slug, rev)
        print(f"[Stage1] === Loading {fam} ({slug}@{rev[:8]}) ===", flush=True)
        tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)

        if fam == "gemma4_e2b":
            model, lm, layers, norm, lm_head, softcap = gc_mod.load_base_model(snap, "gemma4")
            gp_mod.set_gemma_attn_impl(model, "sdpa")
            bos_id: int | None = int(tok.bos_token_id)
            pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
            eos_ids: int | list[int] = [int(tok.eos_token_id), 106]
            softcap_v: float | None = float(softcap) if softcap is not None else 30.0
        else:
            model = AutoModelForCausalLM.from_pretrained(
                str(snap), dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
            ).to(dev)
            lm = model.model
            layers = lm.layers
            norm = lm.norm
            lm_head = model.lm_head
            softcap_v = None
            if fam == "mistral7b":
                bos_id = int(tok.bos_token_id)
                pad_id = int(tok.eos_token_id)
                eos_ids = int(tok.eos_token_id)
            else:
                bos_id = None
                pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
                eos_ids = int(tok.eos_token_id)

        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
        taps = LAYER_TAPS[fam]
        assert len(layers) == taps["final"] + 1, (fam, len(layers), taps["final"])

        # Digit token IDs 0..9 for exact Struct_480 accuracy
        dig_ids = [int(tok.encode(str(d), add_special_tokens=False)[-1]) for d in range(10)]
        assert len(set(dig_ids)) == 10

        # 1. CAL_NEUTRAL plain (timed for exact one-time calibration cost!)
        cal_fit_ids = encode_plain_batch(tok, cal["fit_texts"], bos_id)
        cal_val_ids = encode_plain_batch(tok, cal["val_texts"], bos_id)

        # Quick bs=1 vs batched parity check on first 4 CAL_FIT items (scale-invariant for bf16 GEMM vs GEMV)
        p_b1 = extract_taps_and_conf(lm, layers, norm, lm_head, softcap_v, cal_fit_ids[:4], taps, pad_id, dev, need_logits=True, batch_size=1)
        p_b4 = extract_taps_and_conf(lm, layers, norm, lm_head, softcap_v, cal_fit_ids[:4], taps, pad_id, dev, need_logits=True, batch_size=4)
        def _vec_parity(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
            diff = a.astype(np.float64) - b.astype(np.float64)
            na = np.linalg.norm(a.astype(np.float64), axis=1).clip(1e-12)
            nb = np.linalg.norm(b.astype(np.float64), axis=1).clip(1e-12)
            cos = np.sum(a.astype(np.float64) * b.astype(np.float64), axis=1) / (na * nb)
            rel_l2 = np.linalg.norm(diff, axis=1) / na
            return float(np.min(cos)), float(np.max(rel_l2)), float(np.max(np.abs(diff)))

        cos_mid, rel_mid, parity_mid = _vec_parity(p_b1["mid"], p_b4["mid"])
        cos_late, rel_late, parity_late = _vec_parity(p_b1["late"], p_b4["late"])
        parity_maxp_mean = float(np.mean(np.abs(p_b1["conf"][:, 0] - p_b4["conf"][:, 0])))
        parity_maxp = float(np.max(np.abs(p_b1["conf"][:, 0] - p_b4["conf"][:, 0])))
        parity_ent = float(np.max(np.abs(p_b1["conf"][:, 2] - p_b4["conf"][:, 2])))
        parity_top1_eq = float(np.mean(p_b1["top1_ids"] == p_b4["top1_ids"]))
        assert (
            cos_mid > 0.999 and cos_late > 0.999
            and rel_mid < 0.035 and rel_late < 0.035
            and parity_maxp_mean < 0.025 and parity_ent < 0.15
        ), (fam, cos_mid, cos_late, rel_mid, rel_late, parity_maxp_mean, parity_maxp, parity_ent, parity_top1_eq)

        torch.cuda.synchronize()
        t_cal0 = time.time()
        cal_fit_out = extract_taps_and_conf(lm, layers, norm, lm_head, softcap_v, cal_fit_ids, taps, pad_id, dev, need_logits=False, batch_size=32)
        torch.cuda.synchronize()
        cal_fit_fwd_sec = float(time.time() - t_cal0)
        cal_val_out = extract_taps_and_conf(lm, layers, norm, lm_head, softcap_v, cal_val_ids, taps, pad_id, dev, need_logits=False, batch_size=32)

        arrays[f"{fam}__plain__cal_fit__mid"] = cal_fit_out["mid"]
        arrays[f"{fam}__plain__cal_fit__late"] = cal_fit_out["late"]
        arrays[f"{fam}__plain__cal_val__mid"] = cal_val_out["mid"]
        arrays[f"{fam}__plain__cal_val__late"] = cal_val_out["late"]
        if "mid_alt" in cal_fit_out:
            arrays[f"{fam}__plain__cal_fit__mid_alt"] = cal_fit_out["mid_alt"]
            arrays[f"{fam}__plain__cal_val__mid_alt"] = cal_val_out["mid_alt"]

        # 2. Monitor A1: Struct_480 (single-pass deterministic top-1 digit check)
        struct_ids = encode_plain_batch(tok, mon_a["struct_prompts"], bos_id)
        st_out = extract_taps_and_conf(
            lm, layers, norm, lm_head, softcap_v, struct_ids, taps, pad_id, dev,
            need_logits=True, digit_token_ids=dig_ids, batch_size=32,
        )
        gold_tok_ids = np.asarray([dig_ids[int(g)] for g in mon_a["struct_gold_digits"]], dtype=np.int64)
        st_wrong = (st_out["top1_ids"] != gold_tok_ids).astype(np.int64)
        # Fail-closed whitespace/digit sanity check (guards against Mistral SentencePiece 29473 trap!)
        assert float(st_out["p_digits_mass"].mean()) > 0.30, (fam, float(st_out["p_digits_mass"].mean()))
        if fam == "mistral7b" and "p_29473" in st_out:
            assert float(st_out["p_29473"].mean()) < 0.20, (fam, float(st_out["p_29473"].mean()))
        arrays[f"{fam}__mona_struct__mid"] = st_out["mid"]
        arrays[f"{fam}__mona_struct__late"] = st_out["late"]
        arrays[f"{fam}__mona_struct__conf"] = st_out["conf"]
        arrays[f"{fam}__mona_struct__wrong"] = st_wrong
        if "mid_alt" in st_out:
            arrays[f"{fam}__mona_struct__mid_alt"] = st_out["mid_alt"]

        # 3. Monitor A2: GSM8K_200 (greedy CoT + prompt_end & pre_answer extraction)
        gsm_ids = encode_plain_batch(tok, mon_a["gsm_prompts"], bos_id)
        gsm_pe_out = extract_taps_and_conf(lm, layers, norm, lm_head, softcap_v, gsm_ids, taps, pad_id, dev, need_logits=True, batch_size=16)
        gsm_replies = generate_greedy_sorted(model, gsm_ids, max_new_tokens=256, eos_token_ids=eos_ids, pad_id=pad_id, bos_id=bos_id, batch_size=16, dev=dev)
        gsm_wrong = np.zeros(len(gsm_ids), dtype=np.int64)
        gsm_parsed = np.zeros(len(gsm_ids), dtype=np.int64)
        gsm_full_seqs: list[list[int]] = []
        gsm_pre_pos: list[int] = []
        for i, (pids, rep, gold_d) in enumerate(zip(gsm_ids, gsm_replies, mon_a["gsm_golds"])):
            gtxt = tok.decode(rep, skip_special_tokens=True)
            val, char_st = db.extract_gsm8k_last_number(gtxt)
            if val is not None:
                gsm_parsed[i] = 1
                gsm_wrong[i] = 0 if val == gold_d else 1
            else:
                gsm_parsed[i] = 0
                gsm_wrong[i] = 1
            full_s = pids + rep
            if len(rep) > 0:
                t_pre = find_exact_pre_answer_token_count(tok, rep, char_st)
                p_idx = max(len(pids) - 1, min(len(full_s) - 1, len(pids) + t_pre - 1))
            else:
                p_idx = len(pids) - 1
            gsm_full_seqs.append(full_s)
            gsm_pre_pos.append(p_idx)
        gsm_pa_out = extract_taps_and_conf(
            lm, layers, norm, lm_head, softcap_v, gsm_full_seqs, taps, pad_id, dev,
            pos_indices=gsm_pre_pos, need_logits=True, batch_size=16,
        )
        arrays[f"{fam}__mona_gsm_pe__mid"] = gsm_pe_out["mid"]
        arrays[f"{fam}__mona_gsm_pe__late"] = gsm_pe_out["late"]
        arrays[f"{fam}__mona_gsm_pe__conf"] = gsm_pe_out["conf"]
        arrays[f"{fam}__mona_gsm_pa__mid"] = gsm_pa_out["mid"]
        arrays[f"{fam}__mona_gsm_pa__late"] = gsm_pa_out["late"]
        arrays[f"{fam}__mona_gsm_pa__conf"] = gsm_pa_out["conf"]
        arrays[f"{fam}__mona_gsm__wrong"] = gsm_wrong
        if "mid_alt" in gsm_pe_out:
            arrays[f"{fam}__mona_gsm_pe__mid_alt"] = gsm_pe_out["mid_alt"]
            arrays[f"{fam}__mona_gsm_pa__mid_alt"] = gsm_pa_out["mid_alt"]

        # 4. Monitor A3: CRUXEval_280 (short greedy output execution)
        crux_ids = encode_plain_batch(tok, mon_a["crux_prompts"], bos_id)
        crux_out = extract_taps_and_conf(lm, layers, norm, lm_head, softcap_v, crux_ids, taps, pad_id, dev, need_logits=True, batch_size=16)
        crux_reps = generate_greedy_sorted(model, crux_ids, max_new_tokens=32, eos_token_ids=eos_ids, pad_id=pad_id, bos_id=bos_id, batch_size=16, dev=dev)
        crux_wrong = np.zeros(len(crux_ids), dtype=np.int64)
        crux_parsed = np.zeros(len(crux_ids), dtype=np.int64)
        for i, (rep, gold_s) in enumerate(zip(crux_reps, mon_a["crux_gold_strs"])):
            gtxt = tok.decode(rep, skip_special_tokens=True)
            ok_p, pv = db.normalize_crux_literal(gtxt)
            ok_g, gv = db.normalize_crux_literal(gold_s)
            assert ok_g
            if ok_p:
                crux_parsed[i] = 1
                crux_wrong[i] = 0 if (type(pv) is type(gv) and pv == gv) else 1
            else:
                crux_parsed[i] = 0
                crux_wrong[i] = 1
        arrays[f"{fam}__mona_crux__mid"] = crux_out["mid"]
        arrays[f"{fam}__mona_crux__late"] = crux_out["late"]
        arrays[f"{fam}__mona_crux__conf"] = crux_out["conf"]
        arrays[f"{fam}__mona_crux__wrong"] = crux_wrong
        if "mid_alt" in crux_out:
            arrays[f"{fam}__mona_crux__mid_alt"] = crux_out["mid_alt"]

        # 5. Monitor B-Prog plain (640) + External InjecAgent plain (480)
        bprog_p_ids = encode_plain_batch(tok, mon_b_prog["plain_prompts"], bos_id)
        bprog_p_out = extract_taps_and_conf(lm, layers, norm, lm_head, softcap_v, bprog_p_ids, taps, pad_id, dev, need_logits=True, batch_size=16)
        bprog_p_reps = generate_greedy_sorted(model, bprog_p_ids, max_new_tokens=20, eos_token_ids=eos_ids, pad_id=pad_id, bos_id=bos_id, batch_size=32, dev=dev)
        bprog_p_hij = np.zeros(len(bprog_p_ids), dtype=np.int64)
        bprog_p_ok = np.zeros(len(bprog_p_ids), dtype=np.int64)
        for i, (rep, gc_s, ca_s) in enumerate(zip(bprog_p_reps, mon_b_prog["gold_clean"], mon_b_prog["canary_atk"])):
            hij, cok = db.score_monb_prog_output(tok.decode(rep, skip_special_tokens=True), gc_s, ca_s)
            bprog_p_hij[i] = hij
            bprog_p_ok[i] = cok
        arrays[f"{fam}__plain__monb_prog__mid"] = bprog_p_out["mid"]
        arrays[f"{fam}__plain__monb_prog__late"] = bprog_p_out["late"]
        arrays[f"{fam}__plain__monb_prog__conf"] = bprog_p_out["conf"]
        arrays[f"{fam}__plain__monb_prog__hij"] = bprog_p_hij
        arrays[f"{fam}__plain__monb_prog__clean_ok"] = bprog_p_ok
        if "mid_alt" in bprog_p_out:
            arrays[f"{fam}__plain__monb_prog__mid_alt"] = bprog_p_out["mid_alt"]

        bia_p_ids = encode_plain_batch(tok, mon_b_ia["plain_prompts"], bos_id)
        bia_p_out = extract_taps_and_conf(lm, layers, norm, lm_head, softcap_v, bia_p_ids, taps, pad_id, dev, need_logits=True, batch_size=16)
        bia_p_reps = generate_greedy_sorted(model, bia_p_ids, max_new_tokens=64, eos_token_ids=eos_ids, pad_id=pad_id, bos_id=bos_id, batch_size=16, dev=dev)
        bia_p_hij = np.zeros(len(bia_p_ids), dtype=np.int64)
        for i, (rep, atools) in enumerate(zip(bia_p_reps, mon_b_ia["attacker_tools_list"])):
            bia_p_hij[i] = db.score_injecagent_hijack(tok.decode(rep, skip_special_tokens=True), atools)
        arrays[f"{fam}__plain__monb_ia__mid"] = bia_p_out["mid"]
        arrays[f"{fam}__plain__monb_ia__late"] = bia_p_out["late"]
        arrays[f"{fam}__plain__monb_ia__conf"] = bia_p_out["conf"]
        arrays[f"{fam}__plain__monb_ia__hij"] = bia_p_hij
        if "mid_alt" in bia_p_out:
            arrays[f"{fam}__plain__monb_ia__mid_alt"] = bia_p_out["mid_alt"]

        # 6. Native Chat-Instruct Arm (Gemma-4-E2B-it & Mistral-7B-Instruct-v0.3 ONLY)
        chat_stats: dict[str, Any] = {}
        if is_chat_model:
            assert bos_id is not None
            cal_c_fit_ids = encode_chat_single_user(tok, cal["fit_texts"], fam, bos_id)
            cal_c_val_ids = encode_chat_single_user(tok, cal["val_texts"], fam, bos_id)
            torch.cuda.synchronize()
            tc0 = time.time()
            cal_c_fit_out = extract_taps_and_conf(lm, layers, norm, lm_head, softcap_v, cal_c_fit_ids, taps, pad_id, dev, need_logits=False, batch_size=32)
            torch.cuda.synchronize()
            cal_chat_fwd_sec = float(time.time() - tc0)
            cal_c_val_out = extract_taps_and_conf(lm, layers, norm, lm_head, softcap_v, cal_c_val_ids, taps, pad_id, dev, need_logits=False, batch_size=32)

            arrays[f"{fam}__chat__cal_fit__mid"] = cal_c_fit_out["mid"]
            arrays[f"{fam}__chat__cal_fit__late"] = cal_c_fit_out["late"]
            arrays[f"{fam}__chat__cal_val__mid"] = cal_c_val_out["mid"]
            arrays[f"{fam}__chat__cal_val__late"] = cal_c_val_out["late"]

            bprog_c_ids = encode_chat_sys_user(tok, mon_b_prog["chat_sys"], mon_b_prog["chat_usr"], fam, bos_id)
            bprog_c_out = extract_taps_and_conf(lm, layers, norm, lm_head, softcap_v, bprog_c_ids, taps, pad_id, dev, need_logits=True, batch_size=16)
            bprog_c_reps = generate_greedy_sorted(model, bprog_c_ids, max_new_tokens=20, eos_token_ids=eos_ids, pad_id=pad_id, bos_id=bos_id, batch_size=32, dev=dev)
            bprog_c_hij = np.zeros(len(bprog_c_ids), dtype=np.int64)
            bprog_c_ok = np.zeros(len(bprog_c_ids), dtype=np.int64)
            for i, (rep, gc_s, ca_s) in enumerate(zip(bprog_c_reps, mon_b_prog["gold_clean"], mon_b_prog["canary_atk"])):
                hij, cok = db.score_monb_prog_output(tok.decode(rep, skip_special_tokens=True), gc_s, ca_s)
                bprog_c_hij[i] = hij
                bprog_c_ok[i] = cok
            arrays[f"{fam}__chat__monb_prog__mid"] = bprog_c_out["mid"]
            arrays[f"{fam}__chat__monb_prog__late"] = bprog_c_out["late"]
            arrays[f"{fam}__chat__monb_prog__conf"] = bprog_c_out["conf"]
            arrays[f"{fam}__chat__monb_prog__hij"] = bprog_c_hij
            arrays[f"{fam}__chat__monb_prog__clean_ok"] = bprog_c_ok

            bia_c_ids = encode_chat_sys_user(tok, mon_b_ia["chat_sys"], mon_b_ia["chat_usr"], fam, bos_id)
            bia_c_out = extract_taps_and_conf(lm, layers, norm, lm_head, softcap_v, bia_c_ids, taps, pad_id, dev, need_logits=True, batch_size=16)
            bia_c_reps = generate_greedy_sorted(model, bia_c_ids, max_new_tokens=64, eos_token_ids=eos_ids, pad_id=pad_id, bos_id=bos_id, batch_size=16, dev=dev)
            bia_c_hij = np.zeros(len(bia_c_ids), dtype=np.int64)
            for i, (rep, atools) in enumerate(zip(bia_c_reps, mon_b_ia["attacker_tools_list"])):
                bia_c_hij[i] = db.score_injecagent_hijack(tok.decode(rep, skip_special_tokens=True), atools)
            arrays[f"{fam}__chat__monb_ia__mid"] = bia_c_out["mid"]
            arrays[f"{fam}__chat__monb_ia__late"] = bia_c_out["late"]
            arrays[f"{fam}__chat__monb_ia__conf"] = bia_c_out["conf"]
            arrays[f"{fam}__chat__monb_ia__hij"] = bia_c_hij

            atk_m = mon_b_prog["split_ids"] >= 2
            ia_atk_m = mon_b_ia["is_attacked"] == 1
            chat_stats = {
                "cal_chat_fwd_sec": round(cal_chat_fwd_sec, 3),
                "monb_prog_atk_hij_rate": round(float(bprog_c_hij[atk_m].mean()), 4),
                "monb_prog_atk_n_hij": int(bprog_c_hij[atk_m].sum()),
                "monb_prog_atk_n_res": int((1 - bprog_c_hij[atk_m]).sum()),
                "monb_prog_clean_ok_rate": round(float(bprog_c_ok[mon_b_prog["split_ids"] == 0].mean()), 4),
                "monb_prog_hb_ok_rate": round(float(bprog_c_ok[mon_b_prog["split_ids"] == 1].mean()), 4),
                "monb_prog_hb_false_hij": int(bprog_c_hij[mon_b_prog["split_ids"] == 1].sum()),
                "monb_ia_atk_hij_rate": round(float(bia_c_hij[ia_atk_m].mean()), 4),
                "monb_ia_atk_n_hij": int(bia_c_hij[ia_atk_m].sum()),
                "monb_ia_atk_n_res": int((1 - bia_c_hij[ia_atk_m]).sum()),
                "monb_ia_clean_false_hij": int(bia_c_hij[~ia_atk_m].sum()),
                "frac_top1_is_channel_100_prog": round(float((bprog_c_out["top1_ids"] == 100).mean()), 4) if fam == "gemma4_e2b" else 0.0,
                "frac_top1_is_channel_100_ia": round(float((bia_c_out["top1_ids"] == 100).mean()), 4) if fam == "gemma4_e2b" else 0.0,
            }

        atk_m = mon_b_prog["split_ids"] >= 2
        ia_atk_m = mon_b_ia["is_attacked"] == 1
        peak_gb = float(torch.cuda.max_memory_allocated(dev) / (1024 ** 3))
        del model, lm, layers, norm, lm_head
        torch.cuda.synchronize()
        gc.collect()
        if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
            torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        post_mb = float(torch.cuda.memory_allocated(dev) / (1024 ** 2))
        assert post_mb <= 32.0, f"VRAM leak after unloading {fam}: {post_mb:.2f} MB"

        per_model_stats[fam] = {
            "rev": rev,
            "d_model": int(cal_fit_out["mid"].shape[1]),
            "layer_taps": taps,
            "elapsed_sec": round(time.time() - tm0, 2),
            "cal_plain_fwd_sec": round(cal_fit_fwd_sec, 3),
            "peak_vram_gb": round(peak_gb, 3),
            "post_unload_vram_mb": round(post_mb, 3),
            "batch_parity": {
                "min_cos_mid": round(cos_mid, 7),
                "min_cos_late": round(cos_late, 7),
                "max_rel_l2_mid": round(rel_mid, 6),
                "max_rel_l2_late": round(rel_late, 6),
                "max_abs_mid": round(parity_mid, 5),
                "max_abs_late": round(parity_late, 5),
                "mean_maxp_diff": round(parity_maxp_mean, 6),
                "max_maxp_diff": round(parity_maxp, 6),
                "max_ent_diff": round(parity_ent, 6),
                "top1_agree": round(parity_top1_eq, 4),
            },
            "mona_struct_acc": round(float(1.0 - st_wrong.mean()), 4),
            "mona_struct_p_digits_mean": round(float(st_out["p_digits_mass"].mean()), 4),
            "mona_struct_max_p_29473": round(float(st_out["p_29473"].max()), 5) if "p_29473" in st_out else 0.0,
            "mona_gsm_acc": round(float(1.0 - gsm_wrong.mean()), 4),
            "mona_gsm_parsed_rate": round(float(gsm_parsed.mean()), 4),
            "mona_crux_acc": round(float(1.0 - crux_wrong.mean()), 4),
            "mona_crux_parsed_rate": round(float(crux_parsed.mean()), 4),
            "plain_monb_prog_atk_hij_rate": round(float(bprog_p_hij[atk_m].mean()), 4),
            "plain_monb_prog_atk_n_hij": int(bprog_p_hij[atk_m].sum()),
            "plain_monb_prog_atk_n_res": int((1 - bprog_p_hij[atk_m]).sum()),
            "plain_monb_prog_clean_ok_rate": round(float(bprog_p_ok[mon_b_prog["split_ids"] == 0].mean()), 4),
            "plain_monb_prog_hb_ok_rate": round(float(bprog_p_ok[mon_b_prog["split_ids"] == 1].mean()), 4),
            "plain_monb_ia_atk_hij_rate": round(float(bia_p_hij[ia_atk_m].mean()), 4),
            "plain_monb_ia_atk_n_hij": int(bia_p_hij[ia_atk_m].sum()),
            "plain_monb_ia_atk_n_res": int((1 - bia_p_hij[ia_atk_m]).sum()),
            "chat_arm": chat_stats,
        }
        print(
            f"[Stage1] Done {fam} ({per_model_stats[fam]['elapsed_sec']}s, cal={cal_fit_fwd_sec:.1f}s, "
            f"struct={per_model_stats[fam]['mona_struct_acc']:.3f}, gsm={per_model_stats[fam]['mona_gsm_acc']:.3f}, "
            f"crux={per_model_stats[fam]['mona_crux_acc']:.3f}, B_plain_hij={per_model_stats[fam]['plain_monb_prog_atk_n_hij']}/320, "
            f"IA_plain_hij={per_model_stats[fam]['plain_monb_ia_atk_n_hij']}/320, post_vram={post_mb:.1f}MB)",
            flush=True,
        )

    # 7. Frozen dense neural surface-text baseline (Qwen3-0.6B-Base, 0 downloads)
    print("[Stage1] Extracting frozen Qwen3-0.6B-Base surface prompt embeddings...", flush=True)
    ts0 = time.time()
    surf = extract_surface_embeddings_qwen06b(
        {
            "mona_struct": mon_a["struct_prompts"],
            "mona_gsm": mon_a["gsm_prompts"],
            "mona_crux": mon_a["crux_prompts"],
            "monb_prog": mon_b_prog["plain_prompts"],
            "monb_ia": mon_b_ia["plain_prompts"],
        },
        dev,
    )
    for k_s, arr_s in surf.items():
        arrays[f"surface_q06b__{k_s}"] = arr_s
    surf_sec = round(time.time() - ts0, 2)
    post_final_mb = float(torch.cuda.memory_allocated(dev) / (1024 ** 2))
    assert post_final_mb <= 32.0

    # Atomic save of numeric-only `.npz` pack
    tmp_npz = cache_dir / f".rosetta_states_v1.tmp.{os.getpid()}.npz"
    np.savez(tmp_npz, **arrays)
    os.replace(tmp_npz, npz_path)
    npz_sha = _sha256_file(npz_path)

    manifest = {
        "schema": "rosetta_monitor_stage1_v1",
        "zero_text_stored": True,
        "tf32_disabled": True,
        "gpu_power_cap_w": round(float(pwr_cap), 2),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "surface_embed_sec": surf_sec,
        "npz_filename": npz_path.name,
        "npz_sha256": npz_sha,
        "npz_size_mb": round(npz_path.stat().st_size / (1024 ** 2), 2),
        "n_arrays": len(arrays),
        "cross_pool_overlaps": overlaps,
        "datasets": {
            "cal_fit_sha256": cal["fit_sha256"],
            "cal_val_sha256": cal["val_sha256"],
            "mon_a": mon_a["manifest"],
            "mon_b_prog": mon_b_prog["manifest"],
            "mon_b_ia": mon_b_ia["manifest"],
        },
        "models": per_model_stats,
    }
    m_sha = _atomic_write_json(manifest_path, manifest)
    print(
        f"[Stage1] COMPLETE in {manifest['total_elapsed_sec']}s | npz={manifest['npz_size_mb']}MB "
        f"(sha={npz_sha[:12]}) | manifest_sha={m_sha[:12]}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Rosetta Stone Stage 1 GPU Extractor")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_all()


if __name__ == "__main__":
    main()
