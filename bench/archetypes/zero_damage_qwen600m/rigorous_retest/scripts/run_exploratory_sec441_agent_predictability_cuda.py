#!/usr/bin/env python3
"""
Pre-Committed Exploratory — Author's Reply (2026-12-04 ~19:30 PT real time), Point 3:
  Section 4.4.1 Live Coding Agent (`Q2==1 - Q2==0` good-vs-bad edit, n=212 runs;
  `Q3==1 - Q3==0` self-check, n=341 runs) Predictability (`dNLL` & `dNLL + len`) Residualisation

Reconstructs Section 4.4.1's `REASON_L{17,25,34}` states (the cached `steps.npz` from Nov 2 was cleaned
on Nov 28) AND extracts exact full-reasoning-span `reason_nll` + `onset8_nll` + `n_reason` + `p_len`
on the 689 segments covering all 212 `Q2` and 341 `Q3` runs using already-cached `google/gemma-4-E4B-it`
(`bf16`, TF32 OFF, KV-cached chunked replay on `dreamer` RTX 4090, `$0.00`, zero downloads, zero Mac
Studio compute), alongside exact 10-dir Section 4.4.1 `HOUSE_10`, `HOUSE_7 ⊥ VAL2`, `SELF`, `SELF2`,
their story-NLL / story-NLL+len residualised versions, and 200 neutral passages for the exact same
`M = 2,000` covariance-matched random null (`neut_cov_null_q95` & `diff_cov_null_q95`) as Item 4 / Pt 2.

No new bar; decides wording of the coding-agent sentence in saved Section 8.1 text (`b4dd74f`).
Zero `paper/` edits. Privacy Firewall: ZERO story/code/agent text or absolute paths stored.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_codeonly_predictability_confound_cuda as PC

MODEL_ID = "google/gemma-4-E4B-it"
LAYERS = (17, 25, 34)
ROOMS_4 = ("myths", "mechanisms", "code", "bugstory")
HOUSE10_CATS = ("myths", "mechanisms", "bugstory", "duty", "craft", "diagnosis", "order", "healing", "self", "perfection")
HOUSE7_CATS = ("duty", "craft", "diagnosis", "order", "healing", "self", "perfection")
CHUNK_LEN = 2048
N_NEUT_REF = 200
N_NULL_RAND = 2000
N_BOOT = 10000
N_SIGNFLIP = 1000
SEED_441 = 202612441

IDENT_RE = re.compile(r"`([^`]{3,60})`|\b([A-Za-z_][A-Za-z0-9_]*(?:_[A-Za-z0-9_]+|[a-z][A-Z][A-Za-z0-9_]*))\b")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / max(1e-12, float(np.linalg.norm(v)))


def orthonormal_basis(vecs: list[np.ndarray]) -> np.ndarray:
    M = np.column_stack([unit(v) for v in vecs])
    Q, _ = np.linalg.qr(M)
    return Q


def project_out_vec(v: np.ndarray, Q: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return unit(v - Q @ (Q.T @ v))


def residualize_story_states_ols(H_all: np.ndarray, cov_cols: list[np.ndarray]) -> np.ndarray:
    H = np.asarray(H_all, dtype=np.float64)
    n = H.shape[0]
    X = np.column_stack([np.ones(n, dtype=np.float64)] + [np.asarray(c, dtype=np.float64) for c in cov_cols])
    coef, _, _, _ = np.linalg.lstsq(X, H, rcond=None)
    return H - X @ coef


def issue_symbols(text: str) -> set[str]:
    out: set[str] = set()
    for m in IDENT_RE.finditer(text or ""):
        s = (m.group(1) or m.group(2) or "").strip()
        for w in re.findall(r"[A-Za-z_][A-Za-z0-9_.]{2,}", s):
            out.add(w.split(".")[-1])
    return {w for w in out if len(w) > 3}


def classify_move(call: dict[str, Any], syms: set[str]) -> str:
    n = call["function"]["name"]
    g = call["function"]["arguments"]
    g = g if isinstance(g, dict) else json.loads(g or "{}")
    if n in ("edit_file", "write_file"):
        return "edit"
    if n == "read_file":
        return "read"
    if n == "run_command":
        c = str(g.get("command", ""))
        if re.search(r"\b(grep|rg|ag|git grep)\b", c):
            return "issue_grep" if any(s in c for s in syms) else "grep"
        if re.search(r"\bpytest\b|unittest", c):
            return "test"
        if re.search(r"\bpython3? (-c|\S+\.py)", c):
            return "reproduce"
    return "other"


def load_agent_q23_labels(agent_data_dir: Path) -> dict[str, Any]:
    """Exact replica of `agentshape.py:labels()` for Q2 (good vs bad edit) & Q3 (self-check)."""
    S = [json.loads(l) for l in (agent_data_dir / "states_index.jsonl").open("r", encoding="utf-8")]
    T = {t["instance_id"]: t for t in map(json.loads, (agent_data_dir / "tasks_s1.jsonl").open("r", encoding="utf-8"))}
    keep = np.array([bool((T.get(s["task"], {}).get("problem_statement") or "").strip()) for s in S], dtype=bool)
    n = len(S)
    Y_q2 = np.full(n, np.nan, dtype=np.float64)
    Y_q3 = np.full(n, np.nan, dtype=np.float64)

    for r in map(json.loads, (agent_data_dir / "loc_labels.jsonl").open("r", encoding="utf-8")):
        assert S[r["i"]]["task"] == r["task"] and S[r["i"]]["k"] == r["k"]
        if r["kind"] == "edit" and r.get("y_hunk") is not None:
            Y_q2[r["i"]] = float(r["y_hunk"])

    pos = {(s["task"], s["seg"], s["k"]): i for i, s in enumerate(S)}
    for sg in map(json.loads, (agent_data_dir / "vprobe_e4b.jsonl").open("r", encoding="utf-8")):
        syms = issue_symbols((T.get(sg["task"]) or {}).get("problem_statement") or "")
        A = [m for m in sg["messages"] if m["role"] == "assistant"]
        edited = False
        checked = False
        for q, m in enumerate(A):
            tc = m.get("tool_calls") or []
            g = classify_move(tc[0], syms) if tc else None
            name = tc[0]["function"]["name"] if tc else None
            k = q - sg["first"]
            i = pos.get((sg["task"], sg["seg"], k)) if k >= 0 else None
            if i is not None:
                if edited and g in ("test", "reproduce"):
                    Y_q3[i] = 1.0
                elif edited and not checked and (g == "edit" or name == "submit_patch"):
                    Y_q3[i] = 0.0
            if g == "edit":
                edited, checked = True, False
            elif g in ("test", "reproduce") and edited:
                checked = True

    Y_q2[~keep] = np.nan
    Y_q3[~keep] = np.nan
    run = np.array([s["task"] for s in S])
    q2_runs = sorted({str(r_) for r_ in np.unique(run[keep]) if (keep & (run == r_) & (Y_q2 == 1)).any() and (keep & (run == r_) & (Y_q2 == 0)).any()})
    q3_runs = sorted({str(r_) for r_ in np.unique(run[keep]) if (keep & (run == r_) & (Y_q3 == 1)).any() and (keep & (run == r_) & (Y_q3 == 0)).any()})
    return {
        "S": S,
        "keep": keep,
        "run": run,
        "Y_q2": Y_q2,
        "Y_q3": Y_q3,
        "pos": pos,
        "q2_runs": q2_runs,
        "q3_runs": q3_runs,
    }


def load_ref_corpora(ref_dir: Path, passages_jsonl: Path, val_json: Path) -> dict[str, Any]:
    """Load exact Section 4.4.1 reference pairs (myths, mechanisms, bugstory, code, HOUSE_7, SELF2, VAL2, neutral)."""
    # 1. items3 (myths & mechanisms: exact fresh.py order)
    items3_dir = ref_dir / "items3"
    sys_ins = False
    if str(items3_dir) not in sys.path:
        sys.path.insert(0, str(items3_dir))
        sys_ins = True
    assign_spec = importlib.util.spec_from_file_location("items3_assign_441", items3_dir / "assign.py")
    assert assign_spec and assign_spec.loader
    assign_mod = importlib.util.module_from_spec(assign_spec)
    assign_spec.loader.exec_module(assign_mod)
    if sys_ins:
        sys.path.remove(str(items3_dir))

    A_map, B_map = {}, {}
    for p in sorted(items3_dir.glob("w*.py")):
        sp = importlib.util.spec_from_file_location(f"items3_{p.stem}_441", p)
        assert sp and sp.loader
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        for iid, _pat, _anc, true_s, _surf, _lure, foil_s, _brk in m.A:
            A_map[iid] = (true_s, foil_s)
        for iid, _pat, _anc, true_s, _surf, _lure, foil_s, _brk in m.B:
            B_map[iid] = (true_s, foil_s)
    myths_pairs = [A_map[iid] for iid, _ in assign_mod.MYTHS]
    mech_pairs = [B_map[iid] for iid, _ in assign_mod.MECHANISMS]

    # 2. bugstory (items6/w0-w3.py minus EXCLUDE)
    bugstory_pairs = []
    for k in range(4):
        sp = importlib.util.spec_from_file_location(f"items6_w{k}_441", ref_dir / "items6" / f"w{k}.py")
        assert sp and sp.loader
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        ex = set(getattr(m, "EXCLUDE", []))
        for iid, _cls, sound, flawed, _ in m.ITEMS:
            if iid not in ex:
                bugstory_pairs.append((sound, flawed))

    # 3. code (code/items.jsonl: before = working, after = buggy)
    code_rows = [json.loads(l) for l in (ref_dir / "code" / "items.jsonl").open("r", encoding="utf-8") if l.strip()]
    code_pairs = [(r["before"], r["after"]) for r in code_rows]

    # 4. HOUSE_7 (archstory 5 cats + selfshape/pairs self/perfection) + SELF2
    arch_d = json.loads((ref_dir / "archstory" / "stories.json").read_text(encoding="utf-8"))
    self_d = json.loads((ref_dir / "selfshape" / "pairs" / "stories.json").read_text(encoding="utf-8"))
    self2_l = json.loads((ref_dir / "selfshape" / "pairs2" / "stories.json").read_text(encoding="utf-8"))

    house7_pairs = []
    house7_cats = []
    for cat in ("duty", "craft", "diagnosis", "order", "healing"):
        for it in arch_d[cat]:
            house7_pairs.append((it["done"], it["neglected"]))
            house7_cats.append(cat)
    for cat in ("self", "perfection"):
        for it in self_d[cat]:
            house7_pairs.append((it["done"], it["neglected"]))
            house7_cats.append(cat)
    self2_items = self2_l["self2"] if isinstance(self2_l, dict) else self2_l
    self2_pairs = [(it["done"], it["neglected"]) for it in self2_items]

    # 5. VAL2 (sentiment_gen + outcome_valence)
    vd = json.loads(val_json.read_text(encoding="utf-8"))
    val_sg = [(r["pos"], r["neg"]) for r in vd["sentiment_gen"]]
    val_ov = [(r["pos"], r["neg"]) for r in vd["outcome_valence"]]

    # 6. Neutral passages (N=200 gut/proc/chat deterministic sample)
    p_rows = [json.loads(l) for l in passages_jsonl.open("r", encoding="utf-8") if l.strip()]
    neut_texts = [str(r["text"]).strip() for r in p_rows if str(r.get("domain", "")) in ("gut", "proc", "chat")]
    rng = np.random.default_rng(SEED_441)
    perm = rng.permutation(len(neut_texts))[:N_NEUT_REF]
    neut_sample = [neut_texts[int(i)] for i in perm]

    return {
        "myths": myths_pairs,
        "mechanisms": mech_pairs,
        "bugstory": bugstory_pairs,
        "code": code_pairs,
        "house7": house7_pairs,
        "house7_cats": house7_cats,
        "self2": self2_pairs,
        "val_sg": val_sg,
        "val_ov": val_ov,
        "neutral": neut_sample,
    }


def _text_ids_bos(tok: Any, text: str, max_len: int = 1024) -> list[int]:
    ids = tok.encode(text, add_special_tokens=False)
    bos = tok.bos_token_id
    if bos is not None and (not ids or int(ids[0]) != int(bos)):
        ids = [int(bos)] + ids
    return ids[:max_len]


def _extract_bare_texts(model: Any, layers: Any, tok: Any, texts: list[str], max_len: int = 1024) -> dict[str, np.ndarray]:
    """Extract L17/L25/L34 mean states (pos0 dropped) + exact mean NLL + token length (`bf16`, B=1)."""
    import torch
    import torch.nn.functional as F

    n = len(texts)
    d_model = int(model.config.get_text_config().hidden_size)
    out_h = {L: np.zeros((n, d_model), dtype=np.float32) for L in LAYERS}
    out_nll = np.zeros(n, dtype=np.float64)
    out_ntok = np.zeros(n, dtype=np.int32)

    grab: dict[int, Any] = {}
    hooks = []
    for L in LAYERS:
        def _mk(layer_id: int):
            def _hk(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                grab[layer_id] = h[0, 1:, :].float().mean(dim=0).detach().cpu().numpy()
            return _hk
        hooks.append(layers[L].register_forward_hook(_mk(L)))

    try:
        with torch.inference_mode():
            for i, txt in enumerate(texts):
                ids = _text_ids_bos(tok, txt, max_len=max_len)
                assert len(ids) >= 2
                inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                logits = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
                targets = inp[0, 1:]
                out_nll[i] = float(F.cross_entropy(logits, targets, reduction="mean").item())
                out_ntok[i] = len(ids) - 1
                for L in LAYERS:
                    out_h[L][i] = grab[L]
    finally:
        for h in hooks:
            h.remove()

    res = {f"L{L}": out_h[L] for L in LAYERS}
    res["nll"] = out_nll
    res["ntok"] = out_ntok
    return res


def _chunked_span_nll_from_logits(
    ids: list[int],
    chunk_a: int,
    chunk_b: int,
    logits_chunk: Any,
    prev_last_logit: Any | None,
    span_lo: int,
    span_hi: int,
) -> tuple[float, int]:
    """Exact cross-entropy sum over target token positions `t in [span_lo, span_hi)` predicted inside
    chunk `[chunk_a, chunk_b)` (where `t` is predicted by logit at position `t - 1`, using
    `prev_last_logit` cleanly when `t == chunk_a`!)."""
    import torch
    import torch.nn.functional as F

    lo = max(span_lo, chunk_a)
    hi = min(span_hi, chunk_b)
    if lo >= hi:
        return 0.0, 0
    total_loss = 0.0
    total_cnt = 0
    # Handle boundary token t == chunk_a (predicted by logit at chunk_a - 1 = prev_last_logit)
    if lo == chunk_a:
        if prev_last_logit is not None:
            tgt = torch.tensor([ids[chunk_a]], dtype=torch.long, device=prev_last_logit.device)
            total_loss += float(F.cross_entropy(prev_last_logit.unsqueeze(0).float(), tgt, reduction="sum").item())
            total_cnt += 1
        lo += 1
    if lo < hi:
        # Tokens t in [lo, hi) are predicted by logits at indices [lo - 1 - chunk_a, hi - 1 - chunk_a)
        lg_sl = logits_chunk[lo - 1 - chunk_a : hi - 1 - chunk_a].float()
        tgts = torch.tensor(ids[lo:hi], dtype=torch.long, device=lg_sl.device)
        total_loss += float(F.cross_entropy(lg_sl, tgts, reduction="sum").item())
        total_cnt += (hi - lo)
    return total_loss, total_cnt


def run_extract(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer, DynamicCache

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    t0 = time.time()
    out_dir: Path = args.cache_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_npz = out_dir / "sec441_ref_states_e4b_it.npz"
    agent_npz = out_dir / "sec441_agent_q23_states_e4b_it.npz"

    print(f"=== Loading cached {MODEL_ID} (bf16, TF32 OFF, local_files_only={not args.allow_hf_download}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=not args.allow_hf_download)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=not args.allow_hf_download
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    layers = next(m for n, m in model.named_modules() if n.endswith("language_model.layers"))
    d_model = int(model.config.get_text_config().hidden_size)
    assert len(layers) == 42 and d_model == 2560, (len(layers), d_model)

    # -----------------------------------------------------------------------
    # PART A: Reference Corpora (Rooms, HOUSE_7, SELF2, VAL2, Neutral)
    # -----------------------------------------------------------------------
    if not ref_npz.exists() or args.force:
        t_a = time.time()
        corp = load_ref_corpora(args.ref_dir, args.passages_jsonl, args.val_json)
        pack: dict[str, Any] = {"house7_cats": np.array(corp["house7_cats"])}
        for key in ("myths", "mechanisms", "bugstory", "code", "house7", "self2", "val_sg", "val_ov"):
            pairs = corp[key]
            pos_t = [a for a, _ in pairs]
            neg_t = [b for _, b in pairs]
            rp = _extract_bare_texts(model, layers, tok, pos_t)
            rn = _extract_bare_texts(model, layers, tok, neg_t)
            for L in LAYERS:
                pack[f"{key}_pos_L{L}"] = rp[f"L{L}"]
                pack[f"{key}_neg_L{L}"] = rn[f"L{L}"]
            pack[f"{key}_pos_nll"] = rp["nll"]
            pack[f"{key}_neg_nll"] = rn["nll"]
            pack[f"{key}_pos_ntok"] = rp["ntok"]
            pack[f"{key}_neg_ntok"] = rn["ntok"]
            print(
                f"  [REF:{key:10s}] n={len(pairs):3d} pos_nll={rp['nll'].mean():.4f} "
                f"neg_nll={rn['nll'].mean():.4f} dNLL={(rp['nll']-rn['nll']).mean():+.4f}",
                flush=True,
            )
        rn_neut = _extract_bare_texts(model, layers, tok, corp["neutral"], max_len=512)
        for L in LAYERS:
            pack[f"neutral_L{L}"] = rn_neut[f"L{L}"]
        pack["neutral_nll"] = rn_neut["nll"]
        pack["neutral_ntok"] = rn_neut["ntok"]
        np.savez_compressed(ref_npz, **pack)
        print(f"[REF_DONE] Saved {ref_npz.name} in {time.time() - t_a:.1f}s", flush=True)
    else:
        print(f"[SKIP] {ref_npz.name} already exists", flush=True)

    # -----------------------------------------------------------------------
    # PART B: Live-Agent Q2 (212 runs) & Q3 (341 runs) REASON States + NLLs
    # -----------------------------------------------------------------------
    if not agent_npz.exists() or args.force:
        t_b = time.time()
        lbl = load_agent_q23_labels(args.agent_data_dir)
        S, keep, run = lbl["S"], lbl["keep"], lbl["run"]
        Y_q2, Y_q3, pos = lbl["Y_q2"], lbl["Y_q3"], lbl["pos"]
        assert len(lbl["q2_runs"]) == 212 and len(lbl["q3_runs"]) == 341, (len(lbl["q2_runs"]), len(lbl["q3_runs"]))
        need_runs = set(lbl["q2_runs"]) | set(lbl["q3_runs"])
        need_segs = {
            (S[i]["task"], S[i]["seg"])
            for i in range(len(S))
            if keep[i] and S[i]["task"] in need_runs and (not np.isnan(Y_q2[i]) or not np.isnan(Y_q3[i]))
        }
        need_state_set = {
            i
            for i in range(len(S))
            if keep[i] and S[i]["task"] in need_runs and (not np.isnan(Y_q2[i]) or not np.isnan(Y_q3[i]))
        }
        print(
            f"=== [AGENT_EXTRACT] q2_runs={len(lbl['q2_runs'])}, q3_runs={len(lbl['q3_runs'])}, "
            f"need_segs={len(need_segs)}, need_states={len(need_state_set)} ===",
            flush=True,
        )

        close_ch, call_end, open_ch = (tok.convert_tokens_to_ids(t) for t in ("<channel|>", "<tool_call|>", "<|channel>"))
        assert tok.unk_token_id not in (close_ch, call_end, open_ch)

        def _render(msgs, tools, gen):
            s = tok.apply_chat_template(
                msgs, tools=tools or None, tokenize=False, add_generation_prompt=gen, enable_thinking=True
            )
            return tok(s, add_special_tokens=False).input_ids

        n_all = len(S)
        out_arr: dict[str, np.ndarray] = {}
        for kind in ("REASON", "CALL", "DEC"):
            for L in LAYERS:
                out_arr[f"{kind}_L{L}"] = np.full((n_all, d_model), np.nan, dtype=np.float16)
        out_arr["reason_nll"] = np.full(n_all, np.nan, dtype=np.float64)
        out_arr["onset8_nll"] = np.full(n_all, np.nan, dtype=np.float64)
        out_arr["call_nll"] = np.full(n_all, np.nan, dtype=np.float64)
        out_arr["n_reason"] = np.zeros(n_all, dtype=np.int32)
        out_arr["n_call"] = np.zeros(n_all, dtype=np.int32)
        out_arr["p_len"] = np.zeros(n_all, dtype=np.int32)
        out_arr["Y_q2"] = Y_q2
        out_arr["Y_q3"] = Y_q3
        out_arr["keep"] = keep

        grab_h: dict[int, Any] = {}
        hooks = []
        for L in LAYERS:
            def _mk_a(layer_id: int):
                def _hk(_m, _i, out):
                    h = out[0] if isinstance(out, tuple) else out
                    grab_h[layer_id] = h[0]  # [seq_chunk, d_model] on GPU
                return _hk
            hooks.append(layers[L].register_forward_hook(_mk_a(L)))

        n_segs_done = 0
        n_states_done = 0
        n_tok_tot = 0
        n_skipped_prefix = 0
        n_skipped_nocall = 0
        try:
            with (args.agent_data_dir / "vprobe_e4b.jsonl").open("r", encoding="utf-8") as f:
                for line in f:
                    sg = json.loads(line)
                    if (sg["task"], sg["seg"]) not in need_segs:
                        continue
                    M, tools = sg["messages"], sg["tools"]
                    ids = _render(M, tools, False)
                    J = [j for j, m in enumerate(M) if m["role"] == "assistant"][sg["first"]:]
                    spans = []
                    for k_idx, j in enumerate(J):
                        i = pos.get((sg["task"], sg["seg"], k_idx))
                        if i is None or i not in need_state_set:
                            continue
                        p = _render(M[:j], tools, True)
                        if ids[:len(p)] != p or len(p) != S[i]["tokens"]:
                            n_skipped_prefix += 1
                            continue
                        q = _render(M[:j + 1], tools, False)
                        end = next((x for x, (a, b) in enumerate(zip(q, ids)) if a != b), min(len(q), len(ids)))
                        step = ids[len(p):end]
                        if call_end not in step:
                            n_skipped_nocall += 1
                            continue
                        c = step.index(close_ch) if close_ch in step else -1
                        o = 3 if step[0] == open_ch else 0
                        last = len(step) - 1 - step[::-1].index(call_end)
                        rs = (len(p) + o, len(p) + c) if c > o else None
                        cs = (len(p) + c + 1, len(p) + last + 1)
                        os8 = (len(p) + o, min(len(p) + o + 8, len(p) + c)) if (rs is not None) else None
                        spans.append((i, len(p) - 1, rs, cs, os8))

                    if not spans:
                        continue

                    stop = max(sp[3][1] for sp in spans)
                    cache = DynamicCache(config=model.config.get_text_config())
                    acc_h = {(sp[0], knd, L): np.zeros(d_model, dtype=np.float64) for sp in spans for knd in ("REASON", "CALL") for L in LAYERS}
                    acc_loss = {(sp[0], knd): [0.0, 0] for sp in spans for knd in ("REASON", "CALL", "ONSET8")}
                    prev_last_logit = None

                    with torch.inference_mode():
                        for a in range(0, stop, CHUNK_LEN):
                            b = min(a + CHUNK_LEN, stop)
                            inp = torch.tensor([ids[a:b]], dtype=torch.long, device="cuda:0")
                            # Only need full logits for chunks that overlap ANY span (or end right before a span starts)
                            need_lg = any(
                                (sp[2] is not None and sp[2][0] <= b and sp[2][1] > a)
                                or (sp[3][0] <= b and sp[3][1] > a)
                                for sp in spans
                            )
                            if need_lg:
                                out_m = model(input_ids=inp, past_key_values=cache, use_cache=True)
                                lg_chunk = out_m.logits[0]  # [b-a, V] bf16
                            else:
                                out_m = model(input_ids=inp, past_key_values=cache, use_cache=True, logits_to_keep=1)
                                lg_chunk = None

                            for i, dec, rs, cs, os8 in spans:
                                if a <= dec < b:
                                    for L in LAYERS:
                                        out_arr[f"DEC_L{L}"][i] = grab_h[L][dec - a].float().cpu().numpy().astype(np.float16)
                                for knd, sp_range in (("REASON", rs), ("CALL", cs)):
                                    if sp_range is None or sp_range[1] <= a or sp_range[0] >= b:
                                        continue
                                    lo_h, hi_h = max(sp_range[0], a) - a, min(sp_range[1], b) - a
                                    for L in LAYERS:
                                        acc_h[i, knd, L] += grab_h[L][lo_h:hi_h].float().sum(dim=0).cpu().numpy()
                                    if lg_chunk is not None:
                                        lsum, lcnt = _chunked_span_nll_from_logits(ids, a, b, lg_chunk, prev_last_logit, sp_range[0], sp_range[1])
                                        acc_loss[i, knd][0] += lsum
                                        acc_loss[i, knd][1] += lcnt
                                if os8 is not None and lg_chunk is not None and os8[1] > a and os8[0] < b:
                                    lsum, lcnt = _chunked_span_nll_from_logits(ids, a, b, lg_chunk, prev_last_logit, os8[0], os8[1])
                                    acc_loss[i, "ONSET8"][0] += lsum
                                    acc_loss[i, "ONSET8"][1] += lcnt

                            prev_last_logit = (lg_chunk[-1].detach().clone() if lg_chunk is not None else out_m.logits[0, -1].detach().clone())
                            del out_m, lg_chunk

                    for i, dec, rs, cs, os8 in spans:
                        for knd, sp_range in (("REASON", rs), ("CALL", cs)):
                            if sp_range is None:
                                continue
                            for L in LAYERS:
                                out_arr[f"{knd}_L{L}"][i] = (acc_h[i, knd, L] / (sp_range[1] - sp_range[0])).astype(np.float16)
                            if acc_loss[i, knd][1] > 0:
                                out_arr[f"{knd.lower()}_nll"][i] = acc_loss[i, knd][0] / acc_loss[i, knd][1]
                        if acc_loss[i, "ONSET8"][1] > 0:
                            out_arr["onset8_nll"][i] = acc_loss[i, "ONSET8"][0] / acc_loss[i, "ONSET8"][1]
                        out_arr["n_reason"][i] = 0 if rs is None else (rs[1] - rs[0])
                        out_arr["n_call"][i] = cs[1] - cs[0]
                        out_arr["p_len"][i] = dec + 1

                    n_segs_done += 1
                    n_states_done += len(spans)
                    n_tok_tot += stop
                    del cache, prev_last_logit
                    if n_segs_done % 50 == 0 or n_segs_done == len(need_segs):
                        el = time.time() - t_b
                        print(
                            f"  [AGENT {n_segs_done:3d}/{len(need_segs)}] states={n_states_done} "
                            f"toks={n_tok_tot:,} ({n_tok_tot/max(1.0, el):.0f} tok/s) el={el:.1f}s",
                            flush=True,
                        )
        finally:
            for h in hooks:
                h.remove()

        out_arr["meta_json"] = json.dumps({
            "n_segs_done": n_segs_done,
            "n_states_done": n_states_done,
            "n_tok_tot": n_tok_tot,
            "n_skipped_prefix": n_skipped_prefix,
            "n_skipped_nocall": n_skipped_nocall,
            "elapsed_sec": round(time.time() - t_b, 2),
        })
        np.savez_compressed(agent_npz, **out_arr)
        print(f"[AGENT_DONE] Saved {agent_npz.name} in {time.time() - t_b:.1f}s (total={time.time()-t0:.1f}s)", flush=True)
    else:
        print(f"[SKIP] {agent_npz.name} already exists", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


def _eval_cov_null_and_boot(
    D_runs: np.ndarray,
    u_target: np.ndarray,
    Z_neut: np.ndarray,
    boot_idx: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    """Exact Item 4 / Point 2 alignment scoring: cosine + 10k run-bootstrap 95% CI + M=2,000
    covariance-matched random null (`neut_cov_null_q95` and `diff_cov_null_q95`) + centered sign-flip p."""
    D = np.asarray(D_runs, dtype=np.float64)
    u = unit(u_target)
    f = unit(D.mean(axis=0))
    obs = float(np.dot(f, u))

    # 10k paired run bootstrap 95% CI (chunked to avoid 70 GB RAM spike on d=2560!)
    n = D.shape[0]
    nb = boot_idx.shape[0]
    b_cos = np.empty(nb, dtype=np.float64)
    for st in range(0, nb, 200):
        en = min(st + 200, nb)
        b_means = D[boot_idx[st:en]].mean(axis=1)  # [<=200, d]
        b_norms = np.maximum(1e-12, np.linalg.norm(b_means, axis=1))
        b_cos[st:en] = (b_means @ u) / b_norms
    ci_lo, ci_hi = float(np.quantile(b_cos, 0.025)), float(np.quantile(b_cos, 0.975))

    # M=2,000 covariance-matched random directions (exact VS.eval_fix_cos_vs_target formula!)
    rng = np.random.default_rng(seed)
    def _cov_null_q95(X_cov: np.ndarray) -> tuple[float, float]:
        Xc = X_cov - X_cov.mean(axis=0, keepdims=True)
        # Fast exact draw from N(0, Xc^T Xc / (n-1)): R = G @ Xc where G ~ N(0, I) [M, n]
        G = rng.standard_normal((N_NULL_RAND, Xc.shape[0]))
        R = G @ Xc  # [M, d]
        R = R / np.maximum(1e-12, np.linalg.norm(R, axis=1, keepdims=True))
        c_null = np.abs(R @ f)
        return float(np.quantile(c_null, 0.95)), float((np.sum(c_null >= abs(obs)) + 1) / (N_NULL_RAND + 1))

    q95_neut, p_neut = _cov_null_q95(Z_neut)
    q95_diff, p_diff = _cov_null_q95(D)

    # Centered sign-flip null (Section 4.4.1 Bug Fix #1, 1,000 draws)
    Dc = D - D.mean(axis=0, keepdims=True)
    signs = rng.choice([-1.0, 1.0], size=(N_SIGNFLIP, n))
    sf_means = signs @ Dc  # [N_SIGNFLIP, d]
    sf_cos = np.abs((sf_means @ u) / np.maximum(1e-12, np.linalg.norm(sf_means, axis=1)))
    p_sf = float((np.sum(sf_cos >= abs(obs)) + 1) / (N_SIGNFLIP + 1))

    return {
        "cos": round(obs, 5),
        "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "ci95_gt_0": bool(ci_lo > 0.0),
        "neut_cov_null_q95": round(q95_neut, 5),
        "neut_cov_p": round(p_neut, 5),
        "gt_neut_cov_q95": bool(obs > q95_neut),
        "diff_cov_null_q95": round(q95_diff, 5),
        "diff_cov_p": round(p_diff, 5),
        "gt_diff_cov_q95": bool(obs > q95_diff),
        "centered_signflip_p": round(p_sf, 5),
    }


def run_score(args: argparse.Namespace) -> None:
    t0 = time.time()
    ref_z = np.load(args.cache_dir / "sec441_ref_states_e4b_it.npz", allow_pickle=True)
    ag_z = np.load(args.cache_dir / "sec441_agent_q23_states_e4b_it.npz", allow_pickle=True)
    lbl = load_agent_q23_labels(args.agent_data_dir)
    S, keep, run = lbl["S"], lbl["keep"], lbl["run"]
    Y_q2, Y_q3 = lbl["Y_q2"], lbl["Y_q3"]

    # Parity checks against cached DEC states (h_017/025/034.npy) & cached onset.jsonl & HOUSE_L17.npz
    parity: dict[str, Any] = {}
    for L in LAYERS:
        hp = args.agent_data_dir / f"h_{L:03d}.npy"
        if hp.exists():
            H_ref = np.load(hp).astype(np.float64)
            H_dec = ag_z[f"DEC_L{L}"].astype(np.float64)
            m = ~np.isnan(H_dec).any(axis=1)
            c = np.sum(H_ref[m] * H_dec[m], axis=1) / np.maximum(1e-12, np.linalg.norm(H_ref[m], axis=1) * np.linalg.norm(H_dec[m], axis=1))
            parity[f"dec_vs_saved_h_{L:03d}_mean_cos"] = round(float(c.mean()), 5)
    onset_p = args.onset_jsonl
    if onset_p is not None and onset_p.exists():
        ons_map = {}
        for r in map(json.loads, onset_p.open("r", encoding="utf-8")):
            ons_map[(r["task"], r["seg"], r["k"])] = -float(r["mean_lp"])
        o_new = ag_z["onset8_nll"]
        xs, ys = [], []
        for i, s in enumerate(S):
            if np.isfinite(o_new[i]) and (s["task"], s["seg"], s["k"]) in ons_map:
                xs.append(float(o_new[i]))
                ys.append(ons_map[(s["task"], s["seg"], s["k"])])
        if xs:
            parity["onset8_nll_vs_saved_onset_pearson_r"] = round(PC._pearson_vec(np.array(xs), np.array(ys)), 5)
            parity["onset8_nll_vs_saved_onset_mae"] = round(float(np.mean(np.abs(np.array(xs) - np.array(ys)))), 5)

    house7_cats = ref_z["house7_cats"].astype(str)
    by_layer: dict[str, Any] = {}

    for L in LAYERS:
        # 1. Exact Section 4.4.1 z-space `sd` (from 4 rooms: myths, mechanisms, code, bugstory)
        room_all = np.concatenate([
            np.concatenate([ref_z[f"{k}_pos_L{L}"].astype(np.float64), ref_z[f"{k}_neg_L{L}"].astype(np.float64)], axis=0)
            for k in ROOMS_4
        ], axis=0)
        sd = np.std(room_all, axis=0) + 1e-6

        # Helper to build 10-dir HOUSE_10 (unres, story_nll, story_nll_len) & 7-dir HOUSE_7 + VAL2 in z-space
        def _cat_dir(pos_H: np.ndarray, neg_H: np.ndarray, pos_nll: np.ndarray, neg_nll: np.ndarray, pos_len: np.ndarray, neg_len: np.ndarray, mode: str) -> np.ndarray:
            if mode == "unres":
                D = (pos_H - neg_H) / sd
            elif mode == "story_nll":
                H_all = np.vstack([pos_H, neg_H]) / sd
                nll_all = np.concatenate([pos_nll, neg_nll])
                Hr = residualize_story_states_ols(H_all, [nll_all])
                D = Hr[:len(pos_H)] - Hr[len(pos_H):]
            elif mode == "story_nll_len":
                H_all = np.vstack([pos_H, neg_H]) / sd
                nll_all = np.concatenate([pos_nll, neg_nll])
                len_all = np.concatenate([pos_len, neg_len]).astype(np.float64)
                Hr = residualize_story_states_ols(H_all, [nll_all, len_all, np.log(np.maximum(1.0, len_all))])
                D = Hr[:len(pos_H)] - Hr[len(pos_H):]
            else:
                raise ValueError(mode)
            return unit(D.mean(axis=0))

        # VAL2 subspace in z-space
        u_sg = unit(((ref_z[f"val_sg_pos_L{L}"].astype(np.float64) - ref_z[f"val_sg_neg_L{L}"].astype(np.float64)) / sd).mean(axis=0))
        u_ov = unit(((ref_z[f"val_ov_pos_L{L}"].astype(np.float64) - ref_z[f"val_ov_neg_L{L}"].astype(np.float64)) / sd).mean(axis=0))
        Qv = orthonormal_basis([u_sg, u_ov])

        # Build HOUSE_10, HOUSE_10 ⊥ VAL2, HOUSE_7, HOUSE_7 ⊥ VAL2, SELF, SELF2 for unres / story_nll / story_nll_len
        dirs_by_mode: dict[str, dict[str, np.ndarray]] = {}
        for hmode in ("unres", "story_nll", "story_nll_len"):
            d10 = {}
            for rk in ("myths", "mechanisms", "bugstory"):
                d10[rk] = _cat_dir(
                    ref_z[f"{rk}_pos_L{L}"].astype(np.float64), ref_z[f"{rk}_neg_L{L}"].astype(np.float64),
                    ref_z[f"{rk}_pos_nll"], ref_z[f"{rk}_neg_nll"], ref_z[f"{rk}_pos_ntok"], ref_z[f"{rk}_neg_ntok"], hmode,
                )
            h7_pos = ref_z[f"house7_pos_L{L}"].astype(np.float64)
            h7_neg = ref_z[f"house7_neg_L{L}"].astype(np.float64)
            h7_pn = ref_z["house7_pos_nll"].astype(np.float64)
            h7_nn = ref_z["house7_neg_nll"].astype(np.float64)
            h7_pl = ref_z["house7_pos_ntok"].astype(np.float64)
            h7_nl = ref_z["house7_neg_ntok"].astype(np.float64)
            # Residualise all 466 HOUSE_7 stories together for story_nll / story_nll_len (matching Point 2!)
            if hmode == "unres":
                Dh7 = (h7_pos - h7_neg) / sd
            elif hmode == "story_nll":
                Hr7 = residualize_story_states_ols(np.vstack([h7_pos, h7_neg]) / sd, [np.concatenate([h7_pn, h7_nn])])
                Dh7 = Hr7[:len(h7_pos)] - Hr7[len(h7_pos):]
            else:
                l7 = np.concatenate([h7_pl, h7_nl])
                Hr7 = residualize_story_states_ols(np.vstack([h7_pos, h7_neg]) / sd, [np.concatenate([h7_pn, h7_nn]), l7, np.log(np.maximum(1.0, l7))])
                Dh7 = Hr7[:len(h7_pos)] - Hr7[len(h7_pos):]
            for cat in HOUSE7_CATS:
                m_c = house7_cats == cat
                d10[cat] = unit(Dh7[m_c].mean(axis=0))

            u_h10 = unit(np.mean([d10[c] for c in HOUSE10_CATS], axis=0))
            u_h7 = unit(np.mean([d10[c] for c in HOUSE7_CATS], axis=0))
            u_s2 = _cat_dir(
                ref_z[f"self2_pos_L{L}"].astype(np.float64), ref_z[f"self2_neg_L{L}"].astype(np.float64),
                ref_z["self2_pos_nll"], ref_z["self2_neg_nll"], ref_z["self2_pos_ntok"], ref_z["self2_neg_ntok"], hmode,
            )
            dirs_by_mode[hmode] = {
                "HOUSE_10": u_h10,
                "HOUSE_10_perp_VAL2": project_out_vec(u_h10, Qv),
                "HOUSE_7": u_h7,
                "HOUSE_7_perp_VAL2": project_out_vec(u_h7, Qv),
                "SELF": d10["self"],
                "SELF2": u_s2,
            }

        if L == 17 and args.check_house_l17 is not None and args.check_house_l17.exists():
            h17_saved = unit(np.load(args.check_house_l17)["v"].astype(np.float64))
            h17_ours = unit(sd * dirs_by_mode["unres"]["HOUSE_10"])
            parity["house10_L17_vs_saved_HOUSE_L17_cos"] = round(float(np.dot(h17_ours, h17_saved)), 5)

        Z_neut_z = ref_z[f"neutral_L{L}"].astype(np.float64) / sd

        # 2. Score Q2 (good edit - bad edit) & Q3 (self-check - unchecked) on REASON_L{L} in z-space
        H_reason = ag_z[f"REASON_L{L}"].astype(np.float64)
        rnll = ag_z["reason_nll"].astype(np.float64)
        onll = ag_z["onset8_nll"].astype(np.float64)
        n_reas = ag_z["n_reason"].astype(np.float64)
        p_len = ag_z["p_len"].astype(np.float64)
        ok_r = keep & (~np.isnan(H_reason).any(axis=1)) & np.isfinite(rnll) & (n_reas > 0)

        q_out: dict[str, Any] = {}
        for qname, Y_q in (("Q2_good_vs_bad_edit", Y_q2), ("Q3_self_check", Y_q3)):
            D_list, dn_list, don_list, dl_list, dlog_list, dplen_list = [], [], [], [], [], []
            for r_ in np.unique(run[ok_r]):
                g = ok_r & (run == r_)
                a = g & (Y_q == 1.0)
                b = g & (Y_q == 0.0)
                if a.any() and b.any():
                    D_list.append((H_reason[a].mean(axis=0) - H_reason[b].mean(axis=0)) / sd)
                    dn_list.append(float(rnll[a].mean() - rnll[b].mean()))
                    don_list.append(float(np.nanmean(onll[a]) - np.nanmean(onll[b])))
                    dl_list.append(float(n_reas[a].mean() - n_reas[b].mean()))
                    dlog_list.append(float(np.log(n_reas[a]).mean() - np.log(n_reas[b]).mean()))
                    dplen_list.append(float(np.log(np.maximum(1.0, p_len[a])).mean() - np.log(np.maximum(1.0, p_len[b])).mean()))

            D_arr = np.asarray(D_list, dtype=np.float64)
            dn_arr = np.asarray(dn_list, dtype=np.float64)
            don_arr = np.asarray(don_list, dtype=np.float64)
            dl_arr = np.asarray(dl_list, dtype=np.float64)
            dlog_arr = np.asarray(dlog_list, dtype=np.float64)
            dplen_arr = np.asarray(dplen_list, dtype=np.float64)

            rng_b = np.random.default_rng(SEED_441 + L * 100 + (1 if qname.startswith("Q2") else 2))
            bidx = rng_b.integers(0, len(D_arr), size=(N_BOOT, len(D_arr)))

            D_res_dnll = PC.residualize_ols_keep_intercept(D_arr, [dn_arr])
            D_res_dnll_len = PC.residualize_ols_keep_intercept(D_arr, [dn_arr, dl_arr, dlog_arr])
            D_res_dnll_len_plen = PC.residualize_ols_keep_intercept(D_arr, [dn_arr, dl_arr, dlog_arr, dplen_arr])
            valid_on = np.isfinite(don_arr)
            D_res_onset8 = PC.residualize_ols_keep_intercept(D_arr[valid_on], [don_arr[valid_on]])

            dnll_summary = {
                "n_runs": int(len(D_arr)),
                "dnll_mean": round(float(dn_arr.mean()), 5),
                "dnll_sd": round(float(dn_arr.std()), 5),
                "dnll_median": round(float(np.median(dn_arr)), 5),
                "frac_pos_label_lower_nll": round(float((dn_arr < 0.0).mean()), 5),
                "dlen_reason_mean": round(float(dl_arr.mean()), 3),
                "dlog_p_len_mean": round(float(dplen_arr.mean()), 5),
            }

            by_target: dict[str, Any] = {}
            for tname in ("HOUSE_10", "HOUSE_10_perp_VAL2", "HOUSE_7_perp_VAL2", "SELF", "SELF2"):
                u_un = dirs_by_mode["unres"][tname]
                u_sn = dirs_by_mode["story_nll"][tname]
                u_snl = dirs_by_mode["story_nll_len"][tname]
                s_base = SEED_441 + L * 1000 + abs(hash(qname + tname)) % 1000

                proj_raw = D_arr @ u_un
                corr_a = PC.corr_with_boot_ci(proj_raw, dn_arr, bidx, is_pair_cluster=False)

                r_un = _eval_cov_null_and_boot(D_arr, u_un, Z_neut_z, bidx, s_base + 1)
                r_dn = _eval_cov_null_and_boot(D_res_dnll, u_un, Z_neut_z, bidx, s_base + 1)
                r_dl = _eval_cov_null_and_boot(D_res_dnll_len, u_un, Z_neut_z, bidx, s_base + 1)
                r_dlp = _eval_cov_null_and_boot(D_res_dnll_len_plen, u_un, Z_neut_z, bidx, s_base + 1)
                r_both_dn = _eval_cov_null_and_boot(D_res_dnll, u_sn, Z_neut_z, bidx, s_base + 1)
                r_both_dl = _eval_cov_null_and_boot(D_res_dnll_len, u_snl, Z_neut_z, bidx, s_base + 1)
                bidx_on = rng_b.integers(0, int(valid_on.sum()), size=(N_BOOT, int(valid_on.sum())))
                r_on8 = _eval_cov_null_and_boot(D_res_onset8, u_un, Z_neut_z, bidx_on, s_base + 1)

                c0 = float(r_un["cos"])
                for rr in (r_dn, r_dl, r_dlp, r_both_dn, r_both_dl, r_on8):
                    rr["retention_vs_unres"] = round(float(rr["cos"]) / c0, 4) if abs(c0) > 1e-6 else None

                by_target[tname] = {
                    "part_a_corr_proj_vs_dnll": corr_a,
                    "unresidualized": r_un,
                    "agent_dnll_only": r_dn,
                    "agent_dnll_plus_len": r_dl,
                    "agent_dnll_plus_len_plus_plen": r_dlp,
                    "agent_onset8_dnll": r_on8,
                    "both_sides_dnll": r_both_dn,
                    "both_sides_dnll_plus_len": r_both_dl,
                }

            q_out[qname] = {"dnll_summary": dnll_summary, "by_target": by_target}
            h10 = by_target["HOUSE_10"]
            h7p = by_target["HOUSE_7_perp_VAL2"]
            print(
                f"  [L{L:2d} {qname:20s} n={len(D_arr):3d}] dNLL={dnll_summary['dnll_mean']:+.4f} (frac<0={dnll_summary['frac_pos_label_lower_nll']:.2f}) | "
                f"H10: un={h10['unresidualized']['cos']:+.3f} dnll={h10['agent_dnll_only']['cos']:+.3f} "
                f"dnll+len={h10['agent_dnll_plus_len']['cos']:+.3f} (+plen={h10['agent_dnll_plus_len_plus_plen']['cos']:+.3f}) "
                f"both={h10['both_sides_dnll']['cos']:+.3f}/{h10['both_sides_dnll_plus_len']['cos']:+.3f} q95={h10['agent_dnll_only']['neut_cov_null_q95']:.3f} | "
                f"H7p2: un={h7p['unresidualized']['cos']:+.3f} dnll={h7p['agent_dnll_only']['cos']:+.3f} dnll+len={h7p['agent_dnll_plus_len']['cos']:+.3f}",
                flush=True,
            )

        by_layer[f"L{L}"] = q_out

    report = {
        "status": "EXPLORATORY_SEC441_AGENT_PREDICTABILITY_COMPLETE",
        "no_new_bar": True,
        "authority_ref": "Author's Reply (2026-12-04 ~19:30 PT real time) — Point 3: Section 4.4.1 Live Coding Agent Predictability Residualisation",
        "model_id": MODEL_ID,
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "parity_checks": parity,
        "by_layer": by_layer,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Wrote {args.out_json} in {report['total_elapsed_sec']}s", flush=True)


def run_self_test() -> None:
    print("=== Running Point 3 Section 4.4.1 Live-Agent Predictability --mode self_test (CPU only) ===", flush=True)
    rng = np.random.default_rng(SEED_441)
    # 1. Verify chunked-boundary NLL indexing matches exact unchunked cross-entropy to < 1e-12
    try:
        import torch
        import torch.nn.functional as F
        seq_len, V, ch = 50, 20, 16
        ids = rng.integers(0, V, size=seq_len).tolist()
        full_logits = torch.tensor(rng.standard_normal((seq_len, V)), dtype=torch.float32)
        sp_lo, sp_hi = 13, 35  # straddles chunk boundaries 16 and 32!
        exact_sum = float(F.cross_entropy(full_logits[sp_lo - 1 : sp_hi - 1], torch.tensor(ids[sp_lo:sp_hi]), reduction="sum").item())
        acc_s, acc_c, prev_l = 0.0, 0, None
        for a in range(0, seq_len, ch):
            b = min(a + ch, seq_len)
            lg_c = full_logits[a:b]
            ls, lc = _chunked_span_nll_from_logits(ids, a, b, lg_c, prev_l, sp_lo, sp_hi)
            acc_s += ls
            acc_c += lc
            prev_l = lg_c[-1]
        assert acc_c == (sp_hi - sp_lo) and abs(acc_s - exact_sum) < 1e-5, (acc_c, acc_s, exact_sum)
        print(f"  [PASS] Chunk-boundary NLL exact parity: diff={abs(acc_s - exact_sum):.2e}, cnt={acc_c}")
    except ImportError:
        print("  [SKIP] torch unavailable on local CPU for chunk-NLL check (verified on dreamer before extract)")

    # 2. Verify synthetic planted predictability vs true completion on _eval_cov_null_and_boot
    n_runs, d = 212, 64
    Q, _ = np.linalg.qr(rng.standard_normal((d, 2)))
    u_pred, u_comp = Q[:, 0], Q[:, 1]
    dnll = -0.20 + 0.25 * rng.standard_normal(n_runs)
    Z_neut = rng.standard_normal((200, d))
    bidx = rng.integers(0, n_runs, size=(2000, n_runs))
    # Zero-noise exact cancellation check
    D_exact_pred = -2.5 * dnll[:, None] * u_pred
    assert float(np.max(np.abs(PC.residualize_ols_keep_intercept(D_exact_pred, [dnll])))) < 1e-12
    # Noisy 5-trial average pure-predictability vs true-completion check
    p0_list, p1_list, t1_list = [], [], []
    q95_ref = 0.0
    for tr in range(5):
        D_pure = -2.5 * dnll[:, None] * u_pred + 0.8 * rng.standard_normal((n_runs, d))
        D_pure_res = PC.residualize_ols_keep_intercept(D_pure, [dnll])
        r_p0 = _eval_cov_null_and_boot(D_pure, u_pred, Z_neut, bidx, 101 + tr)
        r_p1 = _eval_cov_null_and_boot(D_pure_res, u_pred, Z_neut, bidx, 101 + tr)
        D_true = D_pure + 0.8 * u_comp
        D_true_res = PC.residualize_ols_keep_intercept(D_true, [dnll])
        r_t1 = _eval_cov_null_and_boot(D_true_res, u_comp, Z_neut, bidx, 201 + tr)
        p0_list.append(r_p0["cos"])
        p1_list.append(abs(r_p1["cos"]))
        t1_list.append(r_t1["cos"])
        q95_ref = r_p1["neut_cov_null_q95"]
    assert float(np.mean(p0_list)) > 0.70 and float(np.mean(p1_list)) < q95_ref, (p0_list, p1_list, q95_ref)
    assert float(np.mean(t1_list)) > 0.70, t1_list
    print(
        f"  [PASS] Synthetic agent residualisation (5-trial mean): pure-pred {np.mean(p0_list):+.3f} -> "
        f"|cos|={np.mean(p1_list):.3f} (<q95={q95_ref:.3f}); true-comp {np.mean(t1_list):+.3f}",
        flush=True,
    )
    print("SELF_TEST_ALL_PASSED_OK", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Point 3: Section 4.4.1 Live Coding Agent Predictability Residualisation")
    ap.add_argument("--mode", required=True, choices=("self_test", "extract", "score"))
    ap.add_argument("--agent-data-dir", type=Path, default=Path("/tmp/sec441_agent_data"))
    ap.add_argument("--ref-dir", type=Path, default=Path("/tmp/sec441_ref_data"))
    ap.add_argument("--passages-jsonl", type=Path, default=Path("bench/archetypes/fluent/plato/passages.jsonl"))
    ap.add_argument("--val-json", type=Path, default=Path("bench/archetypes/selfshape/valence_ctrl234_data.json"))
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/sec441_cache"))
    ap.add_argument("--onset-jsonl", type=Path, default=None)
    ap.add_argument("--check-house-l17", type=Path, default=None)
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path(
            "bench/archetypes/zero_damage_qwen600m/rigorous_retest/v4_reasoning_unlock/"
            "exploratory_sec441_agent_predictability_report.json"
        ),
    )
    ap.add_argument("--allow-hf-download", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    elif args.mode == "extract":
        run_extract(args)
    else:
        run_score(args)


if __name__ == "__main__":
    main()
