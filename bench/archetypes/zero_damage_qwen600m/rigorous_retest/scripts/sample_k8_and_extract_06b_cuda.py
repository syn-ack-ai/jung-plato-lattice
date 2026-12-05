"""Pillar 1 Student Extraction & K=8 Sampling on cuda_host RTX 4090 (Exact FP32 `Qwen/Qwen3-0.6B`).
Runs SOLO on GPU after Exp 260 finishes (~2.5 minutes total):
  1. Grades local Mac MLX `Gemma 4 E4B` reference completions on `dev_mbpp_170` inside real `bwrap` OS sandbox.
  2. Samples Greedy (`k=0`) + `K=8` diverse stochastic trajectories (`temp=0.7, top_p=0.95`, seed 2631)
     from exact FP32 unmodified `Qwen/Qwen3-0.6B` on strictly disjoint `dev_mbpp_170` (`170 * 9 = 1,530` gens).
  3. Grades ALL `1,530` completions ONCE inside real `bwrap --unshare-all` + `prlimit` OS sandbox.
  4. Computes exact `Qwen3-0.6B` token log-probs (`sum_lp`, `mean_lp`), `ast.parse` validity, normalized AST
     hashes (for Self-Consistency baseline), AND exact FP32 hidden states at 4 depths (`30/50/70/85%` ->
     `L8, L14, L19, L24`) across all 6 causal trajectory checkpoints for:
       (a) `verifier_pairs_code.jsonl` (1,400 decontaminated `code_train` trajectories — used to fit the
           unsupervised `0.6B -> 31B/Llama/Mistral` Whitened GCCA alignment map AND the `Own-0.6B Native` control)
       (b) all `1,530` `dev_mbpp_170` candidates (`170` tasks x `9` candidates: 1 greedy + 8 sampled).

ZERO peeking at locked vault holdouts (`HumanEval 164`, `MBPP Test 257`)!
"""
import ast
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = ROOT / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

EXP258_DIR = ROOT.parent / "exp258_code_lattice"
if str(EXP258_DIR) not in sys.path:
    sys.path.insert(0, str(EXP258_DIR))
import run_dev_code_cuda as base258  # noqa: E402

MODEL_ID = "Qwen/Qwen3-0.6B"
DEPTHS = (30, 50, 70, 85)
# 28 layers (0..27): 0.30*27=8.1 -> 8, 0.50*27=13.5 -> 14, 0.70*27=18.9 -> 19, 0.85*27=22.95 -> 23
LAYERS_MAP = {30: 8, 50: 14, 70: 19, 85: 23}
AUDIT_SUFFIX = "\n\n# Audit: Does the implementation above correctly solve the problem with no logic or edge-case bugs? Verdict:"


def segment_trajectory_6_safe(instruction: str, code: str):
    """Guaranteed 6 non-empty segments matching `prep_pillar1_teachers_mlx.py`."""
    header = f"# Problem: {instruction.strip()}\n\n"
    code = (code or "").strip()
    if len(code) < 6:
        code = (code + "\npass\n    \n")[:max(6, len(code) + 6)]

    lines = code.splitlines(keepends=True)
    def_idx = 0
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith(("def ", "async def ")):
            def_idx = i
            break
    sig_end = min(len(lines) - 1, def_idx + 1)
    body_lines = lines[sig_end:]
    if len(body_lines) >= 3 and sig_end >= 1:
        b1 = max(1, len(body_lines) // 3)
        b2 = max(b1 + 1, (2 * len(body_lines)) // 3)
        seg1 = "".join(lines[:sig_end])
        seg2 = "".join(body_lines[:b1])
        seg3 = "".join(body_lines[b1:b2])
        seg4 = "".join(body_lines[b2:])
    else:
        n = len(code)
        c1 = max(1, n // 4)
        c2 = max(c1 + 1, n // 2)
        c3 = max(c2 + 1, (3 * n) // 4)
        seg1 = code[:c1]
        seg2 = code[c1:c2]
        seg3 = code[c2:c3]
        seg4 = code[c3:] or "\n"
    segs = [header, seg1 or " ", seg2 or " ", seg3 or " ", seg4 or " ", AUDIT_SUFFIX]
    return "".join(segs), segs


def boundary_indices_qwen(tok, segs):
    full = "".join(segs)
    full_ids = tok.encode(full, add_special_tokens=False)
    if len(full_ids) < 2:
        return full_ids, [0] * len(segs)
    pts = []
    acc = ""
    for j, s in enumerate(segs):
        acc += s
        if j == len(segs) - 1:
            idx = len(full_ids) - 1
        else:
            p_ids = tok.encode(acc.rstrip(), add_special_tokens=False)
            idx = max(0, min(len(full_ids) - 1, len(p_ids) - 1))
        if pts and idx < pts[-1]:
            idx = pts[-1]
        pts.append(idx)
    return full_ids, pts


def ast_canonical_hash(code: str):
    try:
        tree = ast.parse(code)
        return True, hashlib.md5(ast.dump(tree, include_attributes=False).encode()).hexdigest()
    except SyntaxError:
        return False, None


@torch.no_grad()
def extract_hidden_and_logprobs(model, tok, items_segs, dev, batch_size: int = 16, max_len: int = 640):
    """Extract exact FP32 hidden states at 4 depths (6 checkpoints each) AND code-region log-probs."""
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    cap = {}
    hooks = [
        model.model.layers[li].register_forward_hook(
            lambda _m, _i, out, idx=li: cap.__setitem__(idx, out[0] if isinstance(out, tuple) else out)
        )
        for li in LAYERS_MAP.values()
    ]
    H = {d: [] for d in DEPTHS}
    code_sum_lp, code_mean_lp, code_n_tok, audit_yes_logit_diff = [], [], [], []

    yes_id = tok.encode(" Yes", add_special_tokens=False)[0]
    no_id = tok.encode(" No", add_special_tokens=False)[0]

    try:
        for s in range(0, len(items_segs), batch_size):
            batch_segs = items_segs[s : s + batch_size]
            b_ids, b_pts = [], []
            for segs in batch_segs:
                ids, pts = boundary_indices_qwen(tok, segs)
                if len(ids) > max_len:
                    # Preserve audit suffix at end if truncated
                    keep_tail = 32
                    ids = ids[: max_len - keep_tail] + ids[-keep_tail:]
                    pts = [min(p, len(ids) - 1) for p in pts]
                    pts[-1] = len(ids) - 1
                b_ids.append(ids)
                b_pts.append(pts)

            ml = max(len(x) for x in b_ids)
            inp = torch.full((len(b_ids), ml), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros((len(b_ids), ml), dtype=torch.long, device=dev)
            for bi, ids in enumerate(b_ids):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                attn[bi, : len(ids)] = 1

            logits = model(input_ids=inp, attention_mask=attn, use_cache=False).logits  # exact FP32!
            for bi, (ids, pts) in enumerate(zip(b_ids, b_pts)):
                # Code tokens lie between problem_end (pts[0]) and code_end (pts[4])
                c_lo = max(0, pts[0])
                c_hi = min(len(ids) - 1, pts[4])
                if c_hi > c_lo:
                    sl_logits = logits[bi, c_lo:c_hi].float()
                    sl_tgt = inp[bi, c_lo + 1 : c_hi + 1]
                    lp = -F.cross_entropy(sl_logits, sl_tgt, reduction="sum").item()
                    nt = int(c_hi - c_lo)
                else:
                    lp, nt = -1e4, 1
                code_sum_lp.append(float(lp))
                code_mean_lp.append(float(lp / max(1, nt)))
                code_n_tok.append(nt)
                # Direct 0.6B prompted self-audit logit (" Yes" - " No") at audit_end!
                au_lg = logits[bi, pts[5]].float()
                audit_yes_logit_diff.append(float((au_lg[yes_id] - au_lg[no_id]).item()))

            for d, li in LAYERS_MAP.items():
                arr = cap[li].float().cpu().numpy()
                for bi, pts in enumerate(b_pts):
                    H[d].append(arr[bi, pts, :].astype(np.float32))
            del logits, inp, attn
            torch.cuda.empty_cache()
    finally:
        for hk in hooks:
            hk.remove()

    out_h = {d: np.stack(H[d], axis=0) for d in DEPTHS}  # (N, 6, 1024)
    return out_h, {
        "code_sum_lp": np.array(code_sum_lp, dtype=np.float32),
        "code_mean_lp": np.array(code_mean_lp, dtype=np.float32),
        "code_n_tok": np.array(code_n_tok, dtype=np.int32),
        "audit_yes_no_diff": np.array(audit_yes_logit_diff, dtype=np.float32),
    }


def main():
    t0 = time.time()
    mbpp_path = base258.EXP257_DATA / "sanitized-mbpp.json"
    mbpp_all = json.loads(mbpp_path.read_text())
    dev_tasks = [t for t in mbpp_all if int(t["task_id"]) < 11 or int(t["task_id"]) > 510]
    assert len(dev_tasks) == 170
    task_by_id = {int(t["task_id"]): t for t in dev_tasks}

    # 1. Grade Gemma 4 E4B reference ceiling in real bwrap sandbox (if synced)
    e4b_gens_path = CACHE / "e4b_dev_mbpp_170_gens.json"
    e4b_graded_path = CACHE / "e4b_dev_mbpp_170_graded.json"
    if e4b_gens_path.exists() and not e4b_graded_path.exists():
        e4b_d = json.loads(e4b_gens_path.read_text())
        pairs = [(task_by_id[int(it["task_id"])], it["raw_gen"]) for it in e4b_d["items"]]
        with ThreadPoolExecutor(max_workers=12) as ex:
            res = list(ex.map(lambda p: base258.grade_mbpp_one(p[0], p[1]), pairs))
        hits = sum(1 for r in res if r["ok"])
        e4b_graded_path.write_text(json.dumps({
            "model": e4b_d["model"], "hits": hits, "total": len(res),
            "pass_at_1": round(hits / len(res), 5), "per_task": res,
        }, indent=2))
        print(f"[PILLAR1_CUDA] Gemma 4 E4B ref on dev_mbpp_170 (bwrap): {hits}/{len(res)} ({100*hits/len(res):.2f}%)", flush=True)

    # 2. Load exact FP32 Qwen3-0.6B
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to(dev)
    model.eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # 3. Extract 0.6B hidden states on verifier_pairs_code.jsonl (for unsupervised GCCA alignment + Own-0.6B control)
    pairs_path = DATA / "verifier_pairs_code.jsonl"
    p1_06b_pairs_npz = CACHE / "p1_student_qwen06b_pairs.npz"
    if pairs_path.exists() and not p1_06b_pairs_npz.exists():
        pair_rows = [json.loads(l) for l in open(pairs_path) if l.strip()]
        t1 = time.time()
        H_p, lp_p = extract_hidden_and_logprobs(model, tok, [r["segs"] for r in pair_rows], dev, batch_size=16)
        save_d = {f"h_{d}": H_p[d].astype(np.float16) for d in DEPTHS}
        save_d.update(lp_p)
        save_d["labels"] = np.array([int(r["label"]) for r in pair_rows], dtype=np.int32)
        save_d["pair_ids"] = np.array([int(r["pair_id"]) for r in pair_rows], dtype=np.int32)
        save_d["is_cal"] = np.array([r["split"] == "cal" for r in pair_rows], dtype=bool)
        np.savez(p1_06b_pairs_npz, **save_d)
        print(f"[PILLAR1_CUDA] Extracted 0.6B on {len(pair_rows)} verifier pairs in {time.time() - t1:.1f}s", flush=True)

    # 4. Generate Greedy (k=0) + K=8 stochastic candidates (temp=0.7, top_p=0.95) on dev_mbpp_170
    cands_json = CACHE / "dev_mbpp_170_qwen06b_k8_cands.json"
    cands_npz = CACHE / "dev_mbpp_170_qwen06b_k8_states.npz"
    if not cands_json.exists() or not cands_npz.exists():
        orig_side = tok.padding_side
        tok.padding_side = "left"
        sys_msg = (
            "You are an expert Python programmer. Solve the task using the exact requested function signature. "
            "Output only the complete Python implementation inside a single ```python``` block."
        )
        prompts = []
        for t in dev_tasks:
            sigs = base258.extract_mbpp_sigs(t["code"])
            imp = ("\nRequired imports:\n" + "\n".join(t["test_imports"])) if t.get("test_imports") else ""
            prompts.append(
                tok.apply_chat_template(
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": f"{t['prompt'].strip()}\n\nUse this exact signature:\n```python\n{sigs}\n```{imp}"}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                )
            )

        # 4a. Exact Greedy (matching Exp 258/260 bit-for-bit!)
        t_gen = time.time()
        greedy_gens = []
        for s in range(0, len(prompts), 24):
            bp = prompts[s : s + 24]
            enc = tok(bp, return_tensors="pt", padding=True).to(dev)
            in_len = enc["input_ids"].shape[1]
            out = model.generate(**enc, max_new_tokens=320, do_sample=False, pad_token_id=pad_id, eos_token_id=tok.eos_token_id)
            for bi in range(len(bp)):
                greedy_gens.append(tok.decode(out[bi, in_len:], skip_special_tokens=True))
            del out, enc
            torch.cuda.empty_cache()

        # 4b. K=8 stochastic trajectories (temp=0.7, top_p=0.95)
        K = 8
        torch.manual_seed(2631)
        np.random.seed(2631)
        stoch_gens = [[] for _ in range(len(prompts))]
        for s in range(0, len(prompts), 8):
            bp = prompts[s : s + 8]
            enc = tok(bp, return_tensors="pt", padding=True).to(dev)
            in_len = enc["input_ids"].shape[1]
            out = model.generate(
                **enc, max_new_tokens=320, do_sample=True, temperature=0.7, top_p=0.95,
                num_return_sequences=K, pad_token_id=pad_id, eos_token_id=tok.eos_token_id,
            )
            for bi in range(len(bp)):
                for ki in range(K):
                    stoch_gens[s + bi].append(tok.decode(out[bi * K + ki, in_len:], skip_special_tokens=True))
            del out, enc
            torch.cuda.empty_cache()
        tok.padding_side = orig_side
        print(f"[PILLAR1_CUDA] Generated 170 x (1 greedy + {K} stochastic) = {170*(K+1)} candidates in {time.time() - t_gen:.1f}s", flush=True)

        # 4c. Grade all 1,530 candidates ONCE in bwrap!
        flat_tasks, flat_gens, flat_meta, flat_segs = [], [], [], []
        for ti, t in enumerate(dev_tasks):
            all_k = [greedy_gens[ti]] + stoch_gens[ti]
            for ki, raw in enumerate(all_k):
                code = base258.extract_python_code(raw)
                ast_ok, ast_h = ast_canonical_hash(code)
                _, segs = segment_trajectory_6_safe(t["prompt"], code)
                flat_tasks.append(t)
                flat_gens.append(raw)
                flat_segs.append(segs)
                flat_meta.append({
                    "task_idx": ti, "task_id": int(t["task_id"]), "cand_idx": ki,
                    "is_greedy": (ki == 0), "raw_gen": raw, "code": code,
                    "ast_ok": ast_ok, "ast_hash": ast_h,
                })

        t_gr = time.time()
        with ThreadPoolExecutor(max_workers=12) as ex:
            graded = list(ex.map(lambda p: base258.grade_mbpp_one(p[0], p[1]), zip(flat_tasks, flat_gens)))
        for m, g in zip(flat_meta, graded):
            m["ok"] = bool(g["ok"])

        g_hits = sum(1 for m in flat_meta if m["is_greedy"] and m["ok"])
        oracle_k8 = sum(1 for ti in range(len(dev_tasks)) if any(flat_meta[ti * (K + 1) + ki]["ok"] for ki in range(1, K + 1)))
        oracle_k9 = sum(1 for ti in range(len(dev_tasks)) if any(flat_meta[ti * (K + 1) + ki]["ok"] for ki in range(0, K + 1)))
        mean_rand_k8 = np.mean([m["ok"] for m in flat_meta if not m["is_greedy"]])
        print(
            f"[PILLAR1_CUDA] Graded 1,530 cands in {time.time() - t_gr:.1f}s | "
            f"Greedy={g_hits}/170 ({100*g_hits/170:.2f}%) | Random-K8={100*mean_rand_k8:.2f}% | "
            f"Oracle@8={oracle_k8}/170 ({100*oracle_k8/170:.2f}%) | Oracle@(G+8)={oracle_k9}/170 ({100*oracle_k9/170:.2f}%)",
            flush=True,
        )

        # 4d. Extract exact FP32 hidden states & log-probs for all 1,530 candidates!
        t_ex = time.time()
        H_c, lp_c = extract_hidden_and_logprobs(model, tok, flat_segs, dev, batch_size=16)
        for i, m in enumerate(flat_meta):
            m["code_sum_lp"] = float(lp_c["code_sum_lp"][i])
            m["code_mean_lp"] = float(lp_c["code_mean_lp"][i])
            m["code_n_tok"] = int(lp_c["code_n_tok"][i])
            m["audit_yes_no_diff"] = float(lp_c["audit_yes_no_diff"][i])

        cands_json.write_text(json.dumps({
            "n_tasks": len(dev_tasks), "K_stoch": K, "greedy_hits": g_hits,
            "oracle_k8_hits": oracle_k8, "oracle_k9_hits": oracle_k9,
            "mean_random_k8": round(float(mean_rand_k8), 5),
            "candidates": flat_meta,
        }))
        save_c = {f"h_{d}": H_c[d].astype(np.float16) for d in DEPTHS}
        save_c.update(lp_c)
        save_c["ok"] = np.array([m["ok"] for m in flat_meta], dtype=bool)
        save_c["ast_ok"] = np.array([m["ast_ok"] for m in flat_meta], dtype=bool)
        save_c["task_idx"] = np.array([m["task_idx"] for m in flat_meta], dtype=np.int32)
        save_c["cand_idx"] = np.array([m["cand_idx"] for m in flat_meta], dtype=np.int32)
        np.savez(cands_npz, **save_c)
        print(f"[PILLAR1_CUDA] Extracted & saved 1,530 candidate 4-depth states in {time.time() - t_ex:.1f}s (total {time.time() - t0:.1f}s)", flush=True)

    # 5. Extract exact FP32 Qwen3-0.6B hidden states + native option logprobs on Proc 0..79 (for Narrative/Relational Reasoning Compass!)
    proc_rows_path = DATA / "proc_compass_rows.jsonl"
    proc_06b_npz = CACHE / "p1_proc_student_qwen06b.npz"
    if proc_rows_path.exists() and not proc_06b_npz.exists():
        t_pr = time.time()
        p_rows = [json.loads(l) for l in open(proc_rows_path) if l.strip()]
        cap_p = {}
        hooks_p = [
            model.model.layers[li].register_forward_hook(
                lambda _m, _i, out, idx=li: cap_p.__setitem__(idx, out[0] if isinstance(out, tuple) else out)
            )
            for li in LAYERS_MAP.values()
        ]
        Hp = {d: [] for d in DEPTHS}
        opt_lps = []
        try:
            for s in range(0, len(p_rows), 32):
                batch_r = p_rows[s : s + 32]
                b_ids, b_pts, b_ans_span = [], [], []
                for r in batch_r:
                    ids, pts = boundary_indices_qwen(tok, r["segs"])
                    # Option tokens are between end of Question (pts[1]) and end of Answer (pts[2])
                    b_ids.append(ids)
                    b_pts.append(pts)
                    b_ans_span.append((pts[1], pts[2]))
                ml = max(len(x) for x in b_ids)
                inp = torch.full((len(b_ids), ml), pad_id, dtype=torch.long, device=dev)
                attn = torch.zeros((len(b_ids), ml), dtype=torch.long, device=dev)
                for bi, ids in enumerate(b_ids):
                    inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                    attn[bi, : len(ids)] = 1
                with torch.no_grad():
                    logits = model(input_ids=inp, attention_mask=attn, use_cache=False).logits
                    for bi, (st, en) in enumerate(b_ans_span):
                        if en > st:
                            nll = F.cross_entropy(logits[bi, st:en].float(), inp[bi, st + 1 : en + 1], reduction="mean").item()
                            opt_lps.append(float(-nll))
                        else:
                            opt_lps.append(-100.0)
                    for d, li in LAYERS_MAP.items():
                        arr = cap_p[li].float().cpu().numpy()
                        for bi, pts in enumerate(b_pts):
                            Hp[d].append(arr[bi, pts, :].astype(np.float32))
                del logits, inp, attn
                torch.cuda.empty_cache()
        finally:
            for hk in hooks_p:
                hk.remove()
        save_pr = {f"h_{d}": np.stack(Hp[d], axis=0).astype(np.float16) for d in DEPTHS}
        save_pr["opt_mean_lp"] = np.array(opt_lps, dtype=np.float32)
        save_pr["q_id"] = np.array([int(r["q_id"]) for r in p_rows], dtype=np.int32)
        save_pr["label"] = np.array([int(r["label"]) for r in p_rows], dtype=np.int32)
        save_pr["is_test"] = np.array([r["split"] == "test_40_79" for r in p_rows], dtype=bool)
        np.savez(proc_06b_npz, **save_pr)
        print(f"[PILLAR1_CUDA] Extracted 0.6B on {len(p_rows)} Proc 0..79 trajectories in {time.time() - t_pr:.1f}s", flush=True)

    # 6. Grade Gemma 4 E2B real-bug KodCode generations in real bwrap sandbox (if synced)
    e2b_raw_path = CACHE / "e2b_kodcode_realbugs_raw.json"
    e2b_graded_path = CACHE / "e2b_kodcode_realbugs_graded.json"
    if e2b_raw_path.exists() and not e2b_graded_path.exists():
        import pillar2_grpo_transition_mlp as p2mod
        rl_tasks = [json.loads(l) for l in open(DATA / "rl_train_tasks_500.jsonl") if l.strip()]
        t_by_id = {t["task_id"]: t for t in rl_tasks}
        raw_d = json.loads(e2b_raw_path.read_text())
        pairs_e2b = [(t_by_id[it["task_id"]], it["raw_gen"]) for it in raw_d["items"]]
        with ThreadPoolExecutor(max_workers=12) as ex:
            gr = list(ex.map(lambda p: p2mod.grade_kodcode_one(p[0], p[1]), pairs_e2b))
        out_items = []
        for it, g in zip(raw_d["items"], gr):
            rec = dict(it)
            rec["ok"] = bool(g["ok"])
            rec["ast_ok"] = bool(g["ast_ok"])
            rec["code"] = g["code"]
            out_items.append(rec)
        hits_e = sum(1 for x in out_items if x["ok"])
        e2b_graded_path.write_text(json.dumps({"n": len(out_items), "hits": hits_e, "items": out_items}))
        print(f"[PILLAR1_CUDA] Graded {len(out_items)} Gemma 4 E2B KodCode real-bug gens in bwrap: {hits_e}/{len(out_items)} pass ({100*hits_e/len(out_items):.1f}%)", flush=True)


if __name__ == "__main__":
    main()
