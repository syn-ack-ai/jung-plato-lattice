"""Pillar 1 Data Prep (Local Mac Studio Native MLX, ZERO load on remote 4090):
Builds a strictly decontaminated Contrastive Code-Reasoning Trajectory Corpus (`700` clean + `700`
syntactically valid subtle semantic bugs = `1,400` pure-function trajectories) from `code_train.jsonl`
(ZERO overlap with `dev_mbpp_170`, `MBPP Test 257`, `HumanEval 164`, or `code_eval.jsonl`!), and extracts
4-depth (`30%, 50%, 70%, 85%`) hidden states across the 3 rival teacher families:
  1. Google Gemma 4 31B dense (`mlx-community/gemma-4-31b-it-4bit`)
  2. Meta Llama 3.1 8B        (`mlx-community/Meta-Llama-3.1-8B-Instruct-4bit`)
  3. Mistral 7B v0.3          (`mlx-community/Mistral-7B-Instruct-v0.3-4bit`)

Every trajectory is formatted identically to test-time candidate verification:
  `# Problem: <instruction>\\n\\n<pure python function>\\n\\n# Audit: Does the implementation above correctly solve the problem with no logic or edge-case bugs? Verdict:`
with 6 exact checkpoints in ONE single causal forward pass:
  0: problem_end  |  1: def_sig_end  |  2: body_1/3  |  3: body_2/3  |  4: code_end  |  5: audit_end
Because causal attention is strictly left-to-right, checkpoints 0..4 are mathematically identical to
reading `# Problem: ...\\n\\n<code>` alone, while checkpoint 5 also captures the 31B internal audit state!
"""
import ast
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = ROOT / "cache"
DATA.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

EXP258 = ROOT.parent / "exp258_code_lattice"
sys.path.insert(0, str(EXP258))
import extract_and_align_code_lattice as cl  # noqa: E402

CODE_TRAIN_JSONL = EXP258 / "data" / "code_train.jsonl"
PAIRS_JSONL = DATA / "verifier_pairs_code.jsonl"

DEPTHS = (30, 50, 70, 85)
DEPTH_FRACS = {30: 0.30, 50: 0.50, 70: 0.70, 85: 0.85}

TEACHER_SPECS = {
    "gemma4_31b": os.environ.get("GEMMA4_31B_MLX", "mlx-community/gemma-4-31b-it-4bit"),
    "llama31_8b": os.environ.get("LLAMA31_MLX", "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"),
    "mistral7b":  os.environ.get("MISTRAL7B_MLX", "mlx-community/Mistral-7B-Instruct-v0.3-4bit"),
}

AUDIT_SUFFIX = "\n\n# Audit: Does the implementation above correctly solve the problem with no logic or edge-case bugs? Verdict:"


def extract_pure_function(code: str):
    """Extract only import statements + function/class definitions (stripping driver print/test lines)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    kept = [
        node for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    if not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in kept):
        return None
    new_mod = ast.Module(body=kept, type_ignores=[])
    try:
        src = ast.unparse(new_mod).strip()
        ast.parse(src)
    except Exception:
        return None
    if len(src.splitlines()) < 3 or len(src) > 1200:
        return None
    return src


def _mutate_ast(code: str, rng: random.Random):
    """Produce a syntactically valid (`ast.parse` passes) subtle semantic bug, returning `(mut_code, bug_type)`."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None, None

    strategies = ["cmp_flip", "op_swap", "const_off_by_one", "return_corrupt", "bool_or_call_swap", "branch_drop"]
    rng.shuffle(strategies)

    for strat in strategies:
        t = copy.deepcopy(tree)
        changed = False

        if strat == "cmp_flip":
            cands = [n for n in ast.walk(t) if isinstance(n, ast.Compare) and n.ops]
            if cands:
                node = rng.choice(cands)
                op = node.ops[0]
                flip = {
                    ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
                    ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.In: ast.NotIn, ast.NotIn: ast.In,
                }
                if type(op) in flip:
                    node.ops[0] = flip[type(op)]()
                    changed = True

        elif strat == "op_swap":
            cands = [
                n for n in ast.walk(t)
                if isinstance(n, (ast.BinOp, ast.AugAssign))
                and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Div, ast.Mod))
            ]
            if cands:
                node = rng.choice(cands)
                swap = {
                    ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv,
                    ast.FloorDiv: ast.Mod, ast.Div: ast.FloorDiv, ast.Mod: ast.FloorDiv,
                }
                node.op = swap[type(node.op)]()
                changed = True

        elif strat == "const_off_by_one":
            cands = [
                n for n in ast.walk(t)
                if isinstance(n, ast.Constant) and type(n.value) is int and -10 <= n.value <= 100
            ]
            if cands:
                node = rng.choice(cands)
                delta = rng.choice([-1, 1])
                if node.value == 0:
                    delta = 1
                node.value = node.value + delta
                changed = True

        elif strat == "return_corrupt":
            rets = [n for n in ast.walk(t) if isinstance(n, ast.Return) and n.value is not None]
            if rets:
                node = rng.choice(rets)
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, bool):
                    node.value = ast.Constant(value=not node.value.value)
                    changed = True
                elif isinstance(node.value, ast.BinOp):
                    node.value = node.value.left
                    changed = True
                elif isinstance(node.value, ast.Subscript):
                    node.value = node.value.value
                    changed = True
                elif isinstance(node.value, ast.Call) and node.value.args:
                    node.value = node.value.args[0]
                    changed = True
                else:
                    node.value = ast.Constant(value=None)
                    changed = True

        elif strat == "bool_or_call_swap":
            bops = [n for n in ast.walk(t) if isinstance(n, ast.BoolOp)]
            calls = [
                n for n in ast.walk(t)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id in ("min", "max", "all", "any", "sum", "len")
            ]
            if bops:
                node = rng.choice(bops)
                node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
                changed = True
            elif calls:
                node = rng.choice(calls)
                sw = {"min": "max", "max": "min", "all": "any", "any": "all", "sum": "len", "len": "sum"}
                node.func.id = sw[node.func.id]
                changed = True

        elif strat == "branch_drop":
            ifs = [n for n in ast.walk(t) if isinstance(n, ast.If) and n.body and n.orelse]
            if ifs:
                node = rng.choice(ifs)
                node.body, node.orelse = node.orelse, node.body
                changed = True

        if changed:
            try:
                mut = ast.unparse(t).strip()
                ast.parse(mut)
                if mut != code:
                    return mut, strat
            except Exception:
                pass

    return None, None


def segment_trajectory_6(instruction: str, code: str):
    """Build exact 6-segment causal trajectory:
      [0: problem_end, 1: def_sig_end, 2: body_1/3, 3: body_2/3, 4: code_end, 5: audit_end]
    Guarantees `''.join(segs) == full_text` and every segment is non-empty!
    """
    header = f"# Problem: {instruction.strip()}\n\n"
    code = code.strip()
    lines = code.splitlines(keepends=True)
    if len(lines) < 3:
        lines = [code]

    # Locate first `def ` line
    def_idx = 0
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith(("def ", "async def ")):
            def_idx = i
            break
    sig_end = min(len(lines) - 1, def_idx + 1)
    body_lines = lines[sig_end:]
    if len(body_lines) >= 3:
        b1 = max(1, len(body_lines) // 3)
        b2 = max(b1 + 1, (2 * len(body_lines)) // 3)
        seg1 = "".join(lines[:sig_end])
        seg2 = "".join(body_lines[:b1])
        seg3 = "".join(body_lines[b1:b2])
        seg4 = "".join(body_lines[b2:])
    else:
        # Character-level fallback for very short bodies while preserving exact text
        body_str = "".join(body_lines)
        c1 = max(1, len(body_str) // 3)
        c2 = max(c1 + 1, (2 * len(body_str)) // 3)
        seg1 = "".join(lines[:sig_end])
        seg2 = body_str[:c1]
        seg3 = body_str[c1:c2]
        seg4 = body_str[c2:]

    segs = [header, seg1, seg2, seg3, seg4, AUDIT_SUFFIX]
    if any(not s for s in segs):
        return None, None
    full = "".join(segs)
    return full, segs


def build_verifier_pairs(n_pairs: int = 700, seed: int = 2630):
    if PAIRS_JSONL.exists():
        rows = [json.loads(l) for l in open(PAIRS_JSONL) if l.strip()]
        if len(rows) == 2 * n_pairs:
            print(f"[PILLAR1_PREP] Loaded existing {len(rows)} pairs from {PAIRS_JSONL.name}.", flush=True)
            return rows

    rng = random.Random(seed)
    raw_train = [json.loads(l) for l in open(CODE_TRAIN_JSONL) if l.strip()]
    rng.shuffle(raw_train)

    clean_pool = []
    for r in raw_train:
        pure = extract_pure_function(r["code"])
        if pure is not None:
            clean_pool.append({"id": r["id"], "instruction": r["instruction"], "code": pure})

    rows = []
    bug_counts = {}
    used_pairs = 0
    for idx, item in enumerate(clean_pool):
        if used_pairs >= n_pairs:
            break
        # 15% semantic mismatch (wrong clean function paired with problem), 85% subtle AST semantic bug!
        if used_pairs % 7 == 0:
            other = clean_pool[(idx + 17) % len(clean_pool)]
            mut_code, bug_type = other["code"], "wrong_solution_mismatch"
            if mut_code == item["code"]:
                continue
        else:
            mut_code, bug_type = _mutate_ast(item["code"], rng)
            if mut_code is None:
                continue

        f_pos, s_pos = segment_trajectory_6(item["instruction"], item["code"])
        f_neg, s_neg = segment_trajectory_6(item["instruction"], mut_code)
        if f_pos is None or f_neg is None:
            continue

        split = "cal" if used_pairs < 140 else "train"  # 20% strictly held-out verifier calibration split!
        rows.append({
            "pair_id": used_pairs, "src_id": item["id"], "split": split,
            "label": 1, "bug_type": "clean",
            "instruction": item["instruction"], "code": item["code"],
            "text": f_pos, "segs": s_pos,
        })
        rows.append({
            "pair_id": used_pairs, "src_id": item["id"], "split": split,
            "label": 0, "bug_type": bug_type,
            "instruction": item["instruction"], "code": mut_code,
            "text": f_neg, "segs": s_neg,
        })
        bug_counts[bug_type] = bug_counts.get(bug_type, 0) + 1
        used_pairs += 1

    PAIRS_JSONL.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"[PILLAR1_PREP] Built {used_pairs} pairs ({len(rows)} trajectories). Bug breakdown: {bug_counts}", flush=True)
    return rows


def extract_teacher_4depth_mlx(key: str, model_path: str, rows: list, sig: str):
    out_npz = CACHE / f"p1_teacher_{key}.npz"
    if out_npz.exists():
        try:
            with np.load(out_npz) as d:
                if str(d["sig"].item()) == sig and str(d["model_path"].item()) == model_path:
                    print(f"[PILLAR1_PREP] Verified teacher cache for {key}, skipping.", flush=True)
                    return
        except Exception:
            pass

    import mlx.core as mx
    from mlx_lm import load

    mx.set_cache_limit(2 << 30)
    t0 = time.time()
    print(f"[PILLAR1_PREP] Loading {key} ({model_path}) on native MLX...", flush=True)
    model, tok = load(model_path)
    layers = cl._find_layers(model)
    nl = len(layers)
    tgt_idx = {d: max(1, min(nl - 2, int(round(DEPTH_FRACS[d] * (nl - 1))))) for d in DEPTHS}
    blk_to_depth = {id(layers[li]): d for d, li in tgt_idx.items()}
    print(f"[PILLAR1_PREP] {key}: L={nl}, hooked 4 depths={tgt_idx}", flush=True)

    rec_buf = {}
    patched = {}
    for blk in layers:
        cls = type(blk)
        if cls not in patched:
            orig = cls.__call__
            patched[cls] = orig
            def make_hook(orig_fn):
                def hooked(self, *a, **k):
                    out = orig_fn(self, *a, **k)
                    d_hit = blk_to_depth.get(id(self))
                    if d_hit is not None:
                        h = out[0] if isinstance(out, tuple) else out
                        rec_buf[d_hit] = h[0]
                    return out
                return hooked
            cls.__call__ = make_hook(orig)

    enc_fn = lambda s: cl._text_ids_mlx(tok, s)
    pts_vecs = {d: [] for d in DEPTHS}
    row_ok = []
    n_segs = 6

    try:
        for idx, r in enumerate(rows):
            full_ids, pt_idxs = cl.boundary_token_indices(enc_fn, r["segs"], allow_merge_tie=True)
            good = (8 <= len(full_ids) <= 576 and len(pt_idxs) == n_segs)
            if not good:
                row_ok.append(False)
                continue
            rec_buf.clear()
            _ = model(mx.array([full_ids]))
            arr_idx = mx.array(pt_idxs)
            tmp_h = {d: rec_buf[d].astype(mx.float32)[arr_idx] for d in DEPTHS}
            mx.eval(*tmp_h.values())
            for d in DEPTHS:
                pts_vecs[d].append(np.array(tmp_h[d], dtype=np.float32))
            row_ok.append(True)
            if (idx + 1) % 200 == 0 or idx == len(rows) - 1:
                print(f"[PILLAR1_PREP] {key} {idx + 1}/{len(rows)} ok={sum(row_ok)} ({time.time() - t0:.1f}s)", flush=True)
    finally:
        for cls, orig in patched.items():
            cls.__call__ = orig
        del model, tok
        gc.collect()
        mx.clear_cache()

    save_d = {
        "row_ok": np.array(row_ok, dtype=bool),
        "n_segs": np.int32(n_segs),
        "num_layers": np.int32(nl),
        "sig": np.array(sig),
        "model_path": np.array(model_path),
    }
    for d in DEPTHS:
        arr = np.stack(pts_vecs[d], axis=0)  # (N_ok, 6, D)
        save_d[f"h_{d}"] = arr.astype(np.float16) if np.abs(arr).max() < 6e4 else arr.astype(np.float32)
        save_d[f"layer_{d}"] = np.int32(tgt_idx[d])
    cl._atomic_savez(out_npz, **save_d)
    print(f"[PILLAR1_PREP] SAVED {out_npz.name}: shape={arr.shape} in {time.time() - t0:.1f}s", flush=True)


def main():
    rows = build_verifier_pairs(n_pairs=700, seed=2630)
    sig = hashlib.sha256(PAIRS_JSONL.read_bytes()).hexdigest()
    for key, mpath in TEACHER_SPECS.items():
        extract_teacher_4depth_mlx(key, mpath, rows, sig)
    print("[PILLAR1_PREP] ALL 3 RIVAL TEACHERS (31B + Llama 3.1 8B + Mistral 7B) EXTRACTED CLEANLY!", flush=True)


if __name__ == "__main__":
    main()
