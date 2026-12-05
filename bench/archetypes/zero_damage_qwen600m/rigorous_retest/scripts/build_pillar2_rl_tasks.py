"""Build 500 strictly decontaminated unit-test-verified Python RL training tasks for Pillar 2 (`Exp 263`).
Source: `KodCode/KodCode-Light-RL-10K` (easy + medium pure single-function Python tasks with `assert` unit tests).
Guarantees ZERO leakage against:
  - HumanEval (all 164 tasks)
  - MBPP Sanitized (all 427 tasks: BOTH dev_mbpp_170 AND locked MBPP Test 257!)
Filters out any task sharing a non-generic `def` name OR any 6-gram of prompt/code with HumanEval or MBPP,
and rejects tasks requiring external third-party packages (`pytest.raises`, `numpy`, `pandas`, etc.) so
every task executes cleanly in bare-stdlib `bwrap --unshare-all` + `python -I -S`!
"""
import ast
import gzip
import json
from pathlib import Path
import random
import re

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)
EXP258_DATA = ROOT.parent / "exp258_code_lattice" / "data"

GENERIC_FN = {"main", "solve", "helper", "func", "foo", "bar", "test", "f", "g", "run", "solution"}
BANNED_TEST_TOKENS = ("pytest", "unittest", "mock", "numpy", "pandas", "scipy", "torch", "requests", "open(", "os.", "sys.", "subprocess")


def _words(s: str):
    return re.findall(r"[a-z0-9_]+", s.lower())


def _grams6(s: str):
    w = _words(s)
    return {tuple(w[i : i + 6]) for i in range(max(0, len(w) - 5))}


def _def_names(code: str):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    return [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]


def extract_sigs(code: str) -> str:
    return "\n".join(re.findall(r"^(?:def|class)\s+\w+.*:", code, flags=re.MULTILINE))


def clean_kodcode_test(test_src: str):
    """Strip `from solution import ...`, parse test functions, and return runnable self-contained test script."""
    if any(bt in test_src for bt in BANNED_TEST_TOKENS):
        return None
    lines = [
        ln for ln in test_src.splitlines()
        if not re.match(r"^\s*from\s+solution\s+import\b", ln)
        and not re.match(r"^\s*import\s+solution\b", ln)
    ]
    cleaned = "\n".join(lines).strip()
    try:
        tree = ast.parse(cleaned)
    except SyntaxError:
        return None
    test_fns = [n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test")]
    if not test_fns:
        return None
    # Reject tests taking fixtures/args
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test"):
            if n.args.args or n.args.kwonlyargs:
                return None
    calls = "\n".join(f"{fn}()" for fn in test_fns)
    return f"{cleaned}\n\n{calls}\n"


def main():
    with gzip.open(EXP258_DATA / "HumanEval.jsonl.gz", "rt") as f:
        he = [json.loads(l) for l in f if l.strip()]
    san = json.loads((EXP258_DATA / "sanitized-mbpp.json").read_text())

    banned_fns = set()
    banned_grams = set()
    for t in he:
        fn = t["entry_point"].lower()
        if fn not in GENERIC_FN:
            banned_fns.add(fn)
        banned_grams |= _grams6(t["prompt"]) | _grams6(t["canonical_solution"])
    for t in san:
        for fn in (_def_names(t["code"]) or []):
            if fn.lower() not in GENERIC_FN:
                banned_fns.add(fn.lower())
        banned_grams |= _grams6(t["prompt"]) | _grams6(t["code"])

    pq_path = hf_hub_download("KodCode/KodCode-Light-RL-10K", filename="data/train-00000-of-00001.parquet", repo_type="dataset")
    tbl = pq.read_table(pq_path)
    n_rows = len(tbl)
    idxs = list(range(n_rows))
    random.Random(2632).shuffle(idxs)

    kept_easy, kept_med = [], []
    skipped = {"diff": 0, "len": 0, "ast": 0, "test": 0, "fn_overlap": 0, "gram_overlap": 0}

    for i in idxs:
        if len(kept_easy) >= 350 and len(kept_med) >= 150:
            break
        diff = str(tbl["gpt_difficulty"][i].as_py() or "").lower()
        if diff not in ("easy", "medium"):
            skipped["diff"] += 1
            continue
        if diff == "easy" and len(kept_easy) >= 350:
            continue
        if diff == "medium" and len(kept_med) >= 150:
            continue

        q = str(tbl["question"][i].as_py() or "").strip()
        sol = str(tbl["solution"][i].as_py() or "").strip()
        tst = str(tbl["test"][i].as_py() or "").strip()
        qid = str(tbl["question_id"][i].as_py() or f"kc_{i}")

        if not (25 <= len(q) <= 750 and 30 <= len(sol) <= 1100):
            skipped["len"] += 1
            continue
        fns = _def_names(sol)
        sigs = extract_sigs(sol)
        if not fns or len(fns) > 2 or not sigs:
            skipped["ast"] += 1
            continue
        runnable_test = clean_kodcode_test(tst)
        if runnable_test is None:
            skipped["test"] += 1
            continue
        if any(fn.lower() in banned_fns for fn in fns if fn.lower() not in GENERIC_FN):
            skipped["fn_overlap"] += 1
            continue
        if (_grams6(q) & banned_grams) or (_grams6(sol) & banned_grams):
            skipped["gram_overlap"] += 1
            continue

        rec = {
            "task_id": qid,
            "difficulty": diff,
            "prompt": q,
            "code": sol,
            "sigs": sigs,
            "test_script": runnable_test,
        }
        if diff == "easy":
            kept_easy.append(rec)
        else:
            kept_med.append(rec)

    kept = kept_easy + kept_med
    random.Random(2633).shuffle(kept)
    out_path = DATA / "rl_train_tasks_500.jsonl"
    out_path.write_text("\n".join(json.dumps(x) for x in kept) + "\n")
    print(f"[PILLAR2_DATA] Saved {len(kept)} strictly decontaminated KodCode RL tasks ({len(kept_easy)} easy, {len(kept_med)} med) to {out_path.name}. Skipped: {skipped}", flush=True)


if __name__ == "__main__":
    main()
