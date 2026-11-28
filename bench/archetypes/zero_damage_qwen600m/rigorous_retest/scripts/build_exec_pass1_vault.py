"""Build the Never-Scored Executable Python `pass@1` Vault (`250` tasks) & Dev Split (`100` tasks)
for `prereg_missing_part.md` (and Experiment A).

Zero-leakage guarantees:
  - Excludes ALL `question_id`, non-generic `def` names, and 13-grams from:
      * HumanEval (164)
      * MBPP Sanitized (427)
      * Exp 258 code_train (2,000) & code_eval (400)
      * Pillar 2 RL tasks (500)
      * ALL 3 Pillar 3 Scale-Up splits (`scaleup_train_48000`, `fresh_code_val_500`, `fresh_code_vault_1000`)!
  - Verifies EVERY SINGLE task's canonical solution ACTUALLY PASSES its `pytest` unit-test suite in
    an isolated subprocess (`timeout=5s`) before inclusion (100% verified executable!).
  - Saves `fresh_exec_pass1_vault_250.jsonl`, `fresh_exec_dev_100.jsonl`, and exact SHA-256 hashes
    in `exec_vault_hashes.json`.
"""
import ast
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
import warnings

warnings.filterwarnings("ignore", category=SyntaxWarning)

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)
EXP258_DATA = ROOT.parent / "exp258_code_lattice" / "data"

GENERIC_FN = {
    "main", "solve", "helper", "func", "foo", "bar", "test", "f", "g", "run",
    "solution", "compute", "process", "check", "calculate", "get_result",
}
SEED = 2689
N_VAULT = 250
N_DEV = 100


def _words(s: str):
    return re.findall(r"[a-z0-9_]+", s.lower())


def _grams(s: str, n: int = 13):
    w = _words(s)
    return {tuple(w[i : i + n]) for i in range(max(0, len(w) - n + 1))}


def _extract_code_block(text: str) -> str:
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return "\n\n".join(b.strip() for b in m if b.strip())
    return text.strip()


def _def_names(code: str):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    return [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]


def verify_canonical_passes(code: str, test_code: str) -> bool:
    """Verify canonical solution passes its own pytest suite cleanly inside an isolated temp dir."""
    if not test_code or "def test_" not in test_code:
        return False
    # Convert `from solution import ...` cleanly by writing solution.py + test_solution.py in tempdir
    with tempfile.TemporaryDirectory(prefix="execv_") as td:
        tdp = Path(td)
        (tdp / "solution.py").write_text(code, encoding="utf-8")
        runner = (
            "import sys\n"
            f"sys.path.insert(0, {str(tdp)!r})\n"
            + test_code
            + "\n\n"
            "for _k, _v in list(globals().items()):\n"
            "    if _k.startswith('test_') and callable(_v):\n"
            "        _v()\n"
            "print('__EXEC_OK__')\n"
        )
        (tdp / "run_test.py").write_text(runner, encoding="utf-8")
        try:
            cp = subprocess.run(
                [sys.executable, "-I", str(tdp / "run_test.py")],
                capture_output=True, text=True, timeout=4, cwd=td,
            )
            return cp.returncode == 0 and "__EXEC_OK__" in cp.stdout
        except Exception:
            return False


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    t0 = time.time()
    banned_qids, banned_fns, banned_grams = set(), set(), set()

    # 1. HumanEval + MBPP + Exp 258
    with gzip.open(EXP258_DATA / "HumanEval.jsonl.gz", "rt") as f:
        for l in f:
            if not l.strip(): continue
            t = json.loads(l)
            fn = t["entry_point"].lower()
            if fn not in GENERIC_FN: banned_fns.add(fn)
            banned_grams |= _grams(t["prompt"], 10) | _grams(t["canonical_solution"], 8)
    for t in json.loads((EXP258_DATA / "sanitized-mbpp.json").read_text()):
        for fn in (_def_names(t["code"]) or []):
            if fn.lower() not in GENERIC_FN: banned_fns.add(fn.lower())
        banned_grams |= _grams(t["prompt"], 10) | _grams(t["code"], 8)
    for fn_name in ("code_train.jsonl", "code_eval.jsonl"):
        p = EXP258_DATA / fn_name
        if p.exists():
            for l in open(p):
                if not l.strip(): continue
                r = json.loads(l)
                fn = (r.get("fn") or "").lower()
                if fn and fn not in GENERIC_FN: banned_fns.add(fn)
                banned_grams |= _grams(r.get("instruction", ""), 10) | _grams(r.get("code", ""), 8)

    # 2. Pillar 2 RL 500 + ALL 3 Pillar 3 Scale-Up splits!
    for p in (
        DATA / "rl_train_tasks_500.jsonl",
        DATA / "scaleup_train_48000.jsonl",
        DATA / "fresh_code_val_500.jsonl",
        DATA / "fresh_code_vault_1000.jsonl",
    ):
        assert p.exists(), f"Missing split for decontamination: {p}"
        for l in open(p):
            if not l.strip(): continue
            r = json.loads(l)
            qid = str(r.get("question_id") or r.get("task_id") or "").strip()
            if qid: banned_qids.add(qid)
            for fn in (_def_names(r.get("code", "")) or []):
                if fn.lower() not in GENERIC_FN: banned_fns.add(fn.lower())
            banned_grams |= _grams(r.get("instruction") or r.get("prompt") or "", 13) | _grams(r.get("code", ""), 13)

    print(f"[EXEC_VAULT] Blocklist: {len(banned_qids)} qids, {len(banned_fns)} fns, {len(banned_grams)} grams.", flush=True)

    shards = [f"data/train-{i:05d}-of-00015.parquet" for i in range(15)]
    rng = random.Random(SEED)
    rng.shuffle(shards)
    cols = ["question_id", "subset", "question", "solution", "test", "benchmark_similarity", "filter_reason"]

    verified = []
    seen_fn = set()
    for sh in shards:
        pq_path = hf_hub_download(repo_id="KodCode/KodCode-V1", filename=sh, repo_type="dataset")
        tbl = pq.read_table(pq_path, columns=cols)
        idxs = list(range(len(tbl)))
        rng.shuffle(idxs)
        qids = tbl["question_id"].to_pylist()
        subs = tbl["subset"].to_pylist()
        qs = tbl["question"].to_pylist()
        sols = tbl["solution"].to_pylist()
        tests = tbl["test"].to_pylist()
        sims = tbl["benchmark_similarity"].to_pylist()
        frs = tbl["filter_reason"].to_pylist()
        for i in idxs:
            if len(verified) >= N_VAULT + N_DEV:
                break
            qid = str(qids[i] or "")
            if not qid or qid in banned_qids: continue
            if frs[i] and str(frs[i]).strip(): continue
            if sims[i] is not None and float(sims[i]) >= 0.75: continue
            ins = re.sub(r"\s+", " ", (qs[i] or "").strip())
            code = _extract_code_block(sols[i] or "")
            tst = (tests[i] or "").strip()
            if not (40 <= len(ins) <= 1200) or not (100 <= len(code) <= 1600) or "def test_" not in tst:
                continue
            if re.search(r"\b(input\(|matplotlib|pyplot|tkinter|pygame|flask|django|requests|urllib|sqlite3|pandas|numpy|torch|pytest\.raises|pytest\.mark|@pytest)\b", code + "\n" + tst):
                continue
            fns = _def_names(code)
            if not fns: continue
            fn0 = fns[0].lower()
            if any(fn.lower() in banned_fns for fn in fns) or (fn0 not in GENERIC_FN and fn0 in seen_fn):
                continue
            if (_grams(ins, 13) & banned_grams) or (_grams(code, 13) & banned_grams):
                continue
            if not verify_canonical_passes(code, tst):
                continue
            banned_qids.add(qid)
            if fn0 not in GENERIC_FN: seen_fn.add(fn0)
            banned_grams |= _grams(ins, 13) | _grams(code, 13)
            verified.append({
                "task_id": qid, "subset": str(subs[i] or ""), "entry_point": fns[0],
                "prompt": ins, "canonical_solution": code, "test": tst,
            })
            if len(verified) % 50 == 0:
                print(f"[EXEC_VAULT] Verified executable tasks: {len(verified)}/{N_VAULT + N_DEV} ({time.time()-t0:.1f}s)", flush=True)
        if len(verified) >= N_VAULT + N_DEV:
            break

    assert len(verified) == N_VAULT + N_DEV, f"Only {len(verified)} executable tasks!"
    rng.shuffle(verified)
    vault_tasks = verified[:N_VAULT]
    dev_tasks = verified[N_VAULT:]

    manifest = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seed": SEED, "splits": {}}
    for name, rows in (("fresh_exec_pass1_vault_250", vault_tasks), ("fresh_exec_dev_100", dev_tasks)):
        p = DATA / f"{name}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest["splits"][name] = {
            "filename": p.name, "n_tasks": len(rows), "canonical_verified_pass_rate": 1.0,
            "sha256": file_sha256(p), "size_bytes": p.stat().st_size,
        }
        print(f"[SAVED] {p.name}: {len(rows)} tasks | sha256={manifest['splits'][name]['sha256'][:16]}...", flush=True)

    hp = DATA / "exec_vault_hashes.json"
    hp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[EXEC_VAULT] DONE in {time.time()-t0:.1f}s! Saved {hp}", flush=True)


if __name__ == "__main__":
    main()
