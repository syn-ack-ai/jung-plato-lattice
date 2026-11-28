"""Build the Never-Scored Executable Python `pass@1` Vault (`1,000` tasks) & Dev Split (`200` tasks)
for `prereg_missing_part.md` (All 8 Referee Amendments Integrated!).

Guarantees:
  1. Pinned upstream revision: `KodCode/KodCode-V1` commit `97d81f0695ddd7c5c02bfe16436db9a17a4a21e5`.
  2. Strict zero-leakage blocklist (qid, non-generic `def`, 8/10/13-grams) against:
       - HumanEval (164), MBPP Sanitized (427), Exp 258 (2,400), Pillar 2 RL (500),
       - ALL 3 Pillar 3 Scale-Up splits (`scaleup_train_48000`, `fresh_code_val_500`, `fresh_code_vault_1000`).
  3. Exact Near-Duplicate Audit against EVERY item in `scaleup_train_48000`:
       - Exact max token-Jaccard similarity over all 48,000 training items
       - Exact max normalized edit similarity (`SequenceMatcher.ratio()`) over top-20 Jaccard neighbors
       - Pre-stated drop thresholds: drop if `max_token_jaccard >= 0.50` OR `max_norm_edit_sim >= 0.60`!
       - Persists full audit report (`exec_vault_neardup_audit.json`).
  4. Real OS Sandbox Verification (`bwrap --unshare-all` + `prlimit` + cryptographic pass sentinel):
       - Verifies 1,000/1,000 vault and 200/200 dev canonical solutions pass their unit tests inside
         the real `bwrap` sandbox (matching `eval_rigorous.py`).
  5. Retains qualifying tasks from the initial 250-task subset tagged with `in_initial_250: true`.
"""
import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import difflib
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import secrets
import shutil
import subprocess
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=SyntaxWarning)

from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)
EXP258_DATA = ROOT.parent / "exp258_code_lattice" / "data"

KODCODE_REVISION = "97d81f0695ddd7c5c02bfe16436db9a17a4a21e5"
GENERIC_FN = {
    "main", "solve", "helper", "func", "foo", "bar", "test", "f", "g", "run",
    "solution", "compute", "process", "check", "calculate", "get_result",
}
SEED = 2689
N_VAULT = 1000
N_DEV = 200
MAX_JACCARD_THRESH = 0.50
MAX_EDIT_THRESH = 0.60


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


# Real OS Sandbox (`bwrap --unshare-all` + `prlimit`, matching eval_rigorous.py!)
_SANDBOX_BASE_CMD = None


def _sandbox_cmd():
    bwrap = shutil.which("bwrap")
    prlimit = shutil.which("prlimit")
    if not bwrap:
        raise RuntimeError("bwrap is required for OS-isolated verification but was not found on PATH.")
    py_prefix = str(Path(sys.prefix).resolve())
    py_rel = str(Path(sys.executable).resolve().relative_to(Path(py_prefix)))
    cmd = [
        bwrap, "--unshare-all",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/lib", "/lib",
        "--ro-bind", "/bin", "/bin",
    ]
    if Path("/lib64").exists():
        cmd.extend(["--ro-bind", "/lib64", "/lib64"])
    cmd.extend([
        "--ro-bind", py_prefix, "/opt/py",
        "--tmpfs", "/tmp",
        "--proc", "/proc",
        "--dev", "/dev",
        "--chdir", "/tmp",
        "--die-with-parent",
        "--",
    ])
    if prlimit:
        cmd.extend([prlimit, "--as=536870912", "--cpu=3", "--fsize=1048576", "--"])
    cmd.extend([f"/opt/py/{py_rel}", "-I", "-S", "-c"])
    return cmd


def verify_canonical_passes_bwrap(code: str, test_code: str) -> bool:
    """Verify canonical solution passes its unit tests inside `bwrap --unshare-all` + `prlimit`."""
    global _SANDBOX_BASE_CMD
    if _SANDBOX_BASE_CMD is None:
        _SANDBOX_BASE_CMD = _sandbox_cmd()
    if not test_code or "def test_" not in test_code:
        return False
    sentinel = f"__BWRAP_OK_{secrets.token_hex(8)}__"
    # Write solution.py inside sandbox's ephemeral /tmp, import and execute all test_* callables!
    script = (
        "import sys, pathlib\n"
        f"pathlib.Path('/tmp/solution.py').write_text({code!r}, encoding='utf-8')\n"
        "sys.path.insert(0, '/tmp')\n"
        f"exec(compile({test_code!r}, 'test_solution.py', 'exec'), globals())\n"
        "for _k, _v in list(globals().items()):\n"
        "    if _k.startswith('test_') and callable(_v):\n"
        "        _v()\n"
        f"print({sentinel!r})\n"
    )
    try:
        cp = subprocess.run([*_SANDBOX_BASE_CMD, script], capture_output=True, text=True, timeout=4.0)
        return cp.returncode == 0 and sentinel in cp.stdout
    except Exception:
        return False


class TrainNearDupIndex:
    """Exact token-Jaccard + top-20 normalized edit similarity auditor over all 48,000 train items."""
    def __init__(self, train_jsonl: Path):
        t0 = time.time()
        self.texts = []
        self.tok_lens = []
        inv = defaultdict(list)
        for idx, line in enumerate(open(train_jsonl, encoding="utf-8")):
            if not line.strip():
                continue
            r = json.loads(line)
            txt = f"{r['instruction']}\n{r['code']}"
            toks = set(_words(txt))
            self.texts.append(txt[:1600])
            self.tok_lens.append(len(toks))
            for tok in toks:
                inv[tok].append(idx)
        self.N = len(self.texts)
        self.tok_lens_arr = np.array(self.tok_lens, dtype=np.int32)
        # Convert postings to compact int32 numpy arrays for ultra-fast vectorized overlap counting
        self.inv = {k: np.array(v, dtype=np.int32) for k, v in inv.items()}
        print(f"[NEARDUP] Indexed {self.N:,} train items ({len(self.inv):,} unique tokens) in {time.time()-t0:.1f}s", flush=True)

    def max_similarity(self, prompt: str, code: str):
        txt = f"{prompt}\n{code}"
        toks = set(_words(txt))
        n_q = len(toks)
        if n_q == 0:
            return 0.0, 0.0
        inter = np.zeros(self.N, dtype=np.int32)
        for tok in toks:
            arr = self.inv.get(tok)
            if arr is not None:
                inter[arr] += 1
        union = self.tok_lens_arr + n_q - inter
        jacc = inter / np.maximum(1, union)
        top_k = np.argpartition(jacc, -20)[-20:]
        max_jacc = float(jacc[top_k].max())
        q_clip = txt[:1600]
        max_edit = 0.0
        for ti in top_k:
            if jacc[ti] < 0.10:
                continue
            # Fast upper bound check before exact SequenceMatcher.ratio()
            sm = difflib.SequenceMatcher(None, q_clip, self.texts[int(ti)], autojunk=False)
            if sm.quick_ratio() > max_edit:
                r = sm.ratio()
                if r > max_edit:
                    max_edit = r
        return round(max_jacc, 5), round(max_edit, 5)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    t0 = time.time()
    # Ensure bwrap works before scanning anything!
    assert verify_canonical_passes_bwrap("def add(a, b): return a + b", "from solution import add\ndef test_a(): assert add(1,2)==3"), "bwrap sanity check FAILED!"
    print("[BWRAP] Verified real OS sandbox (bwrap --unshare-all + prlimit) OK!", flush=True)

    # Preserve task_ids from initial 250-task vault if present (tagged with in_initial_250)
    init250_ids = set()
    p_init250 = DATA / "fresh_exec_pass1_vault_250.jsonl"
    if p_init250.exists():
        for l in open(p_init250, encoding="utf-8"):
            if l.strip():
                init250_ids.add(json.loads(l)["task_id"])

    banned_qids, banned_fns, banned_grams = set(), set(), set()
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

    neardup = TrainNearDupIndex(DATA / "scaleup_train_48000.jsonl")
    print(f"[EXEC_VAULT] Blocklist: {len(banned_qids)} qids, {len(banned_fns)} fns, {len(banned_grams)} grams.", flush=True)

    shards = [f"data/train-{i:05d}-of-00015.parquet" for i in range(15)]
    rng = random.Random(SEED)
    rng.shuffle(shards)
    cols = ["question_id", "subset", "question", "solution", "test", "benchmark_similarity", "filter_reason"]

    # Collect clean non-duplicate candidates in batches, run bwrap verification in parallel!
    verified = []
    seen_fn = set()
    neardup_dropped = 0
    bwrap_failed = 0
    target_total = N_VAULT + N_DEV

    with ThreadPoolExecutor(max_workers=8) as pool:
        for sh in shards:
            if len(verified) >= target_total:
                break
            pq_path = hf_hub_download(repo_id="KodCode/KodCode-V1", filename=sh, repo_type="dataset", revision=KODCODE_REVISION)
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

            # Pre-filter batch for parallel bwrap execution
            cand_batch = []
            for i in idxs:
                if len(verified) + len(cand_batch) >= target_total + 120:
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
                # Near-duplicate audit against all 48,000 train items!
                mj, me = neardup.max_similarity(ins, code)
                if mj >= MAX_JACCARD_THRESH or me >= MAX_EDIT_THRESH:
                    neardup_dropped += 1
                    continue
                banned_qids.add(qid)
                if fn0 not in GENERIC_FN: seen_fn.add(fn0)
                banned_grams |= _grams(ins, 13) | _grams(code, 13)
                cand_batch.append({
                    "task_id": qid, "subset": str(subs[i] or ""), "entry_point": fns[0],
                    "prompt": ins, "canonical_solution": code, "test": tst,
                    "in_initial_250": bool(qid in init250_ids),
                    "max_train_token_jaccard": mj, "max_train_norm_edit_sim": me,
                })

            if not cand_batch:
                continue
            oks = list(pool.map(lambda r: verify_canonical_passes_bwrap(r["canonical_solution"], r["test"]), cand_batch))
            for r, ok in zip(cand_batch, oks):
                if ok:
                    if len(verified) < target_total:
                        verified.append(r)
                else:
                    bwrap_failed += 1
            print(
                f"[EXEC_VAULT] Verified inside bwrap: {len(verified)}/{target_total} "
                f"(neardup_dropped={neardup_dropped}, bwrap_failed={bwrap_failed}, {time.time()-t0:.1f}s)",
                flush=True,
            )

    assert len(verified) == target_total, f"Only {len(verified)} verified tasks (need {target_total})!"
    # Place any retained initial-250 tasks into vault_1000 cleanly, then fill remainder uniformly
    init_kept = [r for r in verified if r["in_initial_250"]]
    others = [r for r in verified if not r["in_initial_250"]]
    rng.shuffle(others)
    vault_tasks = (init_kept + others)[:N_VAULT]
    dev_tasks = (init_kept + others)[N_VAULT : N_VAULT + N_DEV]
    rng.shuffle(vault_tasks)
    rng.shuffle(dev_tasks)

    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_dataset": "KodCode/KodCode-V1",
        "source_revision": KODCODE_REVISION,
        "archive_note": (
            "Stored locally in experiment workspace during active runs (excluded from Git to stay <2MB); "
            "to be archived as an immutable dataset release alongside the v4 paper and reproducible "
            "bit-for-bit from pinned KodCode/KodCode-V1 revision 97d81f0695ddd7c5c02bfe16436db9a17a4a21e5."
        ),
        "sandbox": "bwrap --unshare-all + prlimit (--as=512MB, --cpu=3s, --fsize=1MB) + cryptographic sentinel",
        "neardup_drop_thresholds": {"max_token_jaccard_lt": MAX_JACCARD_THRESH, "max_norm_edit_sim_lt": MAX_EDIT_THRESH},
        "neardup_dropped_count": neardup_dropped,
        "bwrap_failed_count": bwrap_failed,
        "seed": SEED,
        "splits": {},
    }
    audit = {
        "source_revision": KODCODE_REVISION,
        "compared_against": "scaleup_train_48000.jsonl (48,000 items)",
        "drop_thresholds": {"max_token_jaccard_lt": MAX_JACCARD_THRESH, "max_norm_edit_sim_lt": MAX_EDIT_THRESH},
        "candidates_dropped_for_neardup": neardup_dropped,
        "splits": {},
    }

    for name, rows in (("fresh_exec_pass1_vault_1000", vault_tasks), ("fresh_exec_dev_200", dev_tasks)):
        p = DATA / f"{name}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        jaccs = np.array([r["max_train_token_jaccard"] for r in rows], dtype=np.float64)
        edits = np.array([r["max_train_norm_edit_sim"] for r in rows], dtype=np.float64)
        manifest["splits"][name] = {
            "filename": p.name, "n_tasks": len(rows),
            "n_from_initial_250": int(sum(1 for r in rows if r["in_initial_250"])),
            "canonical_verified_bwrap_pass_rate": 1.0,
            "sha256": file_sha256(p), "size_bytes": p.stat().st_size,
        }
        audit["splits"][name] = {
            "n_tasks": len(rows),
            "token_jaccard_summary": {
                "max": round(float(jaccs.max()), 5), "p99": round(float(np.percentile(jaccs, 99)), 5),
                "p95": round(float(np.percentile(jaccs, 95)), 5), "median": round(float(np.median(jaccs)), 5),
                "mean": round(float(jaccs.mean()), 5),
            },
            "norm_edit_sim_summary": {
                "max": round(float(edits.max()), 5), "p99": round(float(np.percentile(edits, 99)), 5),
                "p95": round(float(np.percentile(edits, 95)), 5), "median": round(float(np.median(edits)), 5),
                "mean": round(float(edits.mean()), 5),
            },
            "per_task_max": [
                {"task_id": r["task_id"], "jacc": r["max_train_token_jaccard"], "edit": r["max_train_norm_edit_sim"]}
                for r in rows
            ],
        }
        print(
            f"[SAVED] {p.name}: {len(rows)} tasks (init250={manifest['splits'][name]['n_from_initial_250']}) | "
            f"max_jacc={jaccs.max():.4f} max_edit={edits.max():.4f} | sha256={manifest['splits'][name]['sha256'][:16]}...",
            flush=True,
        )

    (DATA / "exec_vault_hashes.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (DATA / "exec_vault_neardup_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[EXEC_VAULT] ALL DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
