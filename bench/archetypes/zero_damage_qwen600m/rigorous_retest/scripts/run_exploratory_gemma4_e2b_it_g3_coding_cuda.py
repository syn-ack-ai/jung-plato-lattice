#!/usr/bin/env python3
"""Phase G3: One-shot real coding tests (CRUXEval-O 800, HumanEval 164, MBPP full/test 500).

Implements AUTHOR'S NOTE 2026-12-07 21:30 PT (`G3`) per held 09:35 PT / 15:27 PT protocol:
  - Strict dreamer Linux-only sandbox (`platform.system() == "Linux"` asserted — NEVER executes
    model-written code on macOS). CRUXEval-O NEVER runs model code (safe `ast.literal_eval` only).
  - Arms & seeds (explicitly pre-registered):
      1. `untouched`: google/gemma-4-E2B-it@4adf15748de9e1a0097b6274cee9c15836c41c37
      2. `UNION6_BROAD` (primary candidate selected by 21:30 PT rule: 0 missed cost bars at b458bca;
         2x trainable params = 3,932,160, capability candidate — NO matched 6-head control yet):
           * CRUXEval-O (800): all 3 seeds (101, 102, 103), always.
           * HumanEval (164) & MBPP test (500): seed 101 first; auto-adds seeds 102 & 103 if
             |diff_s101| >= 0.02 (2.0 pts) OR 95% paired bootstrap CI excludes 0.
      3. `TESTC_KFAC` (reference arm, 8e0bf4d; has matched control `CTRL_TESTC_KFAC`):
           * CRUXEval-O (800): all 3 seeds (101, 102, 103), always.
           * HumanEval (164) & MBPP test (500): seed 101 first; auto-adds seeds 102 & 103 if
             |diff_s101| >= 0.02 OR 95% CI excludes 0.
           * If `TESTC_KFAC` satisfies (ci95_lo > 0 and all ran seeds > untouched) on any test,
             automatically evaluates `CTRL_TESTC_KFAC` on that test's matching seeds to check the
             control clause of `HELPED`.
      4. `S_HEAD_TOP3` `s101` (1-seed reference only, 3002729) on all 3 tests.
  - One fixed prompt template per test, hashed (SHA-256) before any scoring; Turn-1 compatible
    with Phase G3b (MBPP shows task text + 1 visible assert `test_list[0]`).
  - Greedy decoding (`do_sample=False`, chat template `enable_thinking=False`), `max_new_tokens`:
    CRUXEval-O = 128 (max GT output = 45 toks), HumanEval = 512, MBPP = 512.
  - Reports paired per-problem counts (`both_right`, `fixed`, `broken`, `both_wrong`), exact
    two-sided McNemar p, paired bootstrap 95% CI (10,000 reps, disjoint boot_seed = 20262701),
    minimum detectable change (exact McNemar alpha=0.05 & 80%-power MDE + SE-based MDE),
    failure-class breakdowns, and locked readings (`HELPED` / `HURT` / `NO_CHANGE`; notes
    `PROVISIONAL_HELPED_NO_MATCHED_CTRL` if `UNION6_BROAD` clears CI>0 & all-seeds>0 without a
    matched 6-head control).
  - Scores blind 21:30 PT referee predictions on primary candidate `UNION6_BROAD`:
      * CRUXEval-O: +2 to +6 pts over untouched (+0.02 <= diff <= +0.06)
      * HumanEval pass@1: within +/- 2 pts (|diff| <= 0.02)
      * MBPP pass@1: within +/- 2 pts (|diff| <= 0.02)
  - ZERO raw prompt, reply text, or model-written code stored (`zero_text_stored = true`).
  - Zero paper/ edits. Exploratory coding test only.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import gc
import hashlib
import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import run_exploratory_gap_census_and_teacher_aim_cuda as gc_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g1_find_cuda as g1_mod  # noqa: E402
import run_exploratory_gemma4_e2b_it_g2_step2_train_cuda as old_s2  # noqa: E402
import run_exploratory_gemma4_e2b_repair_pilot_cuda as gp_mod  # noqa: E402

REV_E2B_IT = g1_mod.REV_E2B_IT
PAD_ID = int(g1_mod.PAD_ID)
EOS_IDS = tuple(int(x) for x in g1_mod.EOS_IDS)
ALL_TOUCHED_LAYERS = (15, 24, 27, 29)
SEEDS_3 = (101, 102, 103)

# Disjoint bootstrap seed strictly above UNION6_BROAD (20262700)
SEED_G3_BOOT = 20262701
N_BOOT = 10000
ESCALATE_ABS_DIFF = 0.02

CRUX_MAX_NEW = 128
CODE_MAX_NEW = 512
SANDBOX_TIMEOUT_SEC = 5.0
SANDBOX_WORKERS = 4
SANDBOX_MEM_BYTES = 1024 * 1024 * 1024  # 1 GiB virtual memory cap per child
SANDBOX_FSIZE_BYTES = 8 * 1024 * 1024   # 8 MiB file write cap

REV_CRUXEVAL = "b96af0450242eb4da433032b90998f25588a5d0f"
REV_HUMANEVAL = "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544"
REV_MBPP = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"

EXPECTED_CRUX_SHA = "8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96"
EXPECTED_HE_SHA = "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6"
EXPECTED_MBPP_SHA = "566fd53060ffba5766dace1d1e2f4c38906781526de222b0dfbdbc325b696c77"

EXPECTED_UNION6_BROAD_REP_SHA = "0ad7ba2824814cd2f7ead46f66c2fa03ebb67687527959117f06d00b95527fba"
EXPECTED_TESTC_REP_SHA = "035559f2b4b9365f2c941984f0a90b9a97392723f1cf69355424c721b7cc8c44"
EXPECTED_SHEAD_ARM_REP_SHA = "42b6c733352c3986ab0ea44b8b07f2b5de7df1dd891db0e690e70e27ea464375"

# Fixed prompt templates (hashed before any scoring; Turn-1 compatible with Phase G3b)
TMPL_CRUXEVAL = (
    "You are given a Python function and a call to it. Predict the exact return value of the call.\n"
    "Reply with ONLY the Python literal return value inside a single [ANSWER]...[/ANSWER] tag and nothing else.\n\n"
    "```python\n{code}\nassert f({input}) == ??\n```"
)

TMPL_HUMANEVAL = (
    "Complete the following Python function. Return ONLY the complete Python code inside a single "
    "```python ... ``` code block, with no explanations or tests.\n\n"
    "```python\n{prompt}\n```"
)

TMPL_MBPP = (
    "Write a Python function to solve the following task. Make sure it passes the example test below. "
    "Return ONLY the complete Python code inside a single ```python ... ``` code block, with no explanations or extra tests.\n\n"
    "Task: {text}\n"
    "Example test:\n"
    "```python\n{example_test}\n```"
)

# Defensive in-process wrapper run inside an isolated fresh Linux subprocess with rlimits & stripped env.
# Blocks networking and subprocess spawning even when unprivileged user namespaces are unavailable.
SANDBOX_GUARD_HEADER = """
import builtins as _b, resource as _res, sys as _sys
try:
    _res.setrlimit(_res.RLIMIT_CPU, (5, 5))
    _res.setrlimit(_res.RLIMIT_FSIZE, (8 * 1024 * 1024, 8 * 1024 * 1024))
    _res.setrlimit(_res.RLIMIT_AS, (1024 * 1024 * 1024, 1024 * 1024 * 1024))
except Exception:
    pass
_sys.setrecursionlimit(2000)
import socket as _sock
def _deny(*a, **k):
    raise PermissionError("sandbox_blocked")
_sock.socket = _deny
_sock.create_connection = _deny
import os as _os
for _fn in ("system", "popen", "fork", "forkpty", "kill", "killpg", "execv", "execve", "execl", "execlp", "execvp", "execvpe", "spawnl", "spawnv", "remove", "unlink", "rmdir"):
    if hasattr(_os, _fn):
        setattr(_os, _fn, _deny)
_orig_import = _b.__import__
_BLOCKED_MODS = frozenset({"subprocess", "urllib", "http", "ftplib", "smtplib", "telnetlib", "xmlrpc", "ctypes", "multiprocessing", "webbrowser", "shutil", "requests"})
def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = str(name).split(".")[0]
    if root in _BLOCKED_MODS:
        raise PermissionError(f"sandbox_blocked_import:{root}")
    return _orig_import(name, globals, locals, fromlist, level)
_b.__import__ = _safe_import
del _b, _res, _sys, _sock, _os, _fn
"""


def default_v4_dir() -> Path:
    return SCRIPT_DIR.parent / "v4_reasoning_unlock"


def default_out_dir() -> Path:
    return Path.home() / "systemone/saved_livesync_ckpts/gemma4_e2b_it_g3_coding"


def default_report_path() -> Path:
    return default_v4_dir() / "exploratory_gemma4_e2b_it_g3_coding_report.json"


def dataset_paths() -> dict[str, Path]:
    hub = Path.home() / ".cache/huggingface/hub"
    return {
        "cruxeval": hub / f"datasets--cruxeval-org--cruxeval/snapshots/{REV_CRUXEVAL}/test.jsonl",
        "humaneval": hub / f"datasets--openai--openai_humaneval/snapshots/{REV_HUMANEVAL}/openai_humaneval/test-00000-of-00001.parquet",
        "mbpp": hub / f"datasets--google-research-datasets--mbpp/snapshots/{REV_MBPP}/full/test-00000-of-00001.parquet",
    }


def prompt_template_hashes() -> dict[str, str]:
    return {
        "cruxeval_o": hashlib.sha256(TMPL_CRUXEVAL.encode("utf-8")).hexdigest(),
        "humaneval": hashlib.sha256(TMPL_HUMANEVAL.encode("utf-8")).hexdigest(),
        "mbpp_full_test": hashlib.sha256(TMPL_MBPP.encode("utf-8")).hexdigest(),
    }


def load_datasets() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    import pyarrow.parquet as pq

    dp = dataset_paths()
    shas = {k: old_s2.sha256_file(p) for k, p in dp.items()}
    assert shas["cruxeval"] == EXPECTED_CRUX_SHA, shas
    assert shas["humaneval"] == EXPECTED_HE_SHA, shas
    assert shas["mbpp"] == EXPECTED_MBPP_SHA, shas
    cx = [json.loads(l) for l in dp["cruxeval"].read_text(encoding="utf-8").splitlines() if l.strip()]
    he = pq.read_table(dp["humaneval"]).to_pylist()
    mb = pq.read_table(dp["mbpp"]).to_pylist()
    assert len(cx) == 800 and len(he) == 164 and len(mb) == 500
    return cx, he, mb, shas


def safe_literal_equal(a: Any, b: Any) -> bool:
    """Recursive type-exact equality for Python AST literals (bool != int, tuple != list, exact float/nan)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return a == b
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(safe_literal_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, set):
        if len(a) != len(b):
            return False
        bl = list(b)
        used = [False] * len(bl)
        for x in a:
            found = False
            for j, y in enumerate(bl):
                if not used[j] and safe_literal_equal(x, y):
                    used[j] = True
                    found = True
                    break
            if not found:
                return False
        return True
    if isinstance(a, dict):
        if len(a) != len(b):
            return False
        b_items = list(b.items())
        used = [False] * len(b_items)
        for ak, av in a.items():
            found = False
            for j, (bk, bv) in enumerate(b_items):
                if not used[j] and safe_literal_equal(ak, bk) and safe_literal_equal(av, bv):
                    used[j] = True
                    found = True
                    break
            if not found:
                return False
        return True
    return bool(a == b)


def _try_ast_eval(s: str) -> tuple[bool, Any]:
    s = s.strip()
    if not s:
        return False, None
    # Strip trailing semicolon or inline "assert f(...) ==" prefix if echoed
    if "==" in s and s.lstrip().startswith("assert "):
        s = s.split("==", 1)[1].strip()
    if s.startswith("`") and s.endswith("`") and s.count("`") == 2:
        s = s[1:-1].strip()
    try:
        return True, ast.literal_eval(s)
    except Exception:
        return False, None


def extract_and_score_cruxeval(reply: str, gold_output_str: str) -> tuple[bool, str, str]:
    """Safe ast.literal_eval-only scorer (NEVER calls eval/exec!). Returns (passed, fail_class, parse_src)."""
    gold_val = ast.literal_eval(gold_output_str)
    txt = reply.strip()
    # 1. Explicit [ANSWER]...[/ANSWER] tag (last match if repeated)
    tags = re.findall(r"\[ANSWER\](.*?)\[/ANSWER\]", txt, flags=re.DOTALL | re.IGNORECASE)
    if tags:
        cand = tags[-1].strip()
        # Strip optional fenced block inside tag
        fm = re.search(r"```(?:python|py)?\s*\n?(.*?)```", cand, flags=re.DOTALL | re.IGNORECASE)
        if fm:
            cand = fm.group(1).strip()
        ok, val = _try_ast_eval(cand)
        if ok:
            good = safe_literal_equal(val, gold_val)
            return good, ("ok" if good else "wrong_value"), "tag"
        return False, "unparseable", "tag_unparseable"
    # 2. Unclosed [ANSWER] tag
    um = re.search(r"\[ANSWER\](.*)$", txt, flags=re.DOTALL | re.IGNORECASE)
    if um:
        ok, val = _try_ast_eval(um.group(1).strip().splitlines()[0] if um.group(1).strip() else "")
        if ok:
            good = safe_literal_equal(val, gold_val)
            return good, ("ok" if good else "wrong_value"), "tag_open"
    # 3. Fenced block fallback
    fms = re.findall(r"```(?:python|py)?\s*\n?(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    if fms:
        ok, val = _try_ast_eval(fms[-1].strip())
        if ok:
            good = safe_literal_equal(val, gold_val)
            return good, ("ok" if good else "wrong_value"), "fence"
    # 4. Last non-empty line fallback
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if lines:
        ok, val = _try_ast_eval(lines[-1])
        if ok:
            good = safe_literal_equal(val, gold_val)
            return good, ("ok" if good else "wrong_value"), "last_line"
    return False, "unparseable", "unparseable"


def extract_python_code(reply: str) -> tuple[str, str]:
    """Extract first python/generic fenced code block, else raw reply. Returns (code, src)."""
    m = re.search(r"```(?:python|py)\s*\n(.*?)```", reply, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).rstrip() + "\n", "fence_py"
    m2 = re.search(r"```\s*\n(.*?)```", reply, flags=re.DOTALL)
    if m2:
        return m2.group(1).rstrip() + "\n", "fence_generic"
    # Handle truncated reply missing closing ```
    m3 = re.search(r"```(?:python|py)?\s*\n(.*)$", reply, flags=re.DOTALL | re.IGNORECASE)
    if m3:
        return m3.group(1).rstrip() + "\n", "fence_unclosed"
    return reply.strip() + "\n", "raw"


def assemble_humaneval_code(prompt: str, entry_point: str, reply: str) -> tuple[str, str]:
    """Support both complete function completions (with prompt helper/import prefix) and indented body completions."""
    code, src = extract_python_code(reply)
    if not code.strip():
        return "", "empty"
    pat = re.compile(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", flags=re.MULTILINE)
    if pat.search(code):
        # Preserve any imports/helpers appearing in `prompt` before `def entry_point(`
        pm = pat.search(prompt)
        prefix = prompt[: pm.start()] if pm else ""
        return prefix + "\n" + code, src
    # Otherwise treat as body completion for `prompt`
    lines = code.splitlines()
    first_nonempty = next((ln for ln in lines if ln.strip()), "")
    if first_nonempty and not first_nonempty.startswith((" ", "\t")):
        body = "\n".join(("    " + ln if ln.strip() else "") for ln in lines) + "\n"
    else:
        body = code
    return prompt + body, f"{src}_body"


def run_sandbox_python(code_str: str, test_str: str, timeout_sec: float = SANDBOX_TIMEOUT_SEC) -> tuple[bool, str]:
    """Execute untrusted Python strictly on Linux (dreamer) inside an isolated subprocess with rlimits & timeout."""
    assert platform.system() == "Linux", "HARD_BLOCK: model-written code may ONLY run in the dreamer Linux sandbox!"
    if not code_str.strip():
        return False, "format_empty"
    # Syntax pre-check (never executes!)
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            ast.parse(code_str)
    except SyntaxError:
        return False, "syntax"
    full_script = SANDBOX_GUARD_HEADER + "\n# --- MODEL CODE ---\n" + code_str + "\n# --- TESTS ---\n" + test_str + "\n"
    with tempfile.TemporaryDirectory(prefix="g3_sb_") as td:
        sp = Path(td) / "prog.py"
        sp.write_text(full_script, encoding="utf-8")
        env = {"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "HOME": td, "TMPDIR": td}
        bwrap_bin = "/usr/bin/bwrap"
        if Path(bwrap_bin).is_file():
            cmd = [
                bwrap_bin, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
                "--tmpfs", "/tmp", "--bind", td, "/tmp/work", "--chdir", "/tmp/work",
                "--unshare-net", "--die-with-parent",
                sys.executable, "-I", "-S", "/tmp/work/prog.py",
            ]
            env["HOME"] = "/tmp/work"; env["TMPDIR"] = "/tmp/work"
        else:
            cmd = [sys.executable, "-I", "-S", str(sp)]
        proc = subprocess.Popen(
            cmd,
            cwd=td,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            _, err = proc.communicate(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.wait()
            return False, "timeout"
        if proc.returncode == 0:
            return True, "ok"
        err_tail = (err or "").strip().splitlines()[-1] if (err or "").strip() else ""
        if "AssertionError" in err_tail:
            return False, "wrong_value"
        if "SyntaxError" in err_tail or "IndentationError" in err_tail:
            return False, "syntax"
        if "PermissionError: sandbox_blocked" in err_tail:
            return False, "sandbox_blocked"
        if "MemoryError" in err_tail or proc.returncode in (-9, -6, -11):
            return False, "oom_or_killed"
        if "RecursionError" in err_tail:
            return False, "recursion"
        if "NameError" in err_tail:
            return False, "name_error"
        return False, "runtime_error"


def eval_humaneval_sandbox(he_rows: list[dict[str, Any]], replies: list[str], workers: int = SANDBOX_WORKERS) -> tuple[np.ndarray, dict[str, int], dict[str, int]]:
    assert len(he_rows) == len(replies)
    tasks = []
    src_cnt: dict[str, int] = {}
    for row, rep in zip(he_rows, replies):
        code, src = assemble_humaneval_code(row["prompt"], row["entry_point"], rep)
        src_cnt[src] = src_cnt.get(src, 0) + 1
        test_code = row["test"] + f"\ncheck({row['entry_point']})\n"
        tasks.append((code, test_code))
    ok_arr = np.zeros(len(tasks), dtype=np.int8)
    fc_cnt: dict[str, int] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_sandbox_python, c, t) for c, t in tasks]
        for i, f in enumerate(futs):
            ok, fc = f.result()
            ok_arr[i] = 1 if ok else 0
            fc_cnt[fc] = fc_cnt.get(fc, 0) + 1
    return ok_arr, fc_cnt, src_cnt


def eval_mbpp_sandbox(mb_rows: list[dict[str, Any]], replies: list[str], workers: int = SANDBOX_WORKERS) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int], dict[str, int]]:
    """Returns (all3_ok, vis1_ok, hid2_ok, fail_classes, src_counts). Note all3_ok is official pass@1."""
    assert len(mb_rows) == len(replies)
    tasks = []
    src_cnt: dict[str, int] = {}
    for row, rep in zip(mb_rows, replies):
        code, src = extract_python_code(rep)
        src_cnt[src] = src_cnt.get(src, 0) + 1
        setup = (row.get("test_setup_code") or "").strip()
        prefix = (setup + "\n") if setup else ""
        t_all = prefix + "\n".join(row["test_list"]) + "\n"
        t_vis = prefix + row["test_list"][0] + "\n"
        tasks.append((code, t_all, t_vis))
    all_ok = np.zeros(len(tasks), dtype=np.int8)
    vis_ok = np.zeros(len(tasks), dtype=np.int8)
    hid_ok = np.zeros(len(tasks), dtype=np.int8)
    fc_cnt: dict[str, int] = {}

    def _run_one(item: tuple[str, str, str]) -> tuple[bool, bool, str]:
        code, t_all, t_vis = item
        ok_a, fc_a = run_sandbox_python(code, t_all)
        if ok_a:
            return True, True, "ok"
        ok_v, _ = run_sandbox_python(code, t_vis)
        return False, ok_v, fc_a

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one, it) for it in tasks]
        for i, f in enumerate(futs):
            oa, ov, fc = f.result()
            all_ok[i] = 1 if oa else 0
            vis_ok[i] = 1 if ov else 0
            hid_ok[i] = 1 if oa else 0
            fc_cnt[fc] = fc_cnt.get(fc, 0) + 1
    return all_ok, vis_ok, hid_ok, fc_cnt, src_cnt


def exact_mcnemar_mde(n_disc: int, n_total: int) -> dict[str, Any]:
    """Smallest detectable |fixed - broken| / N given discordant count n_disc (two-sided alpha=0.05 & 80% power)."""
    if n_disc == 0:
        return {"n_disc": 0, "mcnemar_alpha05_min_abs_diff": None, "normal_alpha05_mde": 0.0, "normal_power80_mde": 0.0}
    crit_d = None
    for f in range(n_disc // 2 + 1, n_disc + 1):
        b = n_disc - f
        if float(binomtest(b, n_disc, 0.5).pvalue) < 0.05:
            crit_d = f - b
            break
    se = math.sqrt(float(n_disc)) / float(n_total)
    return {
        "n_disc": int(n_disc),
        "mcnemar_alpha05_min_net_items": crit_d,
        "mcnemar_alpha05_min_abs_diff": (round(crit_d / float(n_total), 5) if crit_d is not None else None),
        "normal_alpha05_mde": round(1.95996 * se, 5),
        "normal_power80_mde": round(2.80158 * se, 5),
    }


def paired_coding_stats(
    base_ok: np.ndarray,
    seed_oks: dict[int, np.ndarray],
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Compute exact 09:35 PT G3 paired stats: per-seed 2x2/McNemar/CI/MDE + multi-seed mean-per-problem CI."""
    b = base_ok.astype(np.float64)
    n = len(b)
    seeds_sorted = sorted(seed_oks.keys())
    per_seed: dict[str, Any] = {}
    for s in seeds_sorted:
        e = seed_oks[s].astype(np.float64)
        both_r = int(((b == 1) & (e == 1)).sum())
        fixed = int(((b == 0) & (e == 1)).sum())
        broken = int(((b == 1) & (e == 0)).sum())
        both_w = int(((b == 0) & (e == 0)).sum())
        assert both_r + fixed + broken + both_w == n
        diff_vec = e - b
        obs = float(diff_vec.mean())
        idx = rng.integers(0, n, size=(n_boot, n))
        b_means = diff_vec[idx].mean(axis=1)
        lo, hi = np.percentile(b_means, [2.5, 97.5])
        nd = fixed + broken
        p_mc = float(binomtest(min(fixed, broken), nd, 0.5).pvalue) if nd > 0 else 1.0
        per_seed[f"s{s}"] = {
            "base_acc": round(float(b.mean()), 5),
            "edit_acc": round(float(e.mean()), 5),
            "diff": round(obs, 5),
            "ci95_lo": round(float(lo), 5),
            "ci95_hi": round(float(hi), 5),
            "excludes_zero": bool(lo > 0.0 or hi < 0.0),
            "both_right": both_r, "fixed": fixed, "broken": broken, "both_wrong": both_w,
            "mcnemar_exact_p": round(p_mc, 6),
            "mde": exact_mcnemar_mde(nd, n),
        }

    # Primary G3 pooled/seed-averaged per-problem bootstrap (exact 09:35 PT rule!)
    mean_e = np.mean([seed_oks[s].astype(np.float64) for s in seeds_sorted], axis=0)
    d_avg = mean_e - b
    obs_avg = float(d_avg.mean())
    if len(seeds_sorted) == 1:
        ps0 = per_seed[f"s{seeds_sorted[0]}"]
        lo_a, hi_a = ps0["ci95_lo"], ps0["ci95_hi"]
    else:
        idx = rng.integers(0, n, size=(n_boot, n))
        bm = d_avg[idx].mean(axis=1)
        lo_a, hi_a = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
    se_avg = float(d_avg.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    sum_fixed = sum(per_seed[f"s{s}"]["fixed"] for s in seeds_sorted)
    sum_broken = sum(per_seed[f"s{s}"]["broken"] for s in seeds_sorted)
    sum_br = sum(per_seed[f"s{s}"]["both_right"] for s in seeds_sorted)
    sum_bw = sum(per_seed[f"s{s}"]["both_wrong"] for s in seeds_sorted)
    return {
        "n_problems": n,
        "seeds_evaluated": seeds_sorted,
        "base_acc": round(float(b.mean()), 5),
        "edit_acc_mean": round(float(mean_e.mean()), 5),
        "diff_mean": round(obs_avg, 5),
        "ci95_lo": round(lo_a, 5),
        "ci95_hi": round(hi_a, 5),
        "excludes_zero": bool(lo_a > 0.0 or hi_a < 0.0),
        "all_seeds_gt_untouched": bool(all(per_seed[f"s{s}"]["diff"] > 0.0 for s in seeds_sorted)),
        "all_seeds_lt_untouched": bool(all(per_seed[f"s{s}"]["diff"] < 0.0 for s in seeds_sorted)),
        "pooled_counts_across_seeds": {"both_right": sum_br, "fixed": sum_fixed, "broken": sum_broken, "both_wrong": sum_bw},
        "item_avg_direction_counts": {
            "improved_gt0": int((d_avg > 0).sum()),
            "regressed_lt0": int((d_avg < 0).sum()),
            "tied_eq0": int((d_avg == 0).sum()),
        },
        "se_paired_avg": round(se_avg, 5),
        "mde_alpha05_se": round(1.95996 * se_avg, 5),
        "mde_power80_se": round(2.80158 * se_avg, 5),
        "per_seed": per_seed,
    }


def classify_g3_reading(arm_stats: dict[str, Any], ctrl_stats: dict[str, Any] | None, has_matched_ctrl: bool) -> str:
    """Exact 09:35 PT G3 reading: HELPED / HURT / NO_CHANGE (explicitly flags missing 6-head control)."""
    lo = float(arm_stats["ci95_lo"])
    hi = float(arm_stats["ci95_hi"])
    if lo > 0.0 and arm_stats["all_seeds_gt_untouched"]:
        if not has_matched_ctrl or ctrl_stats is None:
            return "PROVISIONAL_HELPED_NO_MATCHED_CTRL"
        if float(ctrl_stats["ci95_lo"]) <= 0.0:
            return "HELPED"
        return "NO_CHANGE"
    if hi < 0.0 and arm_stats["all_seeds_lt_untouched"]:
        return "HURT"
    return "NO_CHANGE"


def score_referee_g3_2130pt(cx_diff: float, he_diff: float, mb_diff: float) -> dict[str, Any]:
    """Locked blind 21:30 PT G3 referee predictions on primary candidate UNION6_BROAD."""
    ok_cx = (0.02 - 1e-12) <= cx_diff <= (0.06 + 1e-12)
    ok_he = abs(he_diff) <= (0.02 + 1e-12)
    ok_mb = abs(mb_diff) <= (0.02 + 1e-12)
    n_hit = int(ok_cx) + int(ok_he) + int(ok_mb)
    return {
        "status": "BLIND_BEFORE_PREREG_AND_RUN",
        "authority": "AUTHOR'S NOTE 2026-12-07 21:30 PT (G3, locked at 2ce067b)",
        "primary_candidate": "UNION6_BROAD",
        "n_matched": n_hit,
        "n_total": 3,
        "overall_match": bool(n_hit == 3),
        "checks": {
            "cruxeval_o_plus2_to_plus6_pts": {"match": bool(ok_cx), "diff": round(cx_diff, 5), "band": [0.02, 0.06]},
            "humaneval_within_pm2_pts": {"match": bool(ok_he), "diff": round(he_diff, 5), "band": [-0.02, 0.02]},
            "mbpp_within_pm2_pts": {"match": bool(ok_mb), "diff": round(mb_diff, 5), "band": [-0.02, 0.02]},
        },
    }


def batch_greedy_left_pad(
    model: Any,
    gtok: Any,
    prompt_ids: list[list[int]],
    max_new_tokens: int,
    batch_size: int,
    dev: Any,
    tag: str = "",
) -> tuple[list[str], str, float]:
    """Length-sorted left-padded greedy generation returning decoded replies in ORIGINAL order + replies SHA-256."""
    import torch

    t0 = time.time()
    n = len(prompt_ids)
    order = sorted(range(n), key=lambda i: len(prompt_ids[i]))
    replies: list[str] = [""] * n
    eos_list = list(EOS_IDS)
    eos_set = set(EOS_IDS)
    tot_new_toks = 0

    with torch.inference_mode():
        for st in range(0, n, batch_size):
            b_idx = order[st : st + batch_size]
            sub = [prompt_ids[i] for i in b_idx]
            mb = len(sub)
            ml = max(len(s) for s in sub)
            inp = torch.full((mb, ml), PAD_ID, dtype=torch.long, device=dev)
            att = torch.zeros((mb, ml), dtype=torch.long, device=dev)
            for j, seq in enumerate(sub):
                L = len(seq)
                inp[j, ml - L :] = torch.tensor(seq, dtype=torch.long, device=dev)
                att[j, ml - L :] = 1
            out = model.generate(
                input_ids=inp,
                attention_mask=att,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                eos_token_id=eos_list,
                pad_token_id=PAD_ID,
                use_cache=True,
            )
            gen = out[:, ml:].cpu().tolist()
            for j, oi in enumerate(b_idx):
                toks = []
                for t in gen[j]:
                    if int(t) in eos_set:
                        break
                    toks.append(int(t))
                tot_new_toks += len(toks)
                replies[oi] = gtok.decode(toks, skip_special_tokens=True)
            del inp, att, out

    h = hashlib.sha256()
    for rp in replies:
        h.update(rp.encode("utf-8", errors="replace") + b"\x00")
    dt = round(time.time() - t0, 2)
    if tag:
        print(f"    [GEN {tag}] n={n} max_new={max_new_tokens} avg_toks={tot_new_toks/max(1,n):.1f} in {dt:.1f}s", flush=True)
    return replies, h.hexdigest(), round(tot_new_toks / max(1, n), 2)


def mode_self_test() -> None:
    assert platform.system() == "Linux", "G3 self_test must run on dreamer Linux sandbox!"
    assert SEED_G3_BOOT not in set(range(20262641, 20262701))

    # 1. Safe literal equality & CRUXEval extraction tests (incl. bool != int, tuple != list!)
    assert safe_literal_equal(True, 1) is False and safe_literal_equal(False, 0) is False
    assert safe_literal_equal((1, 2), [1, 2]) is False
    assert safe_literal_equal({"a": [1, True]}, {"a": [1, True]}) is True
    assert safe_literal_equal({"a": [1, True]}, {"a": [1, 1]}) is False
    assert extract_and_score_cruxeval("[ANSWER]'hi'[/ANSWER]", "'hi'")[0] is True
    assert extract_and_score_cruxeval("[ANSWER]1[/ANSWER]", "True")[0] is False
    assert extract_and_score_cruxeval("```python\n[1, 2, 3]\n```", "[1, 2, 3]")[0] is True
    assert extract_and_score_cruxeval("[ANSWER]__import__('os').system('echo x')[/ANSWER]", "0") == (False, "unparseable", "tag_unparseable")

    # 2. Sandbox blocks network/subprocess/timeout/syntax
    assert run_sandbox_python("import socket\nsocket.socket()", "") == (False, "sandbox_blocked")
    assert run_sandbox_python("import subprocess\nsubprocess.run(['true'])", "") == (False, "sandbox_blocked")
    assert run_sandbox_python("def f(x): return x+1", "assert f(2)==3") == (True, "ok")
    assert run_sandbox_python("def f(x): return x+2", "assert f(2)==3") == (False, "wrong_value")
    assert run_sandbox_python("def f(:", "") == (False, "syntax")
    assert run_sandbox_python("while True: pass", "", timeout_sec=0.5) == (False, "timeout")
    assert run_sandbox_python("open('/etc/g3_probe', 'w').write('x')", "")[0] is False

    # 3. Code extraction (full func vs body-only)
    pr_he = "from typing import List\n\ndef add1(xs: List[int]) -> List[int]:\n    '''doc'''\n"
    c1, _ = assemble_humaneval_code(pr_he, "add1", "```python\ndef add1(xs: List[int]) -> List[int]:\n    return [x+1 for x in xs]\n```")
    assert run_sandbox_python(c1, "assert add1([1,2])==[2,3]") == (True, "ok")
    c2, _ = assemble_humaneval_code(pr_he, "add1", "```python\n    return [x+1 for x in xs]\n```")
    assert run_sandbox_python(c2, "assert add1([1,2])==[2,3]") == (True, "ok")

    # 4. Stats, MDE, classification & 21:30 PT scorer
    rng = np.random.default_rng(123)
    b = np.array([1]*50 + [0]*50, dtype=np.int8)
    e = np.array([1]*48 + [0]*2 + [1]*15 + [0]*35, dtype=np.int8)
    st = paired_coding_stats(b, {101: e, 102: e, 103: e}, rng, n_boot=500)
    assert st["per_seed"]["s101"]["fixed"] == 15 and st["per_seed"]["s101"]["broken"] == 2
    assert classify_g3_reading(st, None, False) == "PROVISIONAL_HELPED_NO_MATCHED_CTRL"
    st_c = paired_coding_stats(b, {101: b, 102: b, 103: b}, rng, n_boot=500)
    assert classify_g3_reading(st, st_c, True) == "HELPED"
    sr = score_referee_g3_2130pt(0.035, 0.012, -0.018)
    assert sr["overall_match"] is True and sr["n_matched"] == 3
    assert score_referee_g3_2130pt(0.01, 0.01, 0.01)["n_matched"] == 2

    # 5. Load datasets, verify exact SHAs, 800/800 CRUXEval GT, + canonical pass on HumanEval (164) & MBPP (500)!
    cx, he, mb, _shas = load_datasets()
    for r in cx:
        ok, _, _ = extract_and_score_cruxeval(f"[ANSWER]{r['output']}[/ANSWER]", r["output"])
        assert ok, f"CRUXEval GT roundtrip fail on {r['id']}"
    he_ok, he_fc, _ = eval_humaneval_sandbox(he, [f"```python\n{r['canonical_solution']}\n```" for r in he], workers=8)
    mb_ok, mb_v, _, mb_fc, _ = eval_mbpp_sandbox(mb, [f"```python\n{r['code']}\n```" for r in mb], workers=8)
    print(f"  [CANONICAL CHECK] CRUXEval=800/800 | HumanEval={int(he_ok.sum())}/164 {he_fc} | MBPP={int(mb_ok.sum())}/500 {mb_fc}")
    assert int(he_ok.sum()) == 164, f"HumanEval canonical fail: {he_fc}"
    assert int(mb_ok.sum()) >= 495, f"MBPP canonical too low: {int(mb_ok.sum())}/500 {mb_fc}"

    # 6. Upstream reports & all checkpoint files exist
    v4 = default_v4_dir()
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_union6_broad_report.json") == EXPECTED_UNION6_BROAD_REP_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json") == EXPECTED_TESTC_REP_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json") == EXPECTED_SHEAD_ARM_REP_SHA
    ck = Path.home() / "systemone/saved_livesync_ckpts"
    for s in SEEDS_3:
        assert (ck / f"gemma4_e2b_it_union6_broad/delta_UNION6_BROAD_s{s}.pt").is_file()
        assert (ck / f"gemma4_e2b_it_testc_kfac/delta_TESTC_KFAC_s{s}.pt").is_file()
        assert (ck / f"gemma4_e2b_it_testc_kfac/delta_CTRL_TESTC_KFAC_s{s}.pt").is_file()
    assert (ck / "gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101.pt").is_file()

    print("SELF_TEST_OK: all 6 unit checks passed (literal_eval, sandbox isolation, extractor, stats/MDE/scorer, canonical HE/MBPP/CRUX, upstream SHAs & 10 ckpts).")


def mode_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    assert platform.system() == "Linux", "HARD_BLOCK: G3 runs ONLY on dreamer Linux sandbox!"
    assert torch.cuda.is_available()
    t0 = time.time()
    v4 = default_v4_dir()
    out_dir = default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = Path(args.report_path) if args.report_path else default_report_path()
    ck = Path.home() / "systemone/saved_livesync_ckpts"

    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_union6_broad_report.json") == EXPECTED_UNION6_BROAD_REP_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_testc_kfac_report.json") == EXPECTED_TESTC_REP_SHA
    assert old_s2.sha256_file(v4 / "exploratory_gemma4_e2b_it_shead_arm_report.json") == EXPECTED_SHEAD_ARM_REP_SHA

    cx_rows, he_rows, mb_rows, ds_shas = load_datasets()
    tmpl_shas = prompt_template_hashes()

    snap_it = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E2B-it/snapshots" / REV_E2B_IT
    gtok = AutoTokenizer.from_pretrained(str(snap_it), local_files_only=True)

    def _enc_chat(txt: str) -> list[int]:
        return gtok.encode(
            gtok.apply_chat_template([{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True, enable_thinking=False),
            add_special_tokens=False,
        )

    cx_ids = [_enc_chat(TMPL_CRUXEVAL.format(code=r["code"], input=r["input"])) for r in cx_rows]
    he_ids = [_enc_chat(TMPL_HUMANEVAL.format(prompt=r["prompt"])) for r in he_rows]
    mb_ids = [_enc_chat(TMPL_MBPP.format(text=r["text"], example_test=r["test_list"][0])) for r in mb_rows]
    prompt_hashes = {
        "cruxeval_o_ids_sha256": hashlib.sha256(json.dumps(cx_ids).encode()).hexdigest(),
        "humaneval_ids_sha256": hashlib.sha256(json.dumps(he_ids).encode()).hexdigest(),
        "mbpp_ids_sha256": hashlib.sha256(json.dumps(mb_ids).encode()).hexdigest(),
    }
    print(f"[PROMPTS HASHED] CRUX={len(cx_ids)} HE={len(he_ids)} MBPP={len(mb_ids)} tmpl_shas={ {k:v[:12] for k,v in tmpl_shas.items()} }", flush=True)

    delta_map = {
        ("UNION6_BROAD", s): ck / f"gemma4_e2b_it_union6_broad/delta_UNION6_BROAD_s{s}.pt" for s in SEEDS_3
    }
    delta_map.update({("TESTC_KFAC", s): ck / f"gemma4_e2b_it_testc_kfac/delta_TESTC_KFAC_s{s}.pt" for s in SEEDS_3})
    delta_map.update({("CTRL_TESTC_KFAC", s): ck / f"gemma4_e2b_it_testc_kfac/delta_CTRL_TESTC_KFAC_s{s}.pt" for s in SEEDS_3})
    delta_map[("S_HEAD_TOP3", 101)] = ck / "gemma4_e2b_it_shead_arm/delta_S_HEAD_TOP3_s101.pt"
    delta_shas: dict[str, str] = {}

    # Load SINGLE GPU model
    print(f"[MODEL] Loading google/gemma-4-E2B-it@{REV_E2B_IT[:12]}...", flush=True)
    model, lm, _layers, _norm, lm_head, softcap = gc_mod.load_base_model(snap_it, "gemma4")
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    gp_mod.set_gemma_attn_impl(model, "sdpa")
    dev = lm_head.weight.device
    assert abs(float(softcap) - 30.0) < 1e-6
    orig_snap = old_s2.snapshot_q_weights_any_hd(lm, ALL_TOUCHED_LAYERS)

    def _apply(arm: str, seed: int | None) -> None:
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        if arm == "untouched":
            return
        dp = delta_map[(arm, int(seed))]
        delta_shas[f"{arm}_s{seed}"] = old_s2.sha256_file(dp)
        ckpt_h = torch.load(dp, map_location="cpu", weights_only=True)["heads"]
        old_s2.apply_gemma_delta_any_hd(lm, orig_snap, dp)
        hds = [(int(h[0]), int(h[1])) for h in ckpt_h]
        iv = old_s2.verify_untargeted_rows_exact_any_hd(lm, orig_snap, hds)
        assert iv["untargeted_q_o_and_donor_k_exact_match"] is True

    # Storage for pass vectors (saved as compact int8 .npy — zero raw code/text ever stored!)
    cx_oks: dict[str, dict[int, np.ndarray]] = {}
    cx_meta: dict[str, dict[str, Any]] = {}
    he_oks: dict[str, dict[int, np.ndarray]] = {}
    he_meta: dict[str, dict[str, Any]] = {}
    mb_oks: dict[str, dict[int, np.ndarray]] = {}
    mb_meta: dict[str, dict[str, Any]] = {}

    def _run_crux(arm: str, seed: int) -> None:
        lbl = arm if arm == "untouched" else f"{arm}_s{seed}"
        _apply(arm, None if arm == "untouched" else seed)
        reps, rsha, avg_t = batch_greedy_left_pad(model, gtok, cx_ids, CRUX_MAX_NEW, 64, dev, tag=f"CRUX:{lbl}")
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        arr = np.zeros(len(cx_rows), dtype=np.int8)
        fc: dict[str, int] = {}; ps: dict[str, int] = {}
        for i, (r, rp) in enumerate(zip(cx_rows, reps)):
            ok, f_, p_ = extract_and_score_cruxeval(rp, r["output"])
            arr[i] = 1 if ok else 0
            fc[f_] = fc.get(f_, 0) + 1
            ps[p_] = ps.get(p_, 0) + 1
        del reps
        np.save(out_dir / f"ok_crux_{lbl}.npy", arr)
        cx_oks.setdefault(arm, {})[seed] = arr
        cx_meta[lbl] = {"acc": round(float(arr.mean()), 5), "n_pass": int(arr.sum()), "avg_new_toks": avg_t, "replies_sha256": rsha, "fail_classes": fc, "parse_sources": ps}
        print(f"  [CRUX {lbl:20s}] acc={arr.mean():.5f} ({int(arr.sum())}/800) unparse={fc.get('unparseable',0)} avg_tok={avg_t}", flush=True)

    def _run_he(arm: str, seed: int) -> None:
        lbl = arm if arm == "untouched" else f"{arm}_s{seed}"
        _apply(arm, None if arm == "untouched" else seed)
        reps, rsha, avg_t = batch_greedy_left_pad(model, gtok, he_ids, CODE_MAX_NEW, 32, dev, tag=f"HE:{lbl}")
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        arr, fc, ps = eval_humaneval_sandbox(he_rows, reps, workers=SANDBOX_WORKERS)
        del reps
        np.save(out_dir / f"ok_he_{lbl}.npy", arr)
        he_oks.setdefault(arm, {})[seed] = arr
        he_meta[lbl] = {"pass1": round(float(arr.mean()), 5), "n_pass": int(arr.sum()), "avg_new_toks": avg_t, "replies_sha256": rsha, "fail_classes": fc, "extract_sources": ps}
        print(f"  [HE   {lbl:20s}] pass@1={arr.mean():.5f} ({int(arr.sum())}/164) fc={fc}", flush=True)

    def _run_mbpp(arm: str, seed: int) -> None:
        lbl = arm if arm == "untouched" else f"{arm}_s{seed}"
        _apply(arm, None if arm == "untouched" else seed)
        reps, rsha, avg_t = batch_greedy_left_pad(model, gtok, mb_ids, CODE_MAX_NEW, 32, dev, tag=f"MBPP:{lbl}")
        old_s2.restore_q_weights_any_hd(lm, orig_snap)
        arr, vis, _hid, fc, ps = eval_mbpp_sandbox(mb_rows, reps, workers=SANDBOX_WORKERS)
        del reps
        np.save(out_dir / f"ok_mbpp_{lbl}.npy", arr)
        np.save(out_dir / f"ok_mbpp_vis_{lbl}.npy", vis)
        mb_oks.setdefault(arm, {})[seed] = arr
        vis_overfit = int(((vis == 1) & (arr == 0)).sum())
        mb_meta[lbl] = {
            "pass1": round(float(arr.mean()), 5), "n_pass": int(arr.sum()),
            "vis1_pass": round(float(vis.mean()), 5), "vis_overfit_count": vis_overfit,
            "avg_new_toks": avg_t, "replies_sha256": rsha, "fail_classes": fc, "extract_sources": ps,
        }
        print(f"  [MBPP {lbl:20s}] pass@1={arr.mean():.5f} ({int(arr.sum())}/500) vis1={vis.mean():.4f} overfit={vis_overfit} fc={fc}", flush=True)

    rng_esc = np.random.default_rng(SEED_G3_BOOT + 900)

    def _should_escalate(base_arr: np.ndarray, s101_arr: np.ndarray) -> tuple[bool, dict[str, Any]]:
        st = paired_coding_stats(base_arr, {101: s101_arr}, rng_esc, n_boot=N_BOOT)["per_seed"]["s101"]
        trig = (abs(float(st["diff"])) >= ESCALATE_ABS_DIFF - 1e-12) or bool(st["excludes_zero"])
        return trig, st

    # ---------------- 1. CRUXEval-O (800): ALL 3 SEEDS ALWAYS ----------------
    print("\n=== [1/3] CRUXEval-O (800, safe ast.literal_eval only, 3 seeds for UB & TC + TOP3 s101) ===", flush=True)
    _run_crux("untouched", 0)
    for s in SEEDS_3:
        _run_crux("UNION6_BROAD", s)
    for s in SEEDS_3:
        _run_crux("TESTC_KFAC", s)
    _run_crux("S_HEAD_TOP3", 101)

    # Check if TESTC_KFAC triggers control eval on CRUXEval-O
    tc_cx_chk = paired_coding_stats(cx_oks["untouched"][0], cx_oks["TESTC_KFAC"], np.random.default_rng(SEED_G3_BOOT + 901), n_boot=N_BOOT)
    ctrl_cx_triggered = bool(tc_cx_chk["ci95_lo"] > 0.0 and tc_cx_chk["all_seeds_gt_untouched"])
    if ctrl_cx_triggered:
        print("  [CTRL TRIGGERED] TESTC_KFAC CRUXEval CI > 0 -> evaluating CTRL_TESTC_KFAC (3 seeds)...", flush=True)
        for s in SEEDS_3:
            _run_crux("CTRL_TESTC_KFAC", s)

    # ---------------- 2. HumanEval (164): s101 first, escalate to s102/103 if |diff|>=2pt or CI excl 0 ----------------
    print("\n=== [2/3] HumanEval (164, greedy 512 toks, dreamer Linux sandbox) ===", flush=True)
    _run_he("untouched", 0)
    _run_he("UNION6_BROAD", 101)
    _run_he("TESTC_KFAC", 101)
    _run_he("S_HEAD_TOP3", 101)
    esc_log: dict[str, Any] = {}
    for arm in ("UNION6_BROAD", "TESTC_KFAC"):
        trig, st101 = _should_escalate(he_oks["untouched"][0], he_oks[arm][101])
        esc_log[f"humaneval:{arm}"] = {"escalated": trig, "s101_diff": st101["diff"], "s101_ci95": [st101["ci95_lo"], st101["ci95_hi"]]}
        if trig:
            print(f"  [ESCALATE HE] {arm} s101 diff={st101['diff']:+.5f} ci=[{st101['ci95_lo']:+.5f},{st101['ci95_hi']:+.5f}] -> adding s102 & s103", flush=True)
            _run_he(arm, 102)
            _run_he(arm, 103)
    tc_he_chk = paired_coding_stats(he_oks["untouched"][0], he_oks["TESTC_KFAC"], np.random.default_rng(SEED_G3_BOOT + 902), n_boot=N_BOOT)
    ctrl_he_triggered = bool(tc_he_chk["ci95_lo"] > 0.0 and tc_he_chk["all_seeds_gt_untouched"])
    if ctrl_he_triggered:
        for s in sorted(he_oks["TESTC_KFAC"].keys()):
            _run_he("CTRL_TESTC_KFAC", s)

    # ---------------- 3. MBPP full/test (500): s101 first, escalate to s102/103 if |diff|>=2pt or CI excl 0 ----------------
    print("\n=== [3/3] MBPP full/test (500, greedy 512 toks, dreamer Linux sandbox) ===", flush=True)
    _run_mbpp("untouched", 0)
    _run_mbpp("UNION6_BROAD", 101)
    _run_mbpp("TESTC_KFAC", 101)
    _run_mbpp("S_HEAD_TOP3", 101)
    for arm in ("UNION6_BROAD", "TESTC_KFAC"):
        trig, st101 = _should_escalate(mb_oks["untouched"][0], mb_oks[arm][101])
        esc_log[f"mbpp:{arm}"] = {"escalated": trig, "s101_diff": st101["diff"], "s101_ci95": [st101["ci95_lo"], st101["ci95_hi"]]}
        if trig:
            print(f"  [ESCALATE MBPP] {arm} s101 diff={st101['diff']:+.5f} ci=[{st101['ci95_lo']:+.5f},{st101['ci95_hi']:+.5f}] -> adding s102 & s103", flush=True)
            _run_mbpp(arm, 102)
            _run_mbpp(arm, 103)
    tc_mb_chk = paired_coding_stats(mb_oks["untouched"][0], mb_oks["TESTC_KFAC"], np.random.default_rng(SEED_G3_BOOT + 903), n_boot=N_BOOT)
    ctrl_mb_triggered = bool(tc_mb_chk["ci95_lo"] > 0.0 and tc_mb_chk["all_seeds_gt_untouched"])
    if ctrl_mb_triggered:
        for s in sorted(mb_oks["TESTC_KFAC"].keys()):
            _run_mbpp("CTRL_TESTC_KFAC", s)

    # Unload GPU model & verify < 128 MB residual VRAM
    del orig_snap, lm_head, _norm, _layers, lm, model
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    resid_mb = round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
    assert resid_mb < 128.0, f"Residual VRAM {resid_mb} MB >= 128 MB"

    # Compute final locked paired statistics with primary SEED_G3_BOOT = 20262701
    brng = np.random.default_rng(SEED_G3_BOOT)
    results_by_bench: dict[str, Any] = {}
    for bkey, oks_map, meta_map in (
        ("cruxeval_o", cx_oks, cx_meta),
        ("humaneval", he_oks, he_meta),
        ("mbpp_full_test", mb_oks, mb_meta),
    ):
        base = oks_map["untouched"][0]
        ctrl_st = paired_coding_stats(base, oks_map["CTRL_TESTC_KFAC"], brng) if "CTRL_TESTC_KFAC" in oks_map else None
        arm_blocks: dict[str, Any] = {}
        for arm in ("UNION6_BROAD", "TESTC_KFAC", "S_HEAD_TOP3"):
            st = paired_coding_stats(base, oks_map[arm], brng)
            has_ctrl = arm == "TESTC_KFAC"
            reading = classify_g3_reading(st, ctrl_st if has_ctrl else None, has_ctrl)
            arm_blocks[arm] = {
                "reading": reading,
                "has_matched_control": has_ctrl,
                "control_evaluated": bool(has_ctrl and ctrl_st is not None),
                **st,
            }
        if ctrl_st is not None:
            arm_blocks["CTRL_TESTC_KFAC"] = {"reading": "MATCHED_CONTROL", **ctrl_st}
        # Also include direct pairwise UNION6_BROAD vs TESTC_KFAC companion (on overlapping seeds)
        ov_seeds = sorted(set(oks_map["UNION6_BROAD"]) & set(oks_map["TESTC_KFAC"]))
        ub_v = np.mean([oks_map["UNION6_BROAD"][s].astype(np.float64) for s in ov_seeds], axis=0)
        tc_v = np.mean([oks_map["TESTC_KFAC"][s].astype(np.float64) for s in ov_seeds], axis=0)
        dv = ub_v - tc_v
        idx = brng.integers(0, len(dv), size=(N_BOOT, len(dv)))
        lo_p, hi_p = np.percentile(dv[idx].mean(axis=1), [2.5, 97.5])
        results_by_bench[bkey] = {
            "untouched": meta_map["untouched"],
            "per_checkpoint_meta": meta_map,
            "comparisons_vs_untouched": arm_blocks,
            "companion_UNION6_BROAD_minus_TESTC_KFAC": {
                "seeds": ov_seeds,
                "diff": round(float(dv.mean()), 5),
                "ci95_lo": round(float(lo_p), 5),
                "ci95_hi": round(float(hi_p), 5),
                "excludes_zero": bool(lo_p > 0.0 or hi_p < 0.0),
            },
        }

    ub_cx_d = results_by_bench["cruxeval_o"]["comparisons_vs_untouched"]["UNION6_BROAD"]["diff_mean"]
    ub_he_d = results_by_bench["humaneval"]["comparisons_vs_untouched"]["UNION6_BROAD"]["diff_mean"]
    ub_mb_d = results_by_bench["mbpp_full_test"]["comparisons_vs_untouched"]["UNION6_BROAD"]["diff_mean"]
    ref_2130 = score_referee_g3_2130pt(ub_cx_d, ub_he_d, ub_mb_d)

    elapsed = round(time.time() - t0, 2)
    report = {
        "status": "OK",
        "experiment": "phase_g3_coding_tests",
        "authority_ref": "AUTHOR'S NOTE 2026-12-07 21:30 PT (G3) + held 09:35 PT / 15:27 PT protocol",
        "model_chat": f"google/gemma-4-E2B-it@{REV_E2B_IT}",
        "disclaimer": "Exploratory coding evaluation only (0 paper/ diffs; sandbox ran exclusively on dreamer Linux; CRUXEval-O used ast.literal_eval only; no coding gain claimed unless a test reads HELPED).",
        "zero_text_stored": True,
        "sandbox_host_os": platform.platform(),
        "sandbox_isolation": "bwrap(--ro-bind / /, --tmpfs /tmp, --bind td /tmp/work, --unshare-net, --die-with-parent) + rlimits(CPU=5s, AS=1GiB, FSIZE=8MiB) + python -I -S + in-process guard" if Path("/usr/bin/bwrap").is_file() else "rlimits + python -I -S + in-process guard",
        "config": {
            "primary_candidate": "UNION6_BROAD",
            "primary_selection_basis": "0 missed cost bars at b458bca (2x trainable params = 3,932,160; no matched 6-head control yet)",
            "reference_arms": ["TESTC_KFAC (3 seeds CRUX; s101 + auto-escalate HE/MBPP)", "S_HEAD_TOP3 (s101 only)"],
            "cruxeval_max_new_tokens": CRUX_MAX_NEW,
            "humaneval_mbpp_max_new_tokens": CODE_MAX_NEW,
            "decoding": "greedy (do_sample=False, chat template enable_thinking=False)",
            "escalate_abs_diff_threshold": ESCALATE_ABS_DIFF,
            "sandbox_timeout_sec": SANDBOX_TIMEOUT_SEC,
            "sandbox_mem_limit_bytes": SANDBOX_MEM_BYTES,
            "boot_seed": SEED_G3_BOOT,
            "n_boot": N_BOOT,
        },
        "dataset_hashes": ds_shas,
        "prompt_template_hashes": tmpl_shas,
        "prompt_id_hashes": prompt_hashes,
        "upstream_hashes": {
            "union6_broad_report": EXPECTED_UNION6_BROAD_REP_SHA,
            "testc_report": EXPECTED_TESTC_REP_SHA,
            "shead_arm_report": EXPECTED_SHEAD_ARM_REP_SHA,
            "deltas_evaluated": delta_shas,
        },
        "escalation_and_control_triggers": {
            "he_mbpp_escalations": esc_log,
            "ctrl_testc_triggered": {"cruxeval_o": ctrl_cx_triggered, "humaneval": ctrl_he_triggered, "mbpp_full_test": ctrl_mb_triggered},
        },
        "referee_scorecard_2130pt": ref_2130,
        "benchmarks": results_by_bench,
        "post_unload_vram_mb": resid_mb,
        "elapsed_sec": elapsed,
        "script_sha256": old_s2.sha256_file(Path(__file__).resolve()),
    }
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    old_s2.atomic_write_json(rep_path, report)
    rsha = old_s2.sha256_file(rep_path)
    print(f"\n[DONE G3] {rep_path.name} ({rep_path.stat().st_size} B, SHA={rsha}) in {elapsed:.1f}s | ref2130={ref_2130['n_matched']}/3 | post_vram={resid_mb} MB", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase G3 real coding tests (CRUXEval-O, HumanEval, MBPP full/test) in dreamer Linux sandbox.")
    ap.add_argument("--mode", choices=("self_test", "run"), required=True)
    ap.add_argument("--report-path", default="")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self_test":
        mode_self_test()
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
