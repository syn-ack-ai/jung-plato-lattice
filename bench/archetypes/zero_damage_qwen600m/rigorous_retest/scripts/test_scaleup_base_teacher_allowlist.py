#!/usr/bin/env python3
"""Unit tests for the Pillar 3 Scale-Up Deviation 1 & 2 exact base-teacher allow-list
and local Hugging Face cache observed-snapshot verification (`prereg_pillar3_scaleup.md`).

Zero GPU, zero network, pure stdlib unittest (runnable via `python3 test_scaleup_base_teacher_allowlist.py`).
"""
import ast
import os
from pathlib import Path
import tempfile
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parent
SCALEUP_SCRIPTS = (
    "extract_scaleup_teachers_mlx.py",
    "extract_qwen8b_top64_logits_cuda.py",
    "run_scaleup_pillar3_cuda.py",
)

EXPECTED_ALLOWED = {
    "google/gemma-4-31B": None,
    "meta-llama/Llama-3.1-8B": None,
    "mistralai/Mistral-7B-v0.3": None,
    "Qwen/Qwen3-8B-Base": None,
    "mlx-community/gemma-4-31b-4bit": "e236b3eb2f9567ded5875cfa89f1666afa1acbf1",
    "mlx-community/Meta-Llama-3.1-8B-4bit": "c95a5b8ed0cf27f85f2a25021eeedc5d2266ec8a",
    "mlx-community/Mistral-7B-v0.3-4bit": "5e8b40756eaa1cb5131715937c77107b4421c3a5",
}


def _load_allowlist_symbols(script_name: str) -> dict:
    sp = SCRIPTS_DIR / script_name
    src = sp.read_text(encoding="utf-8")
    tree = ast.parse(src)
    ns = {"Path": Path, "os": os}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in ("ALLOWED_BASE_TEACHER_REPOS", "TEACHER_ID", "TEACHERS"):
                    exec(compile(ast.Module(body=[node], type_ignores=[]), str(sp), "exec"), ns)
        elif isinstance(node, ast.FunctionDef) and node.name in (
            "_assert_allowed_base_teacher",
            "_verify_observed_hf_cache_snapshot",
        ):
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(sp), "exec"), ns)
    return ns


class TestScaleupBaseTeacherAllowlist(unittest.TestCase):
    def test_exact_allowlist_and_refusals_across_all_three_scripts(self):
        for name in SCALEUP_SCRIPTS:
            ns = _load_allowlist_symbols(name)
            self.assertEqual(ns["ALLOWED_BASE_TEACHER_REPOS"], EXPECTED_ALLOWED, f"Allow-list drift in {name}")
            fn = ns["_assert_allowed_base_teacher"]
            for repo, rev in EXPECTED_ALLOWED.items():
                fn(repo, rev)
            # Refuse chat models, non-base repos, and missing or wrong revisions on MLX conversions
            rejected = [
                ("Qwen/Qwen3-8B", None),
                ("google/gemma-4-31B-it", None),
                ("meta-llama/Llama-3.1-8B-Instruct", None),
                ("mistralai/Mistral-7B-Instruct-v0.3", None),
                ("mlx-community/gemma-4-31b-it-4bit", "e236b3eb2f9567ded5875cfa89f1666afa1acbf1"),
                ("mlx-community/Meta-Llama-3.1-8B-Instruct-4bit", "c95a5b8ed0cf27f85f2a25021eeedc5d2266ec8a"),
                ("mlx-community/gemma-4-31b-4bit", None),
                ("mlx-community/gemma-4-31b-4bit", "deadbeef"),
                ("mlx-community/Meta-Llama-3.1-8B-4bit", None),
                ("mlx-community/Mistral-7B-v0.3-4bit", "00000000"),
            ]
            for repo, rev in rejected:
                with self.assertRaises(ValueError, msg=f"{name} failed to refuse {(repo, rev)}"):
                    fn(repo, rev)

    def test_qwen_logit_teacher_is_base(self):
        ns = _load_allowlist_symbols("extract_qwen8b_top64_logits_cuda.py")
        self.assertEqual(ns["TEACHER_ID"], "Qwen/Qwen3-8B-Base")

    def test_observed_hf_cache_snapshot_check(self):
        ns = _load_allowlist_symbols("extract_scaleup_teachers_mlx.py")
        verify = ns["_verify_observed_hf_cache_snapshot"]
        repo = "mlx-community/Meta-Llama-3.1-8B-4bit"
        pin = EXPECTED_ALLOWED[repo]
        with tempfile.TemporaryDirectory() as td:
            hub = Path(td)
            rdir = hub / f"models--{repo.replace('/', '--')}"
            (rdir / "snapshots" / pin).mkdir(parents=True)
            (rdir / "refs").mkdir(parents=True)
            (rdir / "refs" / "main").write_text(pin + "\n", encoding="utf-8")
            obs = verify(repo, pin, hf_hub_cache=hub)
            self.assertEqual(obs["observed_snapshot_sha"], pin)
            self.assertTrue(obs["verified_equal_to_pinned"])

            # Ambiguous second snapshot must fail
            (rdir / "snapshots" / "1111111111111111111111111111111111111111").mkdir()
            with self.assertRaises(AssertionError):
                verify(repo, pin, hf_hub_cache=hub)

            # Wrong refs/main must fail even with single matching snapshot
            (rdir / "snapshots" / "1111111111111111111111111111111111111111").rmdir()
            (rdir / "refs" / "main").write_text("2222222222222222222222222222222222222222\n", encoding="utf-8")
            with self.assertRaises(AssertionError):
                verify(repo, pin, hf_hub_cache=hub)


if __name__ == "__main__":
    unittest.main(verbosity=2)
