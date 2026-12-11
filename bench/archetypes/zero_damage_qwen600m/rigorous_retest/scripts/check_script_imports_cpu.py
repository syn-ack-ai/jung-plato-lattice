#!/usr/bin/env python3
"""
CPU Static Cross-Script Import & Attribute Checker (Referee Note 2026-12-01 13:25 PT Point 4).

For every specified Python script:
  1. Compiles the script in memory (syntax check).
  2. Resolves every `import mod [as alias]` and `from mod import name` pointing to a sibling
     local `.py` file (in the script's directory or configured search dirs).
  3. Parses the AST of each resolved local module to collect all module-level defined names
     (functions, classes, assignments, annotated assignments, and imported names, plus chained
     local sub-modules such as `I102.s1.func`).
  4. Walks every `alias.attr` (and `alias.submod.attr`) reference in the target script and
     fails with exit code 1 if ANY referenced name does not exist in the target local module.
"""
import argparse
import ast
from pathlib import Path
import sys
from typing import Dict, List, Set, Tuple


def _find_local_module(mod_name: str, search_dirs: List[Path]) -> Path | None:
    rel = Path(*mod_name.split("."))
    for d in search_dirs:
        p = d / f"{rel}.py"
        if p.is_file():
            return p.resolve()
        p_init = d / rel / "__init__.py"
        if p_init.is_file():
            return p_init.resolve()
    return None


def _collect_exports(mod_path: Path, search_dirs: List[Path], cache: Dict[Path, Tuple[Set[str], Dict[str, Path]]]) -> Tuple[Set[str], Dict[str, Path]]:
    if mod_path in cache:
        return cache[mod_path]
    src = mod_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(mod_path))
    names: Set[str] = {"__file__", "__name__", "__doc__", "__package__"}
    submods: Dict[str, Path] = {}
    # Seed cache early to break circular imports cleanly
    cache[mod_path] = (names, submods)

    local_dirs = [mod_path.parent] + [d for d in search_dirs if d != mod_path.parent]

    def _record_target(tgt: ast.AST) -> None:
        if isinstance(tgt, ast.Name):
            names.add(tgt.id)
        elif isinstance(tgt, (ast.Tuple, ast.List)):
            for elt in tgt.elts:
                _record_target(elt)
        elif isinstance(tgt, ast.Starred):
            _record_target(tgt.value)

    def _walk_top_level(stmts: List[ast.stmt]) -> None:
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    _record_target(tgt)
            elif isinstance(node, ast.AnnAssign):
                _record_target(node.target)
            elif isinstance(node, ast.Import):
                for al in node.names:
                    bound = al.asname or al.name.split(".")[0]
                    names.add(bound)
                    lp = _find_local_module(al.name, local_dirs)
                    if lp is not None:
                        submods[bound] = lp
            elif isinstance(node, ast.ImportFrom):
                lp = _find_local_module(node.module, local_dirs) if node.module else None
                for al in node.names:
                    if al.name == "*":
                        if lp is not None:
                            sub_names, sub_sub = _collect_exports(lp, local_dirs, cache)
                            names.update(sub_names)
                            submods.update(sub_sub)
                    else:
                        bound = al.asname or al.name
                        names.add(bound)
                        if lp is not None:
                            sub_names, sub_sub = _collect_exports(lp, local_dirs, cache)
                            if al.name in sub_sub:
                                submods[bound] = sub_sub[al.name]
                            else:
                                # Check if `from pkg import submod`
                                cand = _find_local_module(f"{node.module}.{al.name}", local_dirs) if node.module else None
                                if cand is not None:
                                    submods[bound] = cand
            elif isinstance(node, ast.If):
                # Skip `if __name__ == "__main__":` runtime blocks, inspect other top-level guards (e.g. version/platform)
                is_main = (
                    isinstance(node.test, ast.Compare)
                    and isinstance(node.test.left, ast.Name)
                    and node.test.left.id == "__name__"
                )
                if not is_main:
                    _walk_top_level(node.body)
                    _walk_top_level(node.orelse)
            elif isinstance(node, ast.Try):
                _walk_top_level(node.body)
                for h in node.handlers:
                    _walk_top_level(h.body)
                _walk_top_level(node.orelse)
                _walk_top_level(node.finalbody)
            elif isinstance(node, (ast.With, ast.For)):
                _walk_top_level(node.body)

    _walk_top_level(tree.body)
    return names, submods


def check_script(script_path: Path, extra_dirs: List[Path]) -> Tuple[bool, List[str], Dict[str, int]]:
    script_path = script_path.resolve()
    src = script_path.read_text(encoding="utf-8")
    compile(src, str(script_path), "exec")
    tree = ast.parse(src, filename=str(script_path))

    search_dirs = [script_path.parent] + [d.resolve() for d in extra_dirs if d.exists()]
    # Auto-detect sibling repo script folders if present
    repo_root = None
    for par in script_path.parents:
        if (par / ".git").exists():
            repo_root = par
            break
    if repo_root is not None:
        for rel in (
            "bench/archetypes/zero_damage_qwen600m/rigorous_retest/scripts",
            "bench/archetypes/exp263_reasoning_unlock",
            "scripts",
        ):
            cand = repo_root / rel
            if cand.is_dir() and cand.resolve() not in search_dirs:
                search_dirs.append(cand.resolve())

    cache: Dict[Path, Tuple[Set[str], Dict[str, Path]]] = {}
    alias_to_mod: Dict[str, Path] = {}
    errors: List[str] = []
    n_from_checked = 0
    n_attr_checked = 0

    # Collect imported local modules across the script (including inside functions)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                lp = _find_local_module(al.name, search_dirs)
                if lp is not None:
                    bound = al.asname or al.name.split(".")[0]
                    alias_to_mod[bound] = lp
        elif isinstance(node, ast.ImportFrom) and node.module:
            lp = _find_local_module(node.module, search_dirs)
            if lp is not None:
                exp_names, exp_submods = _collect_exports(lp, search_dirs, cache)
                for al in node.names:
                    if al.name == "*":
                        continue
                    n_from_checked += 1
                    if al.name not in exp_names:
                        errors.append(
                            f"{script_path.name}:{node.lineno}: `from {node.module} import {al.name}` -> "
                            f"`{al.name}` NOT DEFINED in {lp.name}"
                        )
                    elif al.name in exp_submods:
                        bound = al.asname or al.name
                        alias_to_mod[bound] = exp_submods[al.name]

    # Collect local variable aliases assigned directly from module.submod (e.g., `s1 = I102.s1`)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.Attribute) and isinstance(node.value.value, ast.Name):
                base = node.value.value.id
                if base in alias_to_mod:
                    _, submods = _collect_exports(alias_to_mod[base], search_dirs, cache)
                    if node.value.attr in submods:
                        alias_to_mod[node.targets[0].id] = submods[node.value.attr]

    # Check every `alias.attr` and `alias.submod.attr`
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        if isinstance(node.value, ast.Name) and node.value.id in alias_to_mod:
            mod_p = alias_to_mod[node.value.id]
            exp_names, _ = _collect_exports(mod_p, search_dirs, cache)
            n_attr_checked += 1
            if node.attr not in exp_names:
                errors.append(
                    f"{script_path.name}:{node.lineno}: `{node.value.id}.{node.attr}` -> "
                    f"`{node.attr}` NOT DEFINED in {mod_p.name}"
                )
        elif (
            isinstance(node.value, ast.Attribute)
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id in alias_to_mod
        ):
            mod_p = alias_to_mod[node.value.value.id]
            _, submods = _collect_exports(mod_p, search_dirs, cache)
            if node.value.attr in submods:
                sub_p = submods[node.value.attr]
                sub_names, _ = _collect_exports(sub_p, search_dirs, cache)
                n_attr_checked += 1
                if node.attr not in sub_names:
                    errors.append(
                        f"{script_path.name}:{node.lineno}: `{node.value.value.id}.{node.value.attr}.{node.attr}` -> "
                        f"`{node.attr}` NOT DEFINED in {sub_p.name}"
                    )

    stats = {
        "local_modules_resolved": len(set(alias_to_mod.values())),
        "from_imports_checked": n_from_checked,
        "module_attrs_checked": n_attr_checked,
        "errors": len(errors),
    }
    return (len(errors) == 0), errors, stats


def main():
    ap = argparse.ArgumentParser(description="CPU static cross-script import & attribute checker")
    ap.add_argument("scripts", nargs="+", type=Path)
    ap.add_argument("--extra-dir", action="append", type=Path, default=[])
    args = ap.parse_args()

    all_ok = True
    for sp in args.scripts:
        ok, errs, st = check_script(sp, args.extra_dir)
        status = "PASS" if ok else "FAIL"
        print(
            f"[IMPORT_ATTR_CHECK {status}] {sp.name} | "
            f"local_mods={st['local_modules_resolved']} from_checked={st['from_imports_checked']} "
            f"attrs_checked={st['module_attrs_checked']} errors={st['errors']}"
        )
        for e in errs:
            print(f"  ERROR: {e}")
        if not ok:
            all_ok = False
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
