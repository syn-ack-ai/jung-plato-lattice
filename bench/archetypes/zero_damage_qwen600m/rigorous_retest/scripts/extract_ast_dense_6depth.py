"""Experiment 261 (Data Preparation on Local Mac Native MLX):
6-Depth Whole-Model (`15%, 30%, 45%, 60%, 75%, 90%`) + AST-Dense Algorithmic Boundary Lattice.

Runs strictly on local Apple Silicon native MLX (zero load on remote RTX 4090, 1 model in RAM at a time;
all 6 models already cached locally on disk -> zero downloads!).
  - Uses the EXACT same strictly decontaminated 1,997 train / 399 eval Python functions from Exp 258
    (zero overlap with HumanEval 164 or any of the 427 MBPP Sanitized tasks).
  - Replaces coarse ~7-chunk splits with AST-dense algorithmic boundary anchors (every def/class/if/
    elif/else/for/while/try/except/return/assignment/expression line inside the function body,
    capped at 24 boundaries per example so sequence lengths stay <= 512 tokens).
  - Extracts 6 evenly spaced depths across the whole network:
      `15%, 30%, 45%, 60%, 75%, 90%` -> corresponding to `L4, L8, L12, L16, L20, L24` in 28-layer
      Qwen3-0.6B and Qwen3-1.7B!
  - Builds BOTH `Standard GPA` AND `Whitened Multi-View GCCA` targets for the upgraded 3-family
    trio (`Gemma 4 31B dense + Llama 3.1 8B + Mistral 7B`), verified against 3 strictly blind
    judges (`Phi-4-mini`, `OLMo 3 7B`, `Qwen3.8-27B`) at all 6 depths!
"""
import ast
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
EXP258 = ROOT.parent / "exp258_code_lattice"
DATA = EXP258 / "data"
CACHE = ROOT / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EXP258))
import extract_and_align_code_lattice as cl  # noqa: E402

DEPTHS = (15, 30, 45, 60, 75, 90)
DEPTH_FRACS = {15: 0.15, 30: 0.30, 45: 0.45, 60: 0.60, 75: 0.75, 90: 0.90}

MODEL_SPECS = {
    "gemma4_31b": os.environ.get("GEMMA4_31B_MLX", "mlx-community/gemma-4-31b-it-4bit"),
    "llama31_8b": os.environ.get("LLAMA31_MLX", "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"),
    "mistral7b": os.environ.get("MISTRAL7B_MLX", "mlx-community/Mistral-7B-Instruct-v0.3-4bit"),
    "phi4_mini": os.environ.get("PHI4_MLX", "mlx-community/Phi-4-mini-instruct-4bit"),
    "olmo3_7b": os.environ.get("OLMO3_MLX", "mlx-community/Olmo-3-7B-Instruct-4bit"),
    "qwen38_27b": os.environ.get(
        "QWEN38_27B_MLX",
        str(Path.home() / ".lmstudio/models/lmstudio-community/Qwen3.8-27B-MLX-8bit"),
    ),
}


def build_ast_dense_segs(text: str, max_segs: int = 24) -> list:
    """Split `# Problem: ...\\n\\n<code>` at every AST statement/clause newline boundary."""
    m = re.search(r"\n\n", text)
    if not m:
        lines = text.splitlines(keepends=True)
        return [ln for ln in lines if ln] or [text]

    header = text[: m.end()]
    code = text[m.end() :]
    code_lines = code.splitlines(keepends=True)
    if not code_lines:
        return [text]

    # Collect 1-indexed line endings of every non-empty syntactic code line, prioritizing
    # AST control-flow / def / return / assign boundaries when > max_segs-1 lines.
    priority_lines = set()
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                                 ast.If, ast.For, ast.AsyncFor, ast.While, ast.Return,
                                 ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Try, ast.With)):
                if hasattr(node, "lineno"):
                    priority_lines.add(int(node.lineno))
    except SyntaxError:
        pass

    # Every non-empty, non-comment code line is a candidate boundary
    cand_lines = [i + 1 for i, ln in enumerate(code_lines) if ln.strip() and not ln.strip().startswith("#")]
    if not cand_lines:
        return [header, code]

    max_code_segs = max_segs - 1
    if len(cand_lines) > max_code_segs:
        # Keep priority AST lines first, then evenly spaced remaining lines
        chosen = sorted(priority_lines & set(cand_lines))
        if len(chosen) > max_code_segs:
            idxs = np.linspace(0, len(chosen) - 1, max_code_segs, dtype=int)
            chosen = sorted(set(chosen[i] for i in idxs))
        elif len(chosen) < max_code_segs:
            rem = [ln for ln in cand_lines if ln not in set(chosen)]
            need = max_code_segs - len(chosen)
            if rem:
                idxs = np.linspace(0, len(rem) - 1, min(need, len(rem)), dtype=int)
                chosen = sorted(set(chosen) | {rem[i] for i in idxs})
        cut_lines = chosen
    else:
        cut_lines = cand_lines

    # Ensure the final line of code is included so concatenation == exact `text`
    if cut_lines[-1] != len(code_lines):
        cut_lines[-1] = len(code_lines)

    segs = [header]
    prev = 0
    for end_ln in cut_lines:
        chunk = "".join(code_lines[prev:end_ln])
        if chunk:
            segs.append(chunk)
        prev = end_ln
    if prev < len(code_lines):
        segs[-1] = segs[-1] + "".join(code_lines[prev:])
    assert "".join(segs) == text, "AST segmentation must preserve exact text!"
    return segs


def prepare_ast_rows():
    tr_p = ROOT / "code_train_ast_dense.jsonl"
    ev_p = ROOT / "code_eval_ast_dense.jsonl"
    if tr_p.exists() and ev_p.exists():
        tr = [json.loads(l) for l in open(tr_p) if l.strip()]
        ev = [json.loads(l) for l in open(ev_p) if l.strip()]
        return tr, ev

    tr_in = [json.loads(l) for l in open(DATA / "code_train.jsonl") if l.strip()]
    ev_in = [json.loads(l) for l in open(DATA / "code_eval.jsonl") if l.strip()]
    tr_out, ev_out = [], []
    for r in tr_in:
        nr = dict(r)
        nr["segs"] = build_ast_dense_segs(r["text"], max_segs=24)
        tr_out.append(nr)
    for r in ev_in:
        nr = dict(r)
        nr["segs"] = build_ast_dense_segs(r["text"], max_segs=24)
        ev_out.append(nr)
    tr_p.write_text("\n".join(json.dumps(r) for r in tr_out) + "\n")
    ev_p.write_text("\n".join(json.dumps(r) for r in ev_out) + "\n")
    print(f"[EXP261] Built AST-dense segments: train mean_segs={np.mean([len(r['segs']) for r in tr_out]):.2f}, eval mean_segs={np.mean([len(r['segs']) for r in ev_out]):.2f}", flush=True)
    return tr_out, ev_out


def extract_6depth_mlx(key: str, model_path: str, train_rows, eval_rows, sig: str):
    out_npz = CACHE / f"raw_ast6_{key}.npz"
    if out_npz.exists():
        try:
            with np.load(out_npz) as d:
                if str(d["sig"].item()) == sig and str(d["model_path"].item()) == model_path:
                    print(f"[EXP261] Verified cache for {key}, skipping.", flush=True)
                    return
        except Exception:
            pass

    import mlx.core as mx
    from mlx_lm import load

    mx.set_cache_limit(2 << 30)
    t0 = time.time()
    print(f"[EXP261] Loading {key} ({model_path})...", flush=True)
    model, tok = load(model_path)
    layers = cl._find_layers(model)
    nl = len(layers)
    tgt_idx = {d: max(1, min(nl - 2, int(round(DEPTH_FRACS[d] * (nl - 1))))) for d in DEPTHS}
    blk_to_depth = {id(layers[li]): d for d, li in tgt_idx.items()}
    print(f"[EXP261] {key}: L={nl}, hooked 6 depths={tgt_idx}", flush=True)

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

    def run_pool(rows, tag):
        pts_vecs = {d: [] for d in DEPTHS}
        pt_cnts, row_ok = [], []
        for idx, r in enumerate(rows):
            full_ids, pt_idxs = cl.boundary_token_indices(enc_fn, r["segs"], allow_merge_tie=True)
            good = (4 <= len(full_ids) <= 512 and len(pt_idxs) == len(r["segs"]))
            if not good:
                pt_cnts.append(0)
                row_ok.append(False)
                continue
            rec_buf.clear()
            _ = model(mx.array([full_ids]))
            arr_idx = mx.array(pt_idxs)
            tmp_h = {d: rec_buf[d].astype(mx.float32)[arr_idx] for d in DEPTHS}
            mx.eval(*tmp_h.values())
            for d in DEPTHS:
                pts_vecs[d].append(np.array(tmp_h[d], dtype=np.float32))
            pt_cnts.append(len(pt_idxs))
            row_ok.append(True)
            if (idx + 1) % 500 == 0 or idx == len(rows) - 1:
                print(f"[EXP261] {key} [{tag}] {idx+1}/{len(rows)} ok={sum(row_ok)} ({time.time()-t0:.1f}s)", flush=True)
        return {d: np.concatenate(pts_vecs[d], axis=0) for d in DEPTHS}, np.array(pt_cnts, dtype=np.int32), np.array(row_ok, dtype=bool)

    try:
        tr_pts, tr_cnt, tr_ok = run_pool(train_rows, "train")
        ev_pts, ev_cnt, ev_ok = run_pool(eval_rows, "eval")
    finally:
        for cls, orig in patched.items():
            cls.__call__ = orig
        del model, tok
        gc.collect()
        mx.clear_cache()

    save_d = {"tr_cnt": tr_cnt, "tr_ok": tr_ok, "ev_cnt": ev_cnt, "ev_ok": ev_ok,
              "num_layers": np.int32(nl), "sig": np.array(sig), "model_path": np.array(model_path)}
    for d in DEPTHS:
        pack = lambda a: a.astype(np.float16) if np.abs(a).max() < 6e4 else a.astype(np.float32)
        save_d[f"tr_pts_{d}"] = pack(tr_pts[d])
        save_d[f"ev_pts_{d}"] = pack(ev_pts[d])
        save_d[f"layer_{d}"] = np.int32(tgt_idx[d])
    cl._atomic_savez(out_npz, **save_d)
    print(f"[EXP261] SAVED {out_npz.name}: tr_pts={len(tr_pts[30])} ev_pts={len(ev_pts[30])} in {time.time()-t0:.1f}s", flush=True)


def align_and_pack_6depth(train_rows, eval_rows):
    from transformers import AutoTokenizer

    all_keys = [k for k in MODEL_SPECS if (CACHE / f"raw_ast6_{k}.npz").exists()]
    raw = {k: dict(np.load(CACHE / f"raw_ast6_{k}.npz", allow_pickle=True)) for k in all_keys}
    qtok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    q_enc = lambda s: qtok.encode(s, add_special_tokens=False)

    def build_keep(rows, pfx):
        keep, ids_l, pts_l, ids_o, pts_o, grps = [], [], [], [0], [0], []
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw[k][f"{pfx}_ok"][i]) and int(raw[k][f"{pfx}_cnt"][i]) == ns for k in all_keys)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            ok = ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns)
            keep.append(ok)
            if ok:
                ids_l.extend(q_ids); pts_l.extend(q_pts)
                ids_o.append(len(ids_l)); pts_o.append(len(pts_l))
                grps.extend([r["id"]] * ns)
        return (np.array(keep, dtype=bool), np.array(ids_l, dtype=np.int32), np.array(ids_o, dtype=np.int64),
                np.array(pts_l, dtype=np.int32), np.array(pts_o, dtype=np.int64), np.array(grps))

    tr_k, tr_if, tr_io, tr_pf, tr_po, _ = build_keep(train_rows, "tr")
    ev_k, ev_if, ev_io, ev_pf, ev_po, ev_g = build_keep(eval_rows, "ev")
    grps_list = ev_g.tolist()
    blinds = [k for k in ("phi4_mini", "olmo3_7b", "qwen38_27b") if k in all_keys]
    print(f"[EXP261] Aligned AST-dense 6-depth across {len(all_keys)} models: train={int(tr_k.sum())} ({len(tr_pf)} pts), eval={int(ev_k.sum())} ({len(ev_pf)} pts)", flush=True)

    pack = dict(tr_ids_flat=tr_if, tr_ids_off=tr_io, tr_pts_flat=tr_pf, tr_pts_off=tr_po,
                ev_ids_flat=ev_if, ev_ids_off=ev_io, ev_pts_flat=ev_pf, ev_pts_off=ev_po, ev_pt_groups=ev_g)
    report = {"depths": list(DEPTHS), "n_train_pts": int(len(tr_pf)), "n_eval_pts": int(len(ev_pf)), "by_depth": {}}

    for dep in DEPTHS:
        Ztr, Zev = {}, {}
        for k in all_keys:
            Ztr[k], Zev[k], _ = cl.pca_project(
                cl._slice_keep(raw[k][f"tr_pts_{dep}"], raw[k]["tr_cnt"], raw[k]["tr_ok"], tr_k),
                cl._slice_keep(raw[k][f"ev_pts_{dep}"], raw[k]["ev_cnt"], raw[k]["ev_ok"], ev_k), d_out=256)
        t_tr = [Ztr["gemma4_31b"], Ztr["llama31_8b"], Ztr["mistral7b"]]
        t_ev = [Zev["gemma4_31b"], Zev["llama31_8b"], Zev["mistral7b"]]
        gpa_tr, gpa_ev = cl.gpa_consensus(t_tr, t_ev, n_iters=10)

        proj_tr, proj_ev = [], []
        for Xtr, Xev in zip(t_tr, t_ev):
            mu = Xtr.mean(0, keepdims=True)
            Ac, Ec = Xtr - mu, Xev - mu
            ev, eu = np.linalg.eigh((Ac.T @ Ac) / len(Ac))
            inv_s = eu @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-8) + 0.05 * np.mean(ev))) @ eu.T
            proj_tr.append(Ac @ inv_s); proj_ev.append(Ec @ inv_s)
        H_tr, H_ev = np.concatenate(proj_tr, axis=1), np.concatenate(proj_ev, axis=1)
        U, S, Vt = np.linalg.svd(H_tr, full_matrices=False)
        G_tr = U[:, :256] * S[:256]
        G_ev = H_ev @ Vt[:256].T
        rms = max(1e-12, float(np.sqrt(np.mean(G_tr ** 2))))
        G_tr, G_ev = G_tr / rms, G_ev / rms

        pack[f"gpa31_{dep}_tr"] = gpa_tr.astype(np.float16)
        pack[f"gcca31_{dep}_tr"] = G_tr.astype(np.float16)
        for bk in blinds:
            pack[f"{bk}_{dep}_ev"] = Zev[bk].astype(np.float16)

        gpa_sc = {bk: cl.eval_oof_2fold(gpa_ev, Zev[bk], grps_list) for bk in blinds}
        gcca_sc = {bk: cl.eval_oof_2fold(G_ev, Zev[bk], grps_list) for bk in blinds}
        report["by_depth"][f"depth_{dep}"] = {
            "gpa_mean_r2": round(float(np.mean([gpa_sc[b]["r2_frob"] for b in blinds])), 5),
            "gpa_mean_top1": round(float(np.mean([gpa_sc[b]["top1"] for b in blinds])), 5),
            "gcca_mean_top1": round(float(np.mean([gcca_sc[b]["top1"] for b in blinds])), 5),
            "gpa_detail": gpa_sc, "gcca_detail": gcca_sc,
        }
        print(
            f"[EXP261] DEPTH {dep:2d}% | GPA 3-Blind r2={report['by_depth'][f'depth_{dep}']['gpa_mean_r2']:.4f} "
            f"top1={report['by_depth'][f'depth_{dep}']['gpa_mean_top1']:.3f} | "
            f"GCCA 3-Blind top1={report['by_depth'][f'depth_{dep}']['gcca_mean_top1']:.3f} "
            f"(Qwen27B={gcca_sc['qwen38_27b']['top1']:.3f})",
            flush=True,
        )

    out_npz = ROOT / "targets_ast_dense_6depth_31b.npz"
    cl._atomic_savez(out_npz, **pack)
    (ROOT / "ast_dense_6depth_report.json").write_text(json.dumps(report, indent=2))
    print(f"[EXP261] ALL DONE! Saved {out_npz} ({out_npz.stat().st_size/1e6:.1f} MB)", flush=True)


def main():
    tr_rows, ev_rows = prepare_ast_rows()
    h = hashlib.sha256()
    for p in (ROOT / "code_train_ast_dense.jsonl", ROOT / "code_eval_ast_dense.jsonl"):
        h.update(p.read_bytes())
    sig = h.hexdigest()[:16]
    for k, mpath in MODEL_SPECS.items():
        if k == "qwen38_27b" and not Path(mpath).exists():
            continue
        extract_6depth_mlx(k, mpath, tr_rows, ev_rows, sig)
    align_and_pack_6depth(tr_rows, ev_rows)


if __name__ == "__main__":
    main()
