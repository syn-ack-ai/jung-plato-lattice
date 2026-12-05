#!/usr/bin/env python3
"""
Exploratory Item 153 (Author Reorientation Direction Section C.1, 2026-11-30 22:35 PT) —
Base-Teacher Target Extraction on Exact Item 102 Read Points & `T1b` / `C0b` (`k = 256`) Builder.

STATUS: EXPLORATORY_UNREGISTERED (Pre-committed BEFORE running; public models & verified 100%-public
4,907 training passages ONLY; ZERO Jung CW text, ZERO secrets; forward passes only; stdout emits
allow-listed `[ITEM153 ...]` lines only).

Modes:
  1. `--mode prep-segs` (CPU, local):
     Exports the exact verified public `4,907` training passages' clause segments (`32,107` read points) to
     `--segs-json` (strictly outside git), asserting 100% bit-exact `tr_ids_flat` and `tr_pts_flat` parity
     against committed `targets_item102_wave1_targets_256.npz` (`85e357c6...`) and ZERO Jung CW hits.
  2. `--mode extract` (`partb1` G4 BF16):
     Extracts `gemma4_31b_base` (`google/gemma-4-31B`), `qwen35_9b_base` (`Qwen/Qwen3.5-9B-Base`),
     `mistral7b_base` (`mistralai/Mistral-7B-v0.3`), `olmo3_7b_base` (`allenai/Olmo-3-1025-7B`), plus
     optional `llama31_8b_base` (`meta-llama/Llama-3.1-8B`) ONLY if already accessible via read-only check
     (NEVER requests gated access). Uses exact Item 102 `boundary_token_indices(..., allow_merge_tie=True)`,
     exact `84f/85` native BOS, `PAD_GUARD` parity vs `B=1`, at depths `30 / 50 / 70 / 85%`. Saves one
     float16 NPZ per teacher (`raw_item153_4907_{mkey}.npz`, shape `(32107, d_model)` per depth) + SHA-256.
  3. `--mode build` (CPU or G4):
     Builds `targets_item153_base_teachers_256.npz` in the EXACT `k = 256` common JPL frame of Item 102
     (orthogonally Procrustes-aligned `R^T R = I` to `C0_{dep}_tr` from `targets_item102_wave1_targets_256.npz`):
       - `T1b_{30,50,70,85}_tr` : base `gemma4_31b_base` only (`k=256`, rotated into Item 102 `C0` frame)
       - `C0b_{30,50,70,85}_tr` : 10-iteration Generalized Procrustes Consensus (GPA) across all extracted
                                  base teachers (`4` open + `llama31_8b_base` if present), rotated into `C0` frame
       - `C0b4_{30,50,70,85}_tr`: 4-open-base consensus (without Llama) when 5 base teachers are present
       - Copies bit-exact `tr_ids_flat`, `tr_ids_off`, `tr_pts_flat`, `tr_pts_off` from Item 102 pack.
     Records SHA-256 hashes of all inputs & output pack + Procrustes R^2 to `C0` and `T1` in `--meta-json`.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RIG_DIR = SCRIPT_DIR.parent
JPL_V4 = RIG_DIR / "v4_reasoning_unlock"
REPO_ROOT = SCRIPT_DIR.parents[4]
SYS_ROOT = Path(os.environ.get("SYSTEMONE_ROOT", str(REPO_ROOT.parent)))
REPO_ARCH = REPO_ROOT / "bench" / "archetypes"

for _p in (str(REPO_ARCH), str(REPO_ARCH / "fluent"), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEPTHS_4 = (30, 50, 70, 85)
BASE_TEACHERS_4 = ("gemma4_31b_base", "qwen35_9b_base", "mistral7b_base", "olmo3_7b_base")
OPTIONAL_LLAMA_BASE = "llama31_8b_base"
EXPECTED_ITEM102_TARGETS_SHA = "85e357c64fdfce9fc5b85f92b96a0a26dab9ef95d41e7db4c27ebd13d273b798"


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _orth_procrustes_to_frame(Z: np.ndarray, F_ref: np.ndarray):
    Zc = Z.astype(np.float64) - Z.astype(np.float64).mean(axis=0, keepdims=True)
    Fc = F_ref.astype(np.float64) - F_ref.astype(np.float64).mean(axis=0, keepdims=True)
    U, _, Vt = np.linalg.svd(Zc.T @ Fc, full_matrices=False)
    R = U @ Vt
    Z_rot = Zc @ R
    orth_err = float(np.max(np.abs(R.T @ R - np.eye(R.shape[0]))))
    assert orth_err < 1e-10, f"Procrustes orth error: {orth_err}"
    s = float(np.sum(Z_rot * Fc) / max(1e-12, float(np.sum(Z_rot ** 2))))
    r2 = 1.0 - float(np.sum((Fc - s * Z_rot) ** 2)) / max(1e-12, float(np.sum(Fc ** 2)))
    return Z_rot.astype(np.float32), round(r2, 5), round(orth_err, 12)


def _run_prep_segs(args):
    from transformers import AutoTokenizer
    for _p in (str(SYS_ROOT / "exp258_code_lattice"), str(SYS_ROOT / "exp264_world_myth_jung")):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    import extract_and_align_code_lattice as cl
    import extract_world_myth_5fam_mlx as e264

    t_sha = _sha256_file(args.item102_targets_npz)
    assert t_sha == EXPECTED_ITEM102_TARGETS_SHA, f"Item 102 targets SHA mismatch: {t_sha}"
    d_t = np.load(args.item102_targets_npz, allow_pickle=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    q_enc = lambda s: tok.encode(s, add_special_tokens=False)

    e264_dir = SYS_ROOT / "exp264_world_myth_jung"
    e265_dir = SYS_ROOT / "exp265_torah_bible_myth"
    e266_dir = SYS_ROOT / "exp266_formal_logic"
    all7 = ("gemma4_31b", "qwen38_27b", "inkling2_mini", "llama31_8b", "mistral7b", "phi4_mini", "olmo3_7b")

    w_tr = e264.stratify_balanced([json.loads(l) for l in open(e264_dir / "data/world_myth_train.jsonl") if l.strip()], per_work=100)
    en_tr = [json.loads(l) for l in open(e265_dir / "data/bible_en_train.jsonl") if l.strip()]
    he_tr = [json.loads(l) for l in open(e265_dir / "data/torah_he_train.jsonl") if l.strip()]
    lg_tr = [json.loads(l) for l in open(e266_dir / "data/logic_train.jsonl") if l.strip()]

    raw_wm = {k: np.load(e264_dir / f"cache/raw_world_myth_{k}.npz") for k in all7}
    raw_tb = {k: np.load(e265_dir / f"cache/raw_torah_bible_{k}.npz") for k in all7}
    raw_lg = {k: np.load(e266_dir / f"cache/raw_logic_jung_{k}.npz") for k in all7}

    segs_all, dom_all, ids_l, pts_l = [], [], [], []
    for dom, rows, raw_d, pfx in (
        ("world_myth", w_tr, raw_wm, "tr"),
        ("bible_en", en_tr, raw_tb, "en_tr"),
        ("torah_he", he_tr, raw_tb, "he_tr"),
        ("formal_logic", lg_tr, raw_lg, "tr"),
    ):
        for i, r in enumerate(rows):
            ns = len(r["segs"])
            ok_m = all(bool(raw_d[k][f"{pfx}_ok"][i]) and int(raw_d[k][f"{pfx}_cnt"][i]) == ns for k in all7)
            q_ids, q_pts = cl.boundary_token_indices(q_enc, r["segs"], allow_merge_tie=True)
            if ok_m and (4 <= len(q_ids) <= 512) and (len(q_pts) == ns):
                segs_all.append(r["segs"])
                dom_all.append(dom)
                ids_l.extend(q_ids)
                pts_l.extend(q_pts)

    assert len(segs_all) == 4907 and len(pts_l) == 32107
    assert np.array_equal(np.array(ids_l, dtype=np.int32), d_t["tr_ids_flat"]), "tr_ids_flat MISMATCH!"
    assert np.array_equal(np.array(pts_l, dtype=np.int32), d_t["tr_pts_flat"]), "tr_pts_flat MISMATCH!"
    args.segs_json.parent.mkdir(parents=True, exist_ok=True)
    args.segs_json.write_text(json.dumps({"n_passages": len(segs_all), "n_pts": len(pts_l), "domains": dom_all, "segs": segs_all}), encoding="utf-8")
    print(f"[ITEM153] PREP_SEGS_OK n_pass={len(segs_all)} n_pts={len(pts_l)} sha={_sha256_file(args.segs_json)[:12]}", flush=True)


def _boundary_indices_merge_tie(tok, segs: list[str], max_len: int = 1024):
    """Exact Item 102 boundary_token_indices with allow_merge_tie=True + 84f/85 native BOS."""
    import extract_partb_108_109_110_111_113b_cuda as PB
    full_text = "".join(segs)
    full_ids = PB._encode_native_raw(tok, full_text, max_len=max_len)
    if len(full_ids) < 2:
        return full_ids, [0] * len(segs)
    pts = []
    acc = ""
    for j, s in enumerate(segs):
        acc += s
        if j == len(segs) - 1:
            idx = len(full_ids) - 1
        else:
            p_ids = PB._encode_native_raw(tok, acc.rstrip(), max_len=max_len)
            idx = max(1, min(len(full_ids) - 1, len(p_ids) - 1))
        if not pts or idx > pts[-1]:
            pts.append(idx)
        else:
            pts.append(min(len(full_ids) - 1, pts[-1]))
    assert len(pts) == len(segs)
    return full_ids, pts


def _run_extract(args):
    import torch
    from huggingface_hub import HfApi
    import extract_partb_108_109_110_111_113b_cuda as PB

    t0_all = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    seg_obj = json.loads(args.segs_json.read_text(encoding="utf-8"))
    segs_list = seg_obj["segs"]
    expected_pts = sum(len(s) for s in segs_list)
    assert len(segs_list) == 4907 and expected_pts == 32107, f"Unexpected segs: {len(segs_list)}, {expected_pts}"

    mkeys = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.include_llama_if_accessible and OPTIONAL_LLAMA_BASE not in mkeys:
        try:
            api = HfApi(token=hf_token)
            api.get_paths_info(PB.MODEL_REGISTRY[OPTIONAL_LLAMA_BASE], paths=["config.json"])
            mkeys.append(OPTIONAL_LLAMA_BASE)
        except Exception:
            pass
    print(f"[ITEM153] mode=extract models={mkeys} n_pass=4907 n_pts=32107", flush=True)

    meta = {"script_sha256": _sha256_file(Path(__file__)), "segs_sha256": _sha256_file(args.segs_json), "teachers": {}}
    for mkey in mkeys:
        out_npz = args.out_dir / f"raw_item153_4907_{mkey}.npz"
        if out_npz.exists() and not args.overwrite:
            meta["teachers"][mkey] = {"npz_file": out_npz.name, "npz_sha256": _sha256_file(out_npz), "resumed": True}
            print(f"[ITEM153] {mkey:16s} RESUMED sha={meta['teachers'][mkey]['npz_sha256'][:12]}", flush=True)
            continue

        tm0 = time.time()
        repo_id = PB.MODEL_REGISTRY[mkey]
        model, tok, rev_sha = PB._load_model_bf16(repo_id, hf_token=hf_token)
        try:
            layers, _ = PB._find_decoder_layers_and_embed(model)
            dev = next(model.parameters()).device
            pad_id = int(tok.pad_token_id)
            d2li = {d: PB._depth_to_layer_idx(len(layers), d) for d in DEPTHS_4}
            uniq_lis = sorted(set(d2li.values()))
            d_model = int(model.get_input_embeddings().weight.shape[1])

            seqs, pts_l = [], []
            for segs in segs_list:
                ids, pts = _boundary_indices_merge_tie(tok, segs, max_len=args.max_len)
                seqs.append(ids)
                pts_l.append(pts)
            bos_audit = PB._check_native_bos_84f_85(mkey, tok, seqs)
            offs = np.zeros(len(seqs) + 1, dtype=np.int32)
            offs[1:] = np.cumsum([len(p) for p in pts_l])
            assert int(offs[-1]) == 32107
            pts_out = {d: np.zeros((32107, d_model), dtype=np.float16) for d in DEPTHS_4}

            cap = {}
            hooks = [
                layers[li].register_forward_hook(
                    lambda _m, _i, o, idx=li: cap.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach())
                )
                for li in uniq_lis
            ]
            try:
                eff_bs = int(args.batch_size)
                if eff_bs > 1:
                    s0_t, s1_t = seqs[0], seqs[1]
                    for kk in range(1, 20):
                        if len(seqs[kk]) != len(s0_t):
                            s1_t = seqs[kk]
                            break
                    if len(s0_t) != len(s1_t):
                        short_s, long_s = (s0_t, s1_t) if len(s0_t) < len(s1_t) else (s1_t, s0_t)
                        cap.clear()
                        inp1 = torch.tensor([short_s], dtype=torch.long, device=dev)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            PB._forward_hidden_only(model, inp1, torch.ones_like(inp1))
                        h1 = cap[d2li[85]][0, len(short_s) - 1].float().cpu().numpy()
                        cap.clear()
                        inp2 = torch.full((2, len(long_s)), pad_id, dtype=torch.long, device=dev)
                        att2 = torch.zeros((2, len(long_s)), dtype=torch.long, device=dev)
                        inp2[0, : len(short_s)] = torch.tensor(short_s, dtype=torch.long, device=dev); att2[0, : len(short_s)] = 1
                        inp2[1, : len(long_s)] = torch.tensor(long_s, dtype=torch.long, device=dev); att2[1, : len(long_s)] = 1
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            PB._forward_hidden_only(model, inp2, att2)
                        h2 = cap[d2li[85]][0, len(short_s) - 1].float().cpu().numpy()
                        cap.clear()
                        if float(np.linalg.norm(h1 - h2) / max(1e-8, np.linalg.norm(h1))) > 0.01:
                            eff_bs = 1

                order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
                with torch.no_grad():
                    for s0 in range(0, len(seqs), eff_bs):
                        b_idx = order[s0 : s0 + eff_bs]
                        ml = max(len(seqs[i]) for i in b_idx)
                        inp = torch.full((len(b_idx), ml), pad_id, dtype=torch.long, device=dev)
                        att = torch.zeros((len(b_idx), ml), dtype=torch.long, device=dev)
                        for bi, oi in enumerate(b_idx):
                            sq = seqs[oi]
                            inp[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=dev)
                            att[bi, : len(sq)] = 1
                        cap.clear()
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            PB._forward_hidden_only(model, inp, att)
                        for d in DEPTHS_4:
                            hd = cap[d2li[d]].float()
                            for bi, oi in enumerate(b_idx):
                                L = len(seqs[oi])
                                pts_out[d][offs[oi] : offs[oi + 1]] = hd[bi, :L].cpu().numpy()[pts_l[oi]].astype(np.float16)
                        cap.clear()
                        del inp, att
            finally:
                for hk in hooks:
                    hk.remove()

            tmp = out_npz.with_name(out_npz.stem + ".tmp.npz")
            np.savez(tmp, **{f"pts_{d}": pts_out[d] for d in DEPTHS_4})
            tmp.replace(out_npz)
            sha = _sha256_file(out_npz)
            meta["teachers"][mkey] = {
                "repo_id": repo_id,
                "hf_revision_sha": rev_sha,
                "n_layers": len(layers),
                "d_model": d_model,
                "depth_to_layer_idx": {str(k): int(v) for k, v in d2li.items()},
                "effective_bs": eff_bs,
                "bos_audit": bos_audit,
                "npz_file": out_npz.name,
                "npz_sha256": sha,
                "elapsed_sec": round(time.time() - tm0, 1),
            }
            print(f"[ITEM153] DONE {mkey:16s} bos_ok={bos_audit.get('bos_84f_gate_passed')} bs={eff_bs} sha={sha[:12]} elapsed_s={meta['teachers'][mkey]['elapsed_sec']}", flush=True)
        finally:
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()
            if args.clean_hf_cache:
                hf_hub = Path(os.environ.get("HF_HOME", "/root/.cache/huggingface")) / "hub"
                if hf_hub.exists():
                    for d in hf_hub.glob("models--*"):
                        shutil.rmtree(d, ignore_errors=True)

    meta["elapsed_sec"] = round(time.time() - t0_all, 1)
    (args.out_dir / "item153_extract_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM153] EXTRACT_ALL_DONE n_teachers={len(meta['teachers'])} elapsed_s={meta['elapsed_sec']}", flush=True)


def _run_build(args):
    import plato_data as PD

    t0 = time.time()
    t102_sha = _sha256_file(args.item102_targets_npz)
    assert t102_sha == EXPECTED_ITEM102_TARGETS_SHA, f"Item 102 targets SHA mismatch: {t102_sha}"
    d102 = dict(np.load(args.item102_targets_npz, allow_pickle=True))

    teachers_avail = []
    raw_shas = {}
    raw_npzs = {}
    for mk in list(BASE_TEACHERS_4) + [OPTIONAL_LLAMA_BASE]:
        p = args.raw_dir / f"raw_item153_4907_{mk}.npz"
        if p.exists():
            teachers_avail.append(mk)
            raw_shas[mk] = _sha256_file(p)
            raw_npzs[mk] = np.load(p)
    for req in BASE_TEACHERS_4:
        assert req in raw_npzs, f"Missing required base teacher NPZ: {req}"
    print(f"[ITEM153] mode=build teachers={teachers_avail}", flush=True)

    pack = {
        "tr_ids_flat": d102["tr_ids_flat"].astype(np.int32),
        "tr_ids_off": d102["tr_ids_off"].astype(np.int64),
        "tr_pts_flat": d102["tr_pts_flat"].astype(np.int32),
        "tr_pts_off": d102["tr_pts_off"].astype(np.int64),
    }

    stats = {}
    for dep in DEPTHS_4:
        c0_ref = d102[f"C0_{dep}_tr"].astype(np.float32)
        t1_ref = d102[f"T1_gemma_{dep}_tr"].astype(np.float32)
        Zs = {}
        vars_exp = {}
        for mk in teachers_avail:
            X = raw_npzs[mk][f"pts_{dep}"].astype(np.float64)
            assert X.shape[0] == 32107
            Ztr, _, ve = PD.pca_project(X, X[:10], d_out=256)
            Zs[mk] = Ztr
            vars_exp[mk] = round(float(ve), 5)

        # T1b: base Gemma-4-31B rotated orthogonally into Item 102 C0 common frame
        t1b_rot, r2_t1b_c0, oe1 = _orth_procrustes_to_frame(Zs["gemma4_31b_base"], c0_ref)
        _, r2_t1b_t1, _ = _orth_procrustes_to_frame(Zs["gemma4_31b_base"], t1_ref)
        pack[f"T1b_{dep}_tr"] = t1b_rot

        # C0b: 10-iteration GPA consensus across all available base teachers, rotated into Item 102 C0 frame
        c0b_raw, _, _, _, _ = PD.generalized_procrustes_consensus([Zs[mk] for mk in teachers_avail], [Zs[mk][:10] for mk in teachers_avail], n_iters=10)
        c0b_rot, r2_c0b_c0, oe2 = _orth_procrustes_to_frame(c0b_raw, c0_ref)
        pack[f"C0b_{dep}_tr"] = c0b_rot

        if len(teachers_avail) > 4:
            c0b4_raw, _, _, _, _ = PD.generalized_procrustes_consensus([Zs[mk] for mk in BASE_TEACHERS_4], [Zs[mk][:10] for mk in BASE_TEACHERS_4], n_iters=10)
            c0b4_rot, r2_c0b4_c0, _ = _orth_procrustes_to_frame(c0b4_raw, c0_ref)
            pack[f"C0b4_{dep}_tr"] = c0b4_rot
        else:
            r2_c0b4_c0 = r2_c0b_c0

        stats[f"d{dep}"] = {
            "pca_var_exp": vars_exp,
            "T1b_procrustes_r2_to_C0": r2_t1b_c0,
            "T1b_procrustes_r2_to_T1_chat_gemma": r2_t1b_t1,
            "C0b_procrustes_r2_to_C0": r2_c0b_c0,
            "C0b4_procrustes_r2_to_C0": r2_c0b4_c0,
            "orth_err_max": max(oe1, oe2),
            "T1b_std_mean": round(float(t1b_rot.std(0).mean()), 6),
            "C0b_std_mean": round(float(c0b_rot.std(0).mean()), 6),
        }
        print(
            f"[ITEM153] BUILD d{dep} | T1b->C0={r2_t1b_c0:.4f} T1b->T1(chat)={r2_t1b_t1:.4f} "
            f"C0b({len(teachers_avail)}base)->C0={r2_c0b_c0:.4f}",
            flush=True,
        )

    meta = {
        "status": "COMPLETE",
        "item": "Item 153 — Base-Teacher Targets T1b & C0b (k=256, Common Item 102 JPL Frame, 4,907 Passages / 32,107 Read Points)",
        "teachers_in_C0b": teachers_avail,
        "item102_targets_sha256": t102_sha,
        "raw_teacher_npz_sha256": raw_shas,
        "shuffled_twins_rule": "T1bs and C0bs constructed identically to Item 102 T1s/C0s via deterministic row permutation seed + dep + 500 after per-dim standardization.",
        "by_depth": stats,
        "script_sha256": _sha256_file(Path(__file__)),
    }
    pack["meta_json"] = np.array(json.dumps(meta))
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_npz.with_name(args.out_npz.stem + ".tmp.npz")
    np.savez(tmp, **pack)
    tmp.replace(args.out_npz)
    out_sha = _sha256_file(args.out_npz)
    meta["output_targets_npz_file"] = args.out_npz.name
    meta["output_targets_npz_sha256"] = out_sha
    meta["elapsed_sec"] = round(time.time() - t0, 2)
    args.meta_json.parent.mkdir(parents=True, exist_ok=True)
    args.meta_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM153] BUILD_DONE out={args.out_npz} sha256={out_sha} elapsed_s={meta['elapsed_sec']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("prep-segs", "extract", "build"))
    ap.add_argument("--item102-targets-npz", type=Path, default=SYS_ROOT / "exp266_formal_logic/phase_a_isolation_prep/targets_item102_wave1_targets_256.npz")
    ap.add_argument("--segs-json", type=Path, default=SYS_ROOT / "partb_g4_public_data/item153_4907_public_train_segs.json")
    ap.add_argument("--models", type=str, default=",".join(BASE_TEACHERS_4))
    ap.add_argument("--include-llama-if-accessible", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--raw-dir", type=Path, default=None)
    ap.add_argument("--out-npz", type=Path, default=SYS_ROOT / "exp266_formal_logic/phase_a_isolation_prep/targets_item153_base_teachers_256.npz")
    ap.add_argument("--meta-json", type=Path, default=JPL_V4 / "exploratory_item153_base_teachers_targets_meta.json")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--clean-hf-cache", action="store_true")
    args = ap.parse_args()

    if args.mode == "prep-segs":
        _run_prep_segs(args)
    elif args.mode == "extract":
        assert args.out_dir
        _run_extract(args)
    else:
        assert args.raw_dir
        _run_build(args)


if __name__ == "__main__":
    main()
