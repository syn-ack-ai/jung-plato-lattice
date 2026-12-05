#!/usr/bin/env python3
"""
Exploratory Item 152 (Author Reorientation Direction Section A.3, 2026-11-30 22:35 PT) —
Item 116 Chat-Template Control (`partb1` G4 BF16 Extraction + CPU Scoring).

STATUS: EXPLORATORY / DESCRIPTIVE CONTROL FOR REGISTERED ITEM 116 (`94ebdcc`, report `b03a8807`).
The registered Item 116 verdict ("base more alike") is NOT changed. Forward passes ONLY; zero training;
zero paper edits; zero Sec. 4.1 passage text stored in logs or JSON reports; stdout emits allow-listed
`[ITEM152 ...]` lines only.

Protocol (Section A.3):
  - `--mode extract`: Re-extracts the 6 chat models of Item 116 (`gemma4_31b`, `gemma4_e4b`, `qwen35_9b`,
    `qwen3_06b`, `mistral7b`, `olmo3_7b`, plus optional `llama31_8b` if requested) on the exact Sec. 4.1
    passages (`3,598` train / `1,000` eval, `400` groups), wrapping EACH passage in the model's own chat
    template as a single user turn (`[{"role": "user", "content": passage}]`, `add_generation_prompt=False`),
    and reading strictly at the EXACT character-offset-aligned passage clause-end (`pts`) and `word_mean`
    tokens (excluding any template prefix/suffix tokens!) across all 6 depths (`15/30/50/70/85/90%`) in BF16
    with `PAD_GUARD` parity vs `B=1`.
  - `--mode score`: Loads existing BF16 base states (`sec41_states_{m}_base.npz`), raw chat states
    (`sec41_states_{m}.npz`), and new chat-templated states (`sec41_chattmpl_states_{m}.npz`), and recomputes
    at all 6 depths (`15–90%`) under ALL 3 measures (`Procrustes top-256`, `Debiased CKA full-width`,
    `Ridge top-256`) with 10k joint 400-group bootstrap CIs (WITH 13 pairs and WITHOUT `gemma4_31b` 9 pairs):
      * `sim(chat_tmpl_i, chat_tmpl_j)` and `D_tmpl = sim(base_i, base_j) - sim(chat_tmpl_i, chat_tmpl_j)`
      * `sim(chat_raw, chat_tmpl)` (pure template shift within each chat model)
      * `sim(base, chat_tmpl)` vs `sim(base, chat_raw)` per family
      * Reported on BOTH primary `pts` (clause-end) AND descriptive `word_mean` reads.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import re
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

DEPTHS_6 = (15, 30, 50, 70, 85, 90)
PRIMARY_DEPTHS_4 = (30, 50, 70, 85)
CHAT_MODELS_6 = ("gemma4_31b", "gemma4_e4b", "qwen35_9b", "qwen3_06b", "mistral7b", "olmo3_7b")
UNICODE_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _wrap_and_align_passage(tok, segs: list[str], max_len: int = 2048):
    """Wrap passage in model's native chat template as a user turn and align exact clause-end & word-end token indices."""
    passage = "".join(segs)
    kwargs = dict(tokenize=False, add_generation_prompt=False)
    try:
        wrapped = tok.apply_chat_template([{"role": "user", "content": passage}], enable_thinking=False, **kwargs)
    except TypeError:
        wrapped = tok.apply_chat_template([{"role": "user", "content": passage}], **kwargs)

    # Locate exact passage substring inside wrapped chat template
    p_start = wrapped.find(passage)
    if p_start < 0:
        # Some templates strip outer whitespace from user content
        p_strip = passage.strip()
        p_start = wrapped.find(p_strip)
        if p_start < 0:
            return [], [], []
        passage_eff = p_strip
    else:
        passage_eff = passage

    enc = tok(wrapped, add_special_tokens=False, return_offsets_mapping=True)
    ids = [int(x) for x in enc["input_ids"]]
    offs = list(enc["offset_mapping"])
    bos_id = getattr(tok, "bos_token_id", None)
    assert not (bos_id is not None and len(ids) >= 2 and ids[0] == int(bos_id) and ids[1] == int(bos_id)), "Double BOS in chat template!"
    if len(ids) > max_len:
        ids = ids[:max_len]
        offs = offs[:max_len]
    T = len(ids)
    if T < 2:
        return ids, [], []

    # Map each segment end char position (strictly inside passage span) to exact token index
    pts = []
    rel_pos = 0
    for j, s in enumerate(segs):
        seg_s = rel_pos
        rel_pos += len(s)
        seg_e = min(rel_pos, len(passage_eff))
        # Trim trailing whitespace of this clause for boundary alignment (matching _boundary_token_indices acc.rstrip())
        trimmed_e = len(passage_eff[:seg_e].rstrip())
        if trimmed_e <= seg_s:
            trimmed_e = seg_e
        cs = p_start + seg_s
        ce = p_start + trimmed_e
        last_t = -1
        for ti, (ts, te) in enumerate(offs):
            if te > cs and ts < ce:
                last_t = ti
        if last_t < 0:
            return ids, [], []
        if not pts or last_t > pts[-1]:
            pts.append(last_t)
        else:
            # Keep strict 1-to-1 match with raw segs length when template causes no merge, else skip passage cleanly
            return ids, [], []

    # Word-end tokens strictly inside [p_start, p_start + len(passage_eff)]
    wends = []
    ti = 0
    for m in UNICODE_WORD_RE.finditer(passage_eff):
        ws = p_start + m.start()
        we = p_start + m.end()
        while ti < T and offs[ti][1] <= ws:
            ti += 1
        last_t = -1
        tj = ti
        while tj < T and offs[tj][0] < we:
            if offs[tj][1] > ws:
                last_t = tj
            tj += 1
        if last_t >= 1:
            wends.append(last_t)
    if not wends:
        wends = list(pts)
    return ids, pts, wends


def _run_extract(args):
    import torch
    import extract_partb_108_109_110_111_113b_cuda as PB

    t0_all = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token and Path("/root/.cache/huggingface/token").exists():
        hf_token = Path("/root/.cache/huggingface/token").read_text(encoding="utf-8").strip()

    sec41 = json.loads(args.sec41_segs_json.read_text(encoding="utf-8"))
    tr_segs = sec41["train_segs"]
    ev_segs = sec41["eval_segs"]
    mkeys = [m.strip() for m in args.models.split(",") if m.strip()]
    print(f"[ITEM152] mode=extract models={mkeys} n_tr={len(tr_segs)} n_ev={len(ev_segs)}", flush=True)

    meta_out = {"script_sha256": _sha256_file(Path(__file__)), "models": {}}
    for mkey in mkeys:
        out_npz = args.out_dir / f"sec41_chattmpl_states_{mkey}.npz"
        if out_npz.exists() and not args.overwrite:
            print(f"[ITEM152] {mkey} ALREADY EXISTS -> skipping (use --overwrite to rerun)", flush=True)
            continue
        assert mkey in PB.MODEL_REGISTRY, f"Unknown model key: {mkey}"
        repo_id = PB.MODEL_REGISTRY[mkey]
        tm0 = time.time()
        model, tok, rev_sha = PB._load_model_bf16(repo_id, hf_token=hf_token)
        assert getattr(tok, "chat_template", None), f"Model {mkey} has no chat_template!"
        try:
            layers, _ = PB._find_decoder_layers_and_embed(model)
            dev = next(model.parameters()).device
            pad_id = int(tok.pad_token_id)
            d2li = {d: PB._depth_to_layer_idx(len(layers), d) for d in DEPTHS_6}
            uniq_lis = sorted(set(d2li.values()))
            d_model = int(model.get_input_embeddings().weight.shape[1])

            @torch.no_grad()
            def _extract_split(segs_list, split_tag):
                N = len(segs_list)
                seqs, pts_l, wends_l = [], [], []
                ok_flags = np.zeros(N, dtype=bool)
                cnts = np.zeros(N, dtype=np.int32)
                for i, segs in enumerate(segs_list):
                    ids, pts, wends = _wrap_and_align_passage(tok, segs, max_len=args.max_len)
                    if len(pts) == len(segs) and len(ids) >= 2:
                        ok_flags[i] = True
                        cnts[i] = len(pts)
                        seqs.append(ids)
                        pts_l.append(pts)
                        wends_l.append(wends)

                offs = np.zeros(len(seqs) + 1, dtype=np.int32)
                offs[1:] = np.cumsum([len(p) for p in pts_l])
                pts_out = {d: np.zeros((int(offs[-1]), d_model), dtype=np.float16) for d in DEPTHS_6}
                wm_out = {d: np.zeros((N, d_model), dtype=np.float16) for d in DEPTHS_6}
                valid_i = np.where(ok_flags)[0]

                cap = {}
                hooks = [
                    layers[li].register_forward_hook(
                        lambda _m, _i, o, idx=li: cap.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach())
                    )
                    for li in uniq_lis
                ]
                try:
                    eff_bs = int(args.batch_size)
                    if eff_bs > 1 and len(seqs) >= 2:
                        s0_t, s1_t = seqs[0], seqs[1]
                        for kk in range(1, min(len(seqs), 20)):
                            if len(seqs[kk]) != len(s0_t):
                                s1_t = seqs[kk]
                                break
                        if len(s0_t) != len(s1_t):
                            short_s, long_s = (s0_t, s1_t) if len(s0_t) < len(s1_t) else (s1_t, s0_t)
                            cap.clear()
                            inp1 = torch.tensor([short_s], dtype=torch.long, device=dev)
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                PB._forward_hidden_only(model, inp1, torch.ones_like(inp1))
                            h1 = cap[d2li[DEPTHS_6[-1]]][0, len(short_s) - 1].float().cpu().numpy()
                            cap.clear()
                            inp2 = torch.full((2, len(long_s)), pad_id, dtype=torch.long, device=dev)
                            att2 = torch.zeros((2, len(long_s)), dtype=torch.long, device=dev)
                            inp2[0, : len(short_s)] = torch.tensor(short_s, dtype=torch.long, device=dev); att2[0, : len(short_s)] = 1
                            inp2[1, : len(long_s)] = torch.tensor(long_s, dtype=torch.long, device=dev); att2[1, : len(long_s)] = 1
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                PB._forward_hidden_only(model, inp2, att2)
                            h2 = cap[d2li[DEPTHS_6[-1]]][0, len(short_s) - 1].float().cpu().numpy()
                            cap.clear()
                            rd = float(np.linalg.norm(h1 - h2) / max(1e-8, np.linalg.norm(h1)))
                            if rd > 0.01:
                                eff_bs = 1

                    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
                    for s0 in range(0, len(seqs), eff_bs):
                        b_idx = order[s0 : s0 + eff_bs]
                        ml = max(len(seqs[i]) for i in b_idx)
                        inp = torch.full((len(b_idx), ml), pad_id, dtype=torch.long, device=dev)
                        att = torch.zeros((len(b_idx), ml), dtype=torch.long, device=dev)
                        for bi, vi in enumerate(b_idx):
                            sq = seqs[vi]
                            inp[bi, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=dev)
                            att[bi, : len(sq)] = 1
                        cap.clear()
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            PB._forward_hidden_only(model, inp, att)
                        for d in DEPTHS_6:
                            hd = cap[d2li[d]].float()
                            for bi, vi in enumerate(b_idx):
                                L = len(seqs[vi])
                                hs = hd[bi, :L].cpu().numpy()
                                pts_out[d][offs[vi] : offs[vi + 1]] = hs[pts_l[vi]].astype(np.float16)
                                wm_out[d][valid_i[vi]] = hs[wends_l[vi]].mean(axis=0).astype(np.float16)
                        cap.clear()
                        del inp, att
                finally:
                    for hk in hooks:
                        hk.remove()
                print(f"[ITEM152] {mkey:12s} {split_tag} ok={int(ok_flags.sum())}/{N} pts={int(offs[-1])} bs={eff_bs}", flush=True)
                return ok_flags, cnts, pts_out, wm_out

            tr_ok, tr_cnt, tr_pts, tr_wm = _extract_split(tr_segs, "tr")
            ev_ok, ev_cnt, ev_pts, ev_wm = _extract_split(ev_segs, "ev")
            pack = {"tr_ok": tr_ok, "tr_cnt": tr_cnt, "ev_ok": ev_ok, "ev_cnt": ev_cnt}
            for d in DEPTHS_6:
                pack[f"tr_pts_{d}"] = tr_pts[d]
                pack[f"ev_pts_{d}"] = ev_pts[d]
                pack[f"tr_word_mean_{d}"] = tr_wm[d]
                pack[f"ev_word_mean_{d}"] = ev_wm[d]
            tmp = out_npz.with_name(out_npz.stem + ".tmp.npz")
            np.savez(tmp, **pack)
            tmp.replace(out_npz)
            meta_out["models"][mkey] = {
                "repo_id": repo_id,
                "hf_revision_sha": rev_sha,
                "tr_ok": int(tr_ok.sum()),
                "ev_ok": int(ev_ok.sum()),
                "npz_sha256": _sha256_file(out_npz),
                "elapsed_sec": round(time.time() - tm0, 1),
            }
            print(f"[ITEM152] DONE {mkey:12s} sha={meta_out['models'][mkey]['npz_sha256'][:12]} elapsed_s={meta_out['models'][mkey]['elapsed_sec']}", flush=True)
        finally:
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()
            if args.clean_hf_cache:
                hf_hub = Path(os.environ.get("HF_HOME", "/root/.cache/huggingface")) / "hub"
                if hf_hub.exists():
                    for d in hf_hub.glob("models--*"):
                        shutil.rmtree(d, ignore_errors=True)

    meta_out["elapsed_sec"] = round(time.time() - t0_all, 1)
    (args.out_dir / "item152_extract_meta.json").write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")
    print(f"[ITEM152] EXTRACT_ALL_DONE elapsed_s={meta_out['elapsed_sec']}", flush=True)


def _run_score(args):
    import plato_data as PD
    import run_prereg_item116_base_vs_chat_convergence_cpu as I116
    import run_exploratory_item116_supplements_cpu as SUP

    t0 = time.time()
    tr_rows = [json.loads(l) for l in open(args.plato_dir / "passages.jsonl", encoding="utf-8") if l.strip()]
    ev_rows = [json.loads(l) for l in open(args.plato_dir / "eval_passages.jsonl", encoding="utf-8") if l.strip()]

    # Load base + raw chat from --raw-states-dir and chat-templated from --tmpl-states-dir
    loaded_tmpl = {}
    loaded_raw_vs_tmpl = {}
    fams_tmpl = []
    for fam, lab, mb, mc in I116.FAMILIES_116:
        pb = args.raw_states_dir / f"sec41_states_{mb}.npz"
        pc_raw = args.raw_states_dir / f"sec41_states_{mc}.npz"
        pc_tm = args.tmpl_states_dir / f"sec41_chattmpl_states_{mc}.npz"
        assert pb.exists() and pc_raw.exists() and pc_tm.exists(), f"Missing state for {fam}: {pb}, {pc_raw}, {pc_tm}"
        loaded_tmpl[mb] = np.load(pb)
        loaded_tmpl[f"{mc}_tmpl"] = np.load(pc_tm)
        loaded_raw_vs_tmpl[mc] = np.load(pc_raw)
        loaded_raw_vs_tmpl[f"{mc}_tmpl"] = loaded_tmpl[f"{mc}_tmpl"]
        fams_tmpl.append((fam, lab, mb, f"{mc}_tmpl"))

    res_pts = SUP._run_item116_variant(loaded_tmpl, tr_rows, ev_rows, fams_tmpl, "pts", 1522026, "152_tmpl_pts")
    res_wm = SUP._run_item116_variant(loaded_tmpl, tr_rows, ev_rows, fams_tmpl, "word_mean", 1522027, "152_tmpl_wm")

    # Also measure pure template shift sim(chat_raw, chat_tmpl) per model & depth on pts
    tr_keep = np.ones(len(tr_rows), dtype=bool)
    ev_keep = np.ones(len(ev_rows), dtype=bool)
    for d in loaded_raw_vs_tmpl.values():
        tr_keep &= d["tr_ok"].astype(bool)
        ev_keep &= d["ev_ok"].astype(bool)
    ev_gids, ev_doms = [], []
    for i, r in enumerate(ev_rows):
        if ev_keep[i]:
            ns = len(r["segs"])
            ev_gids.extend([str(r["group_id"])] * ns)
            ev_doms.extend([str(r["domain"])] * ns)
    folds, gids, ng = I116._make_sec41_folds(ev_gids, ev_doms)
    cnt_g = np.bincount(gids, minlength=ng).astype(np.float64)[:, None]

    pure_tmpl_shift = {fam: {} for fam, _, _, _ in I116.FAMILIES_116}
    for dep in DEPTHS_6:
        dk = f"d{dep}"
        for fam, _, _, mc in I116.FAMILIES_116:
            d1, d2 = loaded_raw_vs_tmpl[mc], loaded_raw_vs_tmpl[f"{mc}_tmpl"]
            X1tr = I116._slice_pts_keep(d1[f"tr_pts_{dep}"], d1["tr_cnt"], d1["tr_ok"], tr_keep)
            X1ev = I116._slice_pts_keep(d1[f"ev_pts_{dep}"], d1["ev_cnt"], d1["ev_ok"], ev_keep)
            X2tr = I116._slice_pts_keep(d2[f"tr_pts_{dep}"], d2["tr_cnt"], d2["tr_ok"], tr_keep)
            X2ev = I116._slice_pts_keep(d2[f"ev_pts_{dep}"], d2["ev_cnt"], d2["ev_ok"], ev_keep)
            _, Z1, _ = PD.pca_project(X1tr, X1ev, d_out=256)
            _, Z2, _ = PD.pca_project(X2tr, X2ev, d_out=256)
            s12, t2 = I116._procrustes_dir_errors(Z1, Z2, folds, gids, ng)
            s21, t1 = I116._procrustes_dir_errors(Z2, Z1, folds, gids, ng)
            r_proc = 0.5 * ((1.0 - s12.sum() / max(1e-12, t2.sum())) + (1.0 - s21.sum() / max(1e-12, t1.sum())))
            rs12, rt2 = I116._ridge_dir_errors(Z1, Z2, folds, gids, ng)
            rs21, rt1 = I116._ridge_dir_errors(Z2, Z1, folds, gids, ng)
            r_ridge = 0.5 * ((1.0 - rs12.sum() / max(1e-12, rt2.sum())) + (1.0 - rs21.sum() / max(1e-12, rt1.sum())))
            G1 = np.zeros((ng, X1ev.shape[1]), dtype=np.float64); np.add.at(G1, gids, X1ev)
            G2 = np.zeros((ng, X2ev.shape[1]), dtype=np.float64); np.add.at(G2, gids, X2ev)
            cka = I116._debiased_linear_cka(G1 / np.maximum(1.0, cnt_g), G2 / np.maximum(1.0, cnt_g))
            pure_tmpl_shift[fam][dk] = {"procrustes": round(float(r_proc), 5), "cka": round(float(cka), 5), "ridge": round(float(r_ridge), 5)}

    rep = {
        "status": "COMPLETE",
        "exploratory_only": True,
        "descriptive_only": True,
        "registered_item116_verdict_unchanged": True,
        "item": "Item 152 — Item 116 Chat-Template Control (6 Chat Models Wrapped in Own User-Turn Chat Template)",
        "script_sha256": _sha256_file(Path(__file__)),
        "chat_template_vs_base_pts_13pairs": res_pts,
        "chat_template_vs_base_word_mean_13pairs": res_wm,
        "pure_template_shift_sim_chat_raw_vs_chat_tmpl_pts": pure_tmpl_shift,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    sp = res_pts["summary_10k_joint_boot"]["all_cross_lab"]
    print(
        f"[ITEM152 SCORE DONE] D_tmpl_pts(13)={sp['mean_D_30_50_70_85_procrustes']:+.5f} {sp['ci95_procrustes_10k_joint']} "
        f"CKA={sp['mean_D_30_50_70_85_cka']:+.5f} Ridge={sp['mean_D_30_50_70_85_ridge']:+.5f} saved -> {args.out_json}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("extract", "score"))
    ap.add_argument("--sec41-segs-json", type=Path, default=None)
    ap.add_argument("--models", type=str, default=",".join(CHAT_MODELS_6))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--clean-hf-cache", action="store_true")
    ap.add_argument("--raw-states-dir", type=Path, default=None)
    ap.add_argument("--tmpl-states-dir", type=Path, default=None)
    ap.add_argument("--plato-dir", type=Path, default=SYS_ROOT / "bench/archetypes/fluent/plato")
    ap.add_argument("--out-json", type=Path, default=JPL_V4 / "exploratory_item152_item116_chat_template_control_report.json")
    args = ap.parse_args()
    if args.mode == "extract":
        assert args.sec41_segs_json and args.out_dir
        _run_extract(args)
    else:
        assert args.raw_states_dir and args.tmpl_states_dir
        _run_score(args)


if __name__ == "__main__":
    main()
