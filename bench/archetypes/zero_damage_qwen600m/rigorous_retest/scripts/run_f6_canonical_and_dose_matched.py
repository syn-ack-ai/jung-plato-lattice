"""Referee Leftover Items 7 & 8 (Solo CUDA on RTX 4090 — run AFTER active Phase B queue):

Item 7 — 5-Seed Scalar Temperature Check on Exact Canonical `eval_rigorous.py` Evaluators:
  - Asserts `Base Qwen3-0.6B` canonical `WikiText-2` NLL == `3.291073` (exact 62-article 512-token
    chunked evaluator, fixing the raw-line 3.670 bug in F6.1!).
  - Evaluates Base, `pure_jpl_all4_mega_4d` (all 5 seeds 101..105), and `pure_shuf_all4_mega_4d`
    (all 5 seeds 101..105) across 2-fold CV scalar temperature `T in [0.80..1.40]` on:
      * Canonical `WikiText-2` (62 articles, 512-tok chunks)
      * Unseen `code_eval` (399 functions)
      * Held-out `held_myth` (Odyssey + Phantastes)

Item 8 — Dose-Matched Plain Next-Token CE on Identical `All-4 Mega` Passages (5 seeds each):
  - (a) `plain_ce_all4_wt2_matched`: stops at the exact step where canonical `WikiText-2` gain
        equals `Pure All-4`'s `-0.02243` nats (~`WT2 = 3.26864`).
  - (b) `plain_ce_all4_norm054_matched`: exact update Frobenius norm `||ΔW||_F = 0.5400`
        (matching `Pure All-4`'s `0.54`).
  - Evaluates FULL vault across all 5 seeds `101..105` and computes exact 10k paired item-level
    bootstrap on **Pooled 591 coding tasks** (`pure_jpl_all4_mega_4d` minus dose-matched CE)!
"""
import gc
import json
import math
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
VAULT_OUT = ROOT / "results_vault"
VAULT_OUT.mkdir(parents=True, exist_ok=True)
EXP258_DIR = ROOT.parent / "exp258_code_lattice"
EXP257_DIR = ROOT.parent / "exp257_rigorous"
for p in (str(ROOT), str(EXP258_DIR), str(EXP257_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pillar2_grpo_with_31b_delta as p2  # noqa: E402
import run_dev_code_cuda as base258  # noqa: E402
import run_p2_dual_myth_code_5seed as dual  # noqa: E402
import run_p2_jpl_5fam_4depth_showdown as s4d  # noqa: E402
import verify_vault_p2_5seed as vp2  # noqa: E402

MODEL_ID = "Qwen/Qwen3-0.6B"
SEEDS = [101, 102, 103, 104, 105]
T_GRID = [round(0.80 + 0.02 * i, 2) for i in range(31)]  # 0.80 .. 1.40


def load_canonical_wt2_chunks(tok, data_dir: Path, chunk_len: int = 512):
    """EXACT same 62-article 512-token chunking as `eval_rigorous.eval_wikitext2_nll`."""
    lines = json.loads((data_dir / "wikitext2_raw_test.json").read_text())
    articles, cur = [], []
    for line in lines:
        if re.match(r"^\s*=\s[^=]+=\s*$", line) and cur:
            txt = "".join(cur).strip()
            if len(txt) >= 100:
                articles.append(txt)
            cur = [line]
        else:
            cur.append(line)
    if cur:
        txt = "".join(cur).strip()
        if len(txt) >= 100:
            articles.append(txt)
    chunks, chunk_art = [], []
    for ai, art in enumerate(articles):
        ids = tok.encode(art, add_special_tokens=False)
        for st in range(0, len(ids), chunk_len):
            ch = ids[st : st + chunk_len]
            if len(ch) >= 2:
                chunks.append(ch)
                chunk_art.append(ai)
    return articles, chunks, chunk_art


@torch.no_grad()
def eval_temp_grid_fp32(model, seq_list, groups, dev):
    """Exact FP32 per-item NLL across T_GRID with 2-fold CV by group."""
    model.eval()
    uniq_g = sorted(set(groups))
    g_to_fold = {g: (i % 2) for i, g in enumerate(uniq_g)}
    nT = len(T_GRID)
    f_nll = np.zeros((2, nT), dtype=np.float64)
    f_tok = np.zeros(2, dtype=np.int64)
    t1_idx = T_GRID.index(1.0)

    for ids, grp in zip(seq_list, groups):
        arr = np.asarray(ids[:1024], dtype=np.int64)
        if len(arr) < 2:
            continue
        inp = torch.from_numpy(arr).unsqueeze(0).to(dev)
        logits = model(input_ids=inp, use_cache=False).logits[0, :-1].float()
        tgt = inp[0, 1:]
        fold = g_to_fold[grp]
        f_tok[fold] += len(tgt)
        for ti, T in enumerate(T_GRID):
            f_nll[fold, ti] += float(F.cross_entropy(logits / T, tgt, reduction="sum").item())

    tot_tok = int(f_tok.sum())
    tot_nll = f_nll.sum(axis=0) / max(1, tot_tok)
    best_i = int(np.argmin(tot_nll))

    cv_T, cv_num = [], 0.0
    for f in (0, 1):
        tr_f = 1 - f
        ti = int(np.argmin(f_nll[tr_f] / max(1, f_tok[tr_f])))
        cv_T.append(T_GRID[ti])
        cv_num += float(f_nll[f, ti])
    cv_nll = cv_num / max(1, tot_tok)
    return {
        "nll_T1": round(float(tot_nll[t1_idx]), 6),
        "oracle_best_T": T_GRID[best_i],
        "oracle_best_nll": round(float(tot_nll[best_i]), 6),
        "cv2_T": cv_T,
        "cv2_nll": round(float(cv_nll), 6),
        "total_tokens": tot_tok,
    }


def quick_canonical_wt2_nll(model, wt2_chunks, dev) -> float:
    model.eval()
    tot_nll, tot_tok = 0.0, 0
    with torch.no_grad():
        for ch in wt2_chunks:
            inp = torch.tensor([ch], dtype=torch.long, device=dev)
            lg = model(input_ids=inp, use_cache=False).logits[0, :-1].float()
            tot_nll += float(F.cross_entropy(lg, inp[0, 1:], reduction="sum").item())
            tot_tok += len(ch) - 1
    return tot_nll / max(1, tot_tok)


def paired_item_boot_pooled(a_runs, b_runs, n_boot=10000, seed=42):
    def get_vec(r):
        return np.array(r["humaneval_bool"] + r["mbpp_test_bool"] + r["dev_mbpp_bool"], dtype=np.float64)
    A = np.stack([get_vec(r) for r in a_runs], axis=0)
    B = np.stack([get_vec(r) for r in b_runs], axis=0)
    d_item = (A - B).mean(axis=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, 591, size=(n_boot, 591))
    boots = d_item[idx].sum(axis=1)
    p_boot = min(1.0, 2.0 * min(float(np.mean(boots <= 0.0)), float(np.mean(boots >= 0.0))))
    seed_diffs = A.sum(axis=1) - B.sum(axis=1)
    return {
        "mean_a_tasks": round(float(A.sum(axis=1).mean()), 2),
        "mean_b_tasks": round(float(B.sum(axis=1).mean()), 2),
        "diff_tasks": round(float(seed_diffs.mean()), 2),
        "seed_sd": round(float(seed_diffs.std(ddof=1)), 2),
        "boot_ci95_tasks": [round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)],
        "item_boot_p": round(max(p_boot, 1.0 / n_boot), 4),
    }


def main():
    t0 = time.time()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)

    data_dir = base258.EXP257_DATA
    mbpp_all = json.loads((data_dir / "sanitized-mbpp.json").read_text())
    mbpp_dev = [t for t in mbpp_all if int(t["task_id"]) < 11 or int(t["task_id"]) > 510]
    mbpp_test = [t for t in mbpp_all if 11 <= int(t["task_id"]) <= 510]

    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_31b = dict(np.load(EXP258_DIR / "targets_qwen600m_31b_gpa_gcca.npz", allow_pickle=True))
    d_m_eval = dict(np.load(CACHE / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    d_all4 = dict(np.load(CACHE / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True))

    _, wt2_chunks, wt2_grps = load_canonical_wt2_chunks(tok, data_dir, chunk_len=512)
    ev_f, ev_o = d_c["ev_ids_flat"], d_c["ev_ids_off"]
    code_seqs = [ev_f[int(ev_o[i]):int(ev_o[i + 1])].tolist() for i in range(len(ev_o) - 1)]
    code_grps = list(range(len(code_seqs)))
    mf, mo = d_m_eval["ev_ids_flat"], d_m_eval["ev_ids_off"]
    myth_seqs = [mf[int(mo[i]):int(mo[i + 1])].tolist() for i in range(len(mo) - 1)]
    myth_grps = list(range(len(myth_seqs)))

    # ================= ITEM 7: 5-SEED CANONICAL TEMPERATURE CHECK =================
    base_temp = {
        "wikitext2_canonical": eval_temp_grid_fp32(model, wt2_chunks, wt2_grps, dev),
        "code_eval": eval_temp_grid_fp32(model, code_seqs, code_grps, dev),
        "held_myth": eval_temp_grid_fp32(model, myth_seqs, myth_grps, dev),
    }
    base_wt2 = base_temp["wikitext2_canonical"]["nll_T1"]
    print(f"[ITEM 7] Base canonical WT2={base_wt2:.6f} (must match 3.291073)", flush=True)
    assert abs(base_wt2 - 3.291073) < 2e-4, f"Canonical WT2 mismatch: got {base_wt2}"

    item7 = {"base_qwen06b": base_temp, "pure_jpl_all4_mega_4d": [], "pure_shuf_all4_mega_4d": []}
    for arm_k, shuf in (("pure_jpl_all4_mega_4d", False), ("pure_shuf_all4_mega_4d", True)):
        for sd in SEEDS:
            deltas, fro, _ = s4d.train_jpl_4d(
                model, tok, [], [], d_all4, d_c, d_31b, sd,
                jpl_depths=(30, 50, 70, 85), jpl_key_pfx="myth5_gcca", jpl_w=0.40, code_w=0.0,
                use_grpo=False, shuffle_geo=shuf,
            )
            try:
                res = {
                    "seed": sd, "fro": fro,
                    "wikitext2_canonical": eval_temp_grid_fp32(model, wt2_chunks, wt2_grps, dev),
                    "code_eval": eval_temp_grid_fp32(model, code_seqs, code_grps, dev),
                    "held_myth": eval_temp_grid_fp32(model, myth_seqs, myth_grps, dev),
                }
            finally:
                with torch.no_grad():
                    for mod, dw_cpu in deltas:
                        mod.weight.data.sub_(dw_cpu.to(dev))
                del deltas; gc.collect(); torch.cuda.empty_cache()
            item7[arm_k].append(res)
            print(
                f"[ITEM 7:{arm_k}] s={sd} fro={fro:.4f} | "
                f"WT2 T1={res['wikitext2_canonical']['nll_T1']:.5f} cv2={res['wikitext2_canonical']['cv2_nll']:.5f} | "
                f"CODE T1={res['code_eval']['nll_T1']:.5f} cv2={res['code_eval']['cv2_nll']:.5f}",
                flush=True,
            )

    # Summarize 5-seed paired temperature-calibrated contrast (All-4 vs Shuf & vs Base)
    item7_summary = {}
    for metric in ("wikitext2_canonical", "code_eval", "held_myth"):
        b_cv = base_temp[metric]["cv2_nll"]
        j_t1 = [r[metric]["nll_T1"] for r in item7["pure_jpl_all4_mega_4d"]]
        j_cv = [r[metric]["cv2_nll"] for r in item7["pure_jpl_all4_mega_4d"]]
        s_t1 = [r[metric]["nll_T1"] for r in item7["pure_shuf_all4_mega_4d"]]
        s_cv = [r[metric]["cv2_nll"] for r in item7["pure_shuf_all4_mega_4d"]]
        item7_summary[metric] = {
            "base_T1": base_temp[metric]["nll_T1"],
            "base_cv2": b_cv,
            "jpl_T1": vp2.sample_stats(j_t1),
            "jpl_cv2": vp2.sample_stats(j_cv),
            "shuf_T1": vp2.sample_stats(s_t1),
            "shuf_cv2": vp2.sample_stats(s_cv),
            "jpl_minus_shuf_T1": vp2.sample_stats([a - b for a, b in zip(j_t1, s_t1)]),
            "jpl_minus_shuf_cv2": vp2.sample_stats([a - b for a, b in zip(j_cv, s_cv)]),
            "jpl_minus_base_cv2": vp2.sample_stats([a - b_cv for a in j_cv]),
        }
    item7["summary_5seed"] = item7_summary

    # ================= ITEM 8: DOSE-MATCHED PLAIN NEXT-TOKEN CE ON ALL-4 =================
    ids_f, ids_o = d_all4["tr_ids_flat"], d_all4["tr_ids_off"]
    n_tot = len(ids_o) - 1
    target_wt2 = base_wt2 - 0.02243  # match Pure All-4's -0.02243 WT2 gain
    jpl_runs = [json.loads((VAULT_OUT / f"p2_vault_pure_jpl_all4_mega_4d_s{s}.json").read_text()) for s in SEEDS]

    item8 = {}
    for arm_name, mode, target_val in (
        ("plain_ce_all4_wt2_matched", "wt2_matched", target_wt2),
        ("plain_ce_all4_norm054_matched", "norm_matched", 0.54),
    ):
        runs = []
        for sd in SEEDS:
            ts = time.time()
            torch.manual_seed(sd); np.random.seed(sd); random.seed(sd)
            for prm in model.parameters():
                prm.requires_grad_(False)
            wrappers, train_params = [], []
            for li in p2.ACTIVE_LAYERS:
                layer = model.model.layers[li]
                for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
                    w = p2.ToggleLoRALinear(getattr(parent, attr), r=16, alpha=16.0)
                    setattr(parent, attr, w)
                    wrappers.append((f"L{li}.{mname}", parent, attr, w))
                    train_params.extend([w.lora_A, w.lora_B])
            opt = torch.optim.AdamW(train_params, lr=1.5e-4, weight_decay=0.01, betas=(0.9, 0.95))
            rng = np.random.default_rng(sd)
            perm, cur = rng.permutation(n_tot), 0
            max_steps = 60
            hit_step = max_steps
            try:
                model.train()
                for step in range(1, max_steps + 1):
                    frac = (step - 1) / max(1, max_steps - 1)
                    lr_mul = min(1.0, step / 8.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                    opt.param_groups[0]["lr"] = 1.5e-4 * lr_mul
                    opt.zero_grad(set_to_none=True)
                    batch = []
                    while len(batch) < 4:
                        if cur >= len(perm):
                            perm, cur = rng.permutation(n_tot), 0
                        pi = int(perm[cur]); cur += 1
                        ids = ids_f[int(ids_o[pi]):int(ids_o[pi + 1])].astype(np.int64)[:512]
                        if len(ids) >= 8:
                            batch.append(ids)
                    ml = max(len(x) for x in batch)
                    inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
                    att = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
                    lbl = torch.full((len(batch), ml), -100, dtype=torch.long, device=dev)
                    for bi, ids in enumerate(batch):
                        inp[bi, :len(ids)] = torch.from_numpy(ids).to(dev)
                        att[bi, :len(ids)] = 1
                        lbl[bi, :len(ids)] = torch.from_numpy(ids).to(dev)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits
                    loss = F.cross_entropy(lg[:, :-1, :].float().reshape(-1, lg.size(-1)), lbl[:, 1:].reshape(-1), ignore_index=-100)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                    opt.step()

                    if mode == "wt2_matched" and step in (2, 4, 6, 8, 10, 12, 15, 18, 22, 26, 30, 40, 50, 60):
                        cur_wt2 = quick_canonical_wt2_nll(model, wt2_chunks, dev)
                        model.train()
                        if cur_wt2 <= target_val:
                            hit_step = step
                            break
                    elif mode == "norm_matched":
                        fro_now = math.sqrt(sum(float(torch.linalg.matrix_norm(((w.lora_B @ w.lora_A) * w.scale).detach().float()).item() ** 2) for _, _, _, w in wrappers))
                        if fro_now >= target_val:
                            fix = target_val / max(1e-12, fro_now)
                            with torch.no_grad():
                                for _, _, _, w in wrappers:
                                    w.lora_B.mul_(fix)
                            hit_step = step
                            break

                deltas, fro_tot = [], 0.0
                for _, parent, attr, w in wrappers:
                    with torch.no_grad():
                        dw = ((w.lora_B @ w.lora_A) * w.scale).to(w.base.weight.dtype)
                        fro_tot += float(torch.linalg.matrix_norm(dw.float()).item() ** 2)
                        w.base.weight.data.add_(dw)
                        deltas.append((w.base, dw.detach().cpu()))
                    setattr(parent, attr, w.base)
                fro = round(math.sqrt(fro_tot), 4)
                tr_sec = round(time.time() - ts, 1)
                try:
                    ev = vp2.evaluate_full_vault(model, tok, d_c, mbpp_dev, mbpp_test, data_dir)
                    ev["summary"]["held_myth_nll"] = dual.eval_myth_nll(model, d_m_eval, pad_id, dev)
                finally:
                    with torch.no_grad():
                        for mod, dw_cpu in deltas:
                            mod.weight.data.sub_(dw_cpu.to(dev))
                    del deltas; gc.collect(); torch.cuda.empty_cache()
                ev["arm"] = arm_name; ev["seed"] = sd; ev["fro_norm"] = fro; ev["stop_step"] = hit_step; ev["train_sec"] = tr_sec
                (VAULT_OUT / f"p2_vault_{arm_name}_s{sd}.json").write_text(json.dumps(ev))
                runs.append(ev)
                sm = ev["summary"]
                pooled = sum(ev["humaneval_bool"]) + sum(ev["mbpp_test_bool"]) + sum(ev["dev_mbpp_bool"])
                print(
                    f"[ITEM 8:{arm_name}] s={sd} step={hit_step} fro={fro:.4f} | "
                    f"POOLED={pooled}/591 WT2={sm['wikitext2_nll']:.5f} CODE={sm['dev_code_nll']:.5f} PROC={sm['proc41_80_acc']:.4f}",
                    flush=True,
                )
            except Exception:
                for _, parent, attr, w in wrappers:
                    setattr(parent, attr, w.base)
                raise
            finally:
                del wrappers, opt; gc.collect(); torch.cuda.empty_cache()

        keys = ("humaneval_pass1", "mbpp_test_pass1", "dev_mbpp_pass1", "wikitext2_nll", "dev_code_nll", "proc41_80_acc", "held_myth_nll")
        item8[arm_name] = {
            "mode": mode, "target": round(float(target_val), 5), "seeds": SEEDS,
            "mean_fro": round(float(np.mean([r["fro_norm"] for r in runs])), 4),
            "mean_stop_step": round(float(np.mean([r["stop_step"] for r in runs])), 2),
            "stats": {k: vp2.sample_stats([r["summary"][k] for r in runs]) for k in keys},
            "contrast_jpl_all4_minus_this_pooled591": paired_item_boot_pooled(jpl_runs, runs),
        }

    out = {"elapsed_sec": round(time.time() - t0, 1), "item7_5seed_canonical_temp": item7, "item8_dose_matched_plain_ce": item8}
    out_p = VAULT_OUT / "referee_items7_8_canonical_temp_and_dose_ce.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[ITEMS 7&8] ALL DONE in {time.time()-t0:.1f}s! Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
