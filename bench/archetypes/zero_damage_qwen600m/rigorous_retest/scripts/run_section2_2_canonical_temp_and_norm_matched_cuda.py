"""Section 2.2 — Canonical 5-Seed Temperature Check With BOTH Shuffled & Norm-Matched Random Placebos + Held Modern Non-Canon Prose + Dose-Matched Plain CE.

Exact requirements (Section 2.2):
  - 5 seeds (101-105), canonical FP32 evaluator.
  - Arms:
      1. `pure_jpl_all4_mega_4d`       (true arm, 5 seeds)
      2. `pure_shuf_all4_mega_4d`      (shuffled-target placebo, 5 seeds)
      3. `random_lora_matched`         (isotropic rank-16 LoRA matched EXACTLY per-matrix Frobenius norm
                                        to `pure_jpl_all4_mega_4d` on each seed 101-105, as in Exp 257!)
      4. `plain_ce_all4_wt2_matched`   (dose-matched plain CE on identical All-4 text matching WT2 gain)
      5. `plain_ce_all4_norm054_matched` (dose-matched plain CE on identical All-4 text matching fro=0.54)
      + unmodified `base_qwen06b`
  - Text sets (all 4 evaluated in exact canonical FP32):
      1. `wikitext2`          (canonical 62 articles, 512-tok chunks; Base == 3.291073)
      2. `code_eval`          (399 unseen Exp 258 Python functions; Base == 1.235318)
      3. `held_myth`          (380 Odyssey + Phantastes passages; Base == 3.765457)
      4. `modern_noncanon`    (400 held modern technical/everyday mechanism prose passages from
                               `eval_passages.jsonl` domain == `items3_mech`; zero overlap with All-4)
  - Scalar temperature T in [0.80..1.40] (step 0.02) fitted by 2-fold item-grouped CV per arm and per set.
  - Reports true minus each placebo (and vs. base & dose-matched CE) AFTER temperature scaling AND raw (T=1),
    with BOTH 5-seed paired df=4 95% t-CI AND 10k item-level paired bootstrap 95% CI.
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

import eval_rigorous as ev  # noqa: E402
import pillar2_grpo_transition_mlp as p2  # noqa: E402
import run_dev_code_cuda as base258  # noqa: E402
import run_p2_jpl_5fam_4depth_showdown as s4d  # noqa: E402

MODEL_ID = "Qwen/Qwen3-0.6B"
SEEDS = [101, 102, 103, 104, 105]
T_GRID = [round(0.80 + 0.02 * i, 2) for i in range(31)]
T1_IDX = T_GRID.index(1.0)
T_CRIT_DF4 = 2.7764451051977987


def sample_stats(vals):
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    m = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    tc = T_CRIT_DF4 if n == 5 else 1.96
    return {
        "n": n, "mean": round(m, 6), "sd": round(sd, 6),
        "ci95_lo": round(m - tc * se, 6), "ci95_hi": round(m + tc * se, 6),
        "t_stat": round(m / max(1e-12, se), 3) if sd > 0 else 0.0,
        "excludes_zero": bool((m - tc * se) > 0.0 or (m + tc * se) < 0.0),
        "values": [round(float(x), 6) for x in arr],
    }


def item_boot_nll(a_sums, b_sums, tok_counts, n_boot=10000, seed=222):
    A = np.asarray(a_sums, dtype=np.float64)
    B = np.asarray(b_sums, dtype=np.float64)
    T = np.asarray(tok_counts, dtype=np.float64)
    d_item = (A - B).mean(axis=0) if A.ndim == 2 else (A - B)
    N = len(T)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N, size=(n_boot, N))
    boots = d_item[idx].sum(axis=1) / np.maximum(1.0, T[idx].sum(axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float(np.mean(boots <= 0.0)), float(np.mean(boots >= 0.0))))
    return {
        "n_items": int(N),
        "obs_diff": round(float(d_item.sum() / max(1.0, T.sum())), 6),
        "boot_ci95_lo": round(float(lo), 6),
        "boot_ci95_hi": round(float(hi), 6),
        "boot_p": round(max(p, 1.0 / n_boot), 5),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def load_all_4_sets(tok, data_dir: Path, plato_dir: Path, d_c, d_m_eval):
    # 1. Canonical WikiText-2 (62 articles, 512-tok chunks)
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
    wt_seqs, wt_grps = [], []
    for ai, art in enumerate(articles):
        ids = tok.encode(art, add_special_tokens=False)
        for st in range(0, len(ids), 512):
            ch = ids[st : st + 512]
            if len(ch) >= 2:
                wt_seqs.append(ch); wt_grps.append(ai)

    # 2. Unseen Python code_eval (399 fns)
    ev_f, ev_o = d_c["ev_ids_flat"], d_c["ev_ids_off"]
    code_seqs = [ev_f[int(ev_o[i]):int(ev_o[i + 1])].astype(np.int64).tolist() for i in range(len(ev_o) - 1) if int(ev_o[i + 1]) - int(ev_o[i]) >= 2]
    code_grps = list(range(len(code_seqs)))

    # 3. Held myth (380 Odyssey + Phantastes)
    mf, mo = d_m_eval["ev_ids_flat"], d_m_eval["ev_ids_off"]
    myth_seqs = [mf[int(mo[i]):int(mo[i + 1])].astype(np.int64).tolist() for i in range(len(mo) - 1) if int(mo[i + 1]) - int(mo[i]) >= 2]
    myth_grps = list(range(len(myth_seqs)))

    # 4. Held modern non-canon prose (`items3_mech`, 400 everyday/technical mechanism prose passages)
    ev_rows = [json.loads(l) for l in open(plato_dir / "eval_passages.jsonl") if l.strip()]
    mod_rows = [r for r in ev_rows if r["domain"] == "items3_mech"]
    mod_seqs, mod_grps = [], []
    for i, r in enumerate(mod_rows):
        ids = tok.encode(r["text"], add_special_tokens=False)
        if len(ids) >= 2:
            mod_seqs.append(ids); mod_grps.append(i)

    return {
        "wikitext2": (wt_seqs, wt_grps),
        "code_eval": (code_seqs, code_grps),
        "held_myth": (myth_seqs, myth_grps),
        "modern_noncanon": (mod_seqs, mod_grps),
    }


@torch.no_grad()
def eval_set_cv2_fp32(model, seqs, groups, pad_id, dev, batch_size=8):
    model.eval()
    uniq_g = sorted(set(groups))
    g_to_i = {g: i for i, g in enumerate(uniq_g)}
    n_items = len(uniq_g)
    nT = len(T_GRID)
    item_nll = np.zeros((n_items, nT), dtype=np.float64)
    item_tok = np.zeros(n_items, dtype=np.int64)

    for s in range(0, len(seqs), batch_size):
        batch = seqs[s : s + batch_size]
        b_g = groups[s : s + batch_size]
        ml = max(len(x) for x in batch)
        inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((len(batch), ml), dtype=torch.long, device=dev)
        for bi, ids in enumerate(batch):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            attn[bi, : len(ids)] = 1
        logits = model(input_ids=inp, attention_mask=attn, use_cache=False).logits
        for bi, (ids, grp) in enumerate(zip(batch, b_g)):
            L = len(ids) - 1
            gi = g_to_i[grp]
            lg = logits[bi, :L].float()
            tgt = inp[bi, 1 : L + 1]
            tgt_lg = lg.gather(1, tgt.unsqueeze(1)).squeeze(1)
            item_tok[gi] += L
            for ti, T in enumerate(T_GRID):
                invT = 1.0 / T
                item_nll[gi, ti] += float((torch.logsumexp(lg * invT, dim=-1) - tgt_lg * invT).sum().item())
        del logits, inp, attn
    torch.cuda.empty_cache()

    folds = np.array([i % 2 for i in range(n_items)], dtype=np.int32)
    tot_tok = int(item_tok.sum())
    tot_by_T = item_nll.sum(axis=0) / max(1, tot_tok)
    cv2_T, item_cv2 = [], np.zeros(n_items, dtype=np.float64)
    for f in (0, 1):
        tr_m, te_m = folds != f, folds == f
        ti = int(np.argmin(item_nll[tr_m].sum(axis=0) / max(1, int(item_tok[tr_m].sum()))))
        cv2_T.append(T_GRID[ti])
        item_cv2[te_m] = item_nll[te_m, ti]
    return {
        "nll_T1": round(float(tot_by_T[T1_IDX]), 6),
        "cv2_nll": round(float(item_cv2.sum() / max(1, tot_tok)), 6),
        "cv2_T": cv2_T,
        "n_items": int(n_items),
        "n_tokens": tot_tok,
        "item_raw_sum": [round(float(x), 6) for x in item_nll[:, T1_IDX]],
        "item_cv2_sum": [round(float(x), 6) for x in item_cv2],
        "item_tok": [int(x) for x in item_tok],
    }


def eval_all_4(model, sets, pad_id, dev):
    return {sn: eval_set_cv2_fp32(model, sq, gr, pad_id, dev, batch_size=8) for sn, (sq, gr) in sets.items()}


def train_dose_ce_deltas(model, d_all4, pad_id, dev, sd: int, mode: str, target_val: float, wt2_seqs):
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
    ids_f, ids_o = d_all4["tr_ids_flat"], d_all4["tr_ids_off"]
    n_tot = len(ids_o) - 1
    rng = np.random.default_rng(sd)
    perm, cur = rng.permutation(n_tot), 0
    max_steps, hit_step = 60, 60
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

            if mode == "wt2_matched" and step == 8:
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
        return deltas, round(math.sqrt(fro_tot), 4), hit_step
    except Exception:
        for _, parent, attr, w in wrappers:
            setattr(parent, attr, w.base)
        raise
    finally:
        del wrappers, opt; gc.collect(); torch.cuda.empty_cache()


def apply_random_lora_matched_deltas(deltas_true, sd: int, rank: int = 16):
    """Exact per-matrix Frobenius-norm-matched isotropic rank-16 random LoRA control (as in Exp 257!)."""
    gen = torch.Generator(device="cpu").manual_seed(sd + 90909)
    rd_deltas, fro_sq = [], 0.0
    with torch.no_grad():
        for mod, dw_true_cpu in deltas_true:
            tgt_norm = float(torch.linalg.matrix_norm(dw_true_cpu.float()).item())
            out_f, in_f = mod.weight.shape
            A = torch.randn((rank, in_f), generator=gen, dtype=torch.float32)
            B = torch.randn((out_f, rank), generator=gen, dtype=torch.float32)
            dw = B @ A
            cur = float(torch.linalg.matrix_norm(dw).item())
            if cur > 0.0 and tgt_norm > 0.0:
                dw = dw * (tgt_norm / cur)
            fro_sq += float(torch.linalg.matrix_norm(dw).item() ** 2)
            mod.weight.data.add_(dw.to(device=mod.weight.device, dtype=mod.weight.dtype))
            rd_deltas.append((mod, dw.cpu()))
    return rd_deltas, round(math.sqrt(fro_sq), 4)


def undo_deltas(deltas, dev):
    with torch.no_grad():
        for mod, dw_cpu in deltas:
            mod.weight.data.sub_(dw_cpu.to(dev, dtype=mod.weight.dtype))
    del deltas; gc.collect(); torch.cuda.empty_cache()


def main():
    t0 = time.time()
    paths = ev.default_paths()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_31b = dict(np.load(EXP258_DIR / "targets_qwen600m_31b_gpa_gcca.npz", allow_pickle=True))
    d_m_eval = dict(np.load(CACHE / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    d_all4 = dict(np.load(CACHE / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True))
    sets = load_all_4_sets(tok, base258.EXP257_DATA, paths["plato_dir"], d_c, d_m_eval)

    base_res = eval_all_4(model, sets, pad_id, dev)
    assert abs(base_res["wikitext2"]["nll_T1"] - 3.291073) < 2e-4
    assert abs(base_res["code_eval"]["nll_T1"] - 1.235318) < 2e-4
    print("[2.2:BASE]", {k: (v["nll_T1"], v["cv2_nll"], v["cv2_T"]) for k, v in base_res.items()}, flush=True)

    arms = ("pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d", "random_lora_matched", "plain_ce_all4_wt2_matched", "plain_ce_all4_norm054_matched")
    runs = {a: [] for a in arms}
    fros = {a: [] for a in arms}

    for sd in SEEDS:
        # 1. True arm + immediately match random_lora_matched to exact per-matrix Frobenius norms!
        d_true, fro_t, _ = s4d.train_jpl_4d(
            model, tok, [], [], d_all4, d_c, d_31b, sd,
            jpl_depths=(30, 50, 70, 85), jpl_key_pfx="myth5_gcca", jpl_w=0.40, code_w=0.0,
            use_grpo=False, shuffle_geo=False,
        )
        try:
            r_t = eval_all_4(model, sets, pad_id, dev)
        finally:
            with torch.no_grad():
                for mod, dw_cpu in d_true:
                    mod.weight.data.sub_(dw_cpu.to(dev))
        runs["pure_jpl_all4_mega_4d"].append({"seed": sd, "fro": fro_t, **r_t})
        fros["pure_jpl_all4_mega_4d"].append(fro_t)
        print(f"[2.2:true s={sd} fro={fro_t}] " + " ".join(f"{k}={r_t[k]['cv2_nll']:.5f}" for k in sets), flush=True)

        # 2. Exact per-matrix norm-matched random LoRA placebo
        d_rand, fro_r = apply_random_lora_matched_deltas(d_true, sd, rank=16)
        del d_true; gc.collect(); torch.cuda.empty_cache()
        try:
            r_r = eval_all_4(model, sets, pad_id, dev)
        finally:
            undo_deltas(d_rand, dev)
        runs["random_lora_matched"].append({"seed": sd, "fro": fro_r, **r_r})
        fros["random_lora_matched"].append(fro_r)
        print(f"[2.2:rand s={sd} fro={fro_r}] " + " ".join(f"{k}={r_r[k]['cv2_nll']:.5f}" for k in sets), flush=True)

        # 3. Shuffled placebo
        d_shuf, fro_s, _ = s4d.train_jpl_4d(
            model, tok, [], [], d_all4, d_c, d_31b, sd,
            jpl_depths=(30, 50, 70, 85), jpl_key_pfx="myth5_gcca", jpl_w=0.40, code_w=0.0,
            use_grpo=False, shuffle_geo=True,
        )
        try:
            r_s = eval_all_4(model, sets, pad_id, dev)
        finally:
            undo_deltas(d_shuf, dev)
        runs["pure_shuf_all4_mega_4d"].append({"seed": sd, "fro": fro_s, **r_s})
        fros["pure_shuf_all4_mega_4d"].append(fro_s)
        print(f"[2.2:shuf s={sd} fro={fro_s}] " + " ".join(f"{k}={r_s[k]['cv2_nll']:.5f}" for k in sets), flush=True)

        # 4. Dose-matched plain CE (WT2-matched step 8 & norm054-matched)
        for aname, mode, tgt in (("plain_ce_all4_wt2_matched", "wt2_matched", 0.0), ("plain_ce_all4_norm054_matched", "norm_matched", 0.54)):
            d_ce, fro_ce, stp = train_dose_ce_deltas(model, d_all4, pad_id, dev, sd, mode, tgt, sets["wikitext2"][0])
            try:
                r_ce = eval_all_4(model, sets, pad_id, dev)
            finally:
                undo_deltas(d_ce, dev)
            runs[aname].append({"seed": sd, "fro": fro_ce, "step": stp, **r_ce})
            fros[aname].append(fro_ce)
            print(f"[2.2:{aname} s={sd} fro={fro_ce}] " + " ".join(f"{k}={r_ce[k]['cv2_nll']:.5f}" for k in sets), flush=True)

    # Compute exact contrasts (raw & cv2 temperature-scaled) with 5-seed CI + 10k item bootstrap CI
    def contrast(a_key, b_key_or_base, set_k):
        a_rs = [r[set_k] for r in runs[a_key]]
        b_rs = [base_res[set_k] for _ in SEEDS] if b_key_or_base == "base" else [r[set_k] for r in runs[b_key_or_base]]
        return {
            "raw_T1": {
                "seed_ci": sample_stats([x["nll_T1"] - y["nll_T1"] for x, y in zip(a_rs, b_rs)]),
                "item_ci": item_boot_nll([x["item_raw_sum"] for x in a_rs], [y["item_raw_sum"] for y in b_rs], base_res[set_k]["item_tok"]),
            },
            "temp_scaled_cv2": {
                "seed_ci": sample_stats([x["cv2_nll"] - y["cv2_nll"] for x, y in zip(a_rs, b_rs)]),
                "item_ci": item_boot_nll([x["item_cv2_sum"] for x in a_rs], [y["item_cv2_sum"] for y in b_rs], base_res[set_k]["item_tok"]),
            },
        }

    table = {}
    for sk in sets:
        table[sk] = {
            "base": {k: v for k, v in base_res[sk].items() if not k.startswith("item_")},
            "arms_mean": {
                a: {
                    "mean_fro": round(float(np.mean(fros[a])), 4),
                    "nll_T1": sample_stats([r[sk]["nll_T1"] for r in runs[a]]),
                    "cv2_nll": sample_stats([r[sk]["cv2_nll"] for r in runs[a]]),
                    "mean_T": round(float(np.mean([0.5 * (r[sk]["cv2_T"][0] + r[sk]["cv2_T"][1]) for r in runs[a]])), 4),
                }
                for a in arms
            },
            "contrasts": {
                "true_minus_shuf": contrast("pure_jpl_all4_mega_4d", "pure_shuf_all4_mega_4d", sk),
                "true_minus_random_norm_matched": contrast("pure_jpl_all4_mega_4d", "random_lora_matched", sk),
                "true_minus_base": contrast("pure_jpl_all4_mega_4d", "base", sk),
                "shuf_minus_base": contrast("pure_shuf_all4_mega_4d", "base", sk),
                "random_norm_matched_minus_base": contrast("random_lora_matched", "base", sk),
                "true_minus_ce_wt2_matched": contrast("pure_jpl_all4_mega_4d", "plain_ce_all4_wt2_matched", sk),
                "true_minus_ce_norm054_matched": contrast("pure_jpl_all4_mega_4d", "plain_ce_all4_norm054_matched", sk),
                "ce_wt2_minus_base": contrast("plain_ce_all4_wt2_matched", "base", sk),
                "ce_norm054_minus_base": contrast("plain_ce_all4_norm054_matched", "base", sk),
            },
        }

    out = {
        "section": "2.2_canonical_5seed_temperature_with_norm_matched_random_and_modern_noncanon",
        "evaluator_sha256": ev.evaluator_sha256(),
        "seeds": SEEDS,
        "text_sets": list(sets.keys()),
        "modern_noncanon_source": "eval_passages.jsonl domain=='items3_mech' (400 modern everyday/technical mechanism prose passages, disjoint from All-4)",
        "results_by_set": table,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = VAULT_OUT / "section2_2_canonical_temp_all4_and_controls_report.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[SECTION 2.2] ALL DONE in {time.time()-t0:.1f}s! Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
