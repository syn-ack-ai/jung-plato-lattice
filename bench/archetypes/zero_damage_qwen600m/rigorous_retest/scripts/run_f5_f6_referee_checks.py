"""Referee F5 & F6 Falsification Suite (SOLO on RTX 4090, ~6–8 minutes total):

1. F6.1 — Scalar Temperature Recalibration Check (`T * logits` on Base Qwen3-0.6B AND on Pure JPL-All4-Mega):
   - Fits ONE scalar temperature T via 2-fold CV (and in-sample oracle upper bound) on unmodified Base Qwen3-0.6B
     across WikiText-2 (62), code_eval (399), and Odyssey+Phantastes (380).
   - Also trains 1 seed (s=101) of `pure_jpl_all4_mega_4d` and `pure_shuf_all4_mega_4d` and computes BOTH raw NLL
     AND optimal-temperature-recalibrated NLL (`NLL(T*)`) so we prove whether JPL's NLL gain is real
     representational improvement or merely scalar temperature recalibration!
2. F5 — Pillar 3 EXACT Matched Shuffled Placebo (`p3_scratch_shuf_gpa_delta_decay`, 5 paired seeds 101..105):
   - Exact same FreshTinyLM 30.53M, exact same GPA, exact same delta-only (Δh), exact same w=1.20,
     exact same cosine decay schedule, exact same seeds 101..105 — ONLY `shuffle_geo=True`!
3. F6.2 — Plain Next-Token CE Control on the EXACT SAME `All4-Mega` passages (`pure_ce_all4_mega`, 5 seeds 101..105):
   - Uses identical LoRA (`L2..L27`, `o_proj + down_proj`, `r=16`), identical 60 steps x batch 4 on the exact
     same `All4-Mega` passages (`targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz`), trained with standard
     next-token cross-entropy (`CE`) instead of JPL transition loss, evaluated on the exact same vault!
"""
import gc
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
VAULT_OUT = ROOT / "results_vault"
EXP258_DIR = ROOT.parent / "exp258_code_lattice"
EXP257_DIR = ROOT.parent / "exp257_rigorous"
for p in (str(ROOT), str(EXP258_DIR), str(EXP257_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_rigorous as ev257  # noqa: E402
import pillar2_grpo_transition_mlp as p2  # noqa: E402
import pillar3_pretrain_scratch as p3  # noqa: E402
import run_dev_code_cuda as base258  # noqa: E402
import run_p2_jpl_5fam_4depth_showdown as s4d  # noqa: E402
import run_p2_myth_code_dual_5seed as dual  # noqa: E402
import verify_vault_p2_5seed as vp2  # noqa: E402

MODEL_ID = "Qwen/Qwen3-0.6B"
SEEDS = [101, 102, 103, 104, 105]


@torch.no_grad()
def eval_nll_with_temps(model, tok, d_c, d_m_eval, dev, temps):
    """Evaluate exact per-item NLL across a grid of scalar logit temperatures T (logits / T)."""
    model.eval()
    raw_wt2 = json.loads((EXP257_DIR / "data" / "wikitext2_raw_test.json").read_text())
    wt2_texts = [x["text"] if isinstance(x, dict) else x for x in (raw_wt2["articles"] if isinstance(raw_wt2, dict) else raw_wt2)]
    # Collect sequences for all 3 domains
    wt2_seqs = []
    for txt in wt2_texts:
        ids = tok.encode(txt, add_special_tokens=False)[:1024]
        if len(ids) >= 2:
            wt2_seqs.append(np.array(ids, dtype=np.int64))

    ev_f, ev_o = d_c["ev_ids_flat"], d_c["ev_ids_off"]
    code_seqs = [ev_f[int(ev_o[i]):int(ev_o[i + 1])].astype(np.int64)[:512]
                 for i in range(len(ev_o) - 1) if int(ev_o[i + 1]) - int(ev_o[i]) >= 2]

    mf, mo = d_m_eval["ev_ids_flat"], d_m_eval["ev_ids_off"]
    myth_seqs = [mf[int(mo[i]):int(mo[i + 1])].astype(np.int64)[:512]
                 for i in range(len(mo) - 1) if int(mo[i + 1]) - int(mo[i]) >= 2]

    def score_pool(seqs):
        n_items = len(seqs)
        n_t = len(temps)
        sums = np.zeros((n_t, n_items), dtype=np.float64)
        toks = np.zeros(n_items, dtype=np.int64)
        for i, ids in enumerate(seqs):
            inp = torch.from_numpy(ids).unsqueeze(0).to(dev)
            logits = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
            tgt = inp[0, 1:]
            toks[i] = len(ids) - 1
            for ti, T in enumerate(temps):
                sums[ti, i] = float(F.cross_entropy(logits / T, tgt, reduction="sum").item())
        tot_tok = int(toks.sum())
        oracle_nlls = [float(sums[ti].sum() / tot_tok) for ti in range(n_t)]
        best_i = int(np.argmin(oracle_nlls))
        base_i = int(np.argmin([abs(t - 1.0) for t in temps]))
        # 2-fold CV temperature (fit T on half of items, evaluate on other half)
        cv_sum = 0.0
        cv_ts = []
        half = n_items // 2
        for tr_sl, te_sl in ((slice(0, half), slice(half, n_items)), (slice(half, n_items), slice(0, half))):
            tr_nlls = [float(sums[ti, tr_sl].sum() / max(1, toks[tr_sl].sum())) for ti in range(n_t)]
            ti_best = int(np.argmin(tr_nlls))
            cv_ts.append(float(temps[ti_best]))
            cv_sum += float(sums[ti_best, te_sl].sum())
        return {
            "nll_T1": round(oracle_nlls[base_i], 6),
            "oracle_best_T": float(temps[best_i]),
            "oracle_best_nll": round(oracle_nlls[best_i], 6),
            "oracle_gain": round(oracle_nlls[best_i] - oracle_nlls[base_i], 6),
            "cv2_T": cv_ts,
            "cv2_nll": round(cv_sum / tot_tok, 6),
            "cv2_gain": round((cv_sum / tot_tok) - oracle_nlls[base_i], 6),
        }

    return {
        "wikitext2": score_pool(wt2_seqs),
        "code_eval": score_pool(code_seqs),
        "held_myth": score_pool(myth_seqs),
    }


def run_f6_temperature_check(dev):
    print("\n================ F6.1: SCALAR TEMPERATURE RECALIBRATION CHECK ================", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_31b = dict(np.load(EXP258_DIR / "targets_qwen600m_31b_gpa_gcca.npz", allow_pickle=True))
    d_m_eval = dict(np.load(CACHE / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    d_all4 = dict(np.load(CACHE / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True))

    temps = [round(0.80 + 0.02 * i, 2) for i in range(26)]  # 0.80 .. 1.30
    res = {}
    res["base_qwen06b"] = eval_nll_with_temps(model, tok, d_c, d_m_eval, dev, temps)
    print("[F6.1] BASE:", json.dumps(res["base_qwen06b"]), flush=True)

    # Also evaluate s=101 of Pure JPL-All4-Mega and Pure Shuffled All4-Mega WITH temperature optimization!
    for arm, shuf in (("pure_jpl_all4_mega_4d_s101", False), ("pure_shuf_all4_mega_4d_s101", True)):
        deltas, fro, _ = s4d.train_jpl_4d(
            model, tok, [], [], d_all4, d_c, d_31b, 101,
            jpl_depths=(30, 50, 70, 85), jpl_key_pfx="myth5_gcca", jpl_w=0.40, code_w=0.0,
            use_grpo=False, shuffle_geo=shuf,
        )
        try:
            r_arm = eval_nll_with_temps(model, tok, d_c, d_m_eval, dev, temps)
            r_arm["fro"] = fro
            res[arm] = r_arm
            print(f"[F6.1] {arm}:", json.dumps(r_arm), flush=True)
        finally:
            with torch.no_grad():
                for mod, dw_cpu in deltas:
                    mod.weight.data.sub_(dw_cpu.to(dev))
            del deltas; gc.collect(); torch.cuda.empty_cache()

    del model; gc.collect(); torch.cuda.empty_cache()
    return res


def run_f5_pillar3_matched_shuf(dev):
    print("\n================ F5: PILLAR 3 EXACT MATCHED SHUFFLED PLACEBO (GPA/delta/w=1.20/decay, 5 seeds) ================", flush=True)
    arm = "p3_scratch_shuf_gpa_delta_decay"
    runs = []
    for sd in SEEDS:
        res_p = ROOT / "results" / f"p3_{arm}_s{sd}.json"
        if not res_p.exists():
            cmd = [
                sys.executable, "-u", str(ROOT / "pillar3_pretrain_scratch.py"),
                "--arm", arm, "--seed", str(sd), "--steps", "1000", "--batch_size", "12", "--lr", "1.5e-3",
                "--scaffold_w", "1.20", "--geo_type", "gpa", "--align_mode", "delta", "--decay_scaffold", "--shuffle_geo",
            ]
            subprocess.run(cmd, check=True)
        r = json.loads(res_p.read_text())
        runs.append(r)
        print(f"[F5:P3_MATCHED_SHUF] s={sd} | code_eval={r['code_eval_nll']:.5f} WT2={r['wikitext2_nll']:.5f} blind70={r['blind_70_r2']:+.4f}", flush=True)

    p3_old = json.loads((VAULT_OUT / "vault_stageB_pillar3_5seed_summary.json").read_text())
    true_vals = np.array(p3_old["arms"]["p3_scratch_31b_gpa_delta_decay"]["code_eval_nll"]["values"], dtype=np.float64)
    shuf_vals = np.array([r["code_eval_nll"] for r in runs], dtype=np.float64)
    diff = true_vals - shuf_vals
    t_crit = 2.7764451051977987
    mean = float(diff.mean()); sd_d = float(diff.std(ddof=1)); se = sd_d / math.sqrt(5)
    t_stat = mean / se if se > 0 else 0.0
    out = {
        "arm": arm,
        "config": {"scaffold_w": 1.20, "align_mode": "delta", "geo_type": "gpa", "decay_scaffold": True, "shuffle_geo": True, "steps": 1000, "batch_size": 12, "lr": 1.5e-3},
        "seeds": SEEDS,
        "runs": runs,
        "code_eval_stats": vp2.sample_stats(shuf_vals.tolist()),
        "wikitext2_stats": vp2.sample_stats([r["wikitext2_nll"] for r in runs]),
        "contrast_true_gpa_delta_decay_minus_exact_matched_shuf": {
            "true_vals": true_vals.tolist(),
            "shuf_vals": shuf_vals.tolist(),
            "diffs": [round(float(x), 6) for x in diff],
            "mean": round(mean, 6), "sd": round(sd_d, 6),
            "ci95_lo": round(mean - t_crit * se, 6), "ci95_hi": round(mean + t_crit * se, 6),
            "t": round(t_stat, 3),
        },
    }
    print("[F5:P3_CONTRAST] TRUE GPA-delta-decay MINUS EXACT MATCHED SHUF:",
          json.dumps(out["contrast_true_gpa_delta_decay_minus_exact_matched_shuf"]), flush=True)
    return out


def run_f6_plain_ce_all4(dev):
    print("\n================ F6.2: PLAIN NEXT-TOKEN CE ON EXACT SAME ALL4-MEGA PASSAGES (5 seeds) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(dev)
    data_dir = base258.EXP257_DATA
    mbpp_all = json.loads((data_dir / "sanitized-mbpp.json").read_text())
    mbpp_dev = [t for t in mbpp_all if int(t["task_id"]) < 11 or int(t["task_id"]) > 510]
    mbpp_test = [t for t in mbpp_all if 11 <= int(t["task_id"]) <= 510]
    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_m_eval = dict(np.load(CACHE / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    d_all4 = dict(np.load(CACHE / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True))
    ids_f, ids_o = d_all4["tr_ids_flat"], d_all4["tr_ids_off"]
    n_tot = len(ids_o) - 1

    runs = []
    for sd in SEEDS:
        t0 = time.time()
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
        steps = 60
        try:
            model.train()
            for step in range(steps):
                frac = step / max(1, steps - 1)
                lr_mul = min(1.0, (step + 1) / 8.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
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

            deltas, fro_tot = [], 0.0
            for _, parent, attr, w in wrappers:
                with torch.no_grad():
                    dw = ((w.lora_B @ w.lora_A) * w.scale).to(w.base.weight.dtype)
                    fro_tot += float(torch.linalg.matrix_norm(dw.float()).item() ** 2)
                    w.base.weight.data.add_(dw)
                    deltas.append((w.base, dw.detach().cpu()))
                setattr(parent, attr, w.base)
            fro = round(math.sqrt(fro_tot), 4)
            tr_sec = round(time.time() - t0, 1)
            try:
                ev = vp2.evaluate_full_vault(model, tok, d_c, mbpp_dev, mbpp_test, data_dir)
                ev["summary"]["held_myth_nll"] = dual.eval_myth_nll(model, d_m_eval, pad_id, dev)
            finally:
                with torch.no_grad():
                    for mod, dw_cpu in deltas:
                        mod.weight.data.sub_(dw_cpu.to(dev))
                del deltas; gc.collect(); torch.cuda.empty_cache()
            ev["arm"] = "pure_ce_all4_mega"; ev["seed"] = sd; ev["fro_norm"] = fro; ev["train_sec"] = tr_sec
            (VAULT_OUT / f"p2_vault_pure_ce_all4_mega_s{sd}.json").write_text(json.dumps(ev))
            runs.append(ev)
            s = ev["summary"]
            print(f"[F6.2:PURE_CE_ALL4] s={sd} ({tr_sec}s) | HE={s['humaneval_hits']} MBPP_T={s['mbpp_test_hits']} DEV={s['dev_mbpp_hits']} WT2={s['wikitext2_nll']:.5f} CODE={s['dev_code_nll']:.5f} MYTH={s['held_myth_nll']:.5f} PROC={s['proc41_80_acc']:.4f} fro={fro}", flush=True)
        except Exception:
            for _, parent, attr, w in wrappers:
                setattr(parent, attr, w.base)
            raise
        finally:
            del wrappers, opt; gc.collect(); torch.cuda.empty_cache()

    keys = ("humaneval_pass1", "mbpp_test_pass1", "dev_mbpp_pass1", "wikitext2_nll", "dev_code_nll", "proc41_80_acc", "held_myth_nll")
    st = {k: vp2.sample_stats([r["summary"][k] for r in runs]) for k in keys}
    return {"arm": "pure_ce_all4_mega", "seeds": SEEDS, "stats": st}


def main():
    dev = torch.device("cuda")
    out = {}
    out["f6_1_temperature_check"] = run_f6_temperature_check(dev)
    out["f5_pillar3_exact_matched_shuf"] = run_f5_pillar3_matched_shuf(dev)
    out["f6_2_plain_ce_all4_mega"] = run_f6_plain_ce_all4(dev)
    p = VAULT_OUT / "referee_f5_f6_falsification_report.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\n[REFEREE F5/F6] ALL DONE! Saved {p}", flush=True)


if __name__ == "__main__":
    main()
