"""Add `kl_only` ("any adapter at all" baseline under conditions a/b/c + cond-b dose curve)
and explicit per-seed JSON records across `{true_stratified_r3, shuffle_within_domain, kl_only}`
to `exp257_cancellation_diagnostic_report.json` (Referee Note #3 & #4).

Trains `kl_only` across all 5 seeds (101..105) with the EXACT `recipe_rigorous.py` hyperparameters
(`rank=24, steps=360, lr=2.4e-4, kl_w=3.20, w30=0.0, w50=0.0, perp_w=0.0`, ACTIVE_LAYERS=L2..L20),
saves unmerged adapters `results_cancellation_diag/adapters/kl_only_s{seed}.pt`, evaluates them in
exact canonical FP32 using `eval_exp257_cancellation_temp_and_entropy_cuda.py`, and merges:
  - exact architectural mechanism clarification (`LAYER_30=8`, `LAYER_50=14`, `L15..20` receive zero
    geometry gradient [`allow_unused -> None`] and are trained by the KL anchor alone)
  - `kl_only` per-condition (`a/b/c`) & cond-`(b)` dose curves + `fro_L2_14` / `fro_L15_20` norms
  - paired-by-seed contrasts `true(b) - kl_only(b)`, `shuf(b) - kl_only(b)`, and `kl_only(b) - base`
  - clean per-seed structured records across `a/b/c x {true, shuffled, kl_only}`.
"""
import gc
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
EXP258_DIR = ROOT.parent / "exp258_code_lattice"
for p in (str(ROOT), str(EXP258_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_exp257_cancellation_temp_and_entropy_cuda as add257  # noqa: E402
import eval_rigorous as ev  # noqa: E402
import recipe_rigorous as rec  # noqa: E402
import run_exp257_cancellation_diagnostic_cuda as diag257  # noqa: E402

SEEDS = [101, 102, 103, 104, 105]
CONDS = ("a_all_on", "b_zero_L15_20", "c_zero_L2_14")
DOSE_ALPHAS = (0.25, 0.5, 0.75, 1.0)
OUT_DIR = ROOT / "results_cancellation_diag"
ADAPTER_DIR = OUT_DIR / "adapters"


def train_kl_only_one(model, tok, d_t, seed: int):
    """Train exact `recipe_rigorous.py` kl_only arm (`w30=w50=perp_w=0`) and save unmerged LoRA adapters."""
    ap = ADAPTER_DIR / f"kl_only_s{seed}.pt"
    if ap.exists():
        st = torch.load(ap, map_location="cpu", weights_only=True)
        fro_2_14 = math.sqrt(sum(float(torch.sum((v["lora_B"] @ v["lora_A"]) ** 2) * (v["scale"] ** 2)) for v in st.values() if v["layer"] <= 14))
        fro_15_20 = math.sqrt(sum(float(torch.sum((v["lora_B"] @ v["lora_A"]) ** 2) * (v["scale"] ** 2)) for v in st.values() if v["layer"] >= 15))
        print(f"[KL_ONLY s={seed}] Using cached adapter {ap.name} (fro_L2_14={fro_2_14:.5f}, fro_L15_20={fro_15_20:.5f})", flush=True)
        return ap, {"fro_L2_14": round(fro_2_14, 6), "fro_L15_20": round(fro_15_20, 6), "total_fro_L2_20": round(math.hypot(fro_2_14, fro_15_20), 6)}

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = next(model.parameters()).device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    rank, steps, batch_size, lr, kl_w = 24, 360, 8, 2.4e-4, 3.20
    tr_domains = d_t["tr_domains"]
    pool_arr = np.arange(len(tr_domains), dtype=np.int64)
    rng = np.random.default_rng(seed)
    perm_p, cur_p = rng.permutation(pool_arr), 0

    for p in model.parameters():
        p.requires_grad_(False)

    wrappers, all_lora = [], []
    for li in rec.ACTIVE_LAYERS:
        layer = model.model.layers[li]
        for mod_name, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = rec.LoRALinearWrap(getattr(parent, attr), r=rank, alpha=float(rank))
            setattr(parent, attr, w)
            wrappers.append((f"L{li}.{mod_name}", li, parent, attr, w))
            all_lora.extend([w.lora_A, w.lora_B])

    opt = torch.optim.AdamW(all_lora, lr=lr, weight_decay=0.012, betas=(0.9, 0.95))
    ids_f, ids_o = d_t["tr_ids_flat"], d_t["tr_ids_off"]
    try:
        for s in range(steps):
            frac = s / max(1, steps - 1)
            lr_mul = min(1.0, (s + 1) / 20.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = lr * lr_mul
            batch = []
            while len(batch) < batch_size:
                if cur_p >= len(perm_p):
                    perm_p, cur_p = rng.permutation(pool_arr), 0
                pi = int(perm_p[cur_p]); cur_p += 1
                ids = ids_f[int(ids_o[pi]):int(ids_o[pi + 1])].astype(np.int64)
                if len(ids) >= 4:
                    batch.append(ids)
            ml = max(len(x) for x in batch)
            B = len(batch)
            inp = torch.full((B, ml), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros((B, ml), dtype=torch.long, device=dev)
            valid_tok = torch.zeros((B, ml - 1), dtype=torch.float32, device=dev)
            for bi, ids in enumerate(batch):
                L = len(ids)
                inp[bi, :L] = torch.from_numpy(ids).to(dev)
                attn[bi, :L] = 1
                valid_tok[bi, : L - 1] = 1.0
            v_sum = valid_tok.sum().clamp_min(1.0)

            for _, _, _, _, w in wrappers:
                w.active = False
            with torch.no_grad():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg_r = model(input_ids=inp, attention_mask=attn, use_cache=False).logits[:, :-1, :]
                lp_ref = F.log_softmax(lg_r.float(), dim=-1)
                p_ref = lp_ref.exp()
            for _, _, _, _, w in wrappers:
                w.active = True

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=inp, attention_mask=attn, use_cache=False).logits[:, :-1, :]
            lp_cur = F.log_softmax(lg.float(), dim=-1)
            tok_kl = (p_ref * (lp_ref - lp_cur)).sum(dim=-1)
            loss = kl_w * ((tok_kl * valid_tok).sum() / v_sum)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_lora, 1.0)
            opt.step()

        adapter_state = {}
        blk_sq = {li: 0.0 for li in rec.ACTIVE_LAYERS}
        for tag, li, _, _, w in wrappers:
            with torch.no_grad():
                dw = (w.lora_B @ w.lora_A).float() * float(w.scale)
                blk_sq[li] += float(torch.sum(dw * dw).item())
            adapter_state[tag] = {
                "layer": li,
                "lora_A": w.lora_A.detach().cpu(),
                "lora_B": w.lora_B.detach().cpu(),
                "scale": float(w.scale),
            }
        ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(adapter_state, ap)
        fro_2_14 = math.sqrt(sum(v for k, v in blk_sq.items() if k <= 14))
        fro_15_20 = math.sqrt(sum(v for k, v in blk_sq.items() if k >= 15))
        tot_fro = math.sqrt(sum(blk_sq.values()))
        print(f"[KL_ONLY s={seed}] Trained & saved {ap.name} in {time.time()-t0:.1f}s (fro_L2_14={fro_2_14:.5f}, fro_L15_20={fro_15_20:.5f})", flush=True)
        return ap, {"fro_L2_14": round(fro_2_14, 6), "fro_L15_20": round(fro_15_20, 6), "total_fro_L2_20": round(tot_fro, 6)}
    finally:
        for _, _, parent, attr, w in wrappers:
            setattr(parent, attr, w.base)
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
        del wrappers, all_lora, opt
        gc.collect()
        torch.cuda.empty_cache()


def paired_seed_diff_stats(vals_a, vals_b):
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    st = diag257.sample_stats(diffs)
    st["seeds_negative"] = int(sum(1 for x in diffs if x < 0.0))
    st["seeds_positive"] = int(sum(1 for x in diffs if x > 0.0))
    return st


def main():
    t0 = time.time()
    paths = ev.default_paths()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(ev.MODEL_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(ev.MODEL_ID, dtype=torch.float32).to(dev)
    model.eval()

    d_t = dict(np.load(paths["targets_npz"], allow_pickle=True))
    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    sets = add257.load_canonical_sets(tok, paths, d_c)

    # 1. Train (or load cached) 5-seed kl_only adapters
    kl_norms = {}
    for sd in SEEDS:
        _, nrm = train_kl_only_one(model, tok, d_t, sd)
        kl_norms[str(sd)] = nrm

    # 2. Evaluate kl_only across a/b/c + cond-(b) dose curves in exact canonical FP32
    wrappers = []
    for li in rec.ACTIVE_LAYERS:
        layer = model.model.layers[li]
        for mod_name, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = rec.LoRALinearWrap(getattr(parent, attr), r=24, alpha=24.0)
            setattr(parent, attr, w)
            wrappers.append((f"L{li}.{mod_name}", li, parent, attr, w))

    cond_masks = {
        "a_all_on": lambda li: True,
        "b_zero_L15_20": lambda li: li <= 14,
        "c_zero_L2_14": lambda li: li >= 15,
    }
    kl_runs = {cn: {sn: [] for sn in sets} for cn in CONDS}
    kl_dose = {sn: [] for sn in sets}
    try:
        for sd in SEEDS:
            st = torch.load(ADAPTER_DIR / f"kl_only_s{sd}.pt", map_location="cpu", weights_only=True)
            base_scales = {}
            with torch.no_grad():
                for tag, li, _, _, w in wrappers:
                    w.lora_A.copy_(st[tag]["lora_A"].to(dev))
                    w.lora_B.copy_(st[tag]["lora_B"].to(dev))
                    w.scale = float(st[tag]["scale"])
                    base_scales[tag] = float(st[tag]["scale"])
            for cn in CONDS:
                keep_fn = cond_masks[cn]
                for tag, li, _, _, w in wrappers:
                    w.scale = base_scales[tag]
                    w.active = bool(keep_fn(li))
                parts = []
                for sname, (seqs, grps) in sets.items():
                    res = add257.eval_set_temp_and_entropy_fp32(model, seqs, grps, pad_id, dev, batch_size=8)
                    kl_runs[cn][sname].append({"seed": sd, **res})
                    parts.append(f"{sname}:T1={res['nll_T1']:.5f}/cv2={res['cv2_nll']:.5f}/T={res['cv2_T'][0]:.2f}/H={res['mean_entropy']:.4f}")
                print(f"[KL_ONLY s={sd} {cn:13s}] " + " | ".join(parts), flush=True)
            dparts = []
            for sname, (seqs, grps) in sets.items():
                dc = add257.eval_set_cond_b_dose_curve_fp32(model, wrappers, base_scales, seqs, grps, pad_id, dev, alphas=DOSE_ALPHAS, batch_size=4)
                kl_dose[sname].append({"seed": sd, "by_alpha": dc})
                dparts.append(f"{sname}:a1.0={dc['1.0']['nll_T1']:.5f}(kl={dc['1.0']['token_kl_from_base']:.6f})")
            print(f"[KL_ONLY_DOSE_B s={sd}] " + " | ".join(dparts), flush=True)
    finally:
        for _, _, parent, attr, w in wrappers:
            setattr(parent, attr, w.base)
        del wrappers; gc.collect(); torch.cuda.empty_cache()

    # 3. Merge into main exp257_cancellation_diagnostic_report.json with explicit per-seed records & paired CIs!
    main_p = OUT_DIR / "exp257_cancellation_diagnostic_report.json"
    rep = json.loads(main_p.read_text())
    add = rep["additions_1_to_4_temp_entropy_and_rule4"]

    # Add kl_only to by_arm_condition & dose curves
    add["by_arm_condition"]["kl_only"] = {}
    for cn in CONDS:
        add["by_arm_condition"]["kl_only"][cn] = {}
        for sn in sets:
            rs = kl_runs[cn][sn]
            add["by_arm_condition"]["kl_only"][cn][sn] = {
                "nll_T1": diag257.sample_stats([r["nll_T1"] for r in rs]),
                "cv2_nll": diag257.sample_stats([r["cv2_nll"] for r in rs]),
                "cv2_T_per_seed": [r["cv2_T"] for r in rs],
                "mean_fitted_T": round(float(np.mean([0.5 * (r["cv2_T"][0] + r["cv2_T"][1]) for r in rs])), 4),
                "mean_entropy": diag257.sample_stats([r["mean_entropy"] for r in rs]),
            }
    for sn in sets:
        by_a = {}
        for alpha in DOSE_ALPHAS:
            ak = str(alpha)
            rs = [r["by_alpha"][ak] for r in kl_dose[sn]]
            by_a[ak] = {
                "nll_T1": diag257.sample_stats([x["nll_T1"] for x in rs]),
                "cv2_nll": diag257.sample_stats([x["cv2_nll"] for x in rs]),
                "token_kl_from_base": diag257.sample_stats([x["token_kl_from_base"] for x in rs]),
                "mean_fitted_T": round(float(np.mean([0.5 * (x["cv2_T"][0] + x["cv2_T"][1]) for x in rs])), 4),
            }
        add["cond_b_dose_curves_and_matched_kl"][sn]["by_arm_alpha"]["kl_only"] = by_a

    # Add paired-by-seed contrasts vs kl_only(b)
    kl_only_contrasts = {}
    for sn in sets:
        tb_t1 = add["by_arm_condition"]["true_stratified_r3"]["b_zero_L15_20"][sn]["nll_T1"]["values"]
        tb_c2 = add["by_arm_condition"]["true_stratified_r3"]["b_zero_L15_20"][sn]["cv2_nll"]["values"]
        sb_t1 = add["by_arm_condition"]["shuffle_within_domain"]["b_zero_L15_20"][sn]["nll_T1"]["values"]
        sb_c2 = add["by_arm_condition"]["shuffle_within_domain"]["b_zero_L15_20"][sn]["cv2_nll"]["values"]
        kb_t1 = add["by_arm_condition"]["kl_only"]["b_zero_L15_20"][sn]["nll_T1"]["values"]
        kb_c2 = add["by_arm_condition"]["kl_only"]["b_zero_L15_20"][sn]["cv2_nll"]["values"]
        b_t1 = [add["base"][sn]["nll_T1"]] * len(SEEDS)
        b_c2 = [add["base"][sn]["cv2_nll"]] * len(SEEDS)
        kl_only_contrasts[sn] = {
            "true_b_minus_kl_only_b": {"raw_T1": paired_seed_diff_stats(tb_t1, kb_t1), "temp_scaled_cv2": paired_seed_diff_stats(tb_c2, kb_c2)},
            "shuf_b_minus_kl_only_b": {"raw_T1": paired_seed_diff_stats(sb_t1, kb_t1), "temp_scaled_cv2": paired_seed_diff_stats(sb_c2, kb_c2)},
            "kl_only_b_minus_base": {"raw_T1": paired_seed_diff_stats(kb_t1, b_t1), "temp_scaled_cv2": paired_seed_diff_stats(kb_c2, b_c2)},
        }
    add["kl_only_baseline_norms_by_seed"] = kl_norms
    add["kl_only_paired_seed_contrasts"] = kl_only_contrasts

    # Clean explicit per-seed table for every arm x seed x cond x set + cond-(b) dose curve (Referee Note #4)
    per_seed_table = {}
    for arm in ("true_stratified_r3", "shuffle_within_domain", "kl_only"):
        per_seed_table[arm] = {}
        for si, sd in enumerate(SEEDS):
            sd_rec = {"conditions": {}, "cond_b_dose_curve": {}}
            for cn in CONDS:
                sd_rec["conditions"][cn] = {}
                for sn in sets:
                    obj = add["by_arm_condition"][arm][cn][sn]
                    sd_rec["conditions"][cn][sn] = {
                        "nll_T1": obj["nll_T1"]["values"][si],
                        "cv2_nll": obj["cv2_nll"]["values"][si],
                        "cv2_T": obj["cv2_T_per_seed"][si],
                        "mean_entropy": obj["mean_entropy"]["values"][si],
                    }
            for sn in sets:
                sd_rec["cond_b_dose_curve"][sn] = {}
                for alpha in DOSE_ALPHAS:
                    ak = str(alpha)
                    ao = add["cond_b_dose_curves_and_matched_kl"][sn]["by_arm_alpha"][arm][ak]
                    sd_rec["cond_b_dose_curve"][sn][ak] = {
                        "nll_T1": ao["nll_T1"]["values"][si],
                        "cv2_nll": ao["cv2_nll"]["values"][si],
                        "token_kl_from_base": ao["token_kl_from_base"]["values"][si],
                    }
            per_seed_table[arm][f"s{sd}"] = sd_rec
    add["per_seed_records"] = per_seed_table

    # Explicit mechanism correction (Referee Note #3)
    rep["mechanism_clarification"] = (
        "In recipe_rigorous.py, geometry alignment losses are applied ONLY at LAYER_30 (L8) and LAYER_50 (L14), "
        "while ACTIVE_LAYERS spans L2..L20. LoRA parameters in L15..L20 therefore lie strictly downstream of L14, "
        "receive ZERO geometry gradient (torch.autograd.grad allow_unused=True -> None), and are trained by the "
        "KL anchor alone. Condition (b) (`zero_L15_20`) disables this KL-anchor-only downstream compensation stage; "
        "it does NOT remove deep layers pushed toward teacher hidden states."
    )

    main_p.write_text(json.dumps(rep, indent=2))
    print(f"[KL_ONLY] ALL DONE in {time.time()-t0:.1f}s! Updated {main_p}", flush=True)


if __name__ == "__main__":
    main()
