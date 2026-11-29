"""Exploratory Measurement 2: Output-Distillation Control (Same-Tokenizer KL-Only on All-4).

STATUS: EXPLORATORY_UNREGISTERED. Committed prior to execution. Queued behind Phase A Tier 1.

Trains `Qwen/Qwen3-0.6B` on the EXACT same All-4 training passages as Stage 1 (`pure_jpl_all4_mega_4d`)
using ONLY exact full-vocabulary forward KL to a same-tokenizer teacher (`Qwen/Qwen3-8B`):
    L = KL(p_teacher || p_student)   (NO cross-entropy loss, NO hidden-state alignment)
with the exact same LoRA placement (`blocks 2..27`, `o_proj` & `down_proj`, `r=16`, `alpha=16`),
same `60`-step cosine schedule, same batch size `4` (via micro-batch `1` x grad-accum `4` for
exact full-vocab FP32 KL inside 24 GB VRAM), and same `5` paired seeds (`101..105`).

Produces two separately matched 5-seed controls (unmerged adapters saved):
  1. `output_kd_all4_norm054_matched`: matched on exact per-seed Frobenius norm `||dW||_F`
     to `pure_jpl_all4_mega_4d` at 60 steps (LR calibrated on seed 101 to land near `~0.54`,
     with exact per-seed step-60 norm calibration logged pre- and post-scale).
  2. `output_kd_all4_wt2_matched`: matched on `wikitext2` `cv2` cost to `pure_jpl_all4_mega_4d`
     at 60 steps (LR calibrated strictly on seed 101 `wikitext2` `cv2` ONLY — zero access to
     `held_myth` or `code_eval` during calibration).

Evaluates both arms in canonical FP32 under `verify_lora_toggle_guard` across all 13 Stage 1
views and outputs the Item 4 unified Stage 1 comparison table (naming the matched quantity per arm
and reporting `held_myth`, `wikitext2`, `code_eval`, Frobenius norm, token KL, and gain per unit
of `wikitext2` cost beside `pure_jpl`, `pure_shuf`, `plain_ce_wt2_matched`, and `plain_ce_norm054_matched`).
"""
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
EXP258_DIR = ROOT.parent / "exp258_code_lattice"
EXP257_DIR = ROOT.parent / "exp257_rigorous"
for p in (str(ROOT), str(EXP258_DIR), str(EXP257_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_rigorous as ev  # noqa: E402
import pillar2_grpo_transition_mlp as p2  # noqa: E402
import run_exp258_code_lattice_cuda as base258  # noqa: E402
import run_phase_a_isolation_stage1_cuda as s1  # noqa: E402

TEACHER_ID = "Qwen/Qwen3-8B"
STUDENT_ID = s1.MODEL_ID
SEEDS = s1.SEEDS
CACHE = ROOT / "cache"
OUT_DIR = ROOT / "results_phase_a_isolation"
ADAPTER_DIR = OUT_DIR / "adapters"
LR_GRID = (1.5e-5, 3.0e-5, 6.0e-5, 1.0e-4, 1.5e-4, 2.5e-4, 4.0e-4)


def train_output_kd_60steps(
    student_bf16, teacher_bf16, d_all4, pad_id: int, dev, seed: int, lr: float,
    steps: int = 60, exact_target_fro: float = None,
):
    """Train exact full-vocab forward KL(p_teacher || p_student) for 60 steps on All-4."""
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    for prm in student_bf16.parameters():
        prm.requires_grad_(False)
    wrappers_raw, train_params = [], []
    for li in p2.ACTIVE_LAYERS:
        layer = student_bf16.model.layers[li]
        for mname, parent, attr in (("o_proj", layer.self_attn, "o_proj"), ("down_proj", layer.mlp, "down_proj")):
            w = p2.ToggleLoRALinear(getattr(parent, attr), r=16, alpha=16.0)
            setattr(parent, attr, w)
            wrappers_raw.append((f"L{li}.{mname}", parent, attr, w))
            train_params.extend([w.lora_A, w.lora_B])

    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    ids_f, ids_o = d_all4["tr_ids_flat"], d_all4["tr_ids_off"]
    n_tot = len(ids_o) - 1
    rng = np.random.default_rng(seed)
    perm, cur = rng.permutation(n_tot), 0
    loss_step1, loss_step60 = None, None
    tokens_seen = 0
    trainable_params_lora = int(sum(p.numel() for p in train_params))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    try:
        student_bf16.train()
        for step in range(1, steps + 1):
            frac = (step - 1) / max(1, steps - 1)
            lr_mul = min(1.0, step / 8.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            opt.param_groups[0]["lr"] = lr * lr_mul
            opt.zero_grad(set_to_none=True)

            # Identical 4-passage batch order as `train_dose_ce_and_save`, accumulated micro-batch=1 for exact full-vocab KL
            batch = []
            while len(batch) < 4:
                if cur >= len(perm):
                    perm, cur = rng.permutation(n_tot), 0
                pi = int(perm[cur]); cur += 1
                ids = ids_f[int(ids_o[pi]):int(ids_o[pi + 1])].astype(np.int64)[:512]
                if len(ids) >= 8:
                    batch.append(ids)

            step_kl = 0.0
            for ids in batch:
                tokens_seen += len(ids)
                inp = torch.from_numpy(ids).to(dev, dtype=torch.long).unsqueeze(0)
                with torch.no_grad():
                    t_lg = teacher_bf16(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
                    t_lp = F.log_softmax(t_lg, dim=-1)
                    t_p = t_lp.exp()
                    del t_lg
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    s_lg = student_bf16(input_ids=inp, use_cache=False).logits[0, :-1, :].float()
                s_lp = F.log_softmax(s_lg, dim=-1)
                kl = (t_p * (t_lp - s_lp)).sum(dim=-1).mean()
                (kl / 4.0).backward()
                step_kl += float(kl.item()) / 4.0
                del inp, t_lp, t_p, s_lg, s_lp, kl

            if step == 1:
                loss_step1 = round(step_kl, 6)
            loss_step60 = round(step_kl, 6)
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()

        fro_pre = math.sqrt(sum(
            float(torch.linalg.matrix_norm(((w.lora_B @ w.lora_A) * w.scale).detach().float()).item() ** 2)
            for _, _, _, w in wrappers_raw
        ))
        scale_factor = 1.0
        if exact_target_fro is not None and fro_pre > 1e-12:
            scale_factor = exact_target_fro / fro_pre
            with torch.no_grad():
                for _, _, _, w in wrappers_raw:
                    w.lora_B.mul_(scale_factor)

        state, fro_sq = {}, 0.0
        for tag, parent, attr, w in wrappers_raw:
            with torch.no_grad():
                dw = ((w.lora_B @ w.lora_A) * w.scale).detach().float()
                fro_sq += float(torch.linalg.matrix_norm(dw).item() ** 2)
                state[tag] = {
                    "lora_A": w.lora_A.detach().cpu().clone(),
                    "lora_B": w.lora_B.detach().cpu().clone(),
                    "scale": float(w.scale),
                }
            setattr(parent, attr, w.base)
        peak_mb = round(float(torch.cuda.max_memory_allocated(dev) / 1e6), 2)
        diag = {
            "lr": lr,
            "optimizer_steps": steps,
            "tokens_seen": int(tokens_seen),
            "trainable_params_lora": trainable_params_lora,
            "peak_gpu_mem_mb": peak_mb,
            "loss_kl_step1": loss_step1,
            "loss_kl_step60": loss_step60,
            "fro_pre_scale": round(fro_pre, 5),
            "fro_scale_factor": round(scale_factor, 5),
            "fro_final": round(math.sqrt(fro_sq), 5),
            "train_wall_sec": round(time.time() - t0, 3),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        return state, round(math.sqrt(fro_sq), 5), diag
    except Exception:
        for _, parent, attr, w in wrappers_raw:
            setattr(parent, attr, w.base)
        raise
    finally:
        del wrappers_raw, opt
        gc.collect()
        torch.cuda.empty_cache()


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    s1_path = OUT_DIR / "phase_a_isolation_stage1_report.json"
    ref_path = OUT_DIR / "stage1_ref_cache.json"
    assert s1_path.exists() and ref_path.exists(), f"Requires completed Stage 1 report & ref cache in {OUT_DIR}!"
    s1_rep = json.loads(s1_path.read_text())
    ref_cache = json.loads(ref_path.read_text())

    paths = ev.default_paths()
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(STUDENT_ID)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    d_c = dict(np.load(EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    d_m_eval = dict(np.load(CACHE / "targets_myth_epic_31b_gpa_gcca.npz", allow_pickle=True))
    d_all4 = dict(np.load(CACHE / "targets_all4_myth_bible_torah_logic_5fam_gcca_gpa.npz", allow_pickle=True))
    sets = s1.load_all_5_sets(tok, base258.EXP257_DATA, paths["plato_dir"], d_c, d_m_eval)
    myth_views = s1.build_held_myth_views(tok, sets["held_myth"][0], d_m_eval)
    view_names = [vn for vn, _, _ in myth_views["views"]] + [sn for sn in sets if sn != "held_myth"]

    # Target Frobenius norms per seed & target wikitext2 delta from Stage 1 `pure_jpl_all4_mega_4d`
    true_fros = list(ref_cache["fros_true"])
    target_fro_mean = float(np.mean(true_fros))
    target_wt2_delta = float(s1_rep["main_table_by_set"]["wikitext2"]["by_arm"]["pure_jpl_all4_mega_4d"]["delta_from_base_cv2"]["seed_ci"]["mean"])
    base_wt2_cv2 = float(s1_rep["main_table_by_set"]["wikitext2"]["base"]["cv2_nll"])
    print(f"[KD:TARGETS] pure_jpl fro_mean={target_fro_mean:.5f} (per-seed={true_fros}) | target wt2 delta_cv2={target_wt2_delta:+.6f}", flush=True)

    # Phase 1: Train LR calibration grid on seed 101 ONLY (both student & teacher in bf16 during training)
    print(f"[KD:LOAD] Loading teacher {TEACHER_ID} (bf16) and student {STUDENT_ID} (bf16)...", flush=True)
    teacher_bf16 = AutoModelForCausalLM.from_pretrained(TEACHER_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    teacher_bf16.eval()
    for prm in teacher_bf16.parameters():
        prm.requires_grad_(False)
    student_bf16 = AutoModelForCausalLM.from_pretrained(STUDENT_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)

    calib_states = {}
    calib_diags = {}
    for lr in LR_GRID:
        st, fro, diag = train_output_kd_60steps(student_bf16, teacher_bf16, d_all4, pad_id, dev, seed=101, lr=lr, steps=60)
        calib_states[lr] = st
        calib_diags[lr] = diag
        print(f"  [KD:CALIB s=101 lr={lr:.1e}] fro={fro:.5f} KL(1->60)={diag['loss_kl_step1']:.4f}->{diag['loss_kl_step60']:.4f} ({diag['elapsed_sec']}s)", flush=True)

    # Pick norm-matching LR (closest step-60 fro to target_fro_mean)
    lr_norm = min(LR_GRID, key=lambda lr: abs(calib_diags[lr]["fro_final"] - target_fro_mean))

    # Free teacher temporarily ONLY if needed? Actually evaluate wikitext2 on student in FP32 after offloading teacher to CPU,
    # OR evaluate wikitext2 on CPU-offloaded teacher -> zero re-load time! Wait: reload takes ~4s from SSD cache, cleaner VRAM.
    del teacher_bf16, student_bf16
    gc.collect()
    torch.cuda.empty_cache()

    model_fp32 = AutoModelForCausalLM.from_pretrained(STUDENT_ID, dtype=torch.float32).to(dev)
    model_fp32.eval()
    guard_tuple = s1.capture_unwrapped_guard_logits(model_fp32, sets["held_myth"][0], pad_id, dev)
    wrappers = s1.attach_lora_wrappers(model_fp32, rank=16)

    # Evaluate ONLY wikitext2 on the seed-101 calibration states to choose lr_wt2 (zero peek at held_myth or code_eval!)
    wt2_calib = {}
    wt2_sq, wt2_gr = sets["wikitext2"]
    for lr in LR_GRID:
        b_sc = s1.load_lora_state_into_wrappers(wrappers, calib_states[lr], dev)
        r_wt2 = s1.eval_set_multi_configs_fp32(model_fp32, wrappers, b_sc, wt2_sq, wt2_gr, pad_id, dev, [("full", lambda li: 1.0)], batch_size=4, need_kl=False)["full"]
        d_wt2 = r_wt2["cv2_nll"] - base_wt2_cv2
        wt2_calib[str(lr)] = {"fro": calib_diags[lr]["fro_final"], "wt2_cv2": r_wt2["cv2_nll"], "wt2_delta_cv2": round(d_wt2, 6)}
        print(f"  [KD:CALIB_WT2 s=101 lr={lr:.1e}] fro={calib_diags[lr]['fro_final']:.5f} wt2_delta={d_wt2:+.6f} (target={target_wt2_delta:+.6f})", flush=True)
    lr_wt2 = min(LR_GRID, key=lambda lr: abs(wt2_calib[str(lr)]["wt2_delta_cv2"] - target_wt2_delta))
    print(f"[KD:CHOSEN] lr_norm={lr_norm:.1e} | lr_wt2={lr_wt2:.1e}", flush=True)

    del model_fp32, wrappers, calib_states
    gc.collect()
    torch.cuda.empty_cache()

    # Phase 2: Train all 5 seeds for BOTH matched controls (`output_kd_all4_norm054_matched`, `output_kd_all4_wt2_matched`)
    teacher_bf16 = AutoModelForCausalLM.from_pretrained(TEACHER_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    teacher_bf16.eval()
    for prm in teacher_bf16.parameters():
        prm.requires_grad_(False)
    student_bf16 = AutoModelForCausalLM.from_pretrained(STUDENT_ID, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)

    arms_kd = ("output_kd_all4_norm054_matched", "output_kd_all4_wt2_matched")
    fros = {a: [] for a in arms_kd}
    train_diags = {a: [] for a in arms_kd}
    for si, sd in enumerate(SEEDS):
        for aname, lr_use, tgt_f in (
            ("output_kd_all4_norm054_matched", lr_norm, true_fros[si]),
            ("output_kd_all4_wt2_matched", lr_wt2, None),
        ):
            ap = ADAPTER_DIR / f"{aname}_s{sd}.pt"
            dp = ADAPTER_DIR / f"{aname}_s{sd}_diag.json"
            st, fro, diag = train_output_kd_60steps(student_bf16, teacher_bf16, d_all4, pad_id, dev, seed=sd, lr=lr_use, steps=60, exact_target_fro=tgt_f)
            torch.save(st, ap)
            dp.write_text(json.dumps(diag, indent=2))
            fros[aname].append(fro)
            train_diags[aname].append({"seed": sd, **diag})
            del st
        print(f"[KD:TRAIN s={sd}] fro norm_matched={fros['output_kd_all4_norm054_matched'][-1]:.5f} | wt2_matched={fros['output_kd_all4_wt2_matched'][-1]:.5f}", flush=True)

    del teacher_bf16, student_bf16
    gc.collect()
    torch.cuda.empty_cache()

    # Phase 3: Canonical FP32 evaluation across ALL 13 Stage 1 views under `verify_lora_toggle_guard`
    model_fp32 = AutoModelForCausalLM.from_pretrained(STUDENT_ID, dtype=torch.float32).to(dev)
    model_fp32.eval()
    guard_tuple = s1.capture_unwrapped_guard_logits(model_fp32, sets["held_myth"][0], pad_id, dev)
    wrappers = s1.attach_lora_wrappers(model_fp32, rank=16)

    toggle_guard_res = None
    arm_runs = {a: {vn: [] for vn in view_names} for a in arms_kd}
    for sd in SEEDS:
        for aname in arms_kd:
            st = torch.load(ADAPTER_DIR / f"{aname}_s{sd}.pt", map_location="cpu", weights_only=True)
            b_sc = s1.load_lora_state_into_wrappers(wrappers, st, dev)
            if toggle_guard_res is None:
                toggle_guard_res = s1.verify_lora_toggle_guard(model_fp32, wrappers, b_sc, guard_tuple, label=f"KD:{aname}_s{sd}")
            all_r = s1.eval_all_views_multi_configs_fp32(
                model_fp32, wrappers, b_sc, sets, myth_views, pad_id, dev, [("full", lambda li: 1.0)], batch_size=4, need_kl=True
            )
            for vn in view_names:
                arm_runs[aname][vn].append({"seed": sd, **all_r[vn]["full"]})
            print(
                f"[KD:EVAL {aname:30s} s={sd}] myth={arm_runs[aname]['held_myth'][-1]['cv2_nll']:.5f} "
                f"wt2={arm_runs[aname]['wikitext2'][-1]['cv2_nll']:.5f} code={arm_runs[aname]['code_eval'][-1]['cv2_nll']:.5f} "
                f"kl_myth={arm_runs[aname]['held_myth'][-1]['token_kl_from_base']:.5f}",
                flush=True,
            )

    # Summarize vs Stage 1 base AND vs pure_jpl_all4_mega_4d using exact stage1_ref_cache item sums
    base_res = ref_cache["base"]
    true_res = ref_cache["true"]
    contrasts_vs_base = {}
    contrasts_vs_pure_jpl = {}
    for aname in arms_kd:
        contrasts_vs_base[aname] = {}
        contrasts_vs_pure_jpl[aname] = {}
        for vn in view_names:
            rr = arm_runs[aname][vn]
            b_ref = base_res[vn]
            t_ref = true_res[vn]
            raw_d = [r["nll_T1"] - b_ref["nll_T1"] for r in rr]
            cv2_d = [r["cv2_nll"] - b_ref["cv2_nll"] for r in rr]
            kl_v = [r["token_kl_from_base"] for r in rr]
            contrasts_vs_base[aname][vn] = {
                "raw_T1": {
                    "seed_ci": s1.sample_stats(raw_d),
                    "item_ci": s1.item_boot_nll([r["item_raw_sum"] for r in rr], b_ref["item_raw_sum"], b_ref["item_tok"]),
                },
                "temp_scaled_cv2": {
                    "seed_ci": s1.sample_stats(cv2_d),
                    "item_ci": s1.item_boot_nll([r["item_cv2_sum"] for r in rr], b_ref["item_cv2_sum"], b_ref["item_tok"]),
                },
                "token_kl_from_base": s1.sample_stats(kl_v),
            }
            contrasts_vs_pure_jpl[aname][vn] = {
                "temp_scaled_cv2": {
                    "seed_ci": s1.sample_stats([r["cv2_nll"] - t["cv2_nll"] for r, t in zip(rr, t_ref)]),
                    "item_ci": s1.item_boot_nll([r["item_cv2_sum"] for r in rr], [t["item_cv2_sum"] for t in t_ref], b_ref["item_tok"]),
                },
            }

    # Gain per unit of wikitext2 cost
    gain_per_wt2 = {}
    for aname in arms_kd:
        d_m = [arm_runs[aname]["held_myth"][i]["cv2_nll"] - base_res["held_myth"]["cv2_nll"] for i in range(len(SEEDS))]
        d_w = [arm_runs[aname]["wikitext2"][i]["cv2_nll"] - base_res["wikitext2"]["cv2_nll"] for i in range(len(SEEDS))]
        dm_mean, dw_mean = float(np.mean(d_m)), float(np.mean(d_w))
        gain_per_wt2[aname] = {
            "held_myth_delta_cv2_mean": round(dm_mean, 6),
            "wikitext2_delta_cv2_mean": round(dw_mean, 6),
            "myth_gain_per_unit_wt2_cost": round((-dm_mean) / dw_mean, 4) if dw_mean > 1e-9 else None,
        }

    report = {
        "status": "EXPLORATORY_UNREGISTERED",
        "exploratory_only": True,
        "teacher_model_id": TEACHER_ID,
        "student_model_id": STUDENT_ID,
        "loss": "exact_full_vocab_forward_KL(p_teacher || p_student)_only_no_CE_no_hidden_align",
        "stage1_module_sha256": hashlib.sha256(Path(s1.__file__).read_bytes()).hexdigest(),
        "toggle_guard": toggle_guard_res,
        "seed101_lr_calibration": {
            "lr_grid": list(LR_GRID),
            "target_fro_mean": round(target_fro_mean, 5),
            "target_wt2_delta_cv2": round(target_wt2_delta, 6),
            "chosen_lr_norm": lr_norm,
            "chosen_lr_wt2": lr_wt2,
            "by_lr_wt2_only": wt2_calib,
        },
        "matched_quantity_by_arm": {
            "output_kd_all4_norm054_matched": "Frobenius norm matched per-seed to pure_jpl_all4_mega_4d (~0.54) at 60 steps",
            "output_kd_all4_wt2_matched": "wikitext2 cv2 cost matched via seed-101 LR calibration at 60 steps",
        },
        "fros_by_arm": {a: s1.sample_stats(fros[a]) for a in arms_kd},
        "train_diags": train_diags,
        "contrasts_vs_base": contrasts_vs_base,
        "contrasts_vs_pure_jpl": contrasts_vs_pure_jpl,
        "gain_per_unit_wt2_cost": gain_per_wt2,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = OUT_DIR / "exploratory_output_kd_control_report.json"
    out_p.write_text(json.dumps(report, separators=(",", ":")))
    print(f"\n[DONE] Wrote {out_p} ({out_p.stat().st_size / 1e6:.2f} MB) in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
