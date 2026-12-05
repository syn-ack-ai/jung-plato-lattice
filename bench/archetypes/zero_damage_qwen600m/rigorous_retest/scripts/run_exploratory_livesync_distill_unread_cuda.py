#!/usr/bin/env python3
"""
Pre-Committed Exploratory — Author's Reply (2026-12-05 ~08:45 PT real time), Point 3:
  "DOES DISTILLATION MAKE THE TRANSPLANT READ?" — 3-Seed `Q_new` Ablation & `T0b` Jacobian Check
  comparing (ii) `b_prime_distill` (Frame ii, lam_shape=0.5, KL_ref, Qwen3-8B-Base top-32+tail KL)
  vs. (i) `a_kl_distill` (lam_shape=0.0, KL_ref, identical Qwen3-8B-Base top-32+tail KL) across
  seeds {101, 102, 103} at `L5, L15, L22` on held-out code vault (n=1,000) & WikiText-2 (n=584).

  Pre-Registered Reading (locked before running):
    Verdict = "DISTILLATION_MAKES_TRANSPLANT_READ" iff (ii)'s `Q_new_matched` T0b output-Jacobian
    energy-share excess (over Q_ref^perp-restricted covariance-matched rand20) exceeds (i)'s with
    a 95% CI strictly above 0 in at least 4 of 6 `layer x domain` cells ({L5, L15, L22} x {vault, wt2}).
    Primary CI: seed-averaged per-item paired bootstrap (n=64 items, 10,000 resamples; each item's
    excess averaged across seeds {101, 102, 103}).
    Reported beside it (descriptive transparency): per-seed (101/102/103) pass counts, 3-seed paired
    t-CI (df=2), natural-threshold `Q_new_s2ge05` pass count, full 256-dim `Q_bp` Jacobian excess,
    `Q_new` mean-ablation excess over `orth_r`, and `0.5x` half-scale excess over `rand256`.

  Runs on `dreamer` RTX 4090 ($0.00, bf16, TF32 OFF, --local-files-only) reading persisted weights.
  Zero text or absolute paths stored in reports. Zero `paper/` edits.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_exploratory_live_shape_sync_qwen06b_cuda as LS
import run_exploratory_livesync_transplanted_unread_cuda as TU
import run_exploratory_livesync_unread_gentle_cuda as GU

STUDENT_HF_ID = TU.STUDENT_HF_ID
DEPTHS_3 = TU.DEPTHS_3
N_RAND = 20
N_JAC_ITEMS = TU.N_JAC_ITEMS
SEED_DISTILL_UNREAD = 202612058


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _paired_t_ci_1d(diffs: np.ndarray) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=np.float64)
    n = int(len(d))
    m = float(d.mean())
    if n < 2:
        return {"n_seeds": n, "mean": round(m, 6), "ci95": [None, None], "ci95_gt_0": False, "ci95_lt_0": False}
    sd = float(d.std(ddof=1))
    t_crit = {1: 12.7062047, 2: 4.3026527, 3: 3.1824463, 4: 2.7764451}.get(n - 1, 1.96)
    hw = t_crit * sd / math.sqrt(n)
    lo, hi = m - hw, m + hw
    return {
        "n_seeds": n,
        "mean": round(m, 6),
        "sd": round(sd, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "ci95_gt_0": bool(lo > 0.0),
        "ci95_lt_0": bool(hi < 0.0),
        "per_seed": [round(float(x), 6) for x in d.tolist()],
    }


def _eval_seqs_nll_lean(model: Any, seqs: list[list[int]], pad_id: int, batch_size: int = 16) -> np.ndarray:
    """Exact per-item mean token NLL using in-place chunked `F.cross_entropy(reduction='none')`
    (zero `[B, T, V]` fp32 log_softmax allocation -> ~4x lower peak VRAM & faster on RTX 4090)."""
    import torch
    import torch.nn.functional as F

    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    per_item = np.zeros(len(seqs), dtype=np.float64)
    with torch.inference_mode():
        for b0 in range(0, len(order), batch_size):
            idxs = order[b0 : b0 + batch_size]
            lens = [len(seqs[i]) for i in idxs]
            max_l = max(lens)
            inp = torch.full((len(idxs), max_l), pad_id, dtype=torch.long, device="cuda:0")
            att = torch.zeros((len(idxs), max_l), dtype=torch.long, device="cuda:0")
            for bi, i in enumerate(idxs):
                L = len(seqs[i])
                inp[bi, :L] = torch.tensor(seqs[i], dtype=torch.long)
                att[bi, :L] = 1
            logits = model(input_ids=inp, attention_mask=att, use_cache=False).logits[:, :-1, :]  # bf16
            targets = inp[:, 1:]
            valid = att[:, 1:] == 1
            for bi, i in enumerate(idxs):
                L_v = int(valid[bi].sum().item())
                ce_row = F.cross_entropy(logits[bi, :L_v, :].float(), targets[bi, :L_v], reduction="mean")
                per_item[i] = float(ce_row.item())
            del logits
    return per_item


def run_distill_unread(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    t0_all = time.time()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    base_arm = str(args.baseline_arm).strip()
    sync_arm = str(args.sync_arm).strip()
    arms = [base_arm, sync_arm]
    sel_layers = [int(x) for x in args.read_layers.split(",")]
    depth_to_layer = {30: sel_layers[0], 50: sel_layers[1], 70: sel_layers[2]}
    lfo = bool(args.local_files_only)

    tok = AutoTokenizer.from_pretrained(STUDENT_HF_ID, trust_remote_code=False, local_files_only=lfo)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    vault_rows = [json.loads(l) for l in args.vault_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    vault_texts = [str(r["text"]) for r in vault_rows]
    wt2_lines = json.loads(args.wikitext2_json.read_text(encoding="utf-8"))
    vault_seqs, wt2_chunks = TU._prepare_eval_batches(tok, vault_texts, wt2_lines)

    # Exact same deterministic 64-item Jacobian subsets as Part 1 & Item 2 (`TU.SEED_UNREAD`)
    rng_sub = np.random.default_rng(TU.SEED_UNREAD)
    jac_vault_idx = sorted(rng_sub.choice(len(vault_seqs), size=min(N_JAC_ITEMS, len(vault_seqs)), replace=False).tolist())
    jac_wt2_idx = sorted(rng_sub.choice(len(wt2_chunks), size=min(N_JAC_ITEMS, len(wt2_chunks)), replace=False).tolist())
    jac_vault_seqs = [vault_seqs[i] for i in jac_vault_idx]
    jac_wt2_seqs = [wt2_chunks[i] for i in jac_wt2_idx]

    pack_z = np.load(args.frames_pack, allow_pickle=True)
    pack = {k: pack_z[k] for k in pack_z.files}
    cal_local = pack["cal_local"]

    br_s0 = np.load(args.ckpt_dir / "live_sync_step0_bridge.npz")
    Q_s0 = {depth_to_layer[d]: TU.orth_basis(br_s0[f"bridge_A_{d}"]) for d in DEPTHS_3}

    torch.cuda.reset_peak_memory_stats()
    per_seed_report: dict[str, Any] = {}
    # Store per-seed, per-arm, per-layer raw per-item vectors for exact pooled/seed-averaged CIs!
    pooled_raw: dict[str, dict[str, dict[str, list[np.ndarray]]]] = {
        f"L{li}": {dom: {k: [] for k in (
            "jac_new_m_exc_diff", "jac_new_m_raw_diff", "jac_new_nat_exc_diff", "jac_bp256_exc_diff",
            "abl_new_m_exc_diff", "abl_new_m_raw_diff", "abl_new_nat_exc_diff", "abl_half256_exc_diff",
            "jac_new_m_exc_sync", "jac_new_m_exc_base", "abl_new_m_exc_sync", "abl_new_m_exc_base",
        )} for dom in ("vault", "wikitext2")}
        for li in sel_layers
    }

    for seed in seeds:
        t_seed = time.time()
        print(f"\n==================== [DISTILL_UNREAD SEED {seed}] ====================", flush=True)
        br_base = np.load(args.ckpt_dir / f"live_sync_{base_arm}_s{seed}_bridge.npz")
        br_sync = np.load(args.ckpt_dir / f"live_sync_{sync_arm}_s{seed}_bridge.npz")

        Q_bp: dict[int, np.ndarray] = {}
        Q_base_own: dict[int, np.ndarray] = {}
        k_match: dict[int, int] = {}
        ov_meta: dict[str, Any] = {}
        for d in DEPTHS_3:
            li = depth_to_layer[d]
            Q_bp[li] = TU.orth_basis(br_sync[f"train_last_bridge_A_{d}"])
            Q_base_own[li] = TU.orth_basis(br_base[f"post_f2_bridge_A_{d}"])
            _, m_s0 = GU.extract_new_directions(Q_bp[li], Q_s0[li], s2_thresh=0.5)
            _, m_ba = GU.extract_new_directions(Q_bp[li], Q_base_own[li], s2_thresh=0.5)
            k_match[li] = int(m_s0["k_used"])
            ov_meta[f"L{li}"] = {
                "overlap_bp_vs_step0": round(TU.subspace_overlap(Q_bp[li], Q_s0[li]), 5),
                "overlap_bp_vs_base_own": round(TU.subspace_overlap(Q_bp[li], Q_base_own[li]), 5),
                "k_matched_vs_step0": k_match[li],
                "vs_step0": m_s0,
                "vs_base_own": m_ba,
            }
        print(f"  [OVERLAP s{seed}] " + ", ".join(f"{k}: vs_s0={v['overlap_bp_vs_step0']}(k={v['k_matched_vs_step0']}) vs_base={v['overlap_bp_vs_base_own']}(k={v['vs_base_own']['k_used']})" for k, v in ov_meta.items()), flush=True)

        seed_arm_res: dict[str, Any] = {}
        seed_raw: dict[str, dict[str, Any]] = {}
        for arm in arms:
            t_arm = time.time()
            model = AutoModelForCausalLM.from_pretrained(STUDENT_HF_ID, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=lfo)
            pt_p = args.ckpt_dir / f"live_sync_{arm}_s{seed}_bf16_state_dict.pt"
            sd = torch.load(pt_p, map_location="cpu", weights_only=True)
            model.load_state_dict(sd, strict=True)
            del sd
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            layers = model.model.layers
            d_model = int(model.config.hidden_size)

            arm_br = br_base if arm == base_arm else br_sync
            mu_own: dict[int, np.ndarray] = {}
            Q_ref: dict[int, np.ndarray] = {}
            for d in DEPTHS_3:
                li = depth_to_layer[d]
                if arm == base_arm:
                    mu_own[li] = arm_br[f"post_mu_s_{d}"].astype(np.float64).reshape(-1)
                    Q_ref[li] = Q_base_own[li]
                else:
                    mu_own[li] = arm_br[f"train_last_mu_s_{d}"].astype(np.float64).reshape(-1)
                    Q_ref[li] = Q_s0[li]  # pre-sync basis = step0 top-256 PCA!

            H_cal = LS._extract_student_states_on_rows(model, layers, pack, cal_local, sel_layers, pad_id, batch_size=16)
            base_v = _eval_seqs_nll_lean(model, vault_seqs, pad_id, batch_size=16)
            base_w = _eval_seqs_nll_lean(model, wt2_chunks, pad_id, batch_size=16)

            def _eval_hook(li: int, Q_np: np.ndarray, mu_np: np.ndarray, scale_rm: float) -> tuple[np.ndarray, np.ndarray]:
                Qt = torch.tensor(Q_np, dtype=torch.float32, device="cuda:0")
                mt = torch.tensor(mu_np, dtype=torch.float32, device="cuda:0")

                def _hk(_m, _i, out):
                    is_t = isinstance(out, tuple)
                    h = (out[0] if is_t else out).clone()
                    hp = h[:, 1:, :].float()
                    proj = ((hp - mt) @ Qt) @ Qt.T
                    h[:, 1:, :] = (hp - scale_rm * proj).to(h.dtype)
                    return (h,) + out[1:] if is_t else h

                hh = layers[li].register_forward_hook(_hk)
                try:
                    vn = _eval_seqs_nll_lean(model, vault_seqs, pad_id, batch_size=16)
                    wn = _eval_seqs_nll_lean(model, wt2_chunks, pad_id, batch_size=16)
                finally:
                    hh.remove()
                return vn - base_v, wn - base_w

            by_layer: dict[str, Any] = {}
            seed_raw[arm] = {}
            for li in sel_layers:
                lname = f"L{li}"
                km = k_match[li]
                Q_nm, m_nm = GU.extract_new_directions(Q_bp[li], Q_ref[li], s2_thresh=0.5, k_override=km)
                Q_nn, m_nn = GU.extract_new_directions(Q_bp[li], Q_ref[li], s2_thresh=0.5, k_override=None)
                s_tag = SEED_DISTILL_UNREAD + seed * 1000 + li * 17
                rand256 = TU.sample_cov_matched_subspaces(H_cal[li], k=256, n_draws=N_RAND, seed=s_tag + 1)
                rand_km_o = GU.sample_cov_matched_subspaces_in_complement(H_cal[li], Q_ref[li], k=km, n_draws=N_RAND, seed=s_tag + 2)

                # (1) Q_new_matched mean-ablation vs 20 Q_ref^perp-matched random subspaces
                dv_nm, dw_nm = _eval_hook(li, Q_nm, mu_own[li], 1.0)
                dv_ro = np.zeros((N_RAND, len(vault_seqs)), dtype=np.float64)
                dw_ro = np.zeros((N_RAND, len(wt2_chunks)), dtype=np.float64)
                for ri, Qr in enumerate(rand_km_o):
                    dv_ro[ri], dw_ro[ri] = _eval_hook(li, Qr, mu_own[li], 1.0)

                if Q_nn.shape[1] == km:
                    dv_nn, dw_nn = dv_nm.copy(), dw_nm.copy()
                    rand_kn_o = rand_km_o
                    dv_ron, dw_ron = dv_ro.copy(), dw_ro.copy()
                else:
                    dv_nn, dw_nn = _eval_hook(li, Q_nn, mu_own[li], 1.0)
                    rand_kn_o = GU.sample_cov_matched_subspaces_in_complement(H_cal[li], Q_ref[li], k=Q_nn.shape[1], n_draws=N_RAND, seed=s_tag + 3)
                    dv_ron = np.zeros((N_RAND, len(vault_seqs)), dtype=np.float64)
                    dw_ron = np.zeros((N_RAND, len(wt2_chunks)), dtype=np.float64)
                    for ri, Qr in enumerate(rand_kn_o):
                        dv_ron[ri], dw_ron[ri] = _eval_hook(li, Qr, mu_own[li], 1.0)

                # (2) 0.5x half-scale on full 256-dim Q_bp vs 20 full cov-matched random subspaces
                dv_h, dw_h = _eval_hook(li, Q_bp[li], mu_own[li], 0.5)
                dv_hr = np.zeros((N_RAND, len(vault_seqs)), dtype=np.float64)
                dw_hr = np.zeros((N_RAND, len(wt2_chunks)), dtype=np.float64)
                if not args.skip_half_rand:
                    for ri, Qr in enumerate(rand256):
                        dv_hr[ri], dw_hr[ri] = _eval_hook(li, Qr, mu_own[li], 0.5)

                # (3) T0b Top-64 Output-Jacobian energy share inside Q_bp, Q_new_matched, Q_new_s2ge05
                jac_res = {}
                jac_raw = {}
                for dom, jseqs in (("vault", jac_vault_seqs), ("wikitext2", jac_wt2_seqs)):
                    G_it = TU._extract_vjp_items(model, layers, jseqs, li, d_model, seed=TU.SEED_UNREAD + li * 100 + (0 if dom == "vault" else 50))
                    sh_bp = TU.jacobian_energy_share_per_item(G_it, Q_bp[li])
                    sh_nm = TU.jacobian_energy_share_per_item(G_it, Q_nm)
                    sh_nn = TU.jacobian_energy_share_per_item(G_it, Q_nn)
                    sh_r256 = np.stack([TU.jacobian_energy_share_per_item(G_it, Qr) for Qr in rand256], axis=0)
                    sh_ro = np.stack([TU.jacobian_energy_share_per_item(G_it, Qr) for Qr in rand_km_o], axis=0)
                    sh_ron = sh_ro if Q_nn.shape[1] == km else np.stack(
                        [TU.jacobian_energy_share_per_item(G_it, Qr) for Qr in rand_kn_o], axis=0
                    )
                    jac_raw[dom] = {
                        "bp256_exc": sh_bp - sh_r256.mean(axis=0),
                        "new_m_raw": sh_nm,
                        "new_m_exc": sh_nm - sh_ro.mean(axis=0),
                        "new_nat_exc": sh_nn - sh_ron.mean(axis=0),
                    }
                    jac_res[dom] = {
                        "bp256": TU.boot_ci_1d(sh_bp, s_tag + 10),
                        "rand256_mean": round(float(sh_r256.mean()), 6),
                        "bp256_minus_rand256": TU.paired_boot_diff(sh_bp, sh_r256.mean(axis=0), s_tag + 11),
                        "new_matched_km": TU.boot_ci_1d(sh_nm, s_tag + 12),
                        "rand_km_orth_mean": round(float(sh_ro.mean()), 6),
                        "new_matched_minus_rand_orth": TU.paired_boot_diff(sh_nm, sh_ro.mean(axis=0), s_tag + 13),
                        "new_s2ge05": TU.boot_ci_1d(sh_nn, s_tag + 14),
                        "rand_knat_orth_mean": round(float(sh_ron.mean()), 6),
                        "new_s2ge05_minus_rand_orth": TU.paired_boot_diff(sh_nn, sh_ron.mean(axis=0), s_tag + 15),
                        "iso_null_km": round(float(km) / float(d_model), 6),
                    }

                def _pack_abl(dv, dw, dvr, dwr, stg):
                    return {
                        "vault": {
                            "delta_nll": TU.boot_ci_1d(dv, stg + 1),
                            "rand20_mean": round(float(dvr.mean(1).mean()), 6),
                            "excess_over_rand20": TU.paired_boot_diff(dv, dvr.mean(0), stg + 2),
                            "gt_rand20_max": bool(float(dv.mean()) > float(dvr.mean(1).max())),
                        },
                        "wikitext2": {
                            "delta_nll": TU.boot_ci_1d(dw, stg + 3),
                            "rand20_mean": round(float(dwr.mean(1).mean()), 6),
                            "excess_over_rand20": TU.paired_boot_diff(dw, dwr.mean(0), stg + 4),
                            "gt_rand20_max": bool(float(dw.mean()) > float(dwr.mean(1).max())),
                        },
                    }

                seed_raw[arm][lname] = {
                    "vault": {
                        "new_m_raw": dv_nm,
                        "new_m_exc": dv_nm - dv_ro.mean(0),
                        "new_nat_exc": dv_nn - dv_ron.mean(0),
                        "half256_exc": dv_h - dv_hr.mean(0),
                    },
                    "wikitext2": {
                        "new_m_raw": dw_nm,
                        "new_m_exc": dw_nm - dw_ro.mean(0),
                        "new_nat_exc": dw_nn - dw_ron.mean(0),
                        "half256_exc": dw_h - dw_hr.mean(0),
                    },
                    "jac": jac_raw,
                }
                by_layer[lname] = {
                    "k_matched": int(km),
                    "k_s2ge05": int(Q_nn.shape[1]),
                    "new_matched_meta": m_nm,
                    "new_s2ge05_meta": m_nn,
                    "q_new_matched_abl_vs_orth": _pack_abl(dv_nm, dw_nm, dv_ro, dw_ro, s_tag + 20),
                    "q_new_s2ge05_abl_vs_orth": _pack_abl(dv_nn, dw_nn, dv_ron, dw_ron, s_tag + 30),
                    "half_scale_256_vs_rand256": _pack_abl(dv_h, dw_h, dv_hr, dw_hr, s_tag + 40),
                    "jacobian_energy_share": jac_res,
                }
                print(
                    f"  [s{seed} {arm:15s} {lname:3s}] "
                    f"HALF v={dv_h.mean():+.4f}(r={dv_hr.mean(1).mean():+.4f}) | "
                    f"NEW(k={km}) v={dv_nm.mean():+.4f}(or={dv_ro.mean(1).mean():+.4f}) w={dw_nm.mean():+.4f}(or={dw_ro.mean(1).mean():+.4f}) | "
                    f"JAC_new v={jac_res['vault']['new_matched_km']['mean']:.4f}(or={jac_res['vault']['rand_km_orth_mean']:.4f}) "
                    f"w={jac_res['wikitext2']['new_matched_km']['mean']:.4f}(or={jac_res['wikitext2']['rand_km_orth_mean']:.4f})",
                    flush=True,
                )

            seed_arm_res[arm] = {
                "baseline_vault_nll": round(float(base_v.mean()), 6),
                "baseline_wikitext2_nll": round(float(base_w.mean()), 6),
                "by_layer": by_layer,
                "elapsed_sec": round(time.time() - t_arm, 2),
            }
            del model, layers, H_cal
            gc.collect()
            torch.cuda.empty_cache()

        # Per-seed paired contrasts: sync_arm (ii) - base_arm (i)
        s_contrasts: dict[str, Any] = {}
        n_jac_pass_s = 0
        for li in sel_layers:
            lname = f"L{li}"
            s_contrasts[lname] = {}
            for dom in ("vault", "wikitext2"):
                rs = seed_raw[sync_arm][lname]
                rb = seed_raw[base_arm][lname]
                jn_exc_d = rs["jac"][dom]["new_m_exc"] - rb["jac"][dom]["new_m_exc"]
                jn_raw_d = rs["jac"][dom]["new_m_raw"] - rb["jac"][dom]["new_m_raw"]
                jnn_exc_d = rs["jac"][dom]["new_nat_exc"] - rb["jac"][dom]["new_nat_exc"]
                jbp_exc_d = rs["jac"][dom]["bp256_exc"] - rb["jac"][dom]["bp256_exc"]
                an_exc_d = rs[dom]["new_m_exc"] - rb[dom]["new_m_exc"]
                an_raw_d = rs[dom]["new_m_raw"] - rb[dom]["new_m_raw"]
                ann_exc_d = rs[dom]["new_nat_exc"] - rb[dom]["new_nat_exc"]
                ah_exc_d = rs[dom]["half256_exc"] - rb[dom]["half256_exc"]

                pr_slot = pooled_raw[lname][dom]
                pr_slot["jac_new_m_exc_diff"].append(jn_exc_d)
                pr_slot["jac_new_m_raw_diff"].append(jn_raw_d)
                pr_slot["jac_new_nat_exc_diff"].append(jnn_exc_d)
                pr_slot["jac_bp256_exc_diff"].append(jbp_exc_d)
                pr_slot["abl_new_m_exc_diff"].append(an_exc_d)
                pr_slot["abl_new_m_raw_diff"].append(an_raw_d)
                pr_slot["abl_new_nat_exc_diff"].append(ann_exc_d)
                pr_slot["abl_half256_exc_diff"].append(ah_exc_d)
                pr_slot["jac_new_m_exc_sync"].append(rs["jac"][dom]["new_m_exc"])
                pr_slot["jac_new_m_exc_base"].append(rb["jac"][dom]["new_m_exc"])
                pr_slot["abl_new_m_exc_sync"].append(rs[dom]["new_m_exc"])
                pr_slot["abl_new_m_exc_base"].append(rb[dom]["new_m_exc"])

                stg = SEED_DISTILL_UNREAD + seed * 100 + li * 7 + (0 if dom == "vault" else 50)
                jci = TU.boot_ci_1d(jn_exc_d, stg + 1)
                if jci["ci95"][0] > 0.0:
                    n_jac_pass_s += 1
                s_contrasts[lname][dom] = {
                    "jac_new_matched_excess_diff": jci,
                    "jac_new_matched_raw_diff": TU.boot_ci_1d(jn_raw_d, stg + 2),
                    "jac_new_s2ge05_excess_diff": TU.boot_ci_1d(jnn_exc_d, stg + 3),
                    "jac_bp256_excess_diff": TU.boot_ci_1d(jbp_exc_d, stg + 4),
                    "abl_new_matched_excess_diff": TU.boot_ci_1d(an_exc_d, stg + 5),
                    "abl_new_matched_raw_diff": TU.boot_ci_1d(an_raw_d, stg + 6),
                    "abl_new_s2ge05_excess_diff": TU.boot_ci_1d(ann_exc_d, stg + 7),
                    "abl_half256_excess_diff": TU.boot_ci_1d(ah_exc_d, stg + 8),
                }
        per_seed_report[f"s{seed}"] = {
            "seed": seed,
            "overlap_and_k": ov_meta,
            "per_arm": seed_arm_res,
            "sync_minus_base": s_contrasts,
            "n_cells_jac_new_matched_excess_gt_0": int(n_jac_pass_s),
            "elapsed_sec": round(time.time() - t_seed, 2),
        }

    # Aggregate 3-seed paired item-bootstrap (PRIMARY pre-registered reading) + 3-seed paired t-CI!
    agg_cells: dict[str, Any] = {}
    pass_primary = 0
    pass_t_ci = 0
    pass_s2ge05 = 0
    pass_bp256 = 0
    pass_abl_new = 0
    pass_abl_half = 0
    for li in sel_layers:
        lname = f"L{li}"
        agg_cells[lname] = {}
        for dom in ("vault", "wikitext2"):
            pr_s = pooled_raw[lname][dom]
            stg = SEED_DISTILL_UNREAD + 90000 + li * 31 + (0 if dom == "vault" else 13)
            # Average each item's paired diff across all seeds (exact item-paired 3-seed summary)
            item_avg_jn_exc = np.mean(np.stack(pr_s["jac_new_m_exc_diff"], axis=0), axis=0)
            item_avg_jn_raw = np.mean(np.stack(pr_s["jac_new_m_raw_diff"], axis=0), axis=0)
            item_avg_jnn_exc = np.mean(np.stack(pr_s["jac_new_nat_exc_diff"], axis=0), axis=0)
            item_avg_jbp_exc = np.mean(np.stack(pr_s["jac_bp256_exc_diff"], axis=0), axis=0)
            item_avg_an_exc = np.mean(np.stack(pr_s["abl_new_m_exc_diff"], axis=0), axis=0)
            item_avg_ann_exc = np.mean(np.stack(pr_s["abl_new_nat_exc_diff"], axis=0), axis=0)
            item_avg_ah_exc = np.mean(np.stack(pr_s["abl_half256_exc_diff"], axis=0), axis=0)

            seed_means_jn_exc = np.array([float(v.mean()) for v in pr_s["jac_new_m_exc_diff"]], dtype=np.float64)
            seed_means_an_exc = np.array([float(v.mean()) for v in pr_s["abl_new_m_exc_diff"]], dtype=np.float64)
            seed_means_ah_exc = np.array([float(v.mean()) for v in pr_s["abl_half256_exc_diff"]], dtype=np.float64)

            ci_pri = TU.boot_ci_1d(item_avg_jn_exc, stg + 1)
            ci_t = _paired_t_ci_1d(seed_means_jn_exc)
            ci_nat = TU.boot_ci_1d(item_avg_jnn_exc, stg + 2)
            ci_bp = TU.boot_ci_1d(item_avg_jbp_exc, stg + 3)
            ci_ab = TU.boot_ci_1d(item_avg_an_exc, stg + 4)
            ci_ah = TU.boot_ci_1d(item_avg_ah_exc, stg + 5)

            if ci_pri["ci95"][0] > 0.0:
                pass_primary += 1
            if ci_t["ci95_gt_0"]:
                pass_t_ci += 1
            if ci_nat["ci95"][0] > 0.0:
                pass_s2ge05 += 1
            if ci_bp["ci95"][0] > 0.0:
                pass_bp256 += 1
            if ci_ab["ci95"][0] > 0.0:
                pass_abl_new += 1
            if ci_ah["ci95"][0] > 0.0:
                pass_abl_half += 1

            agg_cells[lname][dom] = {
                "sync_jac_new_m_excess_mean": round(float(np.mean([v.mean() for v in pr_s["jac_new_m_exc_sync"]])), 6),
                "base_jac_new_m_excess_mean": round(float(np.mean([v.mean() for v in pr_s["jac_new_m_exc_base"]])), 6),
                "jac_new_matched_excess_diff_item_boot": ci_pri,
                "jac_new_matched_excess_diff_seed_t": ci_t,
                "jac_new_matched_raw_diff_item_boot": TU.boot_ci_1d(item_avg_jn_raw, stg + 6),
                "jac_new_s2ge05_excess_diff_item_boot": ci_nat,
                "jac_bp256_excess_diff_item_boot": ci_bp,
                "sync_abl_new_m_excess_mean": round(float(np.mean([v.mean() for v in pr_s["abl_new_m_exc_sync"]])), 6),
                "base_abl_new_m_excess_mean": round(float(np.mean([v.mean() for v in pr_s["abl_new_m_exc_base"]])), 6),
                "abl_new_matched_excess_diff_item_boot": ci_ab,
                "abl_new_matched_excess_diff_seed_t": _paired_t_ci_1d(seed_means_an_exc),
                "abl_new_s2ge05_excess_diff_item_boot": TU.boot_ci_1d(item_avg_ann_exc, stg + 7),
                "abl_half256_excess_diff_item_boot": ci_ah,
                "abl_half256_excess_diff_seed_t": _paired_t_ci_1d(seed_means_ah_exc),
            }

    verdict = "DISTILLATION_MAKES_TRANSPLANT_READ" if pass_primary >= 4 else "STILL_UNREAD"
    prereg_summary = {
        "rule": "DISTILLATION_MAKES_TRANSPLANT_READ iff (ii) b_prime_distill - (i) a_kl_distill Q_new_matched T0b Jacobian excess over Q_ref^perp-matched rand20 has 95% CI > 0 in >= 4 of 6 layer x domain cells (primary CI: seed-averaged per-item paired bootstrap across n=64 items).",
        "verdict": verdict,
        "bar_met": bool(pass_primary >= 4),
        "n_cells_pass_primary_item_boot": f"{pass_primary}/6",
        "n_cells_pass_seed_paired_t": f"{pass_t_ci}/6",
        "n_cells_pass_per_seed": {f"s{s}": f"{per_seed_report[f's{s}']['n_cells_jac_new_matched_excess_gt_0']}/6" for s in seeds},
        "n_cells_pass_q_new_s2ge05_jac_item_boot": f"{pass_s2ge05}/6",
        "n_cells_pass_q_bp256_jac_item_boot": f"{pass_bp256}/6",
        "n_cells_pass_q_new_matched_abl_excess_item_boot": f"{pass_abl_new}/6",
        "n_cells_pass_half256_abl_excess_item_boot": f"{pass_abl_half}/6",
    }

    report = {
        "status": "EXPLORATORY_LIVESYNC_DISTILL_UNREAD_COMPLETE",
        "authority_ref": "Author's Reply (2026-12-05 ~08:45 PT real time), Point 3: Does distillation make the transplant read?",
        "zero_text_stored": True,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "gpu_name": torch.cuda.get_device_name(0),
        "tf32_matmul": False,
        "tf32_cudnn": False,
        "peak_cuda_mem_allocated_gib": round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 4),
        "peak_cuda_mem_reserved_gib": round(float(torch.cuda.max_memory_reserved() / (1024 ** 3)), 4),
        "baseline_arm": base_arm,
        "sync_arm": sync_arm,
        "seeds": seeds,
        "read_layers": sel_layers,
        "n_vault_items": len(vault_seqs),
        "n_wikitext2_chunks": len(wt2_chunks),
        "n_jac_items_per_domain": N_JAC_ITEMS,
        "n_rand_subspaces": N_RAND,
        "preregistered_reading": prereg_summary,
        "aggregated_3seed_contrasts": agg_cells,
        "per_seed": per_seed_report,
        "total_elapsed_sec": round(time.time() - t0_all, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DISTILL_UNREAD_DONE] verdict={verdict} ({pass_primary}/6 primary, {pass_t_ci}/6 seed-t, {pass_abl_new}/6 abl) | peak={report['peak_cuda_mem_allocated_gib']:.3f}/{report['peak_cuda_mem_reserved_gib']:.3f} GiB | elapsed={report['total_elapsed_sec']:.1f}s -> {args.out_json.name}", flush=True)


def run_self_test() -> None:
    print("=== Running Distill-Unread 3-Seed Q_new Check --mode self_test (CPU only) ===")
    ci_pos = _paired_t_ci_1d(np.array([0.010, 0.012, 0.011]))
    ci_null = _paired_t_ci_1d(np.array([-0.010, 0.012, 0.001]))
    assert ci_pos["ci95_gt_0"] and not ci_null["ci95_gt_0"], (ci_pos, ci_null)
    rng = np.random.default_rng(SEED_DISTILL_UNREAD)
    Q_all, _ = np.linalg.qr(rng.standard_normal((48, 48)))
    Q_ref = Q_all[:, :12]
    Q_bp = np.hstack([Q_ref[:, :8], Q_all[:, 12:16]])
    Qn, m = GU.extract_new_directions(Q_bp, Q_ref, s2_thresh=0.5)
    assert m["k_used"] == 4 and m["max_orth_err_vs_Qref"] < 1e-12
    print(f"  [PASS] paired_t_ci (pos={ci_pos['ci95']}, null={ci_null['ci95']}) & Q_new recovery (k=4, err={m['max_orth_err_vs_Qref']:.2e})")
    print("SELF_TEST_ALL_PASSED_OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="3-Seed Q_new Ablation & T0b Jacobian Check for Distillation Live-Sync")
    ap.add_argument("--mode", required=True, choices=("self_test", "run"))
    ap.add_argument("--ckpt-dir", type=Path, required=False, default=Path("/tmp/saved_livesync_ckpts"))
    ap.add_argument("--frames-pack", type=Path, default=Path("/tmp/livesync_dreamer/data/live_sync_frames_pack.npz"))
    ap.add_argument("--vault-jsonl", type=Path, default=Path("/tmp/livesync_dreamer/data/fresh_code_vault_1000.jsonl"))
    ap.add_argument("--wikitext2-json", type=Path, default=Path("/tmp/livesync_dreamer/data/wikitext2_raw_test.json"))
    ap.add_argument("--read-layers", type=str, default="5,15,22")
    ap.add_argument("--baseline-arm", type=str, default="a_kl_distill")
    ap.add_argument("--sync-arm", type=str, default="b_prime_distill")
    ap.add_argument("--seeds", type=str, default="101,102,103")
    ap.add_argument("--skip-half-rand", action="store_true")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/livesync_dreamer/runs_distill/exploratory_livesync_distill_unread_report.json"))
    args = ap.parse_args()
    if args.mode == "self_test":
        run_self_test()
    else:
        run_distill_unread(args)


if __name__ == "__main__":
    main()
