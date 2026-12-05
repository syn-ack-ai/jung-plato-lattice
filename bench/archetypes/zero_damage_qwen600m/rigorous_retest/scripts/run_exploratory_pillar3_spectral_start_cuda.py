#!/usr/bin/env python3
"""
Pre-Committed Follow-Up Arm for Pillar 3 Scale-Up — `spectral_start`
(Referee Note 2026-12-02 13:50 PT Point 2; AUTHOR KEPT via 16:00 PT Author Reply Point 3).

PRE-COMMITTED STRICTLY BEFORE RUNNING (zero edits to running `run_scaleup_pillar3_cuda.py`
`6d82f6e8` or frozen `score_scaleup_vault.py`). Runs on `dreamer` right AFTER `kd_plus_llama`.

Specification (13:50 PT Point 2; source: mouse project M16):
  - Take the BEST REGISTERED ARM by the vault readout (`prereg_pillar3_scaleup_vault_readout_1055pt.json`,
    lowest 5-seed mean `fresh_code_vault_1000` NLL at S=20000 `best_val_ckpt` among registered `CORE_ARMS`),
    using its EXACT frozen hyperparameters from `scaleup_val500_tuning.json`.
  - Initialize the student's word embedding table (`FreshTinyLM.tok_emb`, `[V, d_emb=128]`, tied
    with LM head) from `Qwen/Qwen3-8B-Base`'s input embedding table squeezed to `d_emb=128` via its
    top 128 **frequency-weighted principal directions** (token frequencies computed STRICTLY on
    the Pillar 3 training split, ZERO val/vault tokens!), rescaled so total entrywise std matches
    the exact normal init (`std = 0.02`).
  - Train 5 paired seeds (`101..105`) across the vault budgets with bit-identical RNG streams,
    data order, KD, and FP32 vault scoring via `run_scaleup_pillar3_cuda.train_single_run`, then
    report paired dual-CI contrasts (5-seed t-CI df=4 AND 10k item-bootstrap 95% CI) against the
    best registered arm and `kd_plus_llama`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import score_scaleup_vault as sv

SEEDS = [101, 102, 103, 104, 105]
STEP_BUDGETS = [1000, 2000, 5000, 10000, 20000]
TEACHER_EMB_HF_ID = "Qwen/Qwen3-8B-Base"
NORMAL_INIT_STD = 0.02
REGISTERED_CORE_ARMS = [
    "ce_only",
    "true_consensus_3fam",
    "matched_shuf_within_position",
    "matched_shuf_global",
    "llama_only_teacher",
    "qwen8b_logit_kd",
    "kd_plus_consensus",
    "kd_plus_within_pos_shuffled",
    "ce_cm_train",
]


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def compute_frequency_weighted_spectral_embedding(
    E_teacher: np.ndarray,
    token_counts: np.ndarray,
    d_emb: int = 128,
    target_std: float = NORMAL_INIT_STD,
    smooth: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute top-`d_emb` frequency-weighted principal projection of `E_teacher` ([V, D_t]),
    rescaled to exact entrywise std = `target_std` (0.02 matching FreshTinyLM normal init).
    Strictly deterministic in float64."""
    E = np.asarray(E_teacher, dtype=np.float64)
    counts = np.asarray(token_counts, dtype=np.float64)
    V, D_t = E.shape
    assert len(counts) == V and d_emb <= D_t and d_emb <= V

    w = counts + float(smooth)
    w = w / float(w.sum())
    mu_w = (w[:, None] * E).sum(axis=0, keepdims=True)  # [1, D_t]
    Ec = E - mu_w
    # Weighted covariance C_w = Ec^T diag(w) Ec in float64
    Ew = Ec * np.sqrt(w)[:, None]
    C_w = Ew.T @ Ew  # [D_t, D_t]
    evals, evecs = np.linalg.eigh(C_w)
    order = np.argsort(evals)[::-1]
    evals_s = np.maximum(evals[order], 0.0)
    V_top = evecs[:, order[:d_emb]]  # [D_t, d_emb]

    proj = Ec @ V_top  # [V, d_emb]
    raw_std = float(proj.std())
    assert raw_std > 1e-12
    scale = float(target_std) / raw_std
    E_spec = (proj * scale).astype(np.float32)

    tot_var = float(evals_s.sum())
    top_var_share = float(evals_s[:d_emb].sum() / max(1e-18, tot_var))
    meta = {
        "vocab_size": int(V),
        "teacher_dim": int(D_t),
        "student_d_emb": int(d_emb),
        "smooth_alpha": float(smooth),
        "n_nonzero_train_tokens": int((counts > 0).sum()),
        "total_train_token_count": int(counts.sum()),
        "top_d_emb_weighted_var_explained": round(top_var_share, 5),
        "raw_proj_std": round(raw_std, 6),
        "rescale_factor": round(scale, 6),
        "final_std": round(float(E_spec.std()), 6),
        "final_mean": round(float(E_spec.mean()), 6),
        "matrix_sha256": hashlib.sha256(E_spec.tobytes()).hexdigest(),
    }
    return E_spec, meta


def select_best_registered_arm(readout_json: Path, budget: int = 20000) -> tuple[str, float]:
    """Select the single best registered arm (lowest 5-seed mean fresh_code_vault_1000 best_val NLL at budget)."""
    rep = json.loads(readout_json.read_text(encoding="utf-8"))
    sk = f"S{budget}"
    arm_tbl = rep["arm_summaries_by_budget"][sk]
    best_arm, best_nll = None, float("inf")
    for arm in REGISTERED_CORE_ARMS:
        if arm not in arm_tbl:
            continue
        nll = float(arm_tbl[arm]["best_val_ckpt"]["fresh_code_vault_1000"]["mean"])
        if nll < best_nll:
            best_nll = nll
            best_arm = arm
    assert best_arm is not None, f"No registered arms found at {sk} in {readout_json}"
    return best_arm, best_nll


def _load_qwen3_8b_base_embedding_table(vocab_size: int) -> tuple[np.ndarray, str]:
    """Load input embedding table from local HF cache for Qwen/Qwen3-8B-Base (safetensors, zero GPU)."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    snap = Path(snapshot_download(TEACHER_EMB_HF_ID, local_files_only=True))
    idx_p = snap / "model.safetensors.index.json"
    if idx_p.exists():
        wmap = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
        key = "model.embed_tokens.weight"
        sf_path = snap / wmap[key]
    else:
        key = "model.embed_tokens.weight"
        sf_path = snap / "model.safetensors"
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        W = f.get_tensor(key).float().numpy()
    assert W.shape[0] >= vocab_size, f"Teacher vocab {W.shape[0]} < student vocab {vocab_size}"
    return W[:vocab_size].copy(), snap.name


def run_spectral_start_gpu(
    p3_dir: Path,
    readout_json: Path,
    out_json: Path,
    budgets: Sequence[int],
    seeds: Sequence[int],
    override_base_arm: str | None = None,
) -> None:
    from transformers import AutoTokenizer

    if str(p3_dir) not in sys.path:
        sys.path.insert(0, str(p3_dir))
    import run_scaleup_pillar3_cuda as P3

    data_dir = p3_dir / "data"
    results_dir = p3_dir / "results_scaleup_base"
    sv.verify_split_hashes(data_dir, data_dir / "scaleup_split_hashes.json")

    if override_base_arm is not None:
        base_arm = override_base_arm
        base_arm_nll = None
    else:
        base_arm, base_arm_nll = select_best_registered_arm(readout_json, budget=max(budgets))
    print(f"[SPECTRAL_START] Selected best registered arm: {base_arm} (S={max(budgets)} vault1000={base_arm_nll})", flush=True)

    tuning_p = results_dir / "scaleup_val500_tuning.json"
    tuning = json.loads(tuning_p.read_text(encoding="utf-8"))
    hp = tuning["frozen_best"][base_arm]
    lr = float(hp["lr"])
    kd_alpha = float(hp.get("alpha", 0.5))
    kd_temp = float(hp.get("temp", 1.0))

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    V = len(tok)

    # Compute token frequencies STRICTLY from Pillar 3 training pack (ZERO val/vault leakage!)
    pack_path = p3_dir / "targets_scaleup_48k_base_gpa_and_llama.npz"
    raw_pack = dict(np.load(pack_path, allow_pickle=True))
    P3._assert_base_teacher_pack(raw_pack)
    tr_ids = np.asarray(raw_pack["tr_ids_flat"], dtype=np.int64)
    valid_ids = tr_ids[(tr_ids >= 0) & (tr_ids < V)]
    counts = np.bincount(valid_ids, minlength=V).astype(np.float64)

    E_teacher, teacher_rev = _load_qwen3_8b_base_embedding_table(V)
    E_spec_np, spec_meta = compute_frequency_weighted_spectral_embedding(E_teacher, counts, d_emb=128, target_std=NORMAL_INIT_STD)
    del E_teacher
    print(
        f"[SPECTRAL_START] Built frequency-weighted spectral embedding from {TEACHER_EMB_HF_ID} ({teacher_rev[:12]}): "
        f"var_explained={spec_meta['top_d_emb_weighted_var_explained']:.4f} std={spec_meta['final_std']:.5f} sha={spec_meta['matrix_sha256'][:12]}",
        flush=True,
    )

    kd_store = None
    if "kd" in base_arm:
        kd_dir = p3_dir / "qwen8b_top64_cache_base"
        P3._assert_allowed_kd_cache(kd_dir)
        kd_store = P3.Qwen8BTop64Store(kd_dir)

    dev = torch.device("cuda")
    val_seqs = P3.unpack_ragged(raw_pack["val_ids_flat"], raw_pack["val_ids_off"])
    vault_seqs = P3.unpack_ragged(raw_pack["vault_ids_flat"], raw_pack["vault_ids_off"])
    d_c = dict(np.load(P3.EXP258_DIR / "targets_qwen600m_code_lattice_30_50_70.npz", allow_pickle=True))
    code399_seqs = P3.unpack_ragged(d_c["ev_ids_flat"], d_c["ev_ids_off"])

    # Inject E_spec strictly after FreshTinyLM.__init__ (preserving exact RNG state & zero edits to P3)
    E_spec_t_cpu = torch.from_numpy(E_spec_np)
    orig_init = P3.FreshTinyLM.__init__

    def _patched_init(self, *i_args, **i_kwargs):
        orig_init(self, *i_args, **i_kwargs)
        assert tuple(self.tok_emb.weight.shape) == tuple(E_spec_t_cpu.shape), (
            f"Shape mismatch: {self.tok_emb.weight.shape} vs {E_spec_t_cpu.shape}"
        )
        with torch.no_grad():
            self.tok_emb.weight.copy_(E_spec_t_cpu.to(dtype=self.tok_emb.weight.dtype, device=self.tok_emb.weight.device))

    P3.FreshTinyLM.__init__ = _patched_init
    try:
        for S in budgets:
            for sd in seeds:
                out_f = results_dir / f"scaleup_spectral_start_S{S}_s{sd}.json"
                if out_f.exists():
                    print(f"[SPECTRAL_START] SKIP existing {out_f.name}", flush=True)
                    continue
                r = P3.train_single_run(
                    base_arm, sd, int(S), lr, raw_pack, val_seqs, tok, dev,
                    kd_store=kd_store,
                    kd_alpha=kd_alpha,
                    kd_temp=kd_temp,
                    eval_vault_seqs=vault_seqs,
                    eval_code399_seqs=code399_seqs,
                    eval_wt2=(int(S) in (1000, 20000)),
                    save_ckpt_prefix=None,
                )
                r["arm"] = "spectral_start"
                r["reported_arm"] = "spectral_start"
                r["base_registered_arm"] = base_arm
                r["nominal_steps"] = int(S)
                r["spectral_init_meta"] = spec_meta
                r["teacher_emb_hf_id"] = TEACHER_EMB_HF_ID
                r["teacher_emb_rev"] = teacher_rev
                r["referee_note_ref"] = "REFEREE NOTE 2026-12-02 13:50 PT Point 2 (KEPT 16:00 PT)"
                out_f.write_text(json.dumps(r))
                print(
                    f"[GRID:spectral_start({base_arm})] S={S:5d} s={sd} | "
                    f"vault1000(best)={r['best_val_ckpt']['fresh_code_vault_1000']['nll']:.5f} "
                    f"final={r['final_ckpt']['fresh_code_vault_1000']['nll']:.5f} | "
                    f"code399={r['best_val_ckpt']['code_eval_399']['nll']:.5f} | t={r['train_gpu_sec']:.1f}s",
                    flush=True,
                )
    finally:
        P3.FreshTinyLM.__init__ = orig_init

    # Emit paired contrast readout for spectral_start vs base_arm (and kd_plus_llama if present)
    contrasts: dict[str, Any] = {}
    for bi, S in enumerate(budgets):
        sk = f"S{S}"
        sp_runs = [json.loads((results_dir / f"scaleup_spectral_start_S{S}_s{sd}.json").read_text()) for sd in seeds]
        ba_runs = [json.loads((results_dir / f"scaleup_{base_arm}_S{S}_s{sd}.json").read_text()) for sd in seeds]
        contrasts[sk] = {}
        for ckpt in ("best_val_ckpt", "final_ckpt"):
            contrasts[sk][ckpt] = {
                f"spectral_start_minus_{base_arm}": {
                    "vault1000": sv.paired_contrast_dual_ci([r[ckpt]["fresh_code_vault_1000"] for r in sp_runs], [r[ckpt]["fresh_code_vault_1000"] for r in ba_runs], n_boot=10000, boot_seed=5680 + bi * 10 + (0 if ckpt == "best_val_ckpt" else 5)),
                    "code399": sv.paired_contrast_dual_ci([r[ckpt]["code_eval_399"] for r in sp_runs], [r[ckpt]["code_eval_399"] for r in ba_runs], n_boot=10000, boot_seed=5681 + bi * 10 + (0 if ckpt == "best_val_ckpt" else 5)),
                }
            }
            if all((results_dir / f"scaleup_kd_plus_llama_S{S}_s{sd}.json").exists() for sd in seeds):
                kdl_runs = [json.loads((results_dir / f"scaleup_kd_plus_llama_S{S}_s{sd}.json").read_text()) for sd in seeds]
                contrasts[sk][ckpt]["spectral_start_minus_kd_plus_llama"] = {
                    "vault1000": sv.paired_contrast_dual_ci([r[ckpt]["fresh_code_vault_1000"] for r in sp_runs], [r[ckpt]["fresh_code_vault_1000"] for r in kdl_runs], n_boot=10000, boot_seed=5682 + bi * 10),
                    "code399": sv.paired_contrast_dual_ci([r[ckpt]["code_eval_399"] for r in sp_runs], [r[ckpt]["code_eval_399"] for r in kdl_runs], n_boot=10000, boot_seed=5683 + bi * 10),
                }

    rep = {
        "status": "EXPLORATORY_UNREGISTERED",
        "item": "Pillar 3 Scale-Up Follow-Up Arm — spectral_start (13:50 PT Point 2; KEPT 16:00 PT)",
        "script_sha256": _sha256_file(Path(__file__).resolve()),
        "base_registered_arm": base_arm,
        "frozen_hyperparams": hp,
        "teacher_emb_hf_id": TEACHER_EMB_HF_ID,
        "teacher_emb_rev": teacher_rev,
        "spectral_init_meta": spec_meta,
        "contrasts_by_budget": contrasts,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[SPECTRAL_START] DONE saved={out_json.name} sha={_sha256_file(out_json)[:12]}", flush=True)


def _self_test() -> None:
    rng = np.random.default_rng(1350)
    V, D_t, d_emb = 300, 64, 16
    # Low-rank signal concentrated on frequent tokens + isotropic noise on rare tokens
    Z = rng.normal(size=(V, 8))
    U = rng.normal(size=(8, D_t))
    E = Z @ U + rng.normal(scale=0.1, size=(V, D_t))
    counts = np.zeros(V, dtype=np.float64)
    counts[:50] = 1000.0
    E_spec, meta = compute_frequency_weighted_spectral_embedding(E, counts, d_emb=d_emb, target_std=0.02)
    assert E_spec.shape == (V, d_emb) and E_spec.dtype == np.float32
    assert abs(float(E_spec.std()) - 0.02) < 1e-5, meta
    assert meta["top_d_emb_weighted_var_explained"] > 0.90, meta
    print(f"[PILLAR3_SPECTRAL_START_SELF_TEST] PASS std={meta['final_std']:.5f} var_expl={meta['top_d_emb_weighted_var_explained']:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pillar 3 spectral_start follow-up arm (13:50 PT Point 2)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--p3-dir", type=Path, default=Path.home() / "systemone" / "bench" / "archetypes" / "exp268_pillar3_scaleup")
    ap.add_argument("--readout-json", type=Path, default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "prereg_pillar3_scaleup_vault_readout_1055pt.json")
    ap.add_argument("--out-json", type=Path, default=SCRIPT_DIR.parent / "v4_reasoning_unlock" / "exploratory_pillar3_spectral_start_readout.json")
    ap.add_argument("--steps-list", type=str, default=",".join(str(x) for x in STEP_BUDGETS))
    ap.add_argument("--seeds", type=str, default=",".join(str(x) for x in SEEDS))
    ap.add_argument("--override-base-arm", type=str, default=None)
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return
    budgets = [int(x) for x in args.steps_list.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    run_spectral_start_gpu(args.p3_dir, args.readout_json, args.out_json, budgets, seeds, args.override_base_arm)


if __name__ == "__main__":
    main()
