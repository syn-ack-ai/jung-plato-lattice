# Design Note: Qwen Core Graft (`Qwen3-0.6B-Base`)

**Status:** `DESIGN ONLY — DO NOT BUILD OR RUN` (per Author's Note, 2026-12-05 ~15:05 PT).  
**Build Gates (both required before writing code or running jobs):** (i) `tinyarch` reports `PROTECT AT FORMATION` ratchet/margin results on `DEV`; (ii) `PR agent` reports and closes the locked Stage 3 distillation `Q_new` verdict.  
**Hardware & Policy:** `dreamer` RTX 4090 (24 GB, `$0.00`), `bf16`, `TF32` OFF, `--local-files-only`. **Base checkpoint only:** `Qwen/Qwen3-0.6B-Base` (already cached on `dreamer`: `28` layers `L0–L27`, `d=1024`, `16` Q heads / `8` KV heads [2:1 GQA], `d_head=128`, `d_ff=3072`, `V=151,936`, tied embeddings). **Zero model downloads, zero HF Jobs (`~$3` reserve untouched), zero `paper/` edits.** Final weights + graft masks persist to `dreamer` ext4 (`saved_livesync_ckpts/`), SHA-256 verified and mirrored locally.

**Artifact Prerequisite (honest cache check):** No 7-teacher weights may be downloaded. The pilot expects a pre-cached **7-teacher shared reasoning core** (`~top-32` GPA targets per depth + token-alignment manifest + varied-layout task splits) copied from `tinyarch`'s existing cache (verify all 7 teachers are base weights if strict base-only applies). *Fallback check:* this repo's `dreamer` cache currently holds **6 base non-student models** on Sec 4.1/B3 (`sec41_states/`) and **4 base teachers** on AST code (`live_sync_frames_pack.npz`), not a 7-teacher varied-layout reasoning pack.

---

## Motivation

Prior live-sync runs (`58fb108`, `2c1dd4a`) showed that injecting an unselective 256-dim variance-PCA consensus (`λ=0.5`) during plain code LM creates **unread geometry** (`Q_new` orthogonal to `step0` top-256 PCA has lower output-Jacobian share than the baseline in 6/6 cells) at a small monotonic tax once the `KL` anchor is controlled (`a_kl`). Three changes target the root causes simultaneously: (a) narrow the target to the **~top-32 shared reasoning core**; (b) **imprint only directions `Qwen3-0.6B-Base` lacks**, rotated into Qwen's native frame; and (c) train lightly on **varied-layout tasks that demand the skill**, while guarding Qwen's existing routing heads with a **one-sided ratchet** rather than freezing them.

---

## 1. Zero-Training Check: Existing Core Coverage in `Qwen3-0.6B-Base`

Before any weight update, measure how much of the 7-teacher core `C_d` (`k = 32`; sensitivity check `k ∈ {16, 64}`) untouched `Qwen3-0.6B-Base` already represents across depths `d ∈ {15, 20, 30, 40, 50, 60, 70, 80, 85}%` (`L4, L5, L8, L11, L14, L17, L20, L22, L24`, or all 28 layers in one fast pass; **never read token position 0**, Item 155).

- **Split (zero leakage):** Group strictly by item/prompt into `FIT` (centering `μ_H, μ_C`, scalar scale `α_d`, orthogonal rotation `Q_d`) and `HELD_OUT` (**seen-layout** and **unseen-layout** reported separately).
- **Rotation fit (geometry-preserving Procrustes):** Note `Q ∈ R^{1024 × k}` (`Q^T Q = I_k`) is rectangular (Stiefel), so on `FIT` solve the exact closed-form embedding problem `min_{Q^T Q = I_k} || H̃_d − β C̃_d Q^T ||_F^2`, giving `Q_d = U V^T` from `SVD(H̃_d^T C̃_d) = U Σ V^T` (rotates the `k`-dim core directly into Qwen's native `R^{1024}` frame without distorting angles), then set scalar readback scale `α_d = ⟨H̃_d Q_d, C̃_d⟩ / ||H̃_d Q_d||_F^2` on `FIT` (so global RMS mismatch does not masquerade as a missing subspace). Report **square** `O(k)` Procrustes inside Qwen's top-`k` PCA and ridge-OLS `R²_frob` as lower/upper-bound diagnostics.
- **Primary metrics (per depth `d`, plus per core axis `j ∈ {1..k}`):**
  - Held-out `R²_frob(d) = 1 − || C̃_d − α_d H̃_d Q_d ||_F^2 / || C̃_d ||_F^2` (both energy-weighted and column-standardized `C_d`), with **10,000-resample item-clustered bootstrap 95% CIs**.
  - **Ceiling:** Leave-one-teacher-out inter-teacher `R²_ceil(d)` (and per-axis `r²_ceil,j(d)`) on the exact same `HELD_OUT` split.
  - **Null controls:** (a) prompt-deranged/shuffled `C_d` (finite-sample fit floor); (b) 20 covariance-matched random `k`-dim subspaces `Q_rand20` drawn from `Σ_H`.
  - **Read-vs-present baseline:** Subspace overlap of `Q_d` with `step0`'s top-256 PCA and `T0b` top-64 output-Jacobian energy share on each deficit axis.
- **Deficit selection & Go/No-Go gate (locked on `DEV` before Stage 2):**
  - Define each depth's **deficit set** `S_def(d) = { j : r²_qwen,j(d) < τ_def · r²_ceil,j(d) and r²_ceil,j(d) >= τ_share }` (initial nominal `τ_def = 0.50`, `τ_share = 0.30`; finalized before running).
  - **STOP / NO-GO** if `R²_frob(d) >= 0.90 · R²_ceil(d)` at every depth (no missing core; bottleneck is readout/routing, not representation). Otherwise lock the **1–3 peak-gap depth(s) `d*`** and their exact `S_def(d*)` masks (`k_def <= 32`).

---

## 2. Three-Arm Pilot (`3` Seeds `{101, 102, 103}`, Matched Streams)

All three arms start from untouched `Qwen3-0.6B-Base`, use identical `row_stream` order, light fine-tuning budget (exact steps/`LR` sized to task data to avoid overfitting; `fp32` AdamW master weights, `--grad-checkpoint`), varied-layout training prompts **requiring the target skill** (disjoint layouts held out for `TEST_UNSEEN`), and the exact **do-no-harm top-32 KL anchor** `L_KL` (`λ_KL = 1.0`, per-row gather from `b45c6d9`, peak VRAM ~15–17 GiB).

| Arm | Objective | Purpose |
|---|---|---|
| **1. `task_kl`** | `L_CE(task) + λ_KL · L_KL_ref` | Proper KL-anchored baseline (per `a_kl` finding `2c1dd4a`). |
| **2. `task_kl_graft`** | Arm 1 `+ λ_graft · L_core_def` | Tests whether selective deficit-only core imprinting helps when task demands the skill. |
| **3. `task_kl_graft_ratchet`** | Arm 2 `+ λ_rat · L_ratchet(H_prot)` | Tests whether a one-sided ratchet protects existing routing heads during graft formation. |

- **Selective core imprint (`L_core_def`):** Rotate `C_d*` into Qwen's native frame via **frozen** `step0` Procrustes `Q_d*` (anchored on all `k` axes, or on already-present axes `S_have` so `S_def` enters `S_have^⊥` without rotating existing features). Penalize **only** `j ∈ S_def(d*)`, using a small noise-floor margin (e.g., per-axis Huber/hinge squared error zeroed below teacher inter-model dispersion) and conservative dose `λ_graft` (tuned to stay below the `λ=0.5` tax regime seen in `3c46150`). Schedule (`joint` vs. short warm-up + decay) locked before running.
- **Protected head set (`H_prot`, zero-training on `DEV`):** Score all `28 × 16 = 448` heads at `step0` by head-output mean-ablation `ΔNLL` and selector-like attention mass (operand/entity/delimiter pick-up on `DEV` skill prompts + `WikiText-2`/code fluency). Select top-`M` heads `H_prot`.
- **One-sided ratchet (`L_ratchet`, NOT freezing):** Exact head score `s_h(θ)`, margin `δ`, and `λ_rat` imported from `tinyarch`'s `PROTECT AT FORMATION` DEV result:
  `L_ratchet(θ) = λ_rat · Σ_{h ∈ H_prot} ReLU(s_h^ref − δ − s_h(θ))²`.
  Heads that improve or stay within slack `δ` get **zero penalty**; only downward collapse is pushed back. **GQA note:** pairs of query heads `(2i, 2i+1)` share one `W_K, W_V` head in `Qwen3-0.6B-Base`, so `L_ratchet` monitors both sibling query heads whenever either enters `H_prot`.
- **Deferred controls (run *only* if Arm 2 or 3 beats Arm 1):** `task_kl_ratchet` (decouple ratchet from graft) and shuffled-core `task_kl_graft_shuf` (rule out generic regularization).

---

## 3. Scoring, Controls & Decision Matrix

1. **Unseen-layout task accuracy (primary behavioral):** Exact-match accuracy on strictly held-out layouts (`TEST_UNSEEN`; `TEST_SEEN` reported beside it to measure memorization gap). Report **paired per-problem difference** (`Arm 2 − Arm 1`, `Arm 3 − Arm 1`, `Arm 3 − Arm 2`) with **95% paired bootstrap CIs (10k resamples) + exact two-sided McNemar `p`**, per seed and pooled over 3 seeds (both problem-clustered seed-averaged bootstrap and raw pooled discordant counts).
2. **General capability & forgetting guardrails:** `HumanEval` (`n=164`) and `Sanitized MBPP` (`n=427`) pass@1 with the **same paired per-problem bootstrap CIs + exact McNemar `p`**; `WikiText-2` raw test NLL (`n=583`, forgetting vs. `step0`); `fresh_code_vault_1000` NLL (`n=1,000`, already cached).
3. **`Q_new` Jacobian read test (primary mechanistic):** Reuse the `run_exploratory_livesync_distill_unread_cuda.py` protocol on the implanted deficit directions orthogonal to `step0`'s top-256 PCA (`Q_def_new`), against `Q_ref^⊥`-restricted covariance-matched `rand20` controls, evaluated on **(a) `TEST_UNSEEN` task prompts** (where the skill is active) and **(b) `vault` & `WikiText-2`**:
   - Primary: `T0b` top-64 output-Jacobian energy-share excess (`Arm 2/3 − Arm 1`, seed-averaged per-item paired bootstrap 95% CI).
   - Secondary: centered calibration mean-ablation excess, `0.5x` half-scale excess, held-out `R²_frob` gain on `S_def(d*)`, and protected-head score change `Δs_h` (`h ∈ H_prot`) + `||ΔW_h||_F` (confirming non-frozen adaptation).

| Outcome | Unseen-Layout Acc (`vs. task_kl`) | Task `Q_def_new` Jac Excess | Guardrails (`HE/MBPP/WT2`) | Interpretation |
|---|---|---|---|---|
| **No-Go** | *(not run)* | *(not run)* | *(not run)* | Check 1 shows `R²_frob >= 0.90 · R²_ceil` everywhere; skip graft. |
| **Read Graft** | 95% CI strictly `> 0` | 95% CI strictly `> 0` | Within tolerance (no drop CI `< 0`) | Core implanted **and** causally read; unlock deferred decoupling controls. |
| **Ratchet Rescue** | Arm 3 `>=` Arm 2 `> ` Arm 1 | `> 0` | Arm 3 recovers Arm 2 drop & `Δs_h >= −δ` | One-sided ratchet preserves existing routing while graft forms. |
| **Unread Repeat** | Null or `< 0` | `<= 0` (even if `R²_frob` rises) | Any | Deficit core remained unread despite task pressure; stop scaling `λ_graft`. |

*Pre-registration note:* Exact `τ_def`, `τ_share`, `d*`, `λ_graft`, `λ_rat`, `δ`, `M`, step budget, and guardrail tolerances will be locked in `prereg_missing_part.md` **only after** both build gates clear and Check 1 completes.
