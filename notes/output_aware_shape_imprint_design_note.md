# Design Note: Output-Aware Shape Imprint Target for Pillar 3 and the Mouse

**Status:** DESIGN ONLY — Exploratory track. Zero runs launched, zero `paper/` edits, zero Mac Studio jobs.
**Authority:** Author's Reply (`2026-12-04 ~17:55 PT`, Point 3): *"Design only, after T3/T4 report: an 'output-aware shape' target (the teachers' top output-sensitive directions, or an output-fitted codec as in Item 165) as an alternative imprint target for the Pillar 3 student and, later, the mouse."*
**Date:** `2026-12-04` (drafted immediately after `T0b`, `T0b` multi-position JVP, `T3`/`T3b`, and `T4` reported).

---

## 1. Motivation: Why Variance-Selected PCA Leaves Predictive Structure Behind

Every Pillar 3 imprint run to date (and the mouse project's shape target) selects the teacher's `k`-dimensional subspace strictly by **activation variance** (top-`k` PCA of hidden states). Four completed empirical tests in this session now quantify exactly what variance selection keeps and what it drops:

1. **Item 165 Stage A First Pass (`Qwen/Qwen3-8B-Base` head, clean `bf16` CUDA, zero softcap bug; `exploratory_item165_stageA_companions_3cde_partial_report.json`):**
   - Whole `Qwen3-8B` final hidden state (`Row 1`): **`2.33356` nats**.
   - Variance PCA-256 of `Qwen3-8B` alone (`Row 2`): **`3.76520` nats** (`+1.432` nats worse than whole).
   - 3-family equal-weight Ridge combination (`Row 3d`): **`2.41599` nats** (`Row 3e` weighted: **`2.26466` nats**, beating `Row 1` on `384/491` held-out passages, `-0.065 [-0.077, -0.053]`).
   - Compressing `Row 3d` to `k = 384` by **variance PCA** (`Comp Row 4`): **`3.43662` nats** (`+1.021` nats lost).
   - Compressing `Row 3d` to the **identical rank `k = 384`** by an **output-fitted KL linear codec** (`Comp Row 5`, `noise = 0.5`): **`2.78609` nats** — **`-0.65053` nats better than variance PCA-384**, recovering **63.7%** of the variance-PCA-384 NLL loss and matching variance PCA at **`k = 1,024`** (`2.77184` nats) in **37.5% of the dimensions**.
   - *(Secondary reference with explicit caveat: Item 165 Second Pass on `google/gemma-4-31B` [`exploratory_item165_stageA_second_pass_report.json`] showed the same direction at `k = 384` [`Row 4` variance PCA `6.41418` → `Row 5` KL linear codec `4.74459`, `KL = 0.177`, `89.7%` gap recovery], but Second Pass omitted Gemma-4's `final_logit_softcapping = 30.0` [partial softcap-30 rescore gave `Row 1 = 1.90913`, `Row 2 PCA-256 = 3.75724`, `Row 3a = 2.23093`], so First Pass on `Qwen3-8B` is the unconfounded anchor.)*

2. **`T0b` Single-Position & Multi-Position JVP (`exploratory_hub_t0b_write_coverage_report.json`, `exploratory_hub_t0b_multipos_jvp_report.json`):**
   - At mid-to-late depths across 5 `bf16` base families, top-256 variance PCA captures only a modest slice of output-sensitive Jacobian energy (`W_J`), and equal-norm pushes orthogonal to PCA-256 often move logits nearly as strongly as — or on `Gemma 4 E4B` (`d15–d50`), **more strongly than** — inside-PCA pushes.
   - Multi-position JVP (`+1, +4, +8, +16` tokens ahead, matched-batch zero-drift `zeroKL = 0`) refuted the hypothesis that variance PCA-256 secretly carries forward-looking multi-token leverage (`0/25` cells clear `1.5×` by 95% CI; relative inside-PCA leverage decays monotonically from `h0` to `+4..+16` in every standard-residual model).

3. **`T3` / `T3b` Fact Keys, `T4` Additive Steering, & `T4` Write-Basis (`exploratory_hub_t3b_entity_and_fact_hub_report.json`, `exploratory_hub_t4_exp241_rerun_report.json`, `exploratory_hub_t4_write_basis_report.json`):**
   - On `T3`/`T3b`, variance-PCA alignment on generic neutral text sat at the random floor (`0.5–1.5%`) for fact keys, whereas domain-focused calibration restored `14–20%` (label-free entity positions) and `51–67%` of self-swap (fact-fitted Procrustes, with `89–100%` hub retention when sample-matched).
   - On `T4`, in the task-competent base recipient (`qwen35_9b_base`, `81.7%` baseline accuracy), mid-depth (`d50`) steering via the variance-PCA-256 hub cleanly cleared `rand_pca_16` max and `shuffled` controls while retaining `78–86%` of direct pairwise shift, yet plateaued at `10–12%` flip rate (`17%` native ceiling).
   - **Crucial empirical lesson from `T4` Write-Basis (`d7b5aa40` & `T4 d50` rerun `def9aef5`, BOTH COMPLETE):**
     - On the initial `val_selected` run (`d7b5aa40`, `d30→d15`), swapping the write basis from `PCA-256` to raw unweighted Top-64 Jacobian (`write_jac256`, 84–90% orthogonal to `PCA-256`) degraded steering severely on `gemma4_e4b → qwen35_9b` across `α = 0.5..8.0` (`-0.028` to `-0.759`), while `write_pca512` stayed flat at low KL.
     - On the clean, unconfounded **`d50 → d50 (L16)` rerun (`exploratory_hub_t4_write_basis_d50_rerun_report.json`, `def9aef5`, `dreamer` RTX 4090 `18.25 GiB` peak)** testing all four bases (`write_pca256`, `write_pca512`, `write_jac256`, and **Option A `write_fc256`**):
       - **Locked verdict (`"the write basis is the bottleneck"`): `NOT_MET` (`0/24` contrasts beat `write_pca256` by 95% CI `> 0` across all 8 doses `α = 0.5..16.0`, both within and above `KL <= 0.05`).** At `α = 4.0` (`KL <= 0.05`, `rand16 maxAbs = 0.138`): `recipient_native = +0.3375` (`13.3%` flips), `direct_pairwise = +0.2292` (`8.3%`), **`write_pca256 = +0.1771`** (`5.0%`, `kl = 0.0454`), `write_pca512 = +0.1729` (`6.7%`, `diff -0.0042 [-0.0135, +0.0042]`, `kl = 0.0494`), **`write_fc256 = +0.1594`** (`3.3%`, `diff -0.0177 [-0.0271, -0.0083]`, `kl = 0.0437`), `write_jac256 = +0.0958` (`1.7%`, fails `rand16` at all 8/8 doses), `shuffled = +0.0281`.
       - **Option A (`write_fc256`) rescued `~80%` of raw `write_jac256`'s degradation** (`cos_to_nat 0.244` vs `0.110`; forward projection KL at `L16` **`0.04696` vs `0.15855` nats**, `3.4×` lower; clears `rand16` at `α = 1–6` and matches `write_pca256`'s `10.0–11.7%` flips at `α = 8–12`), **yet STILL failed to beat `write_pca256` (`proj_KL = 0.04079` nats, `cos_to_nat = 0.301`)** — failing Section 3.1's `>= 30%` forward-KL reduction gate at mid-depth `L16`!
       - **Implication for Design Choice (Option A vs Option B):** At mid-depth (`L16`), variance PCA-256 already leaves only `0.041` nats of forward projection KL (tiny headroom) and a `768`-row Rademacher VJP sketch in `d = 4,096` is noisier than `4,000`-token `Σ_h`, whereas at the **final pre-head layer (`Option B`, Item 165 KL linear codec)** variance PCA leaves `+1.43` nats of headroom and Option B already recovered `63.7%` (`-0.651` nats). **Option B (pre-head KL linear codec) is therefore the stronger primary candidate; Option A (`W_FC`) at mid-depth must first clear Section 3.1's `>= 30%` KL gate (with a larger VJP budget or late depth `d85%`) before any student run.**

**Core Hypothesis:** If a fixed-rank `k`-dimensional teacher target (`k = 256` or `384`) is chosen by **output sensitivity** rather than **hidden-state variance**, the same student capacity and training budget (`L_shape` + `L_CE`, and optionally `+ L_KD`) should inherit more of the teacher's predictive computation per target dimension, improving held-out next-token NLL (and downstream code/reasoning accuracy) beyond variance-PCA imprinting at matched rank `k`, matched compute, and matched shuffled/regularization controls.

---

## 2. Two Candidate Constructions of an "Output-Aware Shape" Target

Both constructions preserve the exact student-side architecture and interface (an `[N_tokens, k]` target matrix per imprinted depth `d`, RMS-1 normalized and optionally whitened per direction, aligned across multi-family teachers by GPA when building a consensus). They differ in **how** each teacher's `d_m -> k` projection matrix `P_m` is fitted.

### Option A — Output-Sensitive Jacobian / VJP Basis (`W_jac`, General Depth `d ∈ {30, 50, 70, 85}%`)

For any teacher `m` at any hidden depth `d` (including mid-depths `30–70%` where the final `lm_head` cannot be applied directly):

1. **Calibration text:** Sample `M_jac = 256`–`512` strictly training-split passages (`scaleup_train_48000` for Pillar 3; training-only text for the mouse; zero overlap with `fresh_code_val_500`, `fresh_code_vault_1000`, `code_eval_399`, or `WikiText-2`). Never read position `0` (Item 155).
2. **Label-free output-sensitivity covariance (`G_J`):** At sampled non-zero token positions `t`, compute the teacher's next-token logits `z_t = f_m(x_{<=t})`. Using either:
   - **(A1) Top-`M` Centered Logit VJP (deterministic, exact on top `M = 32` or `64` tokens):** For the top-`M` predicted tokens at position `t`, form probability-weighted centered logit probes `v_j = sqrt(p_j) (e_j - p)` (exact Fisher-information square root on the top-`M` support) and backpropagate through layers `l_d .. L` to obtain `g_{t,j} = ∂(v_j^T z_t) / ∂h_{t,d} ∈ R^{d_m}`, or
   - **(A2) Hutchinson-Fisher Rademacher VJP (`Q = 8`–`16` draws per position, cheap at any depth):** Sample `r_q ~ Rademacher(M)` on top-64 probabilities `p_t`, compute `u_q = p_t^{1/2} ⊙ r_q - p_t (p_t^{1/2} · r_q)`, and backpropagate `∂(u_q^T z_t) / ∂h_{t,d}` (`E[g g^T] = J_d^T F_t J_d`, the exact **Gauss-Newton / Fisher pullback metric** at depth `d`!).
3. **Metric-Weighted Basis (Crucial Stability Step!):**
   - Raw top-`k` eigenvectors of `G_J = E[J^T F J]` can select tiny-variance "amplified noise" directions (e.g., LayerNorm-sensitive or outlier coordinates where `||h · w||` is tiny but `||J w||` is huge).
   - The **exact quadratic KL-optimal rank-`k` linear projection** under small perturbations is the **Canonical / Karhunen-Loève Fisher-Covariance generalized eigensystem** (equivalently, PCA in the whitened output metric):
     $$\Sigma_h^{1/2} G_J \Sigma_h^{1/2} u_i = \lambda_i u_i, \qquad w_i = \Sigma_h^{-1/2} u_i \;\; \text{(or ridge-stabilized } (\Sigma_h + \epsilon I)^{-1/2}\text{)},$$
     where $\Sigma_h = \text{Cov}(h_d)$ is the hidden-state covariance on training text.
   - **Why this matters:** Each retained direction $i$ has expected KL contribution proportional to $\lambda_i = \text{Var}(h_d^T w_i) \cdot \|J w_i\|_F^2$ — it keeps directions that are **both actually used by the teacher on data AND causally read by the downstream network**. Directions with huge variance but zero readout effect ($\|J w\|_F \approx 0$) drop out; directions with huge sensitivity but zero data variance ($\text{Var} \approx 0$) also drop out!
   - **Pre-test sanity check (CPU/small GPU, before any student training):** Verify on `fresh_code_val_500` that projecting `h_d` onto the top-`k` Fisher-Covariance basis `W_FC` yields substantially lower forward-pass KL (`D_KL(p(h_d) || p(h_d_proj))`) than equal-rank variance PCA-`k` and raw unweighted `W_jac`.

### Option B — Item 165 Output-Fitted KL Linear Codec (`E_k, D_k`, Final-Stratum / Late-Depth `d ∈ {85, 95, 100}%`)

Direct adaptation of Item 165 Stage A `Row 5` (`codec_first_companion_row3d_ridge_k384.npz` / `codec_second_ridge_k384.npz`):

1. **Architecture:** For teacher `m` (or a multi-teacher Ridge-aligned combination in one anchor teacher's pre-head space, as in Item 165 `Row 3d`/`3e`), train a lightweight bottleneck `(E_k ∈ R^{d_m × k}, D_k ∈ R^{k × d_m})` on **training-split states only** (position 0 excluded):
   $$c = E_k^T (h - \mu) + \xi, \quad \xi \sim \mathcal{N}(0, \sigma^2 I_k), \qquad \hat{h} = \mu + D_k^T c,$$
   minimizing exact output KL divergence through the teacher's **frozen** final RMSNorm + `lm_head` (including `final_logit_softcapping = 30.0` whenever present, e.g. Gemma 4!):
   $$\mathcal{L}_{\text{codec}}(E_k, D_k) = \mathbb{E}_{h \sim \text{train}} \Big[ D_{\text{KL}}\big(\text{softmax}(\text{head}(h)) \,\|\, \text{softmax}(\text{head}(\hat{h}))\big) \Big] + \gamma_{\text{orth}} \|E_k^T E_k - I_k\|_F^2.$$
2. **Why `noise σ > 0` (`σ = 0.5` in Item 165) is essential for imprinting:** A student trained with MSE/cosine shape loss never reproduces the teacher's `k`-vector to machine precision; it approximates `c` with finite residual error. Training the codec with isotropic Gaussian channel noise `σ ∈ {0.25, 0.5}` automatically shapes the `k` coordinates so that **every coordinate carries smooth, noise-tolerant predictive information** rather than brittle high-frequency cancellations (verified in Item 165 Second Pass, where `σ = 0.5` degraded by only `+0.033` nats at eval noise `0.25`).
3. **Target extracted for the student:** Save the clean encoder output `z_codec = E_k^T (h - \mu)` (per-direction z-scored / RMS-1 normalized, plus `E_k, D_k, \mu` saved explicitly per `15:50 PT` Section C so the codec frame is 100% reusable!).
4. **Cross-family consensus variant (`Option B-multi`):** Fit the codec on the **Item 165 `Row 3d`/`3e` multi-teacher Ridge-combined state** in one anchor teacher's pre-head space (or align each teacher's per-teacher codec codes `z_codec^{(m)}` via 10-round GPA on shared training positions). Note the **tokenizer alignment nuance**: for same-depth multi-teacher consensus without shared tokenizers, per-teacher `Option A` Fisher-Covariance codes aligned via GPA on shared exact-boundary tokens (canonical SentencePiece-safe matcher, `86%` coverage) or per-teacher `Option B` codes aligned via GPA avoids any single-teacher head bias.

### Comparison: Option A vs. Option B

| Property | Option A (`W_FC`: Fisher-Covariance VJP) | Option B (Item 165 KL Linear Codec) |
|---|---|---|
| Applicable depths | **Any depth** (`30%, 50%, 70%, 85%`) — matches Pillar 3's 3-depth imprint directly! | Best at **final pre-head layer** (`100%`) or late depth (`85%` via partial suffix forward pass) |
| Exact objective | Second-order (exact local KL / Fisher metric) | Exact global KL under finite student noise `σ` |
| Fit cost (1 teacher, 1 depth, `bf16` GPU) | `~3–6 min` (`256` passages × `Q=16` VJPs on 1× RTX 4090 / L40S) | `~5–10 min` (`1,200` Adam steps on cached pre-head states; zero backbone backward!) |
| Multi-family GPA compatibility | Direct (`[N, k]` per teacher → 10-round GPA) | Direct (either GPA across per-teacher codecs, or single codec on `Row 3d`/`3e` combined state) |
| Risk / failure mode | Local Taylor approximation breaks under large student error; requires `Σ_h` ridge stabilization | Only natively lives at final pre-head layer unless suffix-propagated (expensive at `d30/d50`) |
| **Recommended pilot choice** | **Primary for multi-depth Pillar 3 (`d30/50/70` or `d50/70/85`)** | **Primary for single-site pre-head Pillar 3 & Mouse Stage B (`d85/final`)** |

---

## 3. Concrete Experimental Protocol — Stage 1: Pillar 3 Student (`~16M` From-Scratch Code LM)

Designed as a strict apples-to-apples drop-in replacement on the exact frozen Pillar 3 scale-up harness (`run_scaleup_pillar3_cuda.py`, `scaleup_train_48000`, `fresh_code_val_500`, `fresh_code_vault_1000`, cross-source `code_eval_399`, `WikiText-2`, `bf16` weights + `fp32` optimizer, TF32 OFF, position 0 excluded, `5` seeds `{101..105}`, matched rank `k = 256` or `384`).

### 3.1 Pre-Training Diagnostic Gate (Cheap, Before Any Student Trains)

Before launching a single student run, verify on `fresh_code_val_500` (using the teacher's own forward pass / head):
1. **Forward KL Compression Check:** Replacing teacher state `h_d` with its rank-`k` projection `P_k(h_d)` must achieve **at least `30%` lower held-out KL** (from the unmodified teacher) under the output-aware target (`W_FC` or `Codec-k`) than under matched-rank variance PCA-`k` at the same depth.
2. **Subspace Overlap Check:** Report `tr(W_out^T W_pca) / k` (expect `< 0.50` based on `T0b`, confirming the targets genuinely differ).
3. **If the output-aware projection does NOT beat variance PCA-`k` by `>= 30%` in teacher KL at a given depth, STOP and diagnose before spending student training GPU hours.**

### 3.2 Student Arms (Single-Teacher Clean Anchor First, Then Multi-Family Consensus)

Start with **one clean `bf16` base teacher** (`Qwen/Qwen3-8B-Base`, which matches the Pillar 3 student's tokenizer 1-to-1 and already has a clean `bf16` cache and Item 165 First Pass baseline — zero tokenizer mismatch, zero softcap bug, zero 4-bit MLX artifact!) at `S = 5,000` steps (and `S = 20,000` only if `S = 5,000` passes), `5` seeds, `lr = 0.0015` (non-KD) and `lr = 0.00075` (with `qwen8b_logit_kd` top-64 KD):

1. **`ce_only`:** Pure cross-entropy baseline (already run at `S=5k, 20k`; matched seed/stream).
2. **`var_pca_k` (Variance Control):** Teacher's standard top-`k` variance PCA target (`k = 256` per depth for 3-depth Option A; `k = 384` at pre-head layer for Option B), RMS-1 + per-direction whitened.
3. **`out_aware_k` (Primary Treatment):** Identical rank `k`, identical depth(s), identical RMS-1 + per-direction whitening, identical loss weight `λ_shape`, using:
   - **Track 1A (`W_FC`, 3 depths `50/70/85%`, `k=256`):** Fisher-Covariance VJP basis.
   - **Track 1B (`Codec-384`, final pre-head layer, `k=384`):** Item 165 KL-fitted linear codec (`noise = 0.5`).
4. **`out_aware_shuf_within_pos` (Mandatory Placebo Control):** Exact same `out_aware_k` target rows, shuffled strictly within token position across passages (matching the exact marginal distribution, variance spectrum, and positional statistics of the output-aware target while destroying passage-content correspondence).
5. **`kd_plus_var_pca_k` vs. `kd_plus_out_aware_k` (Critical Synergy Check!):**
   - **Why this arm is essential:** A skeptic will immediately ask: *"Isn't an output-aware hidden target just noisy logit distillation in disguise?"*
   - Testing `kd_plus_out_aware_k` against **both** `qwen8b_logit_kd` AND `kd_plus_var_pca_k` directly separates two regimes:
     - If `out_aware_k` beats `var_pca_k` **without** KD, it proves output-aware geometry carries more predictive value per hidden dimension than variance PCA.
     - If `kd_plus_out_aware_k` **also** beats `kd_plus_var_pca_k` (when the student already sees the teacher's top-64 output logits!), it proves output-aware hidden targets carry **intermediate/structural predictive geometry beyond next-token logits alone**; conversely, if the advantage vanishes once logit KD is turned on, that honestly shows the extra gain over variance PCA was the logit-aligned slice already supplied by KD!
6. **Multi-Family Follow-Up (Only if Single-Teacher Passes):** Repeat the winning construction (`1A` or `1B`) across 2–4 clean `bf16` base families (`Llama-3.1-8B`, `Mistral-7B-v0.3`, `Qwen3-8B-Base`, `OLMo-3-7B`) aligned by GPA on canonical exact-boundary tokens, compared against single-teacher `out_aware_k` and multi-family `var_pca_k`.

### 3.3 Proposed Locked Readings (Pre-Stated, Subject to Author Revision Before Pre-Commit)

All readings evaluated on locked `fresh_code_vault_1000` (paired 5-seed `t`-CI `df = 4` AND 10k item-bootstrap 95% CI, requiring sign replication on cross-source `code_eval_399` and zero `WikiText-2` collapse):

- **Non-KD Primary Reading (`"output-aware target beats variance PCA"`):** `out_aware_k - var_pca_k <= -0.02` nats on `fresh_code_vault_1000` with **both** 5-seed `t`-CI and item-bootstrap 95% CI strictly `< 0`, AND `out_aware_k - out_aware_shuf_within_pos <= -0.02` nats (dual CIs `< 0`), replicated in sign on `code_eval_399`.
- **KD Synergy Reading (`"output-aware adds beyond logit KD"`):** `kd_plus_out_aware_k - kd_plus_var_pca_k <= -0.015` nats with dual 95% CIs `< 0` on `fresh_code_vault_1000`, replicated in sign on `code_eval_399`.
- **Null / Equivalent Reading:** If `|out_aware_k - var_pca_k| < 0.02` nats or CIs straddle `0` (while both beat `shuf_within_pos`), record that variance PCA already captures the student-absorbable scaffold at this student width (`16M`) — or that the teacher's output-sensitive directions require higher student capacity to imitate.

### 3.4 Estimated Compute Budget (Zero Launch Until Approved)

- **Target extraction & codec/VJP fit (1 teacher `Qwen3-8B-Base`, `bf16`):** `~15–20 min` on `dreamer` RTX 4090 (`$0.00`) or `~10 min` on HF `l40sx1` (`~$0.30`).
- **Track 1A OR Track 1B non-KD pilot (`3` new arms × `5` seeds at `S = 5,000`):** `~1.8h` total on `dreamer` RTX 4090 (`$0.00`).
- **Adding KD synergy arms (`2` arms × `5` seeds at `S = 5,000`):** `+1.3h` on `dreamer` RTX 4090 (`$0.00`).
- **Total for complete Track 1A + 1B non-KD + KD pilot on `dreamer`:** `~5.5h` (`$0.00`, zero HF spend).

---

## 4. Concrete Extension — Stage 2: The Mouse Project (Strictly Later, After Pillar 3 Pilot)

Only open after Pillar 3 Stage 1 meets `"output-aware target beats variance PCA"` (or `"output-aware adds beyond logit KD"`):

1. **Precision & Softcap Hygiene (Lessons Learned from This Session):**
   - **Never** fit output-aware targets from 4-bit or 8-bit MLX quantized teachers (recall 4-bit/8-bit MLX Gemma 31B erased mid-depth running-value geometry and distorted cross-family agreement). Fit all teacher VJP bases / KL codecs in **`bf16` CUDA** (`TF32` OFF, native BOS, position 0 excluded, exact `final_logit_softcapping = 30.0` for Gemma 4).
   - **Always save** `(W_out, mu, rms, E_k, D_k)` alongside projected coordinates (never coordinates-only), so held-out evaluation and downstream probing can project arbitrary new text into the exact same output-aware frame.
2. **Mouse Multi-Teacher Consensus Construction:**
   - Replace the mouse's variance-PCA-`k` per-teacher compression with **either** (i) per-teacher Fisher-Covariance `W_FC` (`k = 256–384`) at each imprinted stratum aligned by 10-round equal-weight GPA across clean `bf16` base teachers (`Llama-3.1-8B`, `Mistral-7B-v0.3`, `Qwen3-8B-Base`, `OLMo-3-7B`, optionally `OLMo-3-32B` — noting `Gemma 4 31B`'s verified `bf16` outlier geometry), **or** (ii) a **hybrid dual-band target** (Option B KL linear codec `k = 384` at the final pre-head stratum + Option A Fisher-Covariance `W_FC` `k = 256` at mid/late strata `50%, 70%`).
   - Use canonical SentencePiece-safe surface-string piece matching (replacing `"▁"` cleanly, as already verified in the mouse project) for cross-tokenizer token alignment.
3. **Mouse-Specific Ablation (Before Scaling):**
   - Compare matched-rank `k` variance-PCA mouse target vs. output-aware mouse target on identical training steps, seeds, and data stream, alongside the within-position shuffled control and (if the mouse uses live or cached logit KD) the `+ KD` comparison, measuring held-out NLL, code/reasoning benchmarks (`HumanEval`, `MBPP`, `ARN` / multi-step arithmetic), and cross-family geometric alignment (whether the student's final hidden geometry also shifts toward the teachers' output-sensitive subspace rather than only matching variance PCs).

---

## 5. Key Risks, Failure Modes, and Built-In Guardrails

1. **Risk 1 — Student Capacity Bottleneck:** Output-sensitive directions in an `8B–32B` teacher can be higher-frequency / harder for a `16M` (Pillar 3) or `0.6B` (Live-Sync) student to regress than smooth top-variance PCs, causing higher training shape loss and weaker gradient signal.
   - *Guardrail:* Measure held-out student `R^2` / cosine to the target alongside NLL, and include a **50/50 hybrid basis** (`128` variance PCs + `128` Fisher-orthogonal output-sensitive PCs) as an optional secondary arm if pure `W_FC` proves too noisy for a `16M` student.
2. **Risk 2 — Redundancy with Logit KD:** At the final pre-head layer (Option B), an output-fitted KL codec might simply approximate the top-`K` logit distribution already given by `qwen8b_logit_kd`.
   - *Guardrail:* Built directly into Arm 5 (`kd_plus_out_aware_k` vs. `kd_plus_var_pca_k` + `qwen8b_logit_kd`) and by contrasting multi-depth Option A (`d50/70/85`) against pre-head Option B.
3. **Risk 3 — Cross-Family Output-Basis Divergence:** Variance PCs are strongly shared across base families (`0.78–0.87`), whereas Jacobian/output-sensitive directions might be more family-specific (tied to each model's unembedding/tokenizer geometry).
   - *Guardrail:* Before any multi-family output-aware consensus runs, run a **zero-training CPU/GPU cross-family GPA agreement check** on `W_FC` (`256` dims across `Llama, Mistral, Qwen, OLMo`) alongside variance-PCA-256 agreement. Only build a multi-family output-aware consensus if held-out cross-family `W_FC` agreement materially clears shuffled correspondence.
4. **Risk 4 — Softcap & Precision Traps:** Omitting `final_logit_softcapping = 30.0` (Gemma 4) or running TF32/4-bit corrupts output-KL fits.
   - *Guardrail:* Hard-assert `model.config.final_logit_softcapping` handling, `allow_tf32 = False`, `bf16` weights, `fp32` optimizer/metric math, and `|KL_codec_on_unmodified_h| < 1e-6` unit test in `--mode self_test` before any capture.

---

## 6. Decision Gates Required Before Any Code or Run

1. **Completed Inputs:**
   - **`T4` Write-Basis `d50 → d50 (L16)` Rerun (`def9aef5`, COMPLETE on `dreamer` RTX 4090):** Locked verdict **`NOT_MET`** — neither `write_pca512`, raw `write_jac256`, nor Option A `write_fc256` beats `write_pca256` at any dose (`α = 0.5..16.0`). Option A `W_FC` cuts raw Jacobian projection KL `3.4×` (`0.1586 → 0.0470` nats) and restores steering from `0.096 → 0.159` at `α = 4.0`, yet still trails `write_pca256` (`0.0408` nats KL, `+0.177` shift), failing Section 3.1's `>= 30%` KL gate at mid-depth `L16`. This elevates **Track 1B (Option B, Item 165 KL linear codec at pre-head / late depth where variance PCA leaves `+1.43` nats of headroom)** ahead of mid-depth Option A.
   - **Live Shape Sync (`ad2bac5`, COMPLETE, 9 arms × 3 seeds):** `"transplanted"` **`MET`** in all three frames (`+0.16–0.20` wCKA over `a`, `+0.37–0.46` over shuffled), while `"it helped"` **`NOT_MET`** (every synced arm `+0.026..+0.039` worse on code NLL and `-5.9..-18.7 pts` on HumanEval than plain LM `a`, though `b'` / `b''` forget less WikiText-2 by `-0.039 / -0.030` nats). Confirms that variance-PCA live sync implants geometry and slows general forgetting without adding target skill — directly motivating the output-aware target hypothesis (and the upcoming `"Transplanted but unread?"` and `LAMBDA_SHAPE = 0.1` checks).
2. **Author approval needed before pre-committing any runner:** Select whether to run **Track 1A (`W_FC`, 3-depth)**, **Track 1B (`Codec-384`, pre-head)**, or **both** on `dreamer` RTX 4090 (`$0.00`), and confirm or adjust the `-0.02` / `-0.015` nat reading thresholds.
