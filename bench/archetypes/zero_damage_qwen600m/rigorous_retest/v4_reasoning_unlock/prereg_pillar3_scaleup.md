# Pre-Registration Protocol: Pillar 3 From-Scratch Scale-Up (`FreshTinyLM 30.53M`, `1k → 20k` Steps)

> **Status:** **PRE-REGISTERED & AMENDED (6 REFEREE AMENDMENTS INTEGRATED BEFORE ANY SPLIT LOCK OR MODEL RUN).**
> No scale-up model training, teacher extraction, or `fresh_code_vault_1000` scoring has been executed yet. All design choices, exhaustive decision tiers, secondary thresholds, within-position placebo, equalized tuning rules, locked vault scoring script, compute accounting rules, scope line, and deviation log are fixed below.
>
> **Scope of Prior Result Being Tested:** At `30.53M` parameters and `1,000` steps on `1,997` functions (`code_eval 399` secondary/dev-tuned set), `p3_scratch_31b_gpa_delta_decay` (`GPA / delta / w=1.20 / decay`) beat both `CE-only` (`-0.2019` nats, `df=4` CI `[-0.2435, -0.1603]`) and its exact matched shuffled control (`-0.1993` nats, CI `[-0.3090, -0.0897]`, `5/5` seeds, `referee_f5_f6_falsification_report.json`) — passing every control tested so far at 30M parameters and 1,000 steps.

---

## 1. Primary & Secondary Evaluation Metrics & Decontamination (Amendments 1, 5, 6)

1. **Primary Metric (Locked Before Any Run):**
   - **Token-weighted held-out Python code NLL** on a **brand-new, never-scored split: `fresh_code_vault_1000`** (`1,000` AST-verified algorithmic Python functions drawn from `KodCode/KodCode-V1`, `487,432` raw rows — distinct upstream source from `Exp 258`'s `iamtarun/python_code_instructions_18k_alpaca`).
   - **Zero-leakage guarantee:** Every function across `scaleup_train_48000`, `fresh_code_val_500`, and `fresh_code_vault_1000` is strictly AST-parsed (`ast.parse`), deduplicated, and decontaminated (zero shared `task_id`, zero shared non-generic `def` names, zero shared 6-grams of prompt or code tokens) against:
     - `HumanEval` (`164` tasks)
     - All `MBPP Sanitized` (`427` tasks)
     - All `Exp 258` `code_train` (`2,000` fns) and `code_eval` (`400` fns)
     - **All `500` Pillar 2 RL tasks (`rl_train_tasks_500.jsonl`)** *(Amendment 5)*
     - Pairwise disjointness across `scaleup_train_48000`, `fresh_code_val_500`, and `fresh_code_vault_1000` (zero shared non-generic `def` names and zero shared 6-grams).
   - **Hash & Scorer Freeze Before First Contact *(Amendment 5)*:**
     - Exact SHA-256 hashes of `fresh_code_vault_1000.jsonl`, `fresh_code_val_500.jsonl`, and `scaleup_train_48000.jsonl` are committed in `v4_reasoning_unlock/scaleup_split_hashes.json` **together with the frozen vault scoring script** `scripts/score_scaleup_vault.py` **before** any model ever scores `fresh_code_vault_1000`.
     - Any modification to splits, scoring code, hyperparameters, or protocol after the first evaluation on `fresh_code_vault_1000` MUST be recorded in **Section 8 (`Deviations`)** below.
   - **Single Uniform Statistical Bar Throughout *(Amendment 1)*:**
     - **5 paired seeds (`101, 102, 103, 104, 105`)** sharing identical initialization, batch order, and step budget across all arms.
     - A difference is counted as **statistically supported** if and only if **BOTH**:
       1. The **5-seed paired 95% `t`-CI (`df = 4`, `ddof = 1`)** excludes `0`, **AND**
       2. The **10,000-resample paired item-bootstrap 95% CI** over the `1,000` functions in `fresh_code_vault_1000` (resampling functions with replacement and computing token-weighted NLL difference averaged across the 5 paired seeds) excludes `0`.
     - *(No separate `p < 0.01` vs. 95% CI inconsistency: this dual-95%-CI bar is the single statistical bar used in every tier and secondary test below.)*
2. **Validation Split (Tuning & Best-Checkpoint Selection Only — Never Primary):**
   - **`fresh_code_val_500`** (`500` disjoint functions from `KodCode/KodCode-V1`).
3. **Secondary Metrics (Reported Alongside Primary, Never Substituted):**
   - `code_eval` (`399` functions from `Exp 258`, `iamtarun` — **the only cross-source check**).
   - `WikiText-2 Raw Test` (`62` articles, exact canonical `eval_rigorous.py` 512-token article chunking).
   - Blind cross-family OOF `r²_frob` against unseen `Phi-4-mini` and `OLMo 3 7B` on `code_eval (399)`.
4. **Mandatory Scope Line (Included Verbatim in Every Report Table/Summary — *Amendment 6*):**
   > **Scope:** `30.53M` parameters only; train (`scaleup_train_48000`) and primary test (`fresh_code_vault_1000`) are drawn from the same upstream source (`KodCode/KodCode-V1`); `code_eval` (`399` functions from `iamtarun`) is the only cross-source check.

---

## 2. Learning Curve, Exhaustive Outcome Tiers & Pre-Stated Secondary Thresholds at `20k` Steps (Amendments 1, 2, 3)

Every arm runs across **five dedicated step budgets**:
$$S \in \{1{,}000,\; 2{,}000,\; 5{,}000,\; 10{,}000,\; 20{,}000\}$$
Each budget $S$ uses its own dedicated cosine LR schedule (40-step linear warmup, cosine decay to $0.1 \times \text{lr}$ at step $S$) and dedicated scaffold annealing ($1.0 \to 0.2$ over $S$ steps).

Let all deltas be **True Consensus minus comparator** on `fresh_code_vault_1000` at $S = 20{,}000$ (negative = `true_consensus_3fam` has lower/better NLL), using **`matched_shuf_within_position` as the primary placebo** (*Amendment 3*):
- $\Delta_{\text{CE}}(20\text{k}) = \text{NLL}(\text{true\_consensus\_3fam}) - \text{NLL}(\text{ce\_only})$
- $\Delta_{\text{pos\_shuf}}(20\text{k}) = \text{NLL}(\text{true\_consensus\_3fam}) - \text{NLL}(\text{matched\_shuf\_within\_position})$
- $\Delta_{\text{CM}}(20\text{k}) = \text{NLL}(\text{true\_consensus\_3fam}) - \text{NLL}(\text{ce\_cm\_train})$
- $\Delta_{\text{Llama}}(20\text{k}) = \text{NLL}(\text{true\_consensus\_3fam}) - \text{NLL}(\text{llama\_only\_teacher})$
- $\Delta_{\text{KD}}(20\text{k}) = \text{NLL}(\text{true\_consensus\_3fam}) - \text{NLL}(\text{qwen8b\_logit\_kd})$

### 2.1 Primary Outcome Tiers at `20k` Steps — Mutually Exclusive & Exhaustive *(Amendment 1)*
**Assignment rule:** Assign the **highest tier whose conditions are ALL met**; otherwise fall through to the next tier down (Tier 3 catches every remaining outcome, guaranteeing 100% exhaustive, gap-free classification).

| Priority | Tier | Exact Conditions (ALL Must Hold; Dual 95% CI = Both Seed 95% CI & 1k-Fn Bootstrap 95% CI Exclude `0`) | Classification Published |
|---|---|---|---|
| **Tier 1** | **Practically Useful Persistent Scaffold Gain** | $\Delta_{\text{CE}}(20\text{k}) \le -0.05$ **AND** $\Delta_{\text{pos\_shuf}}(20\text{k}) \le -0.05$ **AND** $\Delta_{\text{CM}}(20\text{k}) \le -0.03$, with **dual 95% CIs excluding `0`** on all three contrasts. | Persistent pretraining advantage beyond early-step regularization and compute-matched `CE`. |
| **Tier 2** | **Small Residual Benefit** *(else if Tier 1 fails)* | $\Delta_{\text{CE}}(20\text{k}) \le -0.02$ **AND** $\Delta_{\text{pos\_shuf}}(20\text{k}) \le -0.02$ **AND** $\Delta_{\text{CM}}(20\text{k}) < 0$, with **dual 95% CIs excluding `0`** on all three contrasts. | Real but modest residual gain at `20k` steps (e.g., if `Δ_CE = -0.06` but `Δ_CM = -0.01`, falls cleanly into Tier 2 if `Δ_CM` CIs exclude `0`, or Tier 3 if not). |
| **Tier 3** | **Transient Early-Training Regularizer Only / Falsified at Scale** *(catch-all else)* | Any outcome not meeting Tier 1 or Tier 2 (including $\Delta_{\text{CE}} > -0.02$, failing to beat `matched_shuf_within_position`, or failing to beat `ce_cm_train` with dual 95% CIs excluding `0`). | Classify the `1k`-step `-0.20` nat gain as an early-training / low-data effect that does not survive to `20k` steps at matched compute. |

### 2.2 Pre-Stated Secondary Tests at `20k` Steps *(Amendment 2)*
1. **Multi-Family Consensus vs. Single Teacher (`true_consensus_3fam` vs. `llama_only_teacher`):**
   - Report **"consensus adds over one teacher"** **ONLY IF** $\Delta_{\text{Llama}}(20\text{k}) \le -0.02$ nats with **both** 95% seed CI and 95% item-bootstrap CI excluding `0`.
   - **Otherwise** (including `-0.02 < Δ_Llama < 0`, non-significant CIs, or `Llama-only` ahead): explicitly report **"a single teacher suffices"** (and if `Δ_Llama >= +0.02` with both CIs excluding `0`, report **"single teacher `Llama-only` beats 3-family consensus"**).
2. **Cross-Tokenizer Hidden-State Scaffold vs. Same-Tokenizer Logit Distillation (`true_consensus_3fam` vs. `qwen8b_logit_kd`):**
   - Report **"`true_consensus_3fam` beats `qwen8b_logit_kd`"** ONLY IF $\Delta_{\text{KD}}(20\text{k}) \le -0.02$ nats with dual 95% CIs excluding `0`.
   - Report **"`qwen8b_logit_kd` beats `true_consensus_3fam`"** ONLY IF $\Delta_{\text{KD}}(20\text{k}) \ge +0.02$ nats with dual 95% CIs excluding `0`.
   - **Otherwise** report **"indistinguishable at the `0.02`-nat threshold"** (noting exact point estimate, both CIs, and that logit KD requires a matched tokenizer whereas `Δh` alignment does not).
3. **Experiment B Addition — Does Alignment Add on Top of Logit Distillation? (`kd_plus_consensus` vs. `qwen8b_logit_kd` & `kd_plus_within_pos_shuffled`):**
   - Let $\Delta_{\text{KD+C vs KD}}(20\text{k}) = \text{NLL}(\text{kd\_plus\_consensus}) - \text{NLL}(\text{qwen8b\_logit\_kd})$ and $\Delta_{\text{KD+C vs KD+S}}(20\text{k}) = \text{NLL}(\text{kd\_plus\_consensus}) - \text{NLL}(\text{kd\_plus\_within\_pos\_shuffled})$.
   - Report **"alignment adds on top of logit distillation"** **ONLY IF** $\Delta_{\text{KD+C vs KD}}(20\text{k}) \le -0.02$ nats **AND** $\Delta_{\text{KD+C vs KD+S}}(20\text{k}) \le -0.02$ nats, with **dual 95% CIs excluding `0`** on both contrasts.
   - **Otherwise** report **"alignment does not add beyond logit distillation (at the `0.02`-nat threshold)"** (recording exact deltas and CIs in whichever direction they fall).

---

## 3. Data Scaling & Best-Checkpoint Reporting

1. **Scaled Training Corpus (`scaleup_train_48000` = `48,000` unique Python functions):**
   - At `bs = 12`: `1k` = `0.25` epochs, `2k` = `0.50` epochs, `5k` = `1.25` epochs, `10k` = `2.50` epochs, `20k` = `5.00` epochs.
2. **Best Held-Out Validation Checkpoint Reporting:**
   - Every run evaluates `fresh_code_val_500` every `500` steps (`1k–5k`) / `1,000` steps (`10k–20k`) and retains the best-val state dict in memory.
   - Both the **final checkpoint at step $S$** and the **best `fresh_code_val_500` checkpoint** are scored on `fresh_code_vault_1000` and `code_eval (399)` using the frozen `scripts/score_scaleup_vault.py`, and both tables are reported in full. (Tier assignment uses the better of final vs. best-val **per arm** as evaluated by `fresh_code_val_500`, and we also report the fixed-step final-checkpoint table alongside it.)

---

## 4. Experimental Arms at Every Step Count (Amendments 3 & 4)

Student architecture (`FreshTinyLM 30.53M`: 6 layers, `d=384`, 6 heads, `d_ff=1024`, factorized Qwen3 embedding `151,669 -> 128 -> 384`, `max_len=1024`, `AdamW wd=0.05, betas=(0.9, 0.95)`, `bs=12`, exact Qwen3 tokenizer) is identical across all arms and seeds (`101..105`). All scaffold MLPs are discarded before evaluation.

| # | Arm ID | Description | Placebo / Teacher Role |
|---|---|---|---|
| **1** | `ce_only` | Standard from-scratch next-token pretraining | Baseline (`lr` tuned on `val_500`) |
| **2** | `true_consensus_3fam` | 3-family cross-tokenizer `GPA Δh` scaffold (`L1/L3/L4` ↔ `30/50/70%`, `w0=1.20` linear decay to `0.2*w0`) | `Gemma 4 31B + Llama 3.1 8B + Mistral 7B` (4-bit MLX, exact 256D PCA → 10-iter `GPA`) |
| **3** | **`matched_shuf_within_position`** *(Primary Placebo — Amendment 3)* | **Within-position shuffled consensus:** permutes targets **across functions at the exact same checkpoint index `pos ∈ {0..7}`** per `(seed, depth)` | Preserves exact within-function position distribution (header, `def`, body, `return`) while breaking function-content match. **Used for all Tier 1–3 decisions.** |
| **4** | `matched_shuf_global` *(Secondary Placebo)* | Global row-permuted consensus per `(seed, depth)` | Continuity check against original `1k`-step matched placebo |
| **5** | `llama_only_teacher` | Single-teacher hidden-state `Δh` ablation (`L1/L3/L4`, exact same 256D MLP & `w0=1.20` decay) | `Meta-Llama-3.1-8B-Instruct` alone (exact 256D PCA, zero consensus) |
| **6** | `qwen8b_logit_kd` | Standard same-tokenizer logit distillation | **`Qwen/Qwen3-8B`** (verified byte-identical `tokenizer.json` ETag `6aec3963…`, `151,669` vocab, exact 8B scale match to `Llama 3.1`). Precomputed Top-64 probabilities + exact residual-tail mass (`65`-bin exact forward KL). |
| **7** | **`kd_plus_consensus`** *(Experiment B addition)* | Combined logit KD + 3-family `GPA Δh` scaffold | `Qwen/Qwen3-8B` Top-64 KL (`alpha, T` frozen from `val_500`) **plus** `GPA_3F Δh` scaffold (`w0=1.20` linear decay to `0.2*w0`, same MLP discarded before eval). |
| **8** | **`kd_plus_within_pos_shuffled`** *(Experiment B placebo)* | Combined logit KD + within-position shuffled scaffold | Identical `Qwen3-8B` KD **plus** exact within-position shuffled `GPA_3F Δh` placebo (exact same loss weight & architecture, broken content match). |
| **9** | `ce_compute_matched` | Compute-matched `CE-only` | `ce_cm_train` (training wall-clock matched at every $S \in \{1\text{k}..20\text{k}\}$ using `ce_only`'s tuned LR) + `ce_cm_total` (unamortized end-to-end total compute at `20k`, 5 seeds). |

### Equalized Hyperparameter Tuning Protocol (`fresh_code_val_500`, `1k` Steps, Seed `101` ONLY — *Amendment 4*)
Before touching `fresh_code_vault_1000` or launching the 5-seed `1k–20k` grid, every arm receives identical tuning on `fresh_code_val_500` at `1,000` steps, seed `101`:
- **Learning rate grid for EVERY arm (`Arms 1–8`):** `lr ∈ {0.75e-3, 1.5e-3, 3.0e-3}`.
- **Additional KD grid for `qwen8b_logit_kd`:** `alpha ∈ {0.25, 0.50}` × `T ∈ {1.0, 2.0}` × `lr ∈ {0.75e-3, 1.5e-3, 3.0e-3}` (`12` runs on `val_500`).
- `kd_plus_consensus` and `kd_plus_within_pos_shuffled` use `qwen8b_logit_kd`'s winning `(alpha, T)` and sweep `lr ∈ {0.75e-3, 1.5e-3, 3.0e-3}` on `val_500` (with `kd_plus_within_pos_shuffled` taking the better of `kd_plus_consensus`'s LR or its own best LR on `val_500`).
- `matched_shuf_within_position` and `matched_shuf_global` use the winning `lr` selected for `true_consensus_3fam` (exact hyperparameter match) AND are also checked across the 3 LRs on `val_500` (if a different LR beats `true_consensus_3fam`'s LR on `val_500` for the placebo, we log it and use the stronger placebo!).
- All tuning results and frozen per-arm hyperparameters are committed to `v4_reasoning_unlock/scaleup_val500_tuning.json` **before** running the 5-seed `1k–20k` grid or ever calling `score_scaleup_vault.py` on `fresh_code_vault_1000`.

---

## 5. Compute Accounting & Compute-Matched `CE-only` Protocol

1. **One-Time Teacher Extraction Cost:** Exact wall-clock seconds, hardware (`Apple M5 Max` for 4-bit MLX teachers + Gram-PCA/GPA; `RTX 4090` for `Qwen3-8B` Top-64 logits), peak memory, disk size, and estimated FLOPs ($2 N_{\text{params}} N_{\text{tokens}}$) logged separately for `Llama-only`, `3-Family Consensus`, and `Qwen3-8B Logit KD`.
2. **Per-Step Training Overhead (`ms/step`):** Exact median `ms/step` and total GPU seconds on a single solo RTX 4090 for every arm at every $S$, plus overhead ratio $r = \text{ms/step}(\text{true\_consensus\_3fam}) / \text{ms/step}(\text{ce\_only})$.
3. **Two Compute-Matched `CE-only` Arms:**
   - **`ce_cm_train` (Per-run training wall-clock matched at every $S$):** $S_{\text{cm}} = \text{round}(S \cdot r)$ steps with dedicated cosine LR schedule over $S_{\text{cm}}$ steps (used in Tier 1–3 decisions).
   - **`ce_cm_total` (Unamortized end-to-end total compute at `20k`, 5 paired seeds):** Adds the one-time 3-teacher extraction cost (converted to RTX-4090-equivalent seconds via the larger of direct wall-clock or BF16-TFLOPs parity) to `CE-only`'s training budget at `20k`, reporting both final and best-`fresh_code_val_500` checkpoints.

---

## 6. Frozen Execution Order

1. [ ] Build `scaleup_train_48000.jsonl`, `fresh_code_val_500.jsonl`, `fresh_code_vault_1000.jsonl` from `KodCode/KodCode-V1` (excluding `HumanEval`, `MBPP`, `Exp 258`, and all `500` Pillar 2 RL tasks); commit `v4_reasoning_unlock/scaleup_split_hashes.json` + frozen `scripts/score_scaleup_vault.py` **before any model runs**.
2. [ ] Extract 3 MLX teachers on Apple Silicon (`extract_scaleup_teachers_mlx.py`) + fit `GPA_3F` & `Llama-only`; extract `Qwen/Qwen3-8B` Top-64 + residual logits on RTX 4090 (recording exact wall-clock extraction times).
3. [ ] Run equalized `fresh_code_val_500` tuning (`1k` steps, seed `101` only) across all arms; freeze and commit `v4_reasoning_unlock/scaleup_val500_tuning.json` before touching `fresh_code_vault_1000`.
4. [ ] Run all 7 arms × 5 paired seeds (`101..105`) × 5 step budgets (`1k, 2k, 5k, 10k, 20k`) + `ce_cm_total` (5 seeds) solo on RTX 4090; score via frozen `scripts/score_scaleup_vault.py`.
5. [ ] Commit all scripts, per-seed JSONs, per-item `fresh_code_vault_1000` NLL vectors, compute table, and final verdict table (with mandatory Scope line and exact Tier 1–3 + Secondary outcomes).

---

## 7. Report Template Header (Mandatory Scope Line — *Amendment 6*)

> **Scope:** `30.53M` parameters only; train (`scaleup_train_48000`) and primary test (`fresh_code_vault_1000`) are drawn from the same upstream source (`KodCode/KodCode-V1`); `code_eval` (`399` functions from `iamtarun`) is the only cross-source check.

---

## 8. Deviations *(Amendment 5 — Frozen After First `fresh_code_vault_1000` Score)*

- **Deviation 1 (`2026-12-01 07:20 PT`, Author-Approved, Logged Prior to Any Tuning, Model Training, or `fresh_code_vault_1000` Scoring):**
  - **Change:** Per the base-teacher rule (`2026-11-30 23:07 PT` & `2026-12-01 07:20 PT`), the three hidden-state consensus teachers (Arms 2, 3, 4, 7, 8) and the single-teacher ablation (Arm 5) use the **base checkpoints** (`google/gemma-4-31B`, `meta-llama/Llama-3.1-8B`, `mistralai/Mistral-7B-v0.3`) instead of instruct/chat checkpoints, extracted as 4-bit MLX at pinned revisions (`mlx-community/gemma-4-31b-4bit@e236b3eb2f9567ded5875cfa89f1666afa1acbf1`, `mlx-community/Meta-Llama-3.1-8B-4bit@c95a5b8ed0cf27f85f2a25021eeedc5d2266ec8a`, `mlx-community/Mistral-7B-v0.3-4bit@5e8b40756eaa1cb5131715937c77107b4421c3a5`; all three verified `has_chat_template=False`) into a fresh base-only pack `targets_scaleup_48k_base_gpa_and_llama.npz`.
  - **MLX Source-Card Provenance (including Llama Source per 2026-12-01 07:35 PT Item 3):**
    - `mlx-community/Meta-Llama-3.1-8B-4bit` (`README.md`, Line 195): *"The Model [mlx-community/Meta-Llama-3.1-8B-4bit](https://huggingface.co/mlx-community/Meta-Llama-3.1-8B-4bit) was converted to MLX format from [meta-llama/Meta-Llama-3.1-8B](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B) using mlx-lm version **0.16.0**."* *(Meta's original HF repo ID `meta-llama/Meta-Llama-3.1-8B` aliases/redirects to `meta-llama/Llama-3.1-8B`.)*
    - `mlx-community/Mistral-7B-v0.3-4bit` (`README.md`, Line 9): converted from `mistralai/Mistral-7B-v0.3` using `mlx-lm 0.13.1`.
    - `mlx-community/gemma-4-31b-4bit` (`README.md`, Line 12 & YAML `base_model`): converted from `google/gemma-4-31b` using `mlx-vlm 0.4.3`.
  - **Split & Scorer Integrity Check:** Step 1 (`v4_reasoning_unlock/scaleup_split_hashes.json` `32f4d6bd...` and frozen `scripts/score_scaleup_vault.py` `cade9f7e...`) was locked in commit `3fd2cb3` (`2026-11-28`) with zero `fresh_code_val_500` tuning, zero student training, and zero `fresh_code_vault_1000` scoring ever executed. All three splits (`scaleup_train_48000` `bd9c8dd0...`, `fresh_code_val_500` `a91db4b9...`, `fresh_code_vault_1000` `71be6abe...`) and `scripts/score_scaleup_vault.py` remain **byte-for-byte unchanged**.
  - **Unchanged Scope:** Runs on `dreamer` (RTX 4090) after Item `160`.

- **Deviation 2 (`2026-12-01 07:35 PT`, Author-Approved, Logged Prior to Any Logit Extraction, Tuning, Model Training, or `fresh_code_vault_1000` Scoring):**
  - **Change (Logit-Distillation Teacher):** The logit-distillation teacher for arms `qwen8b_logit_kd` (Arm 6), `kd_plus_consensus` (Arm 7), and `kd_plus_within_pos_shuffled` (Arm 8) is **`Qwen/Qwen3-8B-Base`** (pinned HF rev `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`), **NOT** `Qwen/Qwen3-8B` (which is the chat/post-trained model; its card lists `base_model:finetune:Qwen/Qwen3-8B-Base`; missed in the 07:20 PT block). Verified exact tokenizer identity against student `Qwen/Qwen3-0.6B` (`len=151,669`, `get_vocab() == True`, `pad_id=151643`); `extract_qwen8b_top64_logits_cuda.py` retains the hard tokenizer identity assertion.
  - **Exact Allow-List Enforcement (Replacing Name-Pattern Checks):** Across `extract_scaleup_teachers_mlx.py`, `extract_qwen8b_top64_logits_cuda.py`, and `run_scaleup_pillar3_cuda.py`, the `"instruct"`/`"-it"` name-pattern heuristic is replaced with an **exact repo-ID allow-list** (with pinned revisions required for the three `mlx-community` conversions):
    - `google/gemma-4-31B`, `meta-llama/Llama-3.1-8B`, `mistralai/Mistral-7B-v0.3`, `Qwen/Qwen3-8B-Base`,
    - `mlx-community/gemma-4-31b-4bit` (`e236b3eb2f9567ded5875cfa89f1666afa1acbf1`),
    - `mlx-community/Meta-Llama-3.1-8B-4bit` (`c95a5b8ed0cf27f85f2a25021eeedc5d2266ec8a`),
    - `mlx-community/Mistral-7B-v0.3-4bit` (`5e8b40756eaa1cb5131715937c77107b4421c3a5`).
    Any other teacher repo ID or mismatched revision is refused.
  - **Unchanged Scope:** Nothing else in `prereg_pillar3_scaleup.md` changes (same `FreshTinyLM 30.53M` student, same 9 arms, same equalized `fresh_code_val_500` tuning protocol, same `1k/2k/5k/10k/20k` 5-seed grid + `ce_cm_train` + `ce_cm_total`, same frozen `scripts/score_scaleup_vault.py`, same Tier 1–3 and secondary thresholds, and same mandatory Scope line).
  - **Audit Addendum (`2026-12-01 08:35 PT`, commit `52eff57`):** `scripts/extract_scaleup_teachers_mlx.py` was updated from `0f44eff3...` to `016e5f83...` solely to add `_verify_observed_hf_cache_snapshot` (reading, asserting, and recording the actual observed local Hugging Face cache snapshot commit hashes during packing); the extraction arithmetic is completely unchanged.
  - **Record Clarification (`2026-12-01 10:01 PT`, per Author's Direction Section C):** The `08:35 PT` log line stating `mlx-community/gemma-4-31b-4bit` (`e236b3eb2f9567ded5875cfa89f1666afa1acbf1`) was `"verified on disk"` was written while its weight shards were still downloading — that check verified the local HF cache snapshot folder name and `refs/main` pointer only; the full pack-time snapshot check (`_verify_observed_hf_cache_snapshot`) executes after extraction finishes.
  - **Shared Mac GPU Wall-Clock Disclosure (`2026-12-01 10:15 PT`, Section C.1):** The local Apple M5 Max GPU running Step 2a base-teacher extraction (`extract_scaleup_teachers_mlx.py`) is shared with a second project (**JPL Reconstruction**, MLX training in another folder). Accordingly, Step 2a wall-clock durations (`llama31_8b_base 54.7m`, `mistral7b_base 64.6m`, `gemma4_31b_base` in progress) reflect shared-GPU execution rather than isolated single-job throughput; this note will accompany the final Step 2a wall-clock figures.

- **Deviation 3 (`2026-12-03 15:48 PT`, Author-Approved Execution-Order Deviation — Zero Registered Reading, Split, Hyperparameter, or Scoring Changes):**
  - **Context:** After `189/225` `run_grid` runs completed (`S = 1k, 2k, 5k, 10k` 100% done; `S = 20k` `ce_only` `5/5` + `true_consensus_3fam` `4/5` done; `~26h` left in `run_grid` + `~46.5h` in chained `run_ce_cm_total`), the author approved pausing `task-26216` cleanly between seeds (zero lost completed runs; every finished `(arm, S, seed)` JSON is preserved atomically and resumed cleanly) to reorder the remaining `dreamer` RTX 4090 work without altering any registered Pillar 3 arm, hyperparameter, split, scorer, or Tier 1–3 / secondary verdict rule:
    1. **Inference window first:** Run the Table 5 paired TF32-on + TF32-off check (`run_exploratory_table5_stageb_tf32_off_check_cuda.py`, `c50d6412`), then Item 167 R1c `--mode band_e4b_only` (`run_exploratory_item167_r1c_prevalue_probe_cka_logitlens_cuda.py`, `3d935ace`, with the `13:18 PT` `recent3` control and `14:00 PT` corrected prediction logged), and report both.
    2. **Resume `run_grid` for NON-KD arms at `S = 20,000` ONLY:** Complete `true_consensus_3fam` (remaining seed `105`), `ce_only` (already `5/5`), `matched_shuf_within_position`, `matched_shuf_global`, `llama_only_teacher`, and `ce_cm_train`. Report the registered **Tier 1 / Tier 2 / Tier 3 verdict** and **`true_consensus_3fam` vs. `llama_only_teacher`** immediately upon completion.
    3. **Pre-committed exploratory LR-matched KD control (`lr = 0.00075`, `S = 5,000`, `5` seeds `101..105`, training approved):** Because `val_500` tuning selected `lr = 0.00075` for `kd_plus_consensus` vs. `lr = 0.0015` for `qwen8b_logit_kd` and `kd_plus_within_pos_shuffled`, run exploratory `qwen8b_logit_kd` and `kd_plus_within_pos_shuffled` at **`lr = 0.00075`**, `S = 5,000`, `5` seeds (`alpha = 0.5, T = 1.0`, same evals). **Locked reading (referee's; author can strike):** **`"the kd_plus_consensus gain is not an LR artifact"`** ONLY IF `kd_plus_consensus` (`5k`, `lr = 0.00075`) beats **BOTH** LR-matched arms by **`<= -0.05` nats** at `5k` with the **5-seed 95% `t`-CI strictly below `0`**. Pre-committed runner strictly BEFORE execution: `scripts/run_exploratory_pillar3_lr00075_kd_control_cuda.py` (`SHA-256: dab0074e99ebab60a0bb417b2cd98b353aaba6f606f3111a654ccb2ed0712b92`, staged byte-for-byte on `dreamer`; `--self-test` PASS on `dreamer` CPU: `pass_branch=True`, `small_margin_branch=False`, `noisy_ci_branch=False`; zero edits to frozen `run_scaleup_pillar3_cuda.py` or `score_scaleup_vault.py`, writes strictly to `exploratory_lr00075_*.json`).
    4. **Remaining KD & compute-matched tail:** Run `kd_plus_llama` (`b0d5daaa`), then the remaining KD arms at `S = 20,000` (`qwen8b_logit_kd`, `kd_plus_consensus`, `kd_plus_within_pos_shuffled`), then `run_ce_cm_total` last — **skipping `run_ce_cm_total` (`~46.5h`) if Step 2 yields Tier 3**.
  - **Point 5 Target-Whitening Check (Optional Exploratory Pair NOT Triggered):** Verified directly from `scripts/run_scaleup_pillar3_cuda.py` (line `347`) and `targets_scaleup_48k_base_gpa_and_llama.npz` on `dreamer` CPU: **all scaffold targets are ALREADY standardized per direction to unit training variance** (`arr = (arr - arr.mean(0, keepdims=True)) / (arr.std(0, keepdims=True) + 1e-6)`). Raw `std` ratios before line `347` were `15.1–21.5×` (`gpa3`) and `13.5–19.8×` (`llama`); after line `347`, every coordinate has exact unit train variance (`llama_30/50/70_tr` correlation matrix is already nearly identity: `rms_offdiag = 0.0016–0.0017`, `max_offdiag = 0.011–0.013`, `eig = [0.84, 1.04]`; `gpa3_30/50/70_tr` has unit diagonal with modest cross-column correlation from 3-teacher averaging: `rms_offdiag = 0.030–0.033`, `max_offdiag = 0.24–0.36`, `eig = [0.19, 5.00]`). Zero new extraction, zero Mac jobs, zero `paper/` edits.
  - **Step 2 Registered Non-KD `S = 20,000` Results (`2026-12-04 01:58 PT`, all `30/30` runs complete, `best_val_ckpt == final_ckpt` on every run; report `prereg_pillar3_scaleup_step2_nonkd_20k_verdict.json`, `SHA-256: b67949f91095bd518e80019e8679c7de65d96af71b884d970efc98adecf78a56`; scored via frozen `score_scaleup_vault.py`, zero `paper/` edits):**
    - **Primary Tier Verdict (`classify_20k_verdict`):** **`Tier 1: Practically Useful Persistent Scaffold Gain`** (all 3 registered gates passed with dual 95% CIs strictly `< 0` on `fresh_code_vault_1000`, AND all 3 replicate with dual 95% CIs `< 0` on cross-source `code_eval_399`, with zero WikiText-2 damage):
      - `true_consensus_3fam` (`1.97274 ± 0.0370`) vs. `ce_only` (`2.06443 ± 0.0249`): **`-0.09169`**, 5-seed `t`-CI `[-0.11617, -0.06721]`, 10k boot CI `[-0.09415, -0.08919]` (`dual_neg = True`; `code_eval_399`: `-0.07667`, `t`-CI `[-0.11550, -0.03783]`).
      - `true_consensus_3fam` vs. `matched_shuf_within_position` (`2.03537 ± 0.0409`): **`-0.06263`**, 5-seed `t`-CI `[-0.09663, -0.02864]`, 10k boot CI `[-0.06477, -0.06047]` (`dual_neg = True`; `code_eval_399`: `-0.05358`, `t`-CI `[-0.08715, -0.02001]`).
      - `true_consensus_3fam` vs. `ce_cm_train` (`20,982` steps, `2.03785 ± 0.0325`): **`-0.06511`**, 5-seed `t`-CI `[-0.10415, -0.02607]`, 10k boot CI `[-0.06847, -0.06159]` (`dual_neg = True`; `code_eval_399`: `-0.05311`, `t`-CI `[-0.10301, -0.00321]`).
      - `matched_shuf_global` (`2.15056 ± 0.0613`): `+0.08613` worse than `ce_only` (`true_consensus - global = -0.17782`, `t`-CI `[-0.22453, -0.13111]`). WikiText-2: `true_consensus_3fam = 8.4618` vs `ce_only = 8.5074` (`-0.0456` better).
    - **Secondary Consensus vs. Single-Teacher Verdict (`classify_20k_verdict`):** **`a single teacher suffices`** — `true_consensus_3fam` (`1.97274`) vs. `llama_only_teacher` (`1.98114 ± 0.0288`): **`-0.00840`**, 5-seed `t`-CI `[-0.05136, +0.03456]` (crosses `0`; `code_eval_399`: `-0.00881`, `t`-CI `[-0.06093, +0.04331]`). `llama_only_teacher` itself beats `ce_only` (`-0.08329`, `t`-CI `[-0.11879, -0.04779]`) and `matched_shuf_within_position` (`-0.05423`, `t`-CI `[-0.10665, -0.00182]`), and trails `ce_cm_train` on the 5-seed `t`-CI edge (`-0.05671`, `t`-CI `[-0.11754, +0.00412]`).
    - **Mandatory Scope Line:** 30.53M parameters only; train (`scaleup_train_48000`) and primary test (`fresh_code_vault_1000`) are drawn from the same upstream source (`KodCode/KodCode-V1`); `code_eval_399` (399 functions from `iamtarun`) is the only cross-source check.
    - **Next Step Active:** Because Step 2 yielded Tier 1 (not Tier 3), `ce_cm_total` remains queued last per Deviation 3; Step 3 (`run_exploratory_pillar3_lr00075_kd_control_cuda.py`, `dab0074e`, `lr = 0.00075`, `S = 5,000`, `5` seeds) launched cleanly on `dreamer` RTX 4090 (`~2.9h`). Zero `paper/` edits.
  - **Step 3 Exploratory LR-Matched KD Control Results (`2026-12-04 04:52 PT`, `S = 5,000`, `lr = 0.00075`, `alpha = 0.5, T = 1.0`, `5` seeds `101..105`; script `dab0074e` $\to$ `exploratory_pillar3_lr00075_kd_control_report.json`, `SHA-256: c8aebe620e61...`, zero `paper/` edits):**
    - **Locked Reading Verdict (BOTH `fresh_code_vault_1000` AND `code_eval_399`):** **`"the kd_plus_consensus gain is not an LR artifact"`** (exceeds `-0.05`-nat margin by `6.6×`–`8.4×`, with paired 5-seed 95% `t`-CI AND 10k item-boot CI strictly `< 0`).
    - **Arm means at `S = 5,000` (`best_val_ckpt == final_ckpt`, `fresh_code_vault_1000` / `code_eval_399`):**
      - `kd_plus_consensus` (`lr = 0.00075`, registered): **`2.33538 ± 0.0124`** / **`3.35571 ± 0.0184`**
      - `kd_plus_within_pos_shuffled` (`lr = 0.00075`, control): `2.66476 ± 0.0645` / `3.65174 ± 0.0514` (vs. registered `lr = 0.0015`: `3.02071` / `3.98267` $\to$ LR effect `-0.35595` / `-0.33093`)
      - `qwen8b_logit_kd` (`lr = 0.00075`, control): `2.75760 ± 0.0950` / `3.75591 ± 0.0793` (vs. registered `lr = 0.0015`: `3.02939` / `3.97089` $\to$ LR effect `-0.27179` / `-0.21499`)
    - **LR-matched paired contrasts (`fresh_code_vault_1000`):**
      - `kd_plus_consensus(0.00075) - qwen8b_logit_kd(0.00075)`: **`-0.42223`**, 5-seed `t`-CI `[-0.55187, -0.29258]`, 10k boot CI `[-0.43075, -0.41420]` (`dual_neg = True`).
      - `kd_plus_consensus(0.00075) - kd_plus_within_pos_shuffled(0.00075)`: **`-0.32938`**, 5-seed `t`-CI `[-0.40512, -0.25364]`, 10k boot CI `[-0.33595, -0.32293]` (`dual_neg = True`).
    - **LR-matched paired contrasts (`code_eval_399`, cross-source):**
      - `kd_plus_consensus(0.00075) - qwen8b_logit_kd(0.00075)`: **`-0.40020`**, 5-seed `t`-CI `[-0.52128, -0.27912]`, 10k boot CI `[-0.41768, -0.38296]` (`dual_neg = True`).
      - `kd_plus_consensus(0.00075) - kd_plus_within_pos_shuffled(0.00075)`: **`-0.29603`**, 5-seed `t`-CI `[-0.35570, -0.23636]`, 10k boot CI `[-0.30945, -0.28235]` (`dual_neg = True`).
    - **Clean decomposition:** Matching `lr = 0.00075` did remove a real `-0.272` to `-0.356` nat LR confound in the two control arms, AND left a massive, content-specific **`-0.329` to `-0.422` nat** (`5–8×` lower SD) synergy for `kd_plus_consensus` over both LR-matched baselines.
    - **Step 4A Active:** Launched `run_exploratory_pillar3_kd_plus_llama_and_readout_cuda.py --mode run_kd_plus_llama` (`b0d5daaa`, `1k..20k`, `5` seeds, `lr = 0.00075`) on `dreamer` RTX 4090. Zero `paper/` edits.

- **Deviation 4 (`2026-12-04 06:42 PT`, Author's Reply to `8cf1cbd` and `91a8c26` — Pre-Committed Exploratory Follow-Ups Strictly BEFORE Running; Zero Registered Changes, Zero `paper/` Edits):**
  - **Verification:** Author verified `b67949f9` (`Tier 1`, `a single teacher suffices`) and `c8aebe62` (`"the kd_plus_consensus gain is not an LR artifact"`, ~40% of original gap was LR confound), zero `paper/` edits.
  - **Order after `kd_plus_llama` (`task-29036`):** Items 1 $\to$ 2 $\to$ 3 below, then remaining `20k` KD arms, then `ce_cm_total` last.
  - **Item 1 (`true_consensus_2fam`, Llama + Mistral, `S = 5,000` and `10,000`, `5` seeds, registered `lr`):** **NOT yet queued** — the `2026-12-03 17:45 PT` note never arrived in this session, so its locked reading is pending author paste; also `targets_scaleup_48k_base_gpa_and_llama.npz` contains only `llama` and `gpa3` (not separate `mistral7b_base`), and `dreamer` already caches both `meta-llama/Llama-3.1-8B` and `mistralai/Mistral-7B-v0.3` base weights locally if extraction on `dreamer` RTX 4090 is approved (zero Mac/G4 touch).
  - **Item 2 (Tier-1 LR Robustness at `lr = 0.00075`, `S = 20,000`, `5` seeds — Training Approved, Pre-Committed BEFORE Running):** `scripts/run_exploratory_pillar3_tier1_lr00075_robustness_cuda.py` (`SHA-256: e19cf909a4ac3f0d951d6bccf222d6ce2d2ce83073164c0196b423061184d1ff`, staged on `dreamer`, `--self-test` PASS on `dreamer` CPU). Runs `ce_only` and `true_consensus_3fam` at `lr = 0.00075`, `S = 20,000`, seeds `101..105` (with optional `--include-shuf-and-cm` flag ready if author also wants `matched_shuf_within_position` and `ce_cm_train` run at `lr = 0.00075`).
  - **Item 3 (KD Best-LR Screen at `lr = 0.0004`, `S = 5,000` — Training Approved, Pre-Committed BEFORE Running):** `scripts/run_exploratory_pillar3_kd_lr0004_screen_cuda.py` (`SHA-256: c623b346250d25425e633d08df2ad548bdbc6b69a129eacd726587b5b08c8a0b`, staged on `dreamer`, `--self-test` PASS on `dreamer` CPU). Screens `qwen8b_logit_kd` and `kd_plus_within_pos_shuffled` at `lr = 0.0004`, `S = 5,000`, seeds `101–102`; if either strictly beats its `lr = 0.00075` 2-seed mean on `fresh_code_vault_1000`, automatically expands to all `5` seeds (`101..105`) and redoes the locked `-0.05`-nat / 5-seed `t`-CI `< 0` contrast against each control's best LR across `{0.0015, 0.00075, 0.0004}`.
  - **Table 5 Footnote (`17:45` item 1):** NOT applied (never received; zero `paper/` edits until author reviews).

- **Deviation 5 (`2026-12-04 06:50 PT`, Author's Reply Supplying Missing `17:45` Items + Decisions on `ef6c3cb` — Pre-Committed Strictly BEFORE Running; Zero Registered Pillar 3 Changes):**
  - **Verification:** Author verified `ef6c3cb` (Deviation 4 pre-commits, zero `paper/` edits).
  - **1. Table 5 Footnote (Paper Edit Explicitly Authorized & Applied):** Kept all published Table 5 numbers unchanged and added the exact author-approved note under Table 5 across `paper/paper.md`, `paper/arxiv/main.tex` (pure ASCII), `paper/arxiv/main.pdf`, `paper/The_Jung_Plato_Lattice_v6.docx`, and `paper/arxiv/arxiv_submission.tar.gz`, verified via `python3 scripts/verify_repro.py` (`ALL_REPRO_CHECKS_PASSED_OK`):
    > *"Stage-B rows were computed with TF32 matrix multiplication enabled in the Titans branch. A paired rerun with TF32 disabled leaves every layer-25 separation AUROC unchanged and shifts other printed values by at most 0.02 (dedup-10 entropy AUROC 0.540 to 0.520; exploratory_table5_stageb_tf32_off_check_report.json)."*
    *(No other `paper/` edits made or authorized.)*
  - **2. Two-Family `bf16` Arm (`true_consensus_2fam_bf16` vs. `llama_only_bf16` — Training Approved, Pre-Committed Strictly BEFORE Running):**
    - **Runner:** `scripts/run_exploratory_pillar3_2fam_bf16_cuda.py` (`SHA-256: 2e70f63c1a295f2a780e18e60fbe88eaf663ac8bc2f2b1d9edceb77a3583e934`, staged byte-for-byte on `dreamer`, `--self-test` PASS on `dreamer` CPU: `r2_rec=0.9988`, `pass=True`, `margin_fail=False`, `ci_fail=False`, `sign_fail=False`; offline HF snapshot & base-tokenizer dry-check PASS on `dreamer` CPU).
    - **Extraction on `dreamer` RTX 4090 (ZERO Mac Studio, ZERO G4):** Base `meta-llama/Llama-3.1-8B` (observed local snapshot `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b`) AND base `mistralai/Mistral-7B-v0.3` (observed local snapshot `caa1feb0e54d415e2df31207e5f4e273e33509b1`), both strictly in **`bf16`** (`allow_tf32=False`, `local_files_only=True`, `chat_template=None`), exact same corpus (`scaleup_train_48000`, `fresh_code_val_500`, `fresh_code_vault_1000` verified via `scaleup_split_hashes.json`), exact same AST checkpoint positions, exact same depths (`30/50/70%` = layers `{9, 16, 22}` of `32`), exact same float64 Gram-matrix PCA (`d_out = 256`) + 10-iteration GPA into `targets_scaleup_48k_bf16_2fam_and_llama.npz` + `extract_timing_cuda_bf16_2fam.json` (reporting full provenance: model IDs, revisions, precision, parity checks, timing).
    - **Arms & Training:** `true_consensus_2fam_bf16` (2-family `bf16` GPA of Llama + Mistral) and `llama_only_bf16`, both from the new `bf16` pack with identical per-direction z-scoring (`run_scaleup_pillar3_cuda.py` line 347), **`lr = 0.0015`** as registered, **`S in {5000, 10000}`**, **`5` paired seeds `101..105`** (`20` runs).
    - **Locked Reading (referee's; Benjamin can strike):** **`"a second family adds to a single teacher"`** ONLY IF `true_consensus_2fam_bf16` beats `llama_only_bf16` by **`<= -0.02` nats** with the **5-seed 95% `t`-CI strictly below `0`** at **`S = 10,000`**, on **`fresh_code_vault_1000`**, **replicated in sign (`diff_mean < 0`) on `code_eval_399`**. Reports `true_consensus_3fam` (4-bit-MLX) and original `llama_only_teacher` (4-bit-MLX) alongside explicitly for context only (different target precision).
    - **Context for the log (verbatim from author's `06:50 PT` note):** *"On the other setup, 4-bit (and 8-bit) MLX Gemma 31B carried no running-value state at mid depth and halved the quiet-band reasoning signal in a three-teacher consensus; the bf16 31B (R1c) carried it from ~50%. This arm tests whether the consensus beats a single teacher once every teacher is clean."*
  - **3. Item 2 (`e19cf909`, Tier-1 LR Robustness at `lr = 0.00075`, `S = 20,000`, `5` seeds):** Author authorized passing **`--include-shuf-and-cm`** (`+10` runs: `matched_shuf_within_position` + `ce_cm_train` at `20,982` steps, `20` runs total), so all three registered Tier 1 contrasts are computed with every arm at `lr = 0.00075`.
  - **4. Item 3 (`c623b346`, KD `lr = 0.0004` Screen at `S = 5,000`):** Runs as pre-committed.
  - **Locked `dreamer` RTX 4090 Execution Order:** `kd_plus_llama` (`task-29036`, currently running) $\to$ **Two-family `bf16` arm** (`2e70f63c`, extraction then training `5k/10k`) $\to$ **Item 2** (`e19cf909 --include-shuf-and-cm`) $\to$ **Item 3** (`c623b346`) $\to$ **Remaining `20k` registered KD arms** (`qwen8b_logit_kd`, `kd_plus_consensus`, `kd_plus_within_pos_shuffled`) $\to$ **`ce_cm_total` last**.

- **Design Note (`2026-12-04 07:05 PT`, Author's Reply — Big-vs-Many Teacher Test; DESIGN ONLY, ZERO G4 USE UNTIL G4 HOURS APPROVED, Queued After Teacher-Count Ladder):**
  - **Question:** Does one large, clean (`bf16`) teacher beat a consensus of several small clean (`bf16`) teachers?
  - **Extraction (public `scaleup_train_48000` code text only; exact same AST positions, `30/50/70%` depths, float64 Gram PCA `d_out = 256` + full eigenvalue retention for top-384 variance share, and 10-iter GPA format):**
    - **Large `bf16` base teacher(s) on G4 (RTX PRO 6000 96 GB):** `google/gemma-4-31B` (`30.7B` dense, `~16.33M` tokens across `47,522` valid rows $\to$ `~1.00 exaFLOP` forward-only; `~1.1–1.6h` forward skipping `lm_head` + `~0.25–0.4h` download/load/PCA/pack $\approx$ **`~1.5–2.2 G4 hours`**, `~2.0h` budget), PLUS optionally one 30B-class dense base model from another lab — recommended cleanest non-Qwen dense 32B base match: **`allenai/Olmo-3-1125-32B`** (Apache-2.0, `32B` dense base, `~1.5–2.2 G4 hours`; alternative `Qwen/Qwen2.5-32B` `~1.5–2.2h`, or MoE `Qwen/Qwen3-30B-A3B-Base` `~0.4–0.6h` though MoE confounds active vs. total params). **Total G4 estimate:** **`~2.0 G4 hours`** (1 large model) or **`~4.0–4.5 G4 hours`** (2 dense ~30B models). **ZERO G4 jobs launched until author approves G4 hours.**
    - **Small `bf16` base teachers on `dreamer` RTX 4090 (ZERO Mac/G4):** `meta-llama/Llama-3.1-8B` (cached locally; reused from Deviation 5), `mistralai/Mistral-7B-v0.3` (cached locally; reused from Deviation 5), `Qwen/Qwen3-8B-Base` (cached locally on `dreamer`), and `allenai/Olmo-3-1025-7B` (base 7B, requires one-time HF download to `dreamer`).
  - **Arms & Training (on `dreamer` RTX 4090, `S = 5,000`, `5` paired seeds `101..105`, `lr = 0.0015`, `~2.2h` for 15 runs per large teacher):** `large_only`, `small_consensus_4` (4-family `bf16` GPA of Llama + Mistral + OLMo + Qwen3-8B-Base), and `large_plus_small` (GPA of large + 2–3 small `bf16` teachers).
  - **Additional diagnostics:** Per-depth top-384 variance share of each target frame (computed directly from the exact float64 Gram spectrum at extraction with zero extra GPU passes) and held-out student-to-frame alignment via **whitened CKA** on held-out code (`fresh_code_vault_1000` & `code_eval_399`).
  - **Locked Reading (referee's; author can strike):** **`"one large teacher beats many small"`** ONLY IF `large_only` beats `small_consensus_4` by **`<= -0.02` nats** with the **5-seed 95% `t`-CI strictly below `0`** at **`S = 5,000`** on `fresh_code_vault_1000`, **replicated in sign (`diff_mean < 0`) on `code_eval_399`**.
  - **Author G4 Session Approval (`2026-12-04 07:22 PT`, ZERO Mac jobs, ZERO `paper/` edits):** Approved opening next Colab G4 session with shared downloads/loads in order: (1) Item 133 B1 Primary 1 extraction (`b1_523_locked_for_extract.jsonl` `e30722fe`, scorer `ea33acfb`), then CPU scoring; (2) 5 remaining B3 chat twins for Item `133z` (`gemma4_31b`, `gemma4_e4b`, `qwen35_9b`, `mistral7b`, `olmo3_7b`), then report `133z` as committed; (3) Big-vs-many `google/gemma-4-31B` `bf16` extraction on `scaleup_train_48000` (pre-committed `scripts/extract_exploratory_pillar3_big_teachers_g4_cuda.py`, `SHA-256: eb0ba7330d78ab135a83284944ceb79eeea5dc190f0e317475c39fcde082c021`, `--self-test` PASS; `allenai/Olmo-3-1125-32B` only if time remains); (4) Item 167 R1c `--mode full_g4` (`ad201743`) if time remains. Report G4 hours used per item.
  - **Item 3 Amendment (`2026-12-04 07:47 PT`, Author's Reply to `1b9b2cf`, Pre-Committed Strictly BEFORE Item 3 Starts; Items 1–2 Unchanged, ZERO `paper/` Edits):** Updated `scripts/extract_exploratory_pillar3_big_teachers_g4_cuda.py` from `eb0ba733` $\to$ **`SHA-256: 1ee204fc768b653f03feade78db7bf965552a616c0c30cfdc87c7e3c57804821`** (`--self-test` PASS: brute-force muted-PCA eigenvalue parity `1.11e-15`, fp16 projection parity `1.12e-3`). In the same extraction pass per depth (`30/50/70%`), also saves: (a) per-coordinate mean absolute activation (`coord_mean_abs_{d}`) and variance (`coord_var_{d}`), and (b) a second set of 256-d projections (`z256_muted10_{d}`) from an exact float64 PCA with the top-10 coordinates by mean absolute activation zeroed (`muted10_coord_indices_{d}`) plus its full eigenspectrum (`evals_desc_muted10_{d}`). Uses exact zeroed-Gram covariance algebra (`~15s` total overhead, `< 0.3%`, well under the `~20%` budget) so both (a) and (b) are kept cleanly.

- **Stage 1 Paper Update Log (`2026-12-04 07:15 PT`, Author-Authorized Paper Edits 1–6 + Step-Multiplier JSON + 3 Dataset Citations):**
  - Verified 100% of numbers in Edits 1–6 against `prereg_pillar3_scaleup_step2_nonkd_20k_verdict.json` (`b67949f9`) and raw Pillar 3 runs (zero discrepancies).
  - Committed `exploratory_pillar3_step_multiplier_report.json` (`SHA-256: cc83cb246dbb5862d60298f8e2d7666d812d567ff6b5c273598d8aa41b15d536`; full `1k..20k` log-step interpolation on `fresh_code_vault_1000` and `code_eval_399`, plus `1k..20k` `true_consensus - ce_only` trajectory and `20k` placebo/global vs. `ce_only` contrasts).
  - Applied Stage 1 Edits 1–6 verbatim (Table 5 footnote was already applied and mirrored in `80832f5`), added 3 dataset references (`xu2025kodcode`, `merity2017pointer`, `iamtarun2023pythoncode`; `91 -> 94` refs across `paper.md`, `references.bib`, `main.bbl`, `verify_repro.py`) and Section 7 of `THIRD_PARTY_LICENSES.md`, rebuilt `main.pdf`, `The_Jung_Plato_Lattice_v6.docx`, and `arxiv_submission.tar.gz`, and verified `ALL_REPRO_CHECKS_PASSED_OK`. Stage 2 and Stage 3 paper updates wait for separate author notes; zero other `paper/` edits.

- **Provenance Update (`2026-12-04 13:25 PT` Author Approval & `13:55 PT` Logging — Switch to HF Jobs `rtx-pro-6000` & Explicit `allenai/Olmo-3-1125-32B` Option B Addition [Logged Before Any Results Recorded, ZERO `paper/` Edits]):**
  - Due to continuous Colab G4 `503 Service Unavailable` (`07:25–13:22 PT`), with author approval (`2026-12-04 ~13:25 PT`, *"Option B"*), Big-vs-Many large-teacher `bf16` extraction (`1ee204fc`) — explicitly including **both** `google/gemma-4-31B` (Item 3A) and **`allenai/Olmo-3-1125-32B`** (Item 3B) — moved to **HuggingFace Jobs `rtx-pro-6000`** (`1× NVIDIA RTX PRO 6000 Blackwell 96 GB`, `CUDA 13.5`, `torch 2.14.1+cu132`, `transformers 5.18.0`, **`bf16`**, **TF32 OFF** `allow_tf32=False`, `set_float32_matmul_precision("highest")`, `$2.75/hr`, `--timeout 8h` hard cap $\le \$22.00$, private bucket `hf://buckets/SkyPanther/jpl-g4-dec04-priv`).
  - Active job ID: **`6b1333545f905d9800574803`** (`jpl-rtxpro6000-dec04-optb`, started `2026-12-04T21:40:36Z`; `~5.0–6.0h` / `~$14–$17` expected for Items `1 -> 2 -> 3A -> 3B -> 4 -> 5`, with exact per-item hours logged in `g4_dec04_hours_summary.json`).
