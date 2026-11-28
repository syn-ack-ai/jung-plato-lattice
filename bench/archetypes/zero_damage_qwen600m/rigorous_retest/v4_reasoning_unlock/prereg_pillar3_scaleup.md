# Pre-Registration Protocol: Pillar 3 From-Scratch Scale-Up (`FreshTinyLM 30.53M`, `1k → 20k` Steps)

> **Status:** **PRE-REGISTERED BEFORE DATA EXTRACTION OR TRAINING.**
> No scale-up dataset split, teacher target, or training run has been executed yet. All design choices, primary/secondary metrics, control arms, compute accounting rules, and falsification thresholds are fixed in writing below before any evaluation of the new held-out split (`fresh_code_vault_1000`).
>
> **Scope of Prior Result Being Tested:** At `30.53M` parameters and `1,000` steps on `1,997` functions (`code_eval 399` secondary/dev-tuned set), `p3_scratch_31b_gpa_delta_decay` (`GPA / delta / w=1.20 / decay`) beat both `CE-only` (`-0.2019` nats, `df=4` CI `[-0.2435, -0.1603]`) and its exact matched shuffled control (`-0.1993` nats, CI `[-0.3090, -0.0897]`, `5/5` seeds, `referee_f5_f6_falsification_report.json`) — passing every control tested so far at 30M parameters and 1,000 steps. This scale-up tests whether that gain persists on a brand-new never-scored test split, with scaled training data (preventing multi-epoch memorization), out to `20,000` steps, and against single-teacher hidden-state (`Llama-only`), same-tokenizer logit distillation (`Qwen3-8B`), and compute-matched `CE-only` baselines.

---

## 1. Primary & Secondary Evaluation Metrics (Item 1)

1. **Primary Metric (Locked Before Any Run):**
   - **Token-weighted held-out Python code NLL** on a **brand-new, never-scored split: `fresh_code_vault_1000`** (`1,000` AST-verified algorithmic Python functions drawn from `KodCode/KodCode-V1`, `487,432` raw rows — completely distinct upstream source from `Exp 258`'s `iamtarun/python_code_instructions_18k_alpaca`).
   - **Zero-leakage guarantee:** Every function in `scaleup_train_48000`, `fresh_code_val_500`, and `fresh_code_vault_1000` is strictly AST-parsed (`ast.parse`), deduplicated by whitespace-normalized code SHA-256 and primary function name, and decontaminated (zero shared non-generic `def` names, zero shared 6-grams of prompt or code tokens) against:
     - `HumanEval` (`164` tasks)
     - All `MBPP Sanitized` (`427` tasks)
     - All `Exp 258` `code_train` (`2,000` fns) and `code_eval` (`400` fns)
     - Pairwise disjointness across `scaleup_train_48000`, `fresh_code_val_500`, and `fresh_code_vault_1000` (zero shared function names, zero shared 6-grams).
   - **Hash commitment before scoring:** Immediately upon building the splits (and **before** any training or scoring run), we will commit the exact SHA-256 hashes of `fresh_code_vault_1000.jsonl`, `fresh_code_val_500.jsonl`, and `scaleup_train_48000.jsonl` to `v4_reasoning_unlock/scaleup_split_hashes.json`.
   - **Statistical test:** **5 paired seeds (`101, 102, 103, 104, 105`)** sharing identical random initialization, batch order, and step budget across all arms:
     - Seed-level paired `t`-test (`df = 4`) and 95% `t`-CI (`ddof = 1`).
     - Item-level **10,000-resample paired bootstrap** over the `1,000` functions in `fresh_code_vault_1000` (resampling functions with replacement and computing token-weighted NLL difference averaged across the 5 paired seeds). Both the seed-level 95% CI and the 1,000-function bootstrap 95% CI must exclude zero for any claim of superiority.
2. **Validation Split (Checkpoint Selection & KD Sanity Only — Never Primary):**
   - **`fresh_code_val_500`** (`500` disjoint functions from `KodCode/KodCode-V1`). Used solely to record each arm's **best validation checkpoint** during training and to confirm temperature (`T=1.0` vs `T=2.0`) for the `Qwen3-8B` logit-KD arm on seed `101` at `1k` steps before locking the full grid.
3. **Secondary Metrics (Reported Alongside Primary, Never Substituted):**
   - `code_eval` (`399` functions from `Exp 258`, `iamtarun` distribution — measures continuity with the `1k`-step result and cross-source code generalization).
   - `WikiText-2 Raw Test` (`62` articles — OOD prose guardrail).
   - Blind cross-family OOF `r²_frob` against unseen `Phi-4-mini` and `OLMo 3 7B` on `code_eval (399)`.

---

## 2. Learning Curve & Pre-Stated Usefulness Bar at `20k` Steps (Item 2)

We evaluate every arm across **five dedicated step budgets**:
$$S \in \{1{,}000,\; 2{,}000,\; 5{,}000,\; 10{,}000,\; 20{,}000\}$$

Each step budget $S$ runs with its own dedicated cosine LR schedule (40-step linear warmup, cosine decay to $0.1 \times \text{lr}$ at step $S$) and dedicated scaffold annealing ($1.0 \to 0.2$ over $S$ steps), so every point on the curve reflects a properly converged run at budget $S$ rather than an undecayed mid-run snapshot.

### Pre-Stated Decision Criteria at `S = 20,000` Steps (on Primary `fresh_code_vault_1000`)

Let $\Delta_{\text{CE}}(20\text{k}) = \text{NLL}(\text{True Consensus}) - \text{NLL}(\text{CE-only})$, $\Delta_{\text{shuf}}(20\text{k}) = \text{NLL}(\text{True Consensus}) - \text{NLL}(\text{Matched Shuffled})$, $\Delta_{\text{CM}}(20\text{k}) = \text{NLL}(\text{True Consensus}) - \text{NLL}(\text{Compute-Matched CE})$, $\Delta_{\text{Llama}}(20\text{k}) = \text{NLL}(\text{True Consensus}) - \text{NLL}(\text{Llama-Only})$, and $\Delta_{\text{KD}}(20\text{k}) = \text{NLL}(\text{True Consensus}) - \text{NLL}(\text{Qwen3-8B Logit KD})$ (negative = `True Consensus` has lower/better NLL):

| Outcome Tier at `20k` Steps | Exact Pre-Stated Quantitative Threshold (`fresh_code_vault_1000`, 5 seeds + 1k-fn bootstrap) | Interpretation We Will Publish |
|---|---|---|
| **Practically Useful Persistent Scaffold Gain** | $\Delta_{\text{CE}}(20\text{k}) \le -0.05$ nats ($\ge 5\%$ perplexity reduction) **AND** $\Delta_{\text{shuf}}(20\text{k}) \le -0.05$ nats **AND** $\Delta_{\text{CM-train}}(20\text{k}) \le -0.03$ nats, with all three seed CIs and item-bootstrap CIs excluding `0` ($p < 0.01$). | **Persistent pretraining advantage** beyond early-step regularization. |
| **Small Residual Benefit** | $-0.05 < \Delta_{\text{CE}}(20\text{k}) \le -0.02$ nats ($\sim 2\text{--}5\%$ PPL cut) with CIs excluding `0` vs. both `CE-only` and `Matched Shuffled`. | **Real but modest residual gain** at 20k steps; note diminishing returns vs. `1k` (`-0.20` nats). |
| **Transient Early-Training Regularizer Only (Falsified at Scale)** | $\Delta_{\text{CE}}(20\text{k}) > -0.02$ nats, **OR** fails to beat `Matched Shuffled`, **OR** loses to `Compute-Matched CE` ($\Delta_{\text{CM-train}}(20\text{k}) \ge 0$). | **Explicitly classify the `-0.20` nat `1k`-step gain as an early-training / low-data accelerator that washes out by `20k` steps.** |

Additionally, **multi-family consensus vs. single-teacher & logit KD** are judged directly on `fresh_code_vault_1000` at every step count:
- **Consensus-vs-single-teacher test:** Does `True Consensus` beat `Llama-Only` ($\Delta_{\text{Llama}} < 0$, CIs excluding `0`), or does a single 8B teacher account for the full hidden-state scaffold gain?
- **Hidden-state-vs-logit-KD test:** How does `True Consensus` (cross-tokenizer, vocabulary-free) compare directly against standard same-tokenizer `Qwen3-8B` logit distillation (`Δ_KD`) at `1k, 2k, 5k, 10k, 20k` steps? (We will report the exact gap honestly in either direction — noting that logit KD requires a matched tokenizer whereas `Δh` alignment does not.)

---

## 3. Data Scaling & Best-Checkpoint Reporting (Item 3)

We implement **BOTH** safeguards recommended by the referee so the `20k`-step comparison cannot collapse into "which arm overfits less":

1. **Scaled Training Corpus (`scaleup_train_48000` = `48,000` unique Python functions, `~8–10M` tokens):**
   - `24×` larger than the `1,997`-function `Exp 258` training pool.
   - At `batch_size = 12` (identical to Pillar 3):
     - `1,000` steps = `12,000` examples (**`0.25` epochs**)
     - `2,000` steps = `24,000` examples (**`0.50` epochs**)
     - `5,000` steps = `60,000` examples (**`1.25` epochs**)
     - `10,000` steps = `120,000` examples (**`2.50` epochs**)
     - `20,000` steps = `240,000` examples (**`5.00` epochs**)
   - No arm exceeds `5.0` epochs at the longest horizon (`20k` steps), and the `1k` and `2k` horizons are strictly single-pass (`< 1` epoch).
2. **Best Held-Out Validation Checkpoint Reporting:**
   - Every run evaluates `fresh_code_val_500` every `500` steps (for `1k–5k`) and every `1,000` steps (for `10k–20k`), retaining the best validation checkpoint weights in memory.
   - At the end of each run, we score **BOTH** the **final checkpoint at step $S$** AND the **best `fresh_code_val_500` checkpoint** on `fresh_code_vault_1000` and `code_eval (399)`. Both tables are reported in full.

---

## 4. Experimental Arms at Every Step Count (Item 4)

Student architecture (`FreshTinyLM 30.53M`: 6 layers, `d=384`, 6 heads, `d_ff=1024`, factorized Qwen3 embedding `151,669 -> 128 -> 384`, `max_len=1024`, `AdamW lr=1.5e-3, wd=0.05, betas=(0.9, 0.95)`, `bs=12`, exact Qwen3 tokenizer) is held **identical** across all arms and seeds (`101..105`). All scaffold MLPs are discarded before evaluation (identical `30.53M` inference footprint across every arm).

| # | Arm ID | Description | Teacher / Target Details | Loss Objective |
|---|---|---|---|---|
| **1** | `ce_only` | Standard from-scratch next-token pretraining | None | $\mathcal{L}_{\text{CE}}$ |
| **2** | `true_consensus_3fam` | 3-family cross-tokenizer `GPA Δh` scaffold (`L1/L3/L4` ↔ `30/50/70%`) | `Gemma 4 31B + Llama 3.1 8B + Mistral 7B` (4-bit MLX, 256D PCA per model → 10-iter `GPA`, standardized) | $\mathcal{L}_{\text{CE}} + w(t)\,\mathcal{L}_{\Delta h}$ ($w_0=1.20$, linear decay to $0.2\,w_0$) |
| **3** | `matched_shuf_consensus` | Exact matched shuffled placebo | Identical `GPA` targets, independently row-permuted per `(seed, depth)` | Identical $\mathcal{L}_{\text{CE}} + w(t)\,\mathcal{L}_{\Delta h}^{\text{shuf}}$ |
| **4** | `llama_only_teacher` | Single-teacher hidden-state `Δh` ablation | `Meta-Llama-3.1-8B-Instruct` alone (256D PCA, standardized, zero consensus) | Identical $\mathcal{L}_{\text{CE}} + w(t)\,\mathcal{L}_{\Delta h}^{\text{Llama}}$ |
| **5** | `qwen8b_logit_kd` | Standard same-tokenizer logit distillation | **`Qwen/Qwen3-8B`** (verified byte-identical `tokenizer.json` to `Qwen3-0.6B`, ETag `6aec3963…`, `151,669` vocab, exact 8B scale match to `Llama 3.1 8B`). Precomputed per-token Top-64 probabilities + exact residual tail mass (`65`-bin exact forward KL). | $(1-\alpha)\,\mathcal{L}_{\text{CE}} + \alpha\,T^2\,\text{KL}(p_T(T) \,\|\, p_S(T))$ with $\alpha=0.5$; $T \in \{1.0, 2.0\}$ confirmed once on `fresh_code_val_500` (seed `101`, `1k` steps — never `vault_1000`) to ensure the stronger KD configuration is used. |
| **6** | `ce_compute_matched` | Compute-matched `CE-only` (Item 5) | None | $\mathcal{L}_{\text{CE}}$ run for matched training GPU wall-clock seconds at every $S \in \{1\text{k}..20\text{k}\}$ (`ce_cm_train`), **plus** one `5`-seed unamortized end-to-end total-compute budget (`ce_cm_total`) at `20k` including teacher extraction cost (see Section 5). |

**Tokenizer Identity Verification (Already Executed Pre-Run):**
```text
Qwen/Qwen3-0.6B  tokenizer.json ETag: 6aec39639a0a2d1ca966356b8c2b8426a484f80ff80731f44fa8482040713bdf (11,422,654 bytes)
Qwen/Qwen3-8B    tokenizer.json ETag: 6aec39639a0a2d1ca966356b8c2b8426a484f80ff80731f44fa8482040713bdf (11,422,654 bytes)
```
Confirmed byte-for-byte identical.

---

## 5. Compute Accounting & Compute-Matched `CE-only` Protocol (Item 5)

Every timing and compute cost will be logged automatically to JSON and reported in a dedicated compute table alongside the NLL curve:

1. **One-Time Teacher Extraction Cost (`T_extract`):**
   - Exact wall-clock seconds, hardware (`Apple M5 Max` for 4-bit MLX `Gemma 4 31B`, `Llama 3.1 8B`, `Mistral 7B` + CPU `GPA` fit; `RTX 4090` for `Qwen3-8B` Top-64 logit extraction), peak memory, disk footprint, and estimated FLOPs ($2 N_{\text{params}} N_{\text{tokens}}$ forward pass) reported separately for:
     - `Llama-only` (1 teacher)
     - `True Consensus` (3 teachers + PCA/GPA alignment)
     - `Qwen3-8B Logit KD` (1 teacher forward pass + Top-64 serialization)
2. **Per-Step Training Overhead (`ms/step`):**
   - Exact median `ms/step` and total GPU seconds on a single solo RTX 4090 (zero co-scheduled GPU workloads) for every arm at every $S$.
   - Overhead ratio $r = \text{ms/step}(\text{True Consensus}) / \text{ms/step}(\text{CE-only})$ measured directly on the first `500` steps of seed `101`.
3. **Two Explicit Compute-Matched `CE-only` Controls (No Ambiguity Between Amortized vs. Single-Run Cost):**
   - **`ce_cm_train` (Training-Wall-Clock Matched at every $S \in \{1\text{k}, 2\text{k}, 5\text{k}, 10\text{k}, 20\text{k}\}$):** Runs `CE-only` for $S_{\text{cm}} = \text{round}(S \cdot r)$ steps with its own cosine LR decay over $S_{\text{cm}}$ steps, matching exact per-run GPU training time (relevant when teacher targets are amortized across multiple student seeds/architectures).
   - **`ce_cm_total` (Unamortized End-to-End Compute Matched at `20k`, 5 paired seeds):** Converts one-time teacher extraction into RTX-4090-equivalent seconds (using both direct wall-clock ratio and theoretical BF16-TFLOPs parity, taking the **larger/more generous** step budget for `CE-only`!) and runs `CE-only` for that full unamortized step budget, reporting both final and best-`fresh_code_val_500` checkpoints on `fresh_code_vault_1000`. This answers directly whether paying extraction cost pays off for a **single** 30M training run or only when amortized across multiple runs.

---

## 6. Execution Checklist & Reporting Guarantees

- [ ] Step 1: Build `scaleup_train_48000.jsonl`, `fresh_code_val_500.jsonl`, `fresh_code_vault_1000.jsonl` from `KodCode/KodCode-V1` with full decontamination audit; commit SHA-256 hashes in `v4_reasoning_unlock/scaleup_split_hashes.json` **before** running any model.
- [ ] Step 2: Extract `Gemma 4 31B`, `Llama 3.1 8B`, `Mistral 7B` states + fit `GPA_3F` & `Llama-only` targets (recording exact wall-clock extraction times); extract `Qwen/Qwen3-8B` Top-64 + residual logits on RTX 4090 (recording exact extraction time).
- [ ] Step 3: Run seed `101`, `1k`-step KD temperature sanity check (`T=1.0` vs `T=2.0`) on `fresh_code_val_500` ONLY; log result and lock `T`.
- [ ] Step 4: Execute all 6 arms × 5 paired seeds (`101..105`) × 5 step budgets (`1k, 2k, 5k, 10k, 20k`) + `ce_cm_total` (5 seeds) solo on RTX 4090.
- [ ] Step 5: Commit all scripts, per-seed/per-budget JSONs, `fresh_code_vault_1000` per-item NLL vectors, compute accounting table, and full learning-curve report to PR #2 — strictly reporting outcomes against the pre-stated thresholds in Section 2 regardless of which arm wins.
