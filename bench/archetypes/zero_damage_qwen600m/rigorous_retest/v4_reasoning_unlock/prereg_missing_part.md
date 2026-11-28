# Pre-Registration Protocol: "Missing-Part" Distillation & Residual-Alignment Study (`Qwen3-0.6B` + Gated `Gemma 4 E4B` Transfer)

> **Status:** **PRE-REGISTERED BEFORE GATES OR TRAINING RUNS.**
> No Gate A/B/C measurement, no Arm 1–10 training, and no evaluation on `fresh_exec_pass1_vault_250` has been executed yet. All gates, pass bars, arms, controls, primary metrics, and stop rules are fixed below.

---

## 1. Scientific Question & Four Definitions of the "Missing Part"

Previous experiments established that aligning a pretrained `Qwen3-0.6B` model to a cross-family **consensus** transfers the shared macro-structure `0.6B` largely already possesses (base `0.6B` scores `0.57–0.61` blind `r²_frob` on code; frozen-student MLP reaches `0.96` cosine) and yields null greedy `pass@1` gains across 27+ contrasts (`Exp 257–263`, Phase A, Phase B).

This study tests whether supervising a pretrained student on **the missing part** — what strong teachers know that the frozen student cannot already predict or output — improves sample-efficient distillation and greedy problem solving (`pass@1`):

| # | Definition of "Missing Part" | Filter | Cross-Tokenizer? | Role |
|---|---|---|---|---|
| 1 | **Shared hidden leftover** | Cross-teacher agreement of $r_k = z_k - f_{\text{frozen}}(h_S)$ across `Gemma 4 31B`, `Llama 3.1 8B`, `Mistral 7B` | **Yes** | **Only row giving multi-family `JPL` consensus a distinct job** |
| 2 | **Output-relevant leftover (final layer only)** | Teacher final-layer residual projected through teacher's output head | **Yes** | Single-teacher final-layer output-filtered residual |
| 3 | **Hard tokens** | Tokens where $\log p_T(y_t) - \log p_S(y_t) > \tau$ (teacher confident, student not) | No | Output-level token-selective KD |
| 4 | **Failed problems** | Whole teacher-verified solutions on problems student fails and teacher passes | **Yes** | Output-level trajectory/problem selection |

---

## 2. Gates A, B, C (Zero Model Training — Hard Stop-Rule for Hidden-Side Arms)

All three gates run **before** any Arm 1–10 training and **never** touch `fresh_exec_pass1_vault_250` (evaluated strictly on `fresh_code_val_500` and `fresh_exec_dev_100`).

### Gate A — Cross-Teacher Agreement of Hidden Leftovers (By Depth `30 / 50 / 70 / 85%`)
- Fit frozen 2-fold OOF Ridge map $f_{\text{frozen}}(h_S) \to z_k$ from unmodified `Qwen3-0.6B` to each rival teacher $k \in \{\text{Gemma 4 31B}, \text{Llama 3.1 8B}, \text{Mistral 7B}\}$ on `scaleup_train_48000` (subset `4,000` fns) and compute OOF leftovers $r_k = z_k - f_{\text{frozen}}(h_S)$ on `fresh_code_val_500`.
- Evaluate pairwise 2-fold OOF cross-teacher `r²_frob` and top-32 canonical correlation between rival teachers' leftovers (`r_31B`, `r_Llama`, `r_Mistral`) vs. **within-position shuffled leftovers**.
- **Pre-stated Gate A pass bar:** Mean cross-teacher leftover OOF `r²_frob >= 0.05`, with 10k item-bootstrap 95% CI excluding `0` AND strictly above within-position shuffled, at $\ge 1$ depth.

### Gate B — Oracle Ceiling With Dimension-Matched Control (`fresh_code_val_500`, `5` Paired Seeds)
- Train identical affine next-token readout probes (through frozen `lm_head`, 5 seeds, same training subset) from:
  1. `h_S` alone (`L19` and `L23`),
  2. `[h_S, r_shared]` (student state + 3-teacher GPA shared leftover),
  3. **`[h_S, r_within_pos_shuf]`** (dimension-matched control: exact same extra input dims, permuted across functions at the same checkpoint position).
- **Pre-stated Gate B pass bar:** `[h_S, r_shared]` beats **BOTH** `h_S` alone AND `[h_S, r_within_pos_shuf]` by **`<= -0.02` nats** with **dual 95% CIs** (5-seed `df=4` `t`-CI AND 10k 500-fn item-bootstrap CI) excluding `0`.

### Gate C — Hard-Token & Executable Headroom Audit
- On `fresh_code_val_500`: report exact fraction of tokens where $\log p_{\text{Qwen8B}}(y_t) - \log p_{\text{Qwen0.6B}}(y_t) > \tau$ for $\tau \in \{0.5, 1.0, 2.0\}$ and the exact share of the total `Qwen3-8B`–`Qwen3-0.6B` NLL gap those tokens carry.
- On `fresh_exec_dev_100` (`100` executable pytest tasks, disjoint from vault): report `Qwen3-0.6B` vs. `Qwen3-8B` greedy `pass@1` to measure exact solvable headroom before running Arms 1–10.

> **Hard Gate Stop-Rule:** **Skip hidden-side Arms 6, 7, 8, and 9 completely if EITHER Gate A OR Gate B fails its pass bar**, and publish the negative Gate A/B finding directly.

---

## 3. Never-Scored Executable Primary Benchmark & Scope

- **Primary Vault (`fresh_exec_pass1_vault_250`):** `250` executable Python algorithmic tasks with verified `pytest` suites drawn from `KodCode/KodCode-V1`, **strictly disjoint** (by `question_id`, non-generic `def` name, and 13-grams) from `scaleup_train_48000`, `fresh_code_val_500`, `fresh_code_vault_1000`, `HumanEval (164)`, `MBPP Sanitized (427)`, `Exp 258 (2,400)`, and `Pillar 2 RL (500)`. Every task's canonical solution is verified to pass its `pytest` suite inside a clean sandbox before locking.
- **Dev Set (`fresh_exec_dev_100`):** `100` disjoint executable tasks used strictly for Gate C headroom measurement and equalized per-arm LR tuning (`seed 101`, `1k` budget).
- **Freeze Before First Contact:** Exact SHA-256 hashes of `fresh_exec_pass1_vault_250.jsonl` and `fresh_exec_dev_100.jsonl` committed in `v4_reasoning_unlock/exec_vault_hashes.json` **before** any Arm 1–10 model ever scores the vault.
- **Mandatory Scope Line:** `Qwen3-0.6B` student (with `Qwen3-1.7B` size control in Arm 10c); training data and executable test vault drawn from disjoint splits of `KodCode/KodCode-V1`; secondary cross-source sanity check on `HumanEval (164)` & `MBPP Test (257)` reported strictly as repeatedly evaluated sets.

---

## 4. Experimental Arms (Pretrained `Qwen3-0.6B`, Budgets `250 / 1k / 4k / 16k` Examples)

*(If Stage 0 shows no readout advantage and near-zero gradient agreement, run ONLY the **`1k`-example** primary slice first before committing compute to `250 / 4k / 16k`.)*

| Arm | Group | Description | Matched Control Role |
|---|---|---|---|
| **1** | Output | `base` (no training) | Untouched reference |
| **2** | Output | `uniform_distill` (standard uniform `Qwen3-8B` Top-64 forward KL + CE) | **Primary distillation comparator** |
| **3** | Output | `hard_token_distill` (supervise/upweight tokens with $\log p_T - \log p_S > \tau^*$) | Must beat Arm `4` |
| **4** | Output | `random_token_distill` (exact same token selection rate $p(\tau^*)$ chosen uniformly at random) | Control for Arm `3` |
| **5** | Output | `failed_problem_sft` (whole teacher-verified solutions on problems student fails & teacher passes) | Cross-tokenizer output method |
| **6** | Hidden *(gated by A & B)* | `shared_hidden_leftover` (align to 3-teacher GPA of $r_k = z_k - f_{\text{frozen}}(h_S)$) | Must beat Arm `7` |
| **7** | Hidden *(gated by A & B)* | `within_pos_shuf_leftover` (exact same update norm, leftover permuted within checkpoint position) | Control for Arm `6` |
| **8** | Hidden *(gated by A & B)* | `output_relevant_leftover_final` (final-layer teacher residual filtered through teacher's output head) | Final-layer output-projected residual |
| **9** | Combination *(gated by A & B)* | **`best_output_plus_arm6`** (best of Arms `2–5` + Arm `6` shared hidden leftover) | **Decisive `JPL` helper test** |
| **10a** | Capacity | `zero_init_side_branch` trained with best of Arms `2–5` | Added capacity |
| **10b** | Capacity | `param_matched_lora` (exact same trainable parameter count as `10a`, trained with best of `2–5`) | Parameter-matched control for `10a` |
| **10c** | Capacity | `qwen3_1_7b_next_size_up` (untouched & same best-of-`2–5` objective on `Qwen/Qwen3-1.7B`) | Next model size reference |

---

## 5. Pre-Registered Statistical Bar & Decision Rules

- **Primary Test:** Greedy `pass@1` on `fresh_exec_pass1_vault_250` (`bwrap` sandbox) at the **`1,000`-example** budget across **5 paired seeds (`101..105`)**.
- **Single Statistical Bar:** Both the **5-seed paired 95% `t`-CI (`df = 4`)** AND the **10,000-resample 250-task paired item-bootstrap 95% CI** must exclude `0`.
- **Equalized Tuning:** Every arm receives the same 3-LR sweep on `fresh_exec_dev_100` (`seed 101`, `1k` budget), frozen and committed before touching `fresh_exec_pass1_vault_250`.
- **Decision Rules:**
  1. Every method is compared directly against **Arm `2` (`uniform_distill`)**.
  2. **Arm `3` (`hard_token_distill`)** earns a win ONLY if it beats **both Arm `2` and Arm `4` (`random_token_distill`)** with dual 95% CIs excluding `0`.
  3. **Arm `6` (`shared_hidden_leftover`)** earns a win ONLY if it beats **Arm `7` (`within_pos_shuf_leftover`)** with dual 95% CIs excluding `0`.
  4. **`JPL` "adds something"** ONLY IF **Arm `9` (`best_output_plus_arm6`) beats the best output arm (`2–5`) alone** (and a matched `best_output_plus_arm7` control if Arm 9 beats best output alone) with dual 95% CIs excluding `0`. Otherwise explicitly record that hidden-leftover alignment does not improve over output distillation.
  5. **Arm `10a` (side branch)** earns a capacity win ONLY if it beats **Arm `10b` (parameter-matched LoRA)** with dual 95% CIs excluding `0`.

---

## 6. Deviations *(Frozen After First `fresh_exec_pass1_vault_250` Score)*

*None yet (design only; no gates or training executed yet).*
