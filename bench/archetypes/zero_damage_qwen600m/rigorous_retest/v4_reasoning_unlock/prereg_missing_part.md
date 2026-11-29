# Pre-Registration Protocol: "Missing-Part" Distillation & Residual-Alignment Study (`Qwen3-0.6B` + Gated `Gemma 4 E4B` Transfer)

> **Status:** **PRE-REGISTERED & AMENDED (ALL 8 REFEREE AMENDMENTS INTEGRATED BEFORE ANY GATE OR ARM RUNS).**
> No Gate A/B/C measurement, no Arm 1–10 training, and no evaluation on `fresh_exec_pass1_vault_1000` has been executed yet. All gates, pass bars, near-duplicate thresholds, pinned dataset revisions, Holm secondary corrections, arms, controls, primary metrics, and stop rules are fixed below.

---

## 1. Scientific Question & Four Definitions of the "Missing Part"

Previous experiments established that aligning a pretrained `Qwen3-0.6B` model to a cross-family **consensus** transfers the shared macro-structure `0.6B` largely already possesses (base `0.6B` scores `0.57–0.61` blind `r²_frob` on code; frozen-student MLP reaches `0.96` cosine) and yields null greedy `pass@1` gains across 27+ contrasts (`Exp 257–263`, Phase A, Phase B primary `Pooled 591 = +5.8 tasks, seed CI [-6.9, +18.5], item CI [-0.07, +2.00] pp, p = 0.070`).

This study tests whether supervising a pretrained student on **the missing part** — what strong teachers know that the frozen student cannot already predict or output — improves sample-efficient distillation and greedy problem solving (`pass@1`):

| # | Definition of "Missing Part" | Filter | Cross-Tokenizer? | Role |
|---|---|---|---|---|
| 1 | **Shared hidden leftover** | Cross-teacher agreement of $r_k = z_k - f_{\text{frozen}}(h_S)$ across `Gemma 4 31B`, `Llama 3.1 8B`, `Mistral 7B` | **Yes** | **Only row giving multi-family `JPL` consensus a distinct job** |
| 2 | **Output-relevant leftover (final layer only)** | Teacher final-layer residual projected through teacher's output head | **Yes** | Single-teacher final-layer output-filtered residual |
| 3 | **Hard tokens** | Tokens where $\log p_T(y_t) - \log p_S(y_t) > \tau^*$ (teacher confident, student not) | No | Output-level token-selective KD |
| 4 | **Failed problems** | Whole teacher-verified solutions written by **`Gemma 4 31B`** (`mlx-community/gemma-4-31b-it-4bit`, cross-family teacher) and verified inside the `bwrap` sandbox on problems `Base Qwen3-0.6B` fails | **Yes** | Cross-tokenizer output-level solution distillation |

---

## 2. Gates A, B, C (Zero Model Training — Hard Stop-Rule for Hidden-Side Arms)

All three gates run **before** any Arm 1–10 training and **never** touch `fresh_exec_pass1_vault_1000` (evaluated strictly on disjoint `scaleup_train_48000` slices, `fresh_code_val_500`, and `fresh_exec_dev_200`).

### Gate A — Cross-Teacher Agreement of Hidden Leftovers (By Depth `30 / 50 / 70 / 85%`)
- Fit frozen 2-fold OOF Ridge map $f_{\text{frozen}}(h_S) \to z_k$ from unmodified `Qwen3-0.6B` (`L8/L14/L19/L23`) to each rival teacher $k \in \{\text{Gemma 4 31B}, \text{Llama 3.1 8B}, \text{Mistral 7B}\}$ on `scaleup_train_48000[0:3000]` and compute OOF leftovers $r_k = z_k - f_{\text{frozen}}(h_S)$ on disjoint `scaleup_train_48000[3000:4000]`.
- Evaluate pairwise 2-fold OOF cross-teacher `r²_frob` and top-32 canonical correlation between rival teachers' leftovers (`r_31B`, `r_Llama`, `r_Mistral`) vs. **within-position shuffled leftovers**.
- **Pre-stated Gate A pass bar:** Mean cross-teacher leftover OOF `r²_frob >= 0.05`, with 95% item-bootstrap CI excluding `0` AND strictly above within-position shuffled, at $\ge 1$ depth.

### Gate B — Oracle Ceiling With Dimension-Matched Control (`L19` 70% & `L23` 85%, `5` Paired Seeds)
- Train identical affine next-token readout probes (through frozen `lm_head`, 5 seeds, same training subset) at both `L19` (`70%`) and `L23` (`85%`) from:
  1. `h_S` alone,
  2. `[h_S, r_shared]` (student state + 3-teacher GPA shared leftover),
  3. **`[h_S, r_within_pos_shuf]`** (dimension-matched control: exact same extra input dims, permuted across functions at the same checkpoint position).
- **Pre-stated Gate B pass bar:** `[h_S, r_shared]` beats **BOTH** `h_S` alone AND `[h_S, r_within_pos_shuf]` by **`<= -0.02` nats** with **dual 95% CIs** (5-seed `df=4` `t`-CI AND 10k item-bootstrap CI) excluding `0` at $\ge 1$ tested layer (`L19` or `L23`).

### Gate C — Hard-Token Audit, `tau*` Selection & Dev-200 Pass@1 Headroom *(Amendment 4)*
- On `fresh_code_val_500`: report exact fraction of tokens where $\log p_{\text{Qwen8B}}(y_t) - \log p_{\text{Qwen0.6B}}(y_t) > \tau$ for $\tau \in \{0.5, 1.0, 2.0\}$ and the exact share of the total `Qwen3-8B`–`Qwen3-0.6B` NLL gap those tokens carry.
- **Pre-stated `tau*` freeze rule *(Amendment 4)*:** Fix $\tau^* \in \{0.5, 1.0, 2.0\}$ from Gate C on `fresh_code_val_500` as the largest $\tau$ that still retains `>= 40%` of the total `Qwen3-8B`–`Qwen3-0.6B` NLL gap (if none retains `>= 40%`, use $\tau^* = 0.5$), and commit $\tau^*$ alongside `missing_part_gates_abc_report.json` **before** any Arm 3/4 run!
- On `fresh_exec_dev_200` (`200` executable pytest tasks, disjoint from vault): report `Qwen3-0.6B` vs. `Qwen3-8B` greedy `pass@1` inside the `bwrap` sandbox to establish exact solvable headroom before running Arms 1–10.

> **Hard Gate Stop-Rule:** **Skip hidden-side Arms 6, 7, 8, and 9 completely if EITHER Gate A OR Gate B fails its pass bar**, and publish the negative Gate A/B finding directly.

---

## 3. Never-Scored Executable Primary Benchmark, Power, Near-Duplicate Audit & Archival *(Amendments 1, 6, 7, 8)*

- **Pinned Upstream Source Revision *(Amendment 7)*:** `KodCode/KodCode-V1` pinned to exact HuggingFace git commit SHA **`97d81f0695ddd7c5c02bfe16436db9a17a4a21e5`** in both `build_scaleup_code_corpus.py` and `build_exec_pass1_vault.py`, and recorded in `scaleup_split_hashes.json` and `exec_vault_hashes.json`.
- **Primary Vault (`fresh_exec_pass1_vault_1000` — *Amendment 1*):** **`1,000`** executable Python algorithmic tasks (retaining the initial `250`-task subset explicitly tagged via `in_initial_250: true` for audit traceability!) with verified `pytest` suites, **strictly disjoint** (by `question_id`, non-generic `def` name, and 13-grams) from `scaleup_train_48000`, `fresh_code_val_500`, `fresh_code_vault_1000`, `HumanEval (164)`, `MBPP Sanitized (427)`, `Exp 258 (2,400)`, and `Pillar 2 RL (500)`.
- **Dev Split (`fresh_exec_dev_200` — *Amendment 1*):** **`200`** disjoint executable tasks used strictly for Gate C headroom measurement, equalized per-arm LR tuning, and **"Best of Arms 2–5" selection** *(Amendment 2)*.
- **Statistical Power Line *(Amendment 1)*:** With per-item SD `0.125–0.20` and `5` paired seeds, `n = 250` detects `2.2–3.5 pp`; enlarging to **`n = 1,000` detects `1.1–1.8 pp`** (80% power, two-sided `α = 0.05`).
- **Real OS Sandbox Verification *(Amendment 8)*:** Every single task's canonical solution in `fresh_exec_pass1_vault_1000` (`1,000/1,000`) and `fresh_exec_dev_200` (`200/200`) is verified to pass its unit-test suite inside the **`bwrap --unshare-all` + `prlimit`** OS sandbox (unshared network/mount/pid/ipc, read-only system dirs, tmpfs workspace, memory/CPU caps, cryptographic pass sentinel) prior to inclusion.
- **Near-Duplicate Audit Against `scaleup_train_48000` *(Amendment 6)*:**
  - For **every** candidate task in `fresh_exec_pass1_vault_1000` and `fresh_exec_dev_200`, compute:
    1. Highest **token-Jaccard similarity** (over normalized word tokens of prompt + code) to any item in `scaleup_train_48000`, AND
    2. Highest **normalized edit similarity** (`SequenceMatcher.ratio()`, evaluated over the top-20 Jaccard neighbors in `scaleup_train_48000`).
  - **Pre-stated drop threshold:** Any candidate with **`max_token_jaccard >= 0.50` OR `max_norm_edit_sim >= 0.60`** is dropped prior to finalizing the `1,000` vault and `200` dev tasks.
  - The full audit distribution (`max`, `p99`, `p95`, `median`, `mean`, and per-task maxima) is committed in `v4_reasoning_unlock/exec_vault_neardup_audit.json` alongside `exec_vault_hashes.json` **before** scoring.
- **Archival Location *(Amendment 7)*:** Benchmark JSONL files are stored locally under the private experiment workspace (`exp268_pillar3_scaleup/data/`) during active runs (not pushed raw into Git to keep the repo lightweight and `< 2 MB`), and will be archived as an immutable dataset bundle (Zenodo / HuggingFace release linked in the v4 paper README) upon v4 publication; exact bit-level reproduction is guaranteed immediately from the committed `KodCode/KodCode-V1` commit SHA `97d81f0695ddd7c5c02bfe16436db9a17a4a21e5`, deterministic `build_exec_pass1_vault.py`, and committed SHA-256 hashes in `v4_reasoning_unlock/exec_vault_hashes.json`.
- **Mandatory Scope Line:** `Qwen3-0.6B` student (with `Qwen3-1.7B` size control in Arm 10c); training data and executable test vault drawn from disjoint, near-duplicate-filtered splits of `KodCode/KodCode-V1` (`97d81f06…`); secondary cross-source sanity check on `HumanEval (164)` & `MBPP Test (257)` reported strictly as repeatedly evaluated sets.

---

## 4. Experimental Arms (Pretrained `Qwen3-0.6B`, Budgets `250 / 1k / 4k / 16k` Examples)

*(If Stage 0 shows no readout advantage and near-zero gradient agreement, run ONLY the **`1k`-example** primary slice first before committing compute to `250 / 4k / 16k`.)*

| Arm | Group | Description | Matched Control Role |
|---|---|---|---|
| **1** | Output | `base` (no training) | Untouched reference |
| **2** | Output | `uniform_distill` (standard uniform `Qwen3-8B` Top-64 forward KL + CE) | **Primary distillation comparator** |
| **3** | Output | `hard_token_distill` (supervise tokens with $\log p_T - \log p_S > \tau^*$, $\tau^*$ frozen from Gate C on `val_500`) | Must beat Arm `4` |
| **4** | Output | `random_token_distill` (exact same token selection rate $p(\tau^*)$ chosen uniformly at random) | Control for Arm `3` |
| **5** | Output | **`failed_problem_sft`** *(Amendment 5)*: whole solutions written by **`Gemma 4 31B`** (`mlx-community/gemma-4-31b-it-4bit`, cross-family teacher) and verified passing inside `bwrap` on training problems `Base Qwen3-0.6B` fails | Cross-tokenizer verified-solution distillation |
| **6** | Hidden *(gated by A & B)* | `shared_hidden_leftover` (align to 3-teacher GPA of $r_k = z_k - f_{\text{frozen}}(h_S)$) | Must beat Arm `7` |
| **7** | Hidden *(gated by A & B)* | `within_pos_shuf_leftover` (exact same update norm, leftover permuted within checkpoint position) | Control for Arm `6` |
| **8** | Hidden *(gated by A & B)* | `output_relevant_leftover_final` (final-layer teacher residual filtered through teacher's output head) | Final-layer output-projected residual |
| **9** | Combination *(gated by A & B)* | **`best_output_plus_arm6`** (dev-200-selected best of Arms `2–5` + Arm `6` shared hidden leftover) | **Primary `JPL` helper test (Rule 4)** |
| **10a** | Capacity | `zero_init_side_branch` trained with dev-200-selected best of Arms `2–5` | Added capacity |
| **10b** | Capacity | `param_matched_lora` (exact same trainable parameter count as `10a`, trained with best of `2–5`) | Parameter-matched control for `10a` |
| **10c** | Capacity | `qwen3_1_7b_next_size_up` (untouched & same best-of-`2–5` objective on `Qwen/Qwen3-1.7B`) | Next model size reference |

### Dev-Only Selection & Tuning Protocol *(Amendment 2)*
- Equalized 3-LR tuning for every arm (`seed 101`, `1k` budget) runs **exclusively on `fresh_exec_dev_200`**.
- **"Best of Arms 2–5"** (used to configure Arms `9`, `10a`, `10b`, and `10c`) is selected **strictly on `fresh_exec_dev_200` (`seed 101`, `1k` budget)** and committed to `v4_reasoning_unlock/missing_part_dev200_selection.json` **before** any model ever scores `fresh_exec_pass1_vault_1000`.

---

## 5. Pre-Registered Primary Question, Holm-Corrected Secondary Tests & Decision Rules *(Amendment 3)*

- **Primary Benchmark & Budget:** Greedy `pass@1` on `fresh_exec_pass1_vault_1000` (`bwrap` sandbox) at the **`1,000`-example** budget across **5 paired seeds (`101..105`)**.
- **Single Statistical Bar:** Both the **5-seed paired 95% `t`-CI (`df = 4`)** AND the **10,000-resample 1,000-task paired item-bootstrap 95% CI** must exclude `0`.
- **PRIMARY QUESTION = Rule 4 (Unadjusted `α = 0.05`, Dual 95% CIs):**
  - **Rule 4 (`JPL` adds something):** Claim that `JPL` shared-leftover alignment adds value over output distillation **ONLY IF Arm `9` (`best_output_plus_arm6`) beats the dev-selected best output arm (`2–5`) alone** (and, if that passes, beats a matched `best_output_plus_arm7` within-position-shuffled control) with dual 95% CIs excluding `0`. Otherwise explicitly record that hidden-leftover alignment does not improve over output distillation.
- **SECONDARY TESTS = Rules 1, 2, 3, and 5 (Holm-Bonferroni Family-Wise Correction Across All Secondary Contrasts — *Amendment 3*):**
  - Compute two-sided item-bootstrap `p`-values across the family of secondary tests (Rules `1, 2, 3, 5`) and apply **Holm-Bonferroni step-down correction** (`FWER <= 0.05`) in addition to requiring the 5-seed paired 95% CI to exclude `0`:
    - **Rule 1:** Each active arm compared against **Arm `2` (`uniform_distill`)**.
    - **Rule 2:** **Arm `3` (`hard_token_distill`)** beats **Arm `4` (`random_token_distill`)** (and Arm `2`).
    - **Rule 3:** **Arm `6` (`shared_hidden_leftover`)** beats **Arm `7` (`within_pos_shuf_leftover`)**.
    - **Rule 5:** **Arm `10a` (`zero_init_side_branch`)** beats **Arm `10b` (`param_matched_lora`)**.

---

## 6. Deviations *(Frozen After First `fresh_exec_pass1_vault_1000` Score)*

- **2026-11-28 (Pre-Gate, Pre-Scoring Amendment — Zero Gates or Arms Run):**
  1. Added **Arm `5b` (`failed_problem_sft_qwen8b`)**: whole solutions written by **`Qwen/Qwen3-8B`** (same teacher as Arm `2`, verified passing inside `bwrap`) on training problems `Base Qwen3-0.6B` fails, separating teacher scale (`Gemma 4 31B` in Arm `5a` vs. `Qwen3-8B` in Arm `5b`) from method (`failed-problem SFT` vs. `uniform logit KD` in Arm `2`).
  2. Confirmed strict two-phase execution gate: run **Gates A, B, and C ONLY**, commit `missing_part_gates_abc_report.json` (and frozen `tau*`), and **STOP** for review before training any Arm `1–10`.
  3. Confirmed benchmark release commitment: `fresh_exec_pass1_vault_1000.jsonl` (`~550 KB` gzipped) and `fresh_exec_dev_200.jsonl` (`~110 KB` gzipped) will be released alongside the results so the committed SHA-256 hashes (`c1a9a2c7…`, `bf903f72…`) can be independently verified.
- **2026-11-28 (Post-Hoc Diagnostic Logged — Eval/Diagnostic Only, No New Training Arms):**
  - Added `scripts/run_exp257_cancellation_diagnostic_cuda.py` to test whether Exp 257 (`recipe_rigorous.py`) LoRA adapters in blocks `15–20` (which receive zero geometry gradient and only KL-anchor gradient) cancel or repair upstream alignment at `L8/L14`: retrains `true_stratified_r3` and `shuffle_within_domain` (seeds `101–105`, unchanged recipe), saves unmerged adapters, evaluates **(a) all on (`L2–20`)**, **(b) blocks `15–20` zeroed**, and **(c) blocks `2–14` zeroed** in canonical FP32 (`held_gut`, `WikiText-2`, `dev_code`, and held-out token KL from Base), and logs per-block geometry gradient norm before/after PCGrad projection (`share removed`). Distinct from Stage 0 (which evaluates frozen-state readout, teacher-KL prediction, code gradient cosine, and inference subspace ablation on KodCode `L14/L19/L23` and does not cover Exp 257 adapter-block ablation or per-block PCGrad norm logging).
  - Added eval-only follow-up `scripts/eval_exp257_cancellation_temp_and_entropy_cuda.py` on the exact same saved adapters (logged before inspecting `shuffle_within_domain`): 2-fold CV scalar temperature scaling (`T ∈ [0.80..1.40]`), fitted `T`, and mean predictive entropy across `base / (a) / (b) / (c)` on `held_gut`, `WikiText-2`, and `dev_code`; raw and temp-scaled 5-seed + 10k item-bootstrap contrasts (`true(b)−true(a)`, `true(b)−shuf(b)`, `true(c)−shuf(c)`, vs. `base`); explicit per-set call on `(b) = (a) = base`; and Rule 4 requiring `>= 4/5` same-sign seeds, `true(b) < shuf(b)`, AND survival after temperature scaling before calling any effect a cancelled alignment benefit.
  - **2026-11-28T15:43-08:00 (Eval-only addition to Exp 257 diagnostic, saved adapters, zero retraining):** Added condition `(b)` dose curves scaling blocks `2–14` adapters by `α ∈ {0.25, 0.5, 0.75, 1.0}` for both `true_stratified_r3` and `shuffle_within_domain` (all `5` seeds), reporting raw & `cv2` temp-scaled NLL and exact token KL from Base on `held_gut`, `WikiText-2`, and `dev_code`, plus interpolated `true − shuf` at **matched token KL** with 5-seed CI (controlling for `shuf`'s `~2.4×` higher token KL at `α = 1`).
- **2026-11-28T15:43-08:00 (Pre-Run Exploratory Plan — Isolating What Causes the Phase A Loss Gain; SUPERSEDES Section 2.2 Temperature Check; Loss Sets Only, Zero Pass@1 Runs, `fresh_exec_pass1_vault_1000` Strictly Closed):**
  - **Goal:** Identify which ingredient produces the replicated `Item 7` (`fb664a8`) Phase A loss gain (`pure_jpl_all4_mega_4d` vs. `pure_shuf_all4_mega_4d`: `WT2 -0.0071`, `code_eval -0.0102`, `held_myth -0.0400` after `cv2` temperature scaling, `5/5` seeds) and test whether it moves decisions in the domain where loss moved.
  - **Ground rules:** Same recipe (`blocks 2–27`, `60` steps, alignment-only, no CE loss), same All-4 data, same `5` seeds (`101..105`), same canonical FP32 evaluator, same `2`-fold CV temperature scaling; one ingredient changed per arm; **unmerged adapters saved for every arm and seed**; every contrast reported raw and scaled with both 5-seed `df = 4` 95% `t`-CI and 10k item bootstrap 95% CI.
  - **Text sets (all 6 reported in every table):** Primary = `held_myth` (`Odyssey + Phantastes`, `375` passages); Secondary = `code_eval` (`399` unseen functions); plus `wikitext2` (canonical `62` articles), `modern_study_written` (`eval_passages.jsonl` `items3_mech`, `400` study-written mechanism prose passages), `modern_natural_prose` (`RealTimeData/bbc_news_alltime` `2024-12`, `300` recent December 2024 BBC News natural modern prose articles, first `512` tokens each, SHA-256 `2f06cdd39d00adff…`), and `brand_new_unfamiliar` (`Exp 262b` `BRAND_NEW_MYTHS`, `40` original stories, SHA-256 `e70c9d1254cd43af…`).
  - **Recovery ratio & pre-stated bars:** `R_X = (X − base) / (true − base)` after `cv2` temperature scaling, with bootstrap CI (`R >= 0.8` recovers the gain; `R <= 0.2` does not; between is partial).
  - **Stage 1 (No new arms beyond Item 7/8; retrain Item 7 `true`, `shuf` and Item 8 `plain_ce_wt2_matched`, `plain_ce_norm054_matched` once saving unmerged adapters; 1 commit):**
    1. Dose curve `α ∈ {0.25, 0.5, 0.75, 1.0, 1.25}` for `true` and `shuf` (loss + exact token KL from base + Frobenius norm; compare at matched token KL and matched Frobenius norm).
    2. Adapter-group ablations (zero one group at a time AND keep only one group) across `blocks {2–8, 9–14, 15–19, 20–23, 24–27}`.
    3. Per-token `delta_t = log p_true(y_t) − log p_base(y_t)` (temperature-scaled) on `held_myth` and `code_eval`: 2-fold CV token-identity share; breakdowns by general-text frequency decile, domain-word ratio (canon vs. general frequency), first 64 tokens vs. later, word-initial vs. continuation, and capitalized names vs. rest.
    4. Comparison vs. Item 8 `plain_ce_norm054_matched`: correlation across `held_myth` token positions between alignment `delta_t` and plain-CE `delta_t`, plus side-by-side breakdowns; temperature-scaled losses for both Item 8 plain-CE arms across all 5 sets.
    5. Near-duplicate leak audit (13-gram and capitalized-name overlap) between All-4 training passages and each held set.
  - **Stage 2 — Tier 1 (8 one-ingredient arms × 5 seeds, saving unmerged adapters; 1 commit + STOP for review before Tier 2):**
    - `shuf_global_norm_matched` (global shuffle trained on up to a **`240`-step schedule** [steps `0..59` identical cosine schedule to `shuf`, then `lr_mul = 0.50` continuation] until Frobenius norm matches `true` on each seed; exact `hit_step` logged); `true_at_norm_037` (`true` stopped when Frobenius norm matches `shuf` on each seed); `shuf_within_canon` (targets permuted within `(canon, checkpoint position)`); `canon_mean_targets` and `passage_residual_targets` (computed in the true targets' single z-scored space and passed with re-normalization **OFF**, reporting per-depth between-`(canon, position)`-cell variance share); `single_teacher_best` (`mistral7b` — highest blind `r²` in `world_myth_5fam_blind_oof_report.json` [`0.526`], kept as registered); **`single_teacher_llama31_8b`** (promoted to Tier 1 because Llama 3.1 8B leads Mistral on code blind `r²` `0.63–0.69` vs. `0.40–0.56`); `lexical_targets` (TF-IDF of prefix up to checkpoint projected to 256 dims via truncated SVD and z-scored).
    - **Per-arm training diagnostics (Stage 1 & Stage 2 Tier 1):** Report pre-warm transition MLP fit (`cos` and `r²`) and training loss at `step 0` and `step 60` (plus final step if norm-matched) for every arm.
    - **`held_myth` reporting (every table in Stage 1 & Stage 2 Tier 1):** Report `Odyssey` and `Phantastes` separately alongside combined `held_myth`, report both with and without the 2 items having 13-gram hits (`held_myth_no_13gram`), and add **name-masked loss** (excluding capitalized-name tokens and all of their continuation subword pieces).
  - **Stage 2 — Tier 2 (ONLY after Tier 1 review):** remaining `single_teacher_<family>` (`qwen38_27b`, `inkling2_mini`, `gemma4_31b`), `random_update_norm_matched`, `map_frozen`, `depth_{30,50,70,85}_only`, `random_init_teacher`.
  - **Stage 3 (Continuation-selection decision test; 1 commit; item file SHA-256 committed BEFORE scoring any arm):**
    - Keep the 40 Exp 262b stories strictly as a loss-only set (`brand_new_unfamiliar`), NOT in the selection test.
    - Build fresh continuation-selection items (context `~128` tokens + 4 candidate continuations `~32` tokens matched within `±2` tokens: 1 true + 3 foils; two foil versions: **same-book/same-pool** and **different-canon**; scored by summed log-prob given context across `base`, `true`, `shuf`, every Tier 1 arm with `R >= 0.8`, and both Item 8 plain-CE arms, 5 seeds, paired item bootstrap vs. base & vs. shuffle): `1,000` held-myth items (Odyssey + Phantastes), **`>= 500` items from natural prose published after every model's training cutoff**, and **`>= 500` items from brand-new stories written to the Exp 262b procedure by a model outside the student, teacher, and blind sets**. Overlap-audit all against All-4 and all earlier items and commit SHA-256 hashes before scoring any arm.
- **2026-11-28T15:58-08:00 (Pre-Gate Report-Only Diagnostic Rows for Gates A & B — Zero Gates Run; Pass Bars Strictly Unchanged):**
  - **Gate A report-only rows:** Report per-teacher blind `r²` (`gemma4_31b`, `llama31_8b`, `mistral7b` individually + consensus) at each depth (`15/30/50/70/85%`) on the gate data alongside the registered Gate A leftover rows (`30/50/70/85%`), plus Gate A leftover agreement at **`15%`** (report-only).
  - **Gate B report-only rows:** Fit Gate B with **`[h_S, r_llama_only]`** right beside **`[h_S, r_shared]`** (identical dimension-matched control & 5 paired seeds) at the registered depths (`L19 70%` & `L23 85%`) **AND** report the same Gate B quantities (`[h_S, r_shared]`, `[h_S, r_within_pos_shuf]`, `[h_S, r_llama_only]`) at **`L4 (15%)` and `L8 (30%)`** as **report-only rows** (because shallow `15–30%` depth is where consensus beats the best single teacher on code, whereas `70–85%` is where consensus is weakest relative to Llama 3.1 8B). Registered Gate A (`30/50/70/85%`) and Gate B (`70/85%`, `[h_S, r_shared]`) pass bars and stop-rules remain strictly unchanged.
  - **Pre-stated Section 6 readings (locked pre-run; do NOT claim a JPL-specific result unless `true` beats `single_teacher_best` with dual CIs excluding `0`):**
    1. `shuf_global_norm_matched` recovers (`R >= 0.8`) → update size, not targets; stop.
    2. `canon_mean_targets` & `shuf_within_canon` recover; `passage_residual_targets` does not → domain-level transfer (kind of text).
    3. `passage_residual_targets` recovers; `canon_mean_targets` does not → passage-level transfer.
    4. `lexical_targets` recovers → word content suffices; no teacher computation needed.
    5. `single_teacher_best` recovers → one model suffices; consensus is not what matters.
    6. `true` beats `single_teacher_best` with dual CIs excluding `0` → consensus adds something (JPL-specific finding).
    7. High token-identity share & high correlation with plain CE → weak ordinary training on canon vocabulary.
    8. Same-book-foil accuracy rises vs. shuffle → transfer changes decisions needing passage content.
    9. Only different-canon-foil accuracy rises → transfer changes domain recognition only.
    10. Gain vanishes on brand-new stories → depends on text the models already know.
- **2026-11-28 (Pre-Run Anchor-Placement Amendment for Arms 6–9 & Any Later Hidden-Target + Anchor Arm — Zero Gates or Arms Trained Yet):**
  - **KL anchor placement:** For Arms `6–9` (if Gates A & B pass) and any later arm combining a hidden-state target with a KL anchor, the KL anchor is computed **strictly on untaught rows only (keep + replay on disjoint general prose/code rows outside the taught batch, NEVER on the taught rows)**, with anchor weight **`λ = 0.3`** (matching the proven zero-forgetting sweet spot in `copy-correct-rewrite`).
  - **No anchor-only adapters:** Every trainable adapter layer MUST sit at or below the highest hidden-target layer (or receive an explicit task/output objective); **no adapter layer may receive KL-anchor-only gradient.**
- **2026-11-28T15:30-08:00 (Pre-Run Telepathy & Arm 5c Amendment — Zero Gates or Arms Run; `fresh_exec_pass1_vault_1000` Strictly Unopened; Rule 4 Remains Primary Question):**
  - **Interaction with existing registered rules (explicitly flagged, zero silent conflict resolution):**
    - Existing **Hard Gate Stop-Rule** (Section 2: skip hidden-side Arms `6, 7, 8, 9` if EITHER Gate A OR Gate B fails) stands unchanged. New **Gate D** gates only the new telepathy Arms `11, 13, 14` and requires Gate A (not Gate B, since Gate B uses an affine late-layer probe rather than a nonlinear `35%→100%` corrector). If Gate B fails and Arm `9` is skipped, Rule `7` reports `"not estimable"`.
    - Existing **Addition 5** (untaught-row KL anchor at `λ = 0.3`, zero anchor-only adapters) governs hidden-target + anchor arms (`6–9`, `14`), while new output-only **Arm `5c`** follows `copy-correct-rewrite` eq. 1 (`L = CE + 0.3 * KL(original || trained)` on the reply) and telepathy **Arms `11–14`** follow `copy-correct-rewrite` keep + replay (`λ = 0.3` on untaught rows).
  - **New Output Arm `5c` (`failed_problem_sft_shortest_kl03`):**
    - Uses Arm `5` rows, keeping for each problem the **shortest verified solution** (sampling `K = 4` candidate solutions per problem at `T = 0.7`, exact `K` and acceptance rate logged in the build manifest), trained with `L = CE + 0.3 * KL(original student || trained student)`.
    - Arms `5` (`5a`) and `5b` are unchanged. `"Best of Arms 2–5"` (selected strictly on `fresh_exec_dev_200`, seed `101`, `1k` budget) now includes **`5b` and `5c`**.
    - *Scope note:* This recipe was established on `Gemma 4 E2B` and `Qwen3-1.7B` in `copy-correct-rewrite`, not on `Qwen3-0.6B`.
  - **New Gate `D` (Corrector Live Edge — Runs ONLY If Gate A Passes; Independent STOP Gate):**
    - Fits three output-trained state correctors with `Qwen3-0.6B` frozen, using the `copy-correct-rewrite` gated-MLP form (reading `50%` and `65%` depth plus the student's `35%` write-layer state, writing a gated correction at `35%` and every layer above) and eq. 3 loss (`CE_corrected` on verified training solutions + size penalty `0.03 * ||Δ||` + do-no-harm term `0.5 * H`), across `5` paired seeds (`101..105`), with **identical parameter count** (exact count logged before running):
      - `C_J`: side input = `r_shared` (3-teacher shared leftover) at the latest AST checkpoint `<= t`, carried forward.
      - `C_S`: side input = student's own hidden states at the same depths, dimension-matched.
      - `C_shuf`: side input = within-position shuffled `r_shared` (same permutation control as Arm `7`).
    - **Pass bar:** `C_J` beats **BOTH** `C_S` and `C_shuf` by `<= -0.02` nats on `fresh_code_val_500` (corrector attached), with BOTH 5-seed `df = 4` 95% `t`-CI AND 10k item-bootstrap 95% CI excluding `0`.
    - **Hard stop-rule:** If Gate D fails, skip Arms `11, 13, and 14` and publish the negative. Commit `missing_part_gate_d_report.json` and **STOP for review** before training any telepathy arm.
  - **New Telepathy & Compute-Matched Arms (`11–15`; same LoRA config, steps, data order, `1k` primary budget, and seeds `101..105` as Arm `9`; LoRA ONLY at evaluation — no teacher and no corrector):**
    - **Arm `11` (`telepathy_shared_leftover`):** dev-selected best output objective (`2–5c`) + KL toward the `C_J`-corrected student.
    - **Arm `12` (`telepathy_self`):** identical with `C_S` *(mandatory self-corrector control)*.
    - **Arm `13` (`telepathy_within_pos_shuf`):** identical with `C_shuf`.
    - **Arm `14` (`telepathy_plus_hidden`):** Arm `11` + a hidden loss pulling the LoRA student's states at the write layers toward the `C_J`-corrected states (hidden-loss weight selected from a 3-value grid strictly on `fresh_exec_dev_200`, seed `101`).
    - **Arm `15` (`best_output_compute_matched`):** dev-selected best of `2–5c` with extra training steps matching corrector fit + teaching overhead.
  - **Parity Rules:**
    - Corrector fit rows are strictly a **subset of the `1,000`-example budget** (zero extra supervised text).
    - Teacher states are extracted once.
    - **Declared teaching-sample policy (identical across Arms `11–14`):** Teaching uses reference verified solutions PLUS one frozen base-student sample per row generated before training (logged in the parity manifest).
  - **Decision Rules (`6–10`, tested ONLY if Gates A and D pass; Rule `4` stays Primary; same metric, `1k` budget, 5 seeds, and dual-CI bars as Rule `4`):**
    - **Rule `6` (Second Question, `α = 0.05`):** Claim JPL adds something through the corrector ONLY IF **Arm `11` beats BOTH Arm `12` (`telepathy_self`) AND Arm `13` (`telepathy_within_pos_shuf`)** with dual 95% CIs excluding `0`.
    - **Secondary (Holm-Bonferroni corrected):**
      - **Rule `7` (Delivery):** Arm `11` vs. Arm `9`. *(If Gate B failed and Arm `9` was skipped, report `"not estimable"`.)*
      - **Rule `8` (Interaction):** `(Arm 11 − Arm 12) − (Arm 9 − best_output) > 0` (10k paired item bootstrap + 5-seed CI).
      - **Rule `9` (Corrector form alone):** Arm `12` vs. `best_output`, and Arm `12` vs. Arm `15` (`best_output_compute_matched`).
      - **Rule `10` (Hidden + output together):** Arm `14` vs. Arm `11`.
  - **Diagnostics (logged, no decision):** Cosine between hidden-loss and output-loss gradients every 50 steps in Arm `9` and Arm `14`; live edge and kept share (`LoRA-only edge / live edge`) for `C_J` and `C_S`.
  - **Mandatory 4-Way Rule `4` × Rule `6` Outcome Classification:**
    - `Rule 4 fails, Rule 6 passes` → *"the corrector supplied the missing part"*
    - `Rule 4 passes, Rule 6 passes` → *"the JPL helps either way"* (report Rule `7`)
    - `Both fail, Rule 9 passes` → *"the corrector's form helps; the JPL adds nothing by either route"*
    - `All fail` → *"neither helps"*
- **2026-11-28 (Exploratory Zero-Gradient Direct Weight Edits & Base Failure Census Logged Pre-Run — `fresh_exec_dev_200` Screen Only, `fresh_exec_pass1_vault_1000` Strictly Untouched):**
  - Added `scripts/run_exploratory_weight_edits_e1_e2_e3_cuda.py`:
    - **E1 (Closed-form ROME/MEMIT JPL edit):** `dW = dH K^T (K K^T + lam * C)^-1` on `down_proj` of block 8, block 14, then both (sequential L8→L14), with `K` at Exp 257's 1,200 fit passages, `dH = (z_star - z_cur) @ V_q.T`, `C` on `>= 100k` general-text tokens (WikiText-2 train + KodCode train), `lam` chosen from 5 log-spaced values via 2-fold fit-set OOF `r²` only; arms `true` (deterministic), `shuffle_within_domain` (5 seeds), `random_dw_matched` (5 seeds, exact per-matrix Frobenius norm); no KL anchor, no PCGrad, no `l_perp`; screened on `fresh_exec_dev_200` + blind `r²` + FP32 NLLs/KL.
    - **E2 (Failure census on Base `Qwen3-0.6B`):** Classifies every failure on `HumanEval (164)`, `MBPP test (257)`, `dev MBPP (170)`, and `Proc 41–80 (200)` into `repetition_loop`, `token_limit_hit`, `syntax_or_format_error`, or `runs_but_wrong` with counts and 5 examples each.
    - **E3 (Conditional rank-1 projection edit `W <- (I - v v^T) W`):** Only if E2 shows a failure class `> 30%`, estimates `v = unit(mean(h_fail) - mean(h_pass))` per block strictly on practice items (`rl_train_tasks_500[:300]`), edits `down_proj` of the top-2 separation blocks vs. 5-seed random unit direction, screened on `fresh_exec_dev_200` only (to be declared as an arm before opening the 1,000-task vault ONLY if it clears the `dev_200` screen).
- **2026-11-28T16:43-08:00 (Pre-Run Report-Only Cross-Depth Gate B / Gate D Additions, Gate Depth Note & Stage 3 Sentence-Boundary/Base-Check Rules — Zero Gates or Stage 3 Runs Executed; Registered Bars Strictly Unchanged):**
  - **Gate B report-only cross-depth rows (logged pre-run; registered Gate B pass bar on same-depth `70%`/`85%` strictly unchanged):** Keep student state at `L19` (`70%`) and `L23` (`85%`), and append the shallow shared leftover from `30%` and `50%` depths as extra input:
    - `[h_S(L19), r_shared(30%)]`, `[h_S(L19), r_shared(50%)]`, `[h_S(L23), r_shared(30%)]`, `[h_S(L23), r_shared(50%)]`
    - Each paired with its dimension-matched within-position shuffle, PLUS the identical 4 cross-depth rows and within-position shuffles for `r_llama_only` (`[h_S(L19/L23), r_llama_only(30%/50%)]`).
    - *Reason:* Consensus beats a single teacher at `15–30%` and trails at `70–85%` on code (`exp267_code_5fam_6depth_report.json`), and Jung-related readouts in the paper peak at `30–50%`.
  - **Gate D report-only cross-depth side inputs (logged pre-run; Gate D remains gated behind Gate A/B/C review):** Allow the corrector's side input to come from the `30%` and `50%` leftovers as well as `70%`/`85%`, reporting the live edge for each depth separately.
  - **Gate review note (mechanical depth choice & *Plato's Key*):** Beside the report-only `15%` and `30%` gate rows, note that *Plato's Key* (Cheng, Liu, Yau & Ré, Hazy Research, 25 Nov 2026) finds functional transfer peaking at `22–38%` depth and similarity-based layer choice giving about a tenth of that. Record explicitly that `70%`/`85%` gate depths were chosen for a mechanical reason — the Gate B affine readout passes through the frozen `lm_head` — **not** because any Jung-related signal peaks there (paper depth peaks: actor-intent readout `50%` [Sec. 4.8], published consensus `C5` `30%`, `HOUSE_PERP` `40–60%`, archetype discrimination margins `30%` on myth [`0.148` vs. `0.107–0.119` at `50–85%`] and `30–50%` on causal [`0.196` and `0.161`, falling to `0.110` at `85%`] in `formal_logic_and_jung_5fam_report.json`).
  - **Stage 3 item-construction & manifest rules (pre-hash, before any trained arm is scored):** Every Stage 3 context ends at a sentence boundary and all 4 candidates (1 true + 3 foils per foil level) start at a sentence start (first `32 ± 2` tokens from that sentence start). Report base `Qwen3-0.6B` accuracy per foil level in the manifest **before** scoring any trained arm; flag any level with base accuracy `> 90%` or `< 30%` as `uninformative` and do **not** rebuild after seeing trained-arm scores. Disclose in the manifest that `anthropic/claude-fable-5-2` is the same model as the external referee for this project, that the referee does not see or select the stories, that results are reported split by author, and list each author's story word-length range. Deduplicate the 10-day post-cutoff `set_5a` window by event as well as text (drop wire/near-duplicate 13-gram/8-gram and title/entity overlap across outlets; forbid `same_domain`/`other_domain` foils sharing the item's main named entities; report dropped counts and final count per outlet), and add a per-model release-vs-text-date exposure matrix (using verified HuggingFace `createdAt` dates as an upper bound on training cutoff) for every Stage 3 held set.
- **2026-11-28T16:50-08:00 (Pre-Run Tier 1 Promotion of Single-Depth & Shallow Single-Teacher Arms in Phase A Isolation Plan — Zero Stage 1 or Tier 1 Runs Executed Yet; Untaught-Row Anchor Rule Preserved):**
  - Promoted from Tier 2 into **Tier 1** (`60` steps, `5` paired seeds `101..105` each; pure alignment arms use no anchor; any later arm combining a hidden target with an anchor preserves the untaught-row `λ = 0.3` anchor rule):
    1. `depth_30_only` (All-4 5-family GCCA target at `30%` = block `8` of `28` only)
    2. `depth_50_only` (All-4 5-family GCCA target at `50%` = block `14` of `28` only)
    3. `depth_70_only` (All-4 5-family GCCA target at `70%` = block `19` of `28` only)
    4. `depth_85_only` (All-4 5-family GCCA target at `85%` = block `23` of `28` only)
    5. `depth_22_only` (new: All-4 5-family GCCA target at `22%` = block `6` of `28`, extracted on the exact same All-4 passages with the identical 5-family pipeline — or labeled World Myth only if restricted)
    6. `depth_30_only_single_teacher_best` (`single_teacher_best` = `mistral7b` target at `30%` = block `8` only — consensus vs. single teacher at shallow depth)
  - **Required metrics reported for each arm:** recovery ratio `R` on every `held_myth` view and on `code_eval`, update Frobenius norm, token KL from base, and **loss change per unit of token KL** (benefit per unit of output shift, raw and `cv2`).
  - **Pre-stated depth reading:**
    - `depth_30_only R >= 0.8` and `depth_85_only R <= 0.2` → **shallow-depth effect** (move report-only gate rows and corrector input to `30%`).
    - `depth_85_only R >= 0.8` and `depth_30_only R <= 0.2` → **deep-layer effect**.
    - All four partial → **depths contribute additively**.
- **2026-11-29T06:20-08:00 (Dated Pre-Run Amendment — Trained `L2..8`-Only Arms Motivated by Stage 1 Keep-Only-One Preview; Zero Trained `L2..8`-Only Runs Executed Yet):**
  - **Motivation (explicit provenance):** In the patched Phase A Stage 1 live preview (`s=101..105`), keeping only block group `G1_L2_8` (`L2..8`) active at evaluation time on the full-stack (`L2..27`) trained `pure_jpl_all4_mega_4d` adapter yielded a lower `held_myth` `cv2` NLL (`~3.651–3.654`) than leaving all layers active (`~3.657–3.662`). Because `"adapters in L2..8 only"` is strictly a **hypothesis from a post-training keep-only-one ablation**, it cannot be claimed without training adapters restricted to `L2..8` from scratch.
  - **Amended Arms (2 arms × `5` paired seeds `101..105`; identical All-4 `mega_4d` data, `60` steps, alignment-only, no CE loss, same learning rate/rank/seed schedule and canonical FP32 evaluator as Stage 1 / Tier 1; unmerged adapters saved):**
    1. **`true_L2_8_only`:** Trainable LoRA adapters placed **strictly in blocks `2..8`** (`7` layers; blocks `9..27` frozen/unadapted), trained against the identical All-4 5-family `mega_4d` target (note: alignment targets at `30%` [`L8`] and downstream depths are computed through the frozen upper trunk so `L2..8` receives gradients from all target depths identically to how `L2..8` receives gradients in the full-stack recipe; report `L2..8`-only with `mega_4d` target AND separately note interaction with `depth_30_only`).
    2. **`shuf_L2_8_only`:** Identical `L2..8`-only adapter architecture and training schedule against the shuffled targets (5 paired seeds `101..105`).
  - **Required reporting & stop discipline:** Evaluated across all 13 Stage 1 views (`held_myth` views, `wikitext2`, `code_eval`, `modern_study_written`, `modern_natural_prose`, `brand_new_unfamiliar`), reporting raw & `cv2` NLL, Frobenius norm, token KL from base, gain per unit of `wikitext2` cost, recovery ratio `R` relative to Stage 1 `pure_jpl_all4_mega_4d`, and paired dual 95% CIs (`5`-seed `t`-CI and 10k item bootstrap) vs. `base`, vs. `shuf_L2_8_only`, and vs. full-stack `pure_jpl_all4_mega_4d`. Logged here **before** running; does not alter Tier 1's registered 14 arms or the post-Tier-1 review stop.
- **2026-11-29T06:55-08:00 (Dated Pre-Run Exploratory Amendment — `ce_plus_jpl` and `ce_plus_shuf` on `d_all4`; Zero Runs Executed Yet; Queued Behind Phase A Tier 1):**
  - **Motivation & confirmed data parity:** Confirmed from `run_phase_a_isolation_stage1_cuda.py` that `plain_ce_all4_wt2_matched` and `plain_ce_all4_norm054_matched` train on **`d_all4`**, the exact same training passages as `pure_jpl_all4_mega_4d`.
  - **Amended Arms (`5` paired seeds `101..105`, exact same `d_all4` passages, same LoRA placement `blocks 2..27` `o_proj`/`down_proj`, `r = 16`, `alpha = 16`, same canonical FP32 13-view evaluator & `verify_lora_toggle_guard`, same cost accounting; unmerged adapters saved):**
    1. **`ce_plus_jpl`:** Joint plain CE loss + 4-depth All-4 5-family GCCA alignment loss with weights fixed in advance: $\mathcal{L} = 1.0 \cdot \mathcal{L}_{\text{CE}} + 0.40 \cdot \mathcal{L}_{\text{JPL, 4d}}$ (exact `jpl_w = 0.40` from Stage 1 `train_phase_a_and_save`).
    2. **`ce_plus_shuf`:** Identical joint loss with alignment targets replaced by shuffled targets ($\mathcal{L} = 1.0 \cdot \mathcal{L}_{\text{CE}} + 0.40 \cdot \mathcal{L}_{\text{JPL-shuf, 4d}}$), controlling for *"any auxiliary loss"*.
  - **Matched comparisons against `plain_ce` alone (both matchings reported on all 13 Stage 1 views with paired dual 95% CIs):**
    - **(a) Matched Frobenius norm (`*_norm054_matched`):** matched per-seed to `pure_jpl_all4_mega_4d` (`~0.54`, directly comparable to Stage 1 `plain_ce_all4_norm054_matched`).
    - **(b) Matched `wikitext2` cost (`*_wt2_matched`):** matched to `pure_jpl_all4_mega_4d`'s Stage 1 `wikitext2` `Δcv2` via seed-101 calibration strictly on `wikitext2` only (directly comparable to Stage 1 `plain_ce_all4_wt2_matched`).
  - **Pre-stated decision rule (locked pre-run):** Alignment adds information beyond the text **ONLY IF** `ce_plus_jpl` beats **plain CE alone** AND beats **`ce_plus_shuf`** on `held_myth` with **both** 5-seed paired `t`-CI and 10k item-bootstrap CI excluding `0`, **without a larger `wikitext2` or `code_eval` cost**.
  - **Explicit difference from earlier `Exp 260` (`exp260_ce_plus_gpa_gcca_summary.json`):** `Exp 260` trained on Python code (`exp258` 3-family `30/50/70%`, `1,596` / `250` functions) without Frobenius-norm or `wikitext2`-cost matching (where `plain_ce_full` beat `ce_plus_gpa_full` and `ce_plus_gcca_full` on both `dev_code` NLL `0.8749` vs. `0.8797/0.8830` and `wikitext2` `3.2322` vs. `3.2467/3.2487`). The present amendment tests `CE + JPL` directly on the **All-4 5-family 4-depth prose/myth corpus (`d_all4`)** where pure alignment showed a replicated held-out myth gain, adds strict **Frobenius-norm and `wikitext2`-cost matching** alongside `ce_plus_shuf`, and evaluates temperature-scaled `cv2` NLL across all 13 Stage 1 views.
- **2026-11-29T08:00-08:00 (Amended 2026-11-29T08:22-08:00 Pre-Run — Cross-Blind Weighted Consensus Study `phi4_mini <-> olmo3_7b`; Strictly Queued Behind Phase A Tier 1, Zero Runs Executed Before Tier 1):**
  - **Motivation:** In `exploratory_weighted_consensus_report.json` (`63cbab5`), inner-CV simplex weights were fitted on the outer train fold `(Z_tr, Y_tr)` of the *same* blind family whose held-out fold `Y_te` was scored; because the probability simplex contains every one-hot single teacher (`w_k = 1`), matching or beating the best single teacher is close to guaranteed in-class.
  - **Locked Decision Rule (`run_prereg_cross_blind_weighted_consensus_cpu.py`):**
    - *Primary endpoint:* **Ridge**, per-depth non-negative simplex weights (`w_k >= 0, sum_k w_k = 1`) fitted strictly on one blind family's outer train fold and **frozen**, contrast `cross_blind_weighted − best_single_teacher` (where `best_single_teacher` is selected by held-out score on that target blind family), 10,000-draw paired group-bootstrap 95% CI.
    - *Pass criterion:* A text set **passes ONLY IF** the primary Ridge contrast is strictly positive with 95% CI excluding `0` at **every depth** in **BOTH directions** (`phi4_mini -> olmo3_7b` AND `olmo3_7b -> phi4_mini`).
    - *Meaning of FAIL:* If a set fails (either direction or any depth fails), **the learned family weights are target-specific** (do not generalize across blind target families).
    - *Secondary endpoints (reported either way):* `cross_blind − same_blind` and `cross_blind − equal_gpa` (with 10k paired group-bootstrap 95% CIs, both directions and pooled), plus global cross-depth weights and rotation-only / per-axis-scale Procrustes maps.
  - **Two strictly separated parts (ONLY Part B may be called a replication in notes or paper):**
    - **(a) Same-data robustness check (NOT a replication; already inspected with inner-CV weights in `63cbab5`):** Prose Sec. 4.1 (`30% C5`, `30/50% C4`), World Myth (`15–90%`), and Code (`15–90%`).
    - **(b) Confirmatory replication sets (completely untouched by any prior weighting analysis):**
      1. `formal_logic` (`exp266`, 6 depths `15–90%`, `295` passage groups across 2 unseen works: Carroll *Symbolic Logic* `145` + Spinoza *Ethics* `150`; all 7 raw teacher/blind NPZs verified cached).
      2. `english_bible` (`exp265`, 6 depths `15–90%`, `269` passage groups across 3 unseen books: Deuteronomy `129` + Job `70` + Luke `70`; raw per-teacher NPZs were cleaned after initial packing and will be restored by re-running committed `extract_torah_bible_5fam_mlx.py` behind Tier 1).
      3. `hebrew_torah` (`exp265`, 6 depths `15–90%`, `129` non-overlapping 5-verse passage groups; restored by the same `extract_torah_bible_5fam_mlx.py` run; **pre-run caveat:** all `129` eval passages come from 1 unseen book [Deuteronomy], unlike multi-book `english_bible` and `formal_logic`).
  - **Queue position:** Strictly behind Phase A Tier 1.
- **2026-11-29T07:43-08:00 (Dated Exploratory Deviation Log — Commit `601030f`, Gap Fraction Teacher Scoring `run_exploratory_gap_fraction_mlx_and_cuda.py`):**
  - **What changed after seeing data:** After observing `gemma-4-31b-it-4bit`'s initial `held_myth` output (`cv2_qtok = 7.22873`, caused by `mlx_lm`'s `tok.encode()` omitting `bos_token_id` and by instruction-tuned logit calibration peaking at `T = 1.8` above the `1.40` cap), `run_exploratory_gap_fraction_mlx_and_cuda.py` was modified in `601030f` to (a) prepend `tok.bos_token_id` for MLX teachers (scoring strictly tokens `1..` of the passage text, excluding `bos -> tok_0`) and (b) widen teacher `T_GRID` from `0.80..1.40` to `0.80..2.20` (`+ [1.50, 1.60, 1.70, 1.80, 2.00, 2.20]`).
  - **Direction of effect on gap fractions:** Both changes can **only lower (or leave unchanged)** a teacher's `cv2` NLL, which can only **lower** `best_teacher_loss` and therefore **widen** the gap denominator `(student_base_loss − best_teacher_loss)`. Consequently, this deviation makes every student's reported gap fraction **smaller (more conservative)** if the best teacher selects `T > 1.40` or benefits from `<bos>`, and leaves it unchanged if the best teacher's optimal `T* <= 1.40`.
- **2026-11-29T08:12-08:00 (Dated Pre-Run Exploratory Amendment — Method Tests A & B; `EXPLORATORY_UNREGISTERED`, Locked Decision Rules Committed Before Execution; One Change Per Arm — NEVER Combine Test A and Test B):**
  - **Queue position:** Strictly **after** Stage 1 report, Phase A Stage 2 Tier 1, Output-KD control, and `ce_plus_jpl` / `ce_plus_shuf` are committed. **Exception:** Step **A0** is a deterministic CPU count on the training inputs (not a model outcome) and may run immediately after this commit.
  - **Common settings for every new trained arm:** `Qwen/Qwen3-0.6B`, blocks `2..27`, rank `16`, `o_proj + down_proj`, `60` steps, seeds `101..105`, both `true` and `shuffled`-target versions, adapters saved unmerged, `verify_lora_toggle_guard` verified on **every load**. Reported in Stage 1 unified table format across all five held sets (`held_myth` [all views], `code_eval`, `wikitext2`, `modern_study_written`, `modern_natural_prose`, `brand_new_unfamiliar`; raw `T1` and `cv2`), paired by seed with dual 95% CIs (`5`-seed `t`-CI and 10k item bootstrap), per-group Frobenius norms (`G1..G5`), AND evaluated at the exact per-seed dose `alpha` matching Stage 1 `pure_jpl_all4_mega_4d` Frobenius norm. Any pass is strictly a **candidate for pre-registered replication**, not a finding; all nulls are reported in full.
  - **TEST A — Where the loss reads (`run_exploratory_test_a0_read_position_census_cpu.py`, `run_exploratory_test_a1_segment_distance_cuda.py`, `run_exploratory_test_a2_random_read_positions_mlx_and_cuda.py`):**
    - *Hypothesis:* Because both recipes read only at `tr_pts` (segment ends via `boundary_token_indices`), the method has primarily been taught segment endings.
    - *A0 (CPU census, may run now):* Token census at `tr_pts` vs. all tokens on All-4 training set (and sub-corpora) and Exp 257 training set (1,200-passage `fit_idx` & full pool), by punctuation class (`period`, `comma`, `quote`, `dash`, `newline`, `other_punct`) plus `whitespace_only` and `alnum_word`.
    - *A1 (evaluation-only on saved Stage 1 `pure_jpl`/`pure_shuf`/`plain_ce_norm054` & Exp 257 `true`/`shuf` in `a_all_on` and `b_zero_L15_20`):* Segment each held set with the matching segmenter; compute signed distance `d` from every scored token to nearest segment-end token (`d = 0` is segment end, `d = +1` first token after); report `true − shuf` by bin (`d = 0`, `+1`, `-4..-1`, `+2..+4`, `5 <= |d| <= 8`, `|d| > 8`) and Concentration Ratio `CR = (share of total true − shuf gain inside |d| <= 4) / (share of scored tokens inside |d| <= 4)` with 10k group-bootstrap 95% CI.
    - *A2 (new training, runs ONLY if A1 passes):* Re-extract the 5 teachers at random word boundaries (same per-passage read count) on a stratified 1,200-passage All-4 subset; PCA (`d=256`) and GCCA projection matrices were NOT stored in `targets_all4_*.npz`, so they are refitted strictly on the 1,200-passage boundary states, frozen, and applied identically to both boundary and random states so the target space is unchanged. Train 4 arms (`boundary_true`, `boundary_shuf`, `random_true`, `random_shuf`, 5 seeds), evaluate Stage 1 views + matched norm + A1 concentration ratio + context-length profile `k = 1, 2, 4, 8, 16, 32, 64, full`.
    - *Locked Rules for A:*
      1. **A1 gate:** Supports hypothesis ONLY IF `CR >= 2.0` with 95% CI excluding `1.0` for `true − shuf` on `held_myth` (Stage 1) OR `held_gut_unseen_books` (Exp 257). **If not, stop Test A and record the null.**
      2. **A2 broadening:** Random arm's `CR <` boundary arm's `CR` (paired CI on difference excluding `0`) **AND** `< 50%` of random arm's full-context `true − shuf` is present at `k = 8`.
      3. **A2 gain:** Random `true − shuf` on `held_myth` beats boundary `true − shuf` (paired by seed, CI excluding `0`) with `wikitext2` and `code_eval` cost not larger.
  - **TEST B — The throwaway head (`run_exploratory_test_b_throwaway_head_cuda.py`):**
    - *Hypothesis:* `DiscardableTransitionMLP` (`LayerNorm, 1024->512, GELU, 512->256`; `658,176` weights/depth), prewarmed 250 steps and trained jointly with LoRA, absorbs part of the mismatch so the student learns less.
    - *B0 (diagnostic, current recipe, `true` arm, seeds `101..105`):* Save head after 250-step prewarm and at step 60; on `512` fixed All-4 passages strictly NOT drawn during prewarm or the `60` training steps for that seed, report per-depth alignment loss in `{prewarmed_head, final_head} × {adapters_off, adapters_on}` and `head_share = (loss[prewarmed, off] - loss[final, off]) / (loss[prewarmed, off] - loss[final, on])`.
    - *B1 (`head_frozen`, `true` & `shuf`, 5 seeds):* Same MLP, prewarmed 250 steps, then frozen for all 60 steps.
    - *B2 (`head_linear`, `true` & `shuf`, 5 seeds):* `LayerNorm(1024) + Linear(1024->256)` (`264,448` weights/depth), prewarmed 250 steps, trained jointly for 60 steps.
    - *Locked Rules for B:*
      1. **B0 verdict (recorded first before B1/B2):** Supports hypothesis if mean `head_share >= 0.5` across the 4 depths. Run B1 and B2 either way (cheap).
      2. **B1/B2 gain:** Variant's `true − shuf` on `held_myth` beats standard Stage 1 `true − shuf` at matched Frobenius norm (paired by seed, CI excluding `0`) with `wikitext2` and `code_eval` cost not larger.
      3. **Secondary mark (report either way):** At matched Frobenius norm, fraction of the `held_myth` gap between `pure_jpl_all4_mega_4d` and `plain_ce_all4_norm054_matched` closed by the variant (`>= 50%` is the level that would change the picture).
