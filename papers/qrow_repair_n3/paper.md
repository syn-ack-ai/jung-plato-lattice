# Surgical Q-Row Repair, Preferential Nullspace Intrusion, and the Rank-16 Tail-Cancellation Law Across Three Transformer Families

*Standalone Companion Manuscript (Paper 1 — Pretrained Repair Track) | Repository: `syn-ack-ai/jung-plato-lattice`, Branch: `exp256/zero-damage-shape-transfer` (Data/JSON Manifest `b81b80c`, Capstone `9f153af`) | **All 5 tables and quantitative claims across Sections 1–7 are backed 100% by committed JSON artifacts** (`zero_text_stored = True`, `TF32 = False`, `scripts/verify_repro.py` verified) | Published `v6` / Zenodo v3.0 manuscript in `paper/` remains untouched (`0` diffs).*

---

## Abstract

Pretrained language models frequently hold the correct answer inside intermediate representations yet fail to output it in a single forward pass. Across three distinct Transformer architectures—**Gemma-4-E2B-it** (chat-instruct, mixed 256/512 head dimensions, shared L13/L14 key-value projections, per-layer embeddings, logit softcap 30), **Mistral-7B-Instruct-v0.3** (chat-instruct, 32-layer global GQA, SentencePiece, no softcap), and **Qwen/Qwen3-8B-Base** (base model, 36-layer global GQA, QK-norm, BPE)—mid-depth out-of-fold probes recover candidate values at `0.94–1.00` accuracy (`PR = 14.5–18.2`, `pr_top64 = 12.4–16.2`) on tasks where single-pass output accuracy sits at `0.01–0.28`. We show why standard intervention shortcuts fail and establish a four-part surgical repair protocol verified on three seeds across all three model families (`9/9` guarded checkpoints):

1. **Exact $W_{OV}$ polarity selection & Q-row-only editing:** Unconditional static late-MLP and residual-stream projections fail catastrophically on full-reply held-out chat KL (`64×–14,032×` vs. Q-row editing in `Item KV14c`), and attention-mass head selection (`p_ei`) picks active anti-copiers (`L21H9`, `wov = -0.27`, capping oracle `table_rows_2` at `0.0031`). Selecting `5–8` heads via frozen $W_{OV}$ copy polarity (discovery screen `FG_SET_TOP6_WOV_L16_31` reaching `0.7594` oracle `table_rows_2`) and updating **only their query projection rows (`W_Q`, `~0.05–0.085%` of LM parameters)** beats 5-bar matched same-layer controls by `+51.3 pp` to `+60.7 pp` on `WEAK-8` and `+84.8 pp` to `+91.2 pp` on `table_rows_2` at `0.175×–0.632×` control held-out KL, while converging post-Choose answer geometry across families (`Item Herbst-JPL`, mutual-$k$NN `k = 10`, `Gemma L29 × Mistral L30`: `+0.1075` pooled `struct_pri`, `+0.2144` within-cell `V:T2`; `dolly_pri` prose late-band mean `+0.0001`, `+0.0012` at `G29×M30`).
2. **K-FAC pool hygiene & Preferential Nullspace Intrusion:** Small 64-prompt chat K-FAC pools silently overfit (`0.997×` stored penalty while held-out chat KL doubles `2.00×`); rebuilding on `1,024` curated prompts cuts drift `2.76×` (`1.89×` source × `1.47×` size). Balancing training frequencies fails to cure functional side effects (`Item M7-S3-Bal`: exact `0.0000` primary `V:S3` fix). Instead, unguarded Q-row updates leak **`47.8×–3,484×`** into unguarded functional curvature (`F_ret`, plus `20.0×` into orthogonal `F_gsm` on Mistral, exposing `6.25×` HumanEval and `12.74×` GSM8K KL blind spots).
3. **Curvature-only multi-domain protection:** Adding cheap (`1–4%` random-probe overhead) additive true-Fisher K-FAC blocks on disjoint prompts—with **zero task training** on returns, math, or code—achieves **`0/90` missed registered cost/stay-out bars across all 3/3 families** (Gemma `<= 5/10 pp` bars, Mistral `<= 5 pp`, Qwen3 `<= 2 pp`), cuts Mistral's GSM8K fp32 KL `2.62×` (`0.382×` vs. 3-seed `M7-T`), cross-transfers `-18.9%` to HumanEval KL (`0.811×`, zero code pool) with `0/6` real-world accuracy drops (`HumanEval-164 = 0.4187`, `GSM8K-200 = 0.5833`), and lowers held-out multi-turn `OASST2 KD` KL below unguarded builds (`0.927×–0.938×`).
4. **The Rank-16 Tail-Cancellation Law (`Item 3Fam-SVD-Capstone`):** Across all `9/9` guarded checkpoints (`3 families × 3 seeds × 5 ranks`), truncating to `r = 8` (`0.0020–0.0033%` LM parameters) triggers `TAIL_CANCELLATION_REQUIRED` in guarded curvature on **3/3 families** (`fp_ret = 173.3×` Gemma, `41.1×` Mistral, `17.3×` Qwen3) and breaks registered stay-out bars on **3/3 families** (`1` Gemma `10 pp` bar, `3/90` Qwen3 `2 pp` bars, `1/90` Mistral `5 pp` bar), explaining why scratch rank-8 LoRA loses (`Item M7-LoRA-r8`). Post-hoc SVD to **`r = 16`** (`0.0041–0.0066%` LM parameters, `7.8–20.9×` compression) restores **`0/90` missed registered stay-out bars across all 3/3 families**, matches or beats `FULL` on `V:S3` across 3/3 families (`+0.2` to `+10.0 pp`) and on `alias_chain:B` across both chat-instruct families (`+0.4` to `+2.5 pp`), while keeping held-out chat/prose/dialogue KL at `0.563–1.005× FULL` (and Mistral real-world `GSM8K` / `HumanEval` KL at `1.028× / 0.836× FULL`, i.e., `0.392× / 0.678×` 3-seed unguarded `M7-T`). A same-architecture zero-GPU spectral control across all 24 saved checkpoints (`Item 3Fam-SameArch-ER-CPU`, `b81b80c`) proves that the `2×` entropy effective-rank difference between Mistral (`31.95` unguarded -> `33.14` guarded, 3-seed `+3.71%`) and Qwen3/Gemma (`14.38 -> 14.65` [`+1.90%`]; `17.48 -> 18.34` [`+4.95%`]) is architectural rather than driven by guard count, directly explaining why `r = 16` captures `84.5–84.7%` of per-head energy (`98–99%` of `WEAK-8`) on Gemma and Qwen3 versus `72.3%` energy (`-5.65 pp` `WEAK-8`) on Mistral.

---

## 1. Introduction

> *The form is already there. Reaching it still costs work.*

When an autoregressive Transformer answers a structured lookup or lexical-scoping query incorrectly in a single forward pass, two radically different diagnoses are possible: either the model never represented the right value internally, or the internal representation is intact while late-layer routing fails to deliver it to the answer position. Across three distinct open-weight Transformer families, we document the second regime—a **hand-off gap**—and measure the exact geometric and statistical work required to repair it without collateral drift.

Earlier repair studies on small base models (`Qwen3-0.6B-Base`, `Gemma-4-E2B` base) left five critical questions open for realistic deployment:
1. Does the hand-off gap and surgical Q-row repair generalize across unrelated **7B–8B** architectures and **chat-instruct** templates, or is it an artifact of small models, shared KV layers, or logit softcaps?
2. Why edit attention query rows (`W_Q`) rather than late MLPs, residual directions, orthogonal rotations, or low-rank LoRA adapters?
3. Why does a repair that passes WikiText-2 (`dWT2 NLL <= 0.0001`) and local chat-KL checks still damage held-out function-return semantics (`V:S3`), `alias_chain:B`, or real-world `GSM8K`/`HumanEval` token distributions?
4. Can unguarded functional regressions be prevented **without training on target tasks**, using only local second-order curvature?
5. What is the true minimal rank of a safe, curvature-guarded Q-row repair?

This manuscript answers all five questions with committed 3-seed causal experiments, matched 5-bar same-layer controls, exact IEEE fp32 KL audits (`TF32 = False`, `ZERO_CONTROL = 0.0`), and sandboxed `HumanEval-164` / `GSM8K-200` safety gates at `HEAD = 9f153af`. All evaluations remain strictly open-book synthetic, zero-shot out-of-template (`Item V`), or real-world safety/retention gates; we never report synthetic lookup gains as general coding or reasoning benchmarks.

---

## 2. Experimental Setup, Hygiene, and Evaluation Protocol

### 2.1 Three-Family Architectural Lineup

To rule out single-family quirks (chat wrappers, RLHF, shared KV caches, per-layer embeddings, logit softcaps, QK-norm, and tokenizer families), we evaluate across three independent pretrained model families (Table 1).

| Property | **Gemma-4-E2B-it** | **Mistral-7B-Instruct-v0.3** | **Qwen/Qwen3-8B-Base** |
|---|---|---|---|
| Model ID | `google/gemma-4-E2B-it` | `mistralai/Mistral-7B-Instruct-v0.3` | `Qwen/Qwen3-8B-Base` |
| **Model Type & Prompt Scope** | **Chat-Instruct** (primary chat template + raw) | **Chat-Instruct** (primary chat template + raw) | **Base model** (raw/direct prompt form only) |
| LM Params (deduplicated) | `4,628,569,344` (`5.10B` total w/ multimodal) | `7,248,023,552` | `8,190,735,360` |
| Layers / Attention Topology | `35` layers; mixed sliding (`hd=256`) & global (`hd=512`), shared L13/L14 KV, PLE | `32` layers; standard global GQA (`32Q/8KV`, `hd=128`) | `36` layers; global GQA (`32Q/8KV`, `hd=128`), QK-norm |
| Logit Softcap / Tokenizer | Softcap `30.0` / SentencePiece | None / SentencePiece (`▁` = `29473`) | None / BPE |
| Flagship Head Set (`W_Q` only) | `UNION6` (6 heads: `L15H1, L24H3, L24H7, L27H7, L29H1, L29H5`) | `M7_WOV7` (7 heads: `L18H0, L19H8, L19H9, L20H28, L21H7, L24H6, L30H26`) | `Q8_WOV8` (8 heads: `L28H16, L29H6, L29H15, L29H17, L32H10, L33H8, L33H22, L33H28`) |
| Full `W_Q` Edit Params (% LM) | `3,932,160` (`0.0850%`) | `3,670,016` (`0.0506%`) | `4,194,304` (`0.0512%`) |
| Guarded Flagship Build | `W3-RetGuard mr100` (`25d260c`) | `M7-CodeMathRet mr50 mg100` (`ed9fe60`) | `Q8-RetGuard mr250` (`e711802`) |

> **Base vs. Instruct Caveat:** Throughout this manuscript, `Qwen/Qwen3-8B-Base` is explicitly labeled as a **base model** scored on raw/direct prompts (`prose50_raw`, `OASST2 kd_fresh_raw`), whereas `Gemma-4-E2B-it` and `Mistral-7B-Instruct-v0.3` are **chat-instruct models** scored on both primary (native chat template + answer stem prefill) and raw forms.

### 2.2 Evaluation Suites, Tokenizer Hygiene, and Statistical Discipline

- **In-Template Evaluation (`WEAK-8`, 1,280 items):** 8 cells covering 2-assignment tables (`table_rows_2`), key-value logs (`kv_log_2`), and Python/prose variable shadowing (`scope_V1:py_nocmt`, `scope_V2`). `Audit Part A` (`500/500` blind-solver gold check, `0` mismatches, `0` exact-prompt overlap) proved `100%` template and entity-pool reuse on `7/8` `WEAK-8` cells; we therefore strictly describe `WEAK-8` as **new items of trained task templates**, never out-of-distribution generalization.
- **Zero-Shot Out-of-Template Evaluation (`Item V`, `c8d55a1`, 7 cells × 160 = 1,120 items):** Strictly disjoint entity/variable pools and unseen surface templates: `V:T1` (value-before-name table), `V:T2` (8–10 row markdown table), `V:T3` (CSV + sentence query), `V:K1` (`set <name> to <d>` log), `V:S1` (nested function / loop scope shapes), `V:S2` (50/50 `global <var>` vs. no-global contrast), and `V:S3` (`assert <fn>() == ` function-return query).
- **Registered Cost & Stay-Out Bars (`30` cells/seed = `90` across 3 seeds; `12 c2:` families on Mistral/Qwen3, and `24 c2:` + `6 s3a:` `strong_6` on Gemma):** Including `c2:alias_chain:B` (cleanest held-out cell: no hint comment, `0.000` 8-gram overlap with training), `compute_inc` (`x = x + 1`), `instruction_override`, `latest_status`, `list_indexing`, `func_arg_binding`, `entity_in_box`, and `pronoun_reference` (curvature-guarded via `X_struct`). Cells near floor in the untouched model (e.g., Gemma `entity_in_box:B = 0.031`) are flagged uninformative and never counted as passed. Exact per-family registered tolerances:
  - **Gemma-4-E2B-it:** `<= 5 pp` on `strong_6` and `guard_8`, and `<= 10 pp` (`max_drop_bar = 0.10`) on `added_8` (`7/8` informative) and `stay_out_8` (`8/8` informative, including `c2:alias_chain:B`, untouched `0.7625`).
  - **Mistral-7B-Instruct-v0.3:** `<= 5 pp` across all 30 `c2:` cells (`<= 2 pp` reported alongside as a strict diagnostic bar).
  - **Qwen/Qwen3-8B-Base:** `<= 2 pp` (`tol = 0.02`) across all 30 `c2:` cells.
- **Tokenizer Hygiene Gate (SentencePiece `▁` Trap):** On `Mistral-7B-Instruct-v0.3`, digits tokenize with a leading SentencePiece space token (`"7" -> [29473 (▁), 29555 ('7')]`). Ending a prompt at `"Answer:"` without a trailing space puts primary probability mass on `29473`, concealing real errors under 10-digit-restricted scoring while breaking full-vocab top-1. Every Mistral script asserts exact concatenation parity (`encode(prompt + ans) == encode(prompt) + [ans_tid]`) and `P(29473) < 0.01` across all 14 `X_struct` cells and 100% of training items (`"Answer: "` for digit cells, `"Answer:"` for space-prefixed word families). Primary accuracy is always **full-vocabulary top-1** from fp32 logits.
- **Held-Out IEEE fp32 KL & Real-World Safety Gates:** All KL evaluations run in strict IEEE fp32 (`TF32 = False`) with `ZERO_CONTROL = 0.0` (exact zero KL and `1.0` token match for zero delta) on: (i) `chat50` / `prose50_raw` (50 prompts, first 32 and full 48 reply tokens, logging `id32`/`id48` or teacher-forced `tf_id48`); (ii) `OASST2 KD` (100 disjoint multi-turn dialogues, `chat_held_prompts.jsonl` `source_file_sha256` prefix `a69ca201`); and on Mistral, (iii) `HumanEval-164` (`24,276` response tokens; pass@1 evaluated in isolated `bwrap` subprocesses with 5s timeout, memory cap, and no network) and `GSM8K-200` (`45,314` response tokens; exact `Decimal` comparison, parse failures logged separately from truncations).
- **Uncertainty & Reproducibility Rules:** All 3-seed paired comparisons use `10,000`-rep item-paired bootstrap; a 95% CI excludes zero only if its bound lies beyond `0` by `> 1e-12` (eliminating `-1e-18` floating-point artifacts caught in `Item T`, `c09f4ba`). All runs enforce `zero_text_stored = True`, a `300.00 W` GPU power limit with 2-second watchdog (`0` events `> 400 W`), mandatory independent read-only subagent code review (`VERDICT: PASS`) + `--mode self_test`, and unpiped `scripts/verify_repro.py` verification (`ALL_REPRO_CHECKS_PASSED_OK`).

---

## 3. Form Exists, Readout Fails Across Three Families

Across all three architectures, untouched single-pass accuracy fails sharply on structured tables, key-value logs, and shadowing cells even while mid-layer representations encode the gold value cleanly:

- **Gemma-4-E2B-it (`c8d55a1`, `f20369b`, `Item KV14/KV14b`):** Untouched primary `WEAK-8 = 0.28`. On in-template `table_rows`, `90.3%` of untouched answers (`289/320`, committed in `f20369b`, report sha `a1f34405`) are digits absent from the table; moving the question adjacent to the table (`q_near`) rescues `recent` (`0.875`) while `not_recent` (`0.09`) picks the asked name's earliest value `85%` of the time (only `3.75%` last-row copying), showing name lookup works but occurrence selection fails. On `scope_V1:py_nocmt`, `99.4%` emit the shadowed inner value. On `scope_V2`, raw accuracy is `0.81–0.99` while primary chat-wrapped accuracy drops to `0.02–0.55`. Mechanistically (`Item KV14/KV14b`), `L14` global KV is strictly required for `V:T1` (`98.8%` vs. `31.2%` `L13`), and on `V:T2` primary, accuracy climbs at `L24` (`0.477`), is crushed by `L24–L28` MLPs (`0.140`), rescued at `L29` (`0.785`), and overwritten by `L30–L33` MLPs (`-33.5 pp`).
- **Mistral-7B-Instruct-v0.3 (`Item M7-G1`, `Item M7-G1b` `9873845`):** Untouched bulk primary `WEAK-8 = 0.1359` (`table_rows_2 = 0.0125` [`4/320`; `0.0094` = `3/320` in `M7-G1b`'s hook-harness baseline], `kv_log_nr = 0.0313`, `V:T1 = 0.0625`, `V:S1 = 0.2000`; `raw WEAK-8 = 0.4266`, `raw table_rows_2 = 0.0094`). Yet mid-depth residual states carry a rich, uncollapsed Form: on `V:T2`, `L12–L16` `pos_gold` participation ratio is `PR = 16.71–18.20` (`pr_top64 = 14.51–16.18`; `pos_gold_end = 14.54`), and on `table_rows_recent`, `h_ans` OOF accuracy reaches `0.850` at `L24` while spoken accuracy is `0.006`. Unlike Gemma, Mistral exhibits almost no late-MLP chat-wrapper crash on `V:T2` (`0.5375` untouched primary; `0.9292` after repair).
- **Qwen/Qwen3-8B-Base (`Item Q8-G1`, `0fe150d`):** Untouched base model solves Python/prose assignments (`0.99`) yet fails `WEAK-8 = 0.3289` (`table_rows_2 = 0.053`, `kv_log_2 = 0.103`, `V:T1 = 0.119`, `V:T2 = 0.075`, `V:S1 = 0.100`) while mid-depth source-token Form is intact at `L18` and `L22`: `val_at_gold = 1.000` across all 8 cells, `val_at_gold_end = 1.000` and `gold_vs_comp_auroc = 1.000` on all 6 in-template & scope cells (on unseen `V:T1`/`V:T2`, `val_at_gold_end = 0.231–0.625` and `auroc = 0.983–1.000`), pooled 3-format `pos_gold` `PR = 14.51–15.56` (`pr_top64 = 12.41–12.66`), and `h_ans` OOF reaches `0.844` at `L30`.

**Cross-family depth topology:** Functional Choose heads and post-Choose dampers replicate across all three architectures, with exact depth bands varying by architecture: Gemma `UNION6` spans `L15–L29` (`43–83%` of 35 layers, own-aim damper `L29H0`); Mistral `M7_WOV7` spans `L18–L24` (`56–75%` of 32 layers) plus high-gain late copier `L30H26` (`94%`, dampers `L19H10` and non-candidate `L30H24/27/28`); and Qwen3-8B-Base `Q8_WOV8` sits at `L28–L33` (`78–92%` of 36 layers, non-candidate dampers `L34H29, L35H24, L35H27`).

---

## 4. Why Surgical Q-Row Editing Beats Static Late-MLP Edits and Attention-Mass Selection

### 4.1 Unconditional Static Late-MLP and Residual Edits Fail the Chat-KL Gate (`Item KV14c`, `36b1e0a`)

In Gemma-4-E2B-it (`Item Y2-G`, `726f124`), `L30–L33` MLPs overwrite gold answers inside the chat wrapper (`-33.5 pp` on `V:T2` primary). To test whether late-MLP editing can match Q-row safety, `Item KV14c` (`exploratory_gemma4_e2b_it_item_kv14c_y2g_mlp_subspace_report.json`) tested OOS-fitted low-rank `W_down` projections, post-MLP subspace projections, and residual `Delta_chat` subtractions applied across all 32/48 reply tokens of `chat50` (matching how a weight edit behaves during generation).

| Intervention on Gemma `Y2-G` (`Item KV14c`, `36b1e0a`) | `chat50` fp32 KL32 | Ratio vs. Q-Row `Y2-G` | `id48` Exact Match |
|---|---:|---:|---:|
| **`Y2-G` Q-Row Baseline (`3.401e-5`)** | **`3.401e-5`** | **`1.0×`** | **`0.980`** |
| `MLP_POST_TR2C_r1` (rank-1 post-MLP projection) | `2.165e-3` | `63.7×` | `0.567` |
| `MLP_POST_T2R_r1` (rank-1 T2-fitted projection) | `2.203e-3` | `64.8×` | `0.507` |
| `STATIC_WDOWN_UNEMB_12` (zero-data `'1'/'2'` unemb proj) | `5.180e-3` | **`152.3×`** | `0.720` |
| `PROJ_DCHAT_L29_T2R_r1` (rank-1 residual proj) | `5.658e-3` | `166.4×` | `0.520` |
| `STATIC_WDOWN_UNEMB_D10` (10-digit unemb proj) | `8.202e-3` | `241.2×` | `0.533` |
| `SUB_DCHAT_L15_T2R` (residual chat-shift subtraction) | `3.133e-1` | `9,213.2×` | `0.000` |
| `STATIC_WDOWN_T2R_r2` (rank-2 static `W_down` proj) | `4.772e-1` | `14,032.1×` | `0.000` |
| `KO_L30_33_MLP` (full late-MLP knockout) | `8.107e-1` | `23,840.0×` | `0.000` |

Every static/unconditional MLP or residual intervention blew up full-reply `chat50` KL **`64×–14,032×`** (`152×` even for zero-data `UNEMB_12` capturing `0.10–0.16%` [`< 0.17%`] of `chat50` MLP energy across L30–L33) and collapsed `id48` from `0.980` to `0.000–0.720`. Mechanistically, unconditional MLP edits fire on every token, whereas Q-row edits (`W_Q`) are **input-gated through softmax attention** and remain near-silent on ordinary prose. *(Scope note: `KV14c` rules out unconditional/static projections; input-gated `W_gate`/`W_up` SwiGLU MLP training was not tested.)* `KV14c` also resolved `Y2-G`'s `-45.2 pp` `V:S1` drop as `98.5%` inner-shadowed overwrite by unedited `L29H1`—not an MLP prior.

### 4.2 Frozen $W_{OV}$ Copy Polarity Beats Attention-Mass (`p_ei`) Selection (`Item M7-G1b`, `9873845`)

Because Q-row-only editing freezes `W_OV = W_O W_V`, re-aiming a head onto `pos_gold` yields zero (or negative) gain unless its frozen `W_OV` maps value tokens positively onto the unembedding. On Mistral-7B-Instruct-v0.3 (`exploratory_mistral7b_it_item_m7_g1b_wov_ko_paradox_report.json`):
- **Attention-mass selection (`M7_CHOOSE6`: `L18H3, L19H8, L19H9, L20H17, L21H9, L22H6`):** Included active anti-copier `L21H9` (`wov = -0.27`) and near-silent decoys (`L20H17, L22H6`), capping exact `FORCE_GOLD` oracle accuracy on `table_rows_2` at **`0.0031`** (`0.0000` not-recent, `0.0063` recent—*below* `M7-G1b`'s hook-harness baseline `0.0094`).
- **Exact $W_{OV}$ digit-copy polarity discovery (`FG_SET_TOP6_WOV_L16_31` -> `M7_WOV7`):** Forcing 100% attention onto `pos_gold` on the top-6 L16–L31 positive-$W_{OV}$ discovery screen (`FG_SET_TOP6_WOV_L16_31`: `L30H26, L31H4, L19H9, L20H28, L24H6, L30H30`) jumped oracle `table_rows_2` from `0.0031` to **`0.7594`** (`0.7937` not-recent, `0.7250` recent) and **`0.9625–1.000`** across `kv_nr (0.9625), V:T1 (0.975), V:S1 (0.975), py_nr (1.000), V:T2 (1.000), scope_V1 (1.000)`. By contrast, the mid-layer-only L18–L24 screen (`FG_SET_TOP6_WOV_L18_24`) reached `0.3812` on `table_rows_2` (`0.9812` `kv_nr`), directly motivating the 7-head trained roster **`M7_WOV7`** (`L18H0, L19H8, L19H9, L20H28, L21H7, L24H6` + late copier `L30H26` [`+8.16` gain]).
- **5-bar same-layer control hygiene:** Because late non-candidate dampers such as Mistral `L30H28` have `p_ei = 0.004` yet `dla_g = -0.40..-0.83`, same-layer controls must satisfy **all 5 bars**: `|wov_lk| < 0.1`, `|wov_sc| < 0.1`, `p_ei < 0.004`, `|dla_g| < 0.05`, and `|dla_m| < 0.05`.

### 4.3 Causal N = 3 Q-Row Replication and Cross-Family Geometric Convergence

Training `W_Q` rows only (`~0.051%` LM parameters) on Varied-Surface `Mix A` (`9,600` items: 50% varied layouts/names + 1:1 minimal-pair inner/outer scope, `Item V` strictly zero-shot) with `LR = 1.5e-4 -> 1.5e-5` (1,000 steps, cosine, `mu = 2000` base K-FAC on `X_struct + WT2 + chat_1024`) causally replicates across Mistral-7B-Instruct-v0.3 (`Item M7-G2 Option A`, `415a8ca`) and Qwen3-8B-Base (`Item Q8-G2`, `7322dcd`) against 5-bar matched same-layer controls (Table 2).

| Metric (3-Seed Means & 10k Paired Bootstrap 95% CIs) | **Mistral-7B-Instruct (`M7_WOV7` vs. `M7_CTRL7`, `415a8ca`)** | **Qwen3-8B-Base (`Q8_WOV8` vs. `Q8_CTRL8`, `7322dcd`, raw/base)** |
|---|---|---|
| `WEAK-8` top-1 (repair vs. control) | `0.8971` vs. `0.3839` (**`+51.33 pp [+48.65, +53.93]`**) | `0.9477` vs. `0.3411` (**`+60.65 pp [+58.07, +63.28]`**) |
| `table_rows_2` top-1 | `0.8646` vs. `0.0167` (**`+84.79 pp [+81.25, +88.12]`**) | `0.9948` (`955/960`) vs. `0.0833` (**`+91.15 pp [+88.02, +94.06]`**) |
| `kv_log_2` top-1 | `0.9552` vs. `0.4365` (**`+51.88 pp`**) | `0.9938` (`954/960`) vs. `0.1083` (**`+88.54 pp [+84.90, +91.88]`**) |
| Zero-shot `Item V` (`V_ALL_7`) | `0.8060` vs. `0.7018` (**`+10.42 pp [+7.86, +13.07]`**) | `0.7649` vs. `0.5491` (**`+21.58 pp [+18.48, +24.58]`**) |
| Zero-shot `V:T2` markdown table | `0.9292` vs. `0.8042` (**`+12.50 pp [+7.71, +17.71]`**) | `0.6271` vs. `0.0896` (**`+53.75 pp [+46.46, +61.04]`**) |
| Zero-shot `V:S1` unseen scope shapes | `0.7792` vs. `0.2729` (**`+50.62 pp [+43.33, +58.13]`**) | `0.7417` vs. `0.0854` (**`+65.62 pp [+58.75, +72.50]`**) |
| Held-out `chat50` / `prose50` fp32 KL (ratio) | `5.08e-5` vs. `2.90e-4` (**`0.1748× [0.1187, 0.2529]`**) | `2.08e-5` vs. `3.29e-5` (`0.6317× [0.3626, 1.3975]`, lower 3/3 seeds) |
| Held-out `OASST2 KD` fp32 KL (ratio) | `5.80e-5` vs. `4.30e-4` (**`0.1348× [0.0895, 0.1936]`**) | `2.99e-5` vs. `3.74e-5` (`0.7978× [0.5660, 1.2182]`, lower 3/3 seeds) |
| **Shared unguarded side effect (`V:S3`)** | **`0.6312`** vs. `0.9708` (`-33.96 pp [-41.04, -27.29]`) | **`0.6625`** vs. `1.0000` (`-33.75 pp [-40.62, -26.88]`) |

**Cross-family post-Choose geometric convergence (`Item Herbst-JPL`, `96d2615`):** Measuring **mutual-$k$NN (`k = 10`)** representation alignment across `Gemma-4-E2B-it`, `Mistral-7B-Instruct-v0.3`, and `Qwen3-8B-Base` (`exploratory_herbst_jpl_3family_alignment_report.json`) confirms `18/18` pre-final depth-law peaks. After independent Q-row repair on Gemma and Mistral, pre-Choose representations (`L0–L17`) exhibit exact `0.0000` drift and held-out `dolly_pri` prose alignment stays invariant (`L18–end` late-band mean **`+0.0001`**, `+0.0012` at `Gemma L29 × Mistral L30`), while post-Choose structured-task mutual-$k$NN jumps sharply (`Gemma L29 × Mistral L30`: **`+0.1075`** pooled `struct_pri` [`0.2655 -> 0.3730`]; within-cell **`V:T2 +0.2144`** [`0.2456 -> 0.4600`], **`scope_V1 +0.2013`** [`0.3300 -> 0.5312`]). Independent Q-row repairs route distinct architectures into a convergent post-Choose answer geometry.

---

## 5. Preferential Nullspace Intrusion and Curvature-Only Multi-Domain Protection

### 5.1 Small Chat K-FAC Pools Silently Overfit (`Item KD`, `Item W3/W3S`)

On Gemma-4-E2B-it, extending varied-surface training from 500 to 1,000 steps (`W@500 -> W2@1000`, `9689cf03`) kept the stored K-FAC penalty flat (`4.43e-5 -> 4.42e-5`, unrounded `0.997×`) while real `chat50` fp32 KL doubled (`3.88e-5 -> 7.76e-5`, `2.001×`). `Item KD` (commit `140bb860`, report sha `20bf170a`) separated Kronecker, cross-head, and higher-order approximations via exact step-0 JVP Fisher quadratics:
- On the penalised mixture, exact step-0 Fisher *fell* (`0.80×`), and on its 64 penalised chat prompts rose only `1.22×`.
- On 100 fresh `OASST2` dialogues (`chat_held_prompts.jsonl` `source_file_sha256` prefix `a69ca201`), the **same step-0 exact Fisher predicted `2.27×`** and matched true fp32 KL (`2.21×`) to **`96–99%`** out to delta norm `6.18`.
- Thus the leak was **64-prompt chat pool overfitting**, not Kronecker error or beyond-quadratic breakdown. Rebuilding the chat K-FAC pool on `1,024` curated prompts (`argilla/databricks-dolly-15k-curated-en@4dcd1ded`, `Item W3`, `24c9998`) cut `chat50` KL `2.76×` (`0.639× U6B`), and `Item W3S` (64 curated Dolly prompts) isolated an exact multiplicative split: **curated source (`1.89×`) × pool size (`1.47×`)**. All flagship builds lock `chat_1024` and always monitor held-out `chat50`/`prose50` and `OASST2 KD`.

### 5.2 Falsifying Frequency Bias and Measuring `48×–3,484×` Preferential Nullspace Intrusion

Notice the bottom row of Table 2: **every unguarded family suffered a `-25` to `-34 pp` drop on zero-shot `V:S3` (`assert fn() == `)**, and Gemma unguarded `W3@1000` also missed its `10 pp` stay-out bar on `c2:alias_chain:B` (`0.6104`, `3/3` seeds).
- **Data-frequency balancing fails (`Item M7-S3-Bal`, `363d794`):** Rebalancing Mistral's training mix to an exact 3-way 50/50 split of outer vs. inner scope & return examples produced an **exact `0.0000` change** on primary `V:S3` (`0.6250` vs. `Mix A 0.6250`) while leaving `acB` missed at the `2 pp` diagnostic threshold (`-3.1 pp`).
- **Real-world KL blind spot (`Item M7-T`, `a63706e`):** On unguarded 3-seed `M7_WOV7`, real-world accuracy held (`HumanEval-164 = 0.4126 vs 0.4146`, `-0.20 pp CI [-2.64, +2.03]`; `GSM8K-200 = 0.5733 vs 0.5700`, `+0.33 pp CI [-4.33, +5.00]`; `0` parse fails), **yet** full-response fp32 KL revealed a severe real-world blind spot: **`3.170e-4` on HumanEval (`6.25×` `chat50`)** and **`6.468e-4` on GSM8K (`12.74×` `chat50`)**.
- **Preferential Nullspace Intrusion (Universal 3/3 Mechanism):** Evaluating unguarded step-1,000 deltas under true-Fisher K-FAC matrices built on `160` disjoint 4-body Python return prompts (`F_ret`, `0` overlap with `V:S3`) and `256` zero-overlap `GSM8K-train` prompts (`F_gsm`, `0` exact/norm/12-gram/token overlap with `GSM8K-test`, `HumanEval-164`, `Mix A`, or `Dolly-1024`) exposes why: while unit-norm random probes place `~1–4%` overhead on `F_ret`/`F_gsm`, unguarded training preferentially pushes deltas into the unguarded subspaces by **`47.8×`** on Qwen3 (`67af855`), **`594×`** on Mistral (`98f391d`), and **`2,068× / 2,500× / 3,484×`** across Gemma's 3 `W3` seeds (`e4f18b4`), plus **`20.0×`** into `F_gsm` on Mistral (`d599ead`, orthogonal to `F_ret`: `mr50` alone left `GSM8K` KL at `0.975×`).

### 5.3 Additive True-Fisher Curvature-Only Protection (All 9/9 Guarded 3-Seed Champions)

Adding $\sum_g \mu_g \cdot \tfrac{1}{2} \Delta^\top F_g \Delta$ directly to the base K-FAC objective—with **zero task training** on function returns, math, or code—cures all three model families across all 3 seeds (Table 3).

| Family (Model Type) & Build (Commits) | Additive Guards (`0` target task data) | `WEAK-8` (pri / raw) | `V_ALL_7` (pri / raw) | `V:S3` (pri / raw) | `acB` / Missed Registered Bars (3 seeds) | Held-Out fp32 KL vs. Unguarded | Real-World Accuracy & KL |
|---|---|---|---|---|---|---|---|
| **Gemma-4-E2B-it** *(chat-instruct)* `W3-RetGuard mr100` (`ac0d664 / a087ccd / 25d260c`) | `mu_ret = 100` (`F_ret`) | `0.8818` / `0.9938` *(beats Y2-G `0.8755` 3/3)* | `0.7292` / **`0.8182`** *(+3.60 pp raw * vs W3; `V:T1+T2` `0.603/0.743r`, +4.3/+31.0 pp vs Y2-G [`0.560/0.432`]; +11.2 pp pri vs Item Y `0.491`)* | **`0.9708`** / `0.5938` *(+15.8/+26.3 pp; raw seed variance: `s101 0.769, s102 0.669, s103 0.344`)* | **`0.6938`** (`+8.33 pp *` vs W3 `0.6104`; drops `9.38/5.63/5.63 pp <= 10 pp`), **`0/90` missed** (vs `3/3` W3) | `chat50 = 2.798e-5` (**`0.9962×`** W3 = `0.637×` U6B; `id32 = 0.980 3/3`, `id48 = 0.953`) | *(Native thinking `Item T/U`: `0/600` GSM8K flips; 15% thinking K-FAC cuts thought KL to `0.739×`, `c09f4ba / f20369b`)* |
| **Mistral-7B-Instruct-v0.3** *(chat-instruct)* `M7-CodeMathRet mr50 mg100` (`319f18e / be51473 / ed9fe60`) | `mu_ret = 50` (`F_ret`) + `mu_gsm = 100` (`F_gsm`) | `0.8909` / `0.9792` (`tbl2 0.8490`) | **`0.8193` / `0.8188`** *(+1.33 pp vs ung `0.8060`, 3/3 beat all ung; `V:T2 0.929`)* | **`0.8792` / `0.8625`** *(+24.8 pp pri vs ung)* | `0.9063` (`+0.83 pp` vs ung `0.898`), **`0/90` @ 5 pp** (`2/90` @ 2 pp: `0,1,1/30`) | `chat50 5.09e-5` (`1.003×`), **`KD 5.44e-5` (`0.938×`)**, `WT2 NLL 1.95790` | **`HE 0.4187`** (`70,68,68/164`, `+0.41 pp`), **`GSM8K 0.5833`** (`115,120,115/200`, `+1.33 pp`), **`0/6` drops**; **`GSM8K KL 2.47e-4 (0.382× M7-T)`**, **`HE KL 2.57e-4 (0.811× M7-T, 0 code pool!)`** |
| **Qwen/Qwen3-8B-Base** *(base/raw)* `Q8-RetGuard mr250` (`a41973a / 54084c1 / e711802`) | `mu_ret = 250` (`F_ret`) | **`0.9477`** (`tbl2 0.9927`, `kv2 0.9948`) | **`0.7768`** *(+1.19 pp vs ung `0.7649`, 3/3 up; `V:S1 0.777` +3.5 pp)* | **`0.7313`** *(+6.88 pp * vs ung `0.6625`, 3/3 CIs ex 0)* | **`0/90` @ 2 pp** (`worst = [-1.25, -0.63, 0.0] pp`; `RET160 0.973 > unt 0.969`) | **`prose50 2.03e-5` (`0.9757×`, 3/3 <1×)**, **`KD 2.77e-5` (`0.9269×`, 3/3 <1×)**, `WT2 NLL 2.08305` | *(Base model evaluated on raw/direct prompt form)* |

On Gemma, `W3-RetGuard mr100` resolves the `UNION6` vs. `Y2-G` trade-off cleanly—preserving full `UNION6` table transfer (`+4.3 pp` primary and `+31.0 pp` raw over `Y2-G`; `+11.2 pp` primary over 4-head `Item Y`) while clearing all registered cost bars (`0/90`). On Qwen3, `Q8-RetGuard mr250` achieves strict 3/3-seed Pareto dominance over unguarded training on every metric even under a `<= 2 pp` bar. On Mistral, `F_gsm` collapses the GSM8K fp32 KL blind spot `2.62×` (`0.382×` 3-seed `M7-T`) and cross-transfers `-18.9%` (`0.811×`) onto HumanEval KL with zero code prompts in the curvature pool.

---

## 6. The Tail-Cancellation Law and Universal Rank-16 Safe Compression Floor

### 6.1 Why Scratch Low-Rank Training Fails (`Item M7-LoRA-r8`, `Item K`, `Item L`)

Three negative baselines show that the geometry of K-FAC-regularized full-rank Q-row updates cannot be replaced by naive parameter restrictions:
- **Scratch low-rank LoRA (`Item M7-LoRA-r8`, `ec391a6`):** Training rank-8 factored Q-rows (`236,544` params, `s101`, `LR = 3e-4`) from scratch lost to full-rank K-FAC + post-hoc SVD rank-8 (`Item M7-K2-Relay`, `31b0428`, 3-seed `LR = 1.5e-4`): `WEAK-8 = 0.7547` vs. `0.7797` `trunc_r8` (`0.8750` `rescaled_r8`, `0.8875` `FULL s101`), `V_ALL_7 = 0.7848` vs. `0.8042`, `acB = -13.1 pp` vs. `-4.6 pp` (`0.8854`), and `chat50 KL = 4.74e-5` vs. `2.36e-5`. *(Scope note: `M7-LoRA-r8` was run on 1 seed at `LR = 3e-4` vs. 3 seeds at `LR = 1.5e-4` for `M7-K2-Relay`.)*
- **Singular-value flattening (`Item K`, `24e2b2b`):** Polar and square-root flattening of Gemma `UNION6_BROAD` deltas at fixed Frobenius norm destroyed repair (`tables 0.91 -> 0.00 / 0.21`) and raised chat KL up to `~2×`.
- **Orthogonal input rotations (`Item L`, `e07ba8d`):** Block-64 and block-768 orthogonal rotations failed to reproduce the additive repair (`tables 0.33 / 0.55`, `scope_V1 0.00 / 0.04`).

### 6.2 Three-Family SVD Capstone (`Item 3Fam-SVD-Capstone`, `9f153af`, `9/9` Checkpoints × 5 Ranks)

To explain why full-rank K-FAC training beats scratch rank-8 LoRA and establish the exact post-hoc compression floor for curvature-guarded deltas, `Item 3Fam-SVD-Capstone` (`script 76c0f37`, `report c8d76c8d4254`, `EXACT_PASS` parity vs. committed `FULL` reports on all `9/9` checkpoints, `ZERO_CONTROL = 0.0` on all fp32 KL suites) truncated every head delta of all 9 guarded flagship checkpoints to `r in {2, 4, 8, 16, FULL}` (Table 4).

| Family (`W_Q` Guarded Build) | Rank | Eff. Params (% LM, Comp) | `fp_mix / fp_ret` (`fp_gsm`) | `WEAK-8` | `V_ALL_7` (pri / raw) | `V:S3` (pri / raw) | `acB` / Missed Reg. Bars (3 seeds) | Held-Out IEEE fp32 KL (`× FULL`; Mistral `× M7-T`¹) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Gemma-4-E2B-it** (`W3-RetGuard mr100`, `SR 3.25`, `ER 18.34`; reg. `<= 5/10 pp`) | `r2` | `23.6k` (`0.0005%`, `167×`) | `4.53× / 475.6×` | `0.7482` | `0.672 / 0.711` | `0.992 / 0.471` | `0.575` / `3` | `chat50 0.701×` (`1.96e-5`, `id32 1.00`) |
| | `r4` | `47.1k` (`0.0010%`, `83.5×`) | `4.15× / 547.1×` | `0.8271` | `0.715 / 0.757` | `0.983 / 0.423` | `0.604` / `3` | `chat50 0.916×` (`2.56e-5`, `id32 0.98`) |
| | **`r8`** | `94.2k` (`0.0020%`, `41.7×`) | `3.36× /` **`173.3×`** | `0.8440` | `0.723 / 0.794` | `0.963 / 0.521` | `0.692` / **`1`** (`s101 acB -11.25 pp`) | `chat50` **`1.091×`** (`max 1.129×`) |
| | **`r16`** | **`188.4k` (`0.0041%`, `20.9×`)** | `2.60× / 48.8×` | `0.8688` | `0.722 / 0.815` | `0.973 / 0.602` | **`0.719 (+2.5 pp *)` / `0`** (`<= 10 pp`) | **`chat50 1.005×`** (`2.81e-5`, `id32 0.98`) |
| | `FULL` | `3.93M` (`0.0850%`, `1.0×`) | `1.00× / 1.00×` | `0.8818` | `0.729 / 0.818` | `0.971 / 0.594` | `0.694` / `0` (`<= 10 pp`) | `chat50 1.000×` (`2.80e-5`, `id32 0.98`) |
| **Qwen3-8B-Base** (`Q8-RetGuard mr250`, `SR 2.40`, `ER 14.65`, base/raw; reg. `<= 2 pp`) | `r2` | `67.6k` (`0.0008%`, `62.1×`) | `2.04× / 18.5×` | `0.7044` | `0.624` (`tbl2 0.538`) | `0.881` | `7/90` | `prose50 0.559×`, `KD 0.787×` |
| | `r4` | `135.2k` (`0.0017%`, `31.0×`) | `2.18× / 15.6×` | `0.8044` | `0.663` (`tbl2 0.749`) | `0.846` | `3/90` | `prose50 0.656×`, `KD 0.831×` |
| | **`r8`** | `270.3k` (`0.0033%`, `15.5×`) | `2.54× /` **`17.3×`** | `0.8581` | `0.687` (`tbl2 0.790`) | `0.890` | **`3/90`** (`var_shad:B` `-5.0..-7.5 pp`) | `prose50 0.772×`, `KD 0.946×` |
| | **`r16`** | **`540.7k` (`0.0066%`, `7.8×`)** | `2.52× / 7.21×` | `0.9281` | `0.748` (`tbl2 0.968`) | **`0.831 (+10.0 pp *)`** | **`0/90`** (`acB 0.321 > unt 0.269`, worst `-1.88 pp`) | **`prose50 0.945×`, `KD 0.916×`** |
| | `FULL` | `4.19M` (`0.0512%`, `1.0×`) | `1.00× / 1.00×` | `0.9477` | `0.777` (`tbl2 0.993`) | `0.731` | `0/90` (`acB 0.350`, worst `-1.25 pp`) | `prose50 1.000×` (`2.03e-5`), `KD 1.000×` |
| **Mistral-7B-Instruct** (`M7-CodeMathRet`, `SR 5.85`, `ER 33.14`; reg. `<= 5 pp`) | `r2` | `59.1k` (`0.0008%`, `62.1×`) | `1.32× / 47.1× (0.83×)` | `0.5021` | `0.771 / 0.749` | `0.992 / 0.969` | `0.902` / `0` @5pp (`7` @2pp) | `c50 0.331×, KD 0.284×, GSM 0.809× (0.309×), HE 0.629× (0.511×)` |
| | `r4` | `118.3k` (`0.0016%`, `31.0×`) | `1.46× / 51.7× (1.14×)` | `0.6701` | `0.793 / 0.776` | `0.908 / 0.927` | `0.906` / `0` @5pp (`4` @2pp) | `c50 0.376×, KD 0.398×, GSM 0.933× (0.356×), HE 0.657× (0.533×)` |
| | **`r8`** | `236.5k` (`0.0033%`, `15.5×`) | `1.49× /` **`41.1×`** `(1.35×)` | `0.7781` | `0.812 / 0.809` | `0.900 / 0.913` | `0.896` / **`1`** @5pp (`6` @2pp) | `c50 0.419×, KD 0.526×, GSM 1.027×` (`s103 1.133×`; `0.392×`), `HE 0.743× (0.603×)` |
| | **`r16`** | **`473.1k` (`0.0065%`, `7.8×`)** | `1.92× / 17.0× (1.39×)` | `0.8344` | **`0.812 / 0.815`** | **`0.906 / 0.908 (+2.7/+4.6 pp *)`** | **`0.910` / `0` @5pp** (`4` @2pp) | **`c50 0.563×, KD 0.618×, GSM 1.028× (0.392×), HE 0.836× (0.678×)`** |
| | `FULL` | `3.67M` (`0.0506%`, `1.0×`) | `1.00× / 1.00× (1.00×)` | `0.8909` | `0.819 / 0.819` | `0.879 / 0.863` | `0.906` / `0` @5pp (`2` @2pp) | `c50 5.09e-5, KD 5.44e-5, GSM 2.47e-4 (0.382×), HE 2.57e-4 (0.811×)` |

¹ Parenthetical Mistral GSM8K/HE ratios in Table 4 use the same **3-seed `M7-T` unguarded mean** denominator as Table 3 (`6.468e-4` GSM8K, `3.170e-4` HumanEval). In `exploratory_item_3fam_svd_capstone_report.json`, the helper field `ratio_vs_unguarded_s101` divides by `s101` unguarded (`6.565e-4 / 3.232e-4`), giving `0.376× / 0.796×` at `FULL` and `0.387× / 0.665×` at `r = 16`.

Three structural findings emerge directly from Table 4:
1. **Universal `3/3` Tail-Cancellation at `r = 8`:** Every guarded build places coarse task action in `r = 1..8` (`55–73%` pooled Frobenius energy; `57–74%` per-head mean `E_top8`) and orthogonal K-FAC safety counterweights in `r = 9..d_head`. Truncating at `r = 8` exposes the uncanceled push: `fp_ret` explodes `17.3×–173.3×`, all 3/3 families fail their registered stay-out bars (`s101 acB -11.25 pp > 10 pp` on Gemma, `c2:var_shadowing:B -5.0..-7.5 pp > 2 pp` on 3/3 Qwen3 seeds, `s102 acB -5.0 pp` on Mistral), Gemma `chat50` rises to `1.091× FULL`, and Mistral `s103 GSM8K` KL rises to `1.133× FULL`.
2. **Universal `3/3` Zero-Miss Safe Floor at `r = 16`:** Keeping `r = 16` singular components (`0.0041–0.0066%` LM parameters; `7.8–20.9×` compression) restores **`0/90` missed registered stay-out bars on all 3/3 families** (Gemma `<= 10 pp`, Qwen3 `<= 2 pp`, Mistral `<= 5 pp`), matches or beats `FULL` on `V:S3` across **3/3 families** (Gemma `0.973`, Qwen3 `0.831 [+10.0 pp CI [+6.25, +14.17] *]`, Mistral `0.906 [+2.71 pp CI [+1.04, +5.00] *]`), beats `FULL` on `acB` on **both chat-instruct families** (Gemma `0.719 [+2.50 pp CI [+1.04, +4.38] *]`, Mistral `0.910`; Qwen3-8B-Base sits at `0.321` vs. `FULL 0.350`, still `+5.2 pp` above untouched `0.269` with `0/90` misses), keeps held-out chat/prose/dialogue KL at `0.563–1.005× FULL`, and holds Mistral real-world KL at `1.028× FULL` (`0.392×` `M7-T`) on GSM8K and `0.836× FULL` (`0.678×` `M7-T`) on HumanEval.
3. **Why Full-Rank K-FAC Training Remains Mandatory:** Even at `r = 16`, in-pool `fp_ret` stays `7.2–48.8× FULL`, showing that K-FAC still uses fine-grained tail directions beyond `r = 16` during optimization. The clean operational rule is **train full-rank in the K-FAC nullspace first, then optionally SVD-compress post-hoc to `r >= 16`** (`FULL` remains optimal when peak in-template `WEAK-8` is required).

### 6.3 Same-Architecture Control: Effective Rank Is Architectural, Not Guard-Count-Driven (`Item 3Fam-SameArch-ER-CPU`, `b81b80c`)

A natural question raised by Table 4 is whether Mistral's higher entropy effective rank (`ER = 33.14` vs. Gemma `18.34` and Qwen3 `14.65`) is caused by adding a second functional guard (`F_gsm`). `Item 3Fam-SameArch-ER-CPU` (`b81b80c`, report `exploratory_item_3fam_same_arch_er_cpu_report.json`, sha `b7f306ce0fc5`) audits all **24** saved, exact 64-char SHA-256-verified step-1,000 `.pt` checkpoints via fp64 CPU SVD (`EXACT_PASS` `0.0`-diff parity with Capstone `9f153af` across all `9/9` flagship checkpoints), covering both the **3-seed (`s101..s103`) matched 0-extra vs. flagship-guarded** comparison and the full **12-checkpoint `s101` dose-response ladder** (Table 5):

| Architecture & Head Set (matched within-arch LR / mix / 1,000 steps) | Extra Guards Beyond Base `F_mix` | Seeds | Mean Stable Rank (`SR`) | Mean Entropy Eff. Rank (`ER`) | `E_top8` | `E_top16` | Total `||dQ||_F` |
|---|---|---|---:|---:|---:|---:|---:|
| **Mistral `M7_WOV7`** (`1.5e-4`, `Mix A`) | **0 extra** (`M7_WOV7` unguarded) | **3-seed** (`s101..103`) | `5.728` | **`31.949`** | `57.76%` | `73.46%` | `1.997` |
| **Mistral `M7_WOV7`** | **2 extra** (`CodeMathRet mr50 mg100`, flagship) | **3-seed** (`s101..103`) | `5.847` | **`33.136`** (**`+3.71%`**, per-seed `+4.39/+3.88/+2.85%`) | `56.72%` | `72.35%` | `1.987` |
| Mistral `M7_WOV7` (`s101` ladder) | 0 / 1 (`mr50`, `mr250`) / 2 (`mr50+mg100`, `mg250`) | `s101` | `5.81 / 5.86, 5.82 / 5.91, 5.89` | `32.35 / 33.46 (+3.42%), 34.03 (+5.17%) / 33.77 (+4.39%), 33.86 (+4.65%)` | `57.6 / 56.5, 56.1 / 56.1, 56.2%` | `73.1 / 72.1, 71.6 / 71.9, 71.8%` | `2.00 / 1.98, 1.92 / 1.95, 1.96` |
| **Qwen3 `Q8_WOV8`** (`1.5e-4`, raw `Mix A`) | **0 extra** (`Q8_WOV8` unguarded) | **3-seed** (`s101..103`) | `2.388` | **`14.378`** | `72.70%` | `85.16%` | `11.368` |
| **Qwen3 `Q8_WOV8`** | **1 extra** (`Q8-RetGuard mr250`, flagship) | **3-seed** (`s101..103`) | `2.402` | **`14.651`** (**`+1.90%`**, per-seed `+1.91/+1.95/+1.84%`) | `72.30%` | `84.74%` | `11.341` |
| Qwen3 `Q8_WOV8` (`s101` ladder) | 0 / 1 (`mr50`, `mr250`) | `s101` | `2.39 / 2.41, 2.40` | `14.37 / 14.66 (+2.02%), 14.65 (+1.91%)` | `72.7 / 72.3, 72.3%` | `85.1 / 84.8, 84.7%` | `11.43 / 11.42, 11.40` |
| **Gemma `UNION6`** (`3e-4`, `W` mix) | **0 extra** (`W3@1000` unguarded) | **3-seed** (`s101..103`) | `3.221` | **`17.479`** | `75.05%` | `85.46%` | `6.076` |
| **Gemma `UNION6`** | **1 extra** (`W3-RetGuard mr100`, flagship) | **3-seed** (`s101..103`) | `3.254` | **`18.344`** (**`+4.95%`**, per-seed `+4.44/+4.91/+5.48%`) | `73.96%` | `84.54%` | `5.707` |
| Gemma `UNION6` (`s101` ladder) | 0 / 1 (`mr50`, `mr100`, `mr250`) | `s101` | `3.17 / 3.32, 3.27, 3.00` | `17.32 / 18.43 (+6.45%), 18.09 (+4.44%), 17.22 (-0.59%)` | `75.0 / 73.7, 74.1, 74.7%` | `85.4 / 84.5, 84.6, 85.1%` | `5.95 / 5.75, 5.63, 5.14` |

The `2×` cross-family effective-rank gap is **already present at zero extra guards across all 3 seeds** (`31.95` on unguarded Mistral vs. `14.38` on unguarded Qwen3 and `17.48` on unguarded Gemma)—an architectural and head-set property. Adding `F_ret` and `F_gsm` shifts 3-seed within-architecture entropy effective rank by only **`+1.90%` to `+4.95%`** (with Gemma's single-guard shift `+4.95%` actually exceeding Mistral's dual-guard shift `+3.71%`, and adding `F_gsm` on top of `F_ret` on Mistral `s101` adding just `+0.9%–1.2%`). Additive curvature guards therefore operate primarily by **re-aiming existing singular directions and placing compact tail counter-terms in `r = 9..16+`** rather than inflating global rank—and Mistral's wider intrinsic spectrum directly explains why `r = 16` captures `84.5–84.7%` of per-head energy (`98–99%` of `WEAK-8`) on Gemma and Qwen3 while capturing `72.3%` of energy (`-5.65 pp` `WEAK-8`) on Mistral.

---

## 7. Limitations, Negative Results, and Reproducibility Manifest

### 7.1 Scope Limitations
1. **Open-book vs. real-world benchmarks:** Primary gains are measured on single-pass synthetic structured lookups (`WEAK-8`) and zero-shot out-of-template layouts (`Item V`). Real-world `HumanEval-164` and `GSM8K-200` serve as safety/retention gates (`0/6` drops, `0.382×` / `0.811×` KL); we make no claim of improved real-world coding or math accuracy.
2. **Base vs. chat-instruct contrast:** `Qwen/Qwen3-8B-Base` is a base model evaluated on raw/direct prompt form; replicating on a third *chat-instruct* checkpoint (e.g., `Qwen3-8B-Instruct` or `Llama-3.1-8B-Instruct`) remains clean follow-up work.
3. **Gemma raw `V:S3` seed variance:** While `W3-RetGuard mr100` locks primary `V:S3 = 0.971` across all 3 seeds, raw `V:S3` retains substantial seed variance (`s101 0.769`, `s102 0.669`, `s103 0.344`).
4. **Input-gated MLP editing:** `Item KV14c` rules out unconditional/static late-MLP projections (`64×–14,032×` KL); K-FAC-guarded SwiGLU (`W_gate`/`W_up`) training was not evaluated.

### 7.2 Summary of Ruled-Out Approaches (Negative Results)
- Attention-mass (`p_ei`) head selection without $W_{OV}$ polarity check (`Item M7-G1b` `9873845`: oracle `tbl2 = 0.0031`).
- 64-prompt K-FAC chat pools (`Item KD` `140bb860`, report sha `20bf170a`: silent `2.0×–2.2×` drift leak).
- Data-frequency balancing for `V:S3` (`Item M7-S3-Bal` `363d794`: exact `0.0000` primary fix).
- Scratch low-rank `LoRA-r8` (`Item M7-LoRA-r8` `ec391a6`) and post-hoc truncation `r <= 8` on guarded deltas (`Item 3Fam-SVD-Capstone` `9f153af`).
- Orthogonal input rotations (`Item L` `e07ba8d`), singular-value flattening (`Item K` `24e2b2b`), static late-MLP / residual projections (`Item KV14c` `36b1e0a`), one-step gradient / step-0 head ranking (`Item P3` `962cf07`), and Fisher-preconditioned small steps (`Item S2` `e0caaa4`, `~3×` less chat-efficient than K-FAC Adam).

### 7.3 Committed JSON & Script Provenance (`Data/JSON HEAD = b81b80c`, Capstone `9f153af`)
All JSON reports reside under `bench/archetypes/zero_damage_qwen600m/rigorous_retest/v4_reasoning_unlock/` and runnable scripts under `bench/archetypes/zero_damage_qwen600m/rigorous_retest/scripts/`:
- `exploratory_item_3fam_same_arch_er_cpu_report.json` (`b81b80c`, script `run_exploratory_item_3fam_same_arch_er_cpu.py`, report sha `b7f306ce0fc5`; `24/24` checkpoints exact 64-char SHA-256 verified, `9/9` `0.0`-diff Capstone parity)
- `exploratory_item_3fam_svd_capstone_report.json` (`9f153af`, script `76c0f37`, report sha `c8d76c8d4254`)
- `exploratory_gemma4_e2b_it_item_w3_retguard_mr100_lr3p00em04_s10{1,2,3}_report.json` (`ac0d664 / a087ccd / 25d260c`) & `exploratory_gemma4_e2b_it_item_y2g_spec4_l29h5_report.json` (`726f124`)
- `exploratory_mistral7b_it_item_m7_kfac_codemathret_mr50_mg100_lr1p50em04_s10{1,2,3}_report.json` (`319f18e / be51473 / ed9fe60`)
- `exploratory_qwen3_8b_base_item_q8_retguard_mr250_lr1p50em04_s10{1,2,3}_report.json` (`a41973a / 54084c1 / e711802`)
- `exploratory_mistral7b_it_item_m7_g2_3seed_option_a_report.json` (`415a8ca`) & `exploratory_qwen3_8b_base_item_q8_g2_3seed_lr1p50em04_mu2000_report.json` (`7322dcd`)
- `exploratory_herbst_jpl_3family_alignment_report.json` (`96d2615`), `exploratory_mistral7b_it_item_m7_t_real_bench_gate_report.json` (`a63706e`), `exploratory_mistral7b_it_item_m7_s3_bal_5050_report.json` (`363d794`), `exploratory_mistral7b_it_item_m7_lora_r8_mix_a_lr3p00em04_report.json` (`ec391a6`), `exploratory_mistral7b_it_item_m7_k2_relay_alignment_report.json` (`31b0428`), `exploratory_mistral7b_it_item_m7_g1b_wov_ko_paradox_report.json` (`9873845`), `exploratory_qwen3_8b_base_item_q8_g1_census_wov_report.json` (`0fe150d`), `exploratory_gemma4_e2b_it_item_kv14c_y2g_mlp_subspace_report.json` (`36b1e0a`), and `Item KD` (`140bb860`, report sha `20bf170a`) / `Item W3` (`24c9998`) / `Item T` (`c09f4ba`) / `Item U` (`f20369b`, report sha `a1f34405`).
