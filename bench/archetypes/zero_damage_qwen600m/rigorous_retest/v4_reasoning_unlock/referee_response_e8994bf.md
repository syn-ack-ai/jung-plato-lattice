# Referee Audit Response Packet (PR #2 at `e8994bf` → Updated Commit)

Every finding (`F1–F10`) in the referee review was audited directly against committed JSONs and source scripts. We accept the methodological corrections in full, adopt Rules 1–7 for all subsequent work, commit all 22 previously missing scripts/logs, report new `F7` lexical and verse-length baselines computed today, and queue exact `F5`/`F6`/Phase-B matched placebo runs on our CUDA host without interrupting in-flight jobs.

---

## 1. Claims Status Table (`claim | file | test used | status`)

| # | Claim | Primary File(s) | Test Used | Status | Rationale / Action Taken |
|---|---|---|---|---|---|
| C1 | `Exp 257–258`: Proc 41–80 weight-transfer replication failed (`-1.20 pp`) | `proc_unseen_and_ablations_summary.json` | 5-seed paired `df=4` `t`-CI (`[-2.03, -0.37]`) | **Verified (Retracted Prior Win)** | Accurate; unchanged. |
| C2 | `Exp 257–258`: Plain CE beats alignment on NLL (`16×` Gutenberg, `43×` code); same-family matches cross-family | `causal_ladder_summary.json`, `exp258_5seed_summary.json` | 5-seed paired `t`-CI | **Verified** | Accurate; unchanged. |
| C3 | `Exp 260`: Rigid linear `h` MSE underperforms `Plain CE` even with unfrozen readout & `kl_w=0` | `exp260_ce_plus_gpa_gcca_summary.json` | 5-seed paired `t`-CI (`t=+67.96` code NLL) | **Verified** | Accurate; unchanged. |
| C4 | `Pillar 1` (`Proc 41–80`): "`+19.5 pp` unlock on strictly unseen `Proc 41–80`" | `vault_stageA_proc41_80_detailed.json`, `autoresearch-results.tsv` | Dev-selected across Iters 1,2,6,7; vs `Own-0.6B` (`115/200`): `+3.5 pp, p=0.267` | **Retracted ("strictly unseen") → Exploratory (Dev-Selected)** | `F1`: Script `verify_proc_compass_5seed.py` & `prep_proc_compass_teachers_mlx.py` now committed; training split (`proc_held.jsonl` items `0..39` per kind = `200` Qs) documented; Base `83/200` vs `80/200` explained (joint vs split BPE boundary at `"Answer:"`); primary contrast changed to `vs Own-0.6B` (`p=0.267`, ns); fresh never-scored items required. |
| C5 | `Pillar 1` (Coding reranker): "`+1.69 pp` pooled over greedy" (`final_report.md`) | `vault_stageA_pillar1_5seed_summary.json` | 5-seed canonical (`Seeds 201–205`), `9×` gen cost | **Retracted (`+1.69 pp` stale 1-seed) → Exploratory (1 of 3 benchmarks)** | `F4`: `final_report.md` fixed. 5-seed canonical: `HumanEval +5.37 pp (p=0.015)`, `MBPP-T -0.23 pp (p=0.89)`, `dev_mbpp -3.06 pp (CI [-4.72, -1.39])`, pooled `591`: `+0.51 pp (p=0.70)` vs Greedy, `+1.25 pp (p=0.041)` vs `Own-0.6B` at `9×` generation cost. |
| C6 | `Pillar 2 / Myth+Code / Myth-Only / Phase A`: Coding pass@1 wins ("double-significant", "non-additive synergy", "balance law") | `vault_stageC_*`, `vault_jpl4d_pure_*` | 27 contrasts vs shuffled; Bonferroni threshold `0.0019` | **Retracted (Not Separable From Noise)** | `F2`: Across 27 contrasts: 17 up, 10 down; seed-sig 3 up, 3 down; zero arms win on 2 benchmarks; best item `p`s (`0.0192`, `0.0048`) do not survive `0.05/27 = 0.0019`. Dropped "double-significant", "non-additive synergy", and "balance law". Full table published below. |
| C7 | Transition alignment improves `WikiText-2` (`-0.0037` to `-0.0224`) & `code_eval` (`-0.0022` to `-0.0124`) vs shuffled | `vault_stageC_*`, `vault_jpl4d_pure_*` | 5-seed paired `t` & item bootstrap (`p<0.0001` on all 9 arms) | **Exploratory (Pending `F6` Temp & CE Baselines)** | `F6, F8`: Holds numerically (`0.1–1.0%` NLL), but scales with update norm (`0.37→0.54`) and lacks scalar temperature recalibration (`T * logits`), plain-CE-on-same-text, and same-family controls. Queued in `run_f5_f6_referee_checks.py`. |
| C8 | `Pillar 3` (`30.53M` scratch): `-0.2019` nats vs `Scratch CE` (`CI [-0.2435, -0.1603]`) | `vault_stageB_pillar3_5seed_summary.json` | 5-seed paired `t=-13.47` vs CE; unmatched shuf control (`F5`) | **Verified vs CE / Exploratory vs Shuffled (Pending `F5` Matched Control)** | `F5`: Beats `Scratch CE` cleanly, but committed shuffled arm was `GCCA/both/w=0.60` (matched `gcca_both - shuf = -0.0956`, CI `[-0.2360, +0.0448]`, ns). Exact matched `GPA/delta/w=1.20/decay` shuffled 5-seed arm is queued in `run_f5_f6_referee_checks.py`. Also `code_eval` was scored during tuning (`F3`). |
| C9 | `Exp 262b`: "Proving memorization dilutes cross-family geometry" | `exp262b_antimem_cross_myth_report.json` | `r²_frob` & `Top-1` across 3 pools | **Retracted ("proving memorization dilutes") → Exploratory (Full Metrics Reported)** | `F7`: `brand_new_myths` has negative unwhitened `r²` (`+0.042 / -0.203 / -0.715`) while retaining high whitened `Top-1` (`98.9% / 96.0% / 89.2%`). Both `r²` and `Top-1` now reported for all 3 pools; causal claim retracted. |
| C10 | `Exp 265`: Zero-shot Hebrew↔English *Deuteronomy* matching (`64.9%` Top-1, `84.1%` Top-5 at 70% depth) | `torah_bible_myth_platonic_shape_report.json`, `referee_f7_baselines_report.json` | Raw cosine vs verse-length / word-count / position baselines (`N=640`) | **Exploratory (Exceeds Length/Pos Baselines; Retrieval-Only)** | `F7`: New baselines computed: char-length NN `0.94%`, word-count NN `0.47%`, 2D length+word `0.78%`, 3D length+word+within-passage-position `3.59%` Top-1 (`15.47%` Top-5), zero shared chars `[]` vs consensus cosine `64.9% / 84.1%`. Unwhitened Hebrew `r²` at 70–85% is near zero (`0.137 / 0.045` GPA; `-0.070 / -0.146` GCCA) — explicitly stated; "script-independent" scoped strictly to whitened cosine retrieval. |
| C11 | `Exp 266`: 180-story Archetype discrimination (`Set A` Mythic vs `Set B` Causal control) | `formal_logic_and_jung_5fam_report.json`, `referee_f7_baselines_report.json` | Frozen cosine vs word/char TF-IDF across all 12 depth×method cells | **Exploratory (Beats Lexical Traps; Control > Myth)** | `F7`: New TF-IDF baselines fail adversarially (`Set A: 5/30 = 16.7%` word / `3/30 = 10.0%` char; `Set B: 6/30 = 20.0%` word / `4/30 = 13.3%` char). Consensus averages `24.9/30` (`Set A`) and `27.0/30` (`Set B`) across all 12 cells; control (`Set B`) beats myth (`Set A`) in 10/12 cells (full table reported). |
| C12 | `Exp 264/265/266` cross-canon specificity (`cross_canon_4x4`) | `formal_logic_and_jung_5fam_report.json` | 4×4 OOF `r²_frob` | **Exploratory (Neutral Naming Adopted)** | `F7`: Fit canon barely changes blind `r²` (`0.530` vs `0.536` at 85%). Renamed neutrally ("5-family consensus fit on X") rather than implying canon-specific geometric mechanisms. |
| C13 | All benchmarks previously called "locked vault" (`HumanEval 164`, `MBPP Test 257`) | All `v4` JSONs | Repeatedly evaluated across Exp 257 → Phase B | **Retracted ("locked") → Renamed "Repeatedly Evaluated Test Sets"** | `F3`: Relabeled everywhere; any future claim requires a never-scored benchmark whose SHA-256 hash is committed prior to evaluation. |

---

## 2. Full 27-Contrast Coding Table (Extended With Phase B `All-4 + Code`, Pending Matched Placebo)

True arm minus its own shuffled placebo (tasks solved, mean of 5 paired seeds; `*` = seed-level `df=4` CI excludes zero; exact item-level 10k bootstrap `p` from committed JSONs; Bonferroni threshold across 27 contrasts = `0.0019`):

| Arm | Update Norm (`fro`) | `HumanEval (164)` Δ *(item `p`)* | `MBPP Test (257)` Δ *(item `p`)* | `dev MBPP (170)` Δ *(item `p`)* | Pooled `591` Δ *(Rule 2 Primary)* |
|---|---:|---:|---:|---:|---:|
| `GRPO + Code (3D)` | `~0.42` | `+1.6` (`n/a`*, seed `t=+0.69`) | `-0.6` (`0.7230`) | `0.0` (`n/a`*, seed `t=0.00`) | `+1.0` |
| `GRPO + Myth+Code (3D)` | `~0.43` | `+3.8*` (`0.0192`) | `+0.4` (`0.8568`) | `+3.2` (`0.0840`) | `+7.4` |
| `GRPO + Myth-Only (3D)` | `0.43` | `-0.2` (`0.8676`) | `+5.4*` (`0.0048`) | `+0.2` (`0.8738`) | `+5.4` |
| `Pure Myth ZERO-Code (3D)` | `0.49` | `+2.6*` (`0.3022`) | `+0.6` (`0.7304`) | `-0.2` (`0.9530`) | `+3.0` |
| `Pure Bible 4D` *(vs All-4 shuf, norm `0.37`)* | `0.42` | `+1.8` (`0.5030`) | `-1.6` (`0.3678`) | `+1.0` (`0.5628`) | `+1.2` (`p=0.7458`) |
| `Pure Logic 4D` *(vs All-4 shuf, norm `0.37`)* | `0.41` | `+0.6` (`0.7786`) | `-0.6` (`0.7022`) | `+1.4` (`0.3628`) | `+1.4` (`p=0.6332`) |
| `Pure Torah 4D` *(norm-matched `0.37`)* | `0.37` | `+0.6` (`0.7432`) | `-1.2*` (`0.2830`) | `+0.6` (`0.6568`) | `0.0` (`p=0.9966`) |
| `Pure Myth-25 4D` *(vs All-4 shuf, norm `0.37`)* | `0.51` | `-1.6*` (`0.5758`) | `+0.2` (`0.9438`) | `-0.8` (`0.7780`) | `-2.2` (`p=0.6444`) |
| `Pure All-4 4D` *(vs All-4 shuf, norm `0.37`)* | `0.54` | `-1.8*` (`0.5720`) | `+0.2` (`0.9444`) | `+0.2` (`0.9254`) | `-1.4` (`p=0.7930`) |
| **Phase B: `GRPO + All-4 (4D) + Code (3D)`** *(per-seed & summary committed!)* | `0.43` | `62.8 / 164` (`38.29%`) | `111.4 / 257` (`43.35%`) | `74.2 / 170` (`43.65%`) | `248.4 / 591` *(matched 4D shuf running in `task-9292`)* |

*\*Note on Row 1 (`GRPO + Code`): In that earliest Pillar 2 vault dump (`vault_stageC_pillar2_5seed_summary.json`), only `mbpp_test_pass1` stored per-task booleans (`boot_p = 0.7230`); `humaneval_bool` and `dev_mbpp_bool` were not recorded cleanly (fixed in all subsequent arms). All 30 Phase A per-seed/per-task JSONs and all 5 Phase B `All-4 + Code` per-seed/per-task JSONs are now committed under `v4_reasoning_unlock/per_seed/` (35/35 verified with 0 boolean-vs-summary mismatches) alongside `vault_jpl4d_grpo_jpl_all4_mega_4d_plus_code_summary.json`.*

- **27-contrast verdict (`F2`):** 17 up, 10 down; seed-significant 3 up, 3 down; **0/27 survive Bonferroni (`p < 0.0019`)**. No arm wins on two coding benchmarks.
- **Note on Phase B noise prediction (`Immediate Action #2`):** `All-4 + Code` 5-seed means landed at `HumanEval = 62.8` (inside the referee's predicted `61–65` noise band) and `dev MBPP = 74.2` (just above `67–73`), `pooled = 248.4/591`. Exact Rule 2 primary contrast (`All-4 + Code` minus its matched 4-depth shuffled placebo, pooled 591 item bootstrap) will be reported verbatim as soon as the active Phase B job reaches `grpo_shuf_all4_mega_4d_plus_code`.

---

## 3. Previously Missing Scripts & Logs (All 22 Now Committed — Zero Unrecoverable)

All scripts scrubbed of local host/user paths and committed under `bench/archetypes/zero_damage_qwen600m/rigorous_retest/scripts/` (plus `v4_reasoning_unlock/research.md` and `research_log.md`):
- **Exp 259 / 259b:** `run_gemma4_scale_velocity.py`, `run_gemma4_31b_control.py`
- **Exp 261:** `extract_ast_dense_6depth.py`
- **Exp 262 / 262b:** `build_myth_corpus.py`, `extract_and_analyze_myth_shape.py`, `run_antimem_control.py`
- **Exp 263 (Pillar 1–3 & `Proc 41–80`):** `verify_proc_compass_5seed.py`, `prep_proc_compass_teachers_mlx.py`, `prep_pillar1_teachers_mlx.py`, `sample_k8_and_extract_06b_cuda.py`, `build_pillar2_rl_tasks.py`, `make_v4_summary_figure.py`, `v4_reasoning_unlock/research.md`, `v4_reasoning_unlock/research_log.md`
- **Exp 264 / 265 / 266:** `build_world_myth_jung_corpus.py`, `extract_world_myth_5fam_mlx.py`, `build_torah_bible_corpus.py`, `extract_torah_bible_5fam_mlx.py`, `build_formal_logic_corpus.py`, `extract_logic_and_jung_5fam_mlx.py`
- **New Referee Audit Scripts:** `run_f7_lexical_baselines.py` (results committed in `v4_reasoning_unlock/referee_f7_baselines_report.json`), `run_f5_f6_referee_checks.py` (staged to run immediately after active CUDA job completes).

---

## 4. `F7` Baselines, Exact-635 HE↔EN & All 7 Single-Model Rows (`referee_f7_baselines_report.json`, `scripts/run_f7_single_model_and_exact635.py`)

### 4.1 Exact `635`-Verse Hebrew↔English *Deuteronomy* (Baselines + All 7 Single Models vs. 5-Family Consensus)
Recomputed on the **exact `635` parallel verses** evaluated in `Exp 265` (zero shared non-space characters `[]`, random chance `0.157%`):

| Model / Baseline (`N = 635` exact verses, zero rotation, zero parallel pairs) | `15%` | `30%` | `50%` | `70%` | `85%` | `90%` |
|---|---:|---:|---:|---:|---:|---:|
| `char_len` NN (`r=0.836`) / `word_count` NN (`r=0.807`) / 2D | `1.10%` / `0.31%` / `0.71%` | — | — | — | — | — |
| 3D `(char_len, word_count, within_passage_pos 0..4)` NN | `3.23%` *(Top-5: `15.75%`)* | — | — | — | — | — |
| `gemma4_31b` *(single model, PCA-256D)* | `0.4%` | `4.0%` | `9.6%` | `6.3%` | `4.2%` | `4.9%` |
| `qwen38_27b` *(single model, PCA-256D)* | `2.1%` | `16.3%` | `13.8%` | `30.9%` | `22.1%` | `16.5%` |
| `inkling2_mini` *(single model, PCA-256D)* | `10.2%` | `12.3%` | `5.9%` | `22.4%` | `12.5%` | `22.6%` |
| `llama31_8b` *(single model, PCA-256D)* | `2.3%` | `5.7%` | `16.5%` | `10.2%` | `5.3%` | `3.9%` |
| `mistral7b` *(single model, PCA-256D)* | `1.3%` | `3.4%` | `6.7%` | `12.4%` | `3.9%` | `1.7%` |
| `phi4_mini` *(single model, blind)* | `1.7%` | `2.5%` | `1.9%` | `1.6%` | `1.5%` | `0.9%` |
| `olmo3_7b` *(single model, blind)* | `0.3%` | `2.1%` | `1.7%` | `2.0%` | `1.4%` | `0.9%` |
| **5-Family Consensus (`GCCA_5F`)** | **`19.1%`** | **`37.5%`** | **`44.3%`** | **`64.9%`** | **`53.7%`** | **`49.6%`** |

- **Result:** 5-family consensus beats **every single individual model by `1.9×–2.7×` at all 6 depths** (`64.9%` vs. best single model `Qwen3.8-27B 30.9%`, `Gemma 4 31B 6.3%`) and beats the exact-`635` 3D length+word+position baseline (`3.23%`) by `20×`. Unwhitened Hebrew `r²` at `70–90%` (`0.137 / 0.045 / 0.012` GPA; `-0.070 / -0.146 / -0.193` GCCA) remains near zero; this is strictly a whitened cosine retrieval property.

### 4.2 180-Story Archetypes (Lexical Baselines + All 7 Single Models vs. 5-Family Consensus Across All 6 Depths)
Hits out of `30` (`Set A` Mythic | `Set B` Causal Control) across `15 / 30 / 50 / 70 / 85 / 90%` depth:

| Model / Baseline (no consensus unless noted) | `Set A` (`15/30/50/70/85/90%`) | `Set A` Mean | `Set B` (`15/30/50/70/85/90%`) | `Set B` Mean |
|---|---|---:|---|---:|
| Word 1–2g / Char 3–5g TF-IDF | `5` / `3` | `4.0` | `6` / `4` | `5.0` |
| `gemma4_31b` *(single, PCA-256D)* | `19 / 23 / 19 / 26 / 27 / 24` | `23.0` | `16 / 24 / 23 / 27 / 24 / 25` | `23.2` |
| `qwen38_27b` *(single, PCA-256D)* | `19 / 21 / 19 / 20 / 20 / 21` | `20.0` | `22 / 27 / 27 / 27 / 24 / 23` | `25.0` |
| `inkling2_mini` *(single, PCA-256D)* | `20 / 24 / 20 / 19 / 26 / 14` | `20.5` | `23 / 27 / 22 / 26 / 23 / 22` | `23.8` |
| `llama31_8b` *(single, PCA-256D)* | `24 / 23 / 24 / 22 / 19 / 19` | `21.8` | `23 / 27 / 27 / 23 / 19 / 19` | `23.0` |
| `mistral7b` *(single, PCA-256D)* | `20 / 28 / 25 / 24 / 23 / 19` | `23.2` | `21 / 26 / 24 / 22 / 20 / 20` | `22.2` |
| `phi4_mini` *(single, blind)* | `18 / 23 / 28 / 25 / 18 / 18` | `21.7` | `22 / 26 / 27 / 21 / 19 / 18` | `22.2` |
| `olmo3_7b` *(single, blind)* | `16 / 23 / 26 / 20 / 20 / 17` | `20.3` | `20 / 23 / 24 / 22 / 18 / 13` | `20.0` |
| **5-Family Consensus (`GPA_5F`)** | `22 / 27 / 24 / 25 / 27 / 24` | **`24.8`** | `24 / 28 / 30 / 28 / 27 / 27` | **`27.3`** |
| **5-Family Consensus (`GCCA_5F`)** | `25 / 27 / 25 / 26 / 25 / 22` | **`25.0`** | `22 / 28 / 30 / 29 / 27 / 24` | **`26.7`** |

- **Result:** 5-family consensus beats every single model on both `Set A` mean (`24.8–25.0` vs. best single `23.2`) and `Set B` mean (`26.7–27.3` vs. best single `25.0`; no single model exceeds `27/30` on `Set B` at any depth, while consensus hits `30/30`), and `Set B` (causal control) beats `Set A` (myth) in `10/12` consensus cells.

### 4.3 `Exp 262b` Anti-Memorization (Full `r²_frob` + `Top-1` at `30 / 50 / 70%`)
- `original_odyssey` (`PPL 10.44`): `GPA r² = 0.568 / 0.487 / 0.389` | `GCCA Top-1 = 99.7% / 99.2% / 97.5%`
- `scrubbed_odyssey` (`PPL 17.93`): `GPA r² = 0.570 / 0.517 / 0.464` | `GCCA Top-1 = 99.8% / 99.6% / 98.8%`
- `brand_new_myths` (`PPL 33.69`): **`GPA r² = +0.042 / -0.203 / -0.715`** | `GCCA Top-1 = 98.9% / 96.0% / 89.2%`

---

## 5. Queued Falsification Checks (`Item 7` — Live Progress; Full Unified Table Coming on Completion)
1. **`F5` Pillar 3 Exact Matched Shuffled Placebo (`p3_scratch_shuf_gpa_delta_decay`, `GPA/delta/w=1.20/decay`, 5 seeds) — COMPLETED!**
   - `shuf_vals = [4.23786, 4.31452, 4.37122, 4.24303, 4.17843]` (mean `4.26901 ± 0.07510`) vs. `true_vals = [4.07474, 4.04331, 4.07290, 4.05689, 4.10054]` (`4.06968 ± 0.02149`):
   - **Exact matched contrast (`5/5` seeds):** **`-0.19934` nats (`CI [-0.30899, -0.08968], t = -5.047`)**, cutting seed SD by `3.5×`.
2. **`F6.1` Scalar Temperature Recalibration Check (`T * logits`, 2-fold CV) — COMPLETED FOR BASE & `Pure All-4` (`s=101`), `Pure Shuf` finishing:**
   - `WikiText-2`: `Base 3.67028 → 3.62183 (T*=1.12)` vs. `Pure All-4 3.65597 → 3.62122 (T*=1.10)` → **`-0.00061` after optimal `T*` (96% was logit softening!)**.
   - `code_eval` (`399` fns, zero Python): `Base 1.23532 → 1.22666 (T*=1.08)` vs. `Pure All-4 1.22335 → 1.21724 (T*=1.08)` → **`-0.00942` (`79%` survives at identical `T*=1.08`)**.
   - `held_myth`: `Base 3.76546 → 3.69655 (T*=1.16)` vs. `Pure All-4 3.70170 → 3.65835 (T*=1.12)` → **`-0.03820` (`60%` survives)**.
3. **In Flight (`task-9292`):** `F6.2` Plain Next-Token CE on `All-4` (`5` seeds, running now) → Phase B exact matched `grpo_shuf_all4_mega_4d_plus_code` (`5` seeds) → Symmetric 4D `All-4 + Code5F` & exact matched 4D placebo (`5` seeds each). Will report all three in one unified Item-7 table with the pre-stated primary test first upon completion.
