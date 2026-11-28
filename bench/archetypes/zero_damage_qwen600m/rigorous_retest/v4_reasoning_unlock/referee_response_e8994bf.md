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
| C7 | Transition alignment improves `WikiText-2` (`-0.0037` to `-0.0224`) & `code_eval` (`-0.0022` to `-0.0124`) vs shuffled | `vault_stageC_*`, `vault_jpl4d_pure_*`, `referee_f5_f6_falsification_report.json` | `F6.1` 2-fold CV temp scaling (`T*`); `F6.2` 5-seed plain CE on `All-4` | **WikiText-2: Retracted as Temp Softening (`96%`) / `code_eval` (`79%`) & Myth (`60%`): Exploratory** | `F6.1`: On `WikiText-2`, `Pure All-4 s101` (`3.62122` at `T*=1.10`) matches `Base` (`3.62183` at `T*=1.12`) and `Shuf` (`3.62125`) — **`96–99.8%` was logit temperature softening**. On unseen `code_eval` (`-0.00942` vs Base, `-0.00984` vs Shuf at identical `T*=1.08`, `79–81%` survives) and *Odyssey* (`-0.03820`, `60%` survives). `F6.2`: Plain CE on identical `All-4` text gets `3–6×` deeper NLL (`WT2 3.1498`, `code 1.2021`, `myth 3.5403`, `fro=0.74`) while dropping pooled coding `-8.8` tasks (`233.2` vs Base `242.0`) and `Proc -2.7 pp`. |
| C8 | `Pillar 3` (`30.53M` scratch, `1,000` steps): `-0.20` nats (`~18%` PPL cut) vs `CE-only` & matched shuffled | `vault_stageB_pillar3_5seed_summary.json`, `referee_f5_f6_falsification_report.json`, `per_seed/p3_p3_scratch_shuf_gpa_delta_decay_s10*.json` | 5-seed paired `df=4` `t`-CI vs BOTH `CE-only` and exact matched shuffled | **Verified at 30M & 1,000 Steps (Scale-Up Pre-Registered)** | `F5` passed: exact matched shuffled (`4.26901 ± 0.07478`) is level with `CE-only` (`4.27159`); true `GPA/delta/w=1.20/decay` (`4.06968 ± 0.02149`) beats BOTH by `-0.2019` vs CE (`CI [-0.2435, -0.1603]`) and `-0.1993` vs matched shuf (`CI [-0.3090, -0.0897]`, `t=-5.047`, `5/5` seeds). Scoped strictly to 30M & 1k steps; scale-up pre-registered in `prereg_pillar3_scaleup.md`. |
| C9 | `Exp 262b`: "Proving memorization dilutes cross-family geometry" | `exp262b_antimem_cross_myth_report.json` | `r²_frob` & `Top-1` across 3 pools | **Retracted ("proving memorization dilutes") → Exploratory (Full Metrics Reported)** | `F7`: `brand_new_myths` has negative unwhitened `r²` (`+0.042 / -0.203 / -0.715`) while retaining high whitened `Top-1` (`98.9% / 96.0% / 89.2%`). Both `r²` and `Top-1` now reported for all 3 pools; causal claim retracted. |
| C10 | `Exp 265`: Zero-shot Hebrew↔English *Deuteronomy* matching (`64.9%` HE→EN / `58.9%` sym at 70% depth) | `torah_bible_myth_platonic_shape_report.json`, `referee_f7_baselines_report.json` | Exact-635 baselines, full-dim `native_centered_direct`, single-view ZCA whitening, no-align 5-view whitened ensembles | **Alignment Advantage Falsified → Whitening + Multilingual Ensemble Effect** | `F7` Follow-Up Items 1–2: Full-dim single `Qwen3.8-27B` alone hits `52.8%` (`1.2–1.6×` margin vs `Exp 265` HE→EN, not `1.9–2.7×`); single-view ZCA whitening lifts `Qwen3.8-27B` to `55.0%` at `70%` and `Gemma 4 31B` to `40.4%` at `30%` (beating `GCCA_5F 38.5%`). Crucially, a **no-alignment 5-view whitened cosine average (`no_align_sim_avg`) beats `GCCA_5F` at ALL 6/6 depths** (`24.4 / 45.0 / 47.0 / 60.8 / 57.0 / 53.7%` vs `20.5 / 38.5 / 42.8 / 58.9 / 45.2 / 41.6%`). Small blind models (`Phi-4-mini`, `OLMo 3`) score `1–4%` unwhitened (`1–10%` whitened): effect tracks large multilingual models + whitening + ensembling, NOT GCCA alignment. |
| C11 | `Exp 266`: 180-story Archetype discrimination (`Set A` Mythic vs `Set B` Causal control) | `formal_logic_and_jung_5fam_report.json`, `referee_f7_baselines_report.json` | Exact `N=30` paired McNemar + 10k bootstrap vs best single model; TF-IDF baselines | **Exploratory (Single Models Do Most Of It; Set A Consensus Lift NS)** | `F7` Follow-Up Item 3: Single-model means are `20.0–23.2/30` (`Set A`) and `20.0–25.0/30` (`Set B`), with `Set B > Set A` in `5/7` single models too. At every individual depth (24 exact McNemar tests), consensus vs best single is **not significant** (`p = 0.219–1.000`). Depth-averaged (`N=30` paired bootstrap): `Set A` consensus lift is **not significant** (`GPA +1.67, p=0.173`; `GCCA +1.83, p=0.223`); `Set B` (causal control) adds `+2.33` (`GPA, p=0.025`) / `+1.67` (`GCCA, p=0.036`). |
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
| **Phase B: `GRPO + All-4 (4D) + Code (3D)`** *(vs. exact matched 4D shuf, 5 seeds committed)* | `0.43` vs `0.40` | `+0.6` (`0.7894`) | `+2.2` (`0.2282`) | `+3.0` (`0.1008`) | **`+5.8` (`p=0.0700`, seed CI `[-6.91, +18.51]`, NULL)** |
| **Symmetric 4D: `GRPO + All-4 (4D) + Code-5Fam (4D)`** *(vs. exact matched 4D shuf, 5 seeds committed)* | `0.42` vs `0.39` | `+1.6` (`0.3610`) | `+2.0` (`0.3448`) | `+5.0*` (`0.0140`) | **`+8.6*` (`p=0.0094`, seed CI `[+2.48, +14.72]`; non-dev `421` = `+3.6, p=0.1730` NULL; trails `plain_grpo 175.6` on non-dev `421`!)** |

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
- **New Referee Audit Scripts:** `run_f7_lexical_baselines.py` (results committed in `v4_reasoning_unlock/referee_f7_baselines_report.json`), `run_f5_f6_referee_checks.py`, `run_f6_canonical_and_dose_matched.py` (Items 7–8), and `run_exp257_cancellation_diagnostic_cuda.py` (post-hoc Exp 257 downstream-cancellation diagnostic logged under Deviations in `prereg_missing_part.md`).

---

## 4. `F7` Baselines, Exact-635 HE↔EN Fair Whitening/Ensemble Controls & Paired Archetype Tests (`referee_f7_baselines_report.json`, `scripts/run_f7_single_model_and_exact635.py`, `scripts/run_f7_whitened_and_paired_tests.py`)

### 4.1 Exact `635`-Verse Hebrew↔English *Deuteronomy* (All Fair Controls: Full-Dim Single, Single-View Whitened, No-Alignment 5-View Ensemble vs. `GCCA_5F`)
Recomputed on the **exact `635` parallel verses** evaluated in `Exp 265` (zero shared non-space characters `[]`, random chance `0.157%`). All rows below except the final legacy one-directional (`HE→EN`) row use identical **symmetric bidirectional** `0.5*(HE→EN + EN→HE)` Top-1 retrieval:

| Model / Fair Control (`N = 635` exact verses, zero rotation, zero parallel pairs) | `15%` | `30%` | `50%` | `70%` | `85%` | `90%` |
|---|---:|---:|---:|---:|---:|---:|
| `char_len` NN (`r=0.836`) / `word_count` NN (`r=0.807`) / 2D | `1.10%` / `0.31%` / `0.71%` | — | — | — | — | — |
| 3D `(char_len, word_count, within_passage_pos 0..4)` NN | `3.23%` *(Top-5: `15.75%`)* | — | — | — | — | — |
| Best single model — `PCA-256D` unwhitened (`referee_f7_baselines_report.json`) | `10.2%` | `16.3%` | `16.5%` | `30.9%` | `22.1%` | `22.6%` |
| **Best single model — `native_centered_direct` (full dim, unwhitened, Item 1)** | **`14.5%`** *(Ink2)* | **`26.0%`** *(Ink2)* | **`27.7%`** *(Lla3.1)* | **`52.8%`** *(Q38-27B)* | **`35.0%`** *(Q38-27B)* | **`34.5%`** *(Ink2)* |
| **Best single model — single-view ZCA whitened (`fit_whitened_gcca` 1 view, Item 2a)** | **`17.9%`** *(Q38-27B)* | **`40.4%`** *(G4-31B)* | **`37.3%`** *(Q38-27B)* | **`55.0%`** *(Q38-27B)* | **`41.1%`** *(Q38-27B)* | **`40.6%`** *(Ink2)* |
| **No-alignment 5-view whitened `concat` (`[W1..W5]`, 1280D, zero GCCA SVD, Item 2b)** | **`24.2%`** | **`45.4%`** | **`45.2%`** | `57.5%` | **`53.4%`** | **`47.3%`** |
| **No-alignment 5-view whitened `sim_avg` (mean of 5 cosine mats, zero align, Item 2b)** | **`24.4%`** | **`45.0%`** | **`47.0%`** | **`60.8%`** | **`57.0%`** | **`53.7%`** |
| 5-Family Consensus `GCCA_5F` *(symmetric bidirectional — exact apples-to-apples)* | `20.5%` | `38.5%` | `42.8%` | `58.9%` | `45.2%` | `41.6%` |
| 5-Family Consensus `GCCA_5F` *(legacy `Exp 265` one-directional `HE→EN` only)* | `19.1%` | `37.5%` | `44.3%` | `64.9%` | `53.7%` | `49.6%` |
| Blind small single models — `phi4_mini` *(native / whitened)* | `2.9%` / `7.2%` | `3.9%` / `5.6%` | `4.0%` / `10.1%` | `2.9%` / `9.1%` | `2.8%` / `9.4%` | `1.7%` / `8.1%` |
| Blind small single models — `olmo3_7b` *(native / whitened)* | `0.5%` / `0.9%` | `3.2%` / `2.7%` | `3.5%` / `6.8%` | `3.9%` / `10.2%` | `3.1%` / `6.2%` | `2.3%` / `3.5%` |

- **Decisive Falsification Result (Items 1 & 2):**
  1. Comparing full-dim unwhitened `native_centered_direct` (`14.5 / 26.0 / 27.7 / 52.8 / 35.0 / 34.5%`) against `Exp 265` `HE→EN` consensus (`19.1–64.9%`) narrows the margin to **`1.2–1.6×`** (not `1.9–2.7×`; `1.1–1.5×` on symmetric `GCCA_5F`).
  2. Applying the **exact same single-view whitening** (`fit_whitened_gcca` on 1 view) lifts single models sharply (`Gemma 4 31B = 40.4%` at `30%`, already beating `GCCA_5F 38.5%`; `Qwen3.8-27B = 55.0%` at `70%`, within `3.9 pp` of `GCCA_5F 58.9%`).
  3. **A no-alignment 5-view whitened cosine average (`no_align_sim_avg`) beats `GCCA_5F` at ALL 6/6 depths** (`24.4 / 45.0 / 47.0 / 60.8 / 57.0 / 53.7%` vs. `20.5 / 38.5 / 42.8 / 58.9 / 45.2 / 41.6%`), and direct concatenation (`no_align_concat`) beats `GCCA_5F` at `5/6` depths! Thus **whitening + ensembling large multilingual models accounts for the entire retrieval gain; cross-family GCCA alignment does NOT add cross-script retrieval accuracy beyond a no-alignment whitened ensemble**.
  4. **Not universal across families:** `Phi-4-mini` and `OLMo 3` score only `1–4%` unwhitened (`1–10%` whitened) at every depth. Unwhitened Hebrew `r²` at `70–90%` (`0.137 / 0.045 / 0.012` GPA; `-0.070 / -0.146 / -0.193` GCCA) remains near zero.

### 4.2 180-Story Archetypes (Lexical Baselines, All 7 Single Models & Exact Paired Per-Item Tests Across All 6 Depths — Item 3)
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
| **5-Family Consensus (`GPA_5F`)** | `22 / 27 / 24 / 25 / 27 / 24` | `24.8` | `24 / 28 / 30 / 28 / 27 / 27` | `27.3` |
| **5-Family Consensus (`GCCA_5F`)** | `25 / 27 / 25 / 26 / 25 / 22` | `25.0` | `22 / 28 / 30 / 29 / 27 / 24` | `26.7` |

**Exact Paired Per-Item Tests (`N = 30` items, consensus minus best single model; `referee_f7_baselines_report.json`):**
- **Depth-averaged across all 6 depths (`10,000`-resample paired bootstrap over `30` items vs. best overall single model):**
  - `Set A` (Mythic, vs. `mistral7b = 23.17/30`): `GPA_5F = 24.83` (`+1.67` items, 95% CI `[-0.67, +4.17]`, **`boot p = 0.1726`, ns**); `GCCA_5F = 25.00` (`+1.83` items, CI `[-1.00, +4.50]`, **`boot p = 0.2230`, ns**).
  - `Set B` (Causal control, vs. `qwen38_27b = 25.00/30`): `GPA_5F = 27.33` (`+2.33` items, CI `[+0.33, +4.50]`, `boot p = 0.0246`); `GCCA_5F = 26.67` (`+1.67` items, CI `[+0.17, +3.33]`, `boot p = 0.0360`).
- **Per-depth exact McNemar two-sided tests (`24` tests = `6` depths × `2` sets × `2` consensus methods vs. best single model at that depth):** **0/24 reach `p < 0.05`** (all exact McNemar `p` range `0.2188–1.0000`). At `30/50/70%` on `Set A`, consensus trails the best single model (`mistral7b 28`, `phi4_mini 28`, `gemma4_31b 26`) by `0` to `-4` items (`p = 0.219–1.000`); at `50%` on `Set B`, `30/30` vs. `qwen38_27b 27/30` is `3W/0L` (exact McNemar `p = 0.2500`).
- **Honest verdict:** Single models alone already achieve `20–25/30` (`Set B > Set A` in `5/7` single models as well); consensus adds ~`1.7–2.3` items on average, which is **not statistically significant on `Set A` (mythic)** (`p = 0.17–0.22`) or at any single depth, and reaches marginal `p = 0.025–0.036` only on depth-averaged `Set B` (causal control).

### 4.3 `Exp 262b` Anti-Memorization (Full `r²_frob` + `Top-1` at `30 / 50 / 70%`)
- `original_odyssey` (`PPL 10.44`): `GPA r² = 0.568 / 0.487 / 0.389` | `GCCA Top-1 = 99.7% / 99.2% / 97.5%`
- `scrubbed_odyssey` (`PPL 17.93`): `GPA r² = 0.570 / 0.517 / 0.464` | `GCCA Top-1 = 99.8% / 99.6% / 98.8%`
- `brand_new_myths` (`PPL 33.69`): **`GPA r² = +0.042 / -0.203 / -0.715`** | `GCCA Top-1 = 98.9% / 96.0% / 89.2%`

---

## 5. Completed `F5` & `F6` Falsification Results (`referee_f5_f6_falsification_report.json`) & In-Flight Phase B Queue

All `F5` and `F6` results are now **committed to JSON** (`v4_reasoning_unlock/referee_f5_f6_falsification_report.json` + 5 per-seed scratch placebo files under `v4_reasoning_unlock/per_seed/p3_p3_scratch_shuf_gpa_delta_decay_s10*.json`):

| Check | Arm / Control | Primary / Key Metric | Result (`mean ± sd`, 95% CI) | Honest Verdict |
|---|---|---|---|---|
| **Item 4 / `F5`: Pillar 3 Exact Matched Scratch Placebo** (`30.53M`, `1,000` steps, `5` seeds) | `true GPA/delta/w=1.20/decay` vs. **exact matched shuffled** (`p3_scratch_shuf_gpa_delta_decay`) & `CE-only` | `code_eval` NLL (`399` fns; secondary/dev-tuned) | True: `4.06968 ± 0.02149` (`[4.07474, 4.04331, 4.07290, 4.05689, 4.10054]`) <br> Matched Shuf: `4.26901 ± 0.07478` (`[4.23786, 4.31452, 4.37122, 4.24303, 4.17843]`) <br> `CE-only`: `4.27159 ± 0.05038` <br> **True − Matched Shuf:** **`-0.19934`** (`CI [-0.30899, -0.08968], t=-5.047`, `5/5` seeds) <br> **True − CE-only:** **`-0.20191`** (`CI [-0.2435, -0.1603], t=-13.47`, `5/5` seeds) | **Passed every control tested so far at 30M parameters and 1,000 steps (`-0.20` nats, `~18%` PPL cut, `3.5×` lower seed SD).** Matched shuffled (`4.2690`) is level with `CE-only` (`4.2716`). Full `1k–20k` scale-up with new never-scored split, `Llama-only`, `Qwen3-8B` logit KD, and compute-matched CE is pre-registered in [prereg_pillar3_scaleup.md](prereg_pillar3_scaleup.md). |
| **`F6.1`: Scalar Temperature Recalibration** (`T * logits`, 2-fold CV, `s=101`) | `Base` vs. `Pure All-4` (`fro=0.54`) vs. `Pure Shuf` (`fro=0.37`) | Post-`T*` residual NLL | **`WikiText-2`:** `Base 3.67028→3.62183 (T*=1.12)` vs. `All-4 3.65597→3.62122 (T*=1.10)` vs. `Shuf 3.66919→3.62125 (T*=1.12)` → **residual `-0.00061` vs Base / `-0.00003` vs Shuf (`96–99.8%` temp softening!)** <br> **`code_eval` (`399`, zero Python):** `Base 1.23532→1.22666 (T*=1.08)` vs. `All-4 1.22335→1.21724 (T*=1.08)` vs. `Shuf 1.23555→1.22708 (T*=1.08)` → **residual `-0.00942` vs Base (`79%` survives) / `-0.00984` vs Shuf (`81%` survives) at identical `T*=1.08`!** <br> **`held_myth`:** `Base 3.76546→3.69655 (T*=1.16)` vs. `All-4 3.70170→3.65835 (T*=1.12)` → **residual `-0.03820` (`60%` survives)** | **`WikiText-2` gain is retracted as pure logit temperature softening (`96%`).** Unseen `code_eval` (`79–81%`) and *Odyssey* (`60%`) survive optimal temperature scaling. |
| **`F6.2`: Plain Next-Token CE on Identical `All-4` Passages** (`5` seeds, `fro=0.74`) | `pure_ce_all4_mega` (`5` seeds `101–105`) vs. `Base` & `Pure All-4` | NLL & Coding (`591` tasks) & `Proc` | `WT2 = 3.14984 ± 0.00249` (`-0.1412` vs Base) <br> `code_eval = 1.20205 ± 0.00127` (`-0.0333` vs Base) <br> `held_myth = 3.54028 ± 0.00371` (`-0.2252` vs Base) <br> `HE 34.88% (57.2)` / `MBPP-T 41.95% (107.8)` / `dev 40.12% (68.2)` → **Pooled `233.2/591` (`-8.8` vs Base `242.0`)**, `Proc 37.30% (-2.7 pp)` | Plain CE beats alignment by `3–6×` on NLL (consistent with `Exp 257b/258`) at a larger weight shift (`fro=0.74` vs `0.54`) and at the cost of `-8.8` pooled coding tasks and `-2.7 pp` `Proc`. |
| **Phase B Matched Placebo (`grpo_shuf_all4_mega_4d_plus_code`, 5/5 committed)** | `GRPO + All-4 (4D) + Code (3D)` vs. exact matched 4D shuffled (`5` paired seeds) | **Pre-stated Primary (Rule 2):** Pooled `591` tasks (item bootstrap) | True: `248.40/591` (`HE 62.8, MBPP-T 111.4, dev 74.2`) vs. Shuf: `242.60/591` (`HE 62.2, MBPP-T 109.2, dev 71.2`) <br> **Δ Pooled 591:** `+5.80` tasks (`[+3, -2, -5, +18, +15]`, **seed CI `[-6.91, +18.51]`, `t=+1.27`**, **item boot CI `[-0.40, +11.80]`, `boot_p=0.0700`**) <br> `Proc 41–80`: `41.80%` vs `39.90%` (`+1.90 pp`, seed `t=+5.73`, **item boot CI `[-2.00, +10.40]`, `boot_p=0.2132`**) <br> `WT2`: `3.2615` vs `3.2876` (`-0.0261`); `code_eval`: `1.2233` vs `1.2342` (`-0.0109`) | **NULL on primary metric (`Pooled 591`, both CIs cross `0`) and NULL at item level on `Proc 41–80` (`p=0.2132`).** |
| **Symmetric 4D (`grpo_jpl_all4_4d_plus_code5f_4d` vs. matched 4D shuf, 5/5 committed; `Exp 267` committed)** | `GRPO + All-4 (4D) + Code-5Fam (4D)` vs. exact matched 4D shuffled & `plain_grpo` (`5` paired seeds) | Pooled `591` & non-dev `421` (`HE+MBPP-T`), `Proc 41–80` | True: `248.20/591` (`HE 63.6, MBPP-T 110.4, dev 74.2`, `fro=0.422`) vs. Shuf: `239.60/591` (`HE 62.0, MBPP-T 108.4, dev 69.2`, `fro=0.386`) <br> **Δ Pooled 591 (True − Shuf):** `+8.60` tasks (`+1.46 pp`, `[+11, +2, +11, +5, +14]`, **seed CI `[+2.48, +14.72]`, `t=+3.90`**, **item boot CI `[+2.20, +15.20]`, `boot_p=0.0094`**) <br> **Non-dev `421` (`HE+MBPP-T`):** True `174.0` vs. Shuf `170.4` (`+3.60`, seed CI `[-2.39, +9.59]`, item CI `[-1.60, +9.00]`, **`boot_p=0.1730` NULL**) — AND **`plain_grpo` (`175.6/421`, `242.8/591`) beats True on non-dev `421`!** <br> `Proc 41–80`: `41.40%` vs `39.80%` (`+1.60 pp`, item `boot_p=0.2828` NULL). <br> **`Exp 267` (`code_5fam_6depth_report.json`):** `GPA_5Fam` blind `r² = 0.705 / 0.675 / 0.654 / 0.572 / 0.579 / 0.551` across `15–90%` (trails `GPA_3Orig` `0.725–0.563` at `5/6` depths). | **Pooled `591` clears `p=0.0094` vs. matched shuffled solely via `dev MBPP` (`+5.0`, `p=0.014`) plus shuffled slipping `-5.2` below `plain_grpo` on non-dev `421`; non-dev `421` is NULL (`p=0.173`) and trails `plain_grpo` (`174.0` vs. `175.6`).** Not a fresh-vault gain. |

---

## 6. Pre-Registration for From-Scratch Scale-Up (`prereg_pillar3_scaleup.md`)

Before executing any scale-up training or scoring, all 5 referee design requirements are fixed in writing in [prereg_pillar3_scaleup.md](prereg_pillar3_scaleup.md):
1. **New never-scored primary split:** `fresh_code_vault_1000` (`1,000` AST-verified Python functions from `KodCode/KodCode-V1`, decontaminated against `HumanEval`, `MBPP`, and `Exp 258`, SHA-256 hash committed before scoring; `code_eval 399` secondary; `5` paired seeds + 10k 1,000-fn bootstrap).
2. **Learning curve & pre-stated usefulness bar at `20k`:** Dedicated runs at `1k, 2k, 5k, 10k, 20k` steps; persistent useful gain requires `<= -0.05` nats vs. `CE-only` and `Matched Shuffled` and `<= -0.03` nats vs. `Compute-Matched CE` (all CIs excluding `0`, `p < 0.01`); `> -0.02` or losing to compute-matched CE explicitly classifies Pillar 3 as an early-training regularizer only.
3. **Scaled data + best checkpoint:** `48,000`-function training corpus (`0.25 → 5.00` epochs across `1k → 20k` steps) AND best-`fresh_code_val_500` checkpoint reported alongside final checkpoint.
4. **All 6 arms at every step count:** `CE-only`, `True Consensus (3-Fam GPA Δh)`, `Matched Shuffled`, `Llama-Only Teacher (Llama 3.1 8B Δh)`, `Same-Tokenizer Logit KD` (**`Qwen/Qwen3-8B`**, verified byte-identical `tokenizer.json` ETag `6aec3963…`, `151,669` vocab, matching `Llama 3.1` 8B scale), and `Compute-Matched CE-only`.
5. **Full compute accounting:** One-time extraction time/FLOPs, per-step overhead (`ms/step`), training-wall-clock-matched `CE-only` (`ce_cm_train`) at every step count, AND unamortized end-to-end total-compute-matched `CE-only` (`ce_cm_total`) at `20k` steps.
