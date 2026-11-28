# Referee Audit Response Packet (PR #2 at `e8994bf` → Updated Commit)

Every finding (`F1–F10`) in the referee review was audited directly against committed JSONs and source scripts. We accept the methodological corrections in full, adopt Rules 1–7 for all subsequent work, commit all 22 previously missing scripts/logs, report new `F7` lexical and verse-length baselines computed today, and queue exact `F5`/`F6`/Phase-B matched placebo runs on our CUDA host without interrupting in-flight jobs.

---

## 1. Claims Status Table (`claim | file | test used | status`)

| # | Claim | Primary File(s) | Test Used | Status | Rationale / Action Taken |
|---|---|---|---|---|---|
| C1 | `Exp 257–258`: Proc 41–80 weight-transfer replication failed (`-1.20 pp`) | `exp257b_proc_only_5seed.json` | 5-seed paired `df=4` `t`-CI (`[-2.03, -0.37]`) | **Verified (Retracted Prior Win)** | Accurate; unchanged. |
| C2 | `Exp 257–258`: Plain CE beats alignment on NLL (`16×` Gutenberg, `43×` code); same-family matches cross-family | `exp257_rigorous_summary.json`, `exp258_code_5seed_summary.json` | 5-seed paired `t`-CI | **Verified** | Accurate; unchanged. |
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
| `GRPO + Code (3D)` | `~0.42` | `+1.6` (`0.43`) | `-0.6` (`0.81`) | `0.0` (`1.00`) | `+1.0` |
| `GRPO + Myth+Code (3D)` | `~0.43` | `+3.8*` (`0.0192`) | `+0.4` (`0.89`) | `+3.2` (`0.12`) | `+7.4` |
| `GRPO + Myth-Only (3D)` | `0.43` | `-0.2` (`0.8676`) | `+5.4*` (`0.0048`) | `+0.2` (`0.8738`) | `+5.4` |
| `Pure Myth ZERO-Code (3D)` | `0.49` | `+2.6*` (`0.3022`) | `+0.6` (`0.7304`) | `-0.2` (`0.9530`) | `+3.0` |
| `Pure Bible 4D` *(vs All-4 shuf, norm `0.37`)* | `0.42` | `+1.8` (`0.5030`) | `-1.6` (`0.3678`) | `+1.0` (`0.5628`) | `+1.2` |
| `Pure Logic 4D` *(vs All-4 shuf, norm `0.37`)* | `0.41` | `+0.6` (`0.7786`) | `-0.6` (`0.7022`) | `+1.4` (`0.3628`) | `+1.4` |
| `Pure Torah 4D` *(norm-matched `0.37`)* | `0.37` | `+0.6` (`0.7432`) | `-1.2*` (`0.2830`) | `+0.6` (`0.6568`) | `0.0` |
| `Pure Myth-25 4D` *(vs All-4 shuf, norm `0.37`)* | `0.51` | `-1.6*` (`0.5758`) | `+0.2` (`0.9438`) | `-0.8` (`0.7780`) | `-2.2` |
| `Pure All-4 4D` *(vs All-4 shuf, norm `0.37`)* | `0.54` | `-1.8*` (`0.5720`) | `+0.2` (`0.9444`) | `+0.2` (`0.9254`) | `-1.4` |
| **Phase B: `GRPO + All-4 (4D) + Code (3D)`** | `0.43` | `62.8 / 164` (`38.29%`) | `111.4 / 257` (`43.35%`) | `74.2 / 170` (`43.65%`) | `248.4 / 591` *(matched 4D shuf queued in active run!)* |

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

## 4. New `F7` Baselines & Full Condition Tables (`referee_f7_baselines_report.json`)

1. **Hebrew↔English *Deuteronomy* (`N = 640` aligned verses, chance `0.156%`, zero shared non-space chars `[]`):**
   - `char_len` NN (`r = 0.838`): `0.94%` Top-1 / `3.59%` Top-5
   - `word_count` NN (`r = 0.809`): `0.47%` Top-1 / `2.81%` Top-5
   - 2D `(char_len, word_count)` NN: `0.78%` Top-1 / `3.12%` Top-5
   - 3D `(char_len, word_count, within_passage_pos 0..4)` NN: `3.59%` Top-1 / `15.47%` Top-5
   - **5-family consensus direct cosine (`70%` depth):** `64.88%` Top-1 / `84.09%` Top-5 (`18×` above 3D length+word+position).
   - **Honest unwhitened Hebrew `r²` (blind `Phi-4 + OLMo 3`, 15–90%):** `GPA_5F r² = 0.372 / 0.300 / 0.144 / 0.137 / 0.045 / 0.012` (`GCCA_5F r² = +0.111 / +0.061 / -0.036 / -0.070 / -0.146 / -0.193`). High alignment at 70–90% is strictly a whitened retrieval / cosine property, not unwhitened `r²`.
2. **180-Story Archetypes (`Set A` Mythic vs `Set B` Causal Control, 30 items each):**
   - Lexical baselines fail adversarially: **Word 1–2 gram TF-IDF** = `5/30 (16.7%)` Set A, `6/30 (20.0%)` Set B; **Char 3–5 gram TF-IDF** = `3/30 (10.0%)` Set A, `4/30 (13.3%)` Set B.
   - **Full 12-cell consensus table (`GPA_5F` / `GCCA_5F`):**
     - `15%`: Set A `22, 25` vs Set B `24, 22`
     - `30%`: Set A `27, 27` vs Set B `28, 28`
     - `50%`: Set A `24, 25` vs Set B `30, 30`
     - `70%`: Set A `25, 26` vs Set B `28, 29`
     - `85%`: Set A `27, 25` vs Set B `27, 27`
     - `90%`: Set A `24, 22` vs Set B `27, 24`
     - Mean across 12 cells: `Set A = 24.9/30 (83.1%)`, `Set B = 27.0/30 (90.0%)`; non-mythic causal control beats mythic set in 10/12 cells.
3. **`Exp 262b` Anti-Memorization (Full `r²_frob` + `Top-1` at `30 / 50 / 70%`):**
   - `original_odyssey` (`PPL 10.44`): `GPA r² = 0.568 / 0.487 / 0.389` | `GCCA Top-1 = 99.7% / 99.2% / 97.5%`
   - `scrubbed_odyssey` (`PPL 17.93`): `GPA r² = 0.570 / 0.517 / 0.464` | `GCCA Top-1 = 99.8% / 99.6% / 98.8%`
   - `brand_new_myths` (`PPL 33.69`): **`GPA r² = +0.042 / -0.203 / -0.715`** | `GCCA Top-1 = 98.9% / 96.0% / 89.2%`

---

## 5. Pending GPU Falsifications (Queued Immediately After In-Flight Run Completes — Zero Active Jobs Stopped)
1. **Phase B Matched 4-Depth Shuffled Placebo (`grpo_shuf_all4_mega_4d_plus_code`, 5 seeds)** → completes Rule 2 primary contrast (`All-4 + Code` vs matched placebo, pooled 591 item bootstrap).
2. **`run_f5_f6_referee_checks.py` (~8 min):**
   - **F6.1 Scalar Temperature Recalibration Check (`T * logits` on Base AND on `Pure All-4` / `Pure Shuf`)** across `WikiText-2`, `code_eval`, and *Odyssey*+*Phantastes* (2-fold CV & oracle upper bound).
   - **F5 Pillar 3 Exact Matched Shuffled Control (`p3_scratch_shuf_gpa_delta_decay`, `GPA / delta / w=1.20 / decay`, 5 seeds)**.
   - **F6.2 Plain Next-Token CE on exact same `All4-Mega` passages (`5` seeds)**.
3. **Never-Scored Out-of-Sample Confirmation (`F1`, `F3`):** Generate fresh never-scored reasoning & coding items, commit SHA-256 hash prior to scoring, and score once.
