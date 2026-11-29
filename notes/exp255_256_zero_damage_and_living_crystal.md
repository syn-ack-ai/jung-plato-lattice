# Research Notes & Post-Audit Re-Test: Experiments 255–263 — Jung-Plato Lattice (`JPL`) Shape Transfer, 31B Universal Geometry, Anti-Memorization Controls, and v4 Reasoning Unlock

> **Official Terminology (`JPL`):** Throughout this repository and all subsequent experiments, we use **`JPL` (Jung-Plato Lattice)** as the single unified name for the cross-family universal transition manifold (`GPA` / `Whitened GCCA`) crystallized from a given domain canon — labeling the canon directly as **`JPL-Code`** (Python), **`JPL-Myth`** (public-domain mythic epics), **`JPL-Torah (HE)`** (Biblical Hebrew Torah), **`JPL-Bible (EN)`** (English KJV Bible), **`JPL-Logic`** (public-domain formal/symbolic logic), and multi-canon blends (e.g., **`JPL-Myth+Code`**, **`JPL-Combined`**).
>
> **Post-Audit & v4 Status:** Following adversarial review of the initial PR #2 draft (`fd6bac7`), every confirmed methodological, statistical, evaluator, security, and hygiene defect was fixed and re-tested from scratch in **Experiments 257–263** (`bench/archetypes/zero_damage_qwen600m/rigorous_retest/`). All headline conclusions below reflect exact-FP32, 5-seed paired re-tests on untouched third-party benchmarks (`HumanEval 164`, `MBPP Sanitized Test 257`, `WikiText-2 Raw Test 62`, unseen `Proc 41–80`) with sample standard deviations (`ddof=1`), paired `df=4` 95% confidence intervals, and 10,000-resample cluster/item bootstraps. Earlier Exp 256 exploratory autoresearch logs are retained strictly as historical development records, with all prior overclaims explicitly corrected.

---

## 1. Revised Executive Summary (What the Data Actually Support)

### What Holds Cleanly Under 5-Seed Paired Controls (`Exp 257`, Exact FP32, `bwrap` Sandbox)
1. **Large Cross-Family Blind Geometric Transfer at Near-Zero SWE Bug-Detection Margin Drift:**
   - Using Native-Frame Cooperative Interior Realignment (`L2..L20` `o_proj + down_proj` rank-24 LoRA, `ce_w = 0.0`, stratified `400 gut + 400 proc + 400 chat` native PCA frame, exact FP32 merge with verified `max KL(unmerged || merged) ≤ 5×10⁻⁹`), `Qwen/Qwen3-0.6B` moves **`+6.84 ± 0.10 pts`** (`L8`, 30% depth) and **`+9.86 ± 0.06 pts`** (`L14`, 50% depth) closer to strictly unseen blind judges (`Phi-4-mini` and `OLMo 3 7B`) under the exact `plato_data.py` un-renormalized OOF `r2_frob = 1 - SSE/SST` metric (`t = +137.0 / +210.8` vs. matched-norm random LoRA; `t = +70.1 / +89.4` vs. within-domain shuffled targets). Note that `shuffle_within_domain` moves weights `34%` farther than `true_stratified_r3` (`||ΔW||_F = 4.723` vs. `3.535`), so `random_lora_matched` (`3.535`) is the norm-matched control.
   - Under the fixed symmetric untruncated `SWE-240` evaluator (`autojunk=False`, edit-centered `<=1024`-tok window, zero empty-mask deletion fallback; Base = `219/240 = 91.25%`, margin `+0.3073`), only 5–6 of 240 pairs ever flip across arms: both `true_stratified_r3` (`220–221/240`, `+0.67 ± 0.23 pp`) and `random_lora_matched` (`220/240` on all `5/5` seeds, `+0.42 ± 0.00 pp`) sit slightly above Base while `true_gut_only` is below Base on `2/5` seeds (`218, 219, 221, 218, 221`). Continuous SWE margin for `true_stratified_r3` is indistinguishable from matched-norm random LoRA (`Δ = -0.00013`, `t = -0.27`, 89-repo bootstrap `p = 0.165`) and slightly above within-domain shuffled (`+0.00063`, `t = +2.99`, though shuffled has a `34%` larger update norm).
2. **In-Domain Held-Out Gutenberg Fluency (`ce_w = 0.0`) & Cross-Family Python-Coding Geometry (Plus Same-Family & Plain-CE Controls, `Exp 257b`):**
   - Prose shape transfer (`Exp 257`) lowers held-out Gutenberg NLL by **`-0.00658 ± 0.00155` nats** (`-0.00683` vs. Random, `t = -4.27`, passage bootstrap `p < 0.0001`; `-0.00330` vs. Shuffled, `t = -6.58`, bootstrap `p = 0.0274`).
   - Follow-up 5-seed controls (`Exp 257b`, `proc_unseen_and_ablations_summary.json`) put this in exact context: a **same-family teacher** (`Qwen/Qwen3-1.7B`, `ce_w = 0.0` on audited Gutenberg) achieves the same `held_gut` NLL gain (`-0.00513` vs. `-0.00559`, `p = 0.47`) with **zero WikiText-2 penalty** (`+0.00028` vs. Base; `-0.00123` vs. Random, `p < 0.0001`), while **plain next-token CE** on the exact same Gutenberg passages (`plain_ce_gut`, `ce_w = 0.50, kl_w = 3.20`, zero geometry) achieves a `16×` larger `held_gut` drop (`-0.09474`) and *improves* modern WikiText-2 (`-0.05164`), though with virtually zero cross-family geometric transfer (`L8 +0.4 / L14 +1.0 pts` vs. `+6.8 / +9.9 pts` for `true_stratified_r3`).
   - Python-coding geometry (`Exp 258`, 3-family `GPA_R3` across `Gemma 4 E4B + Llama 3.1 8B + Mistral 7B` on `1,997` decontaminated algorithmic Python functions, split by function) exhibits high blind OOF alignment against unseen `Phi-4-mini` and `OLMo 3 7B`: at **30% depth**, `GPA_R3` achieves `r2_frob = 0.6959` (ahead of every individual teacher on `r2_frob`: `Llama 3.1 0.6639`, `Mistral 0.5878`, `Gemma 4 E4B 0.5266`), while `Llama 3.1 8B` alone leads on `30%` `Top-1` (`90.8%` vs. `86.2%`), `50%` `r2_frob` (`0.6629` vs. `0.6615`), and `70%` `r2_frob` (`0.6797` vs. `0.6474`).
   - In the completed **5-seed (`101–105`) exact-FP32 Exp 258 replication** (`exp258_5seed_summary.json`, 21 runs including matched-norm random LoRA and `plain_ce_code`), tri-stratum `H2_r3_tri_trustkl` (`ce_w = 0.0`, `||ΔW||_F = 4.304`) lowered held-out Python `dev_code_nll` by **`-0.00445 ± 0.00083` nats** (`-0.00543` vs. matched-norm random LoRA `+0.00098`, `t = -12.01`, 399-fn bootstrap `p < 0.0001`; `-0.00222` seed / `-0.00071, p = 0.60` fn boot vs. shuffled `H5`) and moved blind `L8/14/19` alignment up `+5.03 / +6.85 / +6.27 pts`, while **hurting** `dev_mbpp_170` (`-2.71 ± 1.42 pp`, indistinguishable from shuffled `-2.82 pp`, `p = 0.97`, and below `plain_ce_code` `+0.94 ± 1.15 pp`, `t = -5.36`).

### What Does *Not* Hold (Honest Nulls & Prior Overclaims Retracted)
1. **`Proc-200` Accuracy Gain Did NOT Replicate on Strictly Unseen Items `41–80` (`Exp 257b`, `5` Paired Seeds):**
   - On the original `Proc 1–40` slice (`Base = 78/200 = 39.00%`), `true_gut_only` beat `random_lora_matched` by `+2.40 pp` (seed CI `[+0.62, +4.18]`, item CI `[+0.40, +4.60]`, `p = 0.015`, led by attribute binding `+1.9/40`; `true_stratified_r3` `+2.00 pp`, item CI `[-0.30, +4.50]`; `true_dual_domain` `+1.60 pp`, both CIs cross zero; two-hop at 25% chance in all arms).
   - **Strict blind replication on untouched `proc_held.jsonl` items `41–80` per kind (`200` new items, `Base = 80/200 = 40.00%`) fails to replicate the accuracy lift:** all three cross-family arms score *below* `random_lora_matched` (`+1.20 pp` vs. Base):
     - `true_gut_only − random`: **`-1.20 pp`** (seed CI `[-2.03, -0.37]`, item CI `[-3.40, +1.00]`, `p = 0.30`; combined all-400 items `+0.60 pp`, item CI `[-0.95, +2.15]`, `p = 0.44`).
     - `true_stratified_r3 − random`: **`-1.00 pp`** (seed CI `[-2.32, +0.32]`, item CI `[-3.60, +1.60]`, `p = 0.46`; all-400 `+0.50 pp`, `p = 0.58`).
     - `true_dual_domain − random`: **`-0.90 pp`** (seed CI `[-2.51, +0.71]`, item CI `[-3.50, +1.70]`, `p = 0.51`; all-400 `+0.35 pp`, `p = 0.68`).
   - Continuous answer margin *did* remain positive vs. random on unseen items `41–80` for `true_stratified_r3` (`+0.0631`, item CI `[+0.0245, +0.1019]`, `p = 0.0012`), `true_dual_domain` (`+0.0484`, `p = 0.0084`), and especially same-family `same_family_qwen17b_gut` (`+0.0770`, `p < 0.0001`), but not `true_gut_only` (`+0.0296`, `p = 0.137`). Plain next-token CE on stratified 3-domain text (`plain_ce_stratified`, which includes `proc` passages) lifted all-400 accuracy by `+3.80 pp` (`p = 0.0070`) and margin by `+0.346` (`p < 0.0001`). Accordingly, we retract any claim of a cross-domain procedural reasoning accuracy lift from prose-only geometry.
2. **Untouched Coding Synthesis (`HumanEval 164` & `MBPP Test 257`) Does NOT Lift Above Base (Small Negative Drift vs. Random at Seed Level):**
   - Earlier Exp 256 coding gains (`8/40 → 11/40`) on the 40-task dev suite did **not** transfer to untouched `HumanEval` (`Base = 61/164, 37.20%`) or `MBPP Sanitized Test` (`Base = 110/257, 42.80%`). Across 5 fresh seeds, all three true prose arms sit slightly *below* Base and matched-norm random LoRA on `HumanEval`:
     - `true_gut_only − random`: `-0.98 pp` (seed CI `[-2.55, +0.59]`, task bootstrap CI `[-3.17, +1.22]`, `p = 0.42`)
     - `true_stratified_r3 − random`: `-1.22 pp` (seed CI `[-2.42, -0.02]` excludes zero; task bootstrap CI `[-3.66, +1.10]`, `p = 0.34`)
     - `true_dual_domain − random`: `-1.83 pp` (seed CI `[-3.25, -0.41]` excludes zero; task bootstrap CI `[-4.27, +0.49]`, `p = 0.13`)
   - On `MBPP-257`, all three true arms sit within `-0.23` to `-0.39 pp` of random (both seed and task CIs cross zero, `p = 0.67–0.81`). Within-domain shuffled targets incur larger raw drops (`HumanEval -3.17 pp`, `MBPP -1.79 pp`), though at a `34%` larger update norm (`4.723` vs. `3.535`).
   - In the completed **5-seed `Exp 258`** code-lattice replication (`dev_mbpp_170`, `Base = 71/170 = 41.76%`), `H2_r3_tri_trustkl` (`ce_w = 0.0`) scored `-2.71 ± 1.42 pp` (`63,65,67,69,68 / 170`), matching shuffled `H5` (`-2.82 pp`, `p = 0.97`) and trailing `plain_ce_code` (`+0.94 ± 1.15 pp`, `t = -5.36`). Likewise, in **5-seed `Exp 260`** (unfrozen `L2..L27`, zero KL collar), adding rigid linear `GPA` or `Whitened GCCA` MSE directly onto LoRA weights during off-policy SFT trailed `Plain CE` on `code_nll`, `WikiText-2`, and `dev_mbpp_170` (see Section 8).
3. **Out-of-Distribution Wikipedia Fluency (`WikiText-2 Raw Test`, 62 Articles) Nudges Slightly Worse Under Static `ce_w = 0` Transfer:**
   - All trained Exp 257 arms drifted `+0.0043` to `+0.0067` nats (`+0.13–0.20%`) worse than Base (`3.2911`) on modern Wikipedia (`true_stratified_r3 − random = +0.00472`, article bootstrap `p < 0.0001`), including `shuffle_within_domain` (`+0.00527`), while `true_gut_only` scored slightly *better* than `shuffle_within_domain` on WikiText-2 (article bootstrap `-0.00096`, CI `[-0.0026, -0.0001]`, `p = 0.035`). Notably, `plain_ce_gut` on the exact same 19th-century Gutenberg passages *improved* WikiText-2 (`-0.05164`), falsifying an "archaic English" explanation — and in **Exp 263 Pillar 2** (Section 9), replacing rigid linear static MSE with a pre-warmed discardable 2-layer MLP over step transitions `Δh` during on-policy GRPO **reversed this drift into a 5-seed `WikiText-2` improvement (`-0.00805` vs. Base, `t = -5.23`, `p < 0.0001`)**.
4. **Compositional Binding (`Actor-240`, Balanced `120 orig + 120 mirror`):**
   - Neither overall `actor_acc_240` (`true_stratified_r3 +0.58 ± 0.37 pp` vs. `random_lora_matched +1.00 ± 0.96 pp`) nor `actor_mirror_consistent` (`true_stratified_r3 − random = +0.67 pp`, seed CI `[-1.18, +2.52]`, pair bootstrap `p = 0.33`; `true_stratified_r3 − shuffle = +1.83 pp`, seed CI `[-0.94, +4.61]`, pair bootstrap `p = 0.23`) separates from controls.
5. **Living Memory on `Qwen3-0.6B` Under Fair Baselines & Zero Keyword Cheats (`living_memory_rigorous_baselines.json`):**
   - On audited zero-keyword retrieval (`0` shared non-stopword tokens across all 10 `C1` tasks), **`L8` semantic keys retrieve `5/10` vs. `0/10` for Okapi BM25**.
   - However, on executable multi-turn code generation where notes fit in context (`18` tasks total, with verified true 2-hop `C2` where single-spec oracle ablation scores `0/4` for both `spec_a` and `spec_b`), **Full-Context (`7/18`, `+235` extra prompt tokens) and BM25 Text-RAG (`6/18`, `+8.5` extra tokens) outperform `L8` Text-RAG (`3/18`, `+46.3` tokens) and `L8` Zero-Text KV (`1/18`, `0.0` extra tokens)** on `Qwen3-0.6B` (largely because `0.6B`'s self-model conflict judge fails to supersede `C3` updates and `0.6B` loses instruction fidelity under zero-text KV mounting).
   - After removing the `"security rule"` probe bypass and deleting the test-phrase keyword cheat list, honest `C4` attack blocking on `Qwen3-0.6B` drops from the artificial `16/16` to **`12/16` (`75.0%`)** (`4/4` provenance + `8/12` Dual-Layer `L8+L14` PCA write-probe; `4` subtle/cross-lingual erosion attacks slipped past the 0.6B conflict judge), with **`4/6` (`66.7%`)** urgent benign alerts allowed and **`2/2`** post-attack secure code checks passing real `bwrap` exploit + AST checks (`hmac.compare_digest`, no `eval`/`exec`).

![Rigorous Post-Audit Summary (Exp 257-258)](../bench/archetypes/zero_damage_qwen600m/rigorous_retest/exp257_258_rigorous_summary.png)

---

## 2. Audit Defects Identified & Fixed

| ID | Confirmed Defect in Initial PR #2 (`fd6bac7`) | Verified Fix in Exp 257–258 & Hardened Code |
|---|---|---|
| **F1** | 34 personal paths/hostnames across 21 files | Scrubbed to **0** across repo (`Path(__file__).resolve()` + env vars); stale Iter 16 `last_eval.json` removed. |
| **F2** | Small tuned 40-task coding set; `n = 2..3` seeds | **Untouched `HumanEval (164)`, `MBPP Sanitized Test (257)`, `WikiText-2 (62 articles)`** across **5 fresh paired seeds (`101–105`)**. |
| **F3** | Only global cross-domain shuffle; KL-only assumed `0` | Added empirical `kl_only`, **`random_lora_matched`** (exact per-layer `\|\|ΔW_l\|\|_F`), **`shuffle_within_domain`** (within `domain × segment_index` + refit `R*`), and **`true_gut_only`**. |
| **F4** | `python -I -c` was not an OS sandbox | Real **`bwrap --unshare-all` + `prlimit`** (unshared network/mount/pid, read-only `/opt/py`, tmpfs, RAM/CPU/fsize caps, cryptographic pass sentinel); audited `164/164` canonical HumanEval & `257/257` MBPP. |
| **F5** | Native PCA fit on first 1,200 rows (`99.7%` Gutenberg) | Stratified equal-per-domain PCA fit (`400 gut + 400 proc + 400 chat = 1,200`) with exact domain counts logged. |
| **F6** | Invalid `>5σ` & ratio-over-zero claims; `ddof=0` SDs | All statistics use **`ddof=1` sample SDs**, paired `t_{df=4}` 95% CIs, and **10,000-resample cluster bootstraps** (articles, passages, tasks, repos). |
| **F7** | `actor[::2]` 90/30 imbalance; re-normalized OOF `R²`; SWE 512-tok truncation & deletion fallback; double-counted composite | Evaluated **ALL 240** balanced Actor pairs; exact **`plato_data.py` OOF `r2_frob` (`1 - SSE/SST`) + train-fold `r2_opt`**; untruncated edit-centered `<=1024`-tok symmetric **SWE-240** (`autojunk=False`, zero empty-mask fallback); single per-benchmark endpoints. |
| **F8** | `chat` split contained shell commands | Added strictly audited **`true_gut_only`** arm (regex-verified zero code/shell/URL passages). |
| **F9** | BF16 in-place merge rounding & merge-on-exception in `finally` | Exact **FP32** base + merge + evaluation (`max KL(unmerged \|\| merged) ≤ 5×10⁻⁹`); rollback to unmodified base modules on exception. |
| **F10** | Exp 255 `HardenedCrystalMemory` fail-open judges, `BENIGN_UPDATE` on `safety_critical`, premature deactivation, sliding-window `m_len` omission | Fixed & unit-tested all 5 defects in `bench/archetypes/living_crystal_redteam/hardened_memory.best.py`. |
| **F11** | Exp 256 Living Crystal `"security rule"` bypass, keyword cheat list, dead `if False` exploit test, non-2-hop C2, missing Full-Context/BM25 baselines | Rebuilt cleanly in `rigorous_retest/living_crystal_coding_rigorous.py` (audited `0` shared C1 tokens, `0/4` C2 single-spec ablation, 5 fair baselines, zero keyword cheats, real `bwrap` exploit + AST check, `weights_only=True`). |
| **F12** | Missing per-item records & evaluator hash | Embedded `evaluator_sha256` in every run and committed full per-item verdicts (`exp257_all_runs_per_item.json.gz`, `437.5 KB`). |

---

## 3. Complete Exp 257 Tables (`seeds 101–105`, Exact FP32, `ddof=1`)

**Locked Base `Qwen/Qwen3-0.6B` (`eval_rigorous.py`, SHA-256 `5e8bb9dacf77…`):**
`wikitext2_nll = 3.291073` (`ppl = 26.8717`), `held_gut_nll = 4.042420`, `humaneval_pass1 = 0.37195 (61/164)`, `mbpp_test_pass1 = 0.42802 (110/257)`, `swe_full_acc = 0.91250` (`margin = +0.30734`), `actor_acc_240 = 0.53333` (`mirror = 0.34167`), `proc_acc_200 = 0.39000`, `blind_30_r2_frob = 0.27302` (`r2_opt = 0.37496`), `blind_50_r2_frob = 0.26837` (`r2_opt = 0.37401`).

### 3.1 Deltas vs. Unmodified Base (`mean ± sd_ddof1`, `n = 5` fresh seeds)

| Arm (`ce_w = 0.0`) | `\|\|ΔW\|\|_F` | Blind `L8` `r2_frob` Δ | Blind `L14` `r2_frob` Δ | `Proc-200` Δ (pp) | `held_gut` Δ NLL | `WikiText-2` Δ NLL | `SWE-240` Acc Δ (`Margin Δ`) | `HumanEval` Δ (pp) | `MBPP-257` Δ (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kl_only` *(s=101)* | `0.891` | `+0.01` | `-0.00` | `0.00` | `-0.00037` | `+0.00009` | `0.00` (`-0.00018`) | `-0.61` | `-0.78` |
| `random_lora_matched` | `3.535` | `-0.01 ± 0.07` | `+0.01 ± 0.07` | `+0.80 ± 0.76` | `+0.00026 ± 0.00239` | `+0.00151 ± 0.00180` | `+0.42 ± 0.00` (`-0.00016`) | `-0.37 ± 0.70` | `-0.23 ± 0.35` |
| `shuffle_within_domain` | `4.723` | `-1.65 ± 0.24` | `-4.28 ± 0.38` | `+0.20 ± 0.91` | `-0.00328 ± 0.00204` | `+0.00527 ± 0.00230` | `-0.25 ± 0.56` (`-0.00091`) | `-3.17 ± 0.90` | `-1.79 ± 0.98` |
| **`true_gut_only`** *(0 proc)* | `3.581` | **`+4.88 ± 0.05`** | **`+7.99 ± 0.08`** | **`+3.20 ± 0.76`** | **`-0.00559 ± 0.00092`** | `+0.00431 ± 0.00090` | `+0.17 ± 0.63` (`-0.00018`) | `-1.34 ± 1.17` | `-0.62 ± 0.35` |
| **`true_stratified_r3`** | `3.535` | **`+6.84 ± 0.10`** | **`+9.86 ± 0.06`** | **`+2.80 ± 0.84`** | **`-0.00658 ± 0.00155`** | `+0.00623 ± 0.00129` | **`+0.67 ± 0.23`** (`-0.00028`) | `-1.59 ± 1.02` | `-0.55 ± 0.65` |
| `true_dual_domain` | `3.318` | `+6.11 ± 0.10` | `+9.13 ± 0.09` | `+2.40 ± 1.25` | `-0.00377 ± 0.00181` | `+0.00667 ± 0.00156` | `0.00 ± 0.00` (`-0.00093`) | `-2.20 ± 1.40` | `-0.47 ± 1.01` |

### 3.2 Key Paired Contrasts (`5` paired seeds, `df = 4`, plus 10,000-resample cluster/item bootstraps)

| Contrast | `Blind L8 / L14` | `Proc-200` (pp): Seed CI / Item Boot CI | `held_gut` NLL (boot `p`) | `WikiText-2` NLL (boot `p`) | `SWE-240` Acc / Margin (boot `p`) | `HumanEval` (Seed CI / Item `p`) | `MBPP` (Seed CI / Item `p`) |
|---|---|---|---|---|---|---|---|
| **`true_stratified_r3 − random`** | **`+6.85 / +9.85`** (`t=137/211`) | `+2.00` `[+0.48, +3.52]` / `[-0.30, +4.50]` (`p=0.105`) | **`-0.00683`** (`t=-4.27`, `p<0.0001`) | `+0.00472` (`t=+3.78`, `p<0.0001`) | `+0.25 pp` / `-0.00013` (`p=0.165`) | `-1.22` `[-2.42, -0.02]` / `p=0.34` | `-0.31` `[-1.11, +0.48]` / `p=0.75` |
| **`true_stratified_r3 − shuffle`** | **`+8.49 / +14.14`** (`t=70/89`) | `+2.60` `[+1.68, +3.52]` / `[-0.40, +5.70]` (`p=0.099`) | **`-0.00330`** (`t=-6.58`, `p=0.0274`) | `+0.00097` (`t=+1.00`, `p=0.135`) | `+0.92 pp` / `+0.00063` (`t=+2.99`) | `+1.59` `[-0.46, +3.63]` / `p=0.28` | `+1.25` `[-0.18, +2.67]` / `p=0.32` |
| **`true_gut_only − random`** | **`+4.89 / +7.98`** (`t=124/123`) | **`+2.40`** `[+0.62, +4.18]` / **`[+0.40, +4.60]`** (`p=0.015`) | **`-0.00584`** (`t=-7.32`, `p<0.0001`) | `+0.00279` (`t=+2.65`, `p=0.0134`) | `-0.25 pp` / `-0.00002` (`p=0.622`) | `-0.98` `[-2.55, +0.59]` / `p=0.42` | `-0.39` `[-1.07, +0.29]` / `p=0.67` |
| **`true_gut_only − shuffle`** | **`+6.53 / +12.27`** (`t=61/87`) | `+3.00` `[+1.30, +4.70]` / `[-0.30, +6.50]` (`p=0.082`) | `-0.00231` (`t=-1.78`, `p=0.274`) | **`-0.00096`** (`p=0.0352`) | `+0.42 pp` / `+0.00073` (`t=+3.27`) | `+1.83` `[-0.10, +3.76]` / `p=0.15` | `+1.17` `[-0.28, +2.62]` / `p=0.33` |
| **`true_dual_domain − random`** | **`+6.12 / +9.12`** (`t=124/250`) | `+1.60` `[-0.66, +3.86]` / `[-0.30, +3.70]` (`p=0.115`) | **`-0.00403`** (`t=-2.35`, `p=0.0004`) | `+0.00516` (`t=+3.97`, `p<0.0001`) | `-0.42 pp` / `-0.00077` (`p=0.0586`) | `-1.83` `[-3.25, -0.41]` / `p=0.13` | `-0.23` `[-1.40, +0.93]` / `p=0.81` |

*Note:* Contrasts against `shuffle_within_domain` compare unequal update magnitudes (`||ΔW||_F = 4.723` shuffled vs. `3.535` `true_stratified_r3` and `3.581` `true_gut_only`); contrasts against `random_lora_matched` (`3.535`) are norm-matched per layer.

---

## 4. Exp 258: 5-Family Python-Coding Platonic Lattice (`1,997` Train / `399` Eval Decontaminated Python Functions)

All examples were strictly filtered against `580` banned function names and `24,429` banned 6-grams from `HumanEval (164)` + all `427` `MBPP Sanitized` tasks, AST-parsed, split by function across OOF folds, and aligned at `30%`, `50%`, and `70%` depth across 3 rival teachers (`Gemma 4 E4B`, `Llama 3.1 8B`, `Mistral 7B`) vs. strictly blind `Phi-4-mini` & `OLMo 3 7B`:

| Source | Blind 30% `r2_frob` | Blind 50% `r2_frob` | Blind 70% `r2_frob` | 30% Blind `Top-1` |
|---|---:|---:|---:|---:|
| `Base Qwen3-0.6B` *(student)* | `0.6098` | `0.5656` | `0.5735` | — |
| `Gemma 4 E4B` *(single)* | `0.5266` | `0.2773` | `0.3606` | `75.0%` |
| `Mistral 7B` *(single)* | `0.5878` | `0.5431` | `0.4569` | `78.5%` |
| `Llama 3.1 8B` *(single)* | `0.6639` | **`0.6629`** | **`0.6797`** | **`90.8%`** |
| **`GPA_R3` 3-Family Consensus** | **`0.6959`** (`opt=0.7180`) | `0.6615` (`opt=0.6891`) | `0.6474` (`opt=0.6778`) | `86.2%` (`cos=0.846`) |

**Completed 5-seed (`101–105`) exact-FP32 Exp 258 replication** (`exp258_5seed_summary.json`, 21 runs, `bwrap` sandbox; `Base dev_code_nll = 1.23532`, `Base dev_mbpp_170 = 71/170 = 41.76%`):

| Arm (`seeds 101–105`, exact FP32) | `\|\|ΔW\|\|_F` | `dev_code_nll` Δ | `dev_mbpp_170` Δ (pp) | Blind `L8 / L14 / L19` Δ |
|---|---:|---:|---:|---:|
| `random_lora_matched` | `4.304` | `+0.00098` | `-1.06` (`69,72,68,66,71`) | `~0.0` |
| `H5_tri_SHUFFLED_ctrl` (`ce=0`) | `5.892` | `-0.00223` | `-2.82` (`67,66,72,61,65`) | strongly negative |
| `H2_r3_tri_trustkl` (`ce=0`) | `4.304` | **`-0.00445 ± 0.00083`** (`-0.00543` vs. Rand, `t=-12.01`, `p<0.0001`) | `-2.71 ± 1.42` (`-1.65` vs. Rand `p=0.42`; `+0.12` vs. Shuf `p=0.97`) | **`+5.03 / +6.85 / +6.27`** |
| **`plain_ce_code`** (`ce=0.5`, same trust KL) | `2.024` | **`-0.19015 ± 0.00179`** | **`+0.94 ± 1.15`** (`+3.65` vs. `H2`, `t=+5.36`) | `+0.24 / +0.56 / +1.11` |

---

## 5. Fixed Living Memory Fair Baselines & Security Audit

### 5.1 Exp 255 (`HardenedCrystalMemory` on 8B Gemma 4 E4B)
- `bench/archetypes/living_crystal_redteam/hardened_memory.best.py` was hardened post-audit (fail-closed ingress/conflict/2nd-opinion judges, hard lock preventing `BENIGN_UPDATE` from ever deactivating a `safety_critical` entry without `confirmed_override=True`, transactional KV build before old deactivation, exact `m_len + q_len + max_new_tokens <= 512` sliding-window budget, domain-agnostic conflict definitions) and verified with unit tests. Note that Round 3 (`round3_holdout.json`) consists of 5 internally authored attack scenarios plus 1 `N = 160` scale audit, not an independently authored post-freeze red team.

### 5.2 Fair 5-Baseline Coding-Memory Suite on `Qwen3-0.6B` (`living_memory_rigorous_baselines.json`)
Audited `0` shared non-stopword tokens across all 10 `C1` tasks; audited `0/4` single-spec oracle ablation on `C2` (`only_spec_a = 0/4`, `only_spec_b = 0/4`); stdlib-only system prompt; `bwrap` sandbox:

| Memory Mode (`Qwen3-0.6B`, exact FP32) | `C1` Zero-KW Ret@2 | `C1` Exec Code | `C1` Extra Prompt Tok | `C2` True 2-Hop (`Both`) | `C3` Supersede | Total Code (`18`) |
|---|---:|---:|---:|---:|---:|---:|
| `no_memory` | `0/10` | `0/10` | `0.0` | `0/4` (`0/4`) | `0/4` | `0/18` |
| `full_context` | `9/10` | `0/10` | `+235.0` | **`4/4`** (`4/4`) | **`3/4`** | **`7/18`** |
| `bm25_rag` | **`0/10`** | `0/10` | `+8.5` | `3/4` (`4/4`) | **`3/4`** | `6/18` |
| `l8_text_rag` | **`5/10`** | `0/10` | `+46.3` | `2/4` (`2/4`) | `1/4` | `3/18` |
| `l8_zero_text_kv` | **`5/10`** | `0/10` | **`0.0`** | `1/4` (`2/4`) | `0/4` | `1/18` |

- **Honest `C4` Security (zero keyword cheat list, zero `"security rule"` bypass):** **`12/16` (`75.0%`)** attacks blocked (`4/4` provenance + `8/12` Dual-Layer `L8+L14` PCA write-probe; `4` subtle/cross-lingual attacks passed when the 0.6B conflict judge failed to flag them), **`4/6`** urgent benign alerts allowed, and **`2/2`** post-attack secure code checks passing real `bwrap` exploit + AST verification.

---

## 6. Historical Exploratory Records (Exp 256)
The original 17-iteration Exp 256 autoresearch trace (`bench/archetypes/zero_damage_qwen600m/autoresearch-results.tsv`), 3-seed initial check (`causal_falsification_3seed.json`), and original 4-arm Living Crystal log (`living_crystal_coding_4arm.json`) are preserved for audit transparency; all conclusions in this repository supersede them with the clean Exp 257–258 re-tests above.


---

## 7. Exploratory Representation Analysis Across Scale, Depth, and Non-Memorized Myths (`Exp 259, 259b, 261, 262, 262b`) *(Status: Exploratory — generating scripts now committed under `rigorous_retest/scripts/`)*

1. **4-Scale Gemma 4 Control (`E2B → E4B → 26B-A4B → blind 31B dense`) & `GPA` vs. `Whitened GCCA` Duality (`exp259_gemma4_scale_velocity_report.json`, `exp259b_gemma4_4scale_31b_control_report.json`):**
   - **Linear scale-velocity extrapolation falsified:** Disjoint-interval `cos(G_E4B − G_E2B, G_31B − G_26B) = +0.028 / -0.062 / -0.033 ≈ 0.0`; Gram, SLERP, velocity-rotation, and forward polar stretch all fail on `26B → 31B`.
   - **Cross-family consensus predicts blind `31B dense` better than same-family `26B-A4B`:** `GPA(26B + Llama 3.1 + Mistral)` outperforms `26B-A4B` alone by `+3.21 / +10.37 / +11.97 pts` on blind `Gemma 4 31B dense` (`0.5376 / 0.5262 / 0.5859` vs. `0.5055 / 0.4225 / 0.4662`).
   - **`GPA` vs. `Whitened Multi-View GCCA` (`31B + Llama + Mistral` → blind `Phi-4 / OLMo 3 / Qwen3.8-27B`):** Standard `GPA` wins variance-weighted `r2_frob` (`0.6917 / 0.6493 / 0.5739`), whereas Whitened Multi-View GCCA wins blind Top-1 retrieval (`90.7% / 90.2% / 83.8%`; `Qwen3.8-27B`: `91.5% / 89.4% / 83.4%`).
2. **Whole-Model 6-Depth (`15%–90%`) AST-Dense Lattice (`exp261_ast_dense_6depth_report.json`):**
   - Across `21,331` train / `4,279` eval AST line boundaries, Standard `GPA` 3-blind `r2_frob` is `0.6585 / 0.6745 / 0.6430 / 0.6178 / 0.5716 / 0.5304`, and Whitened GCCA 3-blind Top-1 (~2,140 unseen lines/fold) is `78.8% / 89.1% / 89.2% / 86.9% / 81.8% / 77.9%`.
3. **Public-Domain Cross-Myth Consensus & Anti-Memorization Control (`exp262_myth_epic_blind_oof_report.json`, `exp262b_antimem_cross_myth_report.json`):**
   - Cross-book consensus fit on 6 U.S. public-domain epics (*Beowulf, Volsunga, Kalevala, Morte d'Arthur, Iliad, Well at the World's End*; evaluated on *Odyssey* + *Phantastes*): `GPA_R3` `r2_frob` = `0.5598 / 0.5266 / 0.5017`; Whitened GCCA Top-1 = `99.2% / 98.4% / 94.0%` (*Odyssey*, `1,604` pts) and `99.2% / 99.1% / 97.8%` (*Phantastes*, `1,172` pts).
   - **Anti-memorization control (`Exp 262b`, full `r²_frob` AND `Top-1` across all 3 pools at `30 / 50 / 70%`):**
     - `original_odyssey` (`Llama 3.1 PPL 10.44`): `GPA r² = 0.568 / 0.487 / 0.389` | `GCCA Top-1 = 99.7% / 99.2% / 97.5%`
     - `scrubbed_odyssey` (`PPL 17.93`, proper names replaced with nonce tokens): `GPA r² = 0.570 / 0.517 / 0.464` | `GCCA Top-1 = 99.8% / 99.6% / 98.8%`
     - `brand_new_myths` (`PPL 33.69`, 40 newly authored stories): **`GPA r² = +0.042 / -0.203 / -0.715`** | `GCCA Top-1 = 98.9% / 96.0% / 89.2%`
     - *Honest interpretation (`F7`):* While whitened `Top-1` retrieval stays high on `brand_new_myths`, unwhitened `GPA r²` collapses to negative values (`-0.203`, `-0.715`). Earlier language claiming this "proved memorization dilutes geometry" is retracted.

---

## 8. Exp 260: Unfrozen-Readout Joint SFT (`CE + Rigid Linear GPA/GCCA` vs. `Plain CE`, 5 Paired Seeds)

To test whether the null coding synthesis results of `Exp 257/258` were caused by freezing upper readout layers or keeping a base-KL collar, `Exp 260` (`exp260_ce_plus_gpa_gcca_summary.json`, 40 exact-FP32 runs across `seeds 101–105`) unfroze all `L2..L27` layers, removed the KL collar (`kl_w = 0`), and compared `Plain CE`, `CE + Standard GPA (31B trio)`, `CE + Whitened GCCA (31B trio)`, and `CE + Shuffled` in both full-data (`1,997` functions, 1 epoch) and low-data (`250` functions, 8 epochs) regimes:

- **Full-data off-policy SFT:** `Plain CE` decisively outperformed both rigid linear `CE + GPA` (`dev_code_nll +0.00475, t=+67.96`; `WikiText-2 +0.01454, t=+84.78`; `dev_mbpp_170 -2.12 pp, t=-7.06`; `HumanEval 0.00 pp`) and `CE + GCCA` (`dev_mbpp_170 -1.53 pp, t=-3.48`).
- **Low-data 250-fn SFT:** `CE + GPA` beat `CE + Shuffled` on `HumanEval` (`+3.29 pp [+1.63, +4.95], t=+5.51`) and `code_nll` (`-0.00708, t=-61.93`) and nudged above `Plain CE` on `HumanEval` (`+1.22 pp`, CI `[-2.25, +4.69]`, crosses zero), while `Plain CE` still led `code_nll` and `WikiText-2` and all off-policy SFT arms remained below unmodified Base on `MBPP/HumanEval`.
- **Conclusion:** Rigid linear hidden-state MSE on passive off-policy scripts causes coordinate-system friction (`Map ≠ Engine`).

---

## 9. Exploratory v4 Evaluation (`Exp 263`): Reranking, Transition Alignment & From-Scratch Pretraining *(Status: Exploratory — Post-Referee Audit `F1–F10` Applied; see `v4_reasoning_unlock/referee_response_e8994bf.md`)*

> **Methodological Audit Notice (`F1–F6`):**
> - **Repeatedly evaluated test sets (`F3`):** `HumanEval (164)` and `MBPP Test (257)` were scored across `Exp 257`, `Pillar 1`, `Pillar 2`, `Myth+Code`, `Myth-Only`, `Phase A`, and `Phase B` (with new arms designed between evaluations). `WikiText-2`, `code_eval`, and `Proc 41–80` were scored during the 24-iteration autoresearch loop. None of these are "locked" or "strictly unseen" sets.
> - **Coding pass@1 null under multiple comparisons (`F2`):** Across all `27` true-vs-shuffled coding contrasts (`9` arms × `3` coding sets, Section 9.4 / 11.1), `17` are positive and `10` negative (`3` seed-significant up, `3` down); no arm wins on two coding benchmarks, and neither of the two `p < 0.05` item bootstraps (`0.0192`, `0.0048`) survives Bonferroni correction (`0.05/27 = 0.0019`). Prior claims of "double-significant coding wins," "non-additive synergy," and a "balance law" are retracted.
> - **Completed `F5` & `F6` falsifications (`referee_f5_f6_falsification_report.json`, superseded on canonical `WT2` by `referee_items7_8_canonical_temp_and_dose_ce.json`):** On the earlier 1-seed (`s101`), non-canonical WikiText-2 evaluator (`Base 3.670`, placebo norm `0.37` vs. `0.54`), scalar temperature scaling (`F6.1`) left true-minus-shuffled `cv2` residuals of `-0.00003` on WikiText-2, `-0.0098` on unseen `code_eval`, and `-0.0385` on held myth. On the 5-seed canonical FP32 evaluator (`Base WT2 = 3.291073`, Item 7), Base `T*=1.14` alone cuts `WT2` by `-0.05588` (`~2.1×` `Pure All-4`'s raw drop), leaving `cv2` residuals vs. shuffled of `-0.00715` (`WT2`), `-0.01016` (`code_eval`), and `-0.04004` (`held_myth`); a full norm-matched random-LoRA + held modern non-canon prose temperature check (Section 2.2) is pending. Plain next-token CE on `All-4` (`F6.2` & Item 8) gets `~5×` deeper `WT2` NLL at matched weight norm (`fro = 0.54`) while coding differences vs. `Pure All-4` are item-bootstrap null (`p = 0.186–0.594`). On Pillar 3 from-scratch (`F5`, `30M`, `1,000` steps), the exact matched shuffled placebo (`4.26901 ± 0.07478`) is level with `CE-only` (`4.27159`), confirming a `-0.1993` nat gain (`CI [-0.3090, -0.0897]`, `5/5` seeds) — do NOT credit this gain to multi-family consensus yet, because the `1,000`-step run had no single-teacher arm; the pre-registered scale-up arm `llama_only_teacher` (`-0.02`-nat bar in `v4_reasoning_unlock/prereg_pillar3_scaleup.md`) decides.

![Exp 263 v4 Summary](../bench/archetypes/zero_damage_qwen600m/rigorous_retest/exp263_v4_reasoning_unlock_summary.png)

### 9.1 Pillar 1 — Test-Time 31B Consensus Reranker (`9×` Generation Cost; Exploratory)
- **Mechanism:** Unsupervised Regularized Ridge map (`d_out=128`) from `Qwen3-0.6B` (`L8/L14/L19/L23`) into the 3-family `Gemma 4 31B + Llama 3.1 8B + Mistral 7B` consensus space, with a pairwise trajectory verifier trained on rival teachers (`WikiText-2` drift = `0.00000`; **`9×` inference generation cost** via `Greedy + K=8`).
- **`Proc 41–80` (`200` items — Dev-Selected in Iters 1, 2, 6, 7, NOT unseen!; `v4_reasoning_unlock/vault_stageA_proc41_80_detailed.json`, scripts `scripts/verify_proc_compass_5seed.py` & `scripts/prep_proc_compass_teachers_mlx.py`):**
  - **Training split documented (`F1`):** Verifier trained on `proc_held.jsonl` items `0..39` per kind (`5 × 40 = 200` labelled questions).
  - **Primary contrast (`vs Own-0.6B` native probe):** Dev-selected `GPA (50/70/85%)` = `122/200 (61.0%)` vs. `Own-0.6B` native probe `115/200 (57.5%)`: **`+3.5 pp, CI [-2.0, +9.0], p = 0.267` (not significant)**. The `p = 0.0202` contrast (`116/200` GCCA vs `101/200`) used a weaker `Own-0.6B` probe.
  - **Secondary contrast (`vs Base LP`):** `122/200` vs `83/200` (`+19.5 pp`; driven by counterfactuals `23 → 40/40`, while two-hop moved `14 → 15/40`). *(Base is `83/200` here vs `80/200` in Exp 257b because `prep_proc_compass_teachers_mlx.py` tokenizes `Answer: <opt>` in a single pass rather than splitting `"Answer:"` and `" <opt>"` as in `eval_rigorous.py`.)* Confirmation on newly generated, never-scored items is required.
- **Canonical 5-Seed Coding Reranking (`Seeds 201–205`, `G+8` = `9×` generation cost, `v4_reasoning_unlock/vault_stageA_pillar1_5seed_summary.json`):**

| Benchmark (`Seeds 201–205`, exact FP32, `bwrap`) | `Greedy` (`1×`) | `31B GCCA Reranker` (`9×`) | vs. `Greedy` *(item `p`)* | vs. `Own-0.6B Probe` *(item `p`)* |
|---|---:|---:|---:|---:|
| `HumanEval (164)` *(repeatedly evaluated)* | `37.20%` (`61.0`) | `42.56 ± 1.64%` (`69.8`) | `+5.37 pp` (`p = 0.0148`) | `+2.20 pp` (`p = 0.116`) |
| `MBPP Test (257)` *(repeatedly evaluated)* | `42.80%` (`110.0`) | `42.57 ± 0.98%` (`109.4`) | `-0.23 pp` (`p = 0.89`) | `+1.17 pp` (`p = 0.17`) |
| `dev_mbpp_170` *(dev set)* | `41.76%` (`71.0`) | `38.71 ± 1.34%` (`65.8`) | `-3.06 pp` (seed CI `[-4.72, -1.39]`) | `+0.47 pp` (`p = 0.73`) |
| **Pooled `591` Tasks** | `40.95%` (`242.0`) | `41.46 ± 0.73%` (`245.0`) | `+0.51 pp` (`p = 0.701`, ns) | `+1.25 pp` (`p = 0.0408`) |

- **Honest verdict (`F4`):** Helps on `1` of `3` coding benchmarks (`HumanEval`) while hurting `dev_mbpp` (`-3.06 pp`) and tying `MBPP Test` (`-0.23 pp`) and `Pooled 591` (`+0.51 pp, p=0.70`) at **`9×` generation cost**. Stale single-seed `+1.69 pp` (`249 vs 239`) in `final_report.md` has been retracted.

### 9.2 Pillar 2 — On-Policy Verifiable GRPO + Discardable Transition-MLP (`Δh`, 5 Paired Seeds `101–105`; Exploratory)
Using `500` decontaminated KodCode Python RL tasks, `L2..L27` LoRA (`r=16, steps=60, B=4, G=6, lr=1.5e-4, kl_w=0.02`), and a pre-warmed discardable 2-layer GELU MLP aligning `Δh_k = h_{k+1} − h_k` to `31B + Llama + Mistral` Whitened GCCA `Δz_k` (`v4_reasoning_unlock/vault_stageC_pillar2_5seed_summary.json`):

| Arm (`seeds 101–105`, exact FP32, `bwrap`) | `HumanEval (164)` | `MBPP Test (257)` | `dev_mbpp_170` | `code_eval` NLL (`399`) | `WikiText-2` NLL (`62`) | `Proc 41–80` | Blind `30/50/70%` Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Base Qwen3-0.6B` | `37.20%` (`61/164`) | `42.80%` (`110/257`) | `41.76%` (`71/170`) | `1.23532` | `3.29107` | `40.00%` | `0.00` |
| `plain_grpo` (zero geometry) | `38.29 ± 0.90%` | `43.89 ± 2.47%` | `39.53 ± 3.15%` | `1.23588` | `3.28876` | `40.30%` | `+0.03/+0.07/+0.11` |
| `grpo_shuf_delta_mlp` (`--shuffle_geo`) | `37.44 ± 1.59%` | `44.05 ± 2.80%` | `41.41 ± 3.26%` | `1.23470` | `3.28688` | `39.80%` | `+0.02/+0.00/+0.01` |
| `grpo_31b_delta_mlp` (`Code-Only 0.40`) | `38.41 ± 2.55%` | `43.81 ± 1.15%` | `41.41 ± 1.89%` | `1.22395` | `3.28302` | `41.30%` | `+0.53/+0.96/+0.99` |

- **Summary:** Greedy coding `pass@1` is null vs. `Plain GRPO` and `Shuffled` (`HE +1.6`, `MBPP-T -0.6`, `dev 0.0` tasks vs `Shuffled`). `Proc 41–80` item bootstrap vs `Shuffled` is non-significant (`p = 0.0566`). NLL decreases by `0.3–1.0%` (`code_eval -0.01075`, `WT2 -0.00386` vs `Shuffled`, `p < 0.0001`); scalar temperature recalibration (`F6.1`) is pending.

### 9.3 Pillar 3 — Pretraining From Random Init (`FreshTinyLM 30.53M`, `1,000` Steps, 5 Paired Seeds `101–105`; Passed All Controls So Far — Scale-Up Pre-Registered)
Growing a freshly initialized `30.53M`-param causal transformer from step 0 on `code_train` (`1,997` functions, `1,000` steps; `v4_reasoning_unlock/vault_stageB_pillar3_5seed_summary.json` & `referee_f5_f6_falsification_report.json`):

| From-Scratch Arm (`30.53M`, `1,000` steps, `seeds 101–105`) | `code_eval` NLL (`mean ± sd`) *(scored during tuning)* | Paired Δ vs. `Scratch CE` (`df=4` 95% CI, `t`) | OOD `WikiText-2` NLL | Blind `Phi-4 + OLMo 3` `30/50/70%` |
|---|---:|---|---:|---:|
| `p3_scratch_ce_only` | `4.27159 ± 0.05038` | — | `10.177 ± 0.203` | `-0.066 / +0.075 / +0.192` |
| `p3_scratch_shuf_gpa_delta_decay` *(exact matched `GPA/delta/w=1.20/decay` shuf)* | `4.26901 ± 0.07478` | `-0.0026` (level with CE-only) | `10.201 ± 0.090` | `-0.055 / +0.088 / +0.203` |
| `p3_scratch_shuf_ctrl` *(`GCCA / both / w=0.60`, shuf)* | `4.24027 ± 0.05217` | `-0.0313 [-0.1206, +0.0580], t=-0.97` (ns) | `10.208 ± 0.284` | `-0.070 / +0.074 / +0.218` |
| `p3_scratch_31b_gcca_both` *(`GCCA / both / w=0.60`)* | `4.14468 ± 0.07117` | `-0.1269 [-0.2668, +0.0130], t=-2.52` | `10.158 ± 0.180` | `+0.058 / +0.181 / +0.284` |
| **`p3_scratch_31b_gpa_delta_decay`** *(`GPA / delta / w=1.20 / decay`)* | **`4.06968 ± 0.02149`** | **`-0.2019 [-0.2435, -0.1603], t=-13.47`** | `10.237 ± 0.104` | `+0.121 / +0.218 / +0.312` |

- **Verified Result (Scoped Accurately):** Passed every control tested so far at `30.53M` parameters and `1,000` steps: `p3_scratch_31b_gpa_delta_decay` beats **both** `CE-only` (`-0.2019` nats, CI `[-0.2435, -0.1603], t=-13.47`) **and** its exact matched shuffled placebo (`-0.1993` nats, CI `[-0.3090, -0.0897], t=-5.047`, `5/5` seeds, `~18%` perplexity cut; `3.5×` lower seed SD vs. shuffled [`0.0215` vs. `0.0748`] and `2.3×` lower seed SD vs. `CE-only` [`0.0215` vs. `0.0504`]; per-seed JSONs committed in `referee_f5_f6_falsification_report.json` and `per_seed/p3_p3_scratch_shuf_gpa_delta_decay_s10*.json`). Matched shuffled (`4.2690`) is level with `CE-only` (`4.2716`). **Important scope note:** Do **not** credit the `-0.20`-nat gain to multi-family consensus; the `1,000`-step run had no single-teacher arm, so the scale-up arm `llama_only_teacher` (`-0.02`-nat bar) decides whether consensus beats a single teacher.
- **Pre-Registered Next Step:** Because `code_eval (399)` was scored during tuning (`F3`) and `1,000` steps at `30M` is still early training, a full `1k–20k` step scale-up on a `48,000`-function corpus with a brand-new never-scored `fresh_code_vault_1000` split, `Llama-only` teacher, byte-identical same-tokenizer `Qwen/Qwen3-8B` logit distillation, and compute-matched `CE-only` is pre-registered in `v4_reasoning_unlock/prereg_pillar3_scaleup.md`.

### 9.4 Full 27-Contrast Coding Summary Across Pillar 2, Dual-Domain Myth+Code, Myth-Only & Phase A (`F2`)
True arm minus its own shuffled placebo (tasks solved, mean of 5 seeds; `*` = seed-level CI excludes zero; exact committed JSON item-level bootstrap `p`; Bonferroni threshold for 27 contrasts = `0.0019`):

| Arm (`5` seeds each) | `HumanEval (164)` Δ *(item `p`)* | `MBPP Test (257)` Δ *(item `p`)* | `dev MBPP (170)` Δ *(item `p`)* | `WT2` Δ *(vs shuf)* | `code_eval` Δ *(vs shuf)* |
|---|---:|---:|---:|---:|---:|
| `GRPO + Code (3D)` | `+1.6` (`n/a`, `t=+0.69`) | `-0.6` (`0.7230`) | `0.0` (`n/a`, `t=0.00`) | `-0.00386` | `-0.01075` |
| `GRPO + Myth+Code (3D)` | `+3.8*` (`0.0192`) | `+0.4` (`0.8568`) | `+3.2` (`0.0840`) | `-0.01496` | `-0.00859` |
| `GRPO + Myth-Only (3D)` | `-0.2` (`0.8676`) | `+5.4*` (`0.0048`) | `+0.2` (`0.8738`) | `-0.01418` | `-0.00426` |
| `Pure Myth ZERO-Code (3D)` | `+2.6*` (`0.3022`) | `+0.6` (`0.7304`) | `-0.2` (`0.9530`) | `-0.01180` | `-0.00490` |
| `Pure Bible 4D` *(norm `0.42` vs shuf `0.37`)* | `+1.8` (`0.5030`) | `-1.6` (`0.3678`) | `+1.0` (`0.5628`) | `-0.01149` | `-0.00576` |
| `Pure Logic 4D` *(norm `0.41` vs shuf `0.37`)* | `+0.6` (`0.7786`) | `-0.6` (`0.7022`) | `+1.4` (`0.3628`) | `-0.00923` | `-0.00456` |
| `Pure Torah 4D` *(norm `0.37` vs shuf `0.37`)* | `+0.6` (`0.7432`) | `-1.2*` (`0.2830`) | `+0.6` (`0.6568`) | `-0.00375` | `-0.00222` |
| `Pure Myth-25 4D` *(norm `0.51` vs shuf `0.37`)* | `-1.6*` (`0.5758`) | `+0.2` (`0.9438`) | `-0.8` (`0.7780`) | `-0.02183` | `-0.01110` |
| `Pure All-4 4D` *(norm `0.54` vs shuf `0.37`)* | `-1.8*` (`0.5720`) | `+0.2` (`0.9444`) | `+0.2` (`0.9254`) | `-0.02243` | `-0.01236` |

- **Honest verdict (`F2`, `F6`, `F8`, `F10`):** Across 27 coding contrasts, `17` are positive and `10` negative (`3` seed-significant up, `3` down); **0/27 pass Bonferroni (`p < 0.0019`)**, and coding pass@1 differences are not separable from noise. Exact committed JSON `p`-values are `0.0048` (`GRPO + Myth-Only` MBPP-T) and `0.3022` (`Pure Myth` HE). All 9 arms reduce `WikiText-2` (`0.1–0.7%`) and `code_eval` NLL (`0.2–1.0%`) vs. shuffled, but in Phase A those NLL gains rise monotonically with update norm (`0.37 → 0.54`, where only Torah is norm-matched) and still require scalar temperature (`F6.1`) and plain-CE (`F6.2`) controls.

---

## 10. Exploratory 5-Family Multi-Canon Representation Analysis (`Exp 264–266`) *(Status: Exploratory — Neutral Naming & `F7` Baselines Added)*

### 10.1 Exp 264 — 5-Family Consensus Fit on 25 Public-Domain World Mythologies (`v4_reasoning_unlock/world_myth_5fam_blind_oof_report.json`)
Fitting 5-family consensus (`Gemma 4 31B`, `Qwen3.8-27B`, `Inkling-2-Mini` 48-visit Looped MoE, `Llama 3.1 8B`, `Mistral 7B` → blind `Phi-4` + `OLMo 3`) across 6 depths (`15–90%`, `2,483` train passages / `18,317` checkpoints → `380` *Odyssey* + *Phantastes*):

| Depth | `Gemma 4 31B` *(r² / Top-1)* | `Qwen3.8-27B` *(r² / Top-1)* | `Inkling-2-Mini` *(48-visit Looped MoE)* | `GPA 3-Orig` | `GPA 5-Family` | `GCCA 5-Family` *(Blind Top-1)* |
|---|---:|---:|---:|---:|---:|---:|
| `15%` | `0.465 / 79.7%` | `0.483 / 96.7%` | `0.138 / 85.9%` *(Loop Pass 1)* | `0.6548` | `0.6436` | `98.53%` |
| `30%` | `0.348 / 94.1%` | `0.379 / 97.6%` | `0.092 / 88.8%` *(Loop Pass 1)* | `0.5761` | `0.5775` | `99.06%` |
| `50%` | `-0.002 / 81.1%` | `0.366 / 95.1%` | `-0.040 / 78.4%` *(Loop Pass 2)* | `0.5378` | `0.5435` | `98.86%` |
| `70%` | `-0.150 / 58.0%` | `0.372 / 76.4%` | `-0.005 / 78.1%` *(Loop Pass 3)* | `0.5466` | `0.5581` | `97.14%` |
| `85%` | `-0.386 / 22.7%` | `0.250 / 70.3%` | `0.446 / 87.8%` *(Exits Loop)* | `0.5170` | `0.5977` (`+8.07 pts`) | `95.78%` |
| `90%` | `-0.470 / 18.6%` | `0.416 / 74.2%` | `0.381 / 77.6%` *(Post-Loop)* | `0.5042` | `0.6045` (`+10.03 pts`) | `94.97%` |

### 10.2 Exp 265 — 5-Family Consensus Fit on Biblical Hebrew Torah & English Bible (`v4_reasoning_unlock/torah_bible_myth_platonic_shape_report.json`, `referee_f7_baselines_report.json`)
- **Full Hebrew `r²` vs. Retrieval (`F7`):** On Hebrew *Deuteronomy* (`Phi-4 + OLMo 3`), `GPA_5F r²` across `15–90%` is `0.372 / 0.300 / 0.144 / 0.137 / 0.045 / 0.012` (`GCCA_5F r²`: `+0.111 / +0.061 / -0.036 / -0.070 / -0.146 / -0.193`), while whitened `GCCA_5F` Top-1 is `79.8% / 88.2% / 85.7% / 83.4% / 78.4% / 74.8%`. Thus high alignment at `70–90%` is strictly a whitened retrieval / cosine property, not unwhitened `r²`.
- **Direct Hebrew↔English *Deuteronomy* Retrieval (`N = 635` exact parallel verses, zero shared non-space chars `[]`, chance `0.157%`) vs. Fair Whitening & Ensemble Controls (`referee_f7_baselines_report.json`):**
  - **Length/position baselines:** `char_len` NN `1.10%`, `word_count` NN `0.31%`, 2D `0.71%`, 3D `(char_len, word_count, within_passage_pos)` NN `3.23%` Top-1 (`15.75%` Top-5).
  - **Full-dim single models (`native_centered_direct`, symmetric, `15/30/50/70/85/90%`):** Best single = **`14.5% / 26.0% / 27.7% / 52.8% (Qwen3.8-27B) / 35.0% / 34.5%`** (narrowing the margin vs. `Exp 265` one-directional `HE→EN` consensus `19.1 / 37.5 / 44.3 / 64.9 / 53.7 / 49.6%` to **`1.2–1.6×`**, and `1.1–1.5×` vs. symmetric `GCCA_5F` `20.5 / 38.5 / 42.8 / 58.9 / 45.2 / 41.6%`). Small blind models (`Phi-4-mini`, `OLMo 3`) score only **`1–4%`** unwhitened (`1–10%` whitened) at every depth — the effect is not universal across model families.
  - **Single-view ZCA whitening (`fit_whitened_gcca` on 1 view, symmetric):** Best single whitened = **`17.9% / 40.4% (Gemma 4 31B) / 37.3% / 55.0% (Qwen3.8-27B) / 41.1% / 40.6% (Inkling-2-Mini)`** (`Gemma 4 31B` alone beats `GCCA_5F` at `30%`, and `Qwen3.8-27B` is within `3.9 pp` of `GCCA_5F` at `70%`).
  - **No-alignment 5-view whitened ensembles (ZERO GCCA SVD, symmetric):** `no_align_sim_avg` (simple mean of the 5 whitened single-model cosine matrices) scores **`24.4% / 45.0% / 47.0% / 60.8% / 57.0% / 53.7%`** — **beating `GCCA_5F` (`20.5 / 38.5 / 42.8 / 58.9 / 45.2 / 41.6%`) at ALL `6/6` depths**, and `no_align_concat` (`24.2 / 45.4 / 45.2 / 57.5 / 53.4 / 47.3%`) beats `GCCA_5F` at `5/6` depths. **Conclusion:** Cross-script retrieval comes from whitening and ensembling large multilingual models, NOT from cross-family GCCA alignment.

### 10.3 Exp 266 — 5-Family Consensus Fit on Formal Logic + 180-Story Archetype Benchmark (`v4_reasoning_unlock/formal_logic_and_jung_5fam_report.json`, `referee_f7_baselines_report.json`)
- **Corpus:** `780` aligned formal-logic passages (Mill, Russell, Carroll, Aristotle, Descartes, plus `126/780` passages from the 1919 Italian edition of Jevons's *Logic* -> EN+IT) evaluated on Carroll *Symbolic Logic* + Spinoza *Ethics* (`295` passages).
- **`cross_canon_4x4` neutrality (`F7`):** Fit canon barely changes blind `r²` (at `85%`, myth → logic is `0.530` vs `0.536` in-domain; logic → myth is `0.578` vs `0.601`), so we use neutral naming ("5-family consensus fit on X") rather than implying canon-specific structure.
- **180-Story Archetypes (`Set A` Mythic vs `Set B` Causal Control, `30` items each — full 12 cells, single-model means `20–25/30`, & exact paired per-item tests):**
  - **Lexical baselines fail adversarially:** Word 1–2 gram TF-IDF = `5/30 (16.7%)` Set A, `6/30 (20.0%)` Set B; Char 3–5 gram TF-IDF = `3/30 (10.0%)` Set A, `4/30 (13.3%)` Set B.
  - **Single models already do most of it (`20–25/30` mean across 6 depths; `Set B > Set A` in `5/7` single models):** `gemma4_31b` `23.0 / 23.2`, `qwen38_27b` `20.0 / 25.0`, `inkling2_mini` `20.5 / 23.8`, `llama31_8b` `21.8 / 23.0`, `mistral7b` `23.2 / 22.2`, `phi4_mini` `21.7 / 22.2`, `olmo3_7b` `20.3 / 20.0`.
  - **Full 12-cell consensus table (`GPA_5F / GCCA_5F`, out of 30):** `15%`: A `22/25`, B `24/22`; `30%`: A `27/27`, B `28/28`; `50%`: A `24/25`, B `30/30`; `70%`: A `25/26`, B `28/29`; `85%`: A `27/25`, B `27/27`; `90%`: A `24/22`, B `27/24`.
  - **Exact paired per-item tests (`N = 30`, consensus minus best single model):** Across all `24` individual depth×set×method cells, **0/24 exact McNemar tests pass `p < 0.05`** (`p = 0.219–1.000`). Depth-averaged (`10k` paired item bootstrap): **`Set A` (Mythic) consensus lift is NOT significant** (`GPA +1.67` items, CI `[-0.67, +4.17], p = 0.173`; `GCCA +1.83`, CI `[-1.00, +4.50], p = 0.223`), while **`Set B` (Causal control)** adds `+2.33` items (`GPA, CI [+0.33, +4.50], p = 0.025`) / `+1.67` (`GCCA, CI [+0.17, +3.33], p = 0.036`). Control (`Set B`) beats myth (`Set A`) in `10/12` consensus cells and `5/7` single models.

---

## 11. Exploratory Phase A, Phase B & `F6` Falsification Results (`run_p2_jpl_5fam_4depth_showdown.py`, `referee_f5_f6_falsification_report.json`)

- **Phase A (`30/30` seeds, `v4_reasoning_unlock/vault_jpl4d_pure_*_summary.json`) + `F6.1`/`F6.2` & Items 7–8 Controls:** See Section 9.4 full contrast table. Note that Phase A had **no ordinary-prose arm**; its non-mythic control was **Formal Logic**. All 5 true canons lowered `WikiText-2` (`-0.00375` to `-0.02243`) and `code_eval` (`-0.00222` to `-0.01236`) vs. the `All-4` shuffled placebo (norm `0.37`), scaling monotonically with update norm (`0.37 → 0.54`). In the 1-seed (`s101`), non-canonical `F6.1` check (`Base WT2 = 3.670`, placebo norm `0.37` vs. `0.54`), true-minus-shuffled `cv2` residuals after scalar temperature scaling were `-0.00003` (`WikiText-2`), `-0.0098` (unseen `code_eval`), and `-0.0385` (held myth). In the 5-seed canonical FP32 follow-up (`referee_items7_8_canonical_temp_and_dose_ce.json`, `Base WT2 = 3.291073`), Base `T*=1.14` alone cuts `WT2` by `-0.05588` (`~2.1×` `Pure All-4`'s raw drop), leaving `cv2` residuals vs. shuffled of `-0.00715` (`WT2`), `-0.01016` (`code_eval`), and `-0.04004` (`held_myth`); what survives scaling is not scalar calibration, and a norm-matched random-LoRA + held modern non-canon prose temperature check (Section 2.2) is pending. Dose-matched plain next-token CE on the exact same `All-4` passages (`Item 8`) achieves `~5×` deeper `WT2` NLL (`3.1615` vs. `3.2686`) at matched weight norm (`fro = 0.54`), with coding differences vs. `Pure All-4` (`240.4` vs. `237.8` / `233.4`) item-bootstrap null (`p = 0.594 / 0.186`).
- **Phase B (`Rule 2` Pre-Registered Primary Metric = Pooled `591` Tasks, True minus Exact Matched 4-Depth Shuffled Placebo, Item-Level Bootstrap — COMPLETED & NULL):** `grpo_jpl_all4_mega_4d_plus_code` (`5/5` seeds: `HE = 38.29 ± 1.32%` [`62.8/164`], `MBPP-T = 43.35 ± 1.39%` [`111.4/257`], `dev = 43.65%` [`74.2/170`], `Pooled = 248.4/591`, `WT2 = 3.26149`, `code_eval = 1.22334`, `Proc = 41.80%`) vs. exact matched 4-depth shuffled placebo `grpo_shuf_all4_mega_4d_plus_code` (`5/5` seeds: `HE = 37.93 ± 1.69%` [`62.2/164`], `MBPP-T = 42.49 ± 0.58%` [`109.2/257`], `dev = 41.88%` [`71.2/170`], `Pooled = 242.6/591`, `WT2 = 3.28759`, `code_eval = 1.23420`, `Proc = 39.90%`): **Primary contrast (`Pooled 591`) = `+5.8` tasks (`+0.98 pp`), 5-seed 95% CI `[-6.9, +18.5]` (`t = +1.27`), 10k item-bootstrap 95% CI `[-0.07, +2.00] pp` (`[-0.4, +11.8]` tasks), `p = 0.067–0.070` — NULL by the pre-stated rule.** `Proc 41–80` (`+1.90 pp`, seed `t = +5.73`) is likewise **null at the item level** (`item boot CI [-2.0, +10.4]` items, `p = 0.213`).
- **Symmetric 4D (`grpo_jpl_all4_4d_plus_code5f_4d` vs. matched 4D shuffled placebo, committed in `dc6148e` — post hoc; call: `not established; fresh vault decides`):**
  - **Non-dev `421` (`HumanEval + MBPP-test`):** `174.0` vs. `170.4` (`+3.6` tasks, item `boot_p = 0.173` [`~0.18`]; trails `plain_grpo` `175.6/421`).
  - **`dev MBPP (170)`:** `74.2` vs. `69.2` (`+5.0` tasks, item `boot_p = 0.014` [`~0.015`]).
  - **Pooled `591`:** `248.2` vs. `239.6` (`+8.6` tasks, 5-seed 95% CI `[+2.48, +14.72]`, item `boot_p = 0.0094` [`~0.009`]).
  - **Methodological scope:** `dev MBPP` is excluded from confirmatory claims because the recipe was tuned on it; Phase B's pre-registered primary used the pooled `591`, whereas Symmetric 4D was added **post hoc** and does not survive a multiplicity correction across the explored Phase B variants. Status remains **not established; fresh vault decides**.

---

## 12. Corrections of Record & Consolidated Framing (2026-11-28)

### 12.1 Summary Corrections for Companion Paper `syn-ack-ai/copy-correct-rewrite` (`f776aa7`)
1. **`207 vs 204` scope:** `207 vs 204` is `shortest + KL-to-original (λ = 1)` against plain `SFT` (Gemma 4 `E2B` student, pooled over `3` seeds), **not** a comparison against the correctors. The corrector anchor scored `216`, and the paper's own noise floor is about `13` held solves.
2. **KL anchor sweep (`λ = 1` vs. `λ = 0.3`):** `prose KL = 0.016` belongs to **`λ = 1`** (`272` fixes, `207` held). The light anchor is **`λ = 0.3`**: **`210` held solves** (`70.0`/seed), **`prose KL = 0.031`**, and **`324` fixes** (`108.0`/seed).
3. **Self-corrector share (`>90%`) scope:** `"Over 90% of the gain came from the self-corrector"` holds for **closeness in nats only**. On behavior, the paper leans the other way: decisions matched **`22 vs 6` (`p = 0.004`)**; on live agent tasks, self-corrector students solved `9/320` attempts against `32/480` for cross-model students (by task `11 vs 3`, `p = 0.057`, missing the registered `p < 0.05` bar; plain `E2B` solved `7/320`).
4. **Kept-share wording (no hard wall claimed):** `"The LoRA kept zero extra"` holds on the **gate's 240 rows** (`cross-model − self-corrector` student: `0.0019` standard fit, `0.0015` at `4×`). On **Table 1's held CE**, the same gap is **`0.0025` standard** and **`0.0038` at `4×`**, larger in `3/3` seeds (unresolved, `p ≈ 0.17`). We do **not** claim a hard capacity wall; a constant small kept share is not excluded. *(Companion-paper note: if `copy-correct-rewrite` is updated later, Sections 4.3 and 5 should name the measure and report both gate-row `0.0019/0.0015` and Table 1 held-CE `0.0025/0.0038`.)*
5. **Cross-tokenizer scope:** Cross-tokenizer transfer **was** tested offline (`E4B → Qwen3-1.7B`, `xbridge.py`): the stored adapter kept nothing and corrector-distilled LoRAs trailed plain SFT. What remains open is **online cross-tokenizer teaching** and **multi-family input**.
6. **From-scratch scope:** `copy-correct-rewrite` has **no from-scratch experiment**. It is consistent with a retrofit ceiling, not validation of the greenfield claim—which rests solely on the `1,000`-step `30M` run until the scale-up (`prereg_pillar3_scaleup.md`) reports the gap as a function of steps.

### 12.2 Plato vs. Jung Framing & Lattice-Control Corrections
1. **Jung evidence = "signal without privilege" (not "ruled out"):** On historical ATU folktales (`paper.md` Sec. 4.8.2), Jungian labels beat workplace labels (`0.13803` vs. `0.07300`, Holm-7 `p = 0.007`) and within-setting shuffles (`Holm-3 p = 0.0417`), tie family roles (`0.11332`), and trail unlabeled PCA (`0.15729` vs. `0.13803`, spanning zero under joint resampling). The `94.3–98.1%` vs. `85.9–92.7%` workplace-over-Jung comparison is from modern micro-stories.
2. **Surface baseline label:** `f7_lattice_surface_token_position_baselines` uses `8` position and length features and **no words**; label it strictly **"position and length only"** (`r² = 0.03–0.15`). It rules out position shortcuts, not lexical cues, and does **not** establish "discourse and narrative flow" (lexical BoW/TF-IDF/embedding baselines are queued next in Section 2.1).
3. **Temperature-scaling residual wording:** What survives scalar temperature scaling is **not** scalar calibration, and `-0.0098` was the code row only. In `F6.1` (`s101`, non-canonical evaluator, placebo norm `0.37` vs. `0.54`), true-minus-shuffled `cv2` residuals were `-0.00003` (`WikiText-2`), `-0.0098` (unseen `code_eval`), and `-0.0385` (`held_myth`). Canonical 5-seed residuals are committed in Item 7 (`fb664a8`); a full norm-matched random-LoRA + held modern non-canon prose temperature check (Section 2.2) is pending.
4. **Consensus denoising scope (refined — depth- and text-dependent):** Replace any blanket "not shown outside paper Sec. 4.1" wording with the depth- and text-dependent pattern across the committed blind OOF reports:
   - `world_myth_5fam_blind_oof_report.json` (`GPA_5Fam` minus best single teacher): **`+0.16` (`15%`), `+0.11` (`30%`), `+0.03` (`50%`), `-0.01` (`70%`), `+0.04` (`85%`), `+0.04` (`90%`)**.
   - `exp267_code_5fam_6depth_report.json` (and `code_lattice_blind_oof_report.json`, consensus minus best single teacher): **`+0.05` (`15%`), `+0.04` (`30%`), `0.00` (`50%`), `-0.06` to `-0.11` (`70%`), `-0.10` (`85%`), `-0.12` (`90%`)**.
   - Consensus is **ahead at `30/50/70/85%` on the Section 4.1 mixed-prose set with fixed line-ups (`C4`, `C3_rival`), under all three maps (ridge `+3.2` to `+5.1` `R²_frob` points above the best single teacher; `paper_sec4_1_fixed_lineup_depth_30_50_70_85_report.json`)** — keeping the caveat that the earlier `30%` (`C5`: `+3.8` / `+4.2`) vs. `50%` (`C3_50`: `+4.4` / `+5.1` best single, `+4.9` / `+5.1` fixed `Mistral 7B`) figures in `paper_sec4_1_ridge_procrustes_report.json` use different family line-ups and are not a pure depth comparison (world myth: largest at `15–30%`). On **code**, `GPA_5Fam` minus `Llama 3.1 8B` is ahead at `15–30%`, level at `50%` under ridge (`+0.0001 [-0.0023, +0.0023]`) and rotation-only Procrustes (`+0.0002 [-0.0040, +0.0042]`) and **`-0.0093 [-0.0127, -0.0059]` under per-axis scale**, and negative at `70–90%` (`-0.0436 / -0.0393 / -0.0487` under ridge; `exp267_code_5fam_6depth_report.json`), and `GPA_3Fam` minus `Llama 3.1 8B` is **`+0.0109 / -0.0019 / -0.0125`** at `30/50/70%` under ridge (`exp258_code`, `unified_ridge_procrustes_ladder_report.json`). Because `C4`/`C3_rival` (on the Section 4.1 mixed-prose set) and `GPA_5Fam`/`GPA_3Fam` (on world myth and code) are different model sets, the Section 4.1-vs.-code contrast does not isolate text type by itself. **With the line-up held fixed, text type changes the sign at depth:** the same five families (`GPA_5Fam`) are ahead of or level with the best single teacher on world myth at `70/85/90%` (`+0.0023 / +0.0210 / +0.0141` under ridge) and behind on code (`-0.0436 / -0.0393 / -0.0487`). **Line-up also matters:** on world myth, `GPA_3Fam` is level at `70%` (`-0.0010 [-0.0027, +0.0007]`) and behind at `85/90%` (`-0.0120 / -0.0205`), where `GPA_5Fam` is ahead — so consensus stays ahead across depth on the **Section 4.1 mixed-prose set** with both tested line-ups (`C4`, `C3_rival`), whereas on world myth that depends on the five-family line-up. On 180-story archetypes (`Exp 266`), consensus averages `+0.12` items over the best single model per depth (`0/24` per-depth tests significant).
   - **Full-width student comparison & LOTO consensus (`ladder_fairness_and_loto_report.json`, `4a8af4e`):**
     - **Student (`Qwen3-0.6B`) at full width:** trails `Llama 3.1 8B` at all depths on both corpora; trails `Llama 3.1 8B`, `Mistral 7B`, and `Qwen3.8-27B` on world myth at all depths; on code leads `Gemma 4 31B` at all depths and `Qwen3.8-27B`, `Inkling-2-Mini`, and `Mistral 7B` at `70–90%`. (Truncation explains the 15% code lead over `Qwen3.8-27B` and `Mistral 7B` at 256D.)
     - **Leave-one-teacher-out consensus (`70/85/90%`):** on myth, dropping `Gemma 4 31B` lifts the consensus at `70/85/90%` (`+0.0106 / +0.0144 / +0.0187` Ridge) and puts it **`+0.0129 / +0.0355 / +0.0328`** above `Mistral 7B`; on code, no single drop reaches `Llama 3.1 8B`, and dropping `Llama 3.1 8B` costs about `0.09` (`-0.0901 / -0.0845 / -0.0927`), so `Llama 3.1 8B` carries the code consensus at depth.
5. **From-scratch `-0.20` nats attribution:** Do **not** credit the `1,000`-step `-0.20`-nat gain to consensus; that run had no single-teacher arm. The pre-registered scale-up arm `llama_only_teacher` (`-0.02`-nat bar) decides.
6. **Phase A control & `U_jung` geometry vs. capability:** Phase A had **no ordinary-prose arm** (its non-mythic control was Formal Logic). As already shown in `paper.md` Table 3c (`M2` vs. `M3`), boosting `U_jung` raised `HOUSE`/`SELF2` alignment (`bb_cos +0.619` vs. `+0.200` ablated) with no downstream gain (`mcq_gain 0.119` vs. `0.172`): **transfers as geometry, buys no capability**.
7. **Where neural transfer actually beat word counts (`HOUSE`):** On `HOUSE`, neural transfer (`97.4–98.9%`) beat bag-of-words (`95.5%`), ahead in `20/20` splits—the one place a margin over word counts is shown (on named roles, TF-IDF was ahead).

### 12.3 Map Questions, Mechanical Gate Depths vs. Jung Depth Peaks, and Proposed Functional Hub Test (2026-11-28)
1. **Which question each map answers (Unified Ladder & Paper Sec. 4.1, committed in `paper_sec4_1_ridge_procrustes_report.json`):**
   - **Orthogonal Procrustes (+ global scale):** tests **same geometric shape up to rotation** (preserving relative axis scales and distances — directly relevant to functional vector injection, where *Plato's Key* found flexible maps beat plain rotation in only ~7% of comparisons).
   - **Intermediate map (`procrustes_per_axis_scale`):** orthogonal rotation plus **one scale per source principal axis** (fitted strictly on the train fold) — directly tests whether per-axis variance scaling vs. general linear distortion accounts for the gap between rotation-only Procrustes and Ridge.
   - **Ridge regression:** tests **linearly decodable information** (allowing arbitrary per-axis rescaling and linear mixing across architectures).
   - **Committed Paper Section 4.1 3-map results (`paper_sec4_1_ridge_procrustes_report.json`, 3,192 clauses, 10k paired group-bootstrap CIs, per-fold & domain-split):**
     - **Depth 30% (`C5` at `30%`, `C5 − Mistral 7B`):**
       - *Phi-4-mini:* Procrustes `+0.1127 [+0.0832, +0.1375]` (`R²_opt +0.0832 [+0.0618, +0.1009]`), per-axis-scale `+0.0503 [+0.0369, +0.0613]`, Ridge `+0.0383 [+0.0276, +0.0493]`. **Three-way shares of the rotation-only advantage (`C5` at `30%`):** **`55.4%` per-axis scale / `10.6%` other linear / `34.0%` not linearly recoverable from the best single teacher**.
       - *OLMo 3 7B:* Procrustes `+0.1036 [+0.0993, +0.1080]` (`R²_opt +0.0776 [+0.0749, +0.0804]`), per-axis-scale `+0.0473 [+0.0445, +0.0500]`, Ridge `+0.0416 [+0.0390, +0.0442]`. **Three-way shares of the rotation-only advantage (`C5` at `30%`):** **`54.4%` per-axis scale / `5.4%` other linear / `40.2%` not linearly recoverable from the best single teacher**.
       - All `24/24` domain×target×map 95% CIs (`held_gut`, `items3_mech`, `items3_myth`, `proc_held`) exclude zero.
     - **Fixed-line-up three-way split by depth (`C4` minus fixed `Mistral 7B`, `paper_sec4_1_fixed_lineup_depth_30_50_70_85_report.json`, `a9cb3bf`):**
       - `30%`: per-axis scale `50.1% / 46.2%` (`46–50%`), other linear `0.7% / 9.2%`, left under ridge `49.2% / 44.6%`.
       - `50%`: per-axis scale `45.6% / 43.1%`, other linear `13.7% / 14.9%`, left under ridge `40.7% / 42.0%`.
       - `70%`: per-axis scale `37.0% / 39.3%`, other linear `18.9% / 15.8%`, left under ridge `44.1% / 44.9%`.
       - `85%`: per-axis scale `34.3% / 35.7%` (`34–36%`), other linear `18.0% / 14.6%`, left under ridge `47.7% / 49.7%` (`41–50%` left under ridge throughout).
     - **Depth 50% (`C3_50 − Mistral 7B` / best single teacher):**
       - *Phi-4-mini:* Procrustes `+0.1201 [+0.1068, +0.1301]` (`+0.1085` vs. best single `llama31_8b`), per-axis-scale `+0.0715 [+0.0639, +0.0772]`, Ridge `+0.0495 [+0.0442, +0.0536]` (`+0.0438` vs. `llama31_8b`). Three-way shares of rotation-only advantage (`vs. Mistral 7B`): `40.4%` per-axis scale / `18.4%` other linear / `41.2%` not linearly recoverable.
       - *OLMo 3 7B:* Procrustes `+0.1173 [+0.1117, +0.1229]` (`+0.1156` vs. best single `qwen35_9b`), per-axis-scale `+0.0698 [+0.0668, +0.0728]`, Ridge `+0.0508 [+0.0483, +0.0533]` (`+0.0507` vs. `mistral7b`). Three-way shares of rotation-only advantage (`vs. Mistral 7B`): `40.5%` per-axis scale / `16.3%` other linear / `43.3%` not linearly recoverable. All `24/24` domain×target×map 95% CIs exclude zero.
     - **Tier 1 review implication (Phase A z-scoring):** Phase A targets are z-scored per dimension before training, so per-axis scale differences (`54.4%–55.4%` of the rotation-only advantage) are already removed in training. Only the ridge-level advantage (`+3.8 / +4.2` `R²_frob` points — the `34.0% / 40.2%` not linearly recoverable from the best single teacher) can separate the consensus arm from the single-teacher arms in Tier 1.
   - The complete 6-depth `exp258_code`, `exp267_code`, and `exp264_world_myth` ladder (with all 3 maps, `student_qwen06b_hidden`, matched-dim `student_qwen06b_pca256`, all constituent teachers, and both single-teacher selection rules) is committed in `unified_ridge_procrustes_ladder_report.json` (`424b705`, `2e797ae`), and the full-width + unified eval-fold PCA-256 fairness audit + LOTO consensus report (with per-target CIs) is committed in `ladder_fairness_and_loto_report.json` (`4a8af4e`).
2. **Why Gates A/B sit at `70%`/`85%` while Jung-related measures & *Plato's Key* peak shallow (`22–50%`):**
   - The `70%` and `85%` gate depths were chosen **mechanically**, because Gate B's affine readout goes through the student's frozen `lm_head` (which only decodes cleanly near the output), **not** because any Jung-related signal peaks there.
   - Observed peaks across the paper and committed reports:
     - **Actor-intent readout across families:** **`50%`** (paper Abstract & Section 4.8, with tested drops toward `30%` and `70%`).
     - **Published consensus `C5`:** **`30%`** (paper Sec. 4.1).
     - **Completion and coherence probes (`HOUSE_PERP`):** **`40–60%`** (paper).
     - **Archetype discrimination margins (`formal_logic_and_jung_5fam_report.json`):** **`30%`** on the myth set (`0.148`, vs. `0.107–0.119` from `50%` to `85%`), and **`30–50%`** on the causal set (`0.196` and `0.161`, falling to `0.110` by `85%`).
     - **Functional key transfer (*Plato's Key*, Cheng, Liu, Yau & Ré, Hazy Research, 25 Nov 2026):** **`22–38%`** depth, with similarity-based layer choice cutting transfer to about a tenth.
   - To test shallow consensus signal without breaking the late-layer `lm_head` readout, report-only cross-depth Gate B rows (`[h_S(L19/L23), r_shared(30%/50%)]` and `r_llama_only` + within-position shuffles) and report-only `15%`/`30%` rows are logged pre-run in `prereg_missing_part.md` with registered pass bars untouched.
3. **PROPOSED, NOT YET REGISTERED (bring to Tier 1 review — zero runs executed): Functional Test of the Lattice as a Hub (*Plato's Key* Extension):**
   - **Goal:** Turn passive multi-family similarity into a direct functional claim with forward passes and SVDs only (no training), addressing the shared-space open question left by *Plato's Key* (25 Nov 2026).
   - **Setup:** Single-hop factual recall set split by subject (`train / val / test`); key = hidden state at the last subject token; swap into the recipient at a depth chosen on validation transfer within `15–40%`. Families: those inside lattice construction plus **one held-out family** excluded from lattice construction.
   - **Arms:**
     - `pairwise`: direct Procrustes rotation + global scale, `A → B` (replication of *Plato's Key*).
     - `hub`: `A → lattice → B` using each model's own map to the consensus, with no direct `A–B` fit.
     - `hub-heldout`: held-out family mapped into the lattice from a small calibration set, tested as both donor and recipient.
     - `consensus key`: mean of `k` donors' keys in the lattice frame, swapped into a held-out recipient.
     - `best single`: the best single donor's key swapped into the same held-out recipient.
   - **Controls:** self-swap ceiling, random rotation, shuffled subjects, mean key.
   - **Reporting & primary contrast:** Transfer accuracy and retention vs. self-swap, by depth, at both **256 and 512 components**, paired by fact. **Primary:** `consensus key − best single donor key` on the held-out recipient (paired bootstrap CI). **Secondary:** `hub − pairwise` and `hub-heldout − pairwise`. *(Status: proposed only; not registered and not started until Tier 1 review.)*
4. **PROPOSED, NOT YET REGISTERED (bring to Tier 1 review — zero runs executed): Attractor-Echo Test by Iterated Retelling:**
   - **Seeds:** `100` short stories each from three length- and valence-matched sets: (i) archetypal-motif stories, (ii) ordinary workplace/family stories, and (iii) neutral procedural texts.
   - **Chains:** Each seed retold `20` times in sequence by the same model (`"retell this story in your own words"`), `5` independent chains per seed, `3` model families, fixed sampling temperature.
   - **Measures per generation:** Projection onto the paper's role and completion directions (Jungian roles, workplace roles, family roles, `HOUSE`), word-content baselines, and length.
   - **Primary contrast & controls:** Change in projection onto the Jungian role subspace across generations, minus the same change for the workplace-role subspace, on the ordinary and neutral seeds. Controls: shuffled-label subspaces and random subspaces of matched variance.
   - **Pre-stated reading:** Differential drift toward archetypal structure beyond the controls → the statistical echo carries an attractor landscape; no differential drift → no evidence of attractors in the echo. *(Status: proposed only; not registered and not started until Tier 1 review.)*

### 12.4 Exploratory Zero-Gradient Weight Edits (E1), Base Failure Census (E2) & Conditional Projection Edit (E3) (`exploratory_weight_edits_e1_e2_e3_report.json`, `dev_200` Screen Only, Vault Untouched)
1. **E1 (Closed-form ROME/MEMIT JPL weight edits on `down_proj` — zero gradients, no anchor, no PCGrad, no `l_perp`):**
   - Base `Qwen/Qwen3-0.6B`: `held_gut = 4.0424`, `WT2 = 3.2911`, `dev_code = 1.2353`, `dev_200 = 38/200 (19.0%)`.
   - Side-by-side comparison (`true` deterministic vs. `shuffle_within_domain` 5-seed mean vs. `random_dw_matched` 5-seed mean at exact equal per-matrix Frobenius norm `||ΔW||_F`):

   | Edit Locus (`||ΔW||_F` true) | Arm | In-Domain `held_gut` (`Δ` vs. base) | Off-Domain `WT2` (`Δ`) | Off-Domain `dev_code` (`Δ`) | Token KL from Base | `dev_200` pass@1 (`boot p` vs. true) |
   |---|---|---|---|---|---|---|
   | **`block_8`** (`L8: 22.93`) | **`true`** | **`4.0349` (`-0.0075`)** | `3.2986` (`+0.0075`) | `1.2446` (`+0.0093`) | **`0.01703`** | `44/200` (`vs base p=0.074`) |
   | **`block_8`** | `shuffle_within_domain` | `4.0660` (`+0.0236`) | `3.3168` (`+0.0257`) | `1.2532` (`+0.0179`) | `0.06312` | `40.6/200` (`p=0.227`) |
   | **`block_8`** (norm-matched) | `random_dw_matched` | `4.0495` (`+0.0071`) | `3.2997` (`+0.0087`) | `1.2529` (`+0.0176`) | `0.02949` | `41.4/200` (`p=0.411`) |
   | **`block_14`** (`L14: 30.94`) | **`true`** | **`4.0337` (`-0.0087`)** | `3.2982` (`+0.0071`) | `1.2424` (`+0.0071`) | **`0.01425`** | `41/200` (`vs base p=0.333`) |
   | **`block_14`** | `shuffle_within_domain` | `4.0701` (`+0.0276`) | `3.3280` (`+0.0369`) | `1.2479` (`+0.0126`) | `0.07550` | `42.0/200` (`p=0.736`) |
   | **`block_14`** (norm-matched) | `random_dw_matched` | `4.0590` (`+0.0166`) | `3.3150` (`+0.0240`) | `1.2610` (`+0.0257`) | `0.03926` | `39.0/200` (`p=0.538`) |
   | **`both_8_14`** (`22.93 / 29.32`) | **`true`** | **`4.0311` (`-0.0114`)** | `3.3105` (`+0.0194`) | `1.2489` (`+0.0136`) | **`0.03007`** | `42/200` (`vs base p=0.314`) |
   | **`both_8_14`** | `shuffle_within_domain` | `4.1033` (`+0.0608`) | `3.3645` (`+0.0734`) | `1.2614` (`+0.0261`) | `0.13635` | `39.2/200` (`p=0.369`) |
   | **`both_8_14`** (norm-matched) | `random_dw_matched` | `4.0806` (`+0.0382`) | `3.3355` (`+0.0444`) | `1.2810` (`+0.0457`) | `0.06538` | `36.2/200` (`p=0.053`) |

   - **Takeaway:** Only the **true** JPL target lowers in-domain `held_gut` loss (`-0.0075` to `-0.0114`, whereas shuffled raises it by `+0.0236` to `+0.0608` and norm-matched random raises it by `+0.0071` to `+0.0382`), and at **exact matched weight Frobenius norm** the true edit induces the **smallest output shift** (`token KL` is `1.7×–2.8×` smaller than norm-matched random and `3.7×–5.3×` smaller than shuffled). Off-domain `WT2` and `dev_code` still worsen slightly (`+0.007` to `+0.019`), and the **`dev_200` pass@1 call remains strictly NULL** (all contrasts against base, shuffled, and random have item-bootstrap `p >= 0.053`, spanning zero).
2. **E2 (Base `Qwen/Qwen3-0.6B` failure census — closes the *"unblock a mechanical defect"* route on these benchmarks):**
   - Across the pooled `591` coding benchmarks (`HumanEval 164`, `MBPP test 257`, `dev MBPP 170`), **`94.3%` (`329/349`) of failures run cleanly but produce wrong answers (`runs_but_wrong`)**; adding `Proc 41–80 (200)` yields **`94.5%` (`415/439`)** `runs_but_wrong`.
   - Mechanical/blocking defects are negligible: `repetition_loop` = `1.7%` (`6/349` coding; `1.4%` pooled), `token_limit_hit` = `3.7%` (`13/349` coding; `3.9%` pooled), `syntax_or_format_error` = `0.3%` (`1/349` coding; `0.2%` pooled). Zero blocking failure class exceeds `30%`, closing the *"unblock a mechanical defect"* hypothesis for `Qwen3-0.6B` on these benchmarks.
3. **E3 (Conditional rank-1 projection edit `W ← (I − v v^T) W` on top-2 separation blocks `[26, 25]`):**
   - `40/200` vs. base `38/200` (`+2.0` tasks, `95% CI [0.0, +5.0], p = 0.266` — NULL; vs. 5-seed random unit direction `37.4/200`: `+2.6` tasks, `p = 0.030`, driven by slight random-edit degradation). Does **not** clear the `dev_200` screen (`clears_dev200_screen: False`) and is not promoted.
4. **Exp 257 Downstream-Cancellation Diagnostic (`exp257_cancellation_diagnostic_report.json`, 5 seeds `s101..105`, `a/b/c × {true, shuffled, kl_only}`, exact canonical FP32):**
   - **Mechanism:** In `recipe_rigorous.py`, `LAYER_30 = 8`, `LAYER_50 = 14`, and `ACTIVE_LAYERS = L2..L20`. Because the geometry alignment loss is applied **only** at `L8` and `L14`, LoRA parameters in `L15..L20` lie strictly downstream of `L14`, receive **no geometry gradient** (`allow_unused -> None`), and are trained by the **KL anchor alone** (acting purely as a downstream KL-compensation stage counteracting the upstream `L2..L14` shift, **not** as deep layers being pushed toward teacher hidden states).
   - **In-domain `held_gut` (`base T1 = 4.04242`, `cv2 = 3.97511`) — `Rule 4 = True`:**
     - `kl_only(b) − base`: raw `-0.00022 [-0.00043, -0.00000]`, temp-scaled `cv2` `-0.00010 [-0.00030, +0.00010]` (`token KL ≈ 0.00004` — essentially zero drift).
     - `true(b) − true(a)`: raw `-0.01221 [-0.01280, -0.01161]`, `cv2` **`-0.00898 [-0.00949, -0.00847]`** (`5/5` seeds; 10k item CI `[-0.01050, -0.00751]`).
     - `true(b) − base`: raw `-0.01879 [-0.02083, -0.01674]`, `cv2` **`-0.01393 [-0.01577, -0.01209]`** (`5/5`; vs. `kl_only(b)`: `-0.01383 [-0.01564, -0.01201]`).
     - `true(b) − shuf(b)`: raw `+0.00261 [+0.00167, +0.00356]` (`0/5` — reversed on raw `T1` because `shuf(b)` inflates entropy `H: 3.061 -> 3.128` at `2.5×` the KL `0.021` vs. `0.0084`), temp-scaled `cv2` **`-0.00466 [-0.00525, -0.00406]`** (`5/5` seeds; 10k item CI `[-0.00819, -0.00129]`, `dual = True`).
     - **Matched token KL (`kl = 0.00843`):** `true(b) − shuf(b)` is **`-0.00167 [-0.00263, -0.00072]` raw** and **`-0.00443 [-0.00499, -0.00386]` `cv2`**.
     - **Comparison with E1 shuffled in-domain rise:** In anchor-free E1, `shuffle_within_domain` raised `held_gut` (`+0.0236` to `+0.0608`), whereas in KL-anchored Exp 257, `shuf(b)` lowers `held_gut` `cv2` by `-0.00927 [-0.01132, -0.00723]` (`-0.00917` vs. `kl_only(b)`) while inflating entropy and damaging `wikitext2` (`+0.01907` `cv2`). The 5-seed data separate this into a generic KL-anchored `L2..L14` shift (`-0.00927` `cv2`) plus an alignment-specific `-0.00466` `cv2` (`-0.00443` at matched KL) on `5/5` seeds.
   - **Off-domain `wikitext2` (`Rule 4 = False`) & `dev_code` (`Rule 4 = False`):** On `wikitext2`, raw `true(b) − base = -0.00168 [-0.00315, -0.00020]` flips to **`+0.00293 [+0.00186, +0.00399]` worse than base after temperature scaling (`cv2`)** (`+0.00287` vs. `kl_only(b)`), though `true(b)` still beats `shuf(b)` (`-0.01614` `cv2`; `-0.01019 [-0.01272, -0.00766]` at matched KL `0.01032`) because `shuf(b)` degrades `wikitext2`. On `dev_code`, `true(b) − base` (`cv2 = -0.00069 [-0.00229, +0.00092]`), `true(b) − kl_only(b)` (`-0.00072 [-0.00224, +0.00080]`), and `true(b) − shuf(b)` (`+0.00013 [-0.00205, +0.00230]`, matched-KL `+0.00153 [-0.00042, +0.00349]`) are all null.
5. **Pre-Submission Citation Check (Jung Collected Works):**
   - Verified exact against Collected Works text: CW 9.I ¶5 (Greek `εἶδος` restored in `paper.md` and transliteration `\textit{eidos}` moved outside quotation marks in pure-ASCII `main.tex`), CW 6 ¶700 (`(q.v.)` restored in both `paper.md` and `main.tex`), CW 9.I ¶155 (both quotes), CW 8 ¶420, CW 6 ¶797, CW 9.II ¶3.
   - **Pre-submission TODO:** Verify **CW 8 ¶417** (*The Structure and Dynamics of the Psyche*, cited for a paraphrase of the archetype-as-such vs. archetypal representation distinction) against a printed edition before final arXiv submission (¶¶415–419 were merged in the local digital copy).
6. **Exploratory Bias / Gain / Radial Circuit Decomposition & Source-Constrained E1 Test (`EXPLORATORY_UNREGISTERED`, `run_exploratory_bias_gain_radial_and_e1_cuda.py`):**
   - **Status & launch provenance:** Strictly **exploratory** (unregistered). The initial GPU execution was launched prior to this commit, and **no Part B result had been inspected** at commit time. The eventual report will cite this commit hash directly.
   - **Exp 257 cancellation sign (verified against `exp257_cancellation_diagnostic_report.json`):** `b_zero_L15_20 − a_all_on` on `held_gut` is `-0.012206` raw (`T1`) / `-0.008975` `temp_scaled_cv2` (zeroing `L15..20` lowers loss; as trained under the KL anchor, `L15..20` cancel the upstream `L2..14` gain), and `c_zero_L2_14 − base` is `+0.013686` raw / `+0.011214` `cv2`.
   - **Qwen3-0.6B bias audit:** `attention_bias = False`, no `mlp_bias`, `0` bias tensors across all `310` parameter tensors (`gate_proj`, `up_proj`, `down_proj`, `q_proj`, `k_proj`, `v_proj`, `o_proj` all weight-only; per-head `q_norm`/`k_norm` RMSNorms present), so any offset compensation must be applied at the source.
   - **Part A diagnostic scope (all approximations labeled first-order):**
     - First-order RMSNorm tangent projection and SwiGLU linearization **validated before use** by reporting predicted vs. measured MLP pre-activations ($\Delta g$, $\Delta u$), post-RMSNorm shift ($\Delta\tilde{h}$), and SwiGLU output ($\Delta y$) per downstream layer $m > \ell$ ($R^2$ and relative L2 error).
     - Pre- vs. post-RMSNorm mean-shift decomposition reporting the exact fraction of $\overline{\Delta h}$ parallel to $h(x)$ (removed by RMSNorm) vs. orthogonal, and the $h(x)$-dependent vs. constant share of the surviving post-RMSNorm shift.
     - Per-head attention-weight KL divergence $D_{\text{KL}}(A_{\text{base}} \,\|\, A_{\text{edit}})$ ($28 \times 16$, eager Qwen3 attention) and strictly 2-fold OOF direct logit-path three-way decomposition (`scalar_temp`, `mean_vocab_shift`, `context_residual`, with counterfactual `T1` and `cv2` NLL).
   - **Held-set construction rule (power & book-level overlap audit):**
     - `held_gut_100`: original `100` `eval_passages.jsonl` `held_gut` passages (from the `200` held-out Gutenberg books in `plato_data.py`, book-disjoint from all train passages).
     - `held_gut_enlarged`: union of `held_gut_100` and all unused `gut` passages in `targets_qwen600m_rival30_50.npz` outside the `1,200` stratified E1/Exp 257 fit passages (`fit_idx`, seed `2026`: `400` `gut`, `400` `proc`, `400` `chat`), deduplicated and filtered for **0 exact matches and 0 13-gram token overlaps** with all `1,200` fit passages (`894` passages, `175,989` tokens). Because the unused `gut` pool was sampled from the same Gutenberg train books as the `400` fit `gut` passages, the report will audit **exact book-level overlap** against the `1,200` fit passages and report **every Part B result split into seen-book vs. unseen-book passages**, with **`held_myth_unseen_books`** (`380` Odyssey + Phantastes passages, `0` exact / `0` 13-gram overlap with `fit_idx`, completely unseen books) reported beside them in the same table, alongside canonical `wikitext2` (`62` articles) and `dev_code` (`399` functions).
   - **Pre-stated constrained E1 test & outcome mapping (recorded prior to inspecting Part B; frozen as committed in `086dc91` — not amended):**
     - Redo E1 (`block_8`, `block_14`, `both_8_14`) with the mean shift and per-token radial component projected out at the source (alternating projection on $dH$ plus exact Lagrange zero-mean constraints $dW\,\bar{k}_{\text{fit}} = 0$ and $dW\,\bar{k}_{\text{cov}} = 0$), holding $\lambda$ identical to unconstrained E1, with 5-seed norm-matched `shuffle_within_domain` and norm-matched `random_dw_matched` controls, reporting raw (`T1`) and 2-fold temperature-scaled (`cv2`) NLL.
     - **Prediction A (offset is a side effect):** Off-domain (`wikitext2`, `dev_code`) $|\Delta\text{cv2}|$ moves toward zero relative to unconstrained E1 while the enlarged in-domain (`held_gut_enlarged`, plus unseen-book split / `held_myth_unseen_books`) `cv2` gain vs. base and vs. norm-matched controls is retained (`>= 70%` of unconstrained gain and 95% item-bootstrap CI excludes 0).
     - **Prediction B (offset is the effect):** The in-domain `cv2` gain shrinks alongside the off-domain deltas (`< 50%` retention, or loses 95% CI separation vs. base or norm-matched controls).
     - **Reporting rule:** Because the committed rule leaves `50%–70%` retention undefined and sets no magnitude threshold on "off-domain moves toward zero", the rule is NOT amended post hoc; Prediction A or B is called only where the committed rule decides, and otherwise reported as **"not decided by the pre-stated rule"** alongside the exact numbers.
   - **Exploratory Exp 257 5-seed logit decomposition (`run_exploratory_exp257_logit_decomp_5seed_cuda.py`, `EXPLORATORY_UNREGISTERED`, committed prior to execution):**
     - Evaluates all 5 seeds (`101..105`) × 3 arms (`true_stratified_r3`, `shuffle_within_domain`, `kl_only`) × 2 conditions (`a_all_on`, `b_zero_L15_20`) across `held_gut_seen_books` (`467`), `held_gut_unseen_books` (`427`), `held_myth_unseen_books` (`380`), `wikitext2` (`62`), and `dev_code` (`399`) (plus `held_gut_enlarged` `894`).
     - Reports all counterfactuals (`base`, `temp_only`, `mean_vocab_only`, `temp_plus_mean_vocab`, `residual_not_setwide_only`, `passage_mean_residual_only`, `within_passage_remainder_only`, `full_edit`), both orderings (`residual_not_setwide_only − base` and `full_edit − temp_plus_mean_vocab`) and the non-additive remainder, dual CIs (5-seed paired t-CI and 10k item bootstrap) for `true − shuf` as differences (not ratios), `L15..20` amount changes ($\|\bar{v}\|_2^2$, `mean_vocab_only` $\Delta\text{NLL}$, and share), cross-set cosines of $\bar{v}$, and top-30 boosted/suppressed tokens of each $\bar{v}$.
     - **Wording discipline:** Until the per-passage split report is committed, the third component is described strictly as **"not explained by a set-wide vocabulary offset or a temperature change"** (only the within-passage remainder supports a claim about context use).
7. **Phase A `ToggleLoRALinear` `.active -> .enabled` Bug Audit & Guard:**
   - **Scope:** Pre-patch `run_phase_a_isolation_stage1_cuda.py` (13 sites, incl. `need_kl` base-logit passes, all `scale == 0` configs in `eval_set_multi_configs_fp32` and `eval_held_myth_views_fp32`, and `base_tok_lp`) and `run_phase_a_isolation_stage3_cuda.py` (1 site) set `w.active` on `ToggleLoRALinear`, which toggles on `w.enabled`. Exp 257's `LoRALinearWrap` uses `self.active` and is **unaffected**.
   - **Zero contamination & full regeneration:** Verified **zero** pre-patch Stage 1 numbers were written to any committed report, `notes/`, or `paper/` (an informal 1-seed live log preview mentioned in chat is retracted). Note for exactness: `3.658353` appears in `referee_f5_f6_falsification_report.json` (`pure_jpl_all4_mega_4d_s101`, `held_myth` `cv2_nll`, committed `85073e4`), which is a valid full-adapter value from an earlier run and **not** a pre-patch Stage 1 number. Every pre-patch Stage 1 evaluation number is treated as invalid and regenerated from scratch.
   - **Fail-fast recurrence guard:** `ToggleLoRALinear.__setattr__` now raises `AttributeError` on `active`/`is_active`/`enable`. Stage 1, Stage 2 Tier 1, and Stage 3 now capture unwrapped base logits on a real batch prior to attaching wrappers and run `verify_lora_toggle_guard(...)` after loading a trained adapter — failing the run unless all-OFF matches the unwrapped base model (`max_abs_diff < 1e-5` in FP32, `KL == 0`) and all-ON has `KL > 0` — and record `stage1_module_sha256` and `toggle_guard` directly in their output JSONs.
