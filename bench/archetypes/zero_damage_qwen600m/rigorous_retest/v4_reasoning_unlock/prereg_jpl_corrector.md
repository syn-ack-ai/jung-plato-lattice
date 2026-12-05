# Pre-Registration: Which Part of the Teachers' Hidden State Can a Finished Small Model Use and Keep? (`prereg_jpl_corrector`)

- **Date Committed:** `2026-11-28` (text-only pre-registration commit; zero Stage 0–3 runs executed; **Vault A `fresh_exec_pass1_vault_1000` strictly unopened**).
- **Execution Gate:** Stage 0 (forward passes only) may run only after the new Section 5 splits below are built on CPU, overlap-audited, and their SHA-256 hashes committed to this file. **Stage 1 onward waits for the Gate D result from `prereg_missing_part.md` and an explicit review.**

---

## 1. Levels (As Defined in `paper/paper.md`)

There is **one** consensus lattice; the Jung level is a sub-part of it that can be removed or isolated:
- **Plato level:** The `k = 256`-dimensional multi-family consensus subspace.
- **Jung level:** `U_jung`, the 2D plane inside that consensus spanned by the `HOUSE` and `SELF2` contrasts (`312` defining contrasts), plus the `8` Jung-inspired role directions as a named rival set.

---

## 2. Pre-Registered Hypotheses (`H1–H8`)

- **H1 (Signal):** Fed through an output-trained corrector, the consensus improves the student beyond the self-corrector (corrector attached).
- **H2 (Shared):** The consensus carries at least half of a single teacher's live edge, and more than the teacher-specific remainder (`R`).
- **H3 (Keepable):** A LoRA keeps a larger share of the live edge from the consensus than from a single teacher (`T`).
- **H4 (Behaviour):** The consensus-taught student solves more fresh tasks than the self-corrector-taught student.
- **H5 (Wall):** *(Only if H1 holds and H3 fails)* Kept share rises with adapter capacity (`rank 16 → 64 → 128`).
- **H6 (Frame):** A frame fitted on the JPL canons works on other text nearly as well as a frame fitted on that text.
- **H7 (Canon):** The canon-fitted frame (`J-canon`) beats a frame fitted on ordinary text (`J-plain`).
- **H8 (Jung plane):** Removing `U_jung` costs more than removing a random 2D plane of equal variance on narrative-reasoning rows.

---

## 3. Experimental Setup, Named Models, Frames & Split/Vault Manifest

- **Student:** `google/gemma-4-E2B-it` (`E2B`, exact checkpoint/revision pinned at Stage 0 build time).
- **Teachers (3-Family Published-Lattice Consensus):**
  1. `google/gemma-4-E4B-it` (`E4B`)
  2. `meta-llama/Llama-3.1-8B-Instruct` (`Llama 3.1 8B`)
  3. `mistralai/Mistral-7B-Instruct-v0.3` (`Mistral 7B`)
- **Blind Excluded Family (Stage 0 only):** `microsoft/Phi-4-mini-instruct` (`Phi-4-mini`).
- **Corrector Form & Fit Recipe:** Unchanged from `syn-ack-ai/copy-correct-rewrite` (`online.py`): gated MLP reading `50%` and `65%` depth plus the student's `35%` write-layer state, writing a gated correction at `35%` and every layer above, fitted for `600` steps at `lr = 3e-4` with eq. 3 (`L_fit = CE_corrected + 0.03 * ||Δ|| + 0.5 * H`). Any hyperparameter change MUST be logged in Section 8 (`Deviations`) with a timestamp before the affected run.
- **Consensus Dimension:** `k = 256` (published lattice dimension).
- **Fit / Held Text Split:**
  - Fit rows: `50%` verified Python code and `50%` human prose/stories; **none authored by any teacher in the set**.
  - Split strictly by problem or passage into `fit` and `held`, near-duplicate audited (same `< 0.50` token-Jaccard and `< 0.60` normalized edit thresholds as `build_exec_pass1_vault.py`), hashes committed before Stage 0 runs.
  - Held rows are always reported separately as **`code`** and **`narrative-reasoning`**.
- **Token-Level Frames (`per-family whitened PCA → 256 dims` at each read depth, then GPA rotations):**
  - `canon frame`: fitted on the JPL `All-4` canon texts with the published lattice's families, then frozen.
  - `plain frame`: identical construction fitted on ordinary non-canon text matched in token count and passage count.
  - `code frame`: identical construction fitted on this study's own `fit` split.
  - Every corrector also sees the student's own write-layer state (`35%` depth), matching `copy-correct-rewrite`.
- **Fresh Vaults (Vault A Strictly Unopened):**
  - **`fresh_exec_pass1_vault_B_1000`:** Built with `build_exec_pass1_vault.py` from pinned `KodCode/KodCode-V1` (`97d81f0695ddd7c5c02bfe16436db9a17a4a21e5`), strictly disjoint (by `question_id`, `def` name, 13-grams, and near-dup `< 0.50` Jaccard / `< 0.60` edit) from Vault A (`fresh_exec_pass1_vault_1000`), `fresh_exec_dev_200`, `scaleup_train_48000`, `HumanEval`, `MBPP`, and all fit rows. **Do NOT open Vault A.**
  - **`fresh_narrative_proc_vault_1000`:** `1,000` newly generated Proc-style narrative-reasoning items (`200` per kind across all 5 kinds), new generator seed, overlap-audited against every earlier `proc_held.jsonl` item (`0..79` per kind) and all fit rows.

### Locked Split Hashes & Pre-Stage-0 Status
| Artifact / Split | Status | SHA-256 Hash |
|---|---|---|
| `KodCode/KodCode-V1` upstream revision | **Pinned** | `97d81f0695ddd7c5c02bfe16436db9a17a4a21e5` |
| `fresh_exec_pass1_vault_1000` *(Vault A — DO NOT OPEN)* | **Locked (Excluded)** | `c1a9a2c7916ac5bd14a038ae97cd005a924ffd918c7973eaf8f272de5cd2b6e2` |
| `jpl_corrector_fit_split.jsonl` | `PENDING_CPU_BUILD_BEFORE_STAGE0` | *Must be built, near-dup audited, and SHA-256 committed here before Stage 0 runs* |
| `jpl_corrector_held_split.jsonl` | `PENDING_CPU_BUILD_BEFORE_STAGE0` | *Must be built, near-dup audited, and SHA-256 committed here before Stage 0 runs* |
| `fresh_exec_pass1_vault_B_1000.jsonl` *(Vault B)* | `PENDING_CPU_BUILD_BEFORE_STAGE0` | *Must be built in `bwrap`, disjoint-audited vs. Vault A, and SHA-256 committed before Stage 0* |
| `fresh_narrative_proc_vault_1000.jsonl` | `PENDING_CPU_BUILD_BEFORE_STAGE0` | *Must be generated with new seed, overlap-audited vs. all prior Proc, and SHA-256 committed before Stage 0* |

---

## 4. Experimental Arms (256-Dim Side Input Is the Only Difference; Equal Parameter Counts)

| Arm | Side Input (`256D`, except `ALL`) | Role |
|---|---|---|
| **`N`** | Zeros (`0 ∈ R^256`) | Corrector form alone |
| **`S`** | Student's (`E2B`) own states | Mandatory self-corrector control |
| **`T`** | Single teacher (`E4B`) states, `canon frame` | Single-teacher reference |
| **`J-canon`** | 3-teacher consensus (`E4B + Llama 3.1 + Mistral`), `canon frame` | **The JPL arm** |
| **`J-plain`** | 3-teacher consensus, `plain frame` | Ordinary-text frame control (`H7`) |
| **`J-code`** | 3-teacher consensus, `code frame` | In-domain frame reference (`H6`) |
| **`R`** | `T − J-canon` | Teacher-specific remainder (`H2`) |
| **`J-shuf`** | `J-canon` permuted across rows within `(domain, position bucket)` | Matched permutation placebo |
| **`A`** | `S`'s input, trained with eq. 3 + loss reproducing `J-canon` corrector's write; stays attached at inference (no teacher needed) | Amortized live side-network (`P2`) |
| **`A-shuf`** | Identical to `A`, reproducing `J-shuf` corrector's write | Matched amortization control (`P2`) |
| **`ALL`** *(optional)* | Three teachers concatenated (`768D`) | Information ceiling *(parameter count differs)* |

---

## 5. Staged Protocol, Pre-Stated Thresholds & Stop Rules

### Stage 0 — Gates (Forward Passes Only; May Run Only After Section 3 Split Hashes Are Committed)
- **`G0-1` (Token-level consensus):** On held rows, leave-one-family-out consensus predicts blind `Phi-4-mini` states better (`r²_frob`) than every single teacher, with paired 95% CI excluding `0`.
- **`G0-2` (Causal alignment):** Every teacher token aligned to student position `i` ends at or before the character end of student token `i`. Report exact alignment rule and violation count (**pass threshold: exact `0` violations**).
- **`G0-3` (Input parity, report only):** `S` with 256-dim input vs. raw-input self-corrector, in nats.
- **`G0-4` (Lattice fidelity — pre-stated thresholds):**
  - Pool the token-level `canon frame` to segment level and compare against the published lattice at `50%` depth on the canon items: **pass threshold `r²_frob >= 0.45` AND `Top-1 >= 0.85`**.
  - Report principal angles between recomputed 2D `U_jung` and published `U_jung`: **pass threshold max principal angle `<= 25.0°`**.
  - *If `G0-4` fails, the arm may NOT be called JPL.*
- **Hard Stop:** **STOP if `G0-1`, `G0-2`, or `G0-4` fails.**

### Stage 1 — Live Edge (Corrector Attached, `3` Paired Seeds; Waits for Gate D Review)
- **Metric:** Held NLL of the corrected student (`arm − S`), paired by row, 10k bootstrap over problems/passages.
- **Pre-stated threshold:** `delta_live = 0.010` nats.
- **Comparisons** *(Holm-corrected apart from the proceed rule)*:
  - **`J-canon − S` AND `J-canon − J-shuf` (Proceed Rule):** BOTH `<= -0.010` nats (`>= delta_live` improvement) with 95% CIs excluding `0`.
  - `J-code − S` *(does any consensus help?)*
  - `J-canon − J-code` *(domain-transfer cost of canon frame, also reported as live-edge ratio)*
  - `J-canon − J-plain` *(canon vs. ordinary text, `H7`)*
  - `J-canon / T` and `R / T` *(live-edge ratios for `H2`, plus realizability `R²` of each corrector's write from `E2B` states)*
- **Proceed Rule:** Stage 2 runs on `J-canon` if the proceed rule holds. If only `J-code` clears, run Stage 2 on `J-code` and state explicitly that the result does not concern the JPL. If neither clears, **STOP and report:** *"the consensus adds nothing a prediction-trained reader can use."*

### Stage 1b — Jung Level (`U_jung`, Runs ONLY If `J-canon` Clears Stage 1)
- **`J1` (Necessity, no refit):** In the fitted `J-canon` corrector, mean-ablate a subspace of the side input and measure the rise in held NLL per domain and seed:
  - `U_jung` (`2D`)
  - `200` random `2D` planes inside the consensus, variance-matched *(null distribution)*
  - Top-2 principal components
  - Valence plane (standard sentiment contrast) and `HOUSE_PERP` (valence-removed variant)
  - Span of `8` Jung-inspired role directions vs. span of `8` workplace-role directions, each vs. `200` random 8D subspaces
- **`J2` (Sufficiency, refit, `3` seeds):** Side input restricted to `U_jung` only / top-2 PCs only / `5` random planes (live edge over `N`). **Run `J2` ONLY if `J1` exceeds the 95th percentile of the 200 random planes.**
- **`J3` (No upweighting):** Do NOT port the `3.5×` upweighting from `paper.md` arm `M2` (a trained reader can undo input scaling); state this explicitly in the report.
- **Jung-Level Primary (`α = 0.05`, own family):** On **narrative-reasoning** held rows, the `U_jung` ablation rise exceeds the 95th percentile of the 200 random planes in **at least `2` of `3`** corrector seeds. *(No prediction registered for `code` rows.)*
- **Secondary (Holm-corrected):** `U_jung` vs. valence plane; `U_jung` vs. top-2 PCs; Jung roles vs. workplace roles.

### Stage 2 — Kept Edge & Behaviour (`5` Paired Seeds)
- Teach a rank-16 LoRA online with keep + replay (unchanged `copy-correct-rewrite` recipe) from the `S`-, `T`-, and `J-canon`-corrected students (plus `R` if `R` live edge `>= delta_live`).
- Output baselines: copying `E4B`'s distribution; shortest verified solutions + KL to original at `λ = 0.3`.
- **Two Primary Tests (`α = 0.025` each):**
  - **`P1` (Kept edge, LoRA only — no corrector):** `J-canon`-taught LoRA beats `S`-taught LoRA by `>= 0.005` nats, 95% CI excluding `0`, same sign in `>= 4` of `5` seeds.
  - **`P2` (Amortized side-network):** `student + A` beats `student + A-shuf` by `>= 0.005` nats (95% CI excluding `0`) AND `A − S >= 0.005` nats.
- **Secondary (Holm-corrected):**
  - Kept share `J-canon` vs. kept share `T` (`H3`, only where live edge `>= delta_live`).
  - `pass@1` on **Vault B** and accuracy on **`fresh_narrative_proc_vault_1000`**: `J-canon` LoRA vs. `S` LoRA, and `student + A` vs. `student + S-corrector` (`+2.0 pp` threshold, 10k item-level paired bootstrap, `H4`).
  - `J-canon` LoRA and `student + A` vs. `λ = 0.3` output baseline (non-inferiority margin `1.0 pp`).
- Always report drift (KL and loss change) on untaught prose, code, and stories, and decisions/solves alongside nats.
- **Jung Addition (ONLY if Jung-level primary passed):** Teach LoRAs from `J-canon`-corrected student vs. `J-canon`-corrected student with `U_jung` ablated; paired kept edge on narrative held rows and `fresh_narrative_proc_vault_1000` accuracy.

### Stage 3 — Capacity Wall Check (Conditional on `H1` True AND `P1` Failed)
- Repeat `J-canon`-taught and `S`-taught LoRA students at ranks **`16`, `64`, and `128`**.
- Kept share rising with rank supports a **capacity limit**; flat kept share supports **"not computable from the student's inputs"** (leaving only `A` or a live teacher link).

---

## 6. Pre-Registered Outcome Reading Table

| Observed Pattern | Mandatory Reading |
|---|---|
| `J-canon <= S` live | The consensus has nothing the student lacks; only from-scratch remains |
| `J-canon > S` live, `R >= J-canon` | The useful part is teacher-specific; the consensus discards it |
| `J-canon = J-plain` | The consensus construction matters; the canon does not |
| `J-canon > S` live, `P1` fails | The student cannot store it; proceed to Stage 3 and `P2` |
| `P1` or `P2` passes with `H4` | The gap is filled for that deployment form |
| `A = A-shuf` | Any gain from `A` is extra training signal, not the consensus |
| `U_jung` inside random-plane null | Plato level only; the `U_jung` plane has no special role |
| `U_jung` beyond random, not beyond valence / PCs | Effect is valence or top variance, not Jung-specific |
| `U_jung` beyond every control, narrative only | Real, domain-specific Jung level |

---

## 7. Binding Rules

1. **No tuning on held rows or on either vault.**
2. **One vault evaluation per arm and seed**, strictly after all training is complete.
3. **Do NOT open Vault A (`fresh_exec_pass1_vault_1000`).**
4. **Log every departure in Section 8 (`Deviations`) with a timestamp before the affected run.**
5. **Replication on `Qwen3-0.6B` runs ONLY if `P1` or `P2` passes.**

---

## 8. Deviations *(Timestamped Before Any Affected Run)*

- *None yet (`2026-11-28T15:30-08:00` — initial pre-registration commit).*
