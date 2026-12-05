# Design Note: Universal Cross-Model Edit Hub ("On-the-Fly Shape Translation")

- **Status:** WORKING DESIGN NOTE (revised per author's `2026-12-04 ~13:55 PT` corrections and `2026-12-04 ~15:50 PT` multi-agent review directives applying all 15 review corrections, updated related work, narrowed novelty, and pre-registered test program `T0–T5`). **Exploratory track — notes only, zero `paper/` edits.**
- **Date Created / Revised:** `2026-12-04`
- **Core Question:** After freezing a label-free consensus hub across independent LLM families, can a newly discovered geometric deformation in Model $A$ produce the corresponding change in Model $B$'s own independent landmark geometry on fresh inputs—without retraining the hub?
- **Author clarification, 2026-12-04:** The object being synchronized is the shape itself, expressed by the relationships among hidden states and how they change. The companion multi-agent review details the formal criteria, spectral bounds, and verification record. [Research review](universal_edit_hub_research_review.md)

---

## 1. Core Architecture: Hub-and-Spoke via a Universal Shape `U` (and Its Limits)

Instead of fitting $O(N^2)$ pairwise translators between every model pair $(A, B)$, calibrate each base model $m$ **once** using unlabeled matched text to a frozen shared representation frame $U \subset \mathbb{R}^k$ (generalizing the paper's `C5` GPA consensus):

- **Encoder $E_m : \mathbb{R}^{d_m} \to \mathbb{R}^k$** maps Model $m$'s hidden state at a calibrated read depth into the frozen frame $U$.
- **Decoder / Lifter $D_m : \mathbb{R}^k \to \mathbb{R}^{d_m}$** lifts a universal displacement or state-dependent transformation back into Model $m$'s native residual stream at a calibrated write depth (allowing separate read and write depths; see §2).
- **Single-vector limit & deformation rule *(Review Corr. 13)*:**
  - Adding one constant vector $\Delta h_B = \alpha D_B(\Delta u)$ uniformly to every landmark **only translates the point cloud at the write site** (preserving all internal Euclidean distances there) and can only trigger $B$'s own downstream non-uniform response (via RMSNorm, attention, and MLPs).
  - Whether that downstream response matches the donor's shape rather than $B$'s generic reaction to any push must be tested explicitly at an independent later read depth (**single-vector variant of `T5`**: compare $A$'s and $B$'s per-item displacement fields at a later read depth against $B$ under its own native vector and $B$ under a covariance-matched random vector of equal norm).
  - For a direct multi-landmark deformation $T$ in $U$, apply the residual-preserving difference rule $h' = h + D_B(T(E_B(h))) - D_B(E_B(h))$ so a zero edit produces identically zero change.
- **Scaling hypothesis:** Reducing integration from $O(N^2)$ pairwise maps to $O(N)$ label-free one-time calibrations *hypothesizes* that an unseen family attached after the freeze can inherit edits discovered post-freeze. This remains a **working hypothesis**, not yet empirically shown for causal edits.
- **Core architectural trade-off (Hub vs. Direct Pairwise) *(Review Corr. 5)*:**
  - Routing through a hub stacks two maps ($E_A$ then $D_B$) through a $k$-dim consensus bottleneck. On Plato's Key fact swaps, **two chained pairwise rotations retained a median 99% of direct accuracy**, indicating that rigid chaining itself need not be fatal—so the specific costs to test are the **$k$-dimensional bottleneck** and the **mid-depth GPA consensus** itself (where Anthonio et al. found a mid-depth retrieval disadvantage relative to pairwise maps).
- **Primary scoring criterion *(Review Corr. 11 & Author `15:50 PT`)*:**
  - **Primary endpoint:** paired relational changes in $B$'s own independent landmark geometry (pairwise distances and positions relative to untouched reference anchors, measured at an independent read site).
  - **Cosine to a native direction is descriptive only, never a pass criterion** (steering directions are non-identifiable under output-Jacobian null spaces; Venkatesh & Kurapath, 2026).
  - **Behavior** (e.g., answer shifts / accuracy) is a secondary endpoint when claimed, scored separately from geometric movement.

---

## 2. Engineering Tiers (Updated Scope & Parked Tiers)

*All parameter sizes, engineering timelines, and runtime latencies below are initial estimates, not measured benchmarks.*

| Tier | What Transfers | Non-LLM Interface | Status & Review Revisions |
| :--- | :--- | :--- | :--- |
| **Tier 1: Frozen Linear Hub (`E_m, D_m`)** | Rigid GPA consensus + closed-form Orthogonal Procrustes (and rank-matched Ridge comparator) at calibrated read/write depths | Closed-form Orthogonal Procrustes / GPA spokes (est. `< 0.5 ms` runtime). **Small MLP dropped as a default *(Corr. 4)***: flexible maps rarely beat rotation (Plato's Key: 7%) and can manufacture effects (Bosco & Srinivasan). | **Active primary testbed (`T0–T5`)** |
| **Tier 2: Learned Cross-Layer Lifter / Router** | Separate read and write depths *(Corr. 3)*: compare CKA and matched depth against a causal-validation reference; freeze depth-selection rules on development families before label-free onboarding; test whether a model's best read/write depths stay fixed across partners. | Learned nonlinear / band-level lifter (note `copy-correct-rewrite` Table D1 required `65M–121M` params, not `1M–10M`). | **Depth-selection comparison active in `T2–T4`; learned Tier-2 lifter PARKED until linear hub loss vs. direct is known.** |
| **Tier 3: Permanent Weight Patch ($\Delta\theta_A \to \Delta\theta_B$)** | Turning an activation edit in $A$ into a permanent weight update in $B$ | Activation-to-LoRA / closed-form weight bake-in | **Unsupported by companion study & PARKED *(Corr. 8)*:** `copy-correct-rewrite` retained only `0.0015–0.0019` nats on gate rows and nothing offline across tokenizers; repo `E1–E3` and `Item 157` closed-form/targeted LoRA edits also failed to hold. |

---

## 3. Readout Transfer (Shown) vs. Causal Edit Transfer (Mixed Prior Repo Evidence) *(Review Corr. 1)*

- **Readout transfer (shown in `paper/paper.md`):** Fitting rigid Procrustes rotations strictly on neutral public prose transferred linear probes discovered *after* alignment across 6 rival families with zero refitting:
  - `HOUSE ⊥ VAL2` (completion beyond 2D valence): **`94.7%–98.1%`** top-1 across 6 labs (Table 2c; `Sec. 4.4.3`).
  - `8` study-selected Jung-inspired narrative roles: **`85.9%–92.7%`** top-1 (Table 2e; `Sec. 4.4.4`).
  - `8` non-Jungian everyday workplace roles: **`94.3%–98.1%`** top-1 (Table 2f; `Sec. 4.4.4`) — **with TF-IDF Ridge (`99.4%`) beating neural transfer on every split for workplace roles (Table 2f)**.
  - Cross-domain frame invariance (`Sec. 5.1b`): a 5-family consensus frame fitted strictly on formal logic aligned held-out world myth at `0.574` blind $R^2_{\text{frob}}$ vs. `0.583` for a myth-fitted frame. **Paper hedge (`Sec. 5.1b`):** an equally viable alternative is that the top-256 principal subspace is generic to intermediate LLM hidden states rather than specific to narrative form.
- **Causal transfer already measured in this repo *(Corr. 1)*:** A pairwise rigid map **has** moved a causal state across families in this repo, while other causal protocols failed or were uninformative:
  - **Positive pairwise cross-family swap (`Item 71`, `exploratory_item71_platos_key_replication_report.json`):** Orthogonal Procrustes + 1 global scale fitted on `1,415` shared facts transferred factual recall keys from `Gemma 4 31B` into `Qwen3.8-27B` at **`58.5%`** against a **`57.2%`** same-model swap ceiling (`ratio = 1.02`, 95% CI `[0.94, 1.11]`; random rotation `7.2%`, shuffled `2.0%`, mean key `5.2%`), reading late (`71%` depth) and writing earlier (`44%` depth). Two pairs into `Qwen3-0.6B` (`86%` and `47%` of ceiling, `n=71, 58`) had intervals crossing `50%` and are indeterminate under Item 88. Neutral-text fitting, a hub, and held-out relations remain untested (`T3`).
  - **Failed multi-layer band relay (`Item 156`, `exploratory_item156_relay_*_report.json`):** Replacing working-out states across bands of `1, 4, 8`, or all window layers (plain rotation or whitened Procrustes, depth-matched or late-to-band) from `Gemma 4 31B` base into `Gemma 4 E4B` base and `Qwen3-0.6B` base beat the untouched recipient in **`0 / 32`** conditions (`29/32` significantly below untouched; `0/32` had donor-minus-shuffled CI `> 0`).
  - **Uninformative inert-site patch (`Items 66c / 93`, `exploratory_item93c_66c_opp_split_report.json`):** Final-position analogy swap changed the recipient's own answer on only `~2%` of prompts at `30%` and `50%` depth — establishing the rule that no cross-model null is interpretable without a recipient-native ceiling arm.
  - **Weak/ambiguous cross-family steering (`Exp 241`, `v6_dropped_and_depth_audits.json`):** See Risk 1 below.
- **What remains untested:** Causal edit transfer through a **frozen multi-family hub** calibrated on **unlabeled neutral text**, evaluated on a **held-out shape/relation discovered after freezing**, and verified on **$B$'s independent landmark geometry**.

---

## 4. Key Risks & Physical Constraints *(Review Corr. 2, 6, 14)*

1. **Weak Cross-Family Steering Without a Native Ceiling (`Exp 241`) & Failed Band Relay (`Item 156`) *(Corr. 2)*:**
   - `Exp 241` (`scripts/v6/causal_steer241.py`, `v6_dropped_and_depth_audits.json`) injected a C4-pulled direction at one layer (`50%` depth) at two doses (`alphas = (1.0, 2.0)`, `5%` and `10%` of the mean residual norm). Mean binding logit shifts were small (up to `0.083`, inside the range of 20 matched-norm random directions), anti-steer flips reached `2.5%` at the lower dose and `6.67%` at the higher dose on `Gemma→Llama` relational pairs, and **no recipient-native steering arm was included**—leaving dose, site, direction, and translation quality unseparated. (Separately, centered ablation in `Exp 245-C` yielded `-0.0070 [-0.0156, +0.0019]`.)
   - **Prior on bands & whitening:** Band injection with whitening was already tried in **`Item 156`** and failed (`0/32`), lowering the prior for uncalibrated multi-layer replacement. The `Exp 241` rerun (`T4`) therefore adds a **recipient-native ceiling arm**, sweeps dose up to the **native flip point**, and chooses read/write depths by validation transfer on development pairs.
2. **Bandwidth, Private Residuals (`Item 96`), Whitening, and Write-Side Coverage *(Corr. 6 & 14)*:**
   - **Width (`k`):** `k = 256` retains `54.7%–75.4%` variance on the 7-model 30%-depth mixed-prose slice (`57.2%–85.8%` on the neutral C4 depth sweep); widening from `256` to `512` improved causal fact-swap transfer in `Item 71` from **`53.9%`** to **`58.5%`** (and `Item 167 R1c` showed running-value state is spread across `PCs 1..384+`). Both `k = 256` and `k = 512` will be tested (`T3`).
   - **Whitening:** Keep whitening as a **distinct metric** and test its effect explicitly rather than assuming it helps (in `Item 158`, full whitening `alpha = 1.0` collapsed Procrustes $R^2$ to `-6.039`, and `Item 160` saw no downstream gain even at mild `alpha = 0.25`).
   - **Empirical private residual (`Item 96`):** Under a four-teacher linear predictor on world myth (`1,024` components, **chat checkpoints**), `Gemma 4 31B`'s unexplained residual rose from `0.25` at `15%` and `0.37` at `30%` to `0.61–0.92` at `50–90%` depth (effective rank `339–470` vs. `28–64` shared; other four models `0.34–0.54`). This measures the empirical residual of that specific linear predictor on chat models (base models are closer per `Item 116`), not a width-independent impossibility bound; `T0` records the shareability forecast offline before running.
   - **Write-side coverage *(Corr. 14)*:** The hub ranks directions by activation **variance**, while a causal edit acts only through directions **$B$'s downstream layers actually read**. The two subspaces need not coincide. `T0b` measures the share of $B$'s output-sensitive directions (Jacobian-vector products on held-out text) lying inside the subspace the hub can write at each candidate write site.
   - **Precision & checkpoint hygiene:** All hub captures enforce **unquantized `bf16` base checkpoints**, TF32 OFF, native BOS, and exclusion of `pos0` attention sinks (`Item 155`).

---

## 5. Related Work & Narrowed Novelty *(Review Corr. 7, 10 & Author `15:50 PT`)*

- **Kim, Mun, & Han (2026)** (*Universal Activation Bus*, `arXiv:2608.09521`): Freezes a shared 3,072D activation space across 4 models and attaches an unseen family (`OLMo-2-7B`) with one adapter pair on unlabeled matched text (`72–88%` next-token agreement), while a compatibility screen rejects incompatible models (`<= 5%` retrieval). Does not test an intervened donor deformation propagating to independent recipient landmarks.
- **Anthonio et al. (2026)** (*Five Architectures, One Shared Space*, `arXiv:2610.33495`): GPA consensus over five 1–1.7B base models; GPA beats pairwise at the final layer (`0.91–0.93` vs. `0.82–0.85`), **loses to pairwise at 25–75% mid-depth (`0.26–0.40` vs. `0.56–0.67`)**, and reports a **routing null** across four gradeable tasks (no dynamic router beat always picking the strongest model).
- **Cheng, Liu, Yau, & Ré (2026)** (*Plato's Key*, Hazy Research): Orthogonal Procrustes + 1 global scale transfers factual recall keys across 12 base LLMs / 8 families (`41%` median vs. `55%` ceiling); peaks at `22–38%` depth (similarity-chosen layers drop to `4.5%`); chains `A→B→C` keep `99%` of direct; Ridge/whitened/MLP beat rotation in only `7%` of comparisons.
- **Sadeghi & Becker (2026)** (`arXiv:2611.19499`): Neutral-text Ridge steering across Llama, Qwen, and Gemma; probes retain `81–91%` of native while steering trails probes in `11/12` pairs (`9/12` inconclusive); sets dose by a neutral-text side-effect budget requiring zero recipient-side edit labels.
- **Oozeer et al. (2025)** (*ICML 2025*, `arXiv:2503.04429`): Pairwise steering-vector transfer across models (weaker across families).
- **Chen, Merullo, Stolfo, & Pavlick (2025)** (*NeurIPS 2025*, `arXiv:2506.06609`): Affine model stitching **within a single family with a shared tokenizer** trained on OpenWebText; documents a bimodal transfer pattern for language-steering vectors from Gemma-2 2B to 9B *(the readout-versus-steering contrast across families is our synthesis, not a cross-architecture finding of Chen et al.)*.
- **Thasarathan et al. (2025)** (*ICML 2025*, `arXiv:2502.03714`): Universal Sparse Autoencoders mapping independent vision models into one shared concept space.
- **Geist / Ramp Labs (2026)** (*PorTAL: Portable Task Adaptation for LoRA*): Learns a shared task latent + decoder core once and refits a thin per-base alignment using **labeled** task examples (`~98%` LoRA lift on Qwen3-8B, `~94%` on Gemma-3-4B; uneven `42–61%` on 3/14 tasks; outputs weight adapters, bounding Tier 3).
- **Rinaldi et al. (2026)** (*THESEUS*, `arXiv:2602.12952`): Training-free Procrustes transport of task vectors across model widths and architectures (directly bounds Tier-3 weight-vector transfer).
- **Alabdulkareem et al. (2026)** (*Swarm Telepathy*, `arXiv:2610.15095`): Learned `~300M`-parameter cross-family KV-cache mapper enabling prefill-free working-memory handoff across families.
- **Venkatesh & Kurapath (2026)** (`arXiv:2602.06801`): Non-identifiability of steering vectors under output-Jacobian null spaces — establishes why **cosine to a single native direction is descriptive only and never a pass criterion**.
- **Narrowed novelty claim *(Author `15:50 PT`)*:** Strictly narrowed to the combination of **(1) label-free calibration** (unlabeled matched text, separating from PorTAL), **(2) an edit discovered in $A$ *after* the hub is frozen**, and **(3) a measured change of $B$'s own independent landmark geometry** (not merely probe readout, output flip, or weight-adapter transfer).

---

## 6. Pre-Registered Exploratory Test Program (`T0–T5`) & Active Run Table *(Review Corr. 9, 12, 15 & Author `15:50 PT`)*

*Venue & hygiene rule: All GPU work in this block runs on HF Jobs (`bf16`, TF32 OFF, base checkpoints only, native BOS, private bucket, every script SHA-committed before launch, job IDs & actual spend logged before results); CPU-only items (`T0`, `T1`, ladder analysis) run on `dreamer` CPU or HF CPU. Running jobs `r2` (`6b133e91...`) and code-only falsifier (`6b1349f0...`, `6b134c26...`) are untouched.*

| Step / Item | Scope (What It Varies) & Locked Reading | Status | Result |
| :--- | :--- | :--- | :--- |
| **Item 133 B1 (`5f8b3a2`)** *(Corr. 15)* | **Readout only (zero causal-transfer evidence):** 6 base vs. 6 chat models (chat received raw text without chat template). | **Logged (`14:58 PT`)** | Registered `word_mean`: base `+0.3141` vs. chat `+0.3133` (tied); legacy `clause_end`: chat `+0.3313` vs. base `+0.2723` (`6/7`). |
| **`T0` (CPU)** | **Shareability forecast:** Using Item 96's shared/private split *(chat checkpoints caveat)*, record the share of each planned edit (`HOUSE` pairs, ladder `+1`, fact keys) inside the shared subspace as a pre-run prediction. | Queued (CPU, pre-commit first) | *TBD* |
| **`T0b` (HF GPU, small)** | **Write-side coverage (Review step 0):** At each candidate write site, measure the share of $B$'s output-sensitive directions (Jacobian-vector products on held-out text) inside the subspace the hub can write. | Queued (HF GPU, pre-commit first) | *TBD* |
| **`T1` (CPU, cached Sec 4.1)** | **Cross-family onboarding & hub-vs-direct geometry:** Compatibility screen per joiner; GPA frozen on 4 families, 5th attached from disjoint calibration text; per-item displacements hub vs. rank-matched direct vs. shuffled correspondence. **Reading:** hub keeps `>= 80%` of direct's per-item direction agreement and beats shuffled with CI `> 0`; neighbour overlap reported separately. | Queued (CPU, pre-commit first) | *TBD* |
| **`T2` (Qwen3 Size Ladder, amended per Sec. B)** | **Within-family cross-size hub & direct (`14B → 0.6B`, shared tokenizer):** `tok4` primary for Part 1, cross-depth CKA, and `0.6B` write-layer choice (`passage_mean` diagnostic flagged for `pos0` sink + shared length; offline `pos0` effect size reported). Locked Part 2 primary reading unchanged; beside it: share of native ceiling (with paired CI when native clearly beats controls), neutral-text side-effect budget secondary dose, val-transfer secondary write layer, saved per-item predictions/digit logits/controls for paired hub-vs-direct row `(a)`. | `14B` queued inside `r2` (`6b133e91`); `<=8B` on HF GPU; analysis amended before run | *TBD* |
| **`T3` (Fact-key hub test, Log §12.3 / Item 71)** | **Cross-family causal hub + held-out family onboarding + held-out whole relations (`k = 256, 512`):** Arms: pairwise-facts (positive), pairwise-neutral, hub, hub with held-out family as donor and as recipient. **Reading:** Item 71 bars on native comparison & negative controls, plus hub loss `<= 20%` relative to direct map. *(Cache donor keys first so one ~30B `bf16` model loads at a time on `rtx-pro-6000`, or use larger GPU if cheaper.)* | Queued (HF GPU, pre-commit + credit check first) | *TBD* |
| **`T4` (Exp 241 rerun)** | **Cross-family causal steering with ceiling:** Recipient-native ceiling arm, dose sweep up to the native flip point, and read/write depths chosen by validation transfer on development pairs (+ covariance-matched random & distractor controls). | Queued (HF GPU / `dreamer`, pre-commit first) | *TBD* |
| **`T5` (Design only until `T1` & `T3` pass)** | **Real change of shape (Review step 3):** Donor deformation evaluated on $B$'s independent before/after landmark distances at a later read site, including Fable's **single-vector variant** and **twin texts as forward-pass contrast pairs**. | **Design only (gated on `T1` & `T3`)** | *Held* |
| **Item 167 `R1c --mode full_g4` (`E4B ↔ 31B`)** | Cross-scale reasoning depth alignment (`30/50/70/85%`). | Active (`31B` extract in `r2` `6b133e91` Item 4) | *TBD* |
| **Big-vs-Many (`1ee204fc`, `Gemma 4 31B` & `OLMo-3-32B`)** | Large-model outlier-muted PCA. *(Note: `1ee204fc` does not save PCA basis/mean, so its muted frame cannot project new hub states; save basis/mean in any future hub capture.)* | Active (`r2` `6b133e91` Items 3A/3B; untouched) | *TBD* |
| **Parked** | Learned Tier-2 lifter (until linear hub vs. direct loss is known) and Tier 3 permanent weight patches. | **Parked** | — |
