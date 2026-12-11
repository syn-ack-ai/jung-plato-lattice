# Results Note: `READABLE DEPTH ACROSS MODELS` (`Qwen3 0.6B / 1.7B / 8B` & `Gemma 4 E2B / E4B`, Zero Compute)

- **Authority:** Author's Note `2026-12-06 ~10:50 PT`, Item 1.
- **Status / wording lock (until 5-model token-type control finishes):** **"worth chasing; one task style"**.
- **Sources (zero new compute):** `exploratory_gap_census_and_teacher_aim_report.json` (`034b9d94`, `Qwen3-0.6B-Base`, `Qwen3-8B-Base`, `google/gemma-4-E2B`, `google/gemma-4-E4B`) and `exploratory_student_size_3a_3b_report.json` (`b1f0ca10`, `Qwen3-1.7B-Base`), `census_disc (seed = 20261247)`, pooled cross-form linear read-out `held_by_layer` over residual states `l = 0..n_layers` (`l = k` = post-layer `k - 1`), reported as `l / n_layers`.
- **Headline reading:** **`READABLE_DEPTH_CONSISTENT`** — all five medians lie within `0.10` of each other:
  - **First state `held >= 0.50` (over crossing families):** `0.7500` (`0.6B`, `8/12`) · `0.7143` (`1.7B`, `11/12`) · `0.6667` (`8B`, `11/12`) · `0.7143` (`E2B`, `8/12`) · `0.7143` (`E4B`, `9/12`) — spread **`0.0833 <= 0.10`**.
  - **Half-way from chance to peak (identical on all 12 and on crossing subset):** `0.7143` · `0.7143` · `0.6667` · `0.7143` · `0.7143` — spread **`0.0476 <= 0.10`**.
- **Per-form & control note:** `034b9d94` and `b1f0ca10` stored only the pooled `held_by_layer` curve (per-form `held_A_to_B` / `held_B_to_A` were scalars at `eval_layer`). Full per-form (`A` & `B`, cross-form and within-form) curves and the 5-model answer token-type control (`DEPTH_IS_SPECIFIC` vs `DEPTH_IS_GENERIC`) are scheduled in the upcoming 5-model forward bundle.
- **Architectural note (Gemma 4):** `E2B` (`35L`) crossings cluster on multiples of `5` (`L20, L25, L30`; `5/8` at exact `L25`) and `E4B` (`42L`) crossings cluster on multiples of `6` (`7/9` at exact `L30`, `1/9` at `L36`), corresponding to Gemma 4's periodic global full-attention layers (to be verified against `config.layer_types` in the forward bundle). Note `compute_inc` cross-form probes read `init_x` rather than `x + 1` on all five models (bijection audit verified).

| Family | `0.6B` (`28L`) `l05` (`l/L`) / `lhw` (`l/L`) | `1.7B` (`28L`) `l05` (`l/L`) / `lhw` (`l/L`) | `8B` (`36L`) `l05` (`l/L`) / `lhw` (`l/L`) | `E2B` (`35L`) `l05` (`l/L`) / `lhw` (`l/L`) | `E4B` (`42L`) `l05` (`l/L`) / `lhw` (`l/L`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `lookup_2assign` | `21 (.750)` / `21 (.750)` | `21 (.750)` / `21 (.750)` | `24 (.667)` / `24 (.667)` | `—` / `21 (.600)` | `30 (.714)` / `30 (.714)` |
| `lookup_3assign` | `—` / `20 (.714)` | `21 (.750)` / `21 (.750)` | `25 (.694)` / `24 (.667)` | `—` / `30 (.857)` | `—` / `30 (.714)` |
| `alias_chain` | `—` / `21 (.750)` | `—` / `13 (.464)` | `—` / `25 (.694)` | `—` / `28 (.800)` | `—` / `31 (.738)` |
| `dict_lookup` | `21 (.750)` / `20 (.714)` | `20 (.714)` / `20 (.714)` | `24 (.667)` / `24 (.667)` | `28 (.800)` / `25 (.714)` | `30 (.714)` / `30 (.714)` |
| `list_indexing` | `20 (.714)` / `20 (.714)` | `20 (.714)` / `20 (.714)` | `23 (.639)` / `23 (.639)` | `20 (.571)` / `20 (.571)` | `30 (.714)` / `30 (.714)` |
| `func_arg_binding` | `20 (.714)` / `20 (.714)` | `20 (.714)` / `20 (.714)` | `24 (.667)` / `24 (.667)` | `25 (.714)` / `25 (.714)` | `31 (.738)` / `31 (.738)` |
| `var_shadowing` | `—` / `20 (.714)` | `20 (.714)` / `20 (.714)` | `24 (.667)` / `24 (.667)` | `25 (.714)` / `25 (.714)` | `30 (.714)` / `30 (.714)` |
| `entity_in_box` | `22 (.786)` / `22 (.786)` | `20 (.714)` / `20 (.714)` | `25 (.694)` / `25 (.694)` | `—` / `25 (.714)` | `—` / `40 (.952)` |
| `latest_status` | `—` / `18 (.643)` | `26 (.929)` / `20 (.714)` | `22 (.611)` / `22 (.611)` | `25 (.714)` / `25 (.714)` | `36 (.857)` / `30 (.714)` |
| `instruction_override` | `24 (.857)` / `18 (.643)` | `25 (.893)` / `20 (.714)` | `24 (.667)` / `24 (.667)` | `30 (.857)` / `30 (.857)` | `30 (.714)` / `30 (.714)` |
| `pronoun_reference` | `21 (.750)` / `21 (.750)` | `22 (.786)` / `21 (.750)` | `24 (.667)` / `25 (.694)` | `25 (.714)` / `25 (.714)` | `30 (.714)` / `30 (.714)` |
| `compute_inc` *(reads `init_x`)* | `20 (.714)` / `20 (.714)` | `20 (.714)` / `20 (.714)` | `24 (.667)` / `24 (.667)` | `25 (.714)` / `25 (.714)` | `30 (.714)` / `30 (.714)` |
| **Median (`l05` / `lhw`)** | **`0.750` / `0.714`** (`8/12`) | **`0.714` / `0.714`** (`11/12`) | **`0.667` / `0.667`** (`11/12`) | **`0.714` / `0.714`** (`8/12`) | **`0.714` / `0.714`** (`9/12`) |
