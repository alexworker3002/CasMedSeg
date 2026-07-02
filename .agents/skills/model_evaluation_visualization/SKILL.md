---
name: model-evaluation-visualization
description: >
  Evaluate Model1 vs Model2 with true 3D Dice, visualize worst-case comparisons,
  compare argmax vs p50 decoding, produce domain-stratified validation reports,
  and render Model2 seven-channel cascade inputs. It can also build local
  browser-based pivot dashboards only when the user explicitly requests
  interactive visualization of computed results. Use when comparing segmentation
  models, generating evaluation reports, visualizing predictions, inspecting
  HP/HR cascade channels, checking domain behavior, or after Model1/Model2
  training completes.
---

# Model Evaluation & Visualization

This skill runs **post-training evaluation and visualization** for the medical segmentation pipeline. It consumes artifacts from upstream skills and writes structured reports under `documents/`.

> [!IMPORTANT]
> **Agent notes**
> - After Model1 + Model2 unless scoped to Model1-only.
> - Resolve paths from project config; example paths in this skill are illustrations only.
> - Training-log Dice is informational; original-resolution 3D Dice here is authoritative.

---

## 0. Sequential Dependency

Execute **only after** these upstream steps complete:

1. [medical-segmentation-preprocess](../medical_segmentation_preprocess/SKILL.md) — dataset layout, splits, `label_volume_stats.csv`, Model1 checkpoint.
2. [multichannel-cascade-training](../multichannel_cascade_training/SKILL.md) — cascade dataset (7-channel inputs), Model2 checkpoint.

Required artifacts:

| Artifact | Default path |
| --- | --- |
| Project config | `configs/project_config.json` |
| Train/val splits | `data/preprocessed/Dataset101_MnM_EDES/splits.json` or project `splits.csv` |
| Domain/source metadata | split/index records with `domain`, `source`, `site`, `center`, `vendor`, `scanner`, or inferable source folders |
| Model1 checkpoint | `data/results/best_model.pth` (or project path) |
| Model2 checkpoint | `data/results/best_model2.pth` (or project path) |
| Cascade dataset | `data/raw/Dataset102_MnM_EDES_Cascade/` (or project path) |
| Label stats (percentiles) | `documents/label_volume_stats.csv` |

> **Validation set only**: All comparative evaluation **MUST** use cases from splits → `"val"`. Never evaluate on training cases when reporting model quality.

---

## 1. Evaluation Standards (align with cascade skill)

These rules match [multichannel-cascade-training §4](../multichannel_cascade_training/SKILL.md):

- Report **per-class 3D Dice** (LV, MYO, RV) plus overall mean foreground Dice.
- Compute Dice on the **full 3D volume** at **original NIfTI resolution** after inference resize-back — **not** training-time pseudo-Dice on `128×128×16`.
- Formula: $\text{Dice}(P,G) = 2|P \cap G| / (|P| + |G|)$; empty-empty → 1.0, empty mismatch → 0.0.
- Training log `mean_dice` (from [training-monitor](../training_monitor/SKILL.md)) is **informational only**; this skill produces the authoritative validation 3D Dice.
- If validation cases contain multiple domains/sources, report metrics both overall and stratified by domain/source. Include case and patient counts per domain so low-sample strata are visible.
- When comparing decoding behavior, evaluate **all four combinations** on the same cases: Model1+argmax, Model1+p50, Model2+argmax, Model2+p50. Label argmax vs p50 clearly in every table, figure, and filename.

### Domain / Source Stratification

Before evaluation, build a `case_id -> domain` mapping using the same priority as [medical-segmentation-preprocess](../medical_segmentation_preprocess/SKILL.md): explicit fields first (`domain`, `source`, `site`, `center`, `vendor`, `scanner`, `institution`), then source folders in image/label paths. If no reliable signal exists, mark all cases as `unknown` and state that domain-stratified reporting is unavailable.

When multiple validation domains exist, every evaluation report must include:

- Validation domain/source distribution: case count and patient count per domain.
- Whether each validation domain/source appears in the training split; explicitly list validation-only domains.
- Overall Model1 and Model2 Dice.
- Per-domain Model1 and Model2 Dice, including per-class Dice and mean foreground Dice.
- Per-domain delta `Model2 - Model1` for each decoding mode being compared.
- Per-domain delta `p50 - argmax` for each model when decoding-mode comparison is requested.
- Per-domain case-level counts: improved, degraded, and equal, computed on mean foreground Dice.

### Prediction decoding modes

| Mode | Script | When to use |
| --- | --- | --- |
| **Argmax (default)** | `evaluate_and_compare_models.py` | Fast side-by-side Model1 vs Model2 comparison |
| **50% foreground-ratio postprocess** | `postprocess_model2.py` + `evaluate_3d_dice.py` | Official Model2 final output per cascade skill §3 |
| **Single-model report** | `evaluate_3d_dice.py` | One model, one prediction directory |

For p50 decoding, follow [multichannel-cascade-training §3](../multichannel_cascade_training/SKILL.md) exactly: ratios are percentiles of `class_voxel_count / total_foreground_voxel_count`; Model2's own argmax foreground size determines the total foreground count; classes are allocated in ascending training-set mean foreground-ratio order; each assigned class is removed from the remaining foreground before the next class is thresholded. Agents **MUST NOT** evaluate p50 with independent per-class top-k masks, total-image ratios, arbitrary class order, or post-hoc overlap resolution.

The p50 evaluation prior **MUST** come from foreground composition-ratio percentile columns only. Do not use volume-sorted percentiles, physical-volume percentiles, raw-voxel percentiles, or total-image-ratio percentiles for p50 decoding metrics.

> `evaluate_and_compare_models.py` uses **argmax** for both models. For Model2 final metrics with 50% foreground-ratio truncation, run `postprocess_model2.py` first, then `evaluate_3d_dice.py` on the postprocessed directory. If the user asks to compare argmax and p50, run both decoding modes for **both** Model1 and Model2 and report p50 as a decoding mode, not as an unlabeled replacement for argmax.

---

## 2. Workflow A — Compare Model1 vs Model2

Runs validation inference (if needed), computes 3D Dice, ranks Model1 worst cases, and generates comparison figures.

If bundled scripts do not match the project's framework, use equivalent evaluation entry points; keep §1 standards unchanged.

```bash
<ENV_PYTHON> scripts/evaluate_and_compare_models.py \
  --config configs/project_config.json \
  --cascade_dir data/raw/Dataset102_MnM_EDES_Cascade \
  --splits data/preprocessed/Dataset101_MnM_EDES/splits.json \
  --model1_ckpt data/results/best_model.pth \
  --model2_ckpt data/results/best_model2.pth \
  --output_dir documents/model_comparison \
  --worst_n 10
```

Use `--skip_inference` when predictions already exist under `data/results/predictions_model{1,2}/`.

### Outputs (`documents/model_comparison/`)

| File | Content |
| --- | --- |
| `evaluation_report.md` | Overall and per-domain per-class summary tables, worst-N case table, embedded figures |
| `dice_comparison_summary.png` | Bar chart: Model1 vs Model2 per class + overall |
| `dice_by_domain_summary.png` | Bar chart or table-style plot showing Model1 vs Model2 Dice stratified by domain/source when multiple domains exist |
| `decoding_comparison_report.md` | Model1/Model2 × argmax/p50 comparison tables, with `Model2 - Model1` and `p50 - argmax` deltas |
| `valid_domain_decoding_report.md` | Validation-only domain/source stratification for Model1/Model2 × argmax/p50 |
| `pivot_tables/` | Optional user-requested browser-friendly pivot tables, CSV/HTML exports, plots, and optional workbook exports |
| `pivot_dashboard/index.html` | Optional user-requested local interactive dashboard for pivot-table exploration without external viewers |
| `worst_{rank:02d}_{case_id}.png` | 4-panel: GT / Model1 / Model2 / Δ Dice |

### Worst-case selection logic

1. Compute mean foreground 3D Dice per validation case for **Model1**.
2. Sort ascending; take top `--worst_n` (default 10).
3. For each, render Model1 and Model2 on the **same slice** (slice with max GT foreground voxels).
4. Overlay colors: LV=red, MYO=green, RV=blue (α≈0.55).

### Agent reporting checklist

After running Workflow A, report to the user:

- [ ] Per-class and overall 3D Dice for both models with Δ(M2−M1)
- [ ] Validation domain/source distribution and whether validation contains domains absent from training
- [ ] Per-domain 3D Dice and Δ(M2−M1) when multiple domains are present
- [ ] If both decoding modes were requested: Model1/Model2 × argmax/p50 table, Δ(M2−M1) per decoding mode, and Δ(p50−argmax) per model
- [ ] How many of the worst-N cases Model2 improved vs degraded
- [ ] Paths to `evaluation_report.md` and summary plot
- [ ] Note if argmax mode was used (vs 50% postprocess for Model2)

---

## 3. Workflow B — Visualize Model2 Seven-Channel Inputs

Inspect cascade inputs built by `generate_cascade_inputs.py` (HP/HR masks from Model1 probabilities).

```bash
<ENV_PYTHON> scripts/visualize_model2_inputs.py \
  --cascade_dir data/raw/Dataset102_MnM_EDES_Cascade \
  --cases <CASE_ID> [CASE_ID ...] \
  --output_dir documents/model2_inputs
```

### Channel layout (from `dataset.json`)

| Channel | Name | Truncation |
| --- | --- | --- |
| 0 | MRI | Raw image (Z-score on ch0 only at train time) |
| 1–3 | HP_LV, HP_MYO, HP_RV | Model1 probs, **1%** foreground-ratio threshold |
| 4–6 | HR_LV, HR_MYO, HR_RV | Model1 probs, **99%** foreground-ratio threshold |

Percentiles come from `documents/label_volume_stats.csv`. For cascade HP/HR masks and Model2 p50 postprocessing, the denominator **MUST** be total foreground voxels; do not use total-image ratios for these thresholds.

### Outputs (`documents/model2_inputs/`)

| File | Content |
| --- | --- |
| `{case_id}_7ch_raw.png` | 2×4 grid: all 7 channels on one slice |
| `{case_id}_7ch_overlay.png` | MRI + GT + HP composite; per-class HP (solid) vs HR (dashed contour) |
| `README.md` | Index with channel table and embedded images |

### Case selection guidance

| User intent | Cases to pass to `--cases` |
| --- | --- |
| Inspect Model1 failures | Worst-N case IDs from Workflow A report |
| Inspect Model2 gains | Cases where Model2 Dice > Model1 in worst-N table |
| Inspect domain behavior | Include representative cases from each validation domain/source; prioritize each domain's worst Model1 cases and largest Model2 gains/losses |
| Ad-hoc inspection | Any case ID present in `cascade_dir/imagesTr/` |

Optional: `--slice_idx N` to fix slice; default auto-picks slice with most GT foreground.

When multiple validation domains exist, visualization outputs and README/index text must label each case with its domain/source. The selected visualization set should not come from only one domain unless the user explicitly requests that domain.

---

## 4. Workflow C — Single-Model 3D Dice (optional)

For one model's predictions directory:

```bash
<ENV_PYTHON> scripts/evaluate_3d_dice.py \
  --gt_dir data/raw/Dataset101_MnM_EDES/labelsTr \
  --pred_dir <predictions_dir> \
  --config configs/project_config.json \
  --output_report documents/evaluation_<model>.md
```

Filter to validation cases only when interpreting results (script evaluates all GT files present; ensure `pred_dir` contains val cases only, or post-filter the report).

---

## 5. Workflow D — Decoding-Mode and Domain-Stratified Comparison

Use this workflow when the user asks to compare argmax vs p50, asks why final segmentation changed under p50, or asks for validation-domain behavior.

1. Evaluate these four validation CSVs on the same validation cases:
   - Model1 argmax
   - Model1 p50
   - Model2 argmax
   - Model2 p50
2. Optionally compute the same four CSVs for test as secondary evidence, but never substitute test for the validation-domain report.
3. Build a `case_id -> domain` mapping from validation split metadata. Prefer explicit fields (`domain`, `source`, `site`, `center`, `vendor`, `scanner`, `institution`), then infer from source folders.
4. Build a `domain -> seen_in_train` flag from the training split and list validation-only domains.
5. Generate:
   - Overall decoding table: Model1/Model2 × argmax/p50, with mean and per-class Dice.
   - `Model2 - Model1` deltas for argmax and p50.
   - `p50 - argmax` deltas for Model1 and Model2.
   - Validation domain/source distribution: domain, seen-in-train flag, case count, patient count.
   - Per-domain decoding table and per-domain deltas, including improved/degraded/equal case counts.
   - A compact figure comparing mean Dice by model, decoding mode, and domain.

Recommended outputs:

| File | Content |
| --- | --- |
| `decoding_comparison_report.md` | Overall argmax vs p50 comparison across Model1/Model2 |
| `decoding_summary.csv` | Machine-readable overall decoding summary |
| `decoding_mean_dice_summary.png` | Overall mean Dice plot for Model1/Model2 × argmax/p50 |
| `valid_domain_decoding_report.md` | Validation-only domain/source report |
| `valid_domain_decoding_summary.csv` | Per-domain Model1/Model2 × argmax/p50 Dice |
| `valid_domain_model2_minus_model1.csv` | Per-domain model delta by decoding mode |
| `valid_domain_p50_minus_argmax.csv` | Per-domain decoding delta by model |
| `valid_domain_mean_dice_summary.png` | Per-domain model/decoding plot |

> Reporting rule: If Model2 p50 is the official final output, still keep Model2 argmax in decoding-comparison reports as a labeled reference. Do not silently mix argmax checkpoint-selection metrics with p50 final-segmentation metrics.

---

## 6. Workflow E — User-Requested Local Pivot Dashboard

Use this workflow **only when the user explicitly asks** for an interactive visualization environment, pivot-table viewer, dashboard, browser-based report, or other visual exploration of already computed results. Do **not** run this workflow automatically as part of ordinary model evaluation, model comparison, domain reporting, or final-report generation.

The dashboard must be usable in a browser through a local HTTP server and must not require Excel, LibreOffice, or external web services.

Recommended toolchain:

| Tool | Purpose |
| --- | --- |
| `pandas` | Read evaluation CSVs, reshape long/wide tables, build pivot tables and deltas |
| `matplotlib` | Generate static PNG charts such as bars and heatmaps |
| self-contained HTML/CSS/JavaScript | Provide tabs, filters, sorting, metric selectors, heatmaps, and case-level browsing |
| `python -m http.server` | Serve the dashboard locally so linked CSV/PNG/HTML assets load consistently |
| `openpyxl` / `xlsxwriter` | Optional workbook export only; never make this the sole viewing path |

Dashboard capabilities:

- Overall pivot view: model × decoding mode × split, with mean and per-class metrics.
- Stratified pivot view: model × decoding mode × metadata stratum, with case/patient counts when available.
- Delta views: model-to-model deltas and decoding-mode deltas, including improved/degraded/equal counts.
- Case explorer: filter by stratum, model, decoding mode, metric, patient/case identifier, and sort by any metric.
- Asset browser: direct links to generated CSV, HTML, Markdown, PNG, and optional workbook files.
- Offline/self-contained operation: avoid CDN dependencies; embed the data or load local generated assets.

Implementation rules:

- Keep reusable skill documentation generic. Do not hard-code private dataset names, concrete stratum values, paths containing sensitive identifiers, or experiment-specific numbers into the skill.
- Discover available columns, strata, model names, decoding modes, and metrics at runtime from local CSV/index metadata.
- Prefer a generated `index.html` plus local assets under a report directory; if linked assets are used, start a local server from their common parent directory and report the URL.
- Validate the dashboard before reporting completion: HTTP 200 for the dashboard, HTTP 200 for at least one linked table and one linked plot, and JavaScript syntax check when a JS runtime is available.

Recommended outputs:

| File | Content |
| --- | --- |
| `pivot_tables/*.csv` | Machine-readable pivot tables and deltas |
| `pivot_tables/*.html` | Browser-readable static table exports |
| `pivot_tables/*.png` | Static bar charts or heatmaps |
| `pivot_tables/pivot_tables_report.md` | Compact index and key tables |
| `pivot_dashboard/index.html` | Interactive local dashboard |

---

## 7. Full Post-Training Pipeline (recommended order)

When the user asks to **evaluate and visualize** both models end-to-end:

```
Task Progress:
- [ ] Step 1: Run Workflow A (compare + worst-case figures)
- [ ] Step 2: Run Workflow D when decoding-mode comparison or domain reporting is requested
- [ ] Step 3: Extract validation domain/source distribution and per-domain metric deltas
- [ ] Step 4: Extract worst-N case IDs overall and representative worst/gain/loss cases per domain
- [ ] Step 5: Run Workflow B on a domain-aware case set (7-channel inputs)
- [ ] Step 6: Summarize findings (overall Dice, argmax/p50 behavior, per-domain Dice, failure patterns, HP/HR quality)
```

Optionally add Workflow C with `postprocess_model2.py` output for official Model2 metrics.

Workflow E is a separate, user-initiated viewing layer. Run it only after the user asks to visualize computed tables/results interactively or states that spreadsheet/workbook files are not an acceptable viewing format.

---

## 8. Script Dependencies

These scripts import model architectures from the training scripts deployed by upstream skills:

- `evaluate_and_compare_models.py` → `train_3d_unet.py`, `train_3d_unet_model2.py`

Ensure workspace initialization copied all scripts:

```bash
<ENV_PYTHON> .agents/skills/medical_segmentation_preprocess/scripts/initialize_project.py --workspace <WORKSPACE_DIR>
```

When the project uses custom training scripts instead of the defaults above, wire evaluation to those checkpoints without changing the evaluation standards in §1.

---

## 9. Troubleshooting

| Issue | Resolution |
| --- | --- |
| `ModuleNotFoundError: torch` | Use the same `<ENV_PYTHON>` as training (e.g. conda env with CUDA) |
| Missing cascade channels | Re-run `generate_cascade_inputs.py` from cascade skill §1 |
| Missing checkpoints | Confirm training finished; check `data/results/best_model*.pth` |
| Empty HP/HR masks | Model1 failed on case; inspect with Workflow B and compare to GT |
| Dice mismatch vs training log | Expected — training uses resampled volumes; this skill uses original-space 3D Dice |
| Argmax and p50 numbers are mixed in reports | Regenerate decoding-mode reports with explicit `mode` columns and separate argmax reference from p50 final output |
| Domain report has one `unknown` domain | Re-check split/index records for explicit domain fields or source-folder names; if no reliable signal exists, state that stratification is unavailable |
| User cannot open workbook exports | If the user asks for browser-based viewing, build and serve Workflow E's local HTML dashboard; workbook files are optional secondary artifacts |
| Dashboard opens but linked assets fail | Serve from the common parent directory with `python -m http.server` and verify HTTP 200 for dashboard, table, and plot URLs |
| Dashboard leaks sensitive labels | Regenerate using runtime metadata only and remove hard-coded private names, concrete stratum values, and experiment-specific numbers from reusable templates |

---

## 10. Modifying Behavior

| Change | Edit |
| --- | --- |
| Dice formula / empty handling | `calculate_3d_dice()` in `evaluate_3d_dice.py` or `evaluate_and_compare_models.py` |
| Model2 50% truncation | `postprocess_model2.py` |
| Model1/Model2 argmax vs p50 comparison | Evaluation/report scripts that produce `decoding_comparison_report.md` |
| Validation domain/source stratification | Evaluation/report scripts that build `case_id -> domain` and `domain -> seen_in_train` mappings |
| Local pivot/dashboard visualization | Scripts that generate `pivot_tables/` and `pivot_dashboard/index.html` using pandas, matplotlib, and self-contained browser UI |
| HP/HR percentile thresholds | Regenerate stats or edit `generate_cascade_inputs.py` |
| Overlay colors / layout | `evaluate_and_compare_models.py`, `visualize_model2_inputs.py` |
| Worst-case count | `--worst_n` flag |
