# Custom Agent Rules for Workspace

## Cold start

The user may begin with **only** `.agents/` — no configs, scripts, models, or prior instructions. Agents **MUST**:

1. Read this file and linked skills (pipeline order below).
2. Run [initialize_project.py](skills/medical_segmentation_preprocess/scripts/initialize_project.py) to materialize workspace scaffolding.
3. Infer **labels** from the dataset; infer or accept user **framework** (see below); publish a short **Task Plan**; then execute.

User input is typically: workspace path, raw data path, optional framework, optional scope override (`Model1 only`, `Resume`).

---

## Skill pipeline order

1. [medical-segmentation-preprocess](skills/medical_segmentation_preprocess/SKILL.md) — data prep, Model1 training
2. [multichannel-cascade-training](skills/multichannel_cascade_training/SKILL.md) — cascade dataset, Model2 training
3. [model-evaluation-visualization](skills/model_evaluation_visualization/SKILL.md) — 3D Dice evaluation, model comparison, input visualization

Finishing Model1 alone does **not** complete the task unless the user explicitly narrows scope.

---

## Task planning

Before training, large copies, or declaring done:

1. Read skills in order; follow their steps — do not re-derive workflow from the user prompt.
2. Infer labels from data (`dataset_summary.json`, sample label NIfTI, docs). Ask the user only if ambiguous.
3. **Framework**: user-specified when provided. **Model1 and Model2 MUST use the same framework** (architecture may differ — e.g. input channels — but not different stacks such as custom Model1 + nnU-Net Model2). If unspecified, propose one framework in Task Plan before any training.
4. Publish Task Plan: step status (done / pending / blocked / skipped), inferred labels, framework choice, artifact paths, next action.
5. The Task Plan must include an explicit compliance checklist for every binding skill item. If a required item is not planned, the plan is invalid until it is labeled `excluded by explicit user scope`, `blocked by missing artifact`, or `deferred with reason`.
6. Do not skip Model2 or evaluation because bundled scripts mention `nnUNetv2_*`. Those calls are helpers for projects that **chose** nnU-Net; otherwise implement the same skill algorithms with the chosen framework.

When the user emphasizes completing the task (e.g. 完成任务 / 严谨完成 / 继续任务 / 按规划执行): run the full pipeline 1→2→3 unless scoped otherwise; do not stop silently after Model1.

Optional prompt one-liners: [PROMPT_TEMPLATE.md](PROMPT_TEMPLATE.md).

---

## Skill compliance protocol

Matched skills are binding execution specifications, not optional guidance. Before publishing a Task Plan or executing workflow commands, agents **MUST** read every relevant skill completely and create a visible compliance checklist that maps the skill requirements into the plan.

The checklist **MUST** cover every binding item from:

- skill description and default scope
- IMPORTANT / Agent notes
- sequential dependencies
- required artifacts
- MUST / MUST NOT statements
- workflow sections
- output tables
- reporting checklists

Every binding skill item **MUST** be marked as exactly one of:

- included
- excluded by explicit user scope
- blocked by missing artifact
- deferred with reason

Agents **MUST NOT** silently omit any default skill requirement. If a skill says a workflow applies unless scoped otherwise, include it by default. Generic summaries like “evaluate the model” are insufficient when the skill names specific models, decoding modes, domains, outputs, or visualizations.

Scope reductions such as `Model1 only`, `skip visualization`, `no p50`, or `resume` must be recorded as explicit scope overrides in the Task Plan. If no such override exists, the skill default scope applies.

Failure modes to avoid:

- Do not summarize a skill into a generic workflow.
- Do not replace skill-specific requirements with broad phrases like “evaluate the model”.
- Do not omit Model2, cascade, p50, domain/source, worst-case, validation-only, original-resolution, or visualization requirements when a selected skill includes them by default.
- Do not declare the task ready to execute until every binding skill item has a visible disposition.

---

## Model1 / Model2 scope rule

For any skill or workflow that mentions both Model1 and Model2:

- The default scope is both models.
- Model2-related steps are mandatory unless the user explicitly says `Model1 only` or the required Model2 artifacts are unavailable.
- The Task Plan **MUST** include Model2 checkpoint discovery, Model2 inference/evaluation, Model2-vs-Model1 metrics, and Model2-specific visualizations when the selected skill requires them.
- Agents **MUST NOT** interpret a general request such as “evaluate the model” or “complete the task” as Model1-only if the selected skill defines a Model1-vs-Model2 workflow.

---

## Training monitor

Long runs **MUST** follow [training-monitor](skills/training_monitor/SKILL.md): background execution (`tmux` / equivalent), monitor daemon, no tight log polling.

---

## Dataset classification validation and volume analysis

1. **Ground Truth Class Validation**:
   - The agent MUST determine whether the dataset labels or user inputs are multi-class (multiple foreground categories) or single-class (one foreground category).
   - If the labels indicate a single-class structure, the agent MUST explicitly ask the user for confirmation before proceeding to any downstream preprocessing or training steps.
2. **Foreground Volume & Ratio Calculation under Hierarchical Relationships**:
   - If multi-class labels are detected, the agent MUST evaluate whether there is a hierarchical or membership (隶属) relationship between classes (e.g. nested structures like Tumor Core inside Whole Tumor).
   - If a hierarchical/membership relationship exists: the total foreground volume (denominator) MUST be defined by the volume of the largest overlapping structure.
   - If no hierarchical relationship exists (parallel or mutually exclusive/co-existing structures): the total foreground volume (denominator) MUST be defined as the sum of all foreground class volumes.
3. **Microscopic Structure & Lesion Checks**:
   - The agent MUST inspect the dataset for the presence of microscopic structures, tiny lesions, small tumors, cancer, etc.
   - If present, the agent MUST halt and request explicit user confirmation before proceeding with task planning.
   - Alternatively, the agent can call `search_web` to search for optimal preprocessing methods (e.g., resampling, bounding box cropping, class weighting) and complete the preprocessing accordingly.

## Model definition and domain safety

1. **Key Modeling Details**:
   - When writing model architectures or configuring files based on user prompts, the agent MUST explicitly define and document parameters, testing/training output paths, and loss function definitions (e.g. DiceLoss, CrossEntropy, or combined losses).
2. **Multi-domain Isolation**:
   - If the training, testing, or validation subsets contain data from multiple domains (e.g., multiple vendors, centers, scanners), the agent MUST prompt the user to confirm which domains to select/include.
   - The agent MUST strictly prohibit any custom mixing of domains across splits that could lead to data leakage and artificially inflate validation/testing metrics.
