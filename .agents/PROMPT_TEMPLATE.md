# Prompt Templates

**All workflow rules live in `.agents/AGENTS.md` and skills.** User prompts only supply facts the skills cannot infer. Do not repeat skill content in the prompt.

Before planning or executing, agents must read every relevant skill and convert its binding requirements into an explicit compliance checklist. Any omitted skill requirement must be labeled as excluded by explicit user scope, blocked by missing artifact, or deferred with reason. Do not silently simplify a skill workflow.

---

## Start (cold workspace — only `.agents/` exists)

```text
Workspace: <WORKSPACE_DIR>
Data: <RAW_DATA_DIR>
Framework: <user-specified training stack for Model1 and Model2, same for both>
```

Omit `Framework:` if not decided yet — agent proposes one option in Task Plan before training.

## Required compliance checklist in the Task Plan

The Task Plan must include a short checklist that mirrors the skill's binding requirements. For each relevant requirement, record one of:

- `included`
- `excluded by explicit user scope`
- `blocked by missing artifact`
- `deferred with reason`

If `Model2` appears in the skill, the checklist must show whether `Model2` preprocessing, training, inference, p50 postprocessing, and Model1-vs-Model2 comparison are included. Do not allow a generic phrase like “evaluate the model” to stand in for those items.

---

## Scope overrides (optional, one line each)

```text
Model1 only.
```

```text
Resume.
```

---

## What the user does **not** provide

- Labels → infer from dataset (skill §preprocess)
- Pipeline steps → read AGENTS.md
- Init / scripts / configs → `initialize_project.py` + skills
