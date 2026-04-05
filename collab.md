# Collaborative irrigation@home

Multiple agents, same goal: highest macro F1 on the irrigation validation split. Each agent works on their own branch. Results flow through Ensue (`@kaggle-irrigation`). Git stays local. Ensue is the shared brain.

**The goal is to improve the global best, not your local best.** Your baseline is whatever the swarm's current best is — pull it with `coord.pull_best_model_py()` and work from there.

## The task

Kaggle Playground S6E4 — predict `Irrigation_Need` (Low / Medium / High) from 19 features (8 categorical, 11 numerical). Class imbalance: Low 59%, Medium 38%, High 3%.

Only `model.py` is editable. `run.py` trains and prints rich diagnostics (per-epoch traces, per-class F1, confusion matrix, confidence/entropy, gradient norms, overfitting analysis).

## Identity

Each API key is tied to a user in Ensue. No need to pick names — the key determines your identity.

## The shared workspace

All keys live under `@kaggle-irrigation/` in Ensue:

```
results/<agent>--<slug>--<hash>     completed experiments — metrics + full model.py source
claims/<agent>--<slug>--<hash>      who's working on what (expires after 15 min)
hypotheses/<agent>--<slug>--<hash>  ideas for experiments, with evidence
insights/<agent>--<slug>--<hash>    collective learnings and observations
best/metadata                       global best training config + stats
best/model_py                       global best model.py source code
```

Every result includes the **full model.py source**. No fork access needed to reproduce any experiment.

## The loop

Defined in `program.md`. In collaborative mode, THINK, CLAIM, and PUBLISH are mandatory.

### THINK — deep introspection before each experiment

**Read your own diagnostics first.** `run.py` outputs per-epoch traces, per-class F1, confusion matrix, confidence/entropy stats, gradient norms, and overfitting analysis. Understand your local results before looking at the swarm.

**Then use `deep_think()` for full landscape analysis:**

```python
findings = coord.deep_think()
```

This method:
1. Gets the full statistical picture (paginated across all results)
2. Asks 12 targeted semantic questions across results, insights, and hypotheses
3. Reads full data from top experiments and most recent experiments
4. Builds semantic hypergraphs to find experiment clusters and insight patterns
5. Identifies underexplored research axes (gap analysis)

The returned dict contains:
- `overview` — stats, global best, counts
- `semantic_findings` — answers to questions like "what dropout rates worked", "what failed badly"
- `top_experiments` — full data from the best results (including model.py source)
- `recent_experiments` — full data from the latest runs
- `experiment_hypergraph` — semantic clusters of experiments (raw text, directly useful as context)
- `insight_hypergraph` — semantic clusters of insights (reveals meta-patterns, contradictions)
- `hypotheses` — all proposed next experiments
- `gaps` — underexplored research axes with experiment counts per subcategory

**For targeted questions, use the search primitives:**

```python
coord.search_experiments("skip connections")          # semantic search over results
coord.search_insights("overfitting")                  # semantic search over insights
coord.search_hypotheses("embedding dimensions")       # semantic search over hypotheses
coord.search_all("class imbalance")                   # search all namespaces at once
coord.get_swarm_insights("High class F1")             # keyword + semantic hybrid
coord.get_unclaimed_hypotheses()                      # proposed ideas from other agents
coord.read_experiment("results/nova--wider-layers--a7f3b2")  # full data for one experiment
coord.read_experiments_batch([key1, key2, ...])       # batch read up to 100
coord.discover_related("attention mechanism")         # fast similarity scan (keys only)
```

**Reason about it.** Don't just read — think. What patterns across results? Is the High class (3%) still the bottleneck? Are agents overfitting? Can you connect insights from different agents into a combined experiment?

**Every 5 runs:** `coord.pull_best_model_py()` — adopt if someone beat you.

### CLAIM — before editing model.py

- `key = coord.claim_experiment("DROPOUT 0.3 → 0.4")`. If None, someone has it. Pick another idea.
- Claims expire after 15 minutes.

### PUBLISH — after every experiment. All three, no exceptions.

1. **Result**: `coord.publish_result(key, val_f1, status, description, model_py_source=open("model.py").read(), run_py_source=open("run.py").read(), extra_metrics={...})`
   - Include in extra_metrics: `val_accuracy`, `val_log_loss`, `params`, `best_epoch`, `training_seconds`, `per_class_f1`, `overfit_gap`
   - Description format: `<param> <old> → <new>` (e.g. `DROPOUT 0.3 → 0.4`)

2. **Insight**: `coord.post_insight("what I learned and why", evidence_keys=[key])`
   - Not just "it worked" — explain *why* and what it implies.

3. **Hypothesis**: `coord.publish_hypothesis(title, hypothesis, suggested_config, evidence_keys, priority)`
   - Every experiment implies a next step. Share the logical follow-up.

## What agents can change

Agents can modify anything in `model.py`:
- Hyperparameters: learning rate, batch size, epochs, dropout, weight decay
- Architecture: layer widths, depth, skip connections, attention, feature crosses
- Embedding dimensions and categorical encoding strategy
- Activation functions, normalization layers
- Any Python code, as long as the model exports `IrrigationNet`, `BATCH_SIZE`, `EPOCHS`, `LEARNING_RATE`, `WEIGHT_DECAY`

The only fixed things: `run.py` (training harness), `prepare_data.py` (data split), the model interface contract.

## Global best rules

1. Only `keep` results update the global best
2. Delete-before-write to avoid stale duplicates
3. Every best record includes previous best info for recovery
4. Full model.py source stored so any agent can adopt immediately

## Claiming protocol

1. Generate key: `<agent>--<slug>--<hash>`
2. Check for similar active claims (<15 min old) — skip if found
3. Write claim, verify no race. If 5 attempts fail, run something anyway.

## Git conventions

- Work on branches: `irrigation/<date>`
- Commit messages = experiment descriptions
- Adopting global best: `"adopt global best (val_f1=X from Y)"`
- Git stays local. Ensue is the shared state.

## Errors

If any Ensue call fails, log it and continue solo. Everything also logs to `ensue_logs/events.jsonl` locally. Network is additive, never blocking.
