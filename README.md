# itinerary-evals

![Itinerary evals at a glance: 100 traces read, failure taxonomy, automated checks, LLM judge, release gate passed](figures/at-a-glance.svg)

**In plain English:** a pre-launch evaluation loop for an AI trip planner: find how it fails, measure it automatically, and ship only when the checks pass.

**Why it matters**
- **Grounded in real failures:** 100 traces read by hand; the top failure was invented hotels.
- **Honest about the judge:** agreement with human labels reached kappa 0.515 against a 0.6 target, so it monitors but does not gate.
- **Clear go/no-go:** prompt v5 passed a 30-trip gate with every check at 1.000.

---


A pre-traffic evaluation loop for a GenAI trip planner, built "look first": I read every trace before writing a single metric. Langfuse handles tracing, scores, datasets, prompts and experiments; Claude Haiku generates the itineraries.

## The problem
Before launch there is no real traffic to evaluate. What can you build now that is still worth having once users arrive?

## What I did
1. Built a deliberately weak generator for 100 synthetic travellers (about 30% tricky) across Goa, Tokyo and Paris, against a mock hotel and restaurant inventory.
2. Read all 100 traces by hand: 13 failed. Turned my notes into a failure taxonomy. The top failure was invented hotels, then going over budget.
3. Wrote three code checks: the output parses, every hotel exists in the inventory, and the total is within budget.
4. Wrote one LLM judge for a softer failure: does the plan explain how it meets the traveller's budget and diet?
5. Validated the judge on 60 hand-labelled traces, split into dev and test sets.
6. Compared prompts v4 and v5 on a 100-item golden dataset, and added a release gate.

## Results
| Check | v4 baseline | v5 candidate |
|---|---|---|
| Output parses | 96/100 | 99/100 |
| Hotels exist in inventory | 95/96 | 98/99 |
| Within budget | 96/96 | 99/99 |

v5's one inventory failure was the right hotel with a malformed ID; a small guardrail now repairs IDs when the name matches exactly. The release gate (`evals/gate.py`) needs parseable and inventory at 0.98 or higher and budget at 0.95 or higher. v5 passed on 30 trips with every check at 1.000.

## Why the judge doesn't gate releases
| Labels (test set, n = 42) | TPR | TNR | Kappa |
|---|---|---|---|
| Original hand labels | 0.636 | 0.556 | 0.145 |
| Labels redone by explicit rules | 0.826 | 0.684 | 0.515 |

My target was kappa 0.6 or higher. Most of the early disagreement was mine: I was failing plans for a problem ("cost far below budget") that the judge's rubric never covered. Fixing the label definitions mattered more than fixing the prompt. Until the judge passes, it monitors but doesn't gate.

## Limits
- All traffic is synthetic, so pass rates won't transfer directly to real users.
- Zero failures in 30 trips only bounds the true failure rate at about 10%.
- For the judge metrics, the positive class is FAIL.

## Run it
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# .env needs LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL,
# ANTHROPIC_API_KEY, LLM_BASE_URL and MODEL. Never commit it.
python run_batch.py --limit 5        # smoke test first
python evals/gate.py --label candidate --limit 30
```

## Repo map
- `generator.py`: the itinerary generator, traced with Langfuse
- `data/`: mock inventory and synthetic personas
- `evals/code_checks.py`, `evals/seed_rules.py`: deterministic checks (with pytest tests)
- `evals/export_labels.py`, `evals/relabel_rules.py`, `evals/score_judge.py`: judge validation
- `evals/build_dataset.py`, `evals/run_experiment.py`, `evals/gate.py`: golden dataset, experiments, gate
