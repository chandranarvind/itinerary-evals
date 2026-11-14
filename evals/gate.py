"""Gate a prompt label on itinerary-golden-v1. Exit 0 only when every check clears.

Usage:
    python evals/gate.py
    python evals/gate.py --label candidate --limit 30
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from generator import generate_itinerary
from langfuse import Langfuse

from evals.run_experiment import (
    CHECKS,
    DATASET,
    PROMPT,
    _item_evaluator,
    _load_inventory,
    _pass_rates,
    _persona,
)
from evals.seed_rules import load_catalog

THRESHOLDS = {
    "chk_parseable": 0.98,
    "chk_inventory_valid": 0.98,
    "chk_within_budget": 0.95,
}


def _rates(result):
    found = {evaluation.name: evaluation for evaluation in result.run_evaluations}
    rates = {}
    for name in CHECKS:
        evaluation = found.get(f"{name}_pass_rate")
        rates[name] = None if evaluation is None else evaluation.value
    return rates


def _repair_counts(result):
    """Count id repairs across item outputs, grouped by item and the ids swapped."""
    grouped = {}
    total = 0
    for item in result.item_results:
        output = item.output if isinstance(item.output, dict) else {}
        for repair in output.get("_id_repairs") or []:
            if not isinstance(repair, dict):
                continue
            key = (repair.get("item"), repair.get("from"), repair.get("to"))
            grouped[key] = grouped.get(key, 0) + 1
            total += 1
    return total, grouped


def _print_report(prompt, result):
    rates = _rates(result)
    failed = False
    print(f"prompt version: {prompt.version}")
    print(f"{'check':<22} {'pass rate':>10} {'threshold':>10} {'result':>6}")
    for name, threshold in THRESHOLDS.items():
        rate = rates.get(name)
        ok = rate is not None and rate >= threshold
        failed = failed or not ok
        rate_text = "n/a" if rate is None else f"{rate:.3f}"
        print(f"{name:<22} {rate_text:>10} {threshold:>10.2f} {'PASS' if ok else 'FAIL':>6}")
    total, grouped = _repair_counts(result)
    print(f"id repairs: {total}")
    for (name, old_id, new_id), count in sorted(grouped.items(), key=lambda row: (-row[1], str(row[0]))):
        print(f"  {name}: {old_id} -> {new_id} ({count})")
    print(f"experiment url: {result.experiment_url or 'unavailable'}")
    print("GATE FAILED" if failed else "GATE PASSED")
    return not failed


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Gate itinerary-golden-v1 against a prompt label.")
    parser.add_argument("--label", default="candidate", help="Prompt label to run")
    parser.add_argument("--limit", type=int, default=30, help="Max dataset items")
    args = parser.parse_args()

    client = Langfuse(sample_rate=1.0)
    prompt = client.get_prompt(PROMPT, label=args.label, cache_ttl_seconds=0)
    os.environ["PROMPT_LABEL"] = args.label
    dataset = client.get_dataset(DATASET)
    dataset.items = list(dataset.items)[: args.limit]
    catalog = load_catalog()

    def task(*, item, **kwargs):
        return generate_itinerary(_persona(item), _load_inventory())

    result = dataset.run_experiment(
        name=f"{args.label}-v{prompt.version}",
        task=task,
        evaluators=[_item_evaluator(catalog)],
        run_evaluators=[_pass_rates],
    )
    client.flush()
    passed = _print_report(prompt, result)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
