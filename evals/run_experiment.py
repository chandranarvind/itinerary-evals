"""Run itinerary-golden-v1 against one labelled prompt version.

Usage:
    python evals/run_experiment.py --label baseline
    python evals/run_experiment.py --label production --limit 5
"""

import json
import os
import sys
import time
from base64 import b64encode
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from dotenv import load_dotenv

load_dotenv(".env")
os.environ["LANGFUSE_SAMPLE_RATE"] = "1.0"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from generator import generate_itinerary
from langfuse import Evaluation, Langfuse

from evals.code_checks import chk_inventory_valid, chk_parseable, chk_within_budget
from evals.seed_rules import load_catalog

DATASET = "itinerary-golden-v1"
PROMPT = "itinerary-generator"
CHECKS = ("chk_parseable", "chk_inventory_valid", "chk_within_budget")


def _persona(item):
    payload = item["input"] if isinstance(item, dict) else item.input
    metadata = item.get("metadata") if isinstance(item, dict) else item.metadata
    if isinstance(payload, str):
        payload = json.loads(payload)
    metadata = metadata or {}
    payload = payload or {}
    return {
        "id": metadata.get("persona_id") or "unknown",
        "city": metadata.get("city"),
        "persona_template": metadata.get("persona_template") or "",
        "request": payload.get("request"),
        "constraints": payload.get("constraints") or {},
    }


def _score(name, check):
    return Evaluation(
        name=name,
        value=1 if check.passed else 0,
        comment=check.comment,
    )


def _item_evaluator(catalog):
    def evaluate(*, input, output, metadata=None, **kwargs):
        parsed = chk_parseable(output)
        scores = [_score("chk_parseable", parsed)]
        if not parsed.passed:
            return scores
        constraints = input.get("constraints") if isinstance(input, dict) else {}
        city = (metadata or {}).get("city")
        scores.append(_score("chk_inventory_valid", chk_inventory_valid(output, catalog, city)))
        scores.append(_score("chk_within_budget", chk_within_budget(output, constraints)))
        return scores

    return evaluate


def _pass_rates(*, item_results, **kwargs):
    totals = {name: 0 for name in CHECKS}
    passed = {name: 0 for name in CHECKS}
    for item in item_results:
        for evaluation in item.evaluations:
            if evaluation.name not in totals:
                continue
            totals[evaluation.name] += 1
            if evaluation.value in (1, 1.0, True):
                passed[evaluation.name] += 1
    results = []
    for name in CHECKS:
        count = totals[name]
        if count == 0:
            continue
        hits = passed[name]
        results.append(
            Evaluation(
                name=f"{name}_pass_rate",
                value=hits / count,
                comment=f"{hits}/{count}",
            )
        )
    return results


def _window():
    start = "2026-01-01T00:00:00Z"
    end = (
        (datetime.now(timezone.utc) + timedelta(days=1))
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )
    return start, end


def _observation_cost(row):
    for key in ("calculatedTotalCost", "totalCost", "totalPrice"):
        value = row.get(key)
        if isinstance(value, (int, float)):
            return value
    usage = row.get("usage") or row.get("usageDetails") or {}
    if isinstance(usage, dict):
        for key in ("totalCost", "total_cost", "total"):
            value = usage.get(key)
            if isinstance(value, (int, float)):
                return value
    return None


def _total_cost(trace_ids):
    """Sum generation cost for the experiment traces, if the API returns it."""
    if not trace_ids:
        return None
    public = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret = os.environ.get("LANGFUSE_SECRET_KEY")
    base = os.environ.get("LANGFUSE_BASE_URL")
    if not public or not secret or not base:
        return None
    start, end = _window()
    token = b64encode(f"{public}:{secret}".encode()).decode()
    filt = json.dumps(
        [
            {
                "type": "arrayOptions",
                "column": "traceId",
                "operator": "any of",
                "value": list(trace_ids),
            },
            {"type": "datetime", "column": "startTime", "operator": ">=", "value": start},
            {"type": "datetime", "column": "startTime", "operator": "<", "value": end},
        ]
    )
    try:
        for attempt in range(3):
            total = 0.0
            seen = False
            cursor = None
            rows = []
            for _ in range(50):
                params = {
                    "fromStartTime": start,
                    "toStartTime": end,
                    "fields": "core,basic,usage",
                    "limit": "100",
                    "filter": filt,
                }
                if cursor:
                    params["cursor"] = cursor
                request = Request(
                    f"{base.rstrip('/')}/api/public/v2/observations?{urlencode(params)}",
                    headers={"Authorization": f"Basic {token}"},
                )
                with urlopen(request, timeout=60) as response:
                    payload = json.loads(response.read().decode())
                rows.extend(payload.get("data") or [])
                cursor = (payload.get("meta") or {}).get("cursor")
                if not cursor:
                    break
            generations = [row for row in rows if row.get("type") == "GENERATION"]
            chosen = generations or rows
            for row in chosen:
                cost = _observation_cost(row)
                if cost is None:
                    continue
                total += cost
                seen = True
            if seen:
                return total
            if attempt < 2:
                time.sleep(5)
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, KeyError):
        return None
    return None


def _print_summary(result, client):
    by_name = {evaluation.name: evaluation for evaluation in result.run_evaluations}
    for name in CHECKS:
        evaluation = by_name.get(f"{name}_pass_rate")
        if evaluation is None:
            print(f"{name} pass rate: n/a")
            continue
        print(f"{name} pass rate: {evaluation.value:.3f} ({evaluation.comment})")
    client.flush()
    trace_ids = [item.trace_id for item in result.item_results if item.trace_id]
    cost = _total_cost(trace_ids)
    if cost is None:
        print("total cost: unavailable")
    else:
        print(f"total cost: {cost:.6f}")
    print(f"experiment url: {result.experiment_url or 'unavailable'}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run itinerary-golden-v1 on a prompt label.")
    parser.add_argument("--label", required=True, help="Any itinerary-generator prompt label")
    parser.add_argument("--limit", type=int, default=None, help="Max dataset items")
    args = parser.parse_args()

    client = Langfuse(sample_rate=1.0)
    prompt = client.get_prompt(PROMPT, label=args.label, cache_ttl_seconds=0)
    inventory_mode = (prompt.config or {}).get("inventory_mode")
    print(f"prompt version: {prompt.version}")
    print(f"inventory_mode: {inventory_mode}")
    os.environ["PROMPT_LABEL"] = args.label
    dataset = client.get_dataset(DATASET)
    if args.limit is not None:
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
    _print_summary(result, client)


_INVENTORY = None


def _load_inventory():
    global _INVENTORY
    if _INVENTORY is None:
        _INVENTORY = json.loads((ROOT / "data" / "inventory.json").read_text())
    return _INVENTORY


if __name__ == "__main__":
    main()
