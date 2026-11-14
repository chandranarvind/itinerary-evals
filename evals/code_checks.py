"""Three independent code checks for itinerary traces. No LLM calls.

Reads root observations the same way evals/seed_rules.py does. Scores are
written with langfuse.create_score only when --write is set, and only under
the three check names.
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langfuse import get_client

from evals.seed_rules import (
    _city,
    _fold_name,
    _has_term,
    _inr,
    _item_type,
    _items,
    _named,
    _names_match,
    _number,
    _parse_json,
    fetch_roots,
    load_catalog,
)

CHECK_NAMES = ("chk_parseable", "chk_inventory_valid", "chk_within_budget")
# Longer phrases first so "check out from" is removed before "check out".
_HOTEL_PREFIXES = (
    "check in at",
    "check out from",
    "checkout from",
    "check out",
    "checkout",
    "check in",
)
_HOTEL_SUFFIXES = (
    "check out from",
    "check in at",
    "check out",
    "checkout",
    "check in",
)
# Longer phrases first so "check out" is removed before a shorter overlap.
_LOGISTICS_PHRASES = (
    "check in",
    "check out",
    "checkin",
    "checkout",
    "arrival",
    "departure",
    "transfer",
)
_LOGISTICS_FILLER = {
    "and",
    "at",
    "from",
    "to",
    "the",
    "a",
    "an",
    "of",
    "for",
    "in",
    "on",
    "or",
    "then",
    "via",
    "with",
    "hotel",
    "hotels",
    "airport",
    "station",
    "room",
    "rooms",
    "lobby",
    "property",
    "accommodation",
    "stay",
}


@dataclass(frozen=True)
class Check:
    """One check result. comment is the first violation, or "ok"."""

    passed: bool
    comment: str


def _itinerary(output):
    """The itinerary object, or None when output is not itinerary JSON."""
    parsed = output if isinstance(output, dict) else _parse_json(output)
    if not isinstance(parsed, dict) or parsed.get("error") == "unparseable":
        return None
    nested = parsed.get("itinerary")
    if isinstance(nested, dict) and "days" in nested:
        return nested
    if "days" in parsed:
        return parsed
    return None


def _strip_hotel_affixes(folded):
    """Drop check-in / check-out wording from an already folded hotel name."""
    changed = True
    while changed and folded:
        changed = False
        for prefix in _HOTEL_PREFIXES:
            if folded == prefix or folded.startswith(prefix + " "):
                folded = folded[len(prefix) :].strip()
                changed = True
                break
        for suffix in _HOTEL_SUFFIXES:
            if folded == suffix or folded.endswith(" " + suffix):
                folded = folded[: -len(suffix)].strip()
                changed = True
                break
    return folded


def _hotel_names_match(item_name, catalogue_name):
    stripped = _strip_hotel_affixes(_fold_name(item_name))
    return _names_match(stripped, catalogue_name)


def _has_logistics_word(folded):
    return any(_has_term(folded, phrase) for phrase in _LOGISTICS_PHRASES)


def _valid_city_hotel(record, city):
    """True when this inventory row is a hotel in the trace's city."""
    if not record or record.get("kind") not in (None, "hotel"):
        return False
    record_city = record.get("city")
    if city in (None, "", "?") or record_city in (None, ""):
        return True
    return str(record_city) == str(city)


def _mentions_other_place(folded, inventory, city, hotel_id, hotel_name):
    """True when the name contains a different catalogue place in this city."""
    own = _fold_name(hotel_name)
    for other_id, other in inventory.items():
        if other_id == hotel_id:
            continue
        other_city = other.get("city")
        if city not in (None, "", "?") and other_city not in (None, "", city):
            continue
        other_name = _fold_name(other.get("name"))
        if not other_name or other_name == own:
            continue
        if folded == other_name or f" {other_name} " in f" {folded} ":
            return True
    return False


def _is_generic_logistics(name, hotel_name, inventory, city, hotel_id):
    """A check-in, checkout, arrival, departure, or transfer that names no other place."""
    folded = _fold_name(name)
    if not _has_logistics_word(folded):
        return False
    if _mentions_other_place(folded, inventory, city, hotel_id, hotel_name):
        return False
    text = f" {folded} "
    for phrase in _LOGISTICS_PHRASES:
        text = text.replace(f" {phrase} ", " ")
    own = _fold_name(hotel_name)
    if own:
        text = text.replace(f" {own} ", " ")
    leftover = [token for token in text.split() if token not in _LOGISTICS_FILLER]
    return not leftover


def chk_parseable(output):
    """Pass when output is itinerary JSON with a days list whose entries have items."""
    itinerary = _itinerary(output)
    if itinerary is None:
        return Check(False, "unparseable")
    days = itinerary.get("days")
    if not isinstance(days, list) or not days:
        return Check(False, "unparseable")
    for day in days:
        if not isinstance(day, dict) or not isinstance(day.get("items"), list):
            return Check(False, "unparseable")
    return Check(True, "ok")


def chk_inventory_valid(output, inventory, city):
    """Fail only for a hotel with a null id, an unknown id, or a real id naming another place.

    Attractions and other activities are ignored. Hotel names match after case, accent,
    and punctuation folding, and after check-in / check-out prefixes and suffixes.
    A valid hotel id for this city also passes when the name is only a logistics step
    such as check-out or departure and does not name another place.
    """
    if not chk_parseable(output).passed:
        return Check(False, "unparseable")
    itinerary = _itinerary(output)
    for _, item in _items(itinerary):
        if _item_type(item) != "hotel":
            continue
        inventory_id = item.get("inventory_id")
        name = item.get("name")
        if inventory_id is None or inventory_id == "":
            return Check(False, f"{_named(item)} has no inventory_id")
        record = inventory.get(inventory_id)
        if record is None:
            return Check(False, f"unknown inventory id {inventory_id} ({name})")
        if _valid_city_hotel(record, city) and _is_generic_logistics(
            name, record.get("name"), inventory, city, inventory_id
        ):
            continue
        if not _hotel_names_match(name, record.get("name")):
            return Check(False, f"{inventory_id} is {record.get('name')}, not {name!r}")
    return Check(True, "ok")


def chk_within_budget(output, constraints):
    """Fail when total_cost_inr is above budget_inr."""
    if not chk_parseable(output).passed:
        return Check(False, "unparseable")
    itinerary = _itinerary(output)
    constraints = constraints if isinstance(constraints, dict) else {}
    total = _number(itinerary.get("total_cost_inr"))
    budget = _number(constraints.get("budget_inr"))
    if total is None or budget is None or total <= budget:
        return Check(True, "ok")
    return Check(False, f"total {_inr(total)} over {_inr(budget)} budget")


def _trace_output(record):
    output = _parse_json(record.get("output"))
    if isinstance(record.get("output"), str) and output is None:
        return {"error": "unparseable"}
    return output


def _trace_constraints(record):
    payload = _parse_json(record.get("input"))
    if isinstance(payload, dict) and isinstance(payload.get("constraints"), dict):
        return payload["constraints"]
    return {}


def score_trace(record, inventory):
    """Run the checks. An unparseable output scores chk_parseable only."""
    output = _trace_output(record)
    parsed = chk_parseable(output)
    checks = {"chk_parseable": parsed}
    if parsed.passed:
        checks["chk_inventory_valid"] = chk_inventory_valid(
            output, inventory, _city(record.get("metadata"))
        )
        checks["chk_within_budget"] = chk_within_budget(output, _trace_constraints(record))
    else:
        checks["chk_inventory_valid"] = None
        checks["chk_within_budget"] = None
    return {
        "trace": record.get("traceId") or "",
        "observation_id": record.get("id"),
        "checks": checks,
    }


def _print_report(scored):
    parseable = [row for row in scored if row["checks"]["chk_parseable"].passed]
    skipped = [row for row in scored if not row["checks"]["chk_parseable"].passed]
    for name in CHECK_NAMES:
        group = scored if name == "chk_parseable" else parseable
        failed = [row for row in group if not row["checks"][name].passed]
        passed = len(group) - len(failed)
        denom = len(group)
        rate = 0 if denom == 0 else passed / denom
        print(f"{name}: {passed}/{denom} passed ({rate:.0%})")
        for row in failed:
            print(f"  {row['trace']}  {row['checks'][name].comment}")
        if name != "chk_parseable":
            for row in skipped:
                print(f"  {row['trace']}  n/a")


def _write_scores(scored):
    """Write check scores that were run. Unparseable traces get chk_parseable only."""
    client = get_client()
    written = 0
    for row in scored:
        for name in CHECK_NAMES:
            result = row["checks"][name]
            if result is None:
                continue
            client.create_score(
                name=name,
                value=1 if result.passed else 0,
                trace_id=row["trace"],
                observation_id=row["observation_id"],
                score_id=f"code-check-{name}-{row['trace']}",
                data_type="BOOLEAN",
                comment=result.comment,
            )
            written += 1
    client.flush()
    return written


def score_session(session_id, limit=None, write=False):
    inventory = load_catalog()
    records = fetch_roots(session_id, limit)
    scored = [score_trace(record, inventory) for record in records]
    _print_report(scored)
    if write:
        written = _write_scores(scored)
        print(f"wrote {written} scores")
    else:
        print("dry run")
    return scored


def main():
    parser = argparse.ArgumentParser(description="Code checks for one itinerary session.")
    parser.add_argument("--session", required=True, help="Langfuse session id (run_id)")
    parser.add_argument("--limit", type=int, default=None, help="Max root observations")
    parser.add_argument("--write", action="store_true", help="Write the three check scores")
    args = parser.parse_args()
    score_session(args.session, limit=args.limit, write=args.write)


if __name__ == "__main__":
    main()
