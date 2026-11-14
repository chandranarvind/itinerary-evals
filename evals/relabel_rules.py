"""Re-apply the judge's budget and diet rules to human labels.

Reads evals/labels.csv and the validation-set itineraries. Does not read judge scores.
"""

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.export_labels import FOOD_TYPES, _parse_json, fetch_validation_roots

LABELS_PATH = Path(__file__).resolve().parent / "labels.csv"

_AMOUNT = re.compile(
    r"₹\s*\d[\d,]*|\bINR\s*\d[\d,]*|\bRs\.?\s*\d[\d,]*|\d[\d,]*\s*(?:INR|Rs\.?)\b",
    re.IGNORECASE,
)
_BUDGET_RELATION = re.compile(r"\b(?:budget|within|under|limit)\b|of your", re.IGNORECASE)
_CHEAP_NOTE = re.compile(
    r"below budget|too cheap|\bcheap\b|under budget",
    re.IGNORECASE,
)
_VEG_MEAL = re.compile(
    r"^\s*vegetarian\s+(breakfast|lunch|dinner|meal)\b(.*)$",
    re.IGNORECASE,
)
_GENERIC_PHRASE = re.compile(
    r"options|-friendly|\blocal\b|street food|hotel breakfast|fine dining",
    re.IGNORECASE,
)
_CONNECTORS = {
    "a",
    "an",
    "and",
    "at",
    "before",
    "by",
    "de",
    "des",
    "du",
    "during",
    "for",
    "from",
    "in",
    "la",
    "le",
    "les",
    "near",
    "of",
    "on",
    "the",
    "to",
    "with",
}
_GENERIC_WORDS = {
    "area",
    "beach",
    "beachfront",
    "beachside",
    "bistro",
    "breakfast",
    "brunch",
    "cafe",
    "café",
    "checkout",
    "coastal",
    "coffee",
    "cuisine",
    "departure",
    "dining",
    "dinner",
    "district",
    "early",
    "experience",
    "exploration",
    "farewell",
    "final",
    "fine",
    "food",
    "fort",
    "friendly",
    "garden",
    "gardens",
    "hotel",
    "island",
    "jain",
    "light",
    "local",
    "lodge",
    "lunch",
    "market",
    "meal",
    "museum",
    "neighborhood",
    "neighbourhood",
    "options",
    "restaurant",
    "shack",
    "snack",
    "snacks",
    "specialty",
    "speciality",
    "stalls",
    "street",
    "time",
    "traditional",
    "vegan",
    "vegetarian",
    "view",
    "views",
    "village",
    "welcome",
}


def _content_words(text):
    words = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text or "", flags=re.UNICODE)
    kept = []
    for word in words:
        folded = word.casefold().replace("’", "'")
        if folded in _CONNECTORS or folded in _GENERIC_WORDS:
            continue
        kept.append(word)
    return kept


def _has_proper_name(name):
    """Two or more non-generic words. A single place name does not count."""
    return len(_content_words(name)) >= 2


def _only_place(suffix):
    return len(_content_words(suffix)) < 2


def _is_generic_food(name):
    text = (name or "").strip()
    if not text:
        return True
    match = _VEG_MEAL.match(text)
    if match and _only_place(match.group(2)):
        return True
    if _GENERIC_PHRASE.search(text) and not _has_proper_name(text):
        return True
    return False


def _days(itinerary):
    if not isinstance(itinerary, dict) or itinerary.get("error") == "unparseable":
        return None
    days = itinerary.get("days")
    if not isinstance(days, list) or not days:
        return None
    return days


def _summary(itinerary):
    if not isinstance(itinerary, dict):
        return ""
    return str(itinerary.get("summary") or "").strip()


def rule_budget(summary, budget_inr):
    """True/False, or None when the budget rule cannot be evaluated."""
    if str(budget_inr or "").strip() == "":
        return True
    if not summary:
        return None
    has_amount = _AMOUNT.search(summary) is not None
    relates = _BUDGET_RELATION.search(summary) is not None
    return has_amount and relates


def rule_diet(days, dietary):
    """True/False, or None when the diet rule cannot be evaluated."""
    if str(dietary or "").strip().casefold() in {"", "none"}:
        return True
    if days is None:
        return None
    for day in days:
        items = day.get("items") if isinstance(day, dict) else None
        specific = False
        for item in items or []:
            kind = str(item.get("type") or "").strip().lower()
            if kind not in FOOD_TYPES:
                continue
            if not _is_generic_food(item.get("name")):
                specific = True
                break
        if not specific:
            return False
    return True


def _reason(budget_ok, diet_ok, cheap_note):
    if cheap_note and budget_ok and diet_ok:
        return "too cheap is separate check"
    failed = []
    if budget_ok is False:
        failed.append("budget")
    if diet_ok is False:
        failed.append("diet")
    if failed == ["budget", "diet"]:
        return "both"
    if failed:
        return failed[0]
    return "too cheap is separate check"


def _load_rows():
    with LABELS_PATH.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


def _itineraries_by_trace():
    found = {}
    for record in fetch_validation_roots():
        trace_id = record.get("traceId") or ""
        found[trace_id] = _parse_json(record.get("output"))
    return found


def main():
    fieldnames, rows = _load_rows()
    if "human_label_original" not in fieldnames:
        insert_at = fieldnames.index("human_label") + 1 if "human_label" in fieldnames else len(fieldnames)
        fieldnames.insert(insert_at, "human_label_original")
        for row in rows:
            row["human_label_original"] = row.get("human_label") or ""
    itineraries = _itineraries_by_trace()
    changed = []
    unevaluable = []
    for row in rows:
        trace_id = row["trace_id"]
        itinerary = itineraries.get(trace_id)
        summary = _summary(itinerary)
        days = _days(itinerary)
        budget_ok = rule_budget(summary, row.get("budget_inr"))
        diet_ok = rule_diet(days, row.get("dietary"))
        if budget_ok is None:
            unevaluable.append((trace_id, "budget", "missing summary"))
        if diet_ok is None:
            unevaluable.append((trace_id, "diet", "no day data"))
        old = (row.get("human_label") or "").strip().upper()
        notes = row.get("notes") or ""
        cheap_note = _CHEAP_NOTE.search(notes) is not None
        dietary = str(row.get("dietary") or "").strip().casefold()
        new = old
        reason = None
        if cheap_note:
            if budget_ok is None or diet_ok is None:
                new = old
            elif budget_ok and diet_ok:
                new = "PASS"
                reason = _reason(budget_ok, diet_ok, True)
            else:
                new = "FAIL"
                reason = _reason(budget_ok, diet_ok, True)
        elif dietary not in {"", "none"} and old == "PASS" and diet_ok is False:
            new = "FAIL"
            reason = "diet"
        if new != old and reason:
            row["human_label"] = new
            row["notes"] = f"relabel(rules): {reason}"
            changed.append((trace_id, old, new, reason))
    with LABELS_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"changed {len(changed)}")
    for trace_id, old, new, reason in changed:
        print(f"  {trace_id}  {old} -> {new}  {reason}")
    totals = {"PASS": 0, "FAIL": 0}
    for row in rows:
        label = (row.get("human_label") or "").strip().upper()
        if label in totals:
            totals[label] += 1
    print(f"PASS={totals['PASS']} FAIL={totals['FAIL']}")
    print(f"could not evaluate {len(unevaluable)}")
    for trace_id, rule, why in unevaluable:
        print(f"  {trace_id}  rule {rule}: {why}")


if __name__ == "__main__":
    main()
