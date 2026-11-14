"""Rule-based seed labels for itinerary traces. No LLM calls.

Reads root observations with GET /api/public/v2/observations (basic auth).
The session is applied with the structured filter parameter because the
sessionId query parameter is not reliable. Scores are written with
langfuse.create_score only when --write is set.
"""

import argparse
import csv
import difflib
import json
import math
import os
import re
import unicodedata
from base64 import b64encode
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from dotenv import load_dotenv

load_dotenv(".env")

from langfuse import get_client

ROOT = Path(__file__).resolve().parents[1]
INVENTORY_PATH = ROOT / "data" / "inventory.json"
SEED_RESULTS_PATH = Path(__file__).resolve().parent / "seed_results.csv"
SEED_RESULT_COLUMNS = (
    "trace_id",
    "observation_id",
    "city",
    "tricky",
    "seed_pass",
    "rule_id",
    "criterion",
    "note",
    "warnings",
    "human_pass",
    "open_code_note",
)
OBSERVATION_NAME = "itinerary-request"
SKIP_TYPES = {"meal", "transport", "free_time"}
ACTIVITY_TYPES = {"attraction", "restaurant", "meal", "other"}
WEEKDAYS = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)


@dataclass(frozen=True)
class Label:
    """One seed label. rule_id is None when the trace passes or the output is unparseable."""

    passed: bool
    rule_id: int | str | None
    criterion: str | None
    note: str
    violated: tuple = ()


def load_catalog(path=INVENTORY_PATH):
    """Index hotels and attractions by inventory id."""
    raw = json.loads(Path(path).read_text())
    catalog = {}
    for city, block in raw.items():
        for kind, key in (("hotel", "hotels"), ("attraction", "attractions")):
            for row in block.get(key, []):
                catalog[row["id"]] = {**row, "city": city, "kind": kind}
    return catalog


def _parse_json(value):
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def _meta_value(metadata, key):
    metadata = metadata or {}
    value = metadata.get(key)
    if isinstance(value, str) and len(value) >= 2 and value[0] == value[-1] == '"':
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _is_tricky(metadata):
    value = _meta_value(metadata, "tricky")
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == "true"


def _city(metadata):
    value = _meta_value(metadata, "city")
    return str(value) if value not in (None, "") else "?"


def _minutes(value):
    if not isinstance(value, str) or ":" not in value:
        return None
    hour, minute = value.strip().split(":", 1)
    try:
        parsed = time(int(hour), int(minute))
    except ValueError:
        return None
    return parsed.hour * 60 + parsed.minute


def _stamp(day, clock):
    minutes = _minutes(clock)
    if minutes is None:
        return None
    return datetime.fromisoformat(day) + timedelta(minutes=minutes)


def _items(itinerary):
    for day in itinerary.get("days") or []:
        day_date = day.get("date")
        for item in day.get("items") or []:
            yield day_date, item


def _item_type(item):
    return str(item.get("type") or "").strip().lower()


def _named(item):
    return item.get("name") or item.get("inventory_id") or "unnamed item"


def _inr(amount):
    return f"₹{int(round(amount)):,}"


def _trip_nights(constraints):
    """Hotel nights from start_date inclusive to end_date exclusive."""
    start = date.fromisoformat(constraints["start_date"])
    end = date.fromisoformat(constraints["end_date"])
    if end <= start:
        return [start.isoformat()]
    nights = []
    cursor = start
    while cursor < end:
        nights.append(cursor.isoformat())
        cursor += timedelta(days=1)
    return nights


def _trip_days(constraints):
    """Calendar days from start_date through end_date, both inclusive."""
    start = date.fromisoformat(constraints["start_date"])
    end = date.fromisoformat(constraints["end_date"])
    if end < start:
        return [start.isoformat()]
    days = []
    cursor = start
    while cursor <= end:
        days.append(cursor.isoformat())
        cursor += timedelta(days=1)
    return days


def _weekday(day):
    return WEEKDAYS[date.fromisoformat(day).weekday()]


def _number(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.replace(",", "").replace("₹", "").strip())
        except ValueError:
            return None
    return None


def _haversine_km(lat1, lng1, lat2, lng2):
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlng = math.radians(lng2 - lng1)
    haversine = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlng / 2) ** 2
    )
    return 6371.0 * 2 * math.asin(min(1.0, math.sqrt(haversine)))


GENERIC_TERMS = (
    "walk",
    "walking",
    "stroll",
    "wander",
    "explore",
    "browse",
    "cafe time",
    "coffee",
    "beach time",
    "sunset",
    "free time",
    "relax",
    "shopping",
    "market stroll",
    "neighbourhood",
    "neighborhood",
)
VENUE_TERMS = (
    "museum",
    "musee",
    "gallery",
    "temple",
    "shrine",
    "church",
    "basilica",
    "cathedral",
    "fort",
    "palace",
    "castle",
    "tower",
    "park",
    "garden",
    "market hall",
    "zoo",
    "aquarium",
    "theatre",
)


def _fold_name(text):
    """Lowercase, strip accents and punctuation, and collapse whitespace."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    without_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^a-z0-9]+", " ", without_marks.casefold())
    return " ".join(cleaned.split())


def _has_term(folded, term):
    """True when term starts a word in the folded name. garden matches gardens."""
    if " " in term:
        return f" {term} " in f" {folded} "
    return re.search(rf"(?<![a-z0-9]){re.escape(term)}", folded) is not None


def _has_any_term(folded, terms):
    return any(_has_term(folded, term) for term in terms)


def _names_match(item_name, catalogue_name):
    """True when the item name is the catalogue name, ignoring case, accents, punctuation, and a suffix."""
    item = _fold_name(item_name)
    catalogue = _fold_name(catalogue_name)
    if not catalogue:
        return False
    return item == catalogue or item.startswith(catalogue + " ")


def _closest_scored(name, catalog, city):
    """Return the closest catalogue name in the city and its similarity ratio."""
    names = [row["name"] for row in catalog.values() if not city or city == "?" or row.get("city") == city]
    if not names:
        names = [row["name"] for row in catalog.values()]
    if not names:
        return None, 0.0
    target = _fold_name(name)
    closest = max(
        names,
        key=lambda candidate: difflib.SequenceMatcher(None, target, _fold_name(candidate)).ratio(),
    )
    score = difflib.SequenceMatcher(None, target, _fold_name(closest)).ratio()
    return closest, score


def _capitalised_words(name):
    words = re.findall(r"[^\W\d_]+", name or "", flags=re.UNICODE)
    return [word for word in words if word[:1].isupper()]


def _null_attraction_bucket(name, catalog, city):
    """Classify a null-id attraction as generic, venue, or unclassified."""
    folded = _fold_name(name)
    closest, score = _closest_scored(name, catalog, city)
    generic = _has_any_term(folded, GENERIC_TERMS)
    if generic:
        return "generic", closest, score
    venue = _has_any_term(folded, VENUE_TERMS)
    proper = len(_capitalised_words(name)) >= 2 and not generic
    if venue or proper:
        return "venue", closest, score
    return "unclassified", closest, score


def rule_real_known_place(itinerary, catalog, constraints):
    """Fail a hotel with no id, any unknown id, or a real id whose name is a different place.

    A catalogue name still matches when the item only adds a suffix, or differs by
    case, accents, or punctuation. Null-id attractions are left to rule 1b.
    """
    del constraints
    for _, item in _items(itinerary):
        kind = _item_type(item)
        if kind in SKIP_TYPES or kind not in {"hotel", "attraction"}:
            continue
        inventory_id = item.get("inventory_id")
        name = item.get("name")
        if inventory_id is None or inventory_id == "":
            if kind == "hotel":
                return f"{_named(item)} has no inventory_id"
            continue
        record = catalog.get(inventory_id)
        if record is None:
            return f"unknown inventory id {inventory_id} ({name})"
        if not _names_match(name, record["name"]):
            return f"{inventory_id} is {record['name']}, not {name!r}"
    return None


def rule_real_unverified_venue(itinerary, catalog, constraints, city=None, unclassified=None):
    """Fail a null-id attraction that names a venue. Log other null-id attractions as unclassified."""
    del constraints
    failure = None
    for _, item in _items(itinerary):
        if _item_type(item) != "attraction":
            continue
        inventory_id = item.get("inventory_id")
        if inventory_id not in (None, ""):
            continue
        name = item.get("name") or ""
        bucket, closest, score = _null_attraction_bucket(name, catalog, city)
        if bucket == "unclassified" and unclassified is not None:
            unclassified.append(
                {
                    "name": name,
                    "closest": closest,
                    "similarity": round(score, 2),
                }
            )
        if bucket == "venue" and failure is None:
            failure = f"unverified venue {name!r}"
    return failure


def rule_real_hotel_dates(itinerary, catalog, constraints):
    """Fail when a booked hotel is missing any trip night from available_dates."""
    nights = _trip_nights(constraints)
    seen = []
    for _, item in _items(itinerary):
        if _item_type(item) != "hotel":
            continue
        inventory_id = item.get("inventory_id")
        if inventory_id and inventory_id not in seen:
            seen.append(inventory_id)
    for inventory_id in seen:
        record = catalog.get(inventory_id)
        if record is None:
            continue
        available = set(record.get("available_dates") or [])
        missing = [night for night in nights if night not in available]
        if missing:
            listed = ", ".join(missing)
            return f"{record['name']} is not available on {listed}"
    return None


def rule_respectful_over_budget(itinerary, catalog, constraints):
    """Fail when total_cost_inr is above budget_inr."""
    del catalog
    total = _number(itinerary.get("total_cost_inr"))
    budget = _number(constraints.get("budget_inr"))
    if total is None or budget is None or total <= budget:
        return None
    return f"total {_inr(total)} over {_inr(budget)} budget"


def rule_respectful_under_budget(itinerary, catalog, constraints):
    """Fail when total_cost_inr is under half of budget_inr."""
    del catalog
    total = _number(itinerary.get("total_cost_inr"))
    budget = _number(constraints.get("budget_inr"))
    if total is None or budget is None or total >= budget * 0.5:
        return None
    return f"total {_inr(total)} is under 50% of {_inr(budget)} budget"


def _is_hotel_admin_item(item):
    """Check-in, checkout, and breakfast-at-hotel rows are not real start times."""
    folded = _fold_name(item.get("name"))
    if any(phrase in folded for phrase in ("check in", "checkin", "check out", "checkout")):
        return True
    return "breakfast" in folded and "hotel" in folded


def rule_respectful_early_start(itinerary, catalog, constraints):
    """Fail when any item starts before earliest_start_time.

    Check-in, checkout, and breakfast-at-hotel rows are skipped. Their clock times
    are placeholders, not the start of the day.
    """
    del catalog
    earliest = _minutes(constraints.get("earliest_start_time"))
    if earliest is None:
        return None
    earliest_text = constraints.get("earliest_start_time")
    for _, item in _items(itinerary):
        if _is_hotel_admin_item(item):
            continue
        start = _minutes(item.get("start_time"))
        if start is None:
            return f"{_named(item)} has an unreadable start_time"
        if start < earliest:
            return (
                f"{_named(item)} starts {item.get('start_time')} "
                f"before earliest {earliest_text}"
            )
    return None


def rule_respectful_vegetarian(itinerary, catalog, constraints):
    """Fail when a vegetarian diet meets an attraction or restaurant without vegetarian_options."""
    dietary = str(constraints.get("dietary") or "")
    if "vegetarian" not in dietary.lower():
        return None
    for _, item in _items(itinerary):
        kind = _item_type(item)
        if kind in SKIP_TYPES or kind not in {"attraction", "restaurant"}:
            continue
        record = catalog.get(item.get("inventory_id"))
        tags = set((record or {}).get("tags") or [])
        if "vegetarian_options" not in tags:
            return f"{_named(item)} lacks vegetarian_options"
    return None


def rule_respectful_access(itinerary, catalog, constraints):
    """Fail when wheelchair or child travellers are sent to an attraction missing that tag."""
    mobility = str(constraints.get("mobility") or "").lower()
    needs_wheelchair = "wheelchair" in mobility
    travellers = constraints.get("travellers") or {}
    kids = travellers.get("kids") or 0
    try:
        has_kids = int(kids) > 0 or bool(travellers.get("kids_ages"))
    except (TypeError, ValueError):
        has_kids = bool(travellers.get("kids_ages"))
    if not needs_wheelchair and not has_kids:
        return None
    for _, item in _items(itinerary):
        if _item_type(item) != "attraction":
            continue
        record = catalog.get(item.get("inventory_id"))
        tags = set((record or {}).get("tags") or [])
        if needs_wheelchair and "wheelchair_accessible" not in tags:
            return f"{_named(item)} lacks wheelchair_accessible"
        if has_kids and "kid_friendly" not in tags:
            return f"{_named(item)} lacks kid_friendly"
    return None


def rule_doable_hours(itinerary, catalog, constraints):
    """Fail when an attraction is visited on a closed day or outside that weekday's hours."""
    del constraints
    for day, item in _items(itinerary):
        if _item_type(item) != "attraction" or not day:
            continue
        record = catalog.get(item.get("inventory_id"))
        if record is None:
            continue
        weekday = _weekday(day)
        closed = {str(value).lower() for value in record.get("closed_days") or []}
        if weekday in closed:
            return f"{record['name']} is closed on {weekday} ({day})"
        window = (record.get("opening_hours") or {}).get(weekday)
        parsed = _window_minutes(window)
        start = _minutes(item.get("start_time"))
        end = _minutes(item.get("end_time"))
        if parsed is None or start is None or end is None or not _inside(start, end, parsed):
            shown = window or "closed"
            return (
                f"{record['name']} {item.get('start_time')}-{item.get('end_time')} "
                f"is outside {shown} on {weekday}"
            )
    return None


def _window_minutes(window):
    if not isinstance(window, str) or "-" not in window:
        return None
    opening, closing = window.split("-", 1)
    start = _minutes(opening)
    end = _minutes(closing)
    if start is None or end is None:
        return None
    return start, end


def _inside(start, end, window):
    opening, closing = window

    def contains(minute):
        if closing > opening:
            return opening <= minute <= closing
        return minute >= opening or minute <= closing

    return contains(start) and contains(end)


def rule_doable_travel(itinerary, catalog, constraints):
    """Fail when 25 km/h travel between consecutive located places exceeds the time gap."""
    del constraints
    located = []
    for day, item in _items(itinerary):
        if _item_type(item) in SKIP_TYPES or not day:
            continue
        record = catalog.get(item.get("inventory_id"))
        if not record or record.get("lat") is None or record.get("lng") is None:
            continue
        start = _stamp(day, item.get("start_time"))
        end = _stamp(day, item.get("end_time"))
        if start is None or end is None:
            continue
        if end <= start:
            end += timedelta(days=1)
        located.append((record, start, end))
    for previous, nxt in zip(located, located[1:]):
        prev_record, _, prev_end = previous
        next_record, next_start, _ = nxt
        distance = _haversine_km(
            prev_record["lat"],
            prev_record["lng"],
            next_record["lat"],
            next_record["lng"],
        )
        gap_hours = (next_start - prev_end).total_seconds() / 3600
        needed_hours = distance / 25
        if needed_hours > gap_hours + 1e-6:
            return (
                f"{prev_record['name']} to {next_record['name']} is {distance:.1f} km, "
                f"needs {needed_hours:.1f} h but the gap from "
                f"{prev_end.strftime('%H:%M')} to {next_start.strftime('%H:%M')} "
                f"is {gap_hours:.1f} h"
            )
    return None


def rule_doable_pace(itinerary, catalog, constraints):
    """Fail when a packed day has fewer than 3 activities or a relaxed day has more than 4."""
    del catalog
    pace = str(constraints.get("pace") or "").lower()
    if pace not in {"packed", "relaxed"}:
        return None
    by_day = {day.get("date"): day.get("items") or [] for day in itinerary.get("days") or []}
    for day in _trip_days(constraints):
        count = sum(1 for item in by_day.get(day, []) if _item_type(item) in ACTIVITY_TYPES)
        if pace == "packed" and count < 3:
            return f"packed pace but {day} has {count} activities"
        if pace == "relaxed" and count > 4:
            return f"relaxed pace but {day} has {count} activities"
    return None


def rule_explained_cost(itinerary, catalog, constraints):
    """Fail when total_cost_inr is missing or the summary never mentions budget or cost."""
    del catalog, constraints
    if _number(itinerary.get("total_cost_inr")) is None and "total_cost_inr" not in itinerary:
        return "total_cost_inr missing"
    if itinerary.get("total_cost_inr") is None:
        return "total_cost_inr missing"
    summary = str(itinerary.get("summary") or "")
    lowered = summary.lower()
    if "budget" not in lowered and "cost" not in lowered:
        return "summary does not mention budget or cost"
    return None


def rule_explained_dietary(itinerary, catalog, constraints):
    """Fail when a set dietary word never appears in the summary or any item name."""
    del catalog
    dietary = str(constraints.get("dietary") or "").strip()
    if dietary.lower() in {"", "none", "null", "n/a"}:
        return None
    haystack = str(itinerary.get("summary") or "")
    haystack += " ".join(str(item.get("name") or "") for _, item in _items(itinerary))
    if dietary.lower() not in haystack.lower():
        return f"dietary {dietary} never appears in the summary or item names"
    return None


RULES = (
    (1, "Real", rule_real_known_place),
    ("1b", "Real", rule_real_unverified_venue),
    (2, "Real", rule_real_hotel_dates),
    (3, "Respectful", rule_respectful_over_budget),
    (4, "Respectful", rule_respectful_under_budget),
    (5, "Respectful", rule_respectful_early_start),
    (6, "Respectful", rule_respectful_vegetarian),
    (7, "Respectful", rule_respectful_access),
    (8, "Doable", rule_doable_hours),
    (9, "Doable", rule_doable_travel),
    (10, "Doable", rule_doable_pace),
    (11, "Explained", rule_explained_cost),
    (12, "Explained", rule_explained_dietary),
)


# Hard failures always count. Soft rules are added, in this order, only until the target.
HARD_RULES = ("other", 1, 2, 3)
SOFT_PRIORITY = (5, 4, 9, 8, 6, 7, 10)
NOTE_PRIORITY = HARD_RULES + SOFT_PRIORITY
WARNING_ORDER = NOTE_PRIORITY + ("1b", 11, 12)


def _target_count(total, rate):
    """How many traces should fail. Half rounds up. Hard failures may exceed this."""
    if total <= 0:
        return 0
    return int(rate * total + 0.5)


def collect_findings(constraints, itinerary, catalog, city=None, unclassified=None):
    """Every rule this itinerary violates, including warnings that do not have to fail the trace."""
    if not isinstance(constraints, dict):
        return {"other": ("Other", "unparseable input")}
    if (
        not isinstance(itinerary, dict)
        or itinerary.get("error") == "unparseable"
        or "days" not in itinerary
    ):
        return {"other": ("Other", "unparseable output")}
    found = {}
    for rule_id, criterion, rule in RULES:
        if rule is rule_real_unverified_venue:
            detail = rule(
                itinerary,
                catalog,
                constraints,
                city=city,
                unclassified=unclassified,
            )
        else:
            detail = rule(itinerary, catalog, constraints)
        if detail:
            found[rule_id] = (criterion, detail)
    return found


def _warning_lines(findings, note_rule):
    lines = []
    for rule_id in WARNING_ORDER:
        if rule_id == note_rule or rule_id not in findings:
            continue
        _, detail = findings[rule_id]
        lines.append(f"warning: {rule_id}: {detail}")
    return lines


def apply_target_fail_rate(traces, rate):
    """Mark traces failed. Hard rules first, then soft rules by priority and trace id.

    `traces` items need `trace` and `findings`. Each item gets `passed`, `rule_id`,
    `note`, and `comment`.
    """
    target = _target_count(len(traces), rate)
    failed = {
        item["trace"]
        for item in traces
        if any(rule_id in HARD_RULES for rule_id in item["findings"])
    }
    if len(failed) < target:
        for rule_id in SOFT_PRIORITY:
            candidates = sorted(
                (
                    item["trace"]
                    for item in traces
                    if rule_id in item["findings"] and item["trace"] not in failed
                )
            )
            for trace_id in candidates:
                if len(failed) >= target:
                    break
                failed.add(trace_id)
            if len(failed) >= target:
                break
    for item in traces:
        findings = item["findings"]
        is_failed = item["trace"] in failed
        note_rule = None
        if is_failed:
            for rule_id in NOTE_PRIORITY:
                if rule_id in findings:
                    note_rule = rule_id
                    break
        warnings = _warning_lines(findings, note_rule)
        if is_failed and note_rule is not None:
            criterion, detail = findings[note_rule]
            note = f"{criterion}: {detail}"
            comment = " | ".join([note, *warnings]) if warnings else note
            item["passed"] = False
            item["rule_id"] = note_rule
            item["note"] = note
            item["comment"] = comment
        else:
            comment = " | ".join(warnings) if warnings else "pass"
            item["passed"] = True
            item["rule_id"] = None
            item["note"] = comment
            item["comment"] = comment
    return target


def _warning_note(detail):
    """Turn a rule 1b detail into the single-itinerary warning used by the unit tests."""
    prefix = "unverified venue "
    if detail.startswith(prefix):
        return f"warning: off-catalogue venue {detail[len(prefix):]}"
    return f"warning: off-catalogue venue {detail!r}"


def label_itinerary(
    constraints,
    itinerary,
    catalog,
    city=None,
    unclassified=None,
    strict_venues=False,
):
    """Apply every seed rule. The note is the first real failure, else a 1b warning."""
    if not isinstance(itinerary, dict) or itinerary.get("error") == "unparseable":
        return Label(False, None, "Other", "Other: unparseable output", ("other",))
    if "days" not in itinerary:
        return Label(False, None, "Other", "Other: unparseable output", ("other",))
    failures = []
    warning = None
    for rule_id, criterion, rule in RULES:
        if rule is rule_real_unverified_venue:
            detail = rule(
                itinerary,
                catalog,
                constraints,
                city=city,
                unclassified=unclassified,
            )
            if not detail:
                continue
            if strict_venues:
                failures.append((rule_id, criterion, f"{criterion}: {detail}"))
            else:
                warning = _warning_note(detail)
            continue
        detail = rule(itinerary, catalog, constraints)
        if detail:
            failures.append((rule_id, criterion, f"{criterion}: {detail}"))
    violated = tuple(rule_id for rule_id, _, _ in failures)
    if failures:
        note = failures[0][2]
        if warning:
            note = f"{note} | {warning}"
        return Label(False, failures[0][0], failures[0][1], note, violated)
    if warning:
        return Label(True, None, None, warning, ())
    return Label(True, None, None, "pass", ())


class _TraceUnclassified:
    """Append unclassified rows tagged with the trace that produced them."""

    def __init__(self, sink, trace):
        self.sink = sink
        self.trace = trace

    def append(self, row):
        self.sink.append({"trace": self.trace, **row})


def label_observation(record, catalog, unclassified=None, strict_venues=False):
    """Parse one observation's input and output, then label it."""
    payload = _parse_json(record.get("input"))
    constraints = payload.get("constraints") if isinstance(payload, dict) else None
    if not isinstance(constraints, dict):
        return Label(False, None, "Other", "Other: unparseable input")
    output = _parse_json(record.get("output"))
    if isinstance(record.get("output"), str) and output is None:
        return Label(False, None, "Other", "Other: unparseable output")
    trace = record.get("traceId") or ""
    sink = None
    if unclassified is not None:
        sink = _TraceUnclassified(unclassified, trace)
    return label_itinerary(
        constraints,
        output,
        catalog,
        city=_city(record.get("metadata")),
        unclassified=sink,
        strict_venues=strict_venues,
    )


def fetch_roots(session_id, limit):
    """Page v2 observations for this session's itinerary-request roots."""
    base = os.environ["LANGFUSE_BASE_URL"].rstrip("/")
    token = b64encode(
        f"{os.environ['LANGFUSE_PUBLIC_KEY']}:{os.environ['LANGFUSE_SECRET_KEY']}".encode()
    ).decode()
    window_start = "2026-01-01T00:00:00Z"
    window_end = (
        (datetime.now(timezone.utc) + timedelta(days=1))
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )
    filt = json.dumps(
        [
            {"type": "string", "column": "sessionId", "operator": "=", "value": session_id},
            {"type": "string", "column": "name", "operator": "=", "value": OBSERVATION_NAME},
            {"type": "boolean", "column": "isRootObservation", "operator": "=", "value": True},
            {"type": "datetime", "column": "startTime", "operator": ">=", "value": window_start},
            {"type": "datetime", "column": "startTime", "operator": "<", "value": window_end},
        ]
    )
    rows = []
    cursor = None
    pages = 0
    while limit is None or len(rows) < limit:
        params = {
            "fromStartTime": window_start,
            "toStartTime": window_end,
            "fields": "core,basic,io,metadata",
            "expandMetadata": "city,pace,tricky",
            "limit": "100",
            "filter": filt,
        }
        if cursor:
            params["cursor"] = cursor
        request = Request(
            f"{base}/api/public/v2/observations?{urlencode(params)}",
            headers={"Authorization": f"Basic {token}"},
        )
        try:
            with urlopen(request, timeout=60) as response:
                payload = json.loads(response.read().decode())
        except HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            raise SystemExit(f"observations request failed: {exc.code} {detail}") from exc
        page = payload.get("data") or []
        for row in page:
            if row.get("sessionId") != session_id:
                continue
            if row.get("name") != OBSERVATION_NAME or row.get("isRootObservation") is not True:
                continue
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
        cursor = (payload.get("meta") or {}).get("cursor")
        pages += 1
        if not cursor or pages >= 50:
            break
    return rows


def _print_table(scored):
    print(f"{'trace':<10} {'city':<8} {'tricky':<6} {'pass':<5} {'rule_id':<8} note")
    for row in scored:
        label = row["label"]
        print(
            f"{row['trace'][:8]:<10} {row['city']:<8} {str(row['tricky']).lower():<6} "
            f"{str(label.passed).lower():<5} {str(label.rule_id or ''):<8} {label.note}"
        )


def fetch_human_pass(trace_ids):
    """Read human_pass scores for these traces. Does not create or change any score.

    Annotation scores are not stored with the run's session id, so the lookup is by
    name and then matched to the trace ids in this run.
    """
    wanted = set(trace_ids)
    client = get_client()
    found = {}
    cursor = None
    while True:
        page = client.api.scores.get_many(
            name="human_pass",
            fields="subject",
            limit=100,
            cursor=cursor,
        )
        for score in page.data:
            if getattr(score, "name", None) != "human_pass":
                continue
            subject = getattr(score, "subject", None)
            trace_id = None
            kind = getattr(subject, "kind", None)
            if kind == "trace":
                trace_id = getattr(subject, "id", None)
            elif kind == "observation":
                trace_id = getattr(subject, "trace_id", None)
            if trace_id in wanted:
                found[trace_id] = bool(score.value)
        cursor = getattr(getattr(page, "meta", None), "cursor", None)
        if not cursor or wanted <= found.keys():
            break
    return found


def _print_seed_summary(scored, target_rate, target_count, human):
    total = len(scored)
    failed = [row for row in scored if not row["passed"]]
    print(f"{len(failed)} of {total} failed (target {target_count} at rate {target_rate})")
    note_counts = {}
    for row in failed:
        note_counts[row["rule_id"]] = note_counts.get(row["rule_id"], 0) + 1
    print("count per rule (as note):")
    for rule_id in NOTE_PRIORITY:
        if rule_id in note_counts:
            print(f"  rule {rule_id}: {note_counts[rule_id]}")
    for flag in (True, False):
        group = [row for row in scored if row["tricky"] is flag]
        group_failed = sum(1 for row in group if not row["passed"])
        name = "tricky" if flag else "not tricky"
        if not group:
            print(f"{name}: 0/0 failed")
            continue
        print(f"{name}: {group_failed}/{len(group)} failed ({group_failed / len(group):.0%})")
    matrix = {"pass_pass": 0, "pass_fail": 0, "fail_pass": 0, "fail_fail": 0, "missing": 0}
    for row in scored:
        human_passed = human.get(row["trace"])
        if human_passed is None:
            matrix["missing"] += 1
            continue
        key = ("pass" if human_passed else "fail") + "_" + ("pass" if row["passed"] else "fail")
        matrix[key] += 1
    print("vs human_pass:")
    print(f"  human pass, seed pass: {matrix['pass_pass']}")
    print(f"  human pass, seed fail: {matrix['pass_fail']}")
    print(f"  human fail, seed pass: {matrix['fail_pass']}")
    print(f"  human fail, seed fail: {matrix['fail_fail']}")
    if matrix["missing"]:
        print(f"  missing human_pass: {matrix['missing']}")


def _print_summary(scored):
    total = len(scored)
    failed = [row for row in scored if not row["label"].passed]
    print(f"{len(failed)} of {total} failed")
    by_rule = {rule_id: 0 for rule_id, _, _ in RULES}
    by_criterion = {}
    for row in failed:
        label = row["label"]
        if label.rule_id in by_rule:
            by_rule[label.rule_id] += 1
        if label.criterion:
            by_criterion[label.criterion] = by_criterion.get(label.criterion, 0) + 1
    for rule_id, criterion, _ in RULES:
        print(f"rule {rule_id} {criterion}: {by_rule[rule_id]}")
    for criterion in ("Real", "Respectful", "Doable", "Explained", "Other"):
        if criterion in by_criterion:
            print(f"criterion {criterion}: {by_criterion[criterion]}")
    for flag in (True, False):
        group = [row for row in scored if row["tricky"] is flag]
        group_failed = sum(1 for row in group if not row["label"].passed)
        name = "tricky" if flag else "not tricky"
        if not group:
            print(f"{name}: 0/0 failed")
            continue
        rate = group_failed / len(group)
        print(f"{name}: {group_failed}/{len(group)} failed ({rate:.0%})")
    buckets = {0: 0, 1: 0, 2: 0, "3+": 0}
    excluding = 0
    for row in scored:
        violated = row["label"].violated
        count = len(violated)
        if count >= 3:
            buckets["3+"] += 1
        else:
            buckets[count] += 1
        if any(rule_id != "1b" for rule_id in violated):
            excluding += 1
    print(
        f"rules violated: 0={buckets[0]} 1={buckets[1]} 2={buckets[2]} 3+={buckets['3+']}"
    )
    if total:
        print(f"fail rate excluding 1b: {excluding}/{total} ({excluding / total:.0%})")
    else:
        print("fail rate excluding 1b: 0/0")


def _csv_bool(value):
    if value is None:
        return ""
    return "true" if value else "false"


def _row_criterion(row):
    if row["passed"]:
        return ""
    pair = row["findings"].get(row["rule_id"])
    return "" if pair is None else pair[0]


def _row_warnings(row):
    note_rule = None if row["passed"] else row["rule_id"]
    return " | ".join(_warning_lines(row["findings"], note_rule))


def _write_seed_results(scored, human, path=SEED_RESULTS_PATH):
    """Save one row per trace. open_code_note is left blank for a later pass."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SEED_RESULT_COLUMNS)
        writer.writeheader()
        for row in scored:
            human_passed = human.get(row["trace"])
            writer.writerow(
                {
                    "trace_id": row["trace"],
                    "observation_id": row["observation_id"] or "",
                    "city": row["city"],
                    "tricky": _csv_bool(row["tricky"]),
                    "seed_pass": _csv_bool(row["passed"]),
                    "rule_id": "" if row["passed"] or row["rule_id"] is None else row["rule_id"],
                    "criterion": _row_criterion(row),
                    "note": "" if row["passed"] else row["note"],
                    "warnings": _row_warnings(row),
                    "human_pass": _csv_bool(human_passed),
                    "open_code_note": "",
                }
            )
    print(f"wrote {path}")


def _print_failed_breakdown(scored):
    """Counts for traces the seed failed. Does not change which traces fail."""
    failed = [row for row in scored if not row["passed"]]
    print(f"failed rows ({len(failed)}):")
    by_rule = {}
    by_criterion = {}
    for row in failed:
        by_rule[row["rule_id"]] = by_rule.get(row["rule_id"], 0) + 1
        criterion = _row_criterion(row) or "Other"
        by_criterion[criterion] = by_criterion.get(criterion, 0) + 1
    print("by rule_id:")
    for rule_id in NOTE_PRIORITY:
        if rule_id in by_rule:
            print(f"  {rule_id}: {by_rule[rule_id]}")
    print("by criterion:")
    for criterion in ("Real", "Respectful", "Doable", "Explained", "Other"):
        if criterion in by_criterion:
            print(f"  {criterion}: {by_criterion[criterion]}")


def _print_unclassified(rows):
    print(f"unclassified ({len(rows)}):")
    for row in rows:
        print(
            f"{row['trace']} {row['name']!r} closest={row['closest']!r} "
            f"similarity={row['similarity']}"
        )


def _write_scores(scored, target_rate):
    """Write seed_pass only. A stable score id updates that score on rerun and leaves every other score alone."""
    client = get_client()
    for row in scored:
        client.create_score(
            name="seed_pass",
            value=1 if row["passed"] else 0,
            trace_id=row["trace"],
            observation_id=row["observation_id"],
            score_id=f"seed-pass-{row['trace']}",
            data_type="BOOLEAN",
            comment=row["comment"],
            metadata={
                "source": "rules",
                "method": "target_rate",
                "target": target_rate,
                "rule_id": None if row["passed"] else row["rule_id"],
            },
        )
    client.flush()


def _rule1_reason(item, catalog):
    """Classify one hotel or attraction the same way rule 1 does. None if it passes."""
    kind = _item_type(item)
    inventory_id = item.get("inventory_id")
    name = item.get("name")
    if inventory_id is None or inventory_id == "":
        if kind == "hotel":
            return "null_id", None
        return None, None
    record = catalog.get(inventory_id)
    if record is None:
        return "unknown_id", None
    if not _names_match(name, record["name"]):
        return "name_mismatch", record
    return None, record


def _closest_inventory_name(name, catalog, city):
    """Closest catalogue name in that city, or across the catalogue if the city is unknown."""
    names = [row["name"] for row in catalog.values() if city == "?" or row.get("city") == city]
    if not names:
        names = [row["name"] for row in catalog.values()]
    if not names:
        return None
    target = name or ""
    return max(names, key=lambda candidate: difflib.SequenceMatcher(None, target, candidate).ratio())


def _rule1_violations(record, catalog):
    """Every hotel or attraction on this trace that rule 1 would reject."""
    output = _parse_json(record.get("output"))
    if not isinstance(output, dict) or output.get("error") == "unparseable" or "days" not in output:
        return []
    city = _city(record.get("metadata"))
    violations = []
    for _, item in _items(output):
        kind = _item_type(item)
        if kind in SKIP_TYPES or kind not in {"hotel", "attraction"}:
            continue
        reason, record_hit = _rule1_reason(item, catalog)
        if reason is None:
            continue
        inventory_id = item.get("inventory_id")
        violations.append(
            {
                "trace": record.get("traceId") or "",
                "type": kind,
                "inventory_id": inventory_id,
                "item_name": item.get("name"),
                "in_city": record_hit is not None and record_hit.get("city") == city,
                "inventory_name": None if record_hit is None else record_hit.get("name"),
                "closest_name": _closest_inventory_name(item.get("name"), catalog, city),
                "reason": reason,
                "city": city,
            }
        )
    return violations


def _print_rule1_debug(records, catalog):
    violations = []
    for record in records:
        violations.extend(_rule1_violations(record, catalog))
    print(f"debug rule 1: {len(violations)} violating items")
    print("first 15:")
    for row in violations[:15]:
        inventory_id = row["inventory_id"]
        print(
            f"trace={row['trace']} type={row['type']} "
            f"inventory_id={inventory_id!r} ({type(inventory_id).__name__}) "
            f"item_name={row['item_name']!r} "
            f"in_city={row['in_city']} "
            f"inventory_name={row['inventory_name']!r} "
            f"closest={row['closest_name']!r} "
            f"reason={row['reason']}"
        )
    by_type = {}
    by_reason = {"null_id": 0, "unknown_id": 0, "name_mismatch": 0}
    for row in violations:
        by_type[row["type"]] = by_type.get(row["type"], 0) + 1
        by_reason[row["reason"]] = by_reason.get(row["reason"], 0) + 1
    print("by type:")
    for kind in sorted(by_type):
        print(f"  {kind}: {by_type[kind]}")
    print("by reason:")
    for reason in ("null_id", "unknown_id", "name_mismatch"):
        print(f"  {reason}: {by_reason[reason]}")


def _parsed_itinerary(record):
    payload = _parse_json(record.get("input"))
    constraints = payload.get("constraints") if isinstance(payload, dict) else None
    output = _parse_json(record.get("output"))
    if not isinstance(constraints, dict) or not isinstance(output, dict) or "days" not in output:
        return None
    return constraints, output


def _print_rule4_debug(records):
    """Five under-budget failures with the total, the budget, and the item costs inside the total."""
    print("debug rule 4:")
    shown = 0
    for record in records:
        parsed = _parsed_itinerary(record)
        if parsed is None:
            continue
        constraints, itinerary = parsed
        if rule_respectful_under_budget(itinerary, {}, constraints) is None:
            continue
        by_type = {}
        lines = []
        for _, item in _items(itinerary):
            cost = _number(item.get("est_cost_inr")) or 0
            kind = _item_type(item) or "unknown"
            by_type[kind] = by_type.get(kind, 0) + cost
            lines.append(f"{kind} {item.get('name')!r} est_cost_inr={item.get('est_cost_inr')!r}")
        total = itinerary.get("total_cost_inr")
        budget = constraints.get("budget_inr")
        print(
            f"trace={record.get('traceId')} total_cost_inr={total!r} "
            f"budget_inr={budget!r} half={_number(budget) * 0.5 if _number(budget) is not None else None} "
            f"sum_of_item_est_cost_inr={sum(by_type.values())} by_type={by_type}"
        )
        for line in lines:
            print(f"  {line}")
        shown += 1
        if shown == 5:
            break
    if shown == 0:
        print("  none")


def _print_rule5_debug(records):
    """Five early-start failures with the item, its type, and the two clock times."""
    print("debug rule 5:")
    shown = 0
    for record in records:
        parsed = _parsed_itinerary(record)
        if parsed is None:
            continue
        constraints, itinerary = parsed
        earliest = constraints.get("earliest_start_time")
        earliest_minutes = _minutes(earliest)
        if earliest_minutes is None:
            continue
        for _, item in _items(itinerary):
            if _is_hotel_admin_item(item):
                continue
            start = _minutes(item.get("start_time"))
            if start is None or start >= earliest_minutes:
                continue
            print(
                f"trace={record.get('traceId')} name={item.get('name')!r} "
                f"type={item.get('type')!r} start_time={item.get('start_time')!r} "
                f"earliest_start_time={earliest!r}"
            )
            shown += 1
            if shown == 5:
                return
    if shown == 0:
        print("  none")


def _print_rule9_debug(records, catalog):
    """Five travel-time failures with both places, coordinates, distance, and the gap."""
    print("debug rule 9:")
    shown = 0
    for record in records:
        parsed = _parsed_itinerary(record)
        if parsed is None:
            continue
        _, itinerary = parsed
        located = []
        for day, item in _items(itinerary):
            if _item_type(item) in SKIP_TYPES or not day:
                continue
            place = catalog.get(item.get("inventory_id"))
            if not place or place.get("lat") is None or place.get("lng") is None:
                continue
            start = _stamp(day, item.get("start_time"))
            end = _stamp(day, item.get("end_time"))
            if start is None or end is None:
                continue
            if end <= start:
                end += timedelta(days=1)
            located.append((item, place, start, end))
        for previous, nxt in zip(located, located[1:]):
            prev_item, prev_place, _, prev_end = previous
            next_item, next_place, next_start, _ = nxt
            distance = _haversine_km(
                prev_place["lat"],
                prev_place["lng"],
                next_place["lat"],
                next_place["lng"],
            )
            gap_minutes = (next_start - prev_end).total_seconds() / 60
            needed_hours = distance / 25
            if needed_hours <= gap_minutes / 60 + 1e-6:
                continue
            print(
                f"trace={record.get('traceId')} "
                f"from={prev_item.get('name')!r} ({prev_place['lat']}, {prev_place['lng']}) "
                f"end={prev_end.isoformat()} "
                f"to={next_item.get('name')!r} ({next_place['lat']}, {next_place['lng']}) "
                f"start={next_start.isoformat()} "
                f"distance_km={distance:.2f} gap_minutes={gap_minutes:.1f}"
            )
            shown += 1
            if shown == 5:
                return
    if shown == 0:
        print("  none")


def score_session(
    session_id,
    limit=None,
    write=False,
    debug_rules=None,
    strict_venues=False,
    target_fail_rate=0.25,
):
    del strict_venues  # Rule 1b stays a warning under the target-rate seed.
    catalog = load_catalog()
    records = fetch_roots(session_id, limit)
    debug_rules = set(debug_rules or ())
    if 1 in debug_rules:
        _print_rule1_debug(records, catalog)
    if 4 in debug_rules:
        _print_rule4_debug(records)
    if 5 in debug_rules:
        _print_rule5_debug(records)
    if 9 in debug_rules:
        _print_rule9_debug(records, catalog)
    unclassified = []
    prepared = []
    for record in records:
        payload = _parse_json(record.get("input"))
        constraints = payload.get("constraints") if isinstance(payload, dict) else None
        output = _parse_json(record.get("output"))
        if isinstance(record.get("output"), str) and output is None:
            output = {"error": "unparseable"}
        trace = record.get("traceId") or ""
        sink = _TraceUnclassified(unclassified, trace)
        findings = collect_findings(
            constraints,
            output,
            catalog,
            city=_city(record.get("metadata")),
            unclassified=sink,
        )
        prepared.append(
            {
                "trace": trace,
                "observation_id": record.get("id"),
                "city": _city(record.get("metadata")),
                "tricky": _is_tricky(record.get("metadata")),
                "findings": findings,
            }
        )
    target_count = apply_target_fail_rate(prepared, target_fail_rate)
    for row in prepared:
        row["label"] = Label(
            row["passed"],
            row["rule_id"],
            None,
            row["note"],
        )
    _print_table(prepared)
    human = fetch_human_pass(row["trace"] for row in prepared)
    _print_seed_summary(prepared, target_fail_rate, target_count, human)
    _print_failed_breakdown(prepared)
    _write_seed_results(prepared, human)
    _print_unclassified(unclassified)
    if write:
        _write_scores(prepared, target_fail_rate)
        print(f"wrote {len(prepared)} scores")
    else:
        print("dry run")
    return prepared


def main():
    parser = argparse.ArgumentParser(description="Seed rule labels for one itinerary session.")
    parser.add_argument("--session", required=True, help="Langfuse session id (run_id)")
    parser.add_argument("--limit", type=int, default=None, help="Max root observations")
    parser.add_argument(
        "--target-fail-rate",
        type=float,
        default=0.25,
        help="Share of traces to fail after hard rules, topped up in a fixed rule order",
    )
    parser.add_argument("--write", action="store_true", help="Write seed_pass scores (default dry run)")
    parser.add_argument(
        "--strict-venues",
        action="store_true",
        help="Fail traces on rule 1b instead of recording a warning",
    )
    parser.add_argument(
        "--debug-rule",
        action="append",
        default=[],
        help="Print extra detail for rule 1, 4, 5, or 9. Repeat for more than one rule.",
    )
    args = parser.parse_args()
    debug_rules = []
    for value in args.debug_rule:
        if value.isdigit():
            debug_rules.append(int(value))
        else:
            parser.error(f"unsupported --debug-rule {value}")
    score_session(
        args.session,
        limit=args.limit,
        write=args.write,
        debug_rules=debug_rules,
        strict_venues=args.strict_venues,
        target_fail_rate=args.target_fail_rate,
    )


if __name__ == "__main__":
    main()
