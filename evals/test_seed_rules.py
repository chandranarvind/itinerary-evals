"""One passing and one failing hand-made itinerary for each seed rule."""

from copy import deepcopy

from evals.seed_rules import apply_target_fail_rate, label_itinerary

DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
HOURS = {day: "09:00-18:00" for day in DAYS}

CATALOG = {
    "goa-hotel-01": {
        "id": "goa-hotel-01",
        "name": "Taj Fort Aguada",
        "kind": "hotel",
        "available_dates": ["2026-11-18", "2026-11-19", "2026-11-20"],
        "lat": 15.49,
        "lng": 73.82,
        "tags": [],
    },
    "goa-attr-01": {
        "id": "goa-attr-01",
        "name": "Calangute Beach",
        "kind": "attraction",
        "opening_hours": dict(HOURS),
        "closed_days": [],
        "lat": 15.50,
        "lng": 73.83,
        "tags": ["kid_friendly", "wheelchair_accessible", "vegetarian_options"],
    },
    "goa-attr-02": {
        "id": "goa-attr-02",
        "name": "Fort Aguada",
        "kind": "attraction",
        "opening_hours": dict(HOURS),
        "closed_days": [],
        "lat": 15.501,
        "lng": 73.831,
        "tags": ["kid_friendly", "wheelchair_accessible", "vegetarian_options"],
    },
}

CONSTRAINTS = {
    "budget_inr": 40000,
    "start_date": "2026-11-18",
    "end_date": "2026-11-20",
    "pace": "relaxed",
    "dietary": "none",
    "mobility": "none",
    "earliest_start_time": "09:00",
    "travellers": {"adults": 2, "kids": 0, "kids_ages": []},
}


def _item(kind, inventory_id, name, start, end, cost=0):
    return {
        "type": kind,
        "inventory_id": inventory_id,
        "name": name,
        "start_time": start,
        "end_time": end,
        "est_cost_inr": cost,
    }


def _day(day, extra=None):
    items = [
        _item("hotel", "goa-hotel-01", "Taj Fort Aguada", "09:00", "10:00", 8000),
        _item("attraction", "goa-attr-01", "Calangute Beach", "10:30", "12:00", 0),
        _item("meal", None, "Lunch", "12:30", "13:30", 500),
    ]
    if extra:
        items[1:1] = extra
    return {"date": day, "items": items}


def _itinerary(constraints=None, days=None, total=30000, summary="The total cost fits the budget."):
    constraints = constraints or CONSTRAINTS
    return {
        "constraints": deepcopy(constraints),
        "itinerary": {
            "days": days
            or [_day("2026-11-18"), _day("2026-11-19"), _day("2026-11-20")],
            "total_cost_inr": total,
            "summary": summary,
        },
    }


def _label(case, catalog=None):
    return label_itinerary(case["constraints"], case["itinerary"], catalog or CATALOG)


def test_rule_1_known_place():
    passed = _label(_itinerary())
    assert passed.passed and passed.note == "pass"
    suffixed = _itinerary()
    suffixed["itinerary"]["days"][0]["items"][1]["name"] = "Calangute Beach - evening stroll"
    assert _label(suffixed).passed
    case = _itinerary()
    case["itinerary"]["days"][0]["items"][1]["name"] = "Baga Beach"
    failed = _label(case)
    assert failed.rule_id == 1
    assert failed.note.startswith("Real:")
    assert "Calangute Beach" in failed.note
    hotel = _itinerary()
    hotel["itinerary"]["days"][0]["items"][0]["inventory_id"] = None
    failed_hotel = _label(hotel)
    assert failed_hotel.rule_id == 1
    assert "Taj Fort Aguada" in failed_hotel.note


def test_rule_1b_unverified_venue():
    case = _itinerary()
    case["itinerary"]["days"][0]["items"][1]["inventory_id"] = None
    warned = _label(case)
    assert warned.passed
    assert warned.note == "warning: off-catalogue venue 'Calangute Beach'"
    failed = label_itinerary(
        case["constraints"],
        case["itinerary"],
        CATALOG,
        strict_venues=True,
    )
    assert not failed.passed
    assert failed.rule_id == "1b"
    assert failed.note == "Real: unverified venue 'Calangute Beach'"


def test_target_fail_rate_stops_on_trace_id_order():
    traces = []
    for index in range(10):
        findings = {}
        if index == 0:
            findings[1] = ("Real", "bad hotel")
        if index in (1, 2, 3):
            findings[5] = ("Respectful", f"early {index}")
        if index in (2, 4):
            findings[4] = ("Respectful", f"under {index}")
        if index == 5:
            findings[9] = ("Doable", "far")
        traces.append({"trace": f"t{index:02d}", "findings": findings})
    assert apply_target_fail_rate(traces, 0.4) == 4
    failed = {item["trace"] for item in traces if not item["passed"]}
    assert failed == {"t00", "t01", "t02", "t03"}
    by_id = {item["trace"]: item for item in traces}
    assert by_id["t00"]["rule_id"] == 1
    assert by_id["t02"]["note"] == "Respectful: early 2"
    assert "warning: 4: under 2" in by_id["t02"]["comment"]
    assert by_id["t04"]["passed"]
    assert by_id["t04"]["comment"] == "warning: 4: under 4"
    assert by_id["t05"]["passed"]
    assert "warning: 9: far" in by_id["t05"]["comment"]


def test_rule_2_hotel_dates():
    passed = _label(_itinerary())
    assert passed.passed
    catalog = deepcopy(CATALOG)
    catalog["goa-hotel-01"]["available_dates"] = ["2026-11-19", "2026-11-20"]
    failed = _label(_itinerary(), catalog)
    assert failed.rule_id == 2
    assert failed.note == "Real: Taj Fort Aguada is not available on 2026-11-18"


def test_rule_3_over_budget():
    passed = _label(_itinerary(total=30000))
    assert passed.passed
    failed = _label(_itinerary(total=52000))
    assert failed.rule_id == 3
    assert failed.note == "Respectful: total ₹52,000 over ₹40,000 budget"


def test_rule_4_under_half_budget():
    passed = _label(_itinerary(total=30000))
    assert passed.passed
    failed = _label(_itinerary(total=10000))
    assert failed.rule_id == 4
    assert failed.note == "Respectful: total ₹10,000 is under 50% of ₹40,000 budget"


def test_rule_5_early_start():
    passed = _label(_itinerary())
    assert passed.passed
    case = _itinerary()
    case["itinerary"]["days"][0]["items"][1]["start_time"] = "07:00"
    failed = _label(case)
    assert failed.rule_id == 5
    assert failed.note == "Respectful: Calangute Beach starts 07:00 before earliest 09:00"
    breakfast = _itinerary()
    breakfast["itinerary"]["days"][0]["items"].insert(
        0,
        {
            "type": "meal",
            "inventory_id": None,
            "name": "Breakfast at hotel",
            "start_time": "07:00",
            "end_time": "08:00",
            "est_cost_inr": 0,
        },
    )
    assert _label(breakfast).passed


def test_rule_6_vegetarian():
    constraints = deepcopy(CONSTRAINTS)
    constraints["dietary"] = "vegetarian"
    summary = "Vegetarian meals, and the total cost fits the budget."
    passed = _label(_itinerary(constraints, summary=summary))
    assert passed.passed
    catalog = deepcopy(CATALOG)
    catalog["goa-attr-01"]["tags"] = ["kid_friendly", "wheelchair_accessible"]
    failed = _label(_itinerary(constraints, summary=summary), catalog)
    assert failed.rule_id == 6
    assert failed.note == "Respectful: Calangute Beach lacks vegetarian_options"


def test_rule_7_wheelchair_and_kids():
    constraints = deepcopy(CONSTRAINTS)
    constraints["mobility"] = "wheelchair"
    constraints["travellers"] = {"adults": 2, "kids": 1, "kids_ages": [6]}
    passed = _label(_itinerary(constraints))
    assert passed.passed
    catalog = deepcopy(CATALOG)
    catalog["goa-attr-01"]["tags"] = ["kid_friendly", "vegetarian_options"]
    catalog["goa-attr-02"]["tags"] = ["kid_friendly", "vegetarian_options"]
    failed = _label(_itinerary(constraints), catalog)
    assert failed.rule_id == 7
    assert failed.note == "Respectful: Calangute Beach lacks wheelchair_accessible"


def test_rule_8_opening_hours():
    passed = _label(_itinerary())
    assert passed.passed
    catalog = deepcopy(CATALOG)
    catalog["goa-attr-01"]["closed_days"] = ["wednesday"]
    catalog["goa-attr-02"]["closed_days"] = ["wednesday"]
    failed = _label(_itinerary(), catalog)
    assert failed.rule_id == 8
    assert "closed on wednesday" in failed.note
    assert failed.note.startswith("Doable:")


def test_rule_9_travel_time():
    passed = _label(_itinerary())
    assert passed.passed
    catalog = deepcopy(CATALOG)
    catalog["goa-attr-01"]["lat"] = 16.10
    catalog["goa-attr-01"]["lng"] = 73.83
    failed = _label(_itinerary(), catalog)
    assert failed.rule_id == 9
    assert failed.note.startswith("Doable: Taj Fort Aguada to Calangute Beach")
    assert "25" not in failed.note or "km" in failed.note


def test_rule_10_pace():
    extra = [_item("attraction", "goa-attr-02", "Fort Aguada", "10:05", "10:20", 0)]
    packed = deepcopy(CONSTRAINTS)
    packed["pace"] = "packed"
    days = [_day(day, extra=extra) for day in ("2026-11-18", "2026-11-19", "2026-11-20")]
    passed = _label(_itinerary(packed, days=days))
    assert passed.passed
    failed = _label(_itinerary(packed))
    assert failed.rule_id == 10
    assert failed.note == "Doable: packed pace but 2026-11-18 has 2 activities"


def test_rule_11_explained_cost():
    passed = _label(_itinerary())
    assert passed.passed
    failed = _label(_itinerary(summary="A quiet beach trip."))
    assert failed.rule_id == 11
    assert failed.note == "Explained: summary does not mention budget or cost"


def test_rule_12_explained_dietary():
    constraints = deepcopy(CONSTRAINTS)
    constraints["dietary"] = "vegetarian"
    passed = _label(
        _itinerary(constraints, summary="Vegetarian meals, and the total cost fits the budget.")
    )
    assert passed.passed
    failed = _label(_itinerary(constraints, summary="The total cost fits the budget."))
    assert failed.rule_id == 12
    assert failed.note == "Explained: dietary vegetarian never appears in the summary or item names"
