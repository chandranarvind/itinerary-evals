"""One pass and one fail for each code check, plus a checkout name that must pass."""

from evals.code_checks import chk_inventory_valid, chk_parseable, chk_within_budget, score_trace

INVENTORY = {
    "goa-hotel-01": {"id": "goa-hotel-01", "name": "Taj Fort Aguada", "city": "Goa", "kind": "hotel"},
    "goa-attr-01": {"id": "goa-attr-01", "name": "Calangute Beach", "city": "Goa", "kind": "attraction"},
}

CONSTRAINTS = {"budget_inr": 40000}


def _itinerary(hotel_name="Taj Fort Aguada", hotel_id="goa-hotel-01", total=30000, extra=None):
    items = [
        {
            "type": "hotel",
            "inventory_id": hotel_id,
            "name": hotel_name,
            "start_time": "15:00",
            "end_time": "11:00",
        },
        {
            "type": "attraction",
            "inventory_id": None,
            "name": "Some made-up museum",
            "start_time": "10:00",
            "end_time": "12:00",
        },
    ]
    if extra:
        items.append(extra)
    return {"days": [{"date": "2026-11-18", "items": items}], "total_cost_inr": total}


def test_parseable_pass_and_fail():
    assert chk_parseable(_itinerary()).passed
    failed = chk_parseable('{"error": "unparseable"}')
    assert not failed.passed
    assert failed.comment == "unparseable"


def test_inventory_valid_pass_and_fail():
    assert chk_inventory_valid(_itinerary(), INVENTORY, "Goa").passed
    failed = chk_inventory_valid(_itinerary(hotel_id=None), INVENTORY, "Goa")
    assert not failed.passed
    assert "no inventory_id" in failed.comment
    wrong = chk_inventory_valid(_itinerary(hotel_name="Baga Beach Resort"), INVENTORY, "Goa")
    assert not wrong.passed
    assert "Taj Fort Aguada" in wrong.comment


def test_checkout_and_departure_with_valid_hotel_id_passes():
    result = chk_inventory_valid(
        _itinerary(hotel_name="Check-out and departure"),
        INVENTORY,
        "Goa",
    )
    assert result.passed
    assert result.comment == "ok"
    other_place = chk_inventory_valid(
        _itinerary(hotel_name="Check-out from Calangute Beach"),
        INVENTORY,
        "Goa",
    )
    assert not other_place.passed


def test_checkout_from_real_hotel_passes_inventory():
    result = chk_inventory_valid(
        _itinerary(hotel_name="Check-out from Taj Fort Aguada"),
        INVENTORY,
        "Goa",
    )
    assert result.passed
    assert result.comment == "ok"


def test_within_budget_pass_and_fail():
    assert chk_within_budget(_itinerary(total=40000), CONSTRAINTS).passed
    failed = chk_within_budget(_itinerary(total=40001), CONSTRAINTS)
    assert not failed.passed
    assert "over" in failed.comment


def test_unparseable_output_skips_the_other_scores():
    record = {
        "traceId": "t1",
        "id": "o1",
        "output": '{"error": "unparseable"}',
        "input": '{"constraints": {"budget_inr": 40000}}',
        "metadata": {"city": "Goa"},
    }
    scored = score_trace(record, INVENTORY)
    assert scored["checks"]["chk_parseable"].passed is False
    assert scored["checks"]["chk_inventory_valid"] is None
    assert scored["checks"]["chk_within_budget"] is None
