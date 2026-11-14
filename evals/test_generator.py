"""Inventory-id repair: fix a bad id when the place name is an exact catalogue match."""

from generator import validate_inventory_ids

INVENTORY = {
    "Goa": {
        "hotels": [{"id": "goa-hotel-08", "name": "Anjuna Cliff Hostel"}],
        "attractions": [{"id": "goa-attr-01", "name": "Calangute Beach"}],
    }
}


def _output(name, inventory_id, kind="hotel"):
    return {
        "days": [
            {
                "date": "2026-11-18",
                "items": [
                    {
                        "type": kind,
                        "inventory_id": inventory_id,
                        "name": name,
                    }
                ],
            }
        ],
        "total_cost_inr": 1800,
        "summary": "ok",
    }


def test_unpadded_hotel_id_is_repaired_when_name_matches():
    output = _output("Anjuna Cliff Hostel", "goa-hotel-8")
    result = validate_inventory_ids(output, INVENTORY, "Goa")
    assert result["days"][0]["items"][0]["inventory_id"] == "goa-hotel-08"
    assert result["_id_repairs"] == [
        {"item": "Anjuna Cliff Hostel", "from": "goa-hotel-8", "to": "goa-hotel-08"}
    ]


def test_unknown_name_is_left_unchanged():
    output = _output("Imaginary Cliff Hostel", "goa-hotel-8")
    result = validate_inventory_ids(output, INVENTORY, "Goa")
    assert result["days"][0]["items"][0]["inventory_id"] == "goa-hotel-8"
    assert "_id_repairs" not in result
