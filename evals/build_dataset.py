"""Create the itinerary-golden-v1 dataset from data/personas.json.

One item per persona. The item id is the persona id, so a second run does not
add a duplicate. The dataset itself is left as-is when it already exists.
"""

import json
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")

from langfuse import get_client
from langfuse.api.commons.errors.not_found_error import NotFoundError

DATASET_NAME = "itinerary-golden-v1"
ROOT = Path(__file__).resolve().parents[1]
PERSONAS_PATH = ROOT / "data" / "personas.json"


def _metadata(persona):
    return {
        "persona_id": str(persona["id"]),
        "city": str(persona["city"]),
        "persona_template": str(persona["persona_template"]),
        "tricky": "true" if persona["tricky"] else "false",
    }


def _existing_item_ids(client):
    """Return item ids when the dataset exists, or None when it does not."""
    try:
        dataset = client.get_dataset(DATASET_NAME)
    except NotFoundError:
        return None
    return {item.id for item in dataset.items}


def main():
    personas = json.loads(PERSONAS_PATH.read_text())
    client = get_client()
    existing = _existing_item_ids(client)
    if existing is None:
        client.create_dataset(name=DATASET_NAME)
        existing = set()
        print(f"created dataset {DATASET_NAME}")
    else:
        print(f"dataset {DATASET_NAME} already exists")

    created = 0
    already = 0
    for persona in personas:
        persona_id = str(persona["id"])
        if persona_id in existing:
            already += 1
            continue
        client.create_dataset_item(
            dataset_name=DATASET_NAME,
            id=persona_id,
            input={
                "request": persona["request"],
                "constraints": persona["constraints"],
            },
            metadata=_metadata(persona),
        )
        created += 1
    client.flush()
    print(f"created {created}")
    print(f"already existed {already}")


if __name__ == "__main__":
    main()
