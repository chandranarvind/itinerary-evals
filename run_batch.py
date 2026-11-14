"""Run the itinerary generator over personas and flush traces at the end."""

import argparse
import json
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from langfuse import get_client, propagate_attributes

from generator import generate_itinerary

ROOT = Path(__file__).resolve().parent


def _metadata(persona):
    constraints = persona["constraints"]
    return {
        "city": str(persona["city"]),
        "pace": str(constraints["pace"]),
        "tricky": "true" if persona["tricky"] else "false",
    }


def _personas_path(value):
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    return path


def main():
    parser = argparse.ArgumentParser(description="Generate itineraries for personas.")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N personas")
    parser.add_argument(
        "--personas",
        default="data/personas.json",
        help="Path to a personas JSON file",
    )
    args = parser.parse_args()

    inventory = json.loads((ROOT / "data" / "inventory.json").read_text())
    personas_path = _personas_path(args.personas)
    personas = json.loads(personas_path.read_text())
    if args.limit is not None:
        personas = personas[: args.limit]
    validation = personas_path.name == "personas_validation.json"
    # Link validation traces to the managed prompt. The generator text is unchanged.
    langfuse_prompt = None
    if validation:
        langfuse_prompt = get_client().get_prompt("itinerary-generator", label="production")

    run_id = f"run-{uuid.uuid4()}"
    total = len(personas)
    print(f"run_id={run_id} personas={total}", flush=True)

    failures = 0
    try:
        for index, persona in enumerate(personas, start=1):
            print(
                f"[{index}/{total}] {persona['id']} "
                f"city={persona['city']} template={persona['persona_template']} "
                f"tricky={str(persona['tricky']).lower()}",
                flush=True,
            )
            try:
                tags = [
                    persona["city"],
                    persona["persona_template"],
                    "synthetic",
                    "v1-prompt",
                ]
                if validation:
                    tags.append("validation-set")
                with propagate_attributes(
                    user_id=persona["id"],
                    session_id=run_id,
                    tags=tags,
                    metadata=_metadata(persona),
                    prompt=langfuse_prompt,
                ):
                    itinerary = generate_itinerary(
                        persona,
                        inventory,
                        langfuse_prompt=langfuse_prompt,
                    )
                days = itinerary.get("days", []) if isinstance(itinerary, dict) else []
                cost = itinerary.get("total_cost_inr") if isinstance(itinerary, dict) else None
                print(f"  ok days={len(days)} total_cost_inr={cost}", flush=True)
            except Exception as exc:
                failures += 1
                print(f"  error {type(exc).__name__}: {exc}", flush=True)
    finally:
        get_client().flush()
        print(f"flushed failures={failures}", flush=True)


if __name__ == "__main__":
    main()
