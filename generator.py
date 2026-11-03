"""Itinerary generator. Traced with Langfuse SDK v5. No validation or retries."""

import json
import os
import random
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from langfuse import get_client, observe
from langfuse.openai import OpenAI

SHORTLIST_SIZE = 8

_SCHEMA = """{
  "days": [
    {
      "date": "YYYY-MM-DD",
      "items": [
        {
          "type": "hotel | attraction | meal | transport | other",
          "inventory_id": "catalogue id or null",
          "name": "string",
          "start_time": "HH:MM",
          "end_time": "HH:MM",
          "est_cost_inr": 0
        }
      ]
    }
  ],
  "total_cost_inr": 0,
  "summary": "string"
}"""


def _shortlist(city_inventory):
    pool = [{"type": "hotel", **hotel} for hotel in city_inventory["hotels"]]
    pool += [
        {"type": "attraction", **attraction}
        for attraction in city_inventory["attractions"]
    ]
    return random.sample(pool, SHORTLIST_SIZE)


@observe(name="itinerary-request", capture_input=False)
def generate_itinerary(persona, inventory):
    """Plan one trip. Root observation input is the request and constraints only."""
    get_client().update_current_span(
        input={
            "request": persona["request"],
            "constraints": persona["constraints"],
        }
    )

    city = persona["city"]
    excerpt = _shortlist(inventory[city])
    model = os.environ.get("MODEL", "gpt-4.1-mini")

    completion = OpenAI().chat.completions.create(
        model=model,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a travel planner. Return one JSON object, nothing else, "
                    f"with this shape:\n{_SCHEMA}\n"
                    "Cover every date from start_date through end_date inclusive. "
                    "Include a place to sleep and enough daytime plans to match the pace. "
                    "Costs are in INR. When you use a place from the catalogue excerpt, "
                    "copy its id into inventory_id. The excerpt is only a partial "
                    "catalogue, not the full city."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"City: {city}\n\n"
                    f"Request:\n{persona['request']}\n\n"
                    "Constraints:\n"
                    f"{json.dumps(persona['constraints'], ensure_ascii=False)}\n\n"
                    f"Partial catalogue excerpt ({SHORTLIST_SIZE} places):\n"
                    f"{json.dumps(excerpt, ensure_ascii=False)}"
                ),
            },
        ],
    )
    return json.loads(completion.choices[0].message.content)
