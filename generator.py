"""Itinerary generator. Traced with Langfuse SDK v5. No output validation."""

import json
import logging
import os
import random
import time
import unicodedata
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from langfuse import get_client, observe
from langfuse.openai import OpenAI
from openai import APITimeoutError

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 4
RETRY_BACKOFF_SECONDS = (2, 4, 8)
TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504, 529}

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


def _pool(city_inventory):
    pool = [{"type": "hotel", **hotel} for hotel in city_inventory["hotels"]]
    pool += [
        {"type": "attraction", **attraction}
        for attraction in city_inventory["attractions"]
    ]
    return pool


def _shortlist(city_inventory):
    return random.sample(_pool(city_inventory), SHORTLIST_SIZE)


def _catalogue_for_prompt(city_inventory, prompt):
    """Use the prompt config: full city catalogue, or a shortlist of shortlist_size."""
    config = prompt.config or {}
    pool = _pool(city_inventory)
    if config.get("inventory_mode") == "full":
        return pool, f"Full catalogue ({len(pool)} places)"
    size = int(config.get("shortlist_size") or SHORTLIST_SIZE)
    excerpt = random.sample(pool, min(size, len(pool)))
    return excerpt, f"Partial catalogue excerpt ({len(excerpt)} places)"


def _parse_json_object(text):
    """Strip a markdown fence and parse the first JSON object. No repair."""
    raw = text if isinstance(text, str) else ""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        newline = cleaned.find("\n")
        cleaned = cleaned[newline + 1 :] if newline != -1 else ""
        fence = cleaned.rfind("```")
        if fence != -1:
            cleaned = cleaned[:fence]
        cleaned = cleaned.strip()
    start = cleaned.find("{")
    if start == -1:
        return {"error": "unparseable", "raw": text}
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(cleaned)):
        char = cleaned[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(cleaned[start : index + 1])
                except json.JSONDecodeError:
                    return {"error": "unparseable", "raw": text}
    return {"error": "unparseable", "raw": text}


def _fold_exact(text):
    """Case- and accent-insensitive form of a name. Punctuation stays."""
    decomposed = unicodedata.normalize("NFKD", "" if text is None else str(text))
    without_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return without_marks.casefold().strip()


def validate_inventory_ids(output, inventory, city):
    """Repair a hotel or attraction id when the name matches the catalogue exactly.

    A wrong or missing id is replaced only when exactly one catalogue row of the
    same kind in this city has that name. Anything else is left for the checks.
    """
    if not isinstance(output, dict) or not isinstance(output.get("days"), list):
        return output
    block = inventory.get(city) if isinstance(inventory, dict) else None
    block = block if isinstance(block, dict) else {}
    rows_by_kind = {"hotel": [], "attraction": []}
    for kind, key in (("hotel", "hotels"), ("attraction", "attractions")):
        for row in block.get(key) or []:
            if isinstance(row, dict) and row.get("id"):
                rows_by_kind[kind].append(row)
    valid_ids = {kind: {row["id"] for row in rows} for kind, rows in rows_by_kind.items()}
    repairs = []
    for day in output["days"]:
        if not isinstance(day, dict) or not isinstance(day.get("items"), list):
            continue
        for item in day["items"]:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("type") or "").casefold()
            if kind not in rows_by_kind:
                continue
            current = item.get("inventory_id")
            if current in valid_ids[kind]:
                continue
            folded = _fold_exact(item.get("name"))
            if not folded:
                continue
            matches = [
                row for row in rows_by_kind[kind] if _fold_exact(row.get("name")) == folded
            ]
            if len(matches) != 1:
                continue
            new_id = matches[0]["id"]
            if new_id == current:
                continue
            name = item.get("name")
            item["inventory_id"] = new_id
            repair = {"item": name, "from": current, "to": new_id}
            repairs.append(repair)
            logger.info("repaired inventory id for %s: %s -> %s", name, current, new_id)
    if repairs:
        output.setdefault("_id_repairs", []).extend(repairs)
    return output


def _status_code(exc):
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    return code if isinstance(code, int) else None


def _is_transient(exc):
    """Retry only rate limits, overloaded/5xx responses, and timeouts."""
    if isinstance(exc, APITimeoutError) or "timeout" in type(exc).__name__.lower():
        return True
    return _status_code(exc) in TRANSIENT_STATUS_CODES


def _complete(request):
    """Call the model. Retry transient HTTP failures; leave content errors alone."""
    client = OpenAI(
        base_url=os.environ["LLM_BASE_URL"],
        api_key=os.environ["ANTHROPIC_API_KEY"],
    )
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return client.chat.completions.create(**request)
        except Exception as exc:
            if attempt == MAX_ATTEMPTS or not _is_transient(exc):
                raise
            status = _status_code(exc)
            _sleep_before_retry(attempt, status if status is not None else "timeout")


def _sleep_before_retry(attempt, status):
    delay = RETRY_BACKOFF_SECONDS[attempt - 1] + random.uniform(0, 1)
    logger.warning(
        "LLM retry after status %s (attempt %s/%s, sleep %.1fs)",
        status,
        attempt + 1,
        MAX_ATTEMPTS,
        delay,
    )
    time.sleep(delay)


@observe(name="itinerary-request", capture_input=False)
def generate_itinerary(persona, inventory, langfuse_prompt=None):
    """Plan one trip. Root observation input is the request and constraints only.

    PROMPT_LABEL selects the Langfuse prompt (default production). Its text is
    the system message and its config inventory_mode selects the catalogue.
    The built-in prompt is used only when Langfuse cannot be reached.
    """
    get_client().update_current_span(
        input={
            "request": persona["request"],
            "constraints": persona["constraints"],
        }
    )

    if langfuse_prompt is None:
        try:
            langfuse_prompt = get_client().get_prompt(
                "itinerary-generator",
                label=os.getenv("PROMPT_LABEL", "production"),
            )
        except Exception:
            logger.warning("USING BUILT-IN FALLBACK PROMPT")
            langfuse_prompt = None

    city = persona["city"]
    if langfuse_prompt is not None:
        system = langfuse_prompt.prompt
        if not isinstance(system, str):
            system = langfuse_prompt.compile()
        excerpt, catalogue_line = _catalogue_for_prompt(inventory[city], langfuse_prompt)
    else:
        system = (
            "You are a travel planner. Return ONLY a JSON object, "
            f"with this shape:\n{_SCHEMA}\n"
            "Cover every date from start_date through end_date inclusive. "
            "Include a place to sleep and enough daytime plans to match the pace. "
            "Costs are in INR. When you use a place from the catalogue excerpt, "
            "copy its id into inventory_id. The excerpt is only a partial "
            "catalogue, not the full city."
        )
        excerpt = _shortlist(inventory[city])
        catalogue_line = f"Partial catalogue excerpt ({SHORTLIST_SIZE} places)"
    model = os.environ.get("MODEL", "claude-haiku-4-5")

    request = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": (
                    f"City: {city}\n\n"
                    f"Request:\n{persona['request']}\n\n"
                    "Constraints:\n"
                    f"{json.dumps(persona['constraints'], ensure_ascii=False)}\n\n"
                    f"{catalogue_line}:\n"
                    f"{json.dumps(excerpt, ensure_ascii=False)}"
                ),
            },
        ],
    }
    if langfuse_prompt is not None:
        request["langfuse_prompt"] = langfuse_prompt
    completion = _complete(request)
    parsed = _parse_json_object(completion.choices[0].message.content)
    return validate_inventory_ids(parsed, inventory, city)
