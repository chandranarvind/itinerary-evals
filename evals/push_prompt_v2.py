"""Publish a candidate version of itinerary-generator without moving production.

Fetches the production prompt, keeps its text and type, and appends the judge
rules. The new version is labeled candidate only.
"""

from dotenv import load_dotenv

load_dotenv(".env")

from langfuse import get_client

PROMPT_NAME = "itinerary-generator"
RULES = """RULES (must follow):
1. Hotels: use ONLY hotels from the inventory list, with their exact inventory_id.
   Never invent a hotel. If none fits the budget, choose the closest and say so in the summary.
2. Diet: if the traveller has a dietary need, name a SPECIFIC restaurant or food option that meets it
   for every meal slot. Never write generic phrases like "vegetarian-friendly options".
3. Budget: keep total_cost_inr at or below the budget. In the summary, state the total and how it
   compares to the budget, e.g. "Total ₹1,39,700 — ₹300 under your ₹1,40,000 budget."
4. Output ONLY valid JSON in the required schema. No text before or after it.
"""


def _append_rules(prompt):
    """Return the same prompt type with the rules block added at the end."""
    body = prompt.prompt
    if isinstance(body, str):
        base = body if body.endswith("\n") else body + "\n"
        return base + "\n" + RULES
    messages = [dict(message) for message in body]
    target = next((message for message in messages if message.get("role") == "system"), None)
    if target is None and messages:
        target = messages[-1]
    if target is None:
        raise SystemExit("prompt has no system or instruction text")
    content = target.get("content") or ""
    if content and not str(content).endswith("\n"):
        content += "\n"
    target["content"] = content + "\n" + RULES
    return messages


def _prompt_type(prompt):
    return "chat" if isinstance(prompt.prompt, list) else "text"


def _print_version(prompt):
    print(f"version {prompt.version} labels={list(prompt.labels)}")


def main():
    client = get_client()
    production = client.get_prompt(PROMPT_NAME, label="production", cache_ttl_seconds=0)
    created = client.create_prompt(
        name=PROMPT_NAME,
        prompt=_append_rules(production),
        type=_prompt_type(production),
        config={"inventory_mode": "full"},
        labels=["candidate"],
        commit_message="Append judge rules. Candidate only; production stays on the previous version.",
    )
    version_one = client.get_prompt(PROMPT_NAME, version=production.version, cache_ttl_seconds=0)
    version_new = client.get_prompt(PROMPT_NAME, version=created.version, cache_ttl_seconds=0)
    _print_version(version_one)
    _print_version(version_new)


if __name__ == "__main__":
    main()
