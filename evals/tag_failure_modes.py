"""Tag one confirmed failure mode per itinerary trace.

Reads evals/seed_results.csv. A dry run prints the tags. --write creates
failure_mode scores and leaves every other score alone.
"""

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(".env")

from langfuse import get_client

RESULTS_PATH = Path(__file__).resolve().parent / "seed_results.csv"
MODE_ORDER = (
    "invented_hotel",
    "over_budget",
    "unparseable_output",
    "diet_not_addressed",
    "budget_not_shown",
    "budget_fit_off",
    "pace_mismatch",
)
_DIET = re.compile(r"vegetarian|\bveg\b|cuisine")


def load_rows(path=RESULTS_PATH):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def _checkout_false_positive(note):
    text = note.casefold()
    return "check-out" in text or "checkout" in text or "check out" in text


def seed_mode(row):
    """Confirmed seed failures only. Rule 5 and checkout name mismatches are skipped."""
    rule_id = (row.get("rule_id") or "").strip()
    note = row.get("note") or ""
    if rule_id == "5":
        return None
    if rule_id == "1":
        if _checkout_false_positive(note):
            return None
        return "invented_hotel"
    if rule_id == "3":
        return "over_budget"
    if rule_id in {"other", "unparseable"}:
        return "unparseable_output"
    return None


def human_mode(note):
    """Map an open-coded human note. None when the note is not one of the known phrases."""
    text = note.casefold()
    if _DIET.search(text):
        return "diet_not_addressed"
    if "budget not called out" in text or "budget is on the border" in text:
        return "budget_not_shown"
    if "too cheap" in text or "under budget" in text:
        return "budget_fit_off"
    if "relaxed" in text and "busy" in text:
        return "pace_mismatch"
    return None


def assign_modes(rows):
    """One mode per trace. A matching human note replaces the seed mode."""
    tagged = []
    for row in rows:
        mode = seed_mode(row)
        source = "seed" if mode else None
        note = row.get("note") or ""
        open_code = (row.get("open_code_note") or "").strip()
        if (row.get("human_pass") or "").strip() == "false" and open_code:
            mapped = human_mode(open_code)
            if mapped:
                mode = mapped
                source = "human"
                note = open_code
        if mode is None:
            continue
        tagged.append(
            {
                "trace_id": row["trace_id"],
                "observation_id": row.get("observation_id") or "",
                "source": source,
                "mode": mode,
                "note": note,
            }
        )
    return tagged


def print_tags(tagged):
    for item in tagged:
        print(f"{item['trace_id']}  {item['source']}  {item['mode']}  {item['note']}")
    counts = Counter(item["mode"] for item in tagged)
    print("counts:")
    for mode in MODE_ORDER:
        if mode in counts:
            print(f"  {mode}: {counts[mode]}")
    for mode, count in sorted(counts.items()):
        if mode not in MODE_ORDER:
            print(f"  {mode}: {count}")


def write_scores(tagged):
    """Create failure_mode only. The score id updates that score on a later write."""
    client = get_client()
    for item in tagged:
        client.create_score(
            name="failure_mode",
            value=item["mode"],
            trace_id=item["trace_id"],
            observation_id=item["observation_id"],
            score_id=f"failure-mode-{item['trace_id']}",
            data_type="CATEGORICAL",
            comment=f"{item['source']}: {item['note']}",
        )
    client.flush()


def main():
    parser = argparse.ArgumentParser(description="Tag confirmed itinerary failure modes.")
    parser.add_argument("--write", action="store_true", help="Write failure_mode scores")
    parser.add_argument("--results", default=str(RESULTS_PATH), help="Path to seed_results.csv")
    args = parser.parse_args()
    tagged = assign_modes(load_rows(args.results))
    print_tags(tagged)
    if args.write:
        write_scores(tagged)
        print(f"wrote {len(tagged)} scores")
    else:
        print("dry run")


if __name__ == "__main__":
    main()
