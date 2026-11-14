"""Export validation-set traces for labelling, and judge scores in a separate file.

Reads root itinerary-request observations with GET /api/public/v2/observations
and judge scores with GET /api/public/v3/scores. HTTP basic auth.
"""

import csv
import hashlib
import json
import os
from base64 import b64encode
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from dotenv import load_dotenv

load_dotenv(".env")

ROOT = Path(__file__).resolve().parents[1]
LABELS_PATH = Path(__file__).resolve().parent / "labels.csv"
JUDGE_PATH = Path(__file__).resolve().parent / "judge_scores.csv"
OBSERVATION_NAME = "itinerary-request"
TAG = "validation-set"
JUDGE_NAME = "judge_constraints_explained"
FOOD_TYPES = {"meal", "restaurant"}
LABEL_COLUMNS = (
    "trace_id",
    "city",
    "dietary",
    "budget_inr",
    "request",
    "summary",
    "food_items",
    "human_label",
    "notes",
)
JUDGE_COLUMNS = ("trace_id", "judge_score", "judge_reasoning", "split")


def _auth_header():
    token = b64encode(
        f"{os.environ['LANGFUSE_PUBLIC_KEY']}:{os.environ['LANGFUSE_SECRET_KEY']}".encode()
    ).decode()
    return {"Authorization": f"Basic {token}"}


def _get(path, params):
    base = os.environ["LANGFUSE_BASE_URL"].rstrip("/")
    request = Request(
        f"{base}{path}?{urlencode(params)}",
        headers=_auth_header(),
    )
    try:
        with urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode())
    except HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise SystemExit(f"{path} failed: {exc.code} {detail}") from exc


def _window():
    start = "2026-01-01T00:00:00Z"
    end = (
        (datetime.now(timezone.utc) + timedelta(days=1))
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )
    return start, end


def _parse_json(value):
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def fetch_validation_roots():
    """Page root itinerary-request observations tagged validation-set."""
    start, end = _window()
    filt = json.dumps(
        [
            {
                "type": "arrayOptions",
                "column": "tags",
                "operator": "any of",
                "value": [TAG],
            },
            {"type": "string", "column": "name", "operator": "=", "value": OBSERVATION_NAME},
            {"type": "boolean", "column": "isRootObservation", "operator": "=", "value": True},
            {"type": "datetime", "column": "startTime", "operator": ">=", "value": start},
            {"type": "datetime", "column": "startTime", "operator": "<", "value": end},
        ]
    )
    rows = []
    cursor = None
    pages = 0
    while pages < 50:
        params = {
            "fromStartTime": start,
            "toStartTime": end,
            "fields": "core,basic,io,metadata,trace_context",
            "limit": "100",
            "filter": filt,
        }
        if cursor:
            params["cursor"] = cursor
        payload = _get("/api/public/v2/observations", params)
        for row in payload.get("data") or []:
            tags = row.get("tags") or []
            if TAG not in tags:
                continue
            if row.get("name") != OBSERVATION_NAME or row.get("isRootObservation") is not True:
                continue
            rows.append(row)
        cursor = (payload.get("meta") or {}).get("cursor")
        pages += 1
        if not cursor:
            break
    return rows


def _printable(record):
    """One record for inspection, with the project public key removed."""
    shown = json.loads(json.dumps(record))
    metadata = shown.get("metadata")
    if isinstance(metadata, dict) and "scope.attributes.public_key" in metadata:
        metadata["scope.attributes.public_key"] = "[redacted]"
    return shown


def fetch_judge_scores():
    """Map trace id to (1/0, comment). Exact name wins over the Langfuse 'copy' name."""
    found = {}
    names_seen = []
    for name in (JUDGE_NAME, f"{JUDGE_NAME} copy"):
        cursor = None
        pages = 0
        count = 0
        while pages < 50:
            params = {"name": name, "fields": "details", "limit": "100"}
            if cursor:
                params["cursor"] = cursor
            payload = _get("/api/public/v3/scores", params)
            page = payload.get("data") or []
            for score in page:
                if score.get("name") != name:
                    continue
                metadata = score.get("metadata") or {}
                trace_id = metadata.get("target_trace_id")
                if not trace_id or (trace_id in found and name != JUDGE_NAME):
                    continue
                value = score.get("value")
                if value is True or value == 1:
                    numeric = "1"
                elif value is False or value == 0:
                    numeric = "0"
                else:
                    continue
                found[trace_id] = (numeric, score.get("comment") or "")
                count += 1
            cursor = (payload.get("meta") or {}).get("cursor")
            pages += 1
            if not cursor:
                break
        if count:
            names_seen.append(f"{name} ({count})")
    return found, names_seen


def _food_items(itinerary):
    names = []
    if not isinstance(itinerary, dict):
        return ""
    for day in itinerary.get("days") or []:
        for item in day.get("items") or []:
            kind = str(item.get("type") or "").strip().lower()
            if kind not in FOOD_TYPES:
                continue
            name = str(item.get("name") or "").strip()
            if name:
                names.append(name)
    return "; ".join(names)


def _split(trace_id):
    """Stable split. About one third of ids land in dev."""
    bucket = int(hashlib.sha256(trace_id.encode()).hexdigest()[:8], 16) % 3
    return "dev" if bucket == 0 else "test"


def _label_row(record):
    payload = _parse_json(record.get("input")) or {}
    constraints = payload.get("constraints") if isinstance(payload, dict) else {}
    if not isinstance(constraints, dict):
        constraints = {}
    itinerary = _parse_json(record.get("output")) or {}
    metadata = record.get("metadata") or {}
    budget = constraints.get("budget_inr")
    return {
        "trace_id": record.get("traceId") or "",
        "city": "" if metadata.get("city") is None else str(metadata.get("city")),
        "dietary": "" if constraints.get("dietary") is None else str(constraints.get("dietary")),
        "budget_inr": "" if budget is None else str(budget),
        "request": "" if not isinstance(payload, dict) else str(payload.get("request") or ""),
        "summary": "" if not isinstance(itinerary, dict) else str(itinerary.get("summary") or ""),
        "food_items": _food_items(itinerary),
        "human_label": "",
        "notes": "",
    }


def _write_csv(path, columns, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    records = fetch_validation_roots()
    if records:
        print("raw record:")
        print(json.dumps(_printable(records[0]), ensure_ascii=False, indent=2))
    else:
        print("raw record: none")
    scores, names_seen = fetch_judge_scores()
    labels = [_label_row(record) for record in records]
    labels.sort(key=lambda row: row["trace_id"])
    judge_rows = []
    with_score = 0
    for row in labels:
        score, reasoning = scores.get(row["trace_id"], ("", ""))
        if score != "":
            with_score += 1
        judge_rows.append(
            {
                "trace_id": row["trace_id"],
                "judge_score": score,
                "judge_reasoning": reasoning,
                "split": _split(row["trace_id"]),
            }
        )
    _write_csv(LABELS_PATH, LABEL_COLUMNS, labels)
    _write_csv(JUDGE_PATH, JUDGE_COLUMNS, judge_rows)
    dev = sum(1 for row in judge_rows if row["split"] == "dev")
    print(f"labels.csv: {len(labels)}")
    print(f"judge_scores.csv: {len(judge_rows)}")
    print(f"traces with a judge score: {with_score}")
    print(f"split dev={dev} test={len(judge_rows) - dev}")
    if names_seen:
        print("judge score names: " + ", ".join(names_seen))


if __name__ == "__main__":
    main()
