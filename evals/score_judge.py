"""Score the constraint judge against human PASS/FAIL labels.

FAIL is the positive class. Dev disagreements are listed. Test is numbers only.
"""

import csv
from pathlib import Path

LABELS_PATH = Path(__file__).resolve().parent / "labels.csv"
JUDGE_PATH = Path(__file__).resolve().parent / "judge_scores.csv"
LOW_N = 10


def _read(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _join():
    labels = {row["trace_id"]: row for row in _read(LABELS_PATH)}
    judges = {row["trace_id"]: row for row in _read(JUDGE_PATH)}
    rows = []
    for trace_id, label in labels.items():
        judge = judges.get(trace_id)
        if judge is None:
            continue
        human = (label.get("human_label") or "").strip().upper()
        if human not in {"PASS", "FAIL"}:
            continue
        raw = (judge.get("judge_score") or "").strip()
        if raw == "1":
            judge_label = "PASS"
        elif raw == "0":
            judge_label = "FAIL"
        else:
            continue
        rows.append(
            {
                "trace_id": trace_id,
                "human_label": human,
                "notes": label.get("notes") or "",
                "judge_score": raw,
                "judge_label": judge_label,
                "judge_reasoning": judge.get("judge_reasoning") or "",
                "split": (judge.get("split") or "").strip().lower(),
            }
        )
    return rows


def _counts(rows):
    caught = missed = false_alarm = correct_pass = 0
    for row in rows:
        human_fail = row["human_label"] == "FAIL"
        judge_fail = row["judge_label"] == "FAIL"
        if human_fail and judge_fail:
            caught += 1
        elif human_fail and not judge_fail:
            missed += 1
        elif not human_fail and judge_fail:
            false_alarm += 1
        else:
            correct_pass += 1
    human_fail = caught + missed
    human_pass = false_alarm + correct_pass
    return {
        "n": len(rows),
        "human_pass": human_pass,
        "human_fail": human_fail,
        "caught": caught,
        "missed": missed,
        "false_alarm": false_alarm,
        "correct_pass": correct_pass,
    }


def _rate(numerator, denominator):
    if denominator == 0:
        return None
    return numerator / denominator


def _kappa(counts):
    """Cohen's kappa for the 2x2 of human vs judge. None when undefined."""
    n = counts["n"]
    if n == 0:
        return None
    agreement = counts["caught"] + counts["correct_pass"]
    po = agreement / n
    pe = (
        counts["human_fail"] * (counts["caught"] + counts["false_alarm"])
        + counts["human_pass"] * (counts["missed"] + counts["correct_pass"])
    ) / (n * n)
    if pe == 1:
        return 1.0 if po == 1 else None
    return (po - pe) / (1 - pe)


def _fmt(value, cases):
    if value is None:
        text = "n/a"
    else:
        text = f"{value:.3f}"
    if cases < LOW_N:
        text += " (low n)"
    return text


def _print_split(name, rows):
    counts = _counts(rows)
    tpr = _rate(counts["caught"], counts["human_fail"])
    tnr = _rate(counts["correct_pass"], counts["human_pass"])
    agreement = _rate(counts["caught"] + counts["correct_pass"], counts["n"])
    kappa = _kappa(counts)
    print(name)
    print(f"  n={counts['n']}")
    print(f"  human PASS={counts['human_pass']} FAIL={counts['human_fail']}")
    print(f"  caught (both FAIL)={counts['caught']}")
    print(f"  missed (human FAIL, judge PASS)={counts['missed']}")
    print(f"  false alarm (human PASS, judge FAIL)={counts['false_alarm']}")
    print(f"  correct pass (both PASS)={counts['correct_pass']}")
    print(f"  TPR={_fmt(tpr, counts['human_fail'])}")
    print(f"  TNR={_fmt(tnr, counts['human_pass'])}")
    print(f"  agreement={_fmt(agreement, counts['n'])}")
    print(f"  kappa={_fmt(kappa, counts['n'])}")
    return counts


def main():
    rows = _join()
    dev = [row for row in rows if row["split"] == "dev"]
    test = [row for row in rows if row["split"] == "test"]
    _print_split("DEV", dev)
    disagreements = [
        row for row in dev if row["human_label"] != row["judge_label"]
    ]
    disagreements.sort(key=lambda row: row["trace_id"])
    print(f"  disagreements={len(disagreements)}")
    for row in disagreements:
        reasoning = row["judge_reasoning"].replace("\n", " ")
        print(
            f"  {row['trace_id']}  human={row['human_label']}  "
            f"judge={row['judge_score']}  notes={row['notes']}"
        )
        print(f"    {reasoning[:300]}")
    _print_split("TEST", test)


if __name__ == "__main__":
    main()
