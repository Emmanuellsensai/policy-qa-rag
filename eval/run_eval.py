"""Send the 15 test questions to the running service and write results.csv.

Start the service first (python -m app), then run: python eval/run_eval.py
The outcome column is a first pass made by simple rules. Every row was then checked by hand.
"""
import csv
import json
import os
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).parent.parent
BASE_URL = os.getenv("BASE_URL", "http://localhost:8000")
OUTCOMES = ["correct", "partially_correct", "incorrect", "correct_refusal", "wrong_refusal", "missed_refusal"]


def judge(expected: dict, response: dict) -> str:
    if not expected["answerable"]:
        return "missed_refusal" if response["answered"] else "correct_refusal"
    if not response["answered"]:
        return "wrong_refusal"
    answer = " ".join(response["answer"].lower().split())
    cited = [f"{c['doc_id']}#{c['section']}" for c in response["citations"]]
    found = [fact for fact in expected["key_facts"] if any(option in answer for option in fact.split("|"))]
    if len(found) == len(expected["key_facts"]) and all(doc in cited for doc in expected["docs"]):
        return "correct"
    return "partially_correct" if found else "incorrect"


def main() -> None:
    expected = json.loads((ROOT / "eval" / "expected.json").read_text(encoding="utf-8"))
    with open(ROOT / "test_questions.csv", newline="", encoding="utf-8") as f:
        questions = list(csv.DictReader(f))

    rows = []
    for q in questions:
        start = time.time()
        r = httpx.post(f"{BASE_URL}/ask", json={"question": q["question"]}, timeout=70)
        if r.status_code == 200:
            response = r.json()
            outcome = judge(expected[q["id"]], response)
        else:
            response = {"answered": False, "answer": f"HTTP {r.status_code}: {r.text}", "citations": []}
            outcome = "incorrect"
        citations = ";".join(f"{c['doc_id']}#{c['section']}" for c in response["citations"])
        rows.append({"id": q["id"], "question": q["question"], "answered": str(response["answered"]).lower(),
                     "answer": response["answer"], "citations": citations, "outcome": outcome})
        print(f"{q['id']:>2}  {outcome:<17} {time.time() - start:4.1f}s  {citations}")

    with open(ROOT / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\nSummary")
    for outcome in OUTCOMES:
        print(f"  {outcome}: {sum(row['outcome'] == outcome for row in rows)}")


if __name__ == "__main__":
    main()
