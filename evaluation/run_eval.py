"""Ask the chatbot 20 questions with known answers and report how many it gets right.

Run from the project folder, after `python ingest.py`:
    python evaluation/run_eval.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def is_correct(answer: str, expected: str) -> bool:
    """True if the expected word or number appears on its own in the answer."""
    answer = answer.lower().replace("’", "'")
    answer = re.sub(r"(?<=\d),(?=\d{3})", "", answer)  # 1,060 -> 1060
    pattern = r"(?<![\w.])" + re.escape(expected.lower()) + r"(?!\w|\.\d)"
    return re.search(pattern, answer) is not None


def main():
    from rag import ask_with_tools, retrieve

    questions = json.loads((ROOT / "evaluation" / "questions.json").read_text(encoding="utf-8"))
    rows = []
    for number, q in enumerate(questions, 1):
        chunks = retrieve(q["question"], k=4)
        result = ask_with_tools(q["question"], [c["text"] for c in chunks])
        row = {
            "type": q["type"],
            "question": q["question"],
            "expected": q["expected"],
            "answer": result["answer"],
            "correct": is_correct(result["answer"], q["expected"]),
            "found_source": q["source"] is None or q["source"] in [c["meta"]["source"] for c in chunks],
            "used_calculator": bool(result["steps"]),
        }
        rows.append(row)
        print(f"{number:2} {'PASS' if row['correct'] else 'FAIL'} {q['question']} -> {row['answer']}", flush=True)

    def score(items, key):
        return f"{sum(r[key] for r in items)}/{len(items)}"

    math = [r for r in rows if r["type"] == "math"]
    summary = {
        "correct_answers": score(rows, "correct"),
        "correct_by_type": {
            t: score([r for r in rows if r["type"] == t], "correct")
            for t in ("lookup", "math", "not_in_documents")
        },
        "right_document_found": score([r for r in rows if r["type"] != "not_in_documents"], "found_source"),
        "calculator_used_for_math": score(math, "used_calculator"),
    }
    print(json.dumps(summary, indent=2))
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    (out / "eval_results.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
