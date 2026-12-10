import json
from collections import Counter
from pathlib import Path

from langsmith import trace

from answering.service import run_answer
from evaluation.evaluate_correctness import evaluate_correctness
from evaluation.evaluate_groundedness import evaluate_groundedness

DATASET_PATH = Path(__file__).resolve().parent / "rag_questions.json"
FAILED_CASES_PATH = Path(__file__).resolve().parent / "failed_cases.json"


def run_grade_correctness():
    with open(DATASET_PATH, "r") as file:
        data = json.load(file)
    counts: dict[str, Counter[str]] = {
        "Correctness": Counter(),
        "Groundedness": Counter(),
    }

    failed_cases = []

    for eval_q in data:
        case_id = eval_q["metadata"]["case_id"]
        inputs = eval_q["inputs"]
        reference = eval_q["outputs"]

        with trace(
            f"RAG Correctness Evaluation - {case_id}",
            inputs={"question": inputs["question"]},
            metadata={"case_id": case_id},
        ):
            run = run_answer(question=inputs["question"])

            correctness = evaluate_correctness(
                inputs,
                {"answer": run.answer, "abstained": run.abstained},
                reference,
            )

            groundedness = evaluate_groundedness(inputs["question"], run)

            correctness_verdict = "PASS" if correctness["correct"] else "FAIL"
            groundedness_verdict = groundedness["verdict"]
            counts["Correctness"][correctness_verdict] += 1
            counts["Groundedness"][groundedness_verdict] += 1

            print(
                f"{case_id} | Correctness: {correctness_verdict} "
                f"| Groundedness: {groundedness_verdict}"
            )

            if correctness_verdict == "FAIL" or groundedness_verdict == "FAIL":
                failed_cases.append(
                    {
                        "case_id": case_id,
                        "correctness": correctness,
                        "groundedness": groundedness,
                    }
                )

    with open(FAILED_CASES_PATH, "w") as file:
        json.dump(failed_cases, file, indent=2)

    print(
        f"Groundedness Passed: {counts['Groundedness']['PASS']}/{counts['Groundedness']['PASS'] + counts['Groundedness']['FAIL']} ({counts['Groundedness']['N/A']} N/A)"
    )
    print(
        f"Correctness Passed: {counts['Correctness']['PASS']}/{counts['Correctness']['PASS'] + counts['Correctness']['FAIL']} ({counts['Correctness']['N/A']} N/A)"
    )


if __name__ == "__main__":
    run_grade_correctness()
