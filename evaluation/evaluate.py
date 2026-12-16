import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from langchain_core.documents import Document
from langsmith import trace

from answering.service import AnswerRun, run_answer
from evaluation.evaluate_answer_relevance import evaluate_answer_relevance
from evaluation.evaluate_correctness import evaluate_correctness
from evaluation.evaluate_groundedness import evaluate_groundedness

DATASET_PATH = Path(__file__).resolve().parent / "rag_questions.json"
FAILED_CASES_PATH = Path(__file__).resolve().parent / "failed_cases.json"


def normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def has_labeled_evidence(fact: dict, documents: list[Document]) -> bool:
    return any(
        document.metadata.get("source_url") == evidence["source_url"]
        and normalize_whitespace(evidence["quote"])
        in normalize_whitespace(document.page_content)
        for evidence in fact["evidence_any_of"]
        for document in documents
    )


def assess_retrieval(
    run: AnswerRun, required_facts: list[dict]
) -> tuple[dict[str, int], list[str]]:
    missing_claims = [
        fact["claim"]
        for fact in required_facts
        if not has_labeled_evidence(fact, run.reranked_documents)
    ]
    counts = {
        "covered": len(required_facts) - len(missing_claims),
        "required": len(required_facts),
    }
    return counts, missing_claims


def format_retrieval_scores(counts: dict[str, int]) -> str:
    if counts["required"] == 0:
        return "Fact coverage: N/A"
    return f"Fact coverage: {counts['covered']}/{counts['required']}"


def run_grade_correctness():
    with open(DATASET_PATH, "r") as file:
        data = json.load(file)

    output_dir = Path(__file__).resolve().parent / "eval-runs"
    output_dir.mkdir(exist_ok=True)
    run_id = uuid5(NAMESPACE_URL, datetime.now(UTC).isoformat()).hex

    counts: dict[str, Counter[str]] = {
        "Correctness": Counter(),
        "Groundedness": Counter(),
        "Answer relevance": Counter(),
    }

    retrieval_totals: Counter[str] = Counter()
    failed_cases = []

    with (output_dir / f"{run_id}.jsonl").open("x", encoding="utf-8") as replay_file:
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

                row = {  # row for replay file
                    "case_id": case_id,
                    "split": eval_q["split"],
                    "question": inputs["question"],
                    "expected_behavior": reference["expected_behavior"],
                    "reference": reference["answer"],
                    "response": run.answer,
                    "ranked_contexts": [
                        doc.page_content for doc in run.reranked_documents
                    ],
                    "generation_contexts": [
                        doc.page_content for doc in run.generation_documents
                    ],
                }

                replay_file.write(json.dumps(row, ensure_ascii=False, indent=2) + "\n")
                replay_file.flush()

                correctness = evaluate_correctness(
                    inputs,
                    {"answer": run.answer, "abstained": run.abstained},
                    reference,
                )
                groundedness = evaluate_groundedness(inputs["question"], run)
                answer_relevance = evaluate_answer_relevance(
                    question=inputs["question"],
                    answer=run.answer,
                    expected_behavior=reference["expected_behavior"],
                )

                correctness_verdict = "PASS" if correctness["correct"] else "FAIL"
                groundedness_verdict = groundedness["verdict"]
                relevance_verdict = answer_relevance["verdict"]

                counts["Correctness"][correctness_verdict] += 1
                counts["Groundedness"][groundedness_verdict] += 1
                counts["Answer relevance"][relevance_verdict] += 1

                retrieval_counts, missing_claims = assess_retrieval(
                    run, reference["required_facts"]
                )

                retrieval_totals.update(retrieval_counts)

                print(
                    f"{case_id} | Correctness: {correctness_verdict} "
                    f"| Groundedness: {groundedness_verdict} "
                    f"| Answer relevance: {relevance_verdict} "
                    f"| {format_retrieval_scores(retrieval_counts)}"
                )
                for claim in missing_claims:
                    print(f"  Missing labeled evidence: {claim}")

                if "FAIL" in [
                    correctness_verdict,
                    groundedness_verdict,
                    relevance_verdict,
                ]:
                    failed_cases.append(
                        {
                            "case_id": case_id,
                            "correctness": correctness,
                            "groundedness": groundedness,
                            "answer_relevance": answer_relevance,
                        }
                    )

        with open(FAILED_CASES_PATH, "w") as file:
            json.dump(failed_cases, file, indent=2)

    groundedness_counts = counts["Groundedness"]
    groundedness_total = groundedness_counts["PASS"] + groundedness_counts["FAIL"]
    print(
        f"Groundedness Passed: {groundedness_counts['PASS']}/{groundedness_total} "
        f"({groundedness_counts['N/A']} N/A)"
    )

    correctness_counts = counts["Correctness"]
    correctness_total = correctness_counts["PASS"] + correctness_counts["FAIL"]
    print(
        f"Correctness Passed: {correctness_counts['PASS']}/{correctness_total} "
        f"({correctness_counts['N/A']} N/A)"
    )

    relevance_counts = counts["Answer relevance"]
    print(f"Answer relevance passed: {relevance_counts['PASS']}/{len(data)}")

    print(f"Totals | {format_retrieval_scores(retrieval_totals)}")


if __name__ == "__main__":
    run_grade_correctness()
