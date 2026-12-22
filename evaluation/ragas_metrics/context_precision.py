import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean

from langsmith import traceable
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecision

from settings import OPENROUTER_API_KEY_STR, OPENROUTER_BASE_URL, base_model


@traceable(name="Ragas Precision", process_inputs=lambda inputs: inputs["row"])
async def evaluate_context_precision(scorer: ContextPrecision, row: dict) -> float:
    result = await scorer.ascore(
        user_input=row["question"],
        reference=row["reference"],
        retrieved_contexts=row["ranked_contexts"],
    )

    return result.value


def save_summary(
    path: Path,
    scores: list[float],
    skipped_cases: int,
    generation_model: str | None,
    judge_model: str,
) -> Path:
    """Saving summary of separate runs, might be ran with different models"""
    evaluated_at = datetime.now(UTC)

    summary = {
        "run_id": path.stem,
        "evaluated_at": evaluated_at.isoformat(),
        "generation_model": generation_model,
        "judge_model": judge_model,
        "metric": "context_precision",
        "top_k": 3,
        "total_cases": len(scores) + skipped_cases,
        "scored_cases": len(scores),
        "skipped_cases": skipped_cases,
        "mean_score": fmean(scores) if scores else None,
    }

    results_dir = Path(__file__).resolve().parents[1] / "results"
    results_dir.mkdir(exist_ok=True)

    timestamp = evaluated_at.strftime("%Y-%m-%d_%H-%M-%S_%f")
    output_path = results_dir / f"{timestamp}_{path.stem}_ragas.json"

    with output_path.open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    return output_path


async def evaluation_loop(path: Path):
    scores = []
    skipped_cases = 0
    generation_model = None
    judge_model = base_model()

    async with AsyncOpenAI(
        api_key=OPENROUTER_API_KEY_STR,
        base_url=OPENROUTER_BASE_URL,
    ) as client:
        llm = llm_factory(model=judge_model, client=client)
        scorer = ContextPrecision(llm=llm)

        with path.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue

                row = json.loads(line)
                case_id = row["case_id"]
                generation_model = row.get("generation_model", generation_model)

                if row["expected_behavior"] == "abstain":
                    skipped_cases += 1
                    print(f"{case_id} | N/A")
                    continue

                score = await evaluate_context_precision(scorer, row)

                scores.append(score)
                print(f"{case_id} | {score:.3f}")

    save_summary(
        path=path,
        scores=scores,
        skipped_cases=skipped_cases,
        generation_model=generation_model,
        judge_model=judge_model,
    )

    if scores:
        print(
            f"Mean Context Precision@3 over {len(scores)} cases | {fmean(scores):.3f}"
        )
    else:
        print("No eligible cases found.")


if __name__ == "__main__":
    path = (
        Path(__file__).resolve().parents[1]
        / "eval-runs"
        / "fd599d55ce3757499eeacf6eec66fc2e.jsonl"
    )

    asyncio.run(evaluation_loop(path))
