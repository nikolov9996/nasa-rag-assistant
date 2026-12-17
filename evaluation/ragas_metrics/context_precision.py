import asyncio
import json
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


async def evaluation_loop(path: Path):
    scores = []

    async with AsyncOpenAI(
        api_key=OPENROUTER_API_KEY_STR,
        base_url=OPENROUTER_BASE_URL,
    ) as client:
        llm = llm_factory(model=base_model(), client=client)
        scorer = ContextPrecision(llm=llm)

        with path.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue

                row = json.loads(line)
                case_id = row["case_id"]

                if row["expected_behavior"] == "abstain":
                    print(f"{case_id} | N/A")
                    continue

                score = await evaluate_context_precision(scorer, row)

                scores.append(score)
                print(f"{case_id} | {score:.3f}")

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
