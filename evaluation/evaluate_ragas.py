import asyncio
from pathlib import Path

from evaluation.ragas_metrics.context_precision import evaluation_loop

path = (
    Path(__file__).resolve().parent
    / "eval-runs"
    / "fd599d55ce3757499eeacf6eec66fc2e.jsonl"
)


def main():
    asyncio.run(evaluation_loop(path=path))
