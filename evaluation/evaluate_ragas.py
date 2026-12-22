import asyncio
from pathlib import Path

from evaluation.ragas_metrics.context_precision import evaluation_loop

path = (
    Path(__file__).resolve().parent
    / "eval-runs"
    / "2d087ae09d355b05ab2329c950157a38.jsonl"
)


def main():
    asyncio.run(evaluation_loop(path=path))
