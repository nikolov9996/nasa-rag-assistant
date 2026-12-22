import asyncio
from pathlib import Path

from ragas_metrics.context_precision import evaluation_loop

path = (
    Path(__file__).resolve().parents[1]
    / "eval-runs"
    / "fd599d55ce3757499eeacf6eec66fc2e.jsonl"
)

if __name__ == "__main__":
    asyncio.run(evaluation_loop(path=path))
