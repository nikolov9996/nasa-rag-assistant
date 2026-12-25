# NASA Assistant
# TODO rewrite this later!
FastAPI assistant that answers questions using reviewed NASA reference text.

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/getting-started/installation/)

## Run locally

From the project directory:

```sh
uv sync --locked
uv run fastapi dev
```

`uv sync` creates `.venv` and installs the versions recorded in `uv.lock`.
The development server reloads automatically when code changes. Stop it with
`Ctrl+C`.

- API: <http://127.0.0.1:8000/> — returns `{"message":"NASA Assistant API"}`
- Health: <http://127.0.0.1:8000/health> — returns `{"status":"ok"}`
- Interactive API docs: <http://127.0.0.1:8000/docs>
- Alternative API docs: <http://127.0.0.1:8000/redoc>
- OpenAPI schema: <http://127.0.0.1:8000/openapi.json>

For a server without development auto-reload:

```sh
uv run fastapi run
```

## Unit tests

Run the full unit test suite from the project root.

```sh
uv run pytest
```

The crawler and ingestion tests use local fixtures and mocked HTTP requests.
Run RAG evaluations separately with `uv run evaluate`.

## LangSmith tracing

Create a local `.env` from `.env.example` if you do not already have one, and set
`LANGSMITH_API_KEY` to a key from the LangSmith workspace that contains the
`nasa-assistant` agent. The app loads `.env` at startup, and exported environment
variables take precedence.

With `LANGSMITH_TRACING=true`, a request to `GET /` records a `NASA Assistant API`
trace in the agent's **Local** environment. Set `LANGSMITH_TRACING=false` to
disable tracing. LangSmith requires the agent record to exist in an
[agent-based workspace](https://docs.langchain.com/langsmith/create-an-agent).

### Evaluation traces

Run `uv run evaluate` with tracing enabled. In LangSmith, open
`RAG Correctness Evaluation - <case_id>` to see retrieval, answer generation
when it runs, and correctness grading together.

## Project files

- `main.py`: FastAPI app and initial endpoints.
- `pyproject.toml`: project metadata, dependencies, and FastAPI entrypoint.
- `uv.lock`: exact dependency versions for reproducible installation.
- `crawler/`: independent NASA facts scripts and their run instructions.

## Crawl, ingest, and evaluate

Run these commands from the project root.

```sh
uv run crawl
uv run ingest
uv run evaluate
```

`crawl` saves 17 reviewed NASA documents under `crawler/data/`. It saves approved
evergreen passages, and changed passages require review.

`ingest` reads that corpus, embeds its chunks, and writes them to the
`nasa-base` Qdrant collection. `evaluate` grades the benchmark questions and prints
each verdict and the total score to the terminal. Both use the OpenRouter and
Qdrant settings in `.env`.

To crawl an individual collection, choose a group.

```sh
uv run crawl --group planets
uv run crawl --group overview
uv run crawl --group topics
```

See [crawler instructions](crawler/README.md) for the content policy, output
layout, and offline checks. Index only `crawler/data/`, excluding the archive.

## Setup references

Based on the official [installation guide](https://fastapi.tiangolo.com/tutorial/)
and [first steps](https://fastapi.tiangolo.com/tutorial/first-steps/).
FastAPI is pinned to [0.163.1](https://pypi.org/project/fastapi/0.163.1/), the
latest release checked on November 16, 2026. The documented
`standard-no-fastapi-cloud-cli` extra includes the server and development CLI
without the optional cloud deployment CLI.
