# RAG evaluation coaching plan

The goal is to run all four metrics through `uv run evaluate` using the 15 cases in `evaluation/rag_questions.json` and print the scores to the terminal.

**The user writes all implementation code and applies every change.** Treat the workspace as read-only. For one step at a time, explain where to work, show a small illustrative example in chat when helpful, and describe how the user can verify their work. Wait for the user to finish, review their implementation when asked, and wait for explicit approval before guiding the next step.

## 1. Capture both passage lists

Show where `answering/retrieve_context.py` overwrites the reranked passages and explain how to carry both the reranked and retained lists from the final attempt, including after a rewrite. A passage dropped by the judge should appear in the first list only.

## 2. Expose one complete answer run

Sketch the internal result for `answering/service.py` with the answer, abstention flag, reranked passages, and exact generation passages. Explain how `answer()` can return the text for `/ask`. Suggest a check that each case invokes retrieval once, that an answered case records the generator input, and that an abstention has an empty generation list.

## 3. Strengthen correctness

Show how to map the internal result and the benchmark fields to the existing grader in `evaluation/evaluate_correctness.py`. Explain separate per-case verdicts and per-metric terminal totals. A complete answer and a valid abstention should pass. An answer missing a required fact should fail.

## 4. Add groundedness

Explain how to grade factual claims against the exact generation passages and mark a pure abstention as N/A. Show an example of a correct fact that fails groundedness because the passages provide no support.

## 5. Add retrieval relevance

Explain how to grade reranked passages against the original question and separately measure required-fact coverage using the benchmark's labeled excerpts and source URLs. Use a two-source comparison with one missing source to illustrate relevant results with incomplete evidence coverage.

## 6. Add answer relevance

Explain how to grade whether the response directly addresses the question and when to accept a clear decline. Use an evasive response and an on-topic factual error to show how relevance can differ from correctness.
