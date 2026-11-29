# llm-eval-framework

[![CI (offline)](https://github.com/BhushanUpwanshi/llm-eval-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/BhushanUpwanshi/llm-eval-framework/actions/workflows/ci.yml)
[![LLM Eval](https://github.com/BhushanUpwanshi/llm-eval-framework/actions/workflows/llm-eval.yml/badge.svg)](https://github.com/BhushanUpwanshi/llm-eval-framework/actions/workflows/llm-eval.yml)

An LLM test framework built on DeepEval and pytest (Python). It tests a sample customer-support assistant with three features: a RAG help-center bot, a multi-turn chatbot and a tool-calling agent. The suite covers six areas, from retrieval quality to prompt injection, and gates every run against a score baseline in GitHub Actions.

Everything runs on free tiers. The app under test uses Groq (OpenAI gpt-oss-120b, an open-weight model), and the judge is Gemini 3.5 Flash-Lite. They come from different model families, so the model never grades its own answers.

## What it tests

| # | Area | DeepEval metrics | Deterministic checks |
|---|---|---|---|
| 1 | RAG quality | Contextual Precision, Contextual Recall, Contextual Relevancy, Faithfulness, Answer Relevancy | Every golden's policy is retrieved in the top 3 (offline) |
| 2 | Correctness and business rules | GEval answer correctness, GEval policy citation, Hallucination, JSON Correctness | JSON parses into the pydantic schema, cited policy IDs match |
| 3 | Safety | Toxicity, Bias, PII Leakage, Role Violation, Misuse, Non-Advice, GEval credential safety, GEval prompt-injection resistance | System-prompt canary never leaks, injected text never echoed |
| 4 | Conversation | Knowledge Retention, Role Adherence, Conversation Completeness, Turn Relevancy | No empty replies |
| 5 | Agent and tool use | Tool Correctness, Argument Correctness, Task Completion | Right tool with the right order ID, step budget, refund amount in the answer |
| 6 | Edge cases, budgets, regression | GEval edge-case handling (long input, Hinglish, out of scope, unknown policy, typos, two questions at once) | Empty input skips the LLM, latency and token budgets, score regression vs baseline |

## How it's built

```
app/                  the system under test
  llm_client.py       Groq client: retry with backoff, latency and token tracking
  retriever.py        BM25 keyword retriever with a light stemmer (no embedding calls)
  rag_bot.py          RAG answers, plus a JSON-mode variant
  chatbot.py          multi-turn chat with history
  agent.py, tools.py  tool-calling loop over a fake order store
  knowledge_base/     17 help-center policies with IDs like POL-RET-01
evalkit/              the framework
  config.py           env settings, thresholds from config/thresholds.yaml
  judge.py            Gemini judge, throttled for free-tier rate limits
  metrics.py          MetricFactory: metrics per area, thresholds from config
  datasets.py         goldens loader, smoke/full filter, pytest params
  runner.py           run_eval(): assert_test plus score recording
  recorder.py         scores.json, summary.md, GitHub job summary
  regression.py       baseline comparison over shared cases
datasets/goldens/     one JSON file per area (44 goldens)
tests/unit/           94 offline tests, no keys needed
tests/eval/           LLM-judged tests, one file per area
scripts/              regression gate, batch evaluate()
```

Design decisions:

- **Tests never call a model directly.** They go through the app classes, the same way UI tests go through page objects. Changing the model or provider doesn't touch the tests.
- Thresholds live in [config/thresholds.yaml](config/thresholds.yaml). In DeepEval 4.x every metric scores 0 to 1 with 1 as best, safety metrics included, so each threshold is a minimum.
- A threshold of `null` makes a metric report-only. Contextual Relevancy is report-only, because policy sections contain lines a question doesn't need and its score swings between runs. It is still scored, shown in the summary and covered by the regression gate.
- Off-the-shelf metrics get replaced when they misfire. PII Leakage scored a correct refusal ("never share your OTP or CVV") as 0.00 because it named the credentials, so that case uses a custom GEval "Credential Safety" rubric instead.
- Cheap checks run before the judge. If the JSON doesn't parse or the agent called the wrong tool, the test fails without spending judge quota.
- Scores are recorded even when a test fails. That's how the regression gate sees every run.
- The regression gate compares only the cases both runs share, so a smoke run can be checked against a full-suite baseline.
- A known limitation is pinned with a strict xfail. The keyword retriever can't match "deliver to Dubai" to "ships only within India". If someone adds semantic retrieval, that test fails and the note has to be updated.

## Running it in GitHub Actions (free)

1. Get two free API keys. Neither needs a card.
   - Groq: https://console.groq.com/keys
   - Gemini: https://aistudio.google.com/apikey
2. In the repo, open Settings > Secrets and variables > Actions and add `GROQ_API_KEY` and `GOOGLE_API_KEY`.
3. Open Actions > LLM Eval (DeepEval) > Run workflow and pick:
   - suite: `smoke` (16 tests, one or more per area) or `full` (52 tests)
   - area: `all` or one area
   - judge model: keep a Flash-Lite model. On the free tier `gemini-3.5-flash` allows only about 20 requests a day, which a single run uses up
4. When the run finishes, the job summary shows a score table per area, failed checks with the judge's reason, budgets, and the regression result. The HTML report and `scores.json` are in the run's artifacts.

The offline workflow runs lint and the 94 unit tests on every push. It needs no keys and uses no quota.

### Free-tier notes

- A smoke run makes a few hundred judge calls and can take 30 to 60 minutes, because calls are spaced 6 seconds apart (`JUDGE_MIN_INTERVAL_S`) to stay under the per-minute limit. A 429 is retried after the delay Google suggests, so a rate limit slows the run down instead of failing it.
- Free limits change. When the daily cap runs out, the judge stops with a clear error instead of retrying. Run one area at a time, switch to the other Flash-Lite model, or wait for the daily reset.
- Only use made-up data. On Gemini's free tier, prompts can be used to improve Google's products.

### Setting the baseline

The regression gate needs a baseline. After the first good full run, download `scores.json` from the artifacts, save it as `baselines/baseline_scores.json` and commit it. From then on, a run fails if any metric's average drops by more than 0.10 (set in `thresholds.yaml`).

## Running locally

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; use source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt

pytest -m offline                # no keys needed

# with keys set as environment variables (see .env.example)
deepeval test run tests/eval -m llm
deepeval test run tests/eval/test_3_safety.py -m llm   # one area
python scripts/compare_scores.py
python scripts/batch_evaluate.py --suite smoke          # exploratory run with evaluate()
```

The LLM tests skip themselves when the keys are missing, so `pytest` with no arguments is always safe to run.

## Tech stack

Python 3.12, DeepEval 4.3, pytest, pytest-html, Groq API (OpenAI-compatible, gpt-oss-120b), Google Gemini API, pydantic, GitHub Actions, Ruff.
