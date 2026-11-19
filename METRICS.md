# Merchant Ops Copilot: measured metrics

Branch `eval/metrics` (base `c295cd6`). Measured 2026-11-19. Raw output is in [`eval/results/`](eval/results/).

**Environment:** macOS 15.1.1 (M2), Python 3.12.13, `pip install -e . pytest pytest-cov pytest-asyncio`. `DATA_SOURCE=fixtures` (frozen synthetic demo week; no Razorpay account, no network).

| Metric | Value | Dataset | How measured | Command | Caveats |
|---|---|---|---|---|---|
| Guardrail tests | **17/17 pass** | `tests/test_guardrails.py` | pytest | `pytest tests -q --cov=merchant_copilot --cov-report=term` | One `ClosedResourceError` traceback is logged during MCP teardown; it doesn't fail a test |
| Line coverage | **55%** (413/755) | same | pytest-cov | same | `fixture_server.py` shows 0% because it runs as a subprocess (not traced). `cli.py` and `logs.py` are 0%. Best covered: `copilot.py` 92%, `shaping.py` 89%, `graph.py` 82% |

## Not measured (and why)
- **31-case model eval** (`python -m evals.run`): it needs a Groq (or OpenRouter or Gemini) API key. The approved key file (`tactive/.env`) has only an OpenAI key, and this app has no OpenAI provider. On Groq's free tier, a full run uses about 200k tokens, which the README says is a day's free allowance for `gpt-oss-120b`. Once a key is in `.env`, run: `python -m evals.run --models groq:openai/gpt-oss-120b`.
- **README "Smoke set 8/8, 30 Oct 2026":** no result file for it is committed (`evals/results/` holds only `.gitkeep`), so it can't be reproduced from the repo as it stands.
