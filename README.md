![AI Quant Researcher — hypothesis generation and statistical validation](figures/research-loop-banner.svg)

# AI Quant Researcher

Claude proposes a trading hypothesis. A critic challenges its premise, a coding agent turns it into positions, and the engine checks whether the signal survives replay, trading costs and repeated testing. Each trial leaves a record in SQLite so the next proposal can use the result.

[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CI](https://github.com/zostaff/ai-quant-researcher/actions/workflows/ci.yml/badge.svg)](https://github.com/zostaff/ai-quant-researcher/actions/workflows/ci.yml)
[![Claude](https://img.shields.io/badge/Claude-Anthropic_SDK-7AD6F8.svg)](https://docs.anthropic.com)

[Run an offline experiment](#quick-start) · [Explore the agents](docs/AGENTS.md) · [Inspect the validation gates](docs/VALIDATION.md) · [Follow @zostaff](https://x.com/zostaff)

## Quick start

Run the multiple-testing experiment on generated data with Python 3.11 or later.

```bash
git clone https://github.com/zostaff/ai-quant-researcher.git
cd ai-quant-researcher
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python examples/05_deflated_sharpe_demo.py
```

The example ranks random strategies by Sharpe ratio, then adjusts for the number of trials. Compare the strongest raw result with the adjusted statistic. To run the repository checks, use `python -m pytest -q`.

## Inside one trial

![Research agent workflow](figures/02_agent_loop.png)

| Stage | Research question | What the engine does |
| --- | --- | --- |
| Hypothesis | What market behavior could produce an edge? | Builds a proposal using observations from earlier trials. |
| Critique | Which assumption breaks first? | Reviews the premise and records a reason when the trial stops. |
| Replay | Would the strategy have held the same positions with less history? | Compares overlapping positions at three historical cutoffs before scoring. |
| Validation | How much evidence remains after costs and repeated trials? | Evaluates the backtest and compares qualified candidates with the survivor set. |

## Run the model-backed loop

Example 06 and the research CLI call the Anthropic API. Copy the environment template, enter your API key in the local file, then export its settings in your shell.

```bash
cp .env.example .env
# Edit .env and set ANTHROPIC_API_KEY before continuing.
set -a
. ./.env
set +a
python -m ai_quant_lab.run --iterations 10 --target 2
```

## Models and research feedback

Claude Sonnet 5.5 proposes hypotheses and implements strategies. Claude Opus 5.5
reviews the premise before any code is generated. A rejected trial stores the
critic’s explanation or the execution error in SQLite. The next proposal sees
a compact observation alongside the prior idea and, when available, its measured Sharpe.
Opening an existing database adds the feedback field automatically.

Before scoring a generated strategy, the loop reruns it on the first quarter,
half and three quarters of the tape. If removing later prices changes any
overlapping position beyond numerical tolerance, the candidate is recorded as
`unstable_positions` and excluded from the backtest. The generator sees the
first mismatch on its next iteration. These sampled checks catch many forms
of lookahead and nondeterminism; passing them does not establish profitability.

Set `AI_QUANT_LAB_MODEL` to run every role with a single model. Set
`AI_QUANT_LAB_CRITIC_MODEL` or `AI_QUANT_LAB_CODE_MODEL` for role-specific overrides.
An explicit agent constructor model takes precedence. Export these variables in the
shell before starting Python. The loop reserves room for three agent calls before
starting a trial; a critic rejection consumes two. Network retries are managed by the SDK.

[Anthropic model catalog](https://platform.claude.com/docs/en/models/overview)

## The core loop

```python
from ai_quant_lab.agents.memory import ResearchMemory
from ai_quant_lab.backtest import BacktestConfig
from ai_quant_lab.orchestrator.loop import LoopConfig, run_research_loop

with ResearchMemory("./memory.db") as memory:
    artifacts, survivors = run_research_loop(
        price_data,
        LoopConfig(
            market_description="Daily bars on a single liquid US equity, 10 years.",
            iterations=50,
            target_survivors=3,
            backtest_config=BacktestConfig(cost_bps=8.0),
        ),
        memory=memory,
    )
```

## Validation notebook

| Question | Experiment | Implementation notes |
| --- | --- | --- |
| How can future data leak into a feature? | [Leakage demo](examples/03_leakage_demo.py) | [Validation methodology](docs/VALIDATION.md) |
| What changes when evaluation moves forward through time? | [Walk-forward example](examples/04_walk_forward.py) | [Correct and incorrect splits](figures/07_walkforward_correct_vs_wrong.png) |
| Can individually distinct signals share the same exposure? | [Portfolio and PCA example](examples/09_cross_sectional_portfolio.py) | [Research architecture](docs/ARCHITECTURE.md) |

![How multiple testing changes a strategy result](figures/04_multiple_testing.png)

## Examples

| File | What it shows | Needs API key? |
|------|---------------|----------------|
| [`01_backtest_basics.py`](examples/01_backtest_basics.py) | Vectorized backtest on synthetic GBM, headline metrics. | No |
| [`02_feature_pipeline.py`](examples/02_feature_pipeline.py) | Building leakage-proof features via FeaturePipeline. | No |
| [`03_leakage_demo.py`](examples/03_leakage_demo.py) | Side-by-side: forward reference, centered rolling, clean. | No |
| [`04_walk_forward.py`](examples/04_walk_forward.py) | Walk-forward on a momentum strategy with diagnostics. | No |
| [`05_deflated_sharpe_demo.py`](examples/05_deflated_sharpe_demo.py) | 1000 random strategies, DSR kills the lucky best. | No |
| [`06_full_research_loop.py`](examples/06_full_research_loop.py) | End-to-end loop: Claude proposes → validates → accepts/rejects. | Yes |
| [`07_cross_sectional_momentum.py`](examples/07_cross_sectional_momentum.py) | Three iterations of cross-sectional momentum, with DSR each step. | No |
| [`08_paper_trading_sim.py`](examples/08_paper_trading_sim.py) | Simulated paper trading with daily diagnostics and a kill switch. | No |
| [`09_cross_sectional_portfolio.py`](examples/09_cross_sectional_portfolio.py) | Long-short basket + PCA gate finds stealthy duplication missed by pairwise corr. | No |

## Docs

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — system design.
- [docs/AGENTS.md](docs/AGENTS.md) — agent prompts and behavior.
- [docs/VALIDATION.md](docs/VALIDATION.md) — statistical methodology.
- [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) — how to extend the system.

## License

MIT. See [LICENSE](LICENSE). Not investment advice. You can lose money trading.
