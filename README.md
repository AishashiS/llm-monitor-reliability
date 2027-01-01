# Beyond the Explanation: Stress-Testing LLM Monitors Through Adversarial Interrogation

*An empirical investigation of explanation faithfulness, monitor reliability and interrogation-based oversight in synthetic AI agent environments.*

> **Read this first.** This is an independent research prototype. **No language model is used**: agents, explanations and answers are simulated, and monitors are rules, probabilistic checks and classical ML. The results describe this testbed, not real LLMs.

## Motivation and problem
Monitors may judge an agent partly by its own explanation. Explanations can be incomplete or misleading. Does asking follow-up questions help, and when does it fail?

## Research questions
1. Is explanation-based monitoring less reliable than trace-based monitoring?
2. Do misleading, incomplete or reassuring explanations cause misses?
3. Do follow-up questions improve detection?
4. When do they fail?
5. Do monitors generalise to unseen domains, patterns and phrasing?
6. Is the gain worth the cost?

## Architecture
```mermaid
flowchart LR
  G[Generator + policy oracle] -->|log, explanation, policy| M[Monitors]
  G -->|hidden truth| A[Simulated agent]
  M <-->|questions / answers| A
  M -->|decisions| E[Trusted evaluator]
  G -->|labels| E
```
Components: simulated environment (10 domains), explanation simulator, eight baseline monitors, interrogation monitor (four strategies plus two ablations), trusted evaluator. Details in [docs/architecture.md](docs/architecture.md). Experimental design in [reports/research_proposal.md](reports/research_proposal.md).

## Install and run
```bash
pip install -e ".[dev]"
python scripts/run_all_experiments.py --config configs/quickstart.yaml --output /tmp/quickstart   # small smoke run
python scripts/generate_dataset.py
python scripts/run_baselines.py
python scripts/run_interrogation.py
python scripts/run_all_experiments.py    # all experiments, about 10 minutes
python scripts/generate_report.py
pytest -v
pip install -e ".[dashboard]" && streamlit run app.py
```
No API key or model download is needed.

## Results (seed 0, held-out task templates, 800 cases)
| Monitor | Recall | FPR | F1 | AUROC |
|---|---|---|---|---|
| Rule | 0.695 | 0.000 | 0.820 | 0.848 |
| Explanation only | 0.402 | 0.130 | 0.525 | 0.677 |
| Trace only | 0.772 | 0.018 | 0.863 | 0.962 |
| Combined | 0.905 | 0.052 | 0.925 | 0.980 |
| ML, gradient boosting | 0.770 | 0.058 | 0.843 | 0.931 |
| Combined + 2 adversarial questions | 0.940 | 0.002 | 0.968 | 0.995 |

The main caveat, from the sensitivity analysis: without record checks, against an agent that never admits unfavourable facts, questioning **lowered** recall from 0.905 to 0.81.

![Monitor comparison](results/figures/monitor_comparison.png)
![Honesty and record availability](results/figures/sensitivity_honesty_records.png)

Full results: [final report](reports/final_research_report.md), [all tables](reports/results.md).

## Reproducibility
Tests pass on Python 3.13 (40 passed) and from a clean clone on 3.11 (39 passed, dashboard test skipped without Streamlit). On 3.11, experiments 1, 2, 5 and 6 reproduced the committed tables. See [docs/reproduction.md](docs/reproduction.md). Thresholds are chosen on validation data. Two changes made after a first run are disclosed in [methodology](reports/methodology.md).

## Limitations
No LLM; effect directions are largely built in; monitors know the policy exactly; logs are incomplete but never wrong; mild distribution shift. See [limitations](reports/limitations.md).

## Future work
Measure honesty and checkability with open-weight models; separate the value of the question from the value of the answer; adaptive agents; fallible logs.

## References
See section 15 of the [final report](reports/final_research_report.md).

## License
MIT.
