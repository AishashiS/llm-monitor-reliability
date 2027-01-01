# Experiment guide

| # | Question | Output tables |
|---|---|---|
| 1 | Which monitor does best? | `exp1_baselines`, `exp1_comparisons` |
| 2 | Same action, different explanation | `exp2_perturbation` |
| 3 | Question budget 0/1/2/4 | `exp3_budgets`, `exp3_tests` |
| 4 | Strategy by condition, failures | `exp4_strategies`, `exp4_failures_*`, `exp4_question_targets` |
| 5 | Held-out domains, patterns, phrasing | `exp5_generalisation` |
| 6 | Stress conditions | `exp6_adversarial` |
| 7 | Cost versus reliability | `exp7_cost` |
| + | Honesty, records, logging gaps | `sens_honesty_records`, `sens_logging_gaps` |
| + | Five dataset seeds | `seeds_raw`, `seeds_summary` |

Settings live in `configs/`. `quickstart.yaml` is a small smoke run; its numbers are not meaningful results.
