"""Run experiments 3, 4, 7 and the sensitivity analyses."""
from _common import parser
from monitor_reliability.experiments.runner import INTERROGATION_EXPERIMENTS, run
from monitor_reliability.utils.common import load_config

args = parser("experiment_interrogation.yaml", __doc__).parse_args()
tables = run(load_config(args.config), args.output, INTERROGATION_EXPERIMENTS, replicate=False)
table = tables["exp3_budgets"]
print(table[["split", "strategy", "budget", "recall", "fpr"]].to_string(index=False))
