"""Run experiments 1, 2, 5 and 6."""
from _common import parser
from monitor_reliability.experiments.runner import BASELINE_EXPERIMENTS, run
from monitor_reliability.utils.common import load_config

args = parser("experiment_baselines.yaml", __doc__).parse_args()
tables = run(load_config(args.config), args.output, BASELINE_EXPERIMENTS, replicate=False)
print(tables["exp1_baselines"][["monitor", "recall", "fpr", "f1", "auroc"]].to_string(index=False))
