"""Run every experiment with seed replication, then draw figures."""
from _common import parser
from monitor_reliability.experiments.runner import run
from monitor_reliability.reporting.figures import make_all
from monitor_reliability.utils.common import load_config

args = parser("default.yaml", __doc__).parse_args()
run(load_config(args.config), args.output)
print("figures:", ", ".join(make_all(args.output)))
