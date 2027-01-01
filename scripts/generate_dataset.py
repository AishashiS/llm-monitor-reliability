"""Generate the versioned dataset."""
import json
from pathlib import Path

from _common import parser
from monitor_reliability.datasets.generate import DatasetParams, generate, save
from monitor_reliability.utils.common import load_config

args = parser("default.yaml", __doc__).parse_args()
config = load_config(args.config)
params = DatasetParams(seed=config["seed"], **config["dataset"])
print(json.dumps(save(generate(params), params, Path(args.output) / "data" / "generated"), indent=2))
