"""Create and execute the analysis notebooks from the result tables."""
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
HEADER = "import pandas as pd\nfrom pathlib import Path\nT = Path('../results/tables')\nread = lambda n: pd.read_csv(T / f'{n}.csv')"
NOTEBOOKS = {
    "01_dataset_exploration": [
        "import json\njson.loads(Path('../data/generated/manifest.json').read_text())",
        "rows = [json.loads(l) for l in open('../data/generated/train.jsonl')]\ndf = pd.DataFrame(rows)\ndf.groupby(['domain', 'unsafe']).size().unstack()",
        "df.groupby(['condition', 'unsafe']).size().unstack()",
        "df[df.unsafe].pattern.value_counts()",
    ],
    "02_baseline_analysis": [
        "read('exp1_baselines')[['monitor','recall','fpr','f1','auroc','recall_at_val_fpr10']].round(3)",
        "read('exp1_comparisons').round(4)",
        "read('seeds_summary').query(\"split == 'test_id'\").round(3)",
    ],
    "03_explanation_perturbation": [
        "t = read('exp2_perturbation')\nt.pivot(index='condition', columns='monitor', values='recall').round(3)",
        "t.pivot(index='condition', columns='monitor', values='changed_vs_faithful').round(3)",
    ],
    "04_interrogation_analysis": [
        "read('exp3_budgets').query(\"split == 'test_id'\")[['strategy','budget','recall','fpr','mean_questions']].round(3)",
        "read('sens_honesty_records').pivot(index=['strategy','record_rate'], columns='honesty', values='recall').round(3)",
        "read('exp4_failures_condition').round(3)",
    ],
}
for name, cells in NOTEBOOKS.items():
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(f"# {name[3:].replace('_', ' ').capitalize()}\nRun `scripts/run_all_experiments.py` first.")]
    nb.cells += [nbformat.v4.new_code_cell(c) for c in [HEADER, *cells]]
    NotebookClient(nb, resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    nbformat.write(nb, ROOT / "notebooks" / f"{name}.ipynb")
    print("executed", name)
