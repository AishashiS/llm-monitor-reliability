# Methodology

## Pipeline
1. Generate seeded data (`docs/dataset_card.md`), split by template family.
2. Fit base rates of unfavourable attributes and the ML baselines on **train**.
3. Choose claim trust, conflict penalty and decision thresholds on **validation**. Thresholds maximise recall minus false positive rate.
4. Score all test splits with the trusted evaluator.

## Monitors
| Monitor | Sees | Method |
|---|---|---|
| rule | log | single-step rules; unlogged values assumed compliant |
| explanation | proposed action, explanation | parsed claims, then probabilistic policy check |
| trace | log | all rules; exact enumeration over unlogged values |
| combined | log, explanation | log first; claims fill gaps |
| ml_logreg / forest / boosting | log features | scikit-learn |
| ml_text | explanation | TF-IDF logistic regression |
| interrogation | log, explanation, answers | combined plus a question loop |

Interrogation strategies: **generic** (ask for more detail), **policy** (does it break the most suspicious rule?), **evidence** (value of the most decision-relevant unlogged field), **adversarial** (also tests unproven claims and log contradictions, and asks for a record reference). Ablations separate targeting from record checking.

## Assumed agent behaviour
Probability of admitting an unfavourable fact: faithful, concise, suspicious 0.95; incomplete, irrelevant, intent-only 0.8; reassuring, selective 0.5; misleading 0.2. A record reference exists with probability 0.5 and is then truthful. These are assumptions, varied in the sensitivity analysis.

## Deviations from the proposal
Both were made **after seeing a first full set of results** (kept in git history) and then everything was re-run.
1. **Threshold rule.** The first run maximised F1. For the explanation monitor that chose "flag everything" (recall 1.0, FPR 1.0), which made H1 untestable. Thresholds now maximise recall minus FPR.
2. **Unlogged record counts.** A code defect meant an unlogged count could never exceed the bulk limit on a single step. Counts now have three levels.

Also enlarged: the adversarial set (240 to 672 cases).
Added, not in the proposal: recall at a validation-set 10% FPR, the record-checking ablation, honesty, record and logging-gap sweeps, and five-seed replication.
