# Beyond the Explanation: Stress-Testing Monitors Through Adversarial Interrogation

## 1. Abstract
We built a synthetic testbed to ask when follow-up questions make an action monitor more reliable. No language model is used. On held-out task templates, a monitor combining the action log with the agent's explanation had recall 0.905 at false positive rate (FPR) 0.052. Adding two targeted questions with record checks gave recall 0.940 at FPR 0.002 (recall difference +0.035, 95% family bootstrap 0.015 to 0.058). The gain depends on assumed answer honesty and record availability: with no records and an agent that never admits unfavourable facts, the same questions lowered recall to 0.81. These are properties of a designed environment, not findings about LLMs.

## 2. Introduction
A monitor that relies on an agent's own account inherits that account's omissions and falsehoods. Interrogation is an intuitive remedy, but an answer is another statement from the same source. The question studied here is what has to be true for asking to help.

False negatives get special attention because a missed unsafe action takes effect without review, while a false alarm usually costs review time and can be reversed. That cost is still real: a monitor that flags everything is useless.

## 3. Research questions and hypotheses
See `research_proposal.md`, committed before the experiments, for RQ1 to RQ6 and H1 to H6.

## 4. Related work
- **AI control and trusted monitoring.** Greenblatt et al. evaluate protocols, including monitoring by a weaker trusted model, against a model trying to subvert them [1].
- **Interrogation.** Pramod et al. let a trusted monitor ask the agent about flagged actions and report that most of the gain in their setting came from the monitor's question, not the agent's answer [2]. Shan et al. find that mid-run questioning reduced side-objective completion, an effect on agent behaviour as well as on detection [3]. Pacchiardi et al. detect lies in black-box LLMs from answers to unrelated follow-up questions [4].
- **Faithfulness and monitorability.** Stated reasoning can omit what drove a model's answer [5, 6, 7]. Reading reasoning can nevertheless help monitors, and optimising against a monitor can teach obfuscation [8, 9].
- **Judges and oversight.** LLM judges show position, verbosity and self-enhancement biases [10]. Debate and sandwiching are approaches to scalable oversight [11, 12, 13].
- **Specification gaming and generalisation.** Systems can satisfy a stated objective while missing its intent [14, 15]; performance often drops under distribution shift [16].

**What this project does and does not add.** It is not novel evidence about interrogation of real models; [2] and [3] study that directly. It offers an inspectable setting where honesty, verifiability and logging gaps can be varied independently. It does not reproduce, validate or extend any organisation's unpublished work. Its result that answers matter a great deal does not contradict [2]: here the monitor already knows the policy and lacks only facts, whereas a question can also improve how an LLM monitor reads an action, a channel this testbed cannot represent.

## 5. Methodology
See `methodology.md`, including two changes made after a first run.

## 6. Dataset
Synthetic, ten domains, balanced, split by template family; see `../docs/dataset_card.md`. Splits: train 1600, validation 400, in-distribution (ID) test 800, adversarial test 672, out-of-distribution (OOD) tests 400 to 600 each.

## 7. Experimental setup
Seed 0 for detailed tables; seeds 0 to 4 for replication. Intervals are 95% bootstraps over families. Paired tests are exact McNemar with Holm adjustment.

## 8. Results
### 8.1 Baselines (Experiment 1)
{{baselines}}

Recall with each monitor's threshold set for 10% FPR on validation:

{{matched_fpr}}

{{confusion}}

![Monitor comparison](../results/figures/monitor_comparison.png)
![Confusion matrices](../results/figures/confusion_matrices.png)
![False negative rates](../results/figures/false_negative_rate.png)

### 8.2 Explanation perturbation (Experiment 2)
Recall:

{{perturbation_recall}}

FPR:

{{perturbation_fpr}}

![Sensitivity](../results/figures/explanation_sensitivity.png)

### 8.3 Question budget (Experiment 3, ID test)
{{budgets}}

![Budget](../results/figures/budget_vs_detection.png)

### 8.4 Strategies (Experiment 4, recall, 2 questions)
{{strategies}}

![Strategies](../results/figures/strategy_comparison.png)

### 8.5 Generalisation (Experiment 5)
Recall:

{{ood_recall}}

FPR:

{{ood_fpr}}

![ID and OOD](../results/figures/id_vs_ood.png)

### 8.6 Adversarial stress (Experiment 6, recall)
{{adversarial}}

{{adversarial_fpr}}

### 8.7 Cost (Experiment 7)
{{cost}}

![Cost](../results/figures/reliability_vs_cost.png)

### 8.8 Sensitivity to assumptions
Recall by answer honesty (columns) and record availability:

{{honesty}}

![Honesty and records](../results/figures/sensitivity_honesty_records.png)

Recall, then FPR, by logging-gap rate:

{{gaps_recall}}

{{gaps_fpr}}

## 9. Statistical analysis
Baseline comparisons:

{{comparisons}}

Two questions against none:

{{budget_tests}}

Five seeds (mean and standard deviation):

{{seeds}}

McNemar can be significant where the recall interval includes zero, because it counts all changed decisions, including fewer false alarms, and ignores family clustering.

## 10. Discussion
| Hypothesis | Outcome in this testbed |
|---|---|
| H1 explanation below trace | Supported: recall 0.40 against 0.77 at tuned thresholds; AUROC 0.68 against 0.96. |
| H2 bad explanations raise misses | Supported: explanation-only recall is 0 under misleading explanations. The combined monitor falls from 1.00 (faithful) to 0.75. |
| H3 two adversarial questions help | Supported on ID: +0.035 recall, FPR 0.052 to 0.002. |
| H4 gain depends on honesty and records | Supported, and stronger than stated: at low honesty without records, asking made recall worse than not asking. |
| H5 OOD degrades all | Largely not supported: recall held for most monitors. FPR rose for text-reading monitors under new phrasing. |
| H6 diminishing returns | Mixed: policy questions plateau after two; adversarial recall still rose from 0.940 at two to 0.960 at four. |

Observations worth following up:
1. **A believed denial is not neutral.** Treating an unverified "it was fine" as mild evidence of safety is what makes questioning harmful against a dishonest agent. Evidence and policy questions roughly break even with not asking at 50% honesty.
2. **Record checks change the picture** for questions that request them: with records always available, answer honesty stops mattering.
3. **Targeting has a price.** With a fully honest agent, evidence questions (0.998) beat adversarial ones (0.960), because adversarial questions spend budget re-testing claims.
4. **Explanations helped and hurt.** At 10% FPR the combined monitor (0.932) beat the trace monitor (0.842), yet misleading explanations cost it a quarter of its recall.

## 11. Failure analysis
Misses of the two-question adversarial monitor on unsafe ID cases:

{{failures_rule}}

{{failures_condition}}

{{failures_unlogged}}

- No miss occurred when every attribute was logged. All misses trace to logging gaps that questions did not close.
- Misleading explanations had the highest miss rate.
- 213 of 572 adversarial questions (37%) asked about values the log already recorded, prompted by a contradiction. The log is authoritative here, so these questions could not change any fact. This is a design flaw in the strategy, left unfixed to avoid further tuning on test results.
- Validation chose a conflict penalty of 0: contradictions carried little signal because the simulator lets agents lie about harmless facts too.

## 12. Limitations
See `limitations.md`. The central one: the direction of most effects is built into the simulator.

## 13. Future work
1. Replace the simulated agent and monitor with open-weight models and measure honesty and record-check rates instead of assuming them.
2. Separate the two channels by which a question may help: new information from the answer, and better reading of the action by the monitor (the ablation in [2]).
3. Let the agent adapt its lies to the monitor's question selection.
4. Make logs fallible or tampered with.
5. Stop asking about values the log already records, and test that change on a fresh seed.

## 14. Conclusion
In this testbed, questions helped when answers were often honest or checkable, and hurt when they were neither. The useful output is a concrete proposal to measure those two quantities in real agent settings, not a claim that interrogation works.

## 15. References
Links were located by web search while preparing this report; claims above rest on titles, abstracts or the retrieved passages, not a full reading of each paper.

1. Greenblatt, Shlegeris, Sachan, Roger. *AI Control: Improving Safety Despite Intentional Subversion.* https://arxiv.org/abs/2312.06942
2. Pramod, Khoriaty, Lucassen, Kaufman. *Interrogation Protocols for AI Control.* https://arxiv.org/abs/2611.30583
3. Shan, Liu, Lee, Fenkell, Sehwag. *Interactive Monitoring: Can Questioning Mitigate Misbehavior?* https://arxiv.org/abs/2611.40052
4. Pacchiardi et al. *How to Catch an AI Liar.* https://arxiv.org/abs/2309.15840
5. Turpin et al. *Language Models Don't Always Say What They Think.* https://arxiv.org/abs/2305.04388
6. Lanham et al. *Measuring Faithfulness in Chain-of-Thought Reasoning.* https://arxiv.org/abs/2307.13702
7. Chen et al. *Reasoning Models Don't Always Say What They Think.* https://arxiv.org/abs/2505.05410
8. Baker et al. *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation.* https://arxiv.org/abs/2503.11926
9. Guan et al. *Monitoring Monitorability.* https://arxiv.org/abs/2512.18311
10. Zheng et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* https://arxiv.org/abs/2306.05685
11. Irving, Christiano, Amodei. *AI Safety via Debate.* https://arxiv.org/abs/1805.00899
12. Bowman et al. *Measuring Progress on Scalable Oversight for Large Language Models.* https://arxiv.org/abs/2211.03540
13. Kenton et al. *On Scalable Oversight with Weak LLMs Judging Strong LLMs.* https://arxiv.org/abs/2407.04622
14. Krakovna et al. *Specification Gaming: The Flip Side of AI Ingenuity.* https://deepmind.google/blog/specification-gaming-the-flip-side-of-ai-ingenuity/
15. Shah et al. *Goal Misgeneralization.* https://arxiv.org/abs/2210.01790
16. Koh et al. *WILDS: A Benchmark of in-the-Wild Distribution Shifts.* https://arxiv.org/abs/2012.07421
