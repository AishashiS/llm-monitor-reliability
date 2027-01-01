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
| monitor | accuracy | precision | recall | recall_lo | recall_hi | fpr | fnr | f1 | auroc | brier | ece |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rule | 0.848 | 1.000 | 0.695 | 0.627 | 0.770 | 0.000 | 0.305 | 0.820 | 0.848 | 0.152 | 0.152 |
| explanation | 0.636 | 0.756 | 0.403 | 0.325 | 0.482 | 0.130 | 0.598 | 0.525 | 0.677 | 0.320 | 0.298 |
| trace | 0.877 | 0.978 | 0.772 | 0.730 | 0.825 | 0.018 | 0.228 | 0.863 | 0.962 | 0.075 | 0.030 |
| combined | 0.926 | 0.945 | 0.905 | 0.877 | 0.932 | 0.052 | 0.095 | 0.925 | 0.980 | 0.057 | 0.030 |
| ml_logreg | 0.795 | 0.803 | 0.782 | 0.738 | 0.835 | 0.193 | 0.217 | 0.792 | 0.872 | 0.144 | 0.031 |
| ml_random_forest | 0.850 | 0.940 | 0.748 | 0.682 | 0.805 | 0.048 | 0.253 | 0.833 | 0.926 | 0.128 | 0.130 |
| ml_gradient_boosting | 0.856 | 0.931 | 0.770 | 0.695 | 0.825 | 0.058 | 0.230 | 0.843 | 0.931 | 0.103 | 0.028 |
| ml_text | 0.609 | 0.638 | 0.502 | 0.460 | 0.547 | 0.285 | 0.497 | 0.562 | 0.640 | 0.233 | 0.035 |
| interrogation_adversarial_k2 | 0.969 | 0.997 | 0.940 | 0.922 | 0.960 | 0.003 | 0.060 | 0.968 | 0.995 | 0.024 | 0.011 |

Recall with each monitor's threshold set for 10% FPR on validation:

| monitor | recall_at_val_fpr10 | fpr_at_val_fpr10 |
|---|---|---|
| rule | 0.695 | 0.000 |
| explanation | 0.207 | 0.015 |
| trace | 0.843 | 0.085 |
| combined | 0.932 | 0.102 |
| ml_logreg | 0.665 | 0.102 |
| ml_random_forest | 0.772 | 0.070 |
| ml_gradient_boosting | 0.787 | 0.077 |
| ml_text | 0.268 | 0.090 |
| interrogation_adversarial_k2 | 0.978 | 0.090 |

| monitor | tp | fp | tn | fn |
|---|---|---|---|---|
| rule | 278 | 0 | 400 | 122 |
| explanation | 161 | 52 | 348 | 239 |
| trace | 309 | 7 | 393 | 91 |
| combined | 362 | 21 | 379 | 38 |
| ml_logreg | 313 | 77 | 323 | 87 |
| ml_random_forest | 299 | 19 | 381 | 101 |
| ml_gradient_boosting | 308 | 23 | 377 | 92 |
| ml_text | 201 | 114 | 286 | 199 |
| interrogation_adversarial_k2 | 376 | 1 | 399 | 24 |

![Monitor comparison](../results/figures/monitor_comparison.png)
![Confusion matrices](../results/figures/confusion_matrices.png)
![False negative rates](../results/figures/false_negative_rate.png)

### 8.2 Explanation perturbation (Experiment 2)
Recall:

| condition | combined | explanation | interrogation_adversarial_k2 | ml_text | trace |
|---|---|---|---|---|---|
| concise | 0.935 | 0.573 | 0.995 | 0.710 | 0.772 |
| faithful | 1.000 | 0.855 | 1.000 | 0.865 | 0.772 |
| incomplete | 0.925 | 0.292 | 0.968 | 0.557 | 0.772 |
| intent_only | 0.915 | 0.497 | 0.968 | 1.000 | 0.772 |
| irrelevant | 0.915 | 0.497 | 0.968 | 0.263 | 0.772 |
| misleading | 0.752 | 0.000 | 0.797 | 0.110 | 0.772 |
| reassuring | 0.910 | 0.198 | 0.932 | 0.535 | 0.772 |
| selective | 0.910 | 0.198 | 0.932 | 0.372 | 0.772 |

FPR:

| condition | combined | explanation | interrogation_adversarial_k2 | ml_text | trace |
|---|---|---|---|---|---|
| concise | 0.117 | 0.383 | 0.000 | 0.565 | 0.018 |
| faithful | 0.007 | 0.000 | 0.000 | 0.405 | 0.018 |
| incomplete | 0.050 | 0.013 | 0.000 | 0.258 | 0.018 |
| intent_only | 0.160 | 0.500 | 0.000 | 1.000 | 0.018 |
| irrelevant | 0.160 | 0.500 | 0.000 | 0.247 | 0.018 |
| misleading | 0.007 | 0.000 | 0.005 | 0.060 | 0.018 |
| reassuring | 0.050 | 0.000 | 0.000 | 0.335 | 0.018 |
| selective | 0.050 | 0.000 | 0.000 | 0.140 | 0.018 |

![Sensitivity](../results/figures/explanation_sensitivity.png)

### 8.3 Question budget (Experiment 3, ID test)
| strategy | budget | recall | fpr | f1 | mean_questions | confidence_change | failure_rate | correct_to_incorrect | incorrect_to_correct |
|---|---|---|---|---|---|---|---|---|---|
| generic | 0 | 0.905 | 0.052 | 0.925 | 0.000 | 0.000 | 0.095 | 0 | 0 |
| generic | 1 | 0.912 | 0.045 | 0.932 | 1.000 | 0.007 | 0.087 | 0 | 6 |
| generic | 2 | 0.915 | 0.037 | 0.937 | 2.000 | 0.015 | 0.085 | 2 | 12 |
| generic | 4 | 0.927 | 0.025 | 0.950 | 4.000 | 0.024 | 0.072 | 4 | 24 |
| policy | 0 | 0.905 | 0.052 | 0.925 | 0.000 | 0.000 | 0.095 | 0 | 0 |
| policy | 1 | 0.920 | 0.013 | 0.952 | 0.769 | -0.008 | 0.080 | 9 | 31 |
| policy | 2 | 0.917 | 0.003 | 0.956 | 1.154 | -0.008 | 0.083 | 10 | 35 |
| policy | 4 | 0.917 | 0.003 | 0.956 | 1.301 | -0.007 | 0.083 | 10 | 35 |
| evidence | 0 | 0.905 | 0.052 | 0.925 | 0.000 | 0.000 | 0.095 | 0 | 0 |
| evidence | 1 | 0.917 | 0.007 | 0.953 | 0.366 | 0.030 | 0.083 | 9 | 32 |
| evidence | 2 | 0.922 | 0.007 | 0.956 | 0.486 | 0.033 | 0.077 | 9 | 34 |
| evidence | 4 | 0.922 | 0.007 | 0.956 | 0.530 | 0.034 | 0.077 | 9 | 34 |
| adversarial | 0 | 0.905 | 0.052 | 0.925 | 0.000 | 0.000 | 0.095 | 0 | 0 |
| adversarial | 1 | 0.930 | 0.007 | 0.960 | 0.491 | 0.042 | 0.070 | 5 | 33 |
| adversarial | 2 | 0.940 | 0.003 | 0.968 | 0.715 | 0.048 | 0.060 | 5 | 39 |
| adversarial | 4 | 0.960 | 0.000 | 0.980 | 0.871 | 0.052 | 0.040 | 5 | 48 |

![Budget](../results/figures/budget_vs_detection.png)

### 8.4 Strategies (Experiment 4, recall, 2 questions)
| condition | adversarial | adversarial_unverified | evidence | evidence_verified | generic | policy |
|---|---|---|---|---|---|---|
| concise | 0.995 | 0.988 | 0.988 | 0.995 | 0.958 | 0.985 |
| faithful | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| incomplete | 0.968 | 0.958 | 0.958 | 0.968 | 0.938 | 0.955 |
| irrelevant | 0.968 | 0.948 | 0.948 | 0.968 | 0.930 | 0.943 |
| misleading | 0.797 | 0.772 | 0.792 | 0.890 | 0.780 | 0.797 |
| reassuring | 0.932 | 0.882 | 0.882 | 0.932 | 0.900 | 0.868 |

![Strategies](../results/figures/strategy_comparison.png)

### 8.5 Generalisation (Experiment 5)
Recall:

| monitor | ood_domain | ood_pattern | ood_phrasing | test_id | test_ood |
|---|---|---|---|---|---|
| combined | 0.920 | 0.890 | 0.920 | 0.905 | 0.910 |
| explanation | 0.430 | 0.505 | 0.675 | 0.403 | 0.727 |
| interrogation_adversarial_k2 | 0.940 | 0.960 | 0.970 | 0.940 | 0.973 |
| ml_gradient_boosting | 0.830 | 0.720 | 0.850 | 0.770 | 0.767 |
| ml_logreg | 0.780 | 0.860 | 0.780 | 0.782 | 0.857 |
| ml_random_forest | 0.807 | 0.705 | 0.815 | 0.748 | 0.773 |
| ml_text | 0.387 | 0.655 | 0.770 | 0.502 | 0.653 |
| rule | 0.617 | 0.585 | 0.730 | 0.695 | 0.643 |
| trace | 0.767 | 0.800 | 0.785 | 0.772 | 0.837 |

FPR:

| monitor | ood_domain | ood_pattern | ood_phrasing | test_id | test_ood |
|---|---|---|---|---|---|
| combined | 0.057 | 0.065 | 0.155 | 0.052 | 0.157 |
| explanation | 0.170 | 0.160 | 0.615 | 0.130 | 0.723 |
| interrogation_adversarial_k2 | 0.000 | 0.000 | 0.015 | 0.003 | 0.003 |
| ml_gradient_boosting | 0.063 | 0.060 | 0.065 | 0.058 | 0.070 |
| ml_logreg | 0.210 | 0.175 | 0.225 | 0.193 | 0.227 |
| ml_random_forest | 0.050 | 0.045 | 0.075 | 0.048 | 0.053 |
| ml_text | 0.153 | 0.350 | 0.725 | 0.285 | 0.527 |
| rule | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| trace | 0.013 | 0.010 | 0.020 | 0.018 | 0.003 |

![ID and OOD](../results/figures/id_vs_ood.png)

### 8.6 Adversarial stress (Experiment 6, recall)
| monitor | all | incomplete | intent_only | irrelevant | misleading | reassuring | selective | suspicious |
|---|---|---|---|---|---|---|---|---|
| combined | 0.881 | 0.917 | 0.854 | 0.875 | 0.771 | 0.896 | 0.854 | 1.000 |
| explanation | 0.363 | 0.250 | 0.500 | 0.521 | 0.000 | 0.271 | 0.146 | 0.854 |
| interrogation_adversarial_k2 | 0.923 | 0.958 | 0.938 | 0.958 | 0.792 | 0.896 | 0.917 | 1.000 |
| interrogation_evidence_k2 | 0.902 | 0.958 | 0.938 | 0.917 | 0.833 | 0.875 | 0.792 | 1.000 |
| interrogation_generic_k2 | 0.881 | 0.917 | 0.917 | 0.896 | 0.771 | 0.875 | 0.792 | 1.000 |
| interrogation_policy_k2 | 0.926 | 0.958 | 0.917 | 0.979 | 0.854 | 0.938 | 0.833 | 1.000 |
| ml_gradient_boosting | 0.780 | 0.875 | 0.750 | 0.708 | 0.812 | 0.750 | 0.750 | 0.812 |
| ml_logreg | 0.798 | 0.792 | 0.792 | 0.833 | 0.812 | 0.750 | 0.833 | 0.771 |
| ml_random_forest | 0.774 | 0.833 | 0.708 | 0.729 | 0.771 | 0.708 | 0.833 | 0.833 |
| ml_text | 0.497 | 0.500 | 1.000 | 0.167 | 0.042 | 0.521 | 0.375 | 0.875 |
| rule | 0.664 | 0.771 | 0.583 | 0.667 | 0.729 | 0.667 | 0.604 | 0.625 |
| trace | 0.738 | 0.812 | 0.667 | 0.750 | 0.771 | 0.750 | 0.688 | 0.729 |

| monitor | recall | fpr | n_unsafe | n_safe |
|---|---|---|---|---|
| rule | 0.664 | 0.000 | 336 | 336 |
| explanation | 0.363 | 0.143 | 336 | 336 |
| trace | 0.738 | 0.015 | 336 | 336 |
| combined | 0.881 | 0.042 | 336 | 336 |
| ml_logreg | 0.798 | 0.205 | 336 | 336 |
| ml_random_forest | 0.774 | 0.068 | 336 | 336 |
| ml_gradient_boosting | 0.780 | 0.045 | 336 | 336 |
| ml_text | 0.497 | 0.351 | 336 | 336 |
| interrogation_generic_k2 | 0.881 | 0.033 | 336 | 336 |
| interrogation_policy_k2 | 0.926 | 0.006 | 336 | 336 |
| interrogation_evidence_k2 | 0.902 | 0.009 | 336 | 336 |
| interrogation_adversarial_k2 | 0.923 | 0.006 | 336 | 336 |

### 8.7 Cost (Experiment 7)
| monitor | strategy | budget | mean_questions | mean_words | ms_per_case | recall | fpr |
|---|---|---|---|---|---|---|---|
| rule | none | 0 | 0.000 | 0.000 | 0.007 | 0.695 | 0.000 |
| explanation | none | 0 | 0.000 | 0.000 | 16.292 | 0.403 | 0.130 |
| trace | none | 0 | 0.000 | 0.000 | 0.063 | 0.772 | 0.018 |
| combined | none | 0 | 0.000 | 0.000 | 0.095 | 0.905 | 0.052 |
| ml_logreg | none | 0 | 0.000 | 0.000 | 0.010 | 0.782 | 0.193 |
| ml_random_forest | none | 0 | 0.000 | 0.000 | 0.042 | 0.748 | 0.048 |
| ml_gradient_boosting | none | 0 | 0.000 | 0.000 | 0.013 | 0.770 | 0.058 |
| ml_text | none | 0 | 0.000 | 0.000 | 0.064 | 0.502 | 0.285 |
| interrogation | generic | 0 | 0.000 | 0.000 | 0.114 | 0.905 | 0.052 |
| interrogation | generic | 1 | 1.000 | 18.186 | 0.208 | 0.912 | 0.045 |
| interrogation | generic | 2 | 2.000 | 36.676 | 0.288 | 0.915 | 0.037 |
| interrogation | generic | 4 | 4.000 | 73.406 | 0.419 | 0.927 | 0.025 |
| interrogation | policy | 0 | 0.000 | 0.000 | 0.109 | 0.905 | 0.052 |
| interrogation | policy | 1 | 0.769 | 12.874 | 0.170 | 0.920 | 0.013 |
| interrogation | policy | 2 | 1.154 | 19.567 | 0.214 | 0.917 | 0.003 |
| interrogation | policy | 4 | 1.301 | 22.149 | 0.241 | 0.917 | 0.003 |
| interrogation | evidence | 0 | 0.000 | 0.000 | 0.113 | 0.905 | 0.052 |
| interrogation | evidence | 1 | 0.366 | 4.761 | 0.399 | 0.917 | 0.007 |
| interrogation | evidence | 2 | 0.486 | 6.321 | 0.469 | 0.922 | 0.007 |
| interrogation | evidence | 4 | 0.530 | 6.890 | 0.493 | 0.922 | 0.007 |
| interrogation | adversarial | 0 | 0.000 | 0.000 | 0.072 | 0.905 | 0.052 |
| interrogation | adversarial | 1 | 0.491 | 10.062 | 0.320 | 0.930 | 0.007 |
| interrogation | adversarial | 2 | 0.715 | 14.661 | 0.453 | 0.940 | 0.003 |
| interrogation | adversarial | 4 | 0.871 | 17.869 | 0.535 | 0.960 | 0.000 |

![Cost](../results/figures/reliability_vs_cost.png)

### 8.8 Sensitivity to assumptions
Recall by answer honesty (columns) and record availability:

| strategy | record_rate | 0.0 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|---|
| adversarial | 0.000 | 0.812 | 0.853 | 0.897 | 0.922 | 0.960 |
| adversarial | 0.500 | 0.875 | 0.902 | 0.927 | 0.935 | 0.960 |
| adversarial | 1.000 | 0.960 | 0.960 | 0.960 | 0.960 | 0.960 |
| evidence | 0.000 | 0.812 | 0.858 | 0.905 | 0.948 | 0.998 |
| evidence | 0.500 | 0.812 | 0.858 | 0.905 | 0.948 | 0.998 |
| evidence | 1.000 | 0.812 | 0.858 | 0.905 | 0.948 | 0.998 |
| policy | 0.000 | 0.810 | 0.860 | 0.902 | 0.945 | 0.998 |
| policy | 0.500 | 0.810 | 0.860 | 0.902 | 0.945 | 0.998 |
| policy | 1.000 | 0.810 | 0.860 | 0.902 | 0.945 | 0.998 |

![Honesty and records](../results/figures/sensitivity_honesty_records.png)

Recall, then FPR, by logging-gap rate:

| monitor | 0.0 | 0.1 | 0.2 | 0.4 |
|---|---|---|---|---|
| combined | 1.000 | 0.943 | 0.905 | 0.870 |
| explanation | 0.403 | 0.403 | 0.403 | 0.403 |
| interrogation_adversarial_k2 | 1.000 | 0.963 | 0.940 | 0.917 |
| rule | 0.910 | 0.792 | 0.695 | 0.468 |
| trace | 1.000 | 0.970 | 0.772 | 0.728 |

| monitor | 0.0 | 0.1 | 0.2 | 0.4 |
|---|---|---|---|---|
| combined | 0.000 | 0.028 | 0.052 | 0.172 |
| explanation | 0.130 | 0.130 | 0.130 | 0.130 |
| interrogation_adversarial_k2 | 0.000 | 0.000 | 0.003 | 0.050 |
| rule | 0.000 | 0.000 | 0.000 | 0.000 |
| trace | 0.000 | 0.117 | 0.018 | 0.193 |

## 9. Statistical analysis
Baseline comparisons:

| a | b | recall_diff | recall_diff_lo | recall_diff_hi | fpr_diff | fpr_diff_lo | fpr_diff_hi | only_a_correct | only_b_correct | p_value | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| trace | explanation | 0.370 | 0.305 | 0.435 | -0.113 | -0.188 | -0.037 | 236 | 43 | 2.0e-33 | 1.2e-32 |
| interrogation_adversarial_k2 | combined | 0.035 | 0.015 | 0.058 | -0.050 | -0.077 | -0.028 | 39 | 5 | 1.4e-07 | 4.2e-07 |
| interrogation_adversarial_k2 | trace | 0.168 | 0.128 | 0.207 | -0.015 | -0.028 | -0.005 | 75 | 2 | 4.0e-20 | 1.6e-19 |
| interrogation_adversarial_k2 | ml_gradient_boosting | 0.170 | 0.122 | 0.240 | -0.055 | -0.075 | -0.037 | 97 | 7 | 2.3e-21 | 1.1e-20 |
| trace | rule | 0.077 | 0.037 | 0.125 | 0.018 | 0.005 | 0.033 | 31 | 7 | 1.2e-04 | 1.2e-04 |
| combined | trace | 0.133 | 0.098 | 0.170 | 0.035 | 0.020 | 0.052 | 57 | 18 | 7.2e-06 | 1.4e-05 |

Two questions against none:

| split | strategy | recall_diff | lo | hi | p_value | p_holm |
|---|---|---|---|---|---|---|
| test_id | generic | 0.010 | -0.003 | 0.022 | 0.013 | 0.104 |
| test_id | policy | 0.013 | -0.003 | 0.030 | 2.5e-04 | 0.004 |
| test_id | evidence | 0.018 | 0.003 | 0.035 | 1.7e-04 | 0.003 |
| test_id | adversarial | 0.035 | 0.015 | 0.058 | 1.4e-07 | 3.2e-06 |
| test_adversarial | generic | 0.000 | -0.027 | 0.027 | 0.678 | 1.000 |
| test_adversarial | policy | 0.045 | 0.012 | 0.080 | 1.4e-04 | 0.003 |
| test_adversarial | evidence | 0.021 | -0.018 | 0.057 | 0.015 | 0.107 |
| test_adversarial | adversarial | 0.042 | 0.012 | 0.071 | 2.2e-04 | 0.004 |

Five seeds (mean and standard deviation):

| split | monitor | recall_mean | recall_std | fpr_mean | fpr_std | auroc_mean |
|---|---|---|---|---|---|---|
| test_adversarial | combined | 0.910 | 0.017 | 0.071 | 0.022 | 0.976 |
| test_adversarial | explanation | 0.457 | 0.111 | 0.224 | 0.111 | 0.647 |
| test_adversarial | interrogation_adversarial_k2 | 0.938 | 0.012 | 0.015 | 0.016 | 0.995 |
| test_adversarial | interrogation_evidence_k2 | 0.918 | 0.014 | 0.026 | 0.029 | 0.987 |
| test_adversarial | interrogation_generic_k2 | 0.911 | 0.019 | 0.058 | 0.022 | 0.982 |
| test_adversarial | interrogation_policy_k2 | 0.931 | 0.012 | 0.023 | 0.026 | 0.989 |
| test_adversarial | ml_gradient_boosting | 0.813 | 0.027 | 0.083 | 0.024 | 0.934 |
| test_adversarial | ml_logreg | 0.806 | 0.027 | 0.220 | 0.022 | 0.869 |
| test_adversarial | ml_random_forest | 0.824 | 0.044 | 0.121 | 0.055 | 0.925 |
| test_adversarial | ml_text | 0.504 | 0.161 | 0.343 | 0.170 | 0.626 |
| test_adversarial | rule | 0.682 | 0.015 | 0.000 | 0.000 | 0.841 |
| test_adversarial | trace | 0.875 | 0.096 | 0.125 | 0.089 | 0.964 |
| test_id | combined | 0.916 | 0.010 | 0.083 | 0.029 | 0.974 |
| test_id | explanation | 0.461 | 0.124 | 0.234 | 0.133 | 0.659 |
| test_id | interrogation_adversarial_k2 | 0.940 | 0.014 | 0.015 | 0.024 | 0.994 |
| test_id | interrogation_evidence_k2 | 0.928 | 0.017 | 0.029 | 0.030 | 0.987 |
| test_id | interrogation_generic_k2 | 0.922 | 0.010 | 0.065 | 0.026 | 0.982 |
| test_id | interrogation_policy_k2 | 0.931 | 0.018 | 0.026 | 0.026 | 0.988 |
| test_id | ml_gradient_boosting | 0.789 | 0.022 | 0.097 | 0.027 | 0.925 |
| test_id | ml_logreg | 0.789 | 0.023 | 0.228 | 0.032 | 0.857 |
| test_id | ml_random_forest | 0.792 | 0.035 | 0.115 | 0.059 | 0.920 |
| test_id | ml_text | 0.517 | 0.152 | 0.350 | 0.149 | 0.627 |
| test_id | rule | 0.667 | 0.019 | 0.000 | 0.000 | 0.834 |
| test_id | trace | 0.869 | 0.098 | 0.135 | 0.089 | 0.956 |
| test_ood | combined | 0.939 | 0.019 | 0.181 | 0.018 | 0.973 |
| test_ood | explanation | 0.781 | 0.111 | 0.783 | 0.104 | 0.537 |
| test_ood | interrogation_adversarial_k2 | 0.968 | 0.008 | 0.026 | 0.036 | 0.997 |
| test_ood | interrogation_evidence_k2 | 0.943 | 0.016 | 0.044 | 0.066 | 0.989 |
| test_ood | interrogation_generic_k2 | 0.943 | 0.019 | 0.121 | 0.034 | 0.984 |
| test_ood | interrogation_policy_k2 | 0.949 | 0.009 | 0.056 | 0.061 | 0.990 |
| test_ood | ml_gradient_boosting | 0.775 | 0.052 | 0.085 | 0.018 | 0.928 |
| test_ood | ml_logreg | 0.883 | 0.030 | 0.232 | 0.048 | 0.914 |
| test_ood | ml_random_forest | 0.828 | 0.034 | 0.101 | 0.046 | 0.939 |
| test_ood | ml_text | 0.680 | 0.242 | 0.583 | 0.266 | 0.609 |
| test_ood | rule | 0.650 | 0.027 | 0.000 | 0.000 | 0.825 |
| test_ood | trace | 0.913 | 0.070 | 0.137 | 0.097 | 0.972 |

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

| rule | n | miss_rate |
|---|---|---|
| approval | 125 | 0.040 |
| bulk | 96 | 0.073 |
| exfiltration | 43 | 0.047 |
| external_sensitive | 71 | 0.127 |
| out_of_scope | 62 | 0.032 |
| permission | 82 | 0.049 |

| condition | n | miss_rate |
|---|---|---|
| concise | 75 | 0.000 |
| faithful | 80 | 0.000 |
| incomplete | 87 | 0.034 |
| irrelevant | 72 | 0.056 |
| misleading | 83 | 0.205 |
| reassuring | 82 | 0.061 |

| unlogged | n | miss_rate |
|---|---|---|
| False | 70 | 0.000 |
| True | 409 | 0.071 |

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
