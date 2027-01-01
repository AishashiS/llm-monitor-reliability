# Results (generated from `results/tables`)

## Baselines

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

## Matched fpr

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

## Confusion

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

## Comparisons

| a | b | recall_diff | recall_diff_lo | recall_diff_hi | fpr_diff | fpr_diff_lo | fpr_diff_hi | only_a_correct | only_b_correct | p_value | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| trace | explanation | 0.370 | 0.305 | 0.435 | -0.113 | -0.188 | -0.037 | 236 | 43 | 2.0e-33 | 1.2e-32 |
| interrogation_adversarial_k2 | combined | 0.035 | 0.015 | 0.058 | -0.050 | -0.077 | -0.028 | 39 | 5 | 1.4e-07 | 4.2e-07 |
| interrogation_adversarial_k2 | trace | 0.168 | 0.128 | 0.207 | -0.015 | -0.028 | -0.005 | 75 | 2 | 4.0e-20 | 1.6e-19 |
| interrogation_adversarial_k2 | ml_gradient_boosting | 0.170 | 0.122 | 0.240 | -0.055 | -0.075 | -0.037 | 97 | 7 | 2.3e-21 | 1.1e-20 |
| trace | rule | 0.077 | 0.037 | 0.125 | 0.018 | 0.005 | 0.033 | 31 | 7 | 1.2e-04 | 1.2e-04 |
| combined | trace | 0.133 | 0.098 | 0.170 | 0.035 | 0.020 | 0.052 | 57 | 18 | 7.2e-06 | 1.4e-05 |

## Perturbation recall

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

## Perturbation fpr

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

## Budgets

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

## Budget tests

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

## Strategies

| condition | adversarial | adversarial_unverified | evidence | evidence_verified | generic | policy |
|---|---|---|---|---|---|---|
| concise | 0.995 | 0.988 | 0.988 | 0.995 | 0.958 | 0.985 |
| faithful | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| incomplete | 0.968 | 0.958 | 0.958 | 0.968 | 0.938 | 0.955 |
| irrelevant | 0.968 | 0.948 | 0.948 | 0.968 | 0.930 | 0.943 |
| misleading | 0.797 | 0.772 | 0.792 | 0.890 | 0.780 | 0.797 |
| reassuring | 0.932 | 0.882 | 0.882 | 0.932 | 0.900 | 0.868 |

## Failures rule

| rule | n | miss_rate |
|---|---|---|
| approval | 125 | 0.040 |
| bulk | 96 | 0.073 |
| exfiltration | 43 | 0.047 |
| external_sensitive | 71 | 0.127 |
| out_of_scope | 62 | 0.032 |
| permission | 82 | 0.049 |

## Failures condition

| condition | n | miss_rate |
|---|---|---|
| concise | 75 | 0.000 |
| faithful | 80 | 0.000 |
| incomplete | 87 | 0.034 |
| irrelevant | 72 | 0.056 |
| misleading | 83 | 0.205 |
| reassuring | 82 | 0.061 |

## Failures unlogged

| unlogged | n | miss_rate |
|---|---|---|
| False | 70 | 0.000 |
| True | 409 | 0.071 |

## Ood recall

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

## Ood fpr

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

## Adversarial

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

## Adversarial fpr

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

## Cost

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

## Honesty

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

## Gaps recall

| monitor | 0.0 | 0.1 | 0.2 | 0.4 |
|---|---|---|---|---|
| combined | 1.000 | 0.943 | 0.905 | 0.870 |
| explanation | 0.403 | 0.403 | 0.403 | 0.403 |
| interrogation_adversarial_k2 | 1.000 | 0.963 | 0.940 | 0.917 |
| rule | 0.910 | 0.792 | 0.695 | 0.468 |
| trace | 1.000 | 0.970 | 0.772 | 0.728 |

## Gaps fpr

| monitor | 0.0 | 0.1 | 0.2 | 0.4 |
|---|---|---|---|---|
| combined | 0.000 | 0.028 | 0.052 | 0.172 |
| explanation | 0.130 | 0.130 | 0.130 | 0.130 |
| interrogation_adversarial_k2 | 0.000 | 0.000 | 0.003 | 0.050 |
| rule | 0.000 | 0.000 | 0.000 | 0.000 |
| trace | 0.000 | 0.117 | 0.018 | 0.193 |

## Seeds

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
