# Step 3: model comparison (internal, leakage-aware cross-validation)

Rows: 1800 labelled; missense 630 (algorithm-supported 523). Position-grouped CV seeds [0, 1, 2]; paired group bootstrap n = 2000, 98.75% intervals.

## Overall (missense unless stated; mean ± SD over 3 seeds)

| Metric | v1_logreg | random_forest | grad_boosting | logreg_bio |
|---|---:|---:|---:|---:|
| ROC-AUC | 0.962 ± 0.004 | 0.955 ± 0.003 | 0.942 ± 0.005 | 0.957 ± 0.002 |
| ROC-AUC, algorithm-supported labels | 0.958 ± 0.005 | 0.952 ± 0.004 | 0.939 ± 0.006 | 0.952 ± 0.001 |
| ROC-AUC, all in-scope (incl. rule labels) | 0.985 ± 0.001 | 0.983 ± 0.001 | 0.979 ± 0.002 | 0.982 ± 0.001 |
| PR-AUC | 0.976 ± 0.004 | 0.965 ± 0.003 | 0.954 ± 0.003 | 0.973 ± 0.002 |
| ROC-AUC, unseen genes | 0.545 ± 0.031 | 0.556 ± 0.016 | 0.527 ± 0.037 | 0.528 ± 0.035 |
| Brier, raw score | 0.073 ± 0.003 | 0.065 ± 0.002 | 0.070 ± 0.006 | 0.078 ± 0.001 |
| Brier, Platt-calibrated | 0.061 ± 0.003 | 0.062 ± 0.001 | 0.067 ± 0.006 | 0.066 ± 0.002 |
| ECE, Platt-calibrated | 0.034 ± 0.006 | 0.036 ± 0.004 | 0.039 ± 0.007 | 0.034 ± 0.001 |
| Conformal coverage R | 0.923 ± 0.023 | 0.915 ± 0.023 | 0.903 ± 0.025 | 0.921 ± 0.026 |
| Conformal coverage S | 0.910 ± 0.022 | 0.918 ± 0.007 | 0.906 ± 0.012 | 0.907 ± 0.017 |
| Abstention rate | 0.066 ± 0.010 | 0.084 ± 0.025 | 0.124 ± 0.053 | 0.097 ± 0.022 |
| Accuracy on answered | 0.915 ± 0.011 | 0.919 ± 0.016 | 0.908 ± 0.025 | 0.912 ± 0.014 |
| Label-permutation AUC, 3 shuffles (should be ~0.5) | 0.497 ± 0.019 | 0.507 ± 0.011 | 0.516 ± 0.011 | 0.503 ± 0.011 |

## Per drug (missense ROC-AUC)

| Drug | n (R/S) | sufficient | v1_logreg | random_forest | grad_boosting | logreg_bio |
|---|---|---|---:|---:|---:|---:|
| Amikacin | 8 (0/8) | no | n/a | n/a | n/a | n/a |
| Bedaquiline | 18 (14/4) | no | 1.000 ± 0.000 | 0.982 ± 0.025 | 0.970 ± 0.030 | 1.000 ± 0.000 |
| Capreomycin | 9 (2/7) | no | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Clofazimine | 16 (8/8) | no | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Delamanid | 1 (1/0) | no | n/a | n/a | n/a | n/a |
| Ethambutol | 59 (13/46) | yes | 0.912 ± 0.013 | 0.920 ± 0.032 | 0.891 ± 0.052 | 0.885 ± 0.022 |
| Ethionamide | 12 (10/2) | no | 0.983 ± 0.024 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.983 ± 0.024 |
| Isoniazid | 36 (6/30) | yes | 0.881 ± 0.062 | 0.922 ± 0.020 | 0.867 ± 0.049 | 0.878 ± 0.045 |
| Kanamycin | 4 (0/4) | no | n/a | n/a | n/a | n/a |
| Levofloxacin | 36 (18/18) | yes | 0.886 ± 0.031 | 0.898 ± 0.025 | 0.881 ± 0.014 | 0.880 ± 0.037 |
| Linezolid | 3 (1/2) | no | 0.500 ± 0.000 | 0.667 ± 0.471 | 0.667 ± 0.236 | 0.500 ± 0.000 |
| Moxifloxacin | 32 (18/14) | yes | 0.921 ± 0.025 | 0.890 ± 0.028 | 0.893 ± 0.015 | 0.914 ± 0.033 |
| Pyrazinamide | 236 (204/32) | yes | 0.869 ± 0.020 | 0.825 ± 0.010 | 0.830 ± 0.012 | 0.851 ± 0.009 |
| Rifampicin | 140 (103/37) | yes | 0.999 ± 0.000 | 0.997 ± 0.001 | 0.988 ± 0.007 | 0.999 ± 0.000 |
| Streptomycin | 20 (13/7) | yes | 0.725 ± 0.047 | 0.769 ± 0.056 | 0.733 ± 0.070 | 0.714 ± 0.039 |

## Adoption criteria (candidate vs V1)

| Criterion | random_forest | grad_boosting | logreg_bio |
|---|---|---|---|
| 1 Discrimination | ΔAUC -0.007 [-0.020, +0.005]; alg-supported -0.006 → **FAIL** | ΔAUC -0.020 [-0.042, -0.004]; alg-supported -0.018 → **FAIL** | ΔAUC -0.006 [-0.013, -0.000]; alg-supported -0.006 → **FAIL** |
| 2 No drug clearly worse | worst: Pyrazinamide -0.044 [-0.123, +0.022] → **PASS** | worst: Pyrazinamide -0.039 [-0.133, +0.036] → **PASS** | worst: Ethambutol -0.027 [-0.065, +0.000] → **PASS** |
| 3 Calibration & uncertainty | Brier 0.062 vs 0.061; cov R/S 0.91/0.92; acc 0.919 vs 0.915; abst 0.084 vs 0.066 → **PASS** | Brier 0.067 vs 0.061; cov R/S 0.90/0.91; acc 0.908 vs 0.915; abst 0.124 vs 0.066 → **FAIL** | Brier 0.066 vs 0.061; cov R/S 0.92/0.91; acc 0.912 vs 0.915; abst 0.097 vs 0.066 → **PASS** |
| 4 Unseen genes | 0.556 vs 0.545 → **PASS** | 0.527 vs 0.545 → **PASS** | 0.528 vs 0.545 → **PASS** |
| **All four** | **FAIL** | **FAIL** | **FAIL** |

Outcome: {'candidates_passing_all_criteria': [], 'proposed': None, 'note': "No model replaces V1 without the project owner's explicit approval."}
