| Task | Arm | n | test nRMSE median [min, max] | geometric mean | Diverged | Seconds / run | Tuning: best val / median val (12 trials), trials with a diverged seed |
|---|---|---|---|---|---|---|---|
| narma10 | tanh | 10 | 0.4472 [0.4319, 0.4658] | 0.4468 | 0 | 0.3 | 0.4345 / 0.5370, 0 |
| narma10 | relu | 10 | 0.5722 [0.5443, 0.6073] | 0.5736 | 0 | 0.3 | 0.5067 / 0.5671, 0 |
| narma10 | maxplus | 10 | 0.6732 [0.6082, 0.7141] | 0.6716 | 0 | 0.7 | 0.6157 / 0.9206, 0 |
| narma10 | rf | 10 | 0.2760 [0.2524, 0.2891] | 0.2728 | 0 | 0.1 | 0.2549 / 0.3811, 0 |
| mackey_glass | tanh | 10 | 0.0053 [0.0044, 0.0067] | 0.0053 | 0 | 0.3 | 0.0055 / 0.0716, 0 |
| mackey_glass | relu | 10 | 0.0104 [0.0088, 0.0145] | 0.0108 | 0 | 0.3 | 0.0107 / 0.1234, 0 |
| mackey_glass | maxplus | 10 | 0.0092 [0.0079, 0.0109] | 0.0092 | 0 | 0.7 | 0.0089 / 0.6871, 0 |
| mackey_glass | rf | 10 | 0.0120 [0.0104, 0.0149] | 0.0121 | 0 | 0.1 | 0.0115 / 0.1093, 0 |

Confirmatory: ratio of test nRMSE maxplus / tanh (geometric; < 1 = max-plus better; Holm over 2; TOST margin ±10%)

| Task | ratio (95% CI) | Cohen's d | p (raw) | p (Holm) | p (TOST) | verdict |
|---|---|---|---|---|---|---|
| narma10 | 1.503 [1.452, 1.556] | +11.32 | 0.0000 | 0.0000 | 1.0000 | baseline better |
| mackey_glass | 1.724 [1.555, 1.913] | +4.95 | 0.0000 | 0.0000 | 1.0000 | baseline better |

Exploratory (uncorrected): ratio of test nRMSE treatment / baseline

| Pair | Task | ratio (95% CI) | Cohen's d | p (raw) | p (TOST) |
|---|---|---|---|---|---|
| maxplus_vs_relu | narma10 | 1.171 [1.129, 1.215] | +4.07 | 0.0000 | 0.9989 |
| maxplus_vs_relu | mackey_glass | 0.847 [0.747, 0.960] | -1.26 | 0.0126 | 0.8765 |
| maxplus_vs_rf | narma10 | 2.461 [2.367, 2.560] | +21.69 | 0.0000 | 1.0000 |
| maxplus_vs_rf | mackey_glass | 0.756 [0.685, 0.835] | -2.64 | 0.0000 | 0.9995 |
| tanh_vs_rf | narma10 | 1.638 [1.588, 1.689] | +15.10 | 0.0000 | 1.0000 |
| tanh_vs_rf | mackey_glass | 0.439 [0.394, 0.489] | -7.15 | 0.0000 | 1.0000 |
| relu_vs_tanh | narma10 | 1.284 [1.249, 1.319] | +8.59 | 0.0000 | 1.0000 |
| relu_vs_tanh | mackey_glass | 2.036 [1.785, 2.322] | +5.11 | 0.0000 | 1.0000 |

Data seeds used in the final runs: {'narma10': [100, 101, 102, 103, 104, 105, 106, 108, 109, 507], 'mackey_glass': [100, 101, 102, 103, 104, 105, 106, 107, 108, 109]}
