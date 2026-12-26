# E000040 — Max-plus reservoir against tanh, ReLU and random-feature baselines on NARMA-10 and Mackey-Glass

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000040 |
| Techniques | max-plus (tropical) reservoir, echo state network, ReLU reservoir, random features, NARMA-10, Mackey-Glass, independent tuning draws, equivalence testing (TOST) |
| References | [1], [2], [3], [4] |
| Pros / cons | + Pre-registered equal-budget comparison with 10 seeds, each on its own generated sequence, and independent 12-trial tuning per arm and task: the max-plus reservoir loses clearly to tanh (ratios 1.503 and 1.724, Holm p < 0.0001), so the answer does not depend on a lucky seed; The random-feature control shows what NARMA-10 measures: a non-recurrent tanh expansion of the last inputs beats every reservoir on NARMA-10 (median 0.276 against 0.447 for tanh), while on Mackey-Glass it is the worst arm (0.0120 against 0.0053 for tanh); 0 of 80 final runs and 0 of 96 tuning trials diverged; the whole experiment (96 tuning trials of 3 seeds and 80 final runs) ran on CPU in about one minute of wall time, so it is cheap to extend / − Only one max-plus parametrization was tested (non-positive uniform edges with a linear input injection combined by max); the best input scales (0.054 and 0.078) are at the lower edge of the range (0.05), so a different parametrization or a wider range could change the ranking; Two synthetic tasks, one reservoir size (300 units), ridge readout; the benchmark critique found in the search says NARMA-10 mainly probes polynomial behaviour, which the random-feature control confirms; The tanh and ReLU best configurations also have edge values (ReLU NARMA-10 input scale 0.052 and spectral radius 1.30; random-feature window 47 of at most 50), so every arm may be slightly under-tuned |
| Potential benefits | Saves a direction: a max-plus reservoir of this form is not an alternative to tanh in software on these tasks, and NARMA-10 results of reservoirs should always be read next to a delay-window random-feature baseline |
| Processing time | 00:02:20 |
| Conclusion | H1 is supported, in the opposite direction to the queue's idea: the max-plus reservoir is worse than the tanh reservoir on both tasks. The ratio of test nRMSE maxplus / tanh is 1.503 on NARMA-10 (95% CI [1.452, 1.556], Cohen's d +11.3, Holm p < 0.0001) and 1.724 on Mackey-Glass (CI [1.555, 1.913], d +4.95, Holm p < 0.0001); medians 0.673 against 0.447 and 0.0092 against 0.0053 (10 seeds, each on a newly generated sequence). Exploratory (uncorrected): a non-recurrent random-feature baseline of the same size, built on a delay window of the last inputs, is the best arm on NARMA-10 (median 0.276, tanh / rf ratio 1.64) and the worst on Mackey-Glass (0.0120, tanh / rf 0.44); the ReLU reservoir is worse than tanh on both tasks (ratios 1.28 and 2.04), and max-plus is better than ReLU on Mackey-Glass (0.85, CI [0.75, 0.96]) and worse on NARMA-10 (1.17). No run diverged. The best max-plus input scales (0.054 and 0.078) sit at the lower edge of the searched range (0.05), so the max-plus arm may be under-tuned. |
| Concluded on | 2026-12-25 |
| Fields that may benefit | reservoir computing, recurrent networks |
| Relevance at conclusion | 2.60 |
| Relevance at last commit | 2.60 |
| DOI (Zenodo) | [10.5281/zenodo.25643964](https://doi.org/10.5281/zenodo.25643964) (all versions); v1.0.0: [10.5281/zenodo.25643965](https://doi.org/10.5281/zenodo.25643965) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000040](https://huggingface.co/datasets/Vigomba/experimentsAI-E000040) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-25 · ERS at conclusion: 2.60 · ERS at last commit: 2.60 · Total processing time: 00:02:19 (sum of all run durations in `logs/runs.jsonl`, smoke tests included; four processes ran in parallel on CPU, so the wall time was about 1 min) · New experiment (queue of 2026-12-25) · Plan pre-registered by commit `25993ec` (pushed to `origin/exp/E000040` before the first tuning run).

## 1. Intention and hypothesis

A reservoir computer keeps a random recurrent network fixed and trains only a linear readout; the nonlinearity of the units (almost always tanh) is rarely varied. A max-plus (tropical) reservoir replaces the weighted sum and tanh by a maximum over `W_ij + x_j`, a piecewise-linear, scale-covariant operation that is cheap in hardware and not polynomial; NARMA-10 is a polynomial-type task, so a gain is not obvious. The question is whether a max-plus reservoir of the same size is better or worse than a tanh reservoir, and the design adds the controls that make the answer interpretable: a ReLU reservoir (any piecewise-linear nonlinearity) and a non-recurrent random-feature baseline of the same size (any nonlinear expansion of recent inputs). The parent is E000018-r2 (reservoirs against a GRU).

- **Arms (4), all with 300 units and a ridge readout on [state, 1] (301 trained parameters):** `tanh` (leaky ESN, density 0.1, spectral radius ρ; reference); `relu` (the same with ReLU); `maxplus` (treatment: x ← (1−a)·x + a·max( max_j (W_ij + x_j), (W_in u)_i ), with W_ij = −wscale·U(0,1) on the 10% present edges and −∞ elsewhere, so states stay bounded; the input enters linearly and is combined by max); `rf` (no recurrence: 300 tanh random features of a delay window of the last `window` inputs).
- **Tasks:** `narma10` and `mackey_glass` (horizon 40), generated as in E000018-r2 (10 000 steps; train / validation / test = 5 000 / 2 000 / 3 000; first 200 steps washout); each final seed uses a **newly generated sequence** (data seed 100 + seed; if that sequence is not finite — NARMA-10 overflows at data seed 107, seen in E000041 — the data seed 500 + seed is used instead, decided now and logged in the result files).
- **Primary metric:** test nRMSE (RMSE over the standard deviation of the test target); 10 final seeds per (task, arm).
- **Confirmatory family (Holm over 2, two-sided Welch on log nRMSE, TOST margin ±10% on the ratio):** `maxplus` / `tanh` on `narma10` and on `mackey_glass`. Rule: Holm-significant and |ln ratio| ≥ ln 1.10 → difference (the lower nRMSE wins); TOST significant → equivalent; otherwise inconclusive.
- **H1:** the ratio differs from 1 by at least 10% on at least one task. **H0:** both are equivalent within ±10%. Two-sided (the queue's wording, "max-plus beats tanh", is not the hypothesis).
- **Divergence is an outcome (defined before the run):** a run whose states or readout are non-finite is "diverged" and scored 1.0 (the nRMSE of predicting the mean); divergences are counted per arm and task.
- **Exploratory (no correction):** `maxplus` / `relu`, `maxplus` / `rf`, `tanh` / `rf`, `relu` / `tanh` on both tasks; medians and ranges; seconds per run; tuning summaries.
- **Expectation written before the run:** `maxplus` is worse than `tanh` on NARMA-10 (a polynomial task; the max operation cannot form products) by more than 10%; on Mackey-Glass it is within about 10% or better (smooth, near-linear dynamics); `relu` is close to `tanh`; `rf` is competitive on Mackey-Glass and worse on NARMA-10 (needs memory beyond the window).
- **Source of the question / literature (two real searches, 2026-12-25):** no paper on max-plus, tropical or morphological reservoirs was found (the results cover standard ESNs and the NARMA benchmark; a benchmark critique notes NARMA-10 mainly probes polynomial behaviour, 2405.06561); the choice of ESN activation is described as little explored with tanh the default (2312.13151), activation shape matters on Mackey-Glass (1905.09419); no random-feature control was covered.

## 2. Methodology

### 2.1 Tasks
Synthetic, generated deterministically, no download: `narma10` (10th-order NARMA, input u ~ U[0, 0.5]) and `mackey_glass` (τ = 17, Euler dt 0.1, sampled every 1 time unit, target x(t + 40)), as in E000018-r2. Tuning uses the fixed sequences of E000018 (generator seeds 1 and 2); final runs use new sequences.

### 2.2 Tuning (equal budget, fixed before the first run, `configs/search_space.yaml`)
12 random-search trials per (task, arm) with **independent** draws (own random stream); every trial is run with 3 tuning seeds (1000, 1001, 1002; initialization) and scored by the mean validation nRMSE; the winner has the lowest score. Every arm tunes exactly 4 hyperparameters: `tanh` and `relu`: ρ U[0.3, 1.4], input scale log-U[0.05, 2], leak log-U[0.1, 1], ridge log-U[1e-9, 0.1]; `maxplus`: edge scale `wscale` log-U[0.01, 2] instead of ρ, and the same other three; `rf`: window log-U[5, 50] (rounded), input scale log-U[0.05, 2], bias scale log-U[0.05, 2], ridge. Final runs: seeds 0–9 with the best configuration per (task, arm), each on its own newly generated sequence. The spectral radius is not a parameter of the max-plus arm; this asymmetry in the meaning of the first hyperparameter is stated.

### 2.3 Statistics
Log nRMSE per task and pair, Welch two-sided, 95% CI of the geometric ratio, Cohen's d (pooled SD of the logs), Holm over the 2 confirmatory comparisons, TOST margin ±ln 1.10.

### 2.4 Reproduce
```bash
cd experiments/E000040-maxplus-reservoir
uv sync --frozen && bash scripts/reproduce.sh
```
No download. CPU only (the log has no GPU fields).

### 2.5 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; uv 0.14.0; Python 3.12 (managed); numpy as in `uv.lock`; 4 BLAS threads per process, three parallel processes. Seconds per run are indicative.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan. The run was not interrupted; 0 of 80 final runs and 0 of 96 tuning trials diverged. For NARMA-10, final seed 7 used the pre-registered fallback data seed (507) because the sequence for data seed 107 is not finite; the data seeds are listed under 3.3.

### 3.1 Test nRMSE by task and arm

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

### 3.2 Confirmatory comparisons

Confirmatory: ratio of test nRMSE maxplus / tanh (geometric; < 1 = max-plus better; Holm over 2; TOST margin ±10%)

| Task | ratio (95% CI) | Cohen's d | p (raw) | p (Holm) | p (TOST) | verdict |
|---|---|---|---|---|---|---|
| narma10 | 1.503 [1.452, 1.556] | +11.32 | 0.0000 | 0.0000 | 1.0000 | baseline better |
| mackey_glass | 1.724 [1.555, 1.913] | +4.95 | 0.0000 | 0.0000 | 1.0000 | baseline better |

**Reading by the pre-registered rule** (Holm-significant and |ln ratio| ≥ ln 1.10: difference; TOST significant: equivalent; otherwise inconclusive): **both comparisons are differences, with the tanh reservoir better** (max-plus is 50% and 72% worse). H1 is supported, against the queue's wording. Against the expectation written before the run: max-plus worse than tanh on NARMA-10 by more than 10% was met; max-plus within about 10% or better on Mackey-Glass was not met (72% worse); `relu` close to tanh was not met (28% and 104% worse); `rf` competitive on Mackey-Glass and worse on NARMA-10 was the reverse of what happened (best on NARMA-10, worst on Mackey-Glass).

### 3.3 Exploratory comparisons (uncorrected) and data seeds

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

#### Exploratory and unexpected findings
- The non-recurrent random-feature baseline is the best arm on NARMA-10 (median 0.276 against 0.447 for tanh): NARMA-10 depends on the last ten inputs, which a delay window of up to 50 inputs provides, so recurrence is not needed; on Mackey-Glass at horizon 40 the same baseline is the worst arm (0.0120 against 0.0053), so recurrence matters there. A reservoir that "solves" NARMA-10 is not evidence of useful memory.
- Both piecewise-linear reservoirs trail tanh: ReLU by 28% (NARMA-10) and 104% (Mackey-Glass), max-plus by 50% and 72%; between the two, max-plus is better on Mackey-Glass (ratio 0.847 against ReLU) and worse on NARMA-10 (1.171).
- Edge values of the tuned hyperparameters: max-plus input scale 0.054 (Mackey-Glass) and 0.078 (NARMA-10) against a lower limit of 0.05, the ReLU NARMA-10 input scale 0.052 and spectral radius 1.30 (upper limit 1.4), the random-feature window 47 (upper limit 50): the optimum of several arms lies at the edge of the searched ranges. A very small input scale in the max-plus arm means the input barely enters the state, which suggests this parametrization of the input injection is a weak point.
- Median tuning validation nRMSE of the max-plus arm on Mackey-Glass is 0.69 against 0.07 for tanh: most random draws of the max-plus arm are poor, so 12 trials may find its optimum less reliably.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 final seeds vary the reservoir initialization and the generated sequence (a new sequence per seed, so there is no fixed split; the train, validation and test parts are consecutive segments of each sequence), so intervals describe variation over initialization and over sequences of two synthetic processes only.
- **Tuning.** 12 trials per (task, arm) with independent draws, each scored on 3 tuning seeds, as long as the final run; all arms tune 4 hyperparameters, but different ones (ρ against `wscale` against `window`/`bias`); tuning uses one fixed sequence per task, so a configuration can overfit that sequence; a winner at the edge of a range is reported.
- **Max-plus design choices fixed, not tuned.** The edge distribution (uniform non-positive weights), density 0.1, the linear input injection combined by max, and bounded states are choices of this experiment; a different max-plus parametrization (for example with positive edges and normalization) could behave differently, so a negative result is about this parametrization.
- **Size matching.** All arms have 300 units and 301 trained parameters; `rf` has no memory beyond its window; the cost per step is not matched and is not a claim.
- **Data artefact guard.** The NARMA-10 generator overflows for some seeds; the fallback data seed is fixed in advance and recorded; no run is discarded.
- **Multiple comparisons.** Holm over the 2 confirmatory comparisons; everything else is exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Scope.** Two synthetic tasks, one reservoir size, ridge readout; no real data, no larger reservoirs, no deep or hardware implementation.
- **Results-time caveats.** The tuned optimum of several arms (max-plus input scale, ReLU input scale and spectral radius, random-feature window) is at the edge of the searched range; the max-plus result concerns one parametrization of the edges and of the input injection; the random-feature control is a strong baseline on NARMA-10 because the task is a function of a short input window.

### 3.5 Findings registered
- **F-146 (negative):** the max-plus reservoir is worse than tanh on NARMA-10 (ratio 1.503) and Mackey-Glass (1.724), Holm p < 0.0001.
- **F-147 (mixed):** a delay-window random-feature baseline beats the tanh reservoir on NARMA-10 (tanh / rf 1.64) and loses on Mackey-Glass (0.44); exploratory.
- **F-148 (negative):** the ReLU reservoir is worse than tanh on both tasks; max-plus beats ReLU on Mackey-Glass only; exploratory.

## 4. Paper draft

**Abstract.** Max-plus (tropical) units are cheap piecewise-linear operations and we found no study of max-plus reservoirs. We compare a leaky max-plus reservoir of 300 units with tanh and ReLU reservoirs of the same size and a non-recurrent random-feature control, all with a ridge readout, on NARMA-10 and Mackey-Glass (12 independent tuning trials of 3 seeds per arm and task; 10 final seeds, each on a newly generated sequence). The max-plus reservoir is worse than tanh on both tasks: test nRMSE ratio 1.50 on NARMA-10 (95% CI [1.45, 1.56]) and 1.72 on Mackey-Glass (CI [1.56, 1.91]), Holm p < 0.0001. The random-feature control, without recurrence, is the best arm on NARMA-10 (0.276 against 0.447 for tanh) and the worst on Mackey-Glass. The result concerns one max-plus parametrization and two synthetic tasks.

**Discussion.** Replacing the weighted sum and tanh of a reservoir by a max-plus operation did not help: with the same size, readout and tuning budget the max-plus reservoir is 50% and 72% worse than tanh. The unexpected part is the control: a model without recurrence, a random nonlinear expansion of the last inputs, beats every reservoir on NARMA-10 and loses to the tanh reservoir on Mackey-Glass at horizon 40, which shows that NARMA-10 mainly tests a short input window and that the Mackey-Glass task is where recurrence matters. The ReLU reservoir also trails tanh, so piecewise-linear units are not a free replacement. Limits: one max-plus parametrization, two synthetic tasks, one reservoir size, several optima at the edge of the searched ranges.

**Conclusion.** A max-plus reservoir of this form is not a substitute for tanh in software on NARMA-10 and Mackey-Glass, and a delay-window random-feature control should accompany reservoir results on NARMA-10.

## 5. Relevance score

Both dates: 2026-12-25. Scored from scratch for this experiment against the rubric anchors (N: "combination not found in a documented literature search" = 3, no max-plus reservoir paper found; E: anchor 3 is |d| >= 0.5 and p < 0.05, anchor 4 needs |d| >= 1.2, p < 0.001, 10 seeds and 2+ datasets, here two synthetic tasks and edge optima, scored 3.5; A: "no measurable practical gain" = 0 and "gain only in a narrow toy setting" = 1, scored 1.0 for the control insight; C: "active topic" = 3, with max-plus niche, scored 2.5). Hand computation: 0.25·3.0 + 0.25·3.5 + 0.15·3.0 + 0.10·1.25 + 0.15·1.0 + 0.10·2.5 = 0.750 + 0.875 + 0.450 + 0.125 + 0.150 + 0.250 = 2.600. ERS = **2.60** (N 3.0, E 3.5, R 3.0, TRL 3 -> T 1.25, A 1.0, C 2.5).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 3.0 | The two 2026-12-25 searches (snippet-level) found no paper on max-plus, tropical or morphological reservoirs; the activation choice in echo state networks is described as little explored (2312.13151, 1905.09419): a combination not found in a documented search, built from a known max-plus operation and a standard reservoir. |
| E evidence | 3.5 | 10 seeds per cell, each on a newly generated sequence, independent 12-trial tuning per arm and task; both confirmatory comparisons are clear differences (ratios 1.503 and 1.724, d +11.3 and +4.95, Holm p < 0.0001) on two tasks, but both tasks are synthetic and the max-plus input scales are at the edge of the tuned range. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first tuning run (commit 25993ec); one-command script; no download (synthetic data); 2 min 19 s of summed run time (about 1 min wall) on CPU; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory comparison on synthetic benchmarks; no application. |
| A applicability | 1.0 | Practical gain: none from max-plus (it is worse than tanh); the usable result is the control: a delay-window random-feature baseline beats reservoirs on NARMA-10, so reservoir claims on this task need that baseline. |
| C timeliness | 2.5 | Reservoir computing and its benchmarks are an active topic (benchmark critiques and activation-function studies in the searches); max-plus units are niche. |

Search queries: "max-plus tropical reservoir computing echo state network morphological nonlinearity NARMA"; "reservoir computing activation function comparison tanh ReLU piecewise linear echo state network Mackey-Glass random features baseline".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-25: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000032 | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.35 |
| E000033 | 2.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 4.0 | 2.50 |
| E000035 | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.40 |
| E000037 | 2.0 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.28 |
| E000038 | 2.5 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.48 |
| **E000040 (this)** | 3.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.60 |

- WARN: R: sentence identical to E000032: "no clean-clone run and no third-party reproduction...."  [+4 more previous experiments]
- WARN: T: justification is a near duplicate of E000032 (Jaccard 0.80)

<!-- END:ers-validation -->

## 6. References
1. Reservoir Computing Benchmarks: a tutorial review and critique (arXiv:2405.06561).
2. Tuning the activation function to optimize the forecast horizon of a reservoir computer (arXiv:2312.13151).
3. Comparison of ten activation functions in echo state networks (arXiv:1905.09419).
4. E000018-r2 (this repository), parent.
