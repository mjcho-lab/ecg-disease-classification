# PTB-XL v1.0.3 experimental report

## Run and data checks

This was a full-cohort 100 Hz experiment on Linux with Python 3.12.14 and
PyTorch 2.7.1+cpu, using two CPU threads on an Intel Xeon Platinum 8573C.
The downloaded PhysioNet ZIP was 1,839,504,686 bytes. The extractor verified
43,601 files against the release checksum manifest. Across 21,799 source
ECGs, patient-fold overlap and exact decoded waveform overlap between splits
were both zero. The analysis cohort required a diagnostic superclass and
contained 21,388 ECGs. Training-only per-lead means and standard deviations
are recorded with the split fingerprint. [Experiment metadata](../results/metrics/experiment.json)

| Split | ECGs | Patients | Excluded | NORM + | MI + | STTC + | CD + | HYP + |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 17,084 | 14,823 | 334 | 7,596 | 4,379 | 4,186 | 3,907 | 2,119 |
| Validation | 2,146 | 1,917 | 37 | 955 | 540 | 528 | 495 | 268 |
| Test | 2,158 | 1,877 | 40 | 963 | 550 | 521 | 496 | 262 |

CNN trained for 12 epochs in 81.7 s and selected epoch 8. ResNet trained
for 11 epochs in 157.2 s and selected epoch 7. Validation macro AUROC was
0.9134 for the CNN and 0.9104 for the ResNet at the selected epochs. The
fixed epochs were used for both calibrated variants and raw inference.
The primary CNN was designated at calibration time. Nine unit and
integration tests passed after data preparation. Validation produced
temperatures 1.077 and 1.105 for CNN and ResNet. The test evaluation used a
fixed cutoff of 0.5, generated 11 figures, and retained all 500 bootstrap
draws for the reported patient-cluster intervals. [Training history](../results/tables/training_history.csv) · [Loss curves](../results/figures/training_curves.png)

## RQ1 and RQ2. Discrimination

Compared with logistic regression, the test macro AUROC gains were 0.0623
for CNN and 0.0572 for ResNet. Macro average precision rose from 0.6643 to
0.7871 and 0.7818, respectively. The larger CNN gains in average precision
were for STTC (0.624 to 0.821) and MI (0.582 to 0.761). HYP had the lowest
positive prevalence (262 of 2,158), and the smallest absolute average
precision for both deep networks. [Overall metrics](../results/tables/overall.csv) · [Per-label metrics](../results/tables/per_label.csv)

| Test label | CNN AUROC | ResNet AUROC | CNN AP | ResNet AP |
| --- | ---: | ---: | ---: | ---: |
| NORM | 0.9374 | 0.9304 | 0.9136 | 0.9039 |
| MI | 0.8922 | 0.8810 | 0.7615 | 0.7439 |
| STTC | 0.9326 | 0.9271 | 0.8208 | 0.8096 |
| CD | 0.8941 | 0.8926 | 0.7998 | 0.8025 |
| HYP | 0.8906 | 0.8899 | 0.6398 | 0.6492 |

CNN ranked each label better by AUROC in this run. The AP differences
favor ResNet slightly for CD and HYP. ResNet also had higher sensitivity
at 0.5 for STTC, CD, and HYP, with a corresponding drop in specificity.
The architectures and learned probability scales both influence fixed-cutoff
behavior. The CNN–ResNet differences are descriptive. [Class-wise plot](../results/figures/classwise_performance.png) · [Macro bootstrap intervals](../results/tables/bootstrap_ci.csv)

## RQ3 and RQ4. Probability quality

Raw CNN and ResNet macro ECE were 0.0371 and 0.0578, compared with
pooled ECE of 0.0141 and 0.0198. The smaller pooled errors illustrate
that aggregating across labels can mask class-specific deviations.
Train prevalence almost matched test marginal frequencies, so the
prevalence-only model had macro ECE of 0.0021 despite macro AUROC of 0.5
and Brier score of 0.1808. CNN Brier score was 0.0938. These metrics measure
different properties. [Reliability diagrams](../results/figures/reliability.png) · [Reliability bin support](../results/tables/reliability_bins.csv)

At a shared T, CNN Brier changed by −0.00020 (95% paired CI −0.00035 to
−0.00006), while macro ECE changed by +0.00022 (−0.00255 to +0.00289).
ResNet showed a similar direction. Lower log loss, the fitted objective,
does not guarantee a lower bin-dependent ECE estimate. Platt scaling yielded
larger log-loss decreases for CNN (−0.00934, 95% CI −0.01226 to −0.00636)
and ResNet (−0.02142, −0.02561 to −0.01722). The CNN macro F1 at 0.5 rose
from 0.6728 to 0.6920 under Platt scaling. Aggregate improvement can
coexist with tradeoffs by label. CNN MI false negatives fell from 321 to
224 while false positives increased from 46 to 100. [Calibration comparison](../results/figures/calibration_comparison.png) · [Paired intervals](../results/tables/calibration_paired_ci.csv) · [Confusion matrices](../results/figures/confusion_matrices.png)

## RQ5. Errors and exploratory subgroups

At 0.5 the two lowest raw CNN sensitivities were HYP (0.397) and MI
(0.416). The HYP false-negative rate was 47/56 for HYP alone and 111/206
when at least one other diagnostic superclass was present. Isolated MI had
159/256 misses. These comparisons are conditioned on annotation
co-occurrence and can reflect differences in case phenotype and severity.
Since the cohort requires at least one positive, there are no negatives
for the stratum where all other labels are absent. Its false-positive rate
is undefined. [Co-occurrence errors](../results/tables/errors_by_cooccurrence.csv) · [Errors by label pair](../results/tables/errors_by_label_pair.csv)

The age 80–89 group included 289 ECGs from 231 patients and had CNN macro
AUROC 0.8553 and Brier 0.1355. The 40–59 group included 639 ECGs from 551
patients and had macro AUROC 0.9102 and Brier 0.0759. Both groups had all
five labels eligible. Recorded sex codes 0 and 1 gave AUROCs 0.9158 and
0.9020, based on 1,110 and 1,048 ECGs. The 90+ group is especially limited
(32 ECGs, 30 patients, three eligible labels). These descriptive scores
do not adjust for diagnosis mix, acquisition, other covariates, or multiple
comparisons. Reported differences describe this historical dataset.
[Subgroup estimates](../results/tables/subgroups.csv) · [Subgroup label support](../results/tables/subgroups_per_label.csv)

## Scope and follow-up

This is a single official split, one training seed, and one dataset.
Bootstrap intervals are conditional on the trained models and validation-fitted
calibrators. Similar but non-identical waveform duplicates could remain.
Missing or uncertain annotations, age and sex coding, and cohort exclusion
limit comparisons. Clinical usability and generalization have not been
evaluated. A follow-up could compare several fixed seeds, repeat the
calibration analysis on an independently defined patient pool, and compare
100/500 Hz with a matched evaluation protocol. [Complete methodology](methodology.md)
