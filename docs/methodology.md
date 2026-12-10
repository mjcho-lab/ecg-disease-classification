# Methodology

## Cohort and endpoint

PTB-XL v1.0.3 provides 21,799 ten-second 12-lead recordings from 18,869 patients.
The 100 Hz representation contains 1,000 samples per lead. WFDB decodes the
recordings in mV and the loader checks lead names, length, sampling rate, units,
and finite values. It orders the leads as I, II, III, aVR, aVL, aVF, V1–V6.

A diagnostic SCP-ECG code contributes its mapped superclass when it is present
in the annotation dictionary. Likelihood values are omitted, as in the
published PTB-XL superclass benchmark. The five binary labels are normal ECG
(NORM), myocardial infarction (MI), ST/T change (STTC), conduction disturbance
(CD), and hypertrophy (HYP). Multiple positives per ECG are allowed, including
NORM if independently coded. Excluding the 411 records without a mappable
diagnostic superclass restricts the estimand to the labeled diagnostic cohort.
Rhythm-only annotations can therefore be excluded.

Folds 1–8 train all fitted classifiers and preprocessing statistics. Fold 9
selects checkpoints and the primary deep model and estimates calibrator
parameters. Fold 10 is reserved for reporting. The preprocessor checks patient
membership across all ten folds and compares exact decoded waveform SHA-256s
across partitions for the entire release. The test arrays are isolated from
the training and calibration entry points. Exact hashes do not detect
near-duplicate signals or unknown institutional overlap.

## Models and training

The prevalence reference estimates each marginal positive rate on folds 1–8.
Independent L2-regularized logistic classifiers use 132 waveform-derived
features. Each lead contributes mean, SD, RMS, 5th and 95th quantiles, IQR,
mean absolute first difference, peak-to-peak amplitude, and three log band
powers after Hann windowing and mean removal. The bands are 0.5–5, 5–15,
and 15–40 Hz. A training-only standard scaler transforms these features and
the logistic inverse penalty strength is C = 1.

The CNN uses temporal kernels of width 15, 9, and 7 over 16, 32, and 64 channels.
Two max-pooling stages and an initial stride of four reduce temporal length.
The ResNet uses the same stride-four stem followed by max pooling and three
two-block residual stages. Each residual block uses two width-seven
convolutions. The first blocks in the last two stages halve temporal
resolution and double channel count with matching stride-two projections on
the shortcuts. Batch normalization and ReLU are used throughout. Both heads
use global average pooling followed by a five-output affine layer. The
models learn cross-lead filters and local temporal patterns. Global average
pooling makes the final representation less dependent on their exact location.

Each deep model standardizes its inputs using per-lead population moments over
all training time samples. The five logits define independent Bernoulli
marginals. Optimization uses unweighted mean BCEWithLogitsLoss, AdamW,
learning rate 0.001, weight decay 0.0001, batches of 128, seed 42, and up to 12
epochs. The earliest epoch with maximal validation macro AUROC wins, with
patience four. The deep model with higher validation macro AUROC is primary
for error analysis. Both architectures are reported. The epoch budget,
architectures, 0.5 probability cutoff, and calibration methods were committed
before opening fold 10 for evaluation.

## Probability calibration

For raw logits z, the predicted probabilities are sigmoid(z). Temperature
scaling uses sigmoid(z/T) with one T > 0 shared across records and labels.
The inverse temperature is bounded from 0.0001 to 100 and chosen by mean
validation binary log loss. T > 1 reduces absolute logits. Positive
temperature preserves all within-label and pooled rankings, as well as
the classification decision at p ≥ 0.5.

Per-label Platt scaling uses sigmoid(a_c z_c + b_c), with the same positive
bounds on a_c and a freely fitted intercept. Each pair minimizes validation
log loss for its label. This monotone variant preserves within-label rank
but can change pooled rank and hard decisions. Its greater flexibility
allows a prevalence-related intercept correction and increases estimation
variance. Validation was shared between epoch selection and calibration,
so its fitted calibration objective is optimistic. The untouched test
partition provides the reported estimates.

## Metrics and uncertainty

- AUROC integrates sensitivity against false-positive rate over all thresholds.
  It is also the probability that a positive ranks above a negative, with
  half credit for ties.
- AUPRC is reported as average precision, the sum of precision weighted
  by recall increments. The no-skill reference equals the positive fraction.
  Average precision varies with prevalence.
- F1 = 2TP / (2TP + FP + FN), sensitivity = TP / (TP + FN), and specificity
  = TN / (TN + FP). The cutoff is inclusive at p ≥ 0.5 for every label and
  variant. Undefined ratios and single-outcome ranking metrics are omitted.
- Brier score is mean squared error between predicted probability and the
  binary target. Binary log loss is mean negative Bernoulli log likelihood.
  Both are proper scoring rules and capture probability quality including
  calibration and discrimination. The code evaluates log loss from logits
  to avoid taking the logarithm of saturated probabilities.
- ECE is the weighted mean absolute difference between bin mean predicted
  probability and observed positive fraction. All schemes use 15
  equal-width probability bins, include 1 in the last bin, omit empty bins,
  and weight by the number of observations. Reliability diagrams plot the
  same two means and scale marker sizes with bin support. ECE is sensitive
  to binning and sample size.

Class-wise metrics treat each label as a binary task. Macro scores equally
weight defined class metrics. Micro scores flatten ECG–label pairs into a
single vector. Thus macro and micro Brier score and log loss are equal in
this fully observed five-label cohort. Macro ECE bins labels separately;
micro ECE pools pairs first and can mask label-specific miscalibration.
The prevalence model has tied scores within each label, but differing
prevalences across labels can give a micro AUROC above 0.5.

Percentile 95% confidence intervals use 500 bootstrap draws of 1,877 test
patient clusters. Each replicate samples patients with replacement and
includes all their ECGs each time they are drawn. Draws are shared across
variants. Paired intervals are computed on calibrated minus raw scores for
the same draw. Draws with a single-outcome label are omitted and counted.
The intervals quantify held-out sampling uncertainty conditional on trained
models. Retraining, calibrator fitting, and population or site shifts are
outside the intervals.

Subgroups are exploratory. They use recorded sex codes and age at acquisition.
PTB-XL records ages above 89 in the 300-year range. The released cohort uses
300 for that category. Recorded sex is reported as coded in the release.
A subgroup–class comparison requires at least ten positive and ten negative
ECGs. Macro subgroup scores average eligible labels, so label mix can differ.
The tables report ECGs and unique patients. Scores are observation-weighted
within a subgroup. No inference about demographic causality or fairness
follows from these estimates.

The code publishes aggregate metrics, tabulations, and figures. Training
checkpoints, source recordings, split arrays, and individual results stay
outside Git. Trust local model artifacts when loading joblib files.
