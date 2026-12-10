# ECG Disease Classification & Probability Calibration

Deep learning for multi-label cardiac disease classification and probability calibration using 12-lead electrocardiogram signals.

## Project overview

This undergraduate research project compares statistical baselines, a custom
1D CNN, and a 1D ResNet on PTB-XL. All models use the same patient-disjoint
partitions. We evaluate whether post-hoc scaling improves the probabilities
produced by the two deep models. The code and results are intended for
research and education. Clinical use is outside the validated scope.

## Research motivation

A useful ranking can coexist with imprecise probabilities. The earlier
Breast Cancer Probability Calibration study examined that distinction on
tabular data. This follow-up uses multi-label waveform inputs, patient-grouped
splits and paired calibration comparisons that hold the underlying deep
checkpoint fixed. [Breast Cancer Probability Calibration](https://github.com/mjcho-lab/breast-cancer-calibration)

## Research questions

1. How much does learned waveform modeling improve diagnostic ranking over
   prevalence and feature-based logistic regression?
2. Where do the CNN and ResNet differ across superclasses?
3. How closely do predicted probabilities match observed label frequencies?
4. How do temperature and Platt scaling affect ranking, probability error,
   and classification at a fixed cutoff?
5. Which diagnoses, co-occurring labels, and recorded patient characteristics
   coincide with more errors?

## Dataset and experimental protocol

PTB-XL v1.0.3 contains 21,799 ten-second 12-lead ECGs from 18,869 patients. We
use the 100 Hz waveforms and five diagnostic superclasses. These are NORM
(normal ECG), MI (myocardial infarction), STTC (ST/T change), CD (conduction
disturbance), and HYP (hypertrophy). One ECG can carry several labels. We
exclude 411 ECGs without a mapped diagnostic superclass. [PTB-XL on PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/) · [Data and license](data/README.md)

| Partition | Official folds | ECGs | Patients |
| --- | --- | ---: | ---: |
| Train | 1–8 | 17,084 | 14,823 |
| Validation | 9 | 2,146 | 1,917 |
| Test | 10 | 2,158 | 1,877 |

Across all source records, no patient spans folds and no exact decoded
waveforms repeat across partitions. Training data determine normalization
statistics and model weights. Validation macro AUROC determines the deep
checkpoints and primary model. Fold 9 also determines calibration
parameters. Evaluation uses one frozen probability cutoff of 0.5 and one
held-out test fold. [Methodology and metric definitions](docs/methodology.md)

## Model architecture

| Model | Input and architecture |
| --- | --- |
| Prevalence | One constant training positive fraction per superclass |
| Logistic regression | 132 lead-level statistics and spectral features, training-only standardization, five regularized binary heads |
| CNN | Three temporal convolutions with 16, 32, and 64 channels, global mean pooling, five logits (22,373 parameters) |
| ResNet | Strided stem, six residual blocks across three stages, global mean pooling, five logits (139,493 parameters) |

The deep models use unweighted BCEWithLogitsLoss and AdamW. Both trained on
the full modeled cohort with seed 42. CNN epoch 8 had validation macro AUROC
0.9134 and ResNet epoch 7 had 0.9104, so CNN was designated primary for the
error analysis before test evaluation. [Training curves](results/figures/training_curves.png)

## Experimental results

Fold 10, 2,158 ECGs from 1,877 patients. Macro AUROC intervals use 500 patient
bootstrap draws with fixed model and calibrator parameters.

| Uncalibrated model | Macro AUROC (95% CI) | Micro AUROC | Macro AP | Micro AP | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prevalence | 0.5000 [0.5000, 0.5000] | 0.6407 | 0.2588 | 0.3580 | 0.0000 |
| Logistic regression | 0.8470 [0.8363, 0.8581] | 0.8679 | 0.6643 | 0.7174 | 0.5666 |
| CNN | 0.9094 [0.9012, 0.9182] | 0.9199 | 0.7871 | 0.8258 | 0.6728 |
| ResNet | 0.9042 [0.8957, 0.9129] | 0.9086 | 0.7818 | 0.8047 | 0.6693 |

Both deep models gave higher aggregate ranking scores than logistic
regression in this split. CNN had higher AUROC for all five superclasses.
ResNet gave slightly higher average precision for CD and HYP. The small
CNN–ResNet difference warrants replication across seeds. [ROC curves](results/figures/roc_curves.png) · [Precision–recall curves](results/figures/pr_curves.png) · [Class-wise comparison](results/figures/classwise_performance.png)

## Calibration analysis

| Model | Scaling | Brier ↓ | Log loss ↓ | Macro ECE ↓ |
| --- | --- | ---: | ---: | ---: |
| CNN | Raw | 0.0938 | 0.3050 | 0.0371 |
| CNN | Temperature | 0.0936 | 0.3039 | 0.0374 |
| CNN | Platt | 0.0908 | 0.2957 | 0.0172 |
| ResNet | Raw | 0.1007 | 0.3246 | 0.0578 |
| ResNet | Temperature | 0.1004 | 0.3228 | 0.0589 |
| ResNet | Platt | 0.0931 | 0.3032 | 0.0218 |

Shared temperature scaling improved Brier score and log loss slightly for
both models, while macro ECE rose slightly. Per-superclass monotone Platt
scaling lowered all three probability errors for both models. For the primary
CNN the paired Brier difference was −0.0030 (95% CI −0.0040 to −0.0021).
Both methods preserved class-wise AUROC and average precision. Platt scaling
changed some 0.5 decisions and the pooled micro ranking. A prevalence
predictor can score very low on ECE while providing no within-label ranking. [Calibration comparison](results/figures/calibration_comparison.png) · [Paired intervals](results/tables/calibration_paired_ci.csv)

![Fold-10 reliability diagrams for the primary CNN, with marker size reflecting bin support](results/figures/reliability.png)

## Error analysis

At the fixed cutoff the uncalibrated CNN missed 321 of 550 MI-positive ECGs
and 158 of 262 HYP-positive ECGs. HYP had the lowest CNN average precision
(0.640), and isolated HYP was missed in 47 of 56 records. The exploratory
age-group macro AUROC was 0.910 for ages 40–59 and 0.855 for ages 80–89.
The 90+ group had only 32 ECGs and three eligible labels. The recorded-sex
groups had 1,110 and 1,048 ECGs, respectively. Sample composition and label
prevalence constrain comparisons. [Confusion matrices](results/figures/confusion_matrices.png) · [Co-occurrence errors](results/figures/error_analysis.png) · [Subgroup estimates](results/tables/subgroups.csv)

![Two 12-lead examples from the training set collected in PTB-XL](results/figures/ecg_waveforms.png)

Waveform figure adapted from PTB-XL (Wagner et al.) under CC BY 4.0.

## Reproducibility

Run from the repository root with Python 3.12. The baseline, both neural
models, calibration, all 500 bootstrap draws, and 11 figures were executed
on Linux CPU using PyTorch 2.7.1+cpu. CUDA and Apple MPS are supported
device selections and were untested in this execution.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1  # Linux CPU
python -m pip install -r requirements.txt

python scripts/download_data.py
python -m src.data.ptbxl
python -m pytest -q

python train.py --config configs/baseline.yaml --run runs/reproduction --device cpu
python train.py --config configs/cnn.yaml --run runs/reproduction --device cpu
python train.py --config configs/resnet.yaml --run runs/reproduction --device cpu
python calibrate.py --run runs/reproduction
python evaluate.py --run runs/reproduction --output runs/reproduction/results --device cpu
```

On macOS omit the Linux CPU-wheel line. On CUDA systems install a compatible
PyTorch 2.7.1 build and pass `--device cuda`. The scripts also accept
`--device mps` and `--device auto`. Use fresh paths for repeated experiments.
The notebook can be opened with an optional Jupyter installation and reads
the training cache only. [Training-set EDA](notebooks/exploratory_analysis.ipynb)

The repository includes aggregate outputs and provenance. [Detailed report](docs/experimental_report.md) · [Metric tables](results/tables/) · [Experiment metadata](results/metrics/experiment.json) · [한국어 학습 가이드](docs/learning_guide_ko.md)

## Limitations

Results come from one historical ECG dataset, one official split, and one
training seed. Full-cohort bootstrap intervals quantify conditional
test-sample uncertainty. They do not estimate retraining variability
or transportability to other acquisition settings. Diagnostic labels are
derived from recorded annotations. The 100 Hz inputs and global pooling can
obscure short or fine-scale features. Some reliability bins and demographic
groups have low support. Clinical threshold selection would require a
defined workflow, target population, and costs.

## Future work

Evaluate prespecified training seeds and a wider receptive field ablation
using validation data. Compare 100 and 500 Hz with matched cohort and epoch
selection. Reserve separate calibration patients or use cross-fitting
before external validation, where shifts in prevalence and acquisition can
be measured.

## References

- Wagner et al. (2022). PTB-XL v1.0.3, PhysioNet. [Dataset DOI](https://doi.org/10.13026/kfzx-aw45)
- Wagner et al. (2020). PTB-XL, a large publicly available electrocardiography dataset. Scientific Data 7, 154. [Paper](https://doi.org/10.1038/s41597-020-0495-6)
- Strodthoff et al. (2021). Deep learning for ECG analysis: benchmarks and insights from PTB-XL. IEEE Journal of Biomedical and Health Informatics. [Paper](https://doi.org/10.1109/JBHI.2020.3022989)
- He et al. (2016). Deep residual learning for image recognition. CVPR. [Paper](https://doi.org/10.1109/CVPR.2016.90)
- Guo et al. (2017). On calibration of modern neural networks. ICML. [Paper](https://proceedings.mlr.press/v70/guo17a.html)
- Platt (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. [Paper](https://www.microsoft.com/en-us/research/publication/probabilistic-outputs-for-support-vector-machines-and-comparisons-to-regularized-likelihood-methods/)
