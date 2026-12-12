# Subject-Independent EEG Emotion Recognition on DEAP

Comparing raw-signal, connectivity and spectral deep-learning models for binary valence classification under leave-one-subject-out evaluation, with an attribution analysis for each model.

**Team project** · Zewail City of Science and Technology · Status: **under revision.** The recorded results are being re-checked; see [Results](#results).

---

## Overview

An emotion classifier for EEG is useful only if it works on people it has never seen. Within-subject accuracy on DEAP is routinely high because trials from the same session share electrode impedance, baseline amplitude and individual spectral signatures. This project therefore evaluates only **subject-independent** generalisation. Every model is trained on 30 subjects and tested on the 31st, rotating through all subjects.

The second aim is interpretability. Each model is paired with an attribution method suited to its input representation. The question is whether the evidence a model relies on is physiologically plausible, rather than whether a heat map can be produced.

## Research question

> Which EEG representation (raw multichannel signals, inter-channel connectivity, or time–frequency images) supports the best cross-subject valence classification on DEAP, and do the features each model attends to agree with known neural correlates of valence?

## Dataset

| | |
|:--|:--|
| Source | [DEAP: A Database for Emotion Analysis using Physiological Signals](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/) (Koelstra et al., 2012). Access requires signing the EULA; the data are **not** included here. |
| Version used | Preprocessed Python release: 32 EEG channels, 128 Hz, 40 one-minute music-video trials per subject |
| Subjects | 31 of 32. Subject 4 is excluded for persistent high-amplitude ocular artefacts. |
| Target | Binary valence, with self-rating > 5 as high and ≤ 5 as low |
| Samples | 1,240 trials (31 × 40) |

## Methodology

```mermaid
flowchart LR
    A["DEAP preprocessed<br/>32 subjects × 40 trials<br/>32 ch × 8,064 samples"] --> B["Exclude subject 4<br/>Remove 3 s pre-trial baseline<br/>→ 7,680 samples"]
    B --> C["Subject-wise z-score"]
    C --> D1["Raw sequences<br/>32 × 7,680"]
    C --> D2["Pearson connectivity<br/>32 × 32 per trial"]
    C --> D3["Time–frequency /<br/>band-power features"]
    D1 --> M1["ZhaoCNN · CNN-BiLSTM-MHSA · ERTNet"]
    D2 --> M2["PearsonLSTM"]
    D3 --> M3["Transformer-BiLSTM<br/>AlexNet + PCA + SVM"]
    M1 & M2 & M3 --> E["Leave-one-subject-out<br/>31 folds"]
    E --> X["Attribution analysis"]
```

**Preprocessing** ([`EDA_Preprocessing_Team14.ipynb`](EDA_Preprocessing_Team14.ipynb)): the 3-second pre-stimulus baseline is removed, each subject's signals are z-scored with that subject's own statistics, and valence ratings are binarised at 5.

**Representations and models present in this repository**

| Representation | Model | Notebook | Author |
|:--|:--|:--|:--|
| Raw 32-channel sequences | **ZhaoCNN**: 1-D convolution (64 filters, kernel 125) followed by two dense layers | [`Nadeen_ZhaoCNN.ipynb`](Nadeen_ZhaoCNN.ipynb) | Nadeen Mahmoud |
| Raw 32-channel sequences | **CNN-BiLSTM-MHSA**: convolutional front end, bidirectional LSTM, multi-head self-attention | [`Abdulrahman CNN-BiLSTM with Multi-Head Self-Attention.ipynb`](Abdulrahman%20CNN-BiLSTM%20with%20Multi-Head%20Self-Attention.ipynb) | Abdelrahman Elsayed Hassan |
| 32 × 32 Pearson correlation matrix per trial, read row-wise as a sequence | **PearsonLSTM**: 2-layer LSTM (64 hidden, dropout 0.3) | [`Nadeen_PearsonLSTM.ipynb`](Nadeen_PearsonLSTM.ipynb) | Nadeen Mahmoud |
| Raw 32-channel sequences | **ERTNet** | [`Nadeen_ERTNet.ipynb`](Nadeen_ERTNet.ipynb), [`ERTNet_Colab (1).ipynb`](ERTNet_Colab%20%281%29.ipynb) | Nadeen Mahmoud, Khaled Mohsen |
| Band power and hemispheric asymmetry | **Transformer-BiLSTM** with dual temporal attention; **AlexNet + PCA + SVM** | [`updated-finalized-xai-proj-karimwael.ipynb`](updated-finalized-xai-proj-karimwael.ipynb) | Karim Wael |
| Sequences | **CNN-RNN** (Keras) | [`CNN RNN Model Abdelrahman.ipynb`](CNN%20RNN%20Model%20Abdelrahman.ipynb) | Abdelrahman Elsayed Hassan |

An earlier version of this README listed thirteen architectures, including EEGNet, SOGPCN, 4D-aNN and AMDET. Only the models above have code in this repository.

**Attribution methods**

| Method | Applied to | Purpose |
|:--|:--|:--|
| Gradient saliency, aggregated per channel | ZhaoCNN, PearsonLSTM | Which electrodes drive the decision |
| Integrated Gradients, Feature Ablation (Captum) | ZhaoCNN, PearsonLSTM, ERTNet | Path-integrated and perturbation-based checks on the saliency ranking |
| Connectivity difference maps | PearsonLSTM input | Mean high-valence minus low-valence correlation structure |
| Scalp topographic maps (MNE), Grad-CAM | Models in Karim Wael's notebook | Spatial and time–frequency localisation |

## Evaluation protocol

Leave-one-subject-out (`sklearn.model_selection.LeaveOneGroupOut`, grouped by subject), 31 folds, reporting the mean of per-subject test accuracies. For the protocol to be valid, **each fold must start from freshly initialised weights.** Otherwise a model tested on subject *k* has already been trained on subject *k* in an earlier fold.

## Results

Figures below are copied from the executed notebook outputs. No experiment was re-run for this README.

| Model | Mean LOSO accuracy | Fresh model per fold? | Status |
|:--|--:|:--:|:--|
| ZhaoCNN | 74.27% (min 15.0%, max 95.0%); a separate run recorded 70.08% | Yes | Valid under the protocol |
| CNN-BiLSTM-MHSA | 72.66% (min 15.0%, max 95.0%) | Yes | Valid under the protocol |
| PearsonLSTM | 78.63% and 79.76% in two runs | **No** | **Optimistic.** The model and optimiser are created once, before the fold loop, so every fold after the first is evaluated on a subject the model has already trained on. Needs re-running with per-fold initialisation. |
| ERTNet | 54.45% ([`ertnet_results.csv`](ertnet_results.csv)) | Yes | Valid under the protocol, but the file has 32 per-subject rows, so this run appears to include subject 4 |
| Transformer-BiLSTM | 72.01% accuracy | — | Different split; not comparable with LOSO |
| AlexNet + PCA + SVM | 67.08% accuracy | — | Different split; not comparable with LOSO |

The previous README reported **79.92%** for PearsonLSTM. That value does not appear in any notebook output and has been withdrawn.

**What can be stated now.** Under a correctly executed LOSO protocol, a raw-signal 1-D CNN reaches about 70–74% mean accuracy, a CNN-BiLSTM with self-attention about 73%, and ERTNet about 54%. Per-subject accuracy ranges from 15% to 95% for both, so the mean conceals very large between-subject variance.

**Interpretability findings** (qualitative, from notebook figures): channel-level attributions for the raw-signal models concentrate on frontal and parietal electrodes. This is consistent with the frontal-asymmetry literature on valence. Because the strongest connectivity model is affected by the protocol issue above, its attribution maps should be re-generated before drawing conclusions from them.

## Limitations

- **Protocol:** PearsonLSTM results are inflated by weight carry-over between folds (see above).
- **No baseline:** majority-class accuracy per held-out subject is not reported, so the gain over chance is not yet quantified. The share of high-valence trials differs from subject to subject, so chance level is not 50% for each fold.
- **Epochs and model selection:** training runs a fixed number of epochs with no inner validation split. The PearsonLSTM learning-curve cell tracks loss on the held-out subject, which must not be used for model selection.
- **Variance:** results come from single runs without seeds or confidence intervals.
- **Reproducibility:** notebooks read an intermediate `preprocessed_data.npz` that is generated in the preprocessing notebook but not versioned; package versions are not pinned.

## Reproducing

1. Request DEAP access and download `data_preprocessed_python`.
2. Run [`EDA_Preprocessing_Team14.ipynb`](EDA_Preprocessing_Team14.ipynb) to produce `preprocessed_data.npz` (raw sequences, Pearson matrices, labels).
3. Run a model notebook. A CUDA GPU is assumed (`.cuda()` calls).

Main dependencies: Python 3.10+, PyTorch, Captum, scikit-learn, NumPy, SciPy, Matplotlib, MNE (topomaps).

## Repository structure

```text
EDA_Preprocessing_Team14.ipynb        loading, EDA, preprocessing, model comparison summary
EDA_and_Preprocessing.ipynb           earlier EDA notebook
Nadeen_ZhaoCNN.ipynb                  ZhaoCNN + attributions
Nadeen_PearsonLSTM.ipynb              PearsonLSTM + attributions
Nadeen_PearsonLSTM&ZhaoCNN.ipynb.ipynb  combined run
Nadeen_ERTNet.ipynb, ERTNet_Colab (1).ipynb   ERTNet
Abdulrahman CNN-BiLSTM with Multi-Head Self-Attention.ipynb
CNN RNN Model Abdelrahman.ipynb
updated-finalized-xai-proj-karimwael.ipynb    Transformer-BiLSTM, AlexNet+PCA+SVM, topomaps
ertnet_results.csv                    per-subject ERTNet accuracies
```

## Contributors

[Nadeen Mahmoud](https://github.com/NadeenMahmoud-DSAI) · Abdelrahman Elsayed Hassan · [Khaled Mohsen](https://github.com/KhaledMohsenAlenna) · [Karim Wael](https://github.com/karimwael-source)

## References

- S. Koelstra et al., "DEAP: A Database for Emotion Analysis using Physiological Signals," *IEEE Trans. Affective Computing*, 3(1), 2012.
- M. Sundararajan, A. Taly, Q. Yan, "Axiomatic Attribution for Deep Networks," *ICML*, 2017.
- R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization," *ICCV*, 2017.
