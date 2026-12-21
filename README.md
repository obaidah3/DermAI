# DermAI — Multimodal Skin Lesion Classification and Comparative Learning Study

**Project type:** Reproducible, seven-class dermoscopic image classification and comparative experimental study  
**Primary dataset:** HAM10000  
**Project status:** Phase I Stages 1–7 completed; Phase II Parts 1–4 executed and reviewed using versioned candidate evidence. Phase II Parts 1, 3, and 4 retain candidate/review statuses in their audit records; final publication and coursework packaging remain separate tasks.  
**Phase I selected model:** `S6_ResNet18_Fusion`  
**Phase II best required neural model:** `MLP_Feedforward_Multimodal` under nested lesion-group CV  
**Intended audience:** AID427 teaching staff, evaluators, teammates, and researchers reproducing the experiment.  
**README version:** Consolidated Phase I–II update v2  
**Last documentation update:** 21 December 2026  
**Clinical status:** Research/education only. **Not** a clinical diagnostic system.

> **Critical distinction:** Phase I's **0.610948** is mean development-CV macro-F1 for `S6_ResNet18_Fusion`; **0.678871525** is that Phase I model's one-time 2,000-image locked-test macro-F1. Phase II's best neural mean nested-CV macro-F1 is **0.523685** on 6,447 development images, with pooled OOF macro-F1 **0.525582**. These are different experiments and cohorts; do not compare Phase II OOF scores against the Phase I final-test score as if they were matched test results.

---

## Contents

1. [At a glance](#1-at-a-glance)
2. [Scientific question and project scope](#2-scientific-question-and-project-scope)
3. [Dataset, labels, and metadata](#3-dataset-labels-and-metadata)
4. [Study design and leakage safeguards](#4-study-design-and-leakage-safeguards)
5. [Complete experimental pipeline](#5-complete-experimental-pipeline)
6. [Stage-by-stage implementation and evidence](#6-stage-by-stage-implementation-and-evidence)
7. [Model configurations](#7-model-configurations)
8. [Results and controlled comparisons](#8-results-and-controlled-comparisons)
9. [Final test: interpretation and error analysis](#9-final-test-interpretation-and-error-analysis)
10. [Evaluation metric definitions](#10-evaluation-metric-definitions)
11. [Storage, artifact provenance, and SHA-256 verification](#11-storage-artifact-provenance-and-sha-256-verification)
12. [Reproduction instructions](#12-reproduction-instructions)
13. [Submission package structure](#13-submission-package-structure)
14. [Official AID427 grading-sheet mapping](#14-official-aid427-grading-sheet-mapping)
15. [Scientific limitations and responsible use](#15-scientific-limitations-and-responsible-use)
16. [Troubleshooting and recovery](#16-troubleshooting-and-recovery)
17. [Research references](#17-research-references)
18. [Final pre-submission audit](#18-final-pre-submission-audit)
19. [Provenance and change-control notes](#19-provenance-and-change-control-notes)

---

## 1. At a glance

DermAI studies seven-way classification of dermoscopic lesions using a traceable sequence of **exploratory data analysis → preprocessing → classical baselines → dimensionality reduction → feature selection → transfer-learning / metadata fusion → one-time locked testing → post-hoc analysis and documentation**.

| Item | Evidence-backed value |
|---|---|
| Source collection | HAM10000, 10,015 dermoscopic images |
| Diagnosis classes | 7 |
| Development/train partition | 8,015 images, 5,975 unique `lesion_id` groups |
| Final held-out partition | 2,000 images, 1,495 unique `lesion_id` groups |
| Split | 80/20 by image count, with **no shared lesion IDs** between partitions |
| Development comparison | Five-fold `StratifiedGroupKFold` using `lesion_id`, seed 42 |
| Primary development selection metric | Mean **macro-F1** across the five validation folds |
| Classical baseline | Frozen ImageNet ResNet-18 512D features + balanced RBF-SVM |
| Selected final architecture | Partially fine-tuned ResNet-18 + tabular metadata fusion |
| Extra tabular predictors | `age`, `sex`, `localization` only |
| Final test protocol | Freeze architecture/settings; train on the 8,015 development rows; evaluate the 2,000 holdout images **once** |
| Final test correct / incorrect | 1,628 / 372 predictions |
| Final test macro-F1 | **0.6788715249811569** |
| Final test accuracy | **0.814** (81.40%) |
| Final test balanced accuracy | **0.7016243179197797** |
| Final test macro one-vs-rest ROC-AUC | **0.960495135584334** |
| Phase II Part 1 clustering sample | 3,000 development observations; two representation tracks |
| Best Part 1 model-assisted clustering | Average-linkage Agglomerative; ARI **0.659568**, NMI **0.419745**, Silhouette **0.525844** |
| Part 1 DBSCAN model-assisted track | 4 clusters; 959/3,000 noise points; coverage **68.03%** |
| Phase II Part 3 nested-CV cohort | 6,447 images, 4,781 lesion groups; previously inspected 1,568-row Phase II V1 holdout excluded |
| Phase II Part 3 protocol | Nested 5-fold `StratifiedGroupKFold`; 3 inner grouped folds per outer-training partition |
| Best required Phase II neural model | Feedforward multimodal MLP; mean fold Macro-F1 **0.523685 ± 0.021894** |
| Phase II Part 3 pooled OOF Macro-F1 | **0.525582** (6,447 images) |
| Phase II Part 4 audit | 17/17 checks; metrics recomputed from saved OOF predictions; no retraining |
| Updated IEEE manuscript | 16-page Phase I–II PDF; final author/TA/template review still required |

**What this project establishes:** Within its particular lesion-disjoint training/CV protocol, **partial CNN fine-tuning and image–metadata fusion improved mean macro-F1 over the frozen-feature SVM baseline**. It does **not** establish clinical reliability, patient-level independence, or a controlled final-test comparison for every baseline.

### Questions examined

- What happens to classification performance when 512 frozen image-embedding dimensions are retained, reduced, or selected?
- Can supervised, task-specific fine-tuning outperform a frozen ImageNet representation under matched group-aware CV?
- Does adding age, sex, and anatomical localization improve development performance relative to image-only models?
- Under the chosen fixed compute budget, does weighted focal loss improve upon weighted cross-entropy?
- Which diagnosis categories are most often confused, and how much uncertainty remains in the fixed held-out sample?
- How do K-Means, Agglomerative, Fuzzy C-Means, SOM and DBSCAN behave under frozen-image and model-assisted probability representations?
- How do Feedforward/Feedback MLP, RBF Neural Network, LVQ and ANFIS compare under nested lesion-group CV, with PSO confined to inner training folds?

### Scope boundaries

The project is an academic **comparative analysis**. It does not implement a clinically approved diagnostic workflow, segment lesions, perform external hospital testing, validate fairness by demographic subgroup, or demonstrate probability calibration. Although Grad-CAM code is optionally available in Stage 6, **the published results do not establish that a Grad-CAM experiment was performed**.

---

## 2. Scientific question and project scope

### Motivation

Dermoscopic images include visually similar lesion categories and strong class imbalance. Simple overall accuracy may conceal errors in underrepresented classes. Furthermore, multiple photographs of the **same lesion** can make random image-level splits overly optimistic. This project therefore emphasizes:

1. **Lesion-disjoint** partitioning and development CV.
2. Class-sensitive metrics, especially **macro-F1** and per-class recall.
3. Fit-on-training-only preprocessing/selection, to avoid information leakage.
4. Comparable classical-model experiments before adding more complex architectures.
5. Immutable artifacts, cryptographic checksums, explicit reviewer gates, and a **single final holdout**.

### Project outputs

- Reproducible Colab/Jupyter notebooks and approved stage artifacts.
- Class distributions and EDA findings.
- Cleaned metadata and 224 × 224 preprocessed image archive.
- Frozen ResNet-18 embeddings and baseline model CV tables.
- Linear/nonlinear dimensionality-reduction visualizations and CV results.
- Filter/wrapper/embedded/metaheuristic feature-selection comparisons.
- Group-aware CV results for fine-tuned CNNs and multimodal fusion.
- Locked final model, test predictions, test metrics, confusion and ROC analyses.
- Phase II clustering assignments, composition/purity summaries, metrics, FCM tuning and DBSCAN search outputs.
- Phase II nested-CV neural-model results, pooled OOF predictions, per-class reports, confusion matrices, PSO histories and audit files.
- Part 4 reconciled evaluation metrics, 500-replicate lesion-cluster bootstrap intervals, ROC/confusion figures and QA evidence.
- Comprehensive Phase I–II technical report, updated 16-page IEEE-style research-paper PDF/DOCX, and a separate related-work comparison CSV.

---

## 3. Dataset, labels, and metadata

### 3.1 Source and acquisition

- Dataset: **HAM10000** — *Human Against Machine with 10,000 training images*.
- Primary dataset article: Tschandl, Rosendahl, and Kittler, *Scientific Data*, 2018, DOI [`10.1038/sdata.2018.161`](https://doi.org/10.1038/sdata.2018.161).
- In the Stage 2 acquisition notebook, the data are obtained via `kagglehub` using the dataset handle `kmader/skin-cancer-mnist-ham10000`.
- The expected source metadata file is `HAM10000_metadata.csv`, and input images are matched by their `image_id` basename.
- Do **not** upload or redistribute the image archive in the coursework ZIP unless the instructor expressly requires it and the applicable dataset terms permit it.

### 3.2 Diagnosis classes

| Code | Class name | Notes |
|---|---|---|
| `akiec` | Actinic keratoses / intraepithelial carcinoma | A distinct HAM10000 diagnosis group |
| `bcc` | Basal cell carcinoma | Distinct diagnostic group |
| `bkl` | Benign keratosis-like lesions | Includes keratosis-like conditions |
| `df` | Dermatofibroma | Distinct diagnostic group |
| `mel` | Melanoma | Especially important to inspect false negatives |
| `nv` | Melanocytic nevi | Numerically dominant category in HAM10000 |
| `vasc` | Vascular lesions | Distinct diagnostic group |

**Canonical order used in model outputs and probability columns:**

```python
LABELS = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
```

The order matters for `confusion_matrix(..., labels=LABELS)`, class-index mapping, probability-column naming (`prob_akiec`, ...), multiclass metrics, and interpretation of plots.

### 3.3 Metadata fields and leakage policy

The approved predictive metadata features are:

| Predictor | Type | Preparation |
|---|---|---|
| `age` | Numeric | Coerce to numeric, median-impute and scale using the training partition |
| `sex` | Categorical | Fit one-hot encoder on training partition; ignore unseen categories at transform time |
| `localization` | Categorical | Fit one-hot encoder on training partition; ignore unseen categories at transform time |

These columns **must never be used as predictors**:

- `dx`: ground-truth target.
- `image_id`: unique image identifier.
- `lesion_id`: grouping and anti-leakage identifier.
- `dx_type`: diagnosis-confirmation/provenance field, not an approved predictive variable.

In **Stage 2 Part 4**, a preprocessing object is fitted on the overall approved **training split only** before transforming held-out metadata. In **Stage 6 CV**, tabular preprocessing is refitted **separately within each CV training fold** so that its validation fold remains untouched. These are different stages serving different evaluation purposes; no validation-fold-specific preprocessing may be fitted globally for a CV estimate.

### 3.4 Train/test partition

| Partition | Images | Lesion groups | Role |
|---|---:|---:|---|
| Development/train | 8,015 | 5,975 | CV, algorithm comparisons, final model fitting |
| Held-out test | 2,000 | 1,495 | **One-time, final locked-model assessment** |
| Total | **10,015** | **7,470** | Original analysis collection |

The notebook's checks confirm no train/test intersection in `image_id` **or** `lesion_id`. **Patient-level disjointness cannot be asserted** because the available experimental protocol does not provide a trustworthy independent `patient_id` for that purpose.

---

## 4. Study design and leakage safeguards

### 4.1 Experimental chronology

```text
HAM10000 source + metadata
       |
       v
Stage 1: Dataset audit and EDA
       |
       v
Stage 2: Cleaning -> image preprocessing -> fixed group-disjoint split
         -> train-fitted metadata preprocessing
       |
       v
Stage 3: Frozen ImageNet ResNet-18 embeddings (512D)
         -> classical model baselines (development CV)
       |
       +--------------+-----------------+
       |              |                 |
       v              v                 v
Stage 4: FR       Stage 5: FS      Stage 6: fine-tuned CNNs
(PCA, LDA,       (filters,          + image/metadata fusion
SVD, nonlinear)  wrappers,          + focal-loss ablation
                 embedded, GA/PSO)       |
       |              |                 |
       +--------------+-----------------+
                      |
                      v
             Matched development CV comparison
                      |
                      v
             Choose ONE architecture on CV
                      |
                      v
             PRE-TEST MODEL LOCK
                      |
                      v
             Train locked model on all TRAIN
                      |
                      v
             ONE held-out test on 2,000 images
                      |
                      v
Stage 7: Read-only analysis of SAVED Phase-I test predictions,
         confidence intervals, related work, technical reporting

PHASE II (separate development experiments; do not reopen the Phase-I test)
       |
       +--> Part 1: five clustering methods on 3,000 development observations
       |
       +--> Part 2: reuse the already completed Stage 4 nonlinear-reduction evidence
       |
       +--> Part 3: nested 5-fold lesion-group CV on 6,447 rows;
       |            PSO/selection confined to 3 inner folds
       |
       +--> Part 4: read-only metric reconciliation from saved OOF predictions
```

### 4.2 Group-aware validation

The full-data baseline, full-data reduction, full-data selection, and Stage 6 development evaluations use the **same five** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` folds. `groups = lesion_id`, and the data order and class-count audit are cross-checked against Stage 3's approved fold design.

Core properties:

- All images from one lesion remain on the same side of any train/validation fold.
- Each development image appears in exactly one validation fold for each full 5-fold experiment.
- Model fitting, metadata transforms, supervised feature selection and preprocessing are done without access to the corresponding validation labels.
- **Final test** data were not used to rank candidates, tune epochs, select hyperparameters, or revise decisions.
- Development CV results serve **model selection**; the best-selected CV score is not an unbiased external generalization estimate.

### 4.3 Compact studies are separate studies

Some computationally intensive methods cannot be compared economically across all 8,015 training images. Stages 4 and 5 therefore also use a **distinct, group-sampled compact cohort of 1,273 training images**. Its results are compared **only within that cohort and its assigned folds**; the compact baseline is much lower than the full-data baseline and cannot be used to rank methods across sample sizes.

Stage 4's 2D visualization uses a separate **class-enriched sample of 435 distinct training lesions**. Its class balance is deliberately not representative of deployment prevalence. Silhouette, ARI, NMI, and neighborhood-preservation statistics on this sample are **exploratory diagnostics**, not final classifier metrics.

### 4.4 Test lifecycle

1. Stage 2 fixed and published a lesion-disjoint 80/20 partition.
2. Stages 3–5 and Stage 6 **development** used training-only CV.
3. Stage 6 development candidate scores and QA were reviewed and published.
4. The selected candidate was frozen as `S6_ResNet18_Fusion`, with a persistent `stage6_final_model_lock.json` recording experiment identity, CV signature, training metadata digest, seed and four-epoch policy.
5. Only **after lock authorization** did Stage 6 train the fixed candidate on the entire 8,015-image training partition and evaluate the 2,000-image held-out test.
6. Stage 7 reopened **saved predictions**, not the model's inference path. It recomputed metrics only to check the locked final artifact and prepare analysis. **This is not a second test inference.**

The test has now been **used**. Reopening it to modify the model, thresholds, or architecture would invalidate the claim of an untouched final benchmark. Future model improvements would require a prospectively defined new external assessment.

---

## 5. Complete experimental pipeline

| Stage | Main activity | Deliverable type | Evaluation treatment |
|---|---|---|---|
| S1 | EDA: classes, metadata, missingness, repeat lesions, image integrity | Notebook, visual summaries | Descriptive; no model fit |
| S2.1 | Metadata cleaning and preservation of provenance | Clean metadata + audit | No train/test leakage |
| S2.2 | RGB, 224×224 aspect-preserving padded PNGs | ZIP, per-image manifest + SHA hashes | Same deterministic image preprocessing |
| S2.3 | 80/20 lesion-disjoint partition | CSV split, audit | Test sealed |
| S2.4 | Age/sex/localization encoding | Features, fitted transformer, schema | Fit on approved train only |
| S3.1 | Frozen ResNet-18 representation | 512D embeddings + metadata-linked IDs | ImageNet pretrained, no skin-task fine-tuning |
| S3.2 | Seven classical baselines | Group-CV fold metrics, OOF diagnostics | Full training group CV |
| S4 | Linear/nonlinear FR + visual and cluster analyses | Reduction, CV, plots, 17 artifacts | 25 full + 12 compact CV fits |
| S5 | Filter/wrapper/embedded/GA/PSO FS | Selected feature indices, CV, stability, 18 artifacts | 35 full + 18 compact outer fits |
| S6 development | Five modeling variants, one classical + four CNN | 25 grouped CV fits, OOF probabilities, QA | 5 matched folds; **no test** |
| S6 final | Single locked model and single test | Model weights, transformer, predictions, metrics | **2,000-image held-out test once** |
| S7 | Reconcile metrics; seven-class/error/ROC/CI analysis; literature; report | 24 candidate artifacts | **Read-only analysis**; no new training/test inference |
| P2-1 | K-Means, Agglomerative, Fuzzy C-Means, SOM, DBSCAN | 3,000-observation clustering study; assignments, metrics, tuning and audit | Frozen-image PCA50 and supervised OOF-Hellinger (model-assisted) tracks |
| P2-2 | Reuse the eight requested nonlinear reduction methods | Existing Stage 4 methods/plots/coverage | No redundant rerun; Phase I Stage 4 evidence is reused |
| P2-3 | Feedforward/Feedback MLP, RBF-NN, LVQ1, ANFIS; PSO for RBF/LVQ | Nested-CV folds, OOF predictions, per-class reports, confusion/ROC, tuning histories | 5 outer grouped folds; 3 inner grouped folds; 6 models including RBF-SVM reference |
| P2-4 | Recompute metrics, reconcile fold/pooled values, bootstrap, figures | Evaluation tables, 500-replicate lesion bootstrap, 17-check audit | Read-only; no retraining and no holdout scoring |

**FR** = feature reduction/dimensionality reduction; **FS** = feature selection; **OOF** = out-of-fold predictions.

---

## 6. Stage-by-stage implementation and evidence

### Stage 1 — Exploratory Data Analysis

Notebook: `DermAI_Phase1_Stage1_EDA.ipynb`.

- Inspect raw metadata schema and examples.
- Check nulls, duplicate rows, `image_id` uniqueness and diagnosis consistency within lesion groups.
- Plot diagnosis frequencies and detect class imbalance.
- Explore age, sex, localization and lesion repetition.
- Verify images are discoverable and associated with metadata.
- Inspect a sample for dimensions, unreadable images and visible image artifacts.
- Display two visual examples per diagnosis for qualitative sanity checking.

**Interpretation:** This is descriptive inspection of an image dataset; it must not be interpreted as a learned diagnostic model or evidence of clinical validity.

### Stage 2 — Cleaning, image preprocessing, splitting, metadata preprocessing

The four logical parts are independently reviewed and published. Original files are not overwritten.

**Part 1: Data Cleaning** — recommended notebook `DermAI_Phase1_Stage2_Part1_Data_Cleaning_With_Report.ipynb`.

- Read `HAM10000_metadata.csv`; validate expected rows/columns and image IDs.
- Create a cleaned working copy, rather than altering the raw source.
- Coerce age to numeric while preserving missingness for later **train-fitted** imputation.
- Preserve diagnosis, image identifier, lesion grouping and category information for auditing.
- Publish cleaned metadata only after checks and human review.
- Published folder: `Stage2/Part1_DataCleaning/`.

**Part 2: Image Preprocessing** — `DermAI_Phase1_Stage2_Part2_Image_Preprocessing.ipynb`.

- Check that each metadata `image_id` corresponds to one source JPEG.
- Correct EXIF orientation, convert to RGB, preserve aspect ratio, resize and **center-pad without cropping** to 224 × 224.
- Write deterministic PNGs at `images/<image_id>.png` into `preprocessed_images_224x224.zip`.
- Record `processed_images_manifest.csv` with relative paths and per-output SHA-256 hashes.
- Check all **10,015** image outputs and source/manifest counts.
- Published folder: `Stage2/Part2_ImagePreprocessing/`.

**Part 3: Fixed Data Splitting** — `DermAI_Phase1_Stage2_Part3_Data_Splitting.ipynb`.

- Construct a stratified, group-aware approximately 80/20 split using lesion IDs and class-aware checks.
- Explicitly verify zero shared image IDs, zero shared lesion IDs and all seven classes in partitions.
- Publish `train_metadata.csv`, `test_metadata.csv`, split assignments/audit.
- **Treat the test file as sealed** through stages 3–6 development.
- Published folder: `Stage2/Part3_DataSplitting/`.

**Part 4: Metadata Preprocessing** — recommended notebook `DermAI_Phase1_Stage2_Part4_Metadata_Preprocessing_Fixed_QA.ipynb`.

- Numeric: age median imputation, followed by scaling.
- Categoricals: sex and localization one-hot encoding with handling of unseen categories.
- Fit transformations using **train**, apply them to **test** without refitting.
- Preserve image ID alignment and verify no missing transformed values.
- Publish training/test metadata-feature CSVs, `metadata_preprocessor.joblib`, schema and audit.
- Published folder: `Stage2/Part4_MetadataPreprocessing/`.

### Stage 3 — Frozen image features and classical baselines

**Part 1: Image Feature Extraction** — `DermAI_Phase1_Stage3_Part1_Image_Feature_Extraction.ipynb`.

- Start from the approved 224×224 PNG archive and fixed train/test lists.
- Apply ImageNet normalization and **frozen ImageNet-pretrained ResNet-18** feature extraction.
- Use pooled **512-dimensional** `float32` embeddings, with output order aligned by `image_id` and `lesion_id`.
- Save `train_image_embeddings_resnet18.npz`, `test_image_embeddings_resnet18.npz` plus config/audit. The test embeddings were created during Stage 3 extraction, but **not used to train or rank models**.
- Published folder: `Stage3/Part1_ImageFeatureExtraction/`.

**Part 2: Baseline Models** — `DermAI_Phase1_Stage3_Part2_Baseline_Models.ipynb`.

- Group-aware five-fold development CV on the **8,015 training images**.
- Seven baseline combinations: image-based Logistic Regression, Random Forest, RBF-SVM; metadata-based Logistic Regression, Random Forest, RBF-SVM; and an image dummy classifier.
- Track accuracy, balanced accuracy, macro-F1, class-specific behavior, CV variability and overfitting indicators.
- Extended evaluation reported **35 fitted CV models plus diagnostic refits**, with **32/32 QA** and **19 published files**.
- Best classical image-based model: `image__RBFSVM`, mean macro-F1 **0.515954 ≈ 0.5160**, mean accuracy **≈ 0.7166**.
- Relevant published folder: `Stage3/Part2_BaselineModels/ExtendedEvaluation_v1/`.
- Core files: `baseline_cv_fold_metrics.csv`, `baseline_cv_fold_design.csv`, `baseline_cv_audit.json`.

**Caution:** A high ROC-AUC from a Random Forest does not compensate for markedly weaker macro-F1 from its fixed hard-label decisions. The class imbalance makes single-metric rankings unreliable.

### Stage 4 — Complete Dimensionality Reduction (FR)

Notebook: `DermAI_Phase1_Stage4_Complete_Dimensionality_Reduction.ipynb`.

Algorithms implemented and assessed:

1. Principal Component Analysis (**PCA**).
2. Linear Discriminant Analysis (**LDA**).
3. Truncated Singular Value Decomposition (**SVD**).
4. **KernelPCA**.
5. Original **SNE** (separate from t-SNE).
6. **t-SNE**.
7. **UMAP**.
8. **Metric MDS**.
9. **Nonmetric MDS**.
10. **Isomap**.
11. **Locally Linear Embedding (LLE)**.

Design and facts:

- 2D embedding visualizations use **435 class-enriched, distinct training lesions**, not the held-out test.
- Exploratory KMeans clustering and trustworthiness comparisons study layout quality; they do not directly measure diagnosis accuracy.
- Full-data grouped CV: PCA32, PCA64, SVD64, LDA6, UMAP16 — **25 completed model fits**.
- Separate group-safe compact nonlinear study: **1,273 training images, 12 completed fits**.
- Approved results: **20/20 QA**, **17 artifact files**.

| Full-data method | Features / components | Mean CV macro-F1 |
|---|---:|---:|
| Original ResNet-18 features + RBF-SVM | 512 | **0.5160** |
| PCA + SVM | 64 | **0.5019** |
| SVD + SVM | 64 | 0.4981 |
| PCA + SVM | 32 | 0.4884 |
| LDA + SVM | 6 | 0.4674 |
| UMAP + SVM | 16 | 0.3062 |

**Interpretation:** PCA64 achieved a relatively small macro-F1 decrease while reducing 512 dimensions to 64 (**87.5% reduction**). Its CV score does not prove it is preferable in every compute or clinical setting. No direct full-vs-compact leaderboard is valid.

Published folder: `Stage4/Complete_DimensionalityReduction/`.

### Stage 5 — Complete Feature Selection (FS)

Notebook: `DermAI_Phase1_Stage5_Complete_Feature_Selection.ipynb`.

**Filter techniques:** ANOVA F-test, Mutual Information, Chi-Square (after a train-fitted nonnegative transform) and Variance ranking.

**Wrapper techniques:** Sequential Forward Selection and Backward Elimination, evaluating subset cardinalities correctly through an inner lesion-group-aware fitness function.

**Embedded techniques:** Logistic SGD with L1, L2 and Elastic Net penalties, selecting the largest coefficient-importance scores. **L2 does not induce exact zeros; L2 top-k is a post-estimator ranking.**

**Metaheuristics:** Genetic Algorithm (**GA**) and Particle Swarm Optimization (**PSO**), with finite, recorded search budgets and convergence traces. These are heuristics, not proofs of globally optimal subsets.

Design:

- Full-data study: seven selector methods × five folds = **35 fitted models**, selecting **64 of 512** original features per fit.
- Compact study: **1,273 training images**, six methods × three outer folds = **18 outer model fits**; 16 outer-training-selected ANOVA candidates; final subsets of 8 features.
- Nested, group-aware two-fold inner fitness uses a lightweight SGD logistic surrogate for forward/backward/GA/PSO; downstream outer validation uses the same RBF-SVM.
- Compact candidate screening is performed on outer-training data. Its inner fitness may be optimistic, but outer validation remains separate.
- Published with **27/27 QA** and **18 artifacts**.

| Full-data method | Mean CV macro-F1 |
|---|---:|
| **Original 512D baseline** (no selection) | **0.5160** |
| Variance top 64 | **0.4728** |
| ANOVA top 64 | 0.4592 |
| Elastic Net top 64 | 0.4552 |
| L2 coefficient ranking top 64 | 0.4545 |
| Mutual Information top 64 | 0.4524 |
| Chi-Square top 64 | 0.4461 |
| L1 coefficient ranking top 64 | 0.4427 |

**Best actual selector:** `Variance_64`; **best overall full-data model:** original 512D baseline. These are different claims. The compact GA/PSO results are not comparable with full-data results and are dependent on their restricted optimization budgets.

Published folder: `Stage5/Complete_FeatureSelection/`.

### Stage 6 — Advanced Development CV, model lock, final test

Source notebook: `DermAI_Phase1_Stage6_Complete_Model_Development_Evaluation.ipynb`. A later recovery variant, `DermAI_Phase1_Stage6_AutoSave_Recovery.ipynb`, adds persistent Drive caching of completed folds to survive Colab restarts. If both exist in a submission, **label the recovery notebook as the actual rerun version only when it is the executed source**; do not imply that both constitute independent experiments.

**Development models (five experiments):**

- `S6_FrozenFusion_SVM`: frozen 512D image features + fold-fitted metadata + balanced RBF-SVM.
- `S6_ResNet18_Image`: partially fine-tuned ResNet-18, image only.
- `S6_EfficientNetB0_Image`: partially fine-tuned EfficientNet-B0, image only.
- `S6_ResNet18_Fusion`: partially fine-tuned ResNet-18 with tabular metadata fusion.
- `S6_ResNet18_Fusion_Focal`: same fusion concept, weighted focal-loss ablation.

**Development methodology:** Five fixed, Stage-3-matched lesion-disjoint folds; **25 CV fits** (five classical fusion fits, twenty CNN fits), **4 fixed epochs per CNN fold** (80 aggregate GPU epochs). The same validation fold was not used to pick the best epoch. Metadata transformations and class weights were fit/derived from CV-training data, not its validation side. Each fold produced scores/probabilities and an audit cache. This is **development evidence**, not a held-out result.

**Selected final architecture:** `S6_ResNet18_Fusion` on highest mean five-fold macro-F1.

**Publication structure:**

```text
Stage6/Complete_ModelDevelopmentEvaluation/
├── DevelopmentCV_v1/           # 15 approved analysis artifacts
├── FinalTestLock/
│   └── stage6_final_model_lock.json
├── FinalLockedTest_v1/         # 7 final published artifacts
│   ├── stage6_final_model_lock.json
│   ├── stage6_final_locked_cnn_state.pt
│   ├── stage6_final_metadata_preprocessor.joblib
│   ├── stage6_final_test_metrics.json
│   ├── stage6_final_test_predictions.csv
│   ├── stage6_final_test_report.md
│   └── [final confusion-matrix figure; check actual filename]
└── _UnapprovedDevelopmentCVCheckpoints_v1/  # Optional recovery cache; not final publication
```

Do **not** claim the recovery cache is an approved result or that it contains trained CNN weights; the recovery mechanism stores verified per-fold prediction/metric snapshots. Use the final locked CNN weight artifact for the actual selected model.

The **FinalLockedTest_v1** results were published and verified in the Stage 6 run. The persistent lock and the published final model record are checked for agreement in Stage 7. Source code includes gates to prevent accidental test access before authorization.

### Stage 7 — Final analysis, related work, and documentation

Notebook: `DermAI_Phase1_Stage7_Complete_Final_Analysis_Research_Documentation.ipynb`.

This stage does **not** fit a model and does **not** re-run final test inference. It reads and verifies Stage 6's already-published predictions, final metrics, CV results and lock, then produces:

- Exact metric reconciliation against Stage 6 final JSON.
- Final-test per-class precision, recall, F1, specificity, support and OvR AUC.
- Confusion matrices in counts and normalized by the true-class row.
- Directional confusion-pair counts.
- Seven one-vs-rest ROC curves.
- **1,000 requested lesion-cluster bootstrap resamples** for descriptive 95% uncertainty intervals of macro-F1, accuracy and balanced accuracy (resampling by `lesion_id`, rejecting draws missing a class).
- Controlled cross-stage development CV table, distinct from the single-model final test table.
- Original six-source related-work table, official Phase I marking-sheet mapping and technical-report draft.
- An original Stage 7 **IEEE research manuscript DRAFT**; that original Stage 7 draft is distinct from the later updated 16-page Phase I–II IEEE manuscript listed in Section 13.

**Observed from last supplied Stage 7 execution export:** **32/32 QA**, **24 local candidate artifacts**, human-review gate completed, Drive publication **not yet shown**. The official publishing step is a separate opt-in Section 14. A reviewer should inspect the figures and the following publication acknowledgment before describing Stage 7 as archived:

```text
STAGE7 PUBLISHED + VERIFIED: .../Stage7/Complete_FinalAnalysisResearchDocumentation
Number of published files: 24
```

Publication folder, **once verified**: `Stage7/Complete_FinalAnalysisResearchDocumentation/`.

### Phase II — Parts 1–4

Phase II extends the same HAM10000 project. Its outputs are stored separately from Phase I and must not overwrite or be merged into the original Stage 1–7 artifacts.

#### Part 1 — Clustering Methods

**Required methods:** K-Means, Hierarchical Agglomerative Clustering, Fuzzy C-Means, Self-Organizing Map (SOM), and DBSCAN.

A 3,000-observation development sample was evaluated in two representation tracks:

1. **Frozen-image reference:** ResNet-18 features reduced to PCA-50. This is the less task-adapted visual representation and provides the comparison needed to understand how representation geometry affects clustering.
2. **Model-assisted representation:** Stage 6 out-of-fold class probabilities converted to a Hellinger representation (`Stage6_OOF_Hellinger`). This representation is derived from supervised classifier outputs. The clustering algorithms do not receive the `dx` labels as fit targets, but the representation itself contains task information learned from labelled training folds. It must therefore be described as **model-assisted clustering**, not pure label-free discovery.

Diagnosis labels are used only after clustering to calculate external agreement metrics (ARI and NMI). Silhouette, Davies–Bouldin and Calinski–Harabasz are internal metrics. For DBSCAN, coverage and noise ratio must be reported together with metrics calculated on non-noise observations.

**Frozen-image PCA-50 reference results:**

| Method | Clusters | Silhouette | ARI (all) | NMI (all) | Coverage |
|---|---:|---:|---:|---:|---:|
| K-Means | 7 | 0.085743 | 0.028459 | 0.099329 | 100% |
| Agglomerative (Ward) | 7 | 0.048190 | 0.056153 | 0.094732 | 100% |
| Fuzzy C-Means | 5 | 0.092974 | 0.049240 | 0.083100 | 100% |
| SOM BMU cells | 49 | 0.041464 | 0.008755 | 0.115218 | 100% |
| SOM 7 macro-clusters | 7 | 0.083938 | 0.023682 | 0.096922 | 100% |
| DBSCAN | No valid multi-cluster solution | N/A | 0.000000 | 0.000000 | 0% |

**Model-assisted Stage6 OOF-Hellinger results:**

| Method | Clusters | Silhouette | ARI (all) | NMI (all) | Coverage |
|---|---:|---:|---:|---:|---:|
| K-Means | 7 | 0.468112 | 0.430691 | 0.368497 | 100% |
| Agglomerative (average linkage) | 7 | **0.525844** | **0.659568** | **0.419745** | 100% |
| Fuzzy C-Means | 7 | 0.442943 | 0.409920 | 0.348215 | 100% |
| SOM BMU cells | 49 | 0.189858 | 0.049366 | 0.241302 | 100% |
| SOM 7 macro-clusters | 7 | 0.519784 | 0.510341 | 0.368699 | 100% |
| DBSCAN | 4 | 0.756896* | 0.437238 | 0.334234 | 68.03% |

`*` DBSCAN Silhouette is conditional on the 2,041 non-noise observations; it must not be compared as if all 3,000 observations were clustered. DBSCAN marked **959/3,000 (31.97%)** observations as noise. On non-noise observations only, ARI was **0.620293** and NMI was **0.583851**. Its all-sample ARI/NMI remain the appropriate overall external comparison when unassigned points are retained as a separate label.

Additional diagnostics:

- Fuzzy C-Means: fuzzifier `m=1.3`, fuzzy partition coefficient **0.877982**, mean maximum membership **0.912847**, mean membership entropy **0.235950**.
- SOM: quantization error **0.121831**, topographic error **0.037333**, **36,000** iterations. The 49 BMU cells and the derived seven macro-clusters are separate outputs and must not be conflated.
- Agglomerative selected average linkage by internal silhouette in the model-assisted representation; Ward was the corresponding frozen-image reference.
- The earlier Stage 4 exploratory K-Means visualization on 435 class-enriched lesions is retained as Phase I evidence. It is not the same sample or experiment as this 3,000-observation Phase II comparison.

**Interpretation:** Average-linkage Agglomerative obtained the highest all-sample ARI in the model-assisted track. The much lower ARI/NMI values in the frozen-image PCA-50 track show that representation choice materially changes clustering. The stronger Hellinger results do not demonstrate that a purely unsupervised algorithm independently discovered diagnoses, because the Hellinger representation comes from supervised out-of-fold predictions.

Candidate evidence folder: `DermAI/Phase2/Part1_Clustering_Refinement_v2/`. Key outputs include `v2_cluster_assignments.csv`, `v2_clustering_metrics.csv`, `v2_cluster_class_composition.csv`, `v2_cluster_purity_summary.csv`, `v2_fcm_tuning.csv`, `v2_dbscan_search.csv`, `v2_config.json`, `v2_audit.json`, and UMAP figures. The user-confirmed Drive inventory showed these files present; the run remains a candidate pending review rather than a claim of TA approval.

#### Part 2 — Nonlinear Dimensionality Reduction

Phase II requires Kernel PCA, SNE, t-SNE, UMAP, metric and non-metric MDS, Isomap, and LLE. These methods were already implemented in Phase I Stage 4 as part of the eleven-method dimensionality-reduction study (PCA, LDA, SVD plus the eight nonlinear methods). Phase II therefore **reuses the Stage 4 methods, plots, coverage table, metrics and audit evidence** rather than re-running the same transformations without a new scientific question.

| Phase II requested method | Existing evidence |
|---|---|
| Kernel PCA | Stage 4 KernelPCA |
| SNE | Stage 4 SNE (separate from t-SNE) |
| t-SNE | Stage 4 t-SNE |
| UMAP | Stage 4 UMAP |
| Metric MDS | Stage 4 metric MDS |
| Non-Metric MDS | Stage 4 nonmetric MDS |
| Isomap | Stage 4 Isomap |
| LLE | Stage 4 Locally Linear Embedding |

The existing Stage 4 work also contains the linear methods required in Phase I. No new Phase II standalone reduction run is claimed.

#### Part 3 — Neural Model Implementation and Hyperparameter Optimization

Part 3 compares the required neural model families and a classical reference using the approved Phase I training partition and frozen ResNet-18 embeddings plus fold-fitted metadata.

**V3.1 evaluation protocol:**

- Source: the approved 8,015-row Phase I TRAIN partition and aligned ResNet-18 embeddings.
- The deterministic Phase II V1 split was reconstructed. The previously inspected 20% subset (**1,568 rows**) was excluded from V3.1. Only the remaining **6,447 development images / 4,781 lesion groups** were used.
- Nested **5-fold `StratifiedGroupKFold`** formed the outer estimate; all **3 inner grouped folds** were used for hyperparameter/model selection within each outer-training partition.
- PSO tuning occurred separately inside each outer fold. No outer validation labels were used for tuning.
- The Phase I locked 2,000-image test was **never loaded**.
- Each development image received one pooled out-of-fold prediction per model.
- Checkpointing saved completed outer folds to Drive; the run tag and signature are stored in the configuration.

**Models:**

| Model | Implementation |
|---|---|
| Feedforward MLP | Multimodal ResNet-18 embedding + metadata branch; inner selection among four configurations |
| Feedback MLP | GRU-style recurrent hidden-state refinement of static embeddings; not a time-series forecasting model |
| RBF Neural Network | Gaussian radial-basis activations; MiniBatchKMeans centers; class-weighted multi-output Ridge output; row-wise softmax; PSO tuning |
| LVQ | LVQ1 competitive learning; balanced sampling, finite-value checks and PSO over PCA dimension, prototypes, learning rate and epochs |
| ANFIS | First-order Sugeno ANFIS, two Gaussian membership functions per input, `2^d` rules, input dimension selected from 3–6 |
| RBF-SVM reference | Multimodal class-balanced RBF-SVM; reference only, not the RBF Neural Network |

PSO used **8 particles × 6 iterations**. RBF and LVQ tuning evaluated all three inner folds; the MLP and ANFIS architecture/epoch choices were also made within inner grouped validation. For the RBF-SVM reference, the saved scores are softmax-normalized decision scores; they are **not calibrated probabilities**.

**Mean outer-fold results (mean ± standard deviation):**

| Model | Macro-F1 | Accuracy | Macro precision | Macro recall | Macro OvR AUC |
|---|---:|---:|---:|---:|---:|
| Feedforward multimodal MLP | **0.523685 ± 0.021894** | 0.763432 | 0.531158 | 0.529520 | 0.907327 |
| RBF-SVM multimodal reference | 0.515138 ± 0.023607 | 0.732114 | 0.578222 | 0.514205 | 0.872670 |
| Feedback GRU-style MLP | 0.506968 ± 0.016629 | 0.752953 | 0.510194 | 0.517344 | 0.895963 |
| RBF Neural Network + PSO | 0.423932 ± 0.023774 | 0.620068 | 0.390107 | 0.585120 | 0.881076 |
| LVQ1 + PSO | 0.338719 ± 0.061255 | 0.610431 | 0.353790 | 0.396169 | 0.794549 |
| ANFIS (Sugeno) | 0.282754 ± 0.047261 | 0.660645 | 0.279190 | 0.294428 | 0.785421 |

The feedforward MLP is the strongest **required neural model** in this nested-CV run. Its mean-fold Macro-F1 exceeds the RBF-SVM reference by **0.008547** only. The lesion-bootstrap intervals overlap (MLP **0.494364–0.549485**; RBF-SVM **0.486822–0.543963**), so no statistically established superiority is claimed.

The pooled OOF metrics differ slightly from the unweighted mean of fold metrics because the pooled score is recomputed across all 6,447 predictions:

| Model | Pooled OOF Macro-F1 | Accuracy | Macro OvR AUC |
|---|---:|---:|---:|
| Feedforward multimodal MLP | **0.525582** | 0.763456 | 0.903503 |
| RBF-SVM reference | 0.518299 | 0.732123 | 0.870917 |
| Feedback GRU-style MLP | 0.511412 | 0.752908 | 0.889375 |
| RBF Neural Network + PSO | 0.426178 | 0.619978 | 0.881490 |
| LVQ1 + PSO | 0.338309 | 0.610051 | 0.728284 |
| ANFIS (Sugeno) | 0.293366 | 0.660772 | 0.756343 |

**Overfitting and class-level observations:**

- Feedforward MLP mean training Macro-F1 was **0.951068**, against mean validation Macro-F1 **0.523685** (gap **0.427383**): a strong overfitting signal.
- Feedback GRU-style MLP gap was **0.391251**; RBF-SVM reference gap was **0.382897**.
- RBF Neural Network and LVQ had smaller gaps (**0.080229** and **0.096194**) but lower absolute Macro-F1.
- ANFIS had low training and validation Macro-F1 (**0.318028** and **0.282754**), consistent with underfitting in this configuration.
- For the feedforward MLP, per-class F1 was: `akiec` **0.3301**, `bcc` **0.5702**, `bkl` **0.5800**, `df` **0.2901**, `mel` **0.4663**, `nv` **0.8931**, `vasc` **0.5492**. The `df` recall was **0.2436**, illustrating the remaining minority-class difficulty.
- ANFIS had zero recall for `df` in this pooled OOF evaluation. This is reported as a weakness, not hidden by its overall accuracy.

Part 3 V3.1 audit recorded **17/17 checks passed** and finite normalized OOF probabilities for all six models. Its status remains `V3_1_NESTED_CV_CANDIDATE_PENDING_REVIEW`; QA success validates structural checks, not high model quality or TA approval.

#### Part 4 — Model Evaluation and Final Reconciliation

Part 4 is a **read-only** evaluation of the saved V3.1 OOF predictions. It performs no model retraining, no new inference, and no holdout scoring.

- Recomputed accuracy, error rate, macro precision, macro recall, macro-F1, weighted-F1 and macro OvR ROC-AUC.
- Reconciled pooled OOF metrics with the five outer-fold summary.
- Produced per-class metrics, raw and row-normalized confusion matrices, ROC curves, fold summaries, overfitting diagnostics and directional error tables.
- Computed **500 lesion-cluster bootstrap replicates** for descriptive uncertainty intervals.
- Verified the V3.1 source artifact hashes and data/lesion split consistency.
- Part 4 audit: **17/17 checks passed**; status `PART4_MODEL_EVALUATION_CANDIDATE_PENDING_REVIEW`.

For the best neural model, the pooled OOF lesion-bootstrap 95% interval for Macro-F1 was **0.494364–0.549485**. The corresponding RBF-SVM reference interval was **0.486822–0.543963**. These are descriptive intervals on this development cohort, not external-validation intervals and not a formal paired significance test.

The original Phase II V1 20% holdout had already been inspected before V3.1; it is deliberately excluded from the V3.1 tuning and scoring. Part 4 does not report a fresh independent Phase II test score. The Phase I locked 2,000-image test was not loaded.


---

## 7. Model configurations

### 7.1 Classical modeling baseline

| Property | Setting |
|---|---|
| Representation | ImageNet pretrained, frozen ResNet-18 pooled 512D image embeddings |
| Downstream model | `sklearn.svm.SVC` with RBF kernel |
| SVM settings in Stage 6 comparator | `C=1.0`, `gamma='scale'`, `class_weight='balanced'` |
| Train/validation | Same five grouped folds as Stage 3 |
| Pipeline fitting | Fit scaler and classifier on fold-training data only |
| Primary ranking metric | Mean validation macro-F1 |

**Comparability note:** Stage 6's frozen-feature fusion SVM uses `probability=True` and internally fitted SVM probability calibration, while Stage 3's baseline AUC diagnostic used decision scores. Avoid interpreting cross-stage AUC differences as solely due to metadata; their scoring protocols are not identical even when both report macro OvR AUC.

### 7.2 CNN and multimodal modeling

| Parameter / design | Stage 6 configuration |
|---|---|
| Source images | Stage 2 approved padded 224×224 RGB PNGs |
| Initialization | torchvision ImageNet1K pretrained weights |
| Image normalization | ImageNet mean `(0.485, 0.456, 0.406)`; SD `(0.229, 0.224, 0.225)` |
| ResNet-18 trainable part | `layer4` + new classifier; earlier backbone layers frozen |
| EfficientNet-B0 trainable part | Last three feature blocks + new classifier; earlier backbone layers frozen |
| Frozen BatchNorm | Earlier frozen backbone kept in eval mode during fine-tuning |
| Metadata features | Age median-imputed/scaled; sex and localization one-hot encoded |
| Metadata branch | Linear projection to 32D, ReLU, dropout 0.1 |
| Fusion | Concatenate 512D ResNet features with 32D tabular representation |
| Classification head | Dropout 0.25, linear output to 7 classes |
| Optimizer | AdamW |
| Backbone learning rate | `2e-5` |
| New head / metadata learning rate | `3e-4` |
| Weight decay | `1e-4` |
| Development epochs | Fixed at 4 per CV fold |
| Training batch size / evaluation batch size | 32 / 64 |
| Device | CUDA GPU; supplied Stage 6 log used an NVIDIA Tesla T4 |
| Precision | CUDA autocast mixed precision with GradScaler |
| Data augmentation | Training-only horizontal/vertical flips and mild color jitter |
| Class weights | Train-derived inverse-square-root frequency weights, normalized/clipped |
| Primary fusion loss | Weighted cross-entropy |
| Focal ablation | Weighted focal loss with `gamma=2.0` |
| Random seed | 42 (fold training uses seeded fold offsets) |

These are the **tested settings**, not an exhaustive search for the best architecture or a claim of complete end-to-end training of all pretrained network layers. The final model must be reproduced using the locked configuration and original source notebook, not approximate defaults.

### 7.3 Phase II neural-model configurations

| Component | Recorded V3.1 configuration | Validation boundary |
|---|---|---|
| Input | Frozen 512D ResNet-18 embeddings + age/sex/localization metadata | Metadata transforms fit within the relevant fold |
| MLP selection | Four configurations; dropout, weight decay, class-weight exponent and label smoothing varied | All 3 inner group folds inside each outer-training fold |
| Feedback model | GRU-style state refinement over static embeddings | Inner grouped validation; not sequence forecasting |
| RBF-NN | Gaussian centers, width scale and Ridge penalty; class-weighted multi-output Ridge output | PSO 8 particles × 6 iterations; all 3 inner folds |
| LVQ1 | PCA dimension, 1–5 prototypes/class, learning rate and 8–30 epochs searched | PSO 8 particles × 6 iterations; all 3 inner folds; finite-value gates |
| ANFIS | First-order Sugeno; two Gaussian MFs/input; `2^d` rules; `d=3..6` | Inner group validation chooses input dimension/epoch policy |
| RBF-SVM reference | Fixed `C=1`, class-balanced RBF-SVM; softmax-normalized decision scores | Reference model; scores not probability-calibrated |
| Outer estimate | 5-fold `StratifiedGroupKFold` | One OOF prediction per development image |

---

## 8. Results and controlled comparisons

### 8.1 Matched five-fold development CV

**The following scores use the training/development partition only**. They are mean fold macro-F1, except where explicitly identified as a distinct metric. Full-data S3–S6 comparisons use the same 8,015-image cohort and lesion-group CV design.

| Stage | Experiment | Dimensions or architecture | CV macro-F1 (mean) |
|---|---|---|---:|
| S3 | Original frozen embeddings + RBF-SVM | 512D | **0.5160** |
| S4 | PCA64 + RBF-SVM | 64 components | 0.5019 |
| S5 | Variance64 + RBF-SVM | 64 selected inputs | 0.4728 |
| S6 | Frozen embeddings + metadata SVM | Classical multimodal | 0.5240 |
| S6 | Fine-tuned ResNet-18 | Image-only CNN | 0.5976 |
| S6 | Fine-tuned EfficientNet-B0 | Image-only CNN | 0.5870 |
| **S6** | **Fine-tuned ResNet-18 + metadata** | **Selected fusion CNN** | **0.610948** |
| S6 | Fusion ResNet-18 + weighted focal loss | CNN ablation | 0.5986 |

Scores are rounded here except for the S6 locked-model 0.610948 mean. For full precision and standard deviations, see `stage6_cross_stage_comparison.csv` and `stage6_cv_summary.csv`. Full-cohort benchmarks must not be mixed with S4/S5 compact-study scores.

### 8.2 What changed relative to baseline?

- **Best baseline in Stage 3:** mean grouped-CV macro-F1 ≈ **0.515954**.
- **Best selected architecture in Stage 6:** mean grouped-CV macro-F1 ≈ **0.610948**.
- **Absolute matched-CV difference:** approximately **+0.094994** macro-F1.
- **Relative matched-CV gain:** approximately **18.41%**, computed as `(0.610948 − 0.515954) / 0.515954 × 100`.
- The gain belongs to this controlled **development CV comparison** and should not be described as a measured improvement between two separately tested final models.
- The metadata-fusion improvement over image-only ResNet-18 is **modest** and descriptive; a statistical proof of general superiority is not claimed.
- Weighted focal loss did **not** beat the weighted cross-entropy fusion variant under the chosen fixed four-epoch configuration. This is not a universal conclusion about focal loss.

### 8.3 Final, once-only, locked test

**Locked model:** `S6_ResNet18_Fusion`  
**Test images:** `2,000`  
**Correct:** `1,628`  
**Incorrect:** `372`

| Final held-out test metric | Value | Percentage |
|---|---:|---:|
| Macro-F1 | **0.6788715249811569** | **67.8872%** |
| Accuracy | **0.8140000000000000** | **81.40%** |
| Error rate | 0.18600000000000005 | 18.60% |
| Balanced accuracy | **0.7016243179197797** | **70.1624%** |
| Macro precision | 0.6679383087457841 | 66.7938% |
| Macro recall | 0.7016243179197797 | 70.1624% |
| Weighted F1 | 0.8185017670083659 | 81.8502% |
| Macro OvR ROC-AUC | **0.9604951355843340** | **96.0495% as an AUC-scale display, NOT accuracy** |

**Interpretation constraints:**

- Accuracy 81.40% means **1,628 correct classifications** out of 2,000 images at the model's fixed argmax decision rule.
- Macro-F1 weights seven diagnosis categories equally; it is **not** the same as accuracy.
- Balanced accuracy is the mean of per-class recalls and therefore equals macro recall in this single-label seven-class setting.
- Macro OvR ROC-AUC = 0.960495 is a **ranking/discrimination** metric; saying the model is “96% accurate” would be wrong.
- Test macro-F1 exceeded mean development-CV macro-F1, but these are **different cohorts**. Their difference does not prove or quantify improved out-of-distribution generalization.
- **No held-out S3/S4/S5 scores were reported.** The S3 0.5160 and S6 0.6789 numbers must **never** appear in a table labeled “final test model-vs-model gain.”


### 8.4 Phase II clustering comparison

Phase II Part 1 evaluated both a frozen-image PCA-50 representation and a model-assisted Stage6 OOF-Hellinger representation. The principal findings are:

- Average-linkage Agglomerative achieved the highest all-sample ARI (**0.659568**) and NMI (**0.419745**) in the model-assisted track.
- SOM's seven-macro-cluster output reached ARI **0.510341** and NMI **0.368699**; its 49 BMU cells are a separate, higher-cardinality representation.
- Fuzzy C-Means achieved FPC **0.877982** and mean maximum membership **0.912847** in the model-assisted representation.
- DBSCAN formed four clusters but marked **31.97%** of observations as noise. Its non-noise Silhouette (**0.756896**) is conditional on the 68.03% coverage and must be read with the noise ratio.
- The frozen-image PCA-50 track was materially weaker; DBSCAN did not find a valid multi-cluster solution there.

These results are specific to the two tested representations, 3,000-observation sample, preprocessing, and parameter search. They do not establish that model-assisted clustering is label-free or that the selected hyperparameters are globally optimal.

### 8.5 Phase II nested-CV model comparison

The primary V3.1 score is the **mean of the five outer-fold Macro-F1 values**. The pooled OOF score is also reported, but it is a different aggregation of the same 6,447 out-of-fold predictions. See the tables in Section 6 for both.

The feedforward multimodal MLP is the best required neural implementation by mean outer-fold Macro-F1 (**0.523685 ± 0.021894**). The RBF-SVM reference is close (**0.515138 ± 0.023607**). The observed mean difference (**0.008547**) is descriptive, and the overlapping lesion-bootstrap intervals do not support a claim of statistically confirmed superiority.

The required RBF Neural Network, LVQ1 and ANFIS models were implemented and evaluated, but their Macro-F1 values were lower in this run. Their inclusion demonstrates method implementation and provides a comparative result; it does not imply that every required architecture achieved competitive predictive quality.

### 8.6 Phase II uncertainty and evaluation boundary

Part 4 used 500 lesion-cluster bootstrap replicates on pooled OOF predictions. It produced descriptive 95% intervals for all six models. These intervals quantify resampling variation conditional on the evaluated development observations and grouping, not external generalization, patient-level independence, or model-selection uncertainty.

No Phase II final independent test score is reported. The previously inspected Phase II V1 20% holdout was excluded from V3.1, and the Phase I 2,000-image locked test was not loaded. The Phase I locked score remains a historical result for `S6_ResNet18_Fusion`, not a validation result for the Phase II MLP/RBF/LVQ/ANFIS models.


---

## 9. Final test: interpretation and error analysis

### 9.1 Most frequent directional mistakes

Stage 7's review record identifies the following test-set confusion directions:

| True class → predicted class | Misclassified images |
|---|---:|
| `nv → mel` | 79 |
| `mel → nv` | 46 |
| `nv → bkl` | 39 |
| `bkl → mel` | 30 |
| `mel → bkl` | 29 |

- `nv ↔ mel` accounts for **125 of 372** total image-level test errors, approximately **33.6%**.
- The `mel → nv` direction represents melanoma cases predicted as nevi **within this research dataset**; it is especially important to disclose when discussing missed malignant cases. It is not a clinical sensitivity estimate for a population.
- Raw error counts should be interpreted alongside **class support**, row-normalized confusion and per-class recall, because image-level totals reflect unequal class prevalence.
- Multiple images may belong to the same lesion, so the number of mistakes does not necessarily equal the number of independent patients or lesions affected.

The authoritative **complete** class tables and figures are generated in Stage 7:

```text
stage7_final_per_class_metrics.csv
stage7_final_confusion_counts.csv
stage7_final_confusion_row_normalized.csv
stage7_top_confusion_pairs.csv
stage7_confusion_counts.png
stage7_confusion_normalized.png
stage7_per_class_metrics.png
stage7_roc_ovr.png
stage7_common_confusions.png
```

**Important:** This README does not invent per-class recalls, confidence intervals or confusion cells not visible in the supplied execution record. These must be taken from the above approved files when available.

### 9.2 Uncertainty estimates

Stage 7 requests **1,000** lesion-cluster bootstrap draws, drawing `lesion_id` groups with replacement. Each accepted resample must contain all seven true classes; its macro-F1, accuracy and balanced accuracy are recomputed from **saved predictions only**. Descriptive 95% intervals use the 2.5th and 97.5th percentiles.

These intervals reflect conditional variability in this fixed sample. They **do not** correct for unobserved same-patient dependence, collection-site shift, representativeness, model-selection uncertainty, clinical prevalence or distribution shift. See `stage7_lesion_bootstrap_ci.csv` for numerical limits; no unsupported bounds are claimed in this README.

### 9.3 Interpretation hierarchy

1. **First:** Macro-F1 and per-class recall, especially for less-represented categories.
2. **Second:** Raw and row-normalized confusion matrices, with explicit error directions.
3. **Third:** Overall accuracy, balanced accuracy and macro precision/weighted F1.
4. **Fourth:** Per-class and macro OvR ROC-AUC as discrimination evidence, not a substitute for threshold/clinical analysis.
5. **Finally:** Discuss uncertainty, overfitting indicators, cohort differences and external validity.
6. For Phase II, report nested outer-fold means and pooled OOF metrics separately; do not label either as an independent test result.
7. For model-assisted clustering, disclose that the Hellinger representation comes from supervised OOF class probabilities. Report all-sample ARI/NMI and DBSCAN coverage/noise alongside conditional non-noise metrics.

---

## 10. Evaluation metric definitions

Let `C = 7` classes, `N` evaluated images, and per-class `TP_c`, `FP_c`, `FN_c`, `TN_c` refer to class `c` under one-vs-rest interpretation.

| Metric | Definition / interpretation |
|---|---|
| Accuracy | `sum(correct predictions) / N` |
| Error rate | `1 − accuracy` |
| Precision, class `c` | `TP_c / (TP_c + FP_c)` |
| Recall / sensitivity, class `c` | `TP_c / (TP_c + FN_c)` |
| Specificity, class `c` | `TN_c / (TN_c + FP_c)` |
| F1, class `c` | `2 × precision_c × recall_c / (precision_c + recall_c)` |
| Macro-F1 | Arithmetic mean of **seven per-class F1 scores** |
| Macro precision | Arithmetic mean of **seven per-class precisions** |
| Macro recall | Arithmetic mean of **seven per-class recalls** |
| Balanced accuracy | Mean class recall for this task; numerically equals macro recall |
| Weighted F1 | Mean class F1 weighted by class support |
| Macro OvR ROC-AUC | Mean of seven one-vs-rest ROC-AUC scores using class probabilities/scores |
| CV score | Mean of metrics computed on each of **five** lesion-disjoint validation folds |

Zero-division behavior for per-class hard-label metrics is recorded in the notebooks (`zero_division=0`), and the class order is fixed by `LABELS`. All reported rates in the source JSON files are proportions in `[0, 1]`; multiplying by 100 is **only for display**.

### Confusion matrix conventions

- **Rows:** Actual diagnosis.
- **Columns:** Predicted diagnosis.
- **Diagonal:** Correct classifications.
- **Off-diagonal:** Directional misclassifications.
- **Row-normalized matrix:** Each cell is divided by the number of images of that actual class, allowing rare-class patterns to be seen more fairly.

### Overfitting versus underfitting

The notebooks report training-versus-validation macro-F1, fold variability, and CNN training-loss histories. A large train–validation gap can be **evidence consistent with overfitting**, but it is not sufficient on its own to establish its cause. A low training score can be consistent with underfitting, data difficulty, class weighting or a small fixed training budget. Report observations rather than categorical diagnoses without further evidence.

---

## 11. Storage, artifact provenance, and SHA-256 verification

### 11.1 Canonical Google Drive root

```text
/content/drive/MyDrive/DermAI/Phase1/
```

**Published-directory map:**

```text
DermAI/
└── Phase1/
    ├── Stage1/                             # EDA and any saved descriptive outputs
    ├── Stage2/
    │   ├── Part1_DataCleaning/
    │   ├── Part2_ImagePreprocessing/
    │   │   ├── preprocessed_images_224x224.zip
    │   │   ├── processed_images_manifest.csv
    │   │   └── image_preprocessing_audit.json
    │   ├── Part3_DataSplitting/
    │   │   ├── train_metadata.csv
    │   │   ├── test_metadata.csv
    │   │   └── splitting_audit.json
    │   └── Part4_MetadataPreprocessing/
    ├── Stage3/
    │   ├── Part1_ImageFeatureExtraction/
    │   │   ├── train_image_embeddings_resnet18.npz
    │   │   ├── test_image_embeddings_resnet18.npz
    │   │   └── feature_extraction_audit.json
    │   └── Part2_BaselineModels/
    │       └── ExtendedEvaluation_v1/
    │           ├── baseline_cv_fold_metrics.csv
    │           ├── baseline_cv_fold_design.csv
    │           └── baseline_cv_audit.json
    ├── Stage4/
    │   └── Complete_DimensionalityReduction/
    │       ├── stage4_full_cv_summary.csv
    │       └── stage4_audit.json
    ├── Stage5/
    │   └── Complete_FeatureSelection/
    │       ├── stage5_full_cv_summary.csv
    │       └── stage5_audit.json
    ├── Stage6/
    │   └── Complete_ModelDevelopmentEvaluation/
    │       ├── DevelopmentCV_v1/
    │       │   ├── stage6_cv_fold_metrics.csv
    │       │   ├── stage6_cv_summary.csv
    │       │   ├── stage6_cv_oof_predictions.csv
    │       │   ├── stage6_cross_stage_comparison.csv
    │       │   └── stage6_development_audit.json
    │       ├── FinalTestLock/
    │       │   └── stage6_final_model_lock.json
    │       ├── FinalLockedTest_v1/
    │       │   ├── stage6_final_model_lock.json
    │       │   ├── stage6_final_locked_cnn_state.pt
    │       │   ├── stage6_final_metadata_preprocessor.joblib
    │       │   ├── stage6_final_test_metrics.json
    │       │   ├── stage6_final_test_predictions.csv
    │       │   └── stage6_final_test_report.md
    │       └── _UnapprovedDevelopmentCVCheckpoints_v1/  # Optional
    └── Stage7/
        └── Complete_FinalAnalysisResearchDocumentation/    # Local QA: 32/32; verify Drive publication separately
            ├── stage7_audit.json
            ├── stage7_final_technical_report.md
            ├── stage7_ieee_research_manuscript_DRAFT.md
            ├── stage7_final_per_class_metrics.csv
            ├── stage7_final_confusion_counts.csv
            ├── stage7_lesion_bootstrap_ci.csv
            └── [remaining Stage 7 analysis artifacts]

DermAI/
└── Phase2/
    ├── Part1_Clustering_Refinement_v2/
    │   ├── v2_cluster_assignments.csv
    │   ├── v2_clustering_metrics.csv
    │   ├── v2_cluster_class_composition.csv
    │   ├── v2_cluster_purity_summary.csv
    │   ├── v2_fcm_tuning.csv
    │   ├── v2_dbscan_search.csv
    │   ├── v2_config.json
    │   └── v2_audit.json
    ├── Part2_NonlinearReduction/
    │   └── [reuses Phase I Stage4 evidence; no duplicate run claimed]
    ├── Part3_Neural_Models_Refinement_v3_1/
    │   ├── part3_v3_1_nested_cv_summary.csv
    │   ├── part3_v3_1_pooled_oof_metrics.csv
    │   ├── part3_v3_1_oof_predictions.csv
    │   ├── part3_v3_1_per_class_metrics.csv
    │   ├── part3_v3_1_overfitting_diagnostics.csv
    │   ├── part3_v3_1_nested_tuning_history.csv
    │   ├── part3_v3_1_pso_convergence.csv
    │   ├── part3_v3_1_config.json
    │   └── part3_v3_1_audit.json
    └── Part4_Model_Evaluation/
        ├── part4_pooled_oof_metrics_recomputed.csv
        ├── part4_nested_cv_summary_reconciled.csv
        ├── part4_per_class_metrics.csv
        ├── part4_lesion_cluster_bootstrap_ci.csv
        ├── part4_confusion_matrices.png
        ├── part4_oof_roc_curves.png
        ├── part4_audit.json
        └── [remaining reconciliation artifacts]
```

This is a **logical map, not an exhaustive file listing** of every stage. The true inventory is the directory contents plus each approved audit manifest; never assume the presence of a file solely because it is depicted above.

### 11.2 Hash verification contract

- Upstream files are checked against the **previously approved** audit's SHA-256 entries.
- A candidate stage writes files locally first and computes hashes.
- A reviewer gate explicitly precedes publication.
- Publication uses preflight no-overwrite checks, temporary `.part` copies where implemented, then byte-for-byte hash comparison at the destination.
- An existing different file is **not silently replaced**.
- Local scratch (`/content/dermai_work/`) is **not** an archival storage location; it may disappear on a Colab runtime reset.
- Stage 6 persistent recovery snapshots, if present, are **not** the same thing as an approved publication.

**Sample read-only verifier (run after mounting Drive in Colab):**

```python
from pathlib import Path
import hashlib, json

ROOT = Path('/content/drive/MyDrive/DermAI/Phase1')

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

checks = [
    (ROOT / 'Stage5/Complete_FeatureSelection', 'stage5_audit.json'),
    (ROOT / 'Stage6/Complete_ModelDevelopmentEvaluation/DevelopmentCV_v1',
     'stage6_development_audit.json'),
    (ROOT / 'Stage7/Complete_FinalAnalysisResearchDocumentation',
     'stage7_audit.json'),
]

for folder, audit_name in checks:
    audit_path = folder / audit_name
    assert audit_path.is_file(), f'Missing audit: {audit_path}'
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    assert all(audit['quality_checks'].values()), f'Failed QA: {audit_path}'
    for name, expected_sha in audit['files_sha256'].items():
        artifact = folder / name
        assert artifact.is_file(), f'Missing artifact: {artifact}'
        assert sha256_file(artifact) == expected_sha, f'Hash mismatch: {artifact}'
    print('VERIFIED:', folder)
```

**Note:** This verifies the stage-local manifests only. Earlier-stage input audit schemas may use other key names (e.g., ZIP archive SHA fields). Follow their own approved code rather than assuming a uniform JSON schema for every Stage 2 output.

### 11.3 Source-of-truth files

| Question | Authoritative source |
|---|---|
| Exact split/membership | `Stage2/Part3_DataSplitting/train_metadata.csv`, `test_metadata.csv`, `splitting_audit.json` |
| Image bytes and hashes | `Stage2/Part2_ImagePreprocessing/processed_images_manifest.csv`, ZIP, image audit |
| Baseline fold protocol | `Stage3/.../ExtendedEvaluation_v1/baseline_cv_fold_design.csv` |
| Stage 3 baseline scores | `baseline_cv_fold_metrics.csv` |
| Stage 4 full CV | `stage4_full_cv_summary.csv` |
| Stage 5 full CV | `stage5_full_cv_summary.csv` |
| Stage 6 per-fold scores | `DevelopmentCV_v1/stage6_cv_fold_metrics.csv` |
| Stage 6 comparative development table | `DevelopmentCV_v1/stage6_cross_stage_comparison.csv` |
| Exact final model identity | `FinalLockedTest_v1/stage6_final_model_lock.json` |
| Final inference weights | `FinalLockedTest_v1/stage6_final_locked_cnn_state.pt` |
| Final tabular transform | `FinalLockedTest_v1/stage6_final_metadata_preprocessor.joblib` |
| Final scalar metrics | `FinalLockedTest_v1/stage6_final_test_metrics.json` |
| Final individual predictions | `FinalLockedTest_v1/stage6_final_test_predictions.csv` |
| Final per-class/error/CI tables | Published Stage 7 output CSVs |
| Stage 7 technical report | `stage7_final_technical_report.md` |
| Phase II clustering results | `Phase2/Part1_Clustering_Refinement_v2/v2_clustering_metrics.csv` |
| Phase II clustering assignments | `Phase2/Part1_Clustering_Refinement_v2/v2_cluster_assignments.csv` |
| Phase II neural CV summary | `Phase2/Part3_Neural_Models_Refinement_v3_1/part3_v3_1_nested_cv_summary.csv` |
| Phase II pooled OOF metrics | `Phase2/Part3_Neural_Models_Refinement_v3_1/part3_v3_1_pooled_oof_metrics.csv` |
| Phase II tuning history | `Phase2/Part3_Neural_Models_Refinement_v3_1/part3_v3_1_nested_tuning_history.csv` |
| Phase II evaluation audit | `Phase2/Part4_Model_Evaluation/part4_audit.json` |
| Phase II per-class/bootstrap metrics | `part4_per_class_metrics.csv`, `part4_lesion_cluster_bootstrap_ci.csv` |
| Updated IEEE bonus manuscript | `DermAI_Updated_IEEE_Research_Paper_Phase_I_II.pdf` and `.docx` |
| Related-work comparison matrix | `DermAI_Related_Work_Comparison.csv` |

---

## 12. Reproduction instructions

### 12.1 Recommended execution environment

- **Google Colab** for access to the original Google Drive artifacts and notebook code.
- **CUDA GPU** for Stage 6 CNN development/final training; CPU is adequate for Stage 7 analysis.
- Python / notebooks with NumPy, pandas, scikit-learn, Matplotlib, SciPy, Pillow, PyTorch, torchvision, joblib, kagglehub and the method-specific libraries for Stage 4 (such as `umap-learn`). Additional dependencies are imported by their individual notebooks.
- A supplied Stage 6 run logged **PyTorch `2.14.1+cu130`, torchvision `0.29.1+cu130`, scikit-learn `1.6.1`, GPU `Tesla T4`**. Stage 7 logged scikit-learn `1.6.1`. These are **observed runtime versions, not a complete pinned environment lockfile**.

**Important:** Cloud packages and pretrained-weight download URLs can change. Reproduce using the exact notebooks, audit files, frozen settings and saved artifacts. Do not claim bitwise reproducibility across GPU kernels or Colab builds without actually checking it.

### 12.2 Access and setup

1. Obtain access to the **same Google Drive account and approved DermAI artifact tree**; directory names and case must match.
2. Open the required `.ipynb` in Google Colab.
3. Enable a GPU **only** for GPU-dependent Stage 6 cells.
4. Mount Drive using the notebook's existing `drive.mount('/content/drive')` step.
5. Confirm exact input files, audit manifests and SHA checks before proceeding.
6. Follow each notebook's **human-review checkpoint**; previously approved outputs must not be overwritten.

### 12.3 Reproduction by stage

| Stage | Run / analysis | Expected terminal evidence |
|---|---|---|
| S1 | Inspect and visualize original dataset | Valid source metadata/images and EDA figures |
| S2.1 | Clean metadata | QA and approved clean handoff |
| S2.2 | Create padded 224×224 PNGs | 10,015 processed and verified images |
| S2.3 | Make lesion-disjoint split | 8,015 train / 2,000 test, zero shared lesions |
| S2.4 | Fit metadata preprocessing on train | Transformer and aligned feature files |
| S3.1 | Produce frozen 512D embeddings | Verified train/test embedding arrays |
| S3.2 | Evaluate seven baselines | Matched 5-fold CV and baseline audit |
| S4 | Run reduction studies | 11 methods, 25 full + 12 compact fits, 20/20 checks |
| S5 | Run FS studies | 35 full + 18 compact outer fits, 27/27 checks |
| S6 dev | Run five experiments | 25 CV fits, source checks, approved development artifacts |
| S6 locked test | **Do not run again** | Read the already-published lock, weights, results and predictions |
| S7 | Read published Phase-I predictions, build report | 32/32 local QA; Drive publication must be separately verified |
| P2-1 | Run/read clustering V2 candidate | Two representation tracks; 5 algorithms; 3,000 observations; inspect `v2_audit.json` |
| P2-2 | Reuse Stage 4 nonlinear-reduction evidence | Map all eight nonlinear methods to Stage 4 outputs; no redundant rerun |
| P2-3 | Reproduce nested neural comparison only if required | 6,447 rows; 5 outer × 3 inner group folds; resume from version-matched checkpoints |
| P2-4 | Read-only evaluation reconciliation | 17/17 checks; recomputed OOF metrics; no training or holdout scoring |

**To inspect or reproduce the completed project responsibly:** prefer the archived results and Stage 7 **read-only** analysis. Do **not** rerun the Stage 6 final test gate after inspecting its result. If training is redone for demonstration, label it a separate development experiment and do not treat the original 2,000-image test as fresh.

### 12.4 Stage 6 checkpoint recovery

When the active Colab runtime resets, `/content/dermai_work/` may be lost. The modified `DermAI_Phase1_Stage6_AutoSave_Recovery.ipynb` stores fold-level snapshots at:

```text
/content/drive/MyDrive/DermAI/Phase1/Stage6/
  _UnapprovedDevelopmentCVCheckpoints_v1/
```

Each fold cache is bound to the run signature, expected validation image IDs, SHA hashes, scores and experiment/fold identity. On restart, the notebook can skip verified folds and retrain missing ones. **Do not reuse snapshots after changing training settings or data.** Recovery caches are not a replacement for the final model weights or officially published CV package.

### 12.5 Static validation without touching the model

Use the existing Stage 7 notebook to check saved predictions, class labels, probability normalization, group separation, test metric reconciliation, figures and literature tables. This reads `stage6_final_test_predictions.csv` as a **published scientific artifact**. It does not invoke a CNN, compute fresh inference, or alter a checkpoint.

---

## 13. Phase I–II submission package structure

The submission-assembly notebook is `DermAI_AID427_Phase1_Download_Submission.ipynb`. Its implementation is in `DermAI_Phase1_Build_Submission_ZIP.py` and is designed to run on Drive **after Stage 7 is published**. It validates Stage 6 development and Stage 7 audit manifests, then creates a ZIP and `MANIFEST_SHA256.csv`.

**Expected ZIP organization** (the real contents depend on which files are available in Drive):

```text
DermAI_AID427_Phase1_Submission.zip
├── README.md                              # This file; ADD to package root
├── README_SUBMISSION.txt                 # Generated by the packager
├── MANIFEST_SHA256.csv                   # Generated filename/byte-length/hash list
├── SKIPPED_ITEMS.txt                     # Generated exclusions/missing optional items
├── 01_Final_Analysis_and_Report/
│   └── Stage7/Complete_FinalAnalysisResearchDocumentation/
│       ├── stage7_final_technical_report.md
│       ├── stage7_ieee_research_manuscript_DRAFT.md
│       ├── stage7_final_per_class_metrics.csv
│       ├── stage7_final_confusion_counts.csv
│       ├── stage7_roc_ovr.png
│       ├── stage7_audit.json
│       └── ...
├── 02_Model_Development_CV/
│   └── Stage6/Complete_ModelDevelopmentEvaluation/DevelopmentCV_v1/
│       ├── stage6_cv_fold_metrics.csv
│       ├── stage6_cv_summary.csv
│       ├── stage6_cross_stage_comparison.csv
│       └── ...
├── 03_Locked_Final_Test/
│   └── Stage6/Complete_ModelDevelopmentEvaluation/FinalLockedTest_v1/
│       ├── stage6_final_test_metrics.json
│       ├── stage6_final_test_predictions.csv
│       ├── stage6_final_model_lock.json
│       └── ...
├── 04_Stage3_Baselines/
├── 05_Stage4_Reduction/
├── 06_Stage5_Selection/
├── 07_EDA_and_Preprocessing/
├── 08_Executed_Notebooks/               # Only if .ipynb files reside under Phase1
├── 09_Cover_Sheets/                      # Phase I and Phase II official forms
├── 10_Phase2_Clustering/
│   └── Part1_Clustering_Refinement_v2/
├── 11_Phase2_Neural_Models/
│   └── Part3_Neural_Models_Refinement_v3_1/
├── 12_Phase2_Evaluation/
│   └── Part4_Model_Evaluation/
├── 13_Phase2_Nonlinear_Reduction_Evidence/
│   └── Reused_Stage4_Evidence/
├── 14_IEEE_Research_Paper/
│   ├── DermAI_Updated_IEEE_Research_Paper_Phase_I_II.pdf
│   ├── DermAI_Updated_IEEE_Research_Paper_Phase_I_II.docx
│   └── DermAI_Related_Work_Comparison.csv
```

**Critical packaging limitation:** The existing packager adds notebooks only if they are actually located under `DermAI/Phase1/`. Notebooks stored elsewhere in Colab or `MyDrive` will **not** be automatically included. Export the **executed** notebooks (with outputs) from Colab and add them before submission. A source-only `.ipynb` is not the same as a notebook containing proof of execution.

**Also:** The existing submission builder's default `README_SUBMISSION.txt` is *not* this comprehensive `README.md`. Place this file at the **ZIP root** manually or modify the packager to include it. It is not included merely by saving a copy in `Phase1/` unless the builder explicitly adds it.

### 13.1 Essential deliverables

- [ ] Official Phase I and Phase II cover sheets, completed with approved team details.
- [ ] Executed notebooks for each required Phase I and Phase II experiment, with outputs visible where requested.
- [ ] Comprehensive Phase I–II technical report (`DermAI_Comprehensive_Technical_Report_Phase_I_II.docx` and PDF).
- [ ] Phase I Stage 3–7 approved metrics, feature-reduction/selection tables, final locked-test files and analysis.
- [ ] Phase II Part 1 clustering assignments, composition/purity tables, V2 metrics, tuning logs, configuration and audit.
- [ ] Phase II Part 2 evidence map to the eight nonlinear Stage 4 methods.
- [ ] Phase II Part 3 V3.1 nested-CV fold metrics, pooled OOF predictions, per-class reports, confusion matrices, PSO histories, configuration and audit.
- [ ] Phase II Part 4 metric reconciliation, ROC/confusion figures, overfitting diagnostics, lesion bootstrap intervals and audit.
- [ ] Updated IEEE research paper PDF/DOCX. The current generated PDF is **16 pages**; authorship, final IEEE-template compliance and TA acceptance remain to be checked.
- [ ] Related-work comparison matrix (`DermAI_Related_Work_Comparison.csv`).
- [ ] SHA manifests/audits and this updated `README.md`.
- [ ] 5–10 minute presentation video explaining the idea, implementation, results and limitations.
- [ ] Optional model weights (`.pt`) only if the evaluator requests trained-model deliverables.

### 13.2 Do not accidentally submit

- Original or processed **10,015-image dataset ZIP** when not required.
- Massive raw feature archives / temporary data files solely for reconstruction.
- Unverified **console-recovered** Stage 6 CSVs (file names containing `UNVERIFIED`).
- `*.part` partial publications, stale caches, runtime temp folders or contradictory duplicate reports.
- Both an old and a revised notebook without clearly identifying which one generated the official results.
- Patient-level/clinical claims that are not established by this research.

### 13.3 Official cover sheet requirements

**Phase I cover sheet (20 base points + up to 7 optional research-paper bonus points):**

- Project name.
- Student IDs ordered by ID.
- Full names in Arabic, typed (as specified on the Phase I sheet).
- Handwritten attendance signatures in the designated field.
- Leave actual grade and TA sign-off fields to teaching staff.

**Phase II cover sheet:**

- Project name and team information typed; all names in English, as requested by the Phase II instructions.
- Correct student IDs in ascending order.
- Attendance signatures handwritten in the designated fields.
- Attach the cover sheet to a printed project-documentation copy.
- Submit soft copies of the documents and project implementation.
- Provide a **5–10 minute** video presenting the idea and implementation.
- Attend the scheduled lab discussion on time; the cover sheet warns that lateness may incur a grade penalty.

There is a naming-language difference between the two forms (Phase I requests Arabic names; Phase II requests English names). Follow each form's own instruction unless the TA provides a unified rule.

---

## 14. Official AID427 grading-sheet mapping

This section maps the two supplied cover sheets to project evidence. A mapped artifact documents work; it does **not** guarantee a particular awarded grade or prove that the teaching assistant accepted a submission.

### 14.1 Phase I — 20-point base rubric

| Official grading item | Points shown | Evidence in DermAI |
|---|---:|---|
| Problem introduction | 0 (listed) | Problem definition and motivation |
| Dataset description (difficult/noisy dataset) | 0 (listed) | HAM10000 source, imbalance, repeated-lesion and metadata analysis |
| Visualization before/after reduction and clustering; data analysis/preprocessing | 2 | Stages 1, 2 and 4; original/reduced visualizations and exploratory clustering |
| Linear reduction: PCA, LDA, SVD | 1 | Stage 4 linear methods |
| Nonlinear reduction: Kernel PCA, SNE, t-SNE, UMAP, metric/nonmetric MDS, Isomap, LLE | 6 | Stage 4 eight nonlinear methods plus three linear methods |
| Filter feature selection | 1 | Stage 5 ANOVA, MI, Chi-Square and Variance |
| Wrapper feature selection | 2 | Stage 5 forward/backward selection |
| Embedded feature selection: L1, L2, Elastic Net | 2 | Stage 5 embedded selectors |
| GA and other metaheuristics | 2 | Stage 5 GA and PSO |
| Model implementations | 1 | Stage 3 baselines and Stage 6 fine-tuned CNN/fusion |
| Model evaluation, CV, confusion, ROC-AUC, errors and related work | 3 | Stages 2–7 |
| **Phase I base** | **20** | Evidence distributed across approved stages |
| Optional research-paper bonus | **+7** | Updated 16-page IEEE-style Phase I–II manuscript produced; final author/template/TA checks remain |

### 14.2 Phase II — listed non-zero rubric items

The visible non-zero allocations on the Phase II cover sheet sum to **15 points**:

| Official grading item | Points shown | Evidence in DermAI |
|---|---:|---|
| Clustering: Hierarchical Agglomerative, K-Means, Fuzzy C-Means, SOM, DBSCAN | 3 | Phase II Part 1 V2; two representation tracks, assignments, metrics and tuning outputs |
| Nonlinear reduction: Kernel PCA, SNE, t-SNE, UMAP, metric/nonmetric MDS, Isomap, LLE | 2 | Reused Phase I Stage 4 implementation and evidence; no redundant rerun |
| Model implementation: Feedforward/Feedback MLP, RBF, LVQ, ANFIS; RBF tuning using metaheuristics | 4 | Phase II Part 3 V3.1; RBF-NN + PSO, LVQ1 + PSO, ANFIS, MLP variants and RBF-SVM reference |
| Model evaluation: 80/20 split and evaluation metrics | 3 | Phase II V1 split record plus V3.1 nested group-CV and Part 4 OOF reconciliation; **no fresh independent V2 holdout result** |
| Full documentation and interpretation | 3 | Comprehensive Phase I–II technical report, updated IEEE manuscript, related-work table and this README |
| **Sum of listed non-zero Phase II items** | **15** | Final grade remains at the TA's discretion |

The Phase II cover sheet lists several Phase I-style items (problem introduction, dataset, preprocessing, linear reduction, and feature selection) with zero marks in that phase's table. Their Phase I evidence is retained and not duplicated unnecessarily.

### 14.3 Research-paper requirement

The updated IEEE-style manuscript is a **16-page generated PDF** and includes Phase I and Phase II methodology, clustering, neural-model comparison, PSO search, evaluation, related work, interpretation and limitations. The separate related-work CSV has also been prepared. Page count alone does not guarantee the +7 bonus: the evaluator must accept the IEEE format, scientific content, source quality, figures, comparison and team authorship.

## 15. Scientific limitations and responsible use

1. **Internal and retrospective dataset.** HAM10000 is a curated image collection; a strong result on one locked internal partition does not show prospective hospital performance.
2. **Lesion-level, not proven patient-level, independence.** `lesion_id` grouping avoids directly reusing a lesion across partitions. It does not establish different people or acquisition settings on either side.
3. **Class imbalance.** Overall accuracy and weighted F1 can be disproportionately influenced by common categories, particularly `nv`. Per-class precision and recall must accompany headline metrics.
4. **Image representativeness and shift.** Scanner/camera, population, clinical workflow, anatomical site, and image-quality changes were not externally validated.
5. **Development model selection.** Choosing the best architecture by mean CV macro-F1 introduces selection-related optimism; the CV estimate is not an independent audit of model selection.
6. **Single locked holdout.** The 2,000-image test was evaluated once. This is stronger than tuning to a public test, but it remains one fixed internal sample, not a multi-site clinical study.
7. **Probability calibration not established.** An OvR AUC of 0.9605 is not a guarantee that predicted probability values correspond to true clinical risk.
8. **Training constraints.** Four epochs and limited trainable backbone blocks were a predefined compute budget. The project does not exhaust all architectures, training budgets, seeds, ensembles or optimization algorithms.
9. **FR/FS settings are bounded comparisons.** PCA/Variance selections at 64 dimensions are not a proof that all reduction/selection methods or cardinalities necessarily hurt performance.
10. **Compact data are separate.** GA/PSO, wrappers, and several nonlinear methods use smaller training subsets and restricted search budgets. Cross-cohort numerical ranks would be misleading.
11. **Bootstrap intervals are descriptive.** Lesion-group bootstrap intervals do not capture patient-level non-independence, clinical harms, deployment uncertainty, dataset shift or selection bias.
12. **No verified interpretability or causality.** Stage 7 does not claim completed Grad-CAM outputs or proof that visual attention identifies clinically relevant causal evidence.
13. **No fairness assessment.** Performance by age, sex, anatomical site, skin tone or protected demographic group was not established as a validated fairness analysis.
14. **No clinical decision support authorization.** The classifier is for educational research, not autonomous screening, triage, diagnosis, treatment choice, or substitution for a dermatologist.
15. **External literature is not numerically commensurate.** ISIC challenge years, case counts, class definitions, partitions and reported metrics differ. Cite papers as contextual prior work rather than asserting one model beat another on different cohorts.
16. **Phase II Part 1 includes model-assisted clustering.** Stage6 OOF-Hellinger coordinates derive from supervised classifier outputs. Clustering fit does not use `dx` targets, but the representation carries learned task information; it is not equivalent to pure unsupervised learning on raw pixels/features.
17. **DBSCAN coverage is partial.** In the model-assisted track, 959/3,000 observations (31.97%) were labeled noise. The high non-noise Silhouette is conditional on 68.03% coverage; use the all-sample ARI/NMI and noise ratio as well.
18. **Phase II has no fresh independent test score.** The 1,568-row Phase II V1 holdout was already inspected and excluded from V3.1; the Phase I locked 2,000-image test was never loaded for Phase II. V3.1 metrics are nested group-CV OOF estimates on 6,447 images.
19. **Phase II model selection remains internal.** The best neural MLP's mean Macro-F1 exceeds the RBF-SVM reference by only 0.008547, and lesion-bootstrap intervals overlap. Do not claim statistically confirmed superiority.
20. **Phase II overfitting remains material.** Feedforward MLP, feedback GRU-style MLP and RBF-SVM have large train–validation Macro-F1 gaps. ANFIS has low absolute training/validation Macro-F1 and failed to recall `df` in the pooled OOF results.
21. **Feedback model naming is implementation-specific.** The submitted feedback model uses GRU-style recurrent hidden-state refinement over static embeddings. Do not describe it as a temporal forecasting model or assert it is identical to every classical feedback-MLP design.

---

## 16. Troubleshooting and recovery

| Symptom | Likely cause | Action |
|---|---|---|
| `FileNotFoundError` for an approved artifact | Wrong Drive root, capitalization or unpublished upstream Stage | Verify correct Drive mount and published directories; do not synthesize missing data |
| SHA-256 mismatch | Partial copy, changed file, stale local cache or wrong version | Stop; compare against the canonical approved artifact and audit; never silently update hashes to match modified bytes |
| Stage 4 UMAP label-to-float error | Text class labels were passed into unsupervised UMAP fitting | Use the corrected UMAP cell: unsupervised transform receives feature matrix only; use labels only for supervised LDA and downstream classifier |
| FS results unexpectedly low | Comparing compact vs full data, or hard class imbalance | Compare matched cohorts/folds and macro-F1; inspect per-class recall |
| Colab reset after long CNN run | `/content/dermai_work` is ephemeral | Use the Stage 6 AutoSave Recovery notebook and verify Drive fold caches by signature and SHA |
| `all_cv_fold_metrics_finite` fails only for SVM `epochs` | `epochs` is non-applicable / NaN for the non-epoch-based SVM | Treat the non-applicable column separately; do **not** replace missing values and call it a valid observed epoch count |
| Publication denied due to `APPROVED_*` flag | Human review gate intentionally disabled | Do not flip approval before reviewing QA, manifests and outputs; development and final-test approvals are **different** |
| Stage 6 final model lock already exists | Final test has already been authorized/attempted | Do not bypass the lock or rerun the holdout; inspect published final artifacts |
| Stage 7 folder missing from Drive | Section 14 was never executed or did not verify | Run the authorized publication step after review; verify its final success log and 24 files |
| Missing executed notebooks in ZIP | Colab notebooks located outside `DermAI/Phase1/` | Download executed `.ipynb` files from Colab and insert into ZIP explicitly |
| `README.md` missing from generated ZIP | Submission builder generates its own `README_SUBMISSION.txt` | Copy this file to ZIP root or modify the builder to include it |
| `stage7_ieee_research_manuscript_DRAFT.md` has fewer than 15 pages | It is only a Markdown draft | Use the updated 16-page Phase I–II IEEE PDF/DOCX; still verify author list, IEEE template and TA requirements |
| Phase II V3.1 run is interrupted | Colab runtime reset | Reopen the checkpointed V3.1 notebook with the same run tag/signature; restore only verified completed folds |
| V3.1 checkpoint signature mismatch | Inputs, split, settings or run tag changed | Do not mix folds; start a new versioned run and retain the older candidate separately |
| Part 4 metric differs from V3.1 summary | Fold mean and pooled OOF aggregation are different | Compare `part4_nested_cv_summary_reconciled.csv` with `part4_pooled_oof_metrics_recomputed.csv`; do not substitute one for the other |
| DBSCAN shows a high Silhouette | Score is computed only among non-noise samples | Always report cluster count, noise count, coverage, all-sample ARI/NMI and conditional non-noise metrics |
| Hellinger clustering appears much stronger than frozen-image clustering | Model-assisted representation contains supervised task information | Clearly label it model-assisted; keep FrozenImage_PCA50 results alongside it |

### Read-only local archive inspection

After downloading, inspect the ZIP before sending it:

```python
from pathlib import Path
import zipfile

archive = Path('DermAI_AID427_Phase1_Submission.zip')
assert archive.is_file()
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None, 'Corrupted ZIP member'
    names = set(z.namelist())
    for required in ['README.md', 'MANIFEST_SHA256.csv', 'README_SUBMISSION.txt']:
        assert required in names, f'Missing submission file: {required}'
    print('ZIP members:', len(names))
    print('README present; ZIP CRC passed')
```

**This check does not prove every stage's scientific correctness.** It detects only archive corruption and the named top-level files. Use the stage audits and the official grading-sheet mapping for deeper evidence.

---

## 17. Research references

The updated IEEE manuscript contains the expanded bibliography used for the Phase I–II comparison. The following core sources identify the dataset, architectures, dimensionality-reduction methods, clustering algorithms and optimization methods used in this README. Cross-paper scores remain contextual unless datasets, labels, splits and metrics are matched.

1. **Tschandl, P., Rosendahl, C., & Kittler, H. (2018).** “The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.” *Scientific Data*, 5, 180161. https://doi.org/10.1038/sdata.2018.161 — Dataset provenance.
2. **Codella, N. C. F., et al. (2019).** “Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by the International Skin Imaging Collaboration (ISIC).” https://arxiv.org/abs/1902.03368 — Challenge context.
3. **Esteva, A., et al. (2017).** “Dermatologist-level classification of skin cancer with deep neural networks.” *Nature*, 542, 115–118. https://doi.org/10.1038/nature21056 — Deep-learning background; different task/data.
4. **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** “Deep residual learning for image recognition.” *Proc. IEEE CVPR*, 770–778. https://doi.org/10.1109/CVPR.2016.90 — ResNet architecture.
5. **Tan, M., & Le, Q. V. (2019).** “EfficientNet: Rethinking model scaling for convolutional neural networks.” *Proc. ICML*, PMLR 97, 6105–6114 — EfficientNet background.
6. **Gessert, N., et al. (2020).** “Skin lesion classification using ensembles of multi-resolution EfficientNets with meta data.” *MethodsX*, 7, 100864. https://doi.org/10.1016/j.mex.2020.100864 — Image/metadata fusion context.
7. **van der Maaten, L., & Hinton, G. (2008).** “Visualizing data using t-SNE.” *Journal of Machine Learning Research*, 9, 2579–2605 — t-SNE.
8. **McInnes, L., Healy, J., Saul, N., & Grossberger, J. (2018).** “UMAP: Uniform manifold approximation and projection.” *Journal of Open Source Software*, 3(29), 861. https://doi.org/10.21105/joss.00861 — UMAP.
9. **Roweis, S. T., & Saul, L. K. (2000).** “Nonlinear dimensionality reduction by locally linear embedding.” *Science*, 290, 2323–2326. https://doi.org/10.1126/science.290.5500.2323 — LLE.
10. **Tenenbaum, J. B., de Silva, V., & Langford, J. C. (2000).** “A global geometric framework for nonlinear dimensionality reduction.” *Science*, 290, 2319–2323. https://doi.org/10.1126/science.290.5500.2319 — Isomap.
11. **Schölkopf, B., Smola, A., & Müller, K.-R. (1998).** “Nonlinear component analysis as a kernel eigenvalue problem.” *Neural Computation*, 10(5), 1299–1319. https://doi.org/10.1162/089976698300017467 — Kernel PCA.
12. **Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996).** “A density-based algorithm for discovering clusters in large spatial databases with noise.” *Proc. KDD*, 226–231 — DBSCAN.
13. **Kohonen, T. (2001).** *Self-Organizing Maps*, 3rd ed. Springer — SOM.
14. **Bezdek, J. C. (1981).** *Pattern Recognition with Fuzzy Objective Function Algorithms.* Plenum Press — Fuzzy C-Means.
15. **MacQueen, J. (1967).** “Some methods for classification and analysis of multivariate observations.” *Proc. 5th Berkeley Symposium on Mathematical Statistics and Probability*, 281–297 — K-Means.
16. **Ward, J. H. (1963).** “Hierarchical grouping to optimize an objective function.” *Journal of the American Statistical Association*, 58(301), 236–244. https://doi.org/10.1080/01621459.1963.10500845 — Ward linkage.
17. **Jang, J.-S. R. (1993).** “ANFIS: Adaptive-network-based fuzzy inference system.” *IEEE Transactions on Systems, Man, and Cybernetics*, 23(3), 665–685. https://doi.org/10.1109/21.256541 — ANFIS.
18. **Kennedy, J., & Eberhart, R. (1995).** “Particle swarm optimization.” *Proc. IEEE International Conference on Neural Networks*, 1942–1948. https://doi.org/10.1109/ICNN.1995.488968 — PSO.
19. **Tan, T. Y., Zhang, L., Neoh, S. C., & Lim, C. P. (2018).** “Intelligent skin cancer detection using enhanced particle swarm optimization.” *Knowledge-Based Systems*, 158, 118–135. https://doi.org/10.1016/j.knosys.2018.05.042 — Skin-lesion optimization context.
20. **Talavera-Martinez, L., & Tschandl, P. (2023).** “Automated dermatoscopic pattern discovery by clustering neural network output for human-computer interaction.” *Journal of the European Academy of Dermatology and Venereology*. https://doi.org/10.1111/jdv.19234 — Clustering of neural outputs; relevant to model-assisted representations.

The updated IEEE paper includes a fuller **33-reference** bibliography, including multimodal learning and recent skin-lesion studies. The companion `DermAI_Related_Work_Comparison.csv` contains **18 study/context rows** with dataset, method, reported evidence, DOI and comparability notes. Use the IEEE paper as the source of the complete IEEE-formatted bibliography. Verify citation metadata and access permissions before public release.

## 18. Final pre-submission audit

**Treat this as a hard stop list.** Stage artifacts can be technically correct yet the coursework package can still be incomplete.

### A. Scientific and numerical integrity

- [ ] The final locked model is explicitly named **`S6_ResNet18_Fusion`**.
- [ ] The saved `stage6_final_test_metrics.json` matches macro-F1 `0.6788715249811569`, accuracy `0.814`, balanced accuracy `0.7016243179197797`, macro OvR AUC `0.960495135584334`.
- [ ] The final-test sample contains **2,000** unique images and **zero** lesion-group overlap with training.
- [ ] All **seven** per-class rows and the **7×7** confusion matrix are present.
- [ ] Only the locked S6 model has a documented holdout score; other models' test cells are blank.
- [ ] No new model tuning, calibration, threshold change, or repeated Phase I holdout inference occurred after the lock.
- [ ] Development CV and Phase I held-out test results are visibly labeled as **different evidence types**.
- [ ] Phase II clustering tables distinguish FrozenImage_PCA50 from supervised Stage6_OOF_Hellinger model-assisted clustering.
- [ ] DBSCAN results include its 31.97% noise ratio and 68.03% coverage in the model-assisted track.
- [ ] Phase II mean outer-fold Macro-F1 values are distinct from pooled OOF Macro-F1 values.
- [ ] Phase II V3.1 results are not described as an independent test evaluation.
- [ ] The 0.008547 MLP-vs-RBF-SVM mean-fold Macro-F1 difference is not described as statistically significant.
- [ ] The cross-stage CV table uses matched full-training folds and excludes compact-study comparisons.
- [ ] Every figure is visually checked for labels, axis definitions, class order, readable size and correct legends.
- [ ] All numerical claims in the final report can be traced to a CSV/JSON or an executed notebook.

### B. Artifact and archive integrity

- [ ] Google Drive **Stage 7 publication** is verified (not just `32/32 QA` in local Colab scratch).
- [ ] Stage 7: expected **24** verified published files, supported by `stage7_audit.json`.
- [ ] Stage 6 development: **15** verified published files in `DevelopmentCV_v1`.
- [ ] Stage 6 final: **7** published files in `FinalLockedTest_v1`, with model lock and final predictions.
- [ ] Stage 5: **18** artifacts, **27/27 QA**.
- [ ] Stage 4: **17** artifacts, **20/20 QA**.
- [ ] Phase II Part 1 V2: clustering outputs and audit are present; its candidate/review status is stated honestly.
- [ ] Phase II Part 3 V3.1: **17/17 QA**, 6,447 OOF images, 4,781 lesions, all six models and SHA-verified artifacts.
- [ ] Phase II Part 4: **17/17 QA**, no retraining, OOF metrics and 500-replicate lesion bootstrap outputs present.
- [ ] Phase II Part 2 is mapped to the original Stage 4 evidence; no duplicate method run is claimed.
- [ ] Stage 3 approved baseline and embeddings artifacts are present where referenced.
- [ ] Every executed notebook required for discussion is included; source-only duplicates are excluded or labeled.
- [ ] `MANIFEST_SHA256.csv` exists, and archive-level integrity has been checked.
- [ ] This **`README.md` is actually at the ZIP root**.
- [ ] Archive excludes unnecessary raw dataset, transient caches and explicitly unverified outputs.

### C. Course administration and research bonus

- [ ] Official E-JUST/AID427 **Phase 1 Cover Sheet** attached.
- [ ] IDs sorted, team names **typed in Arabic**, attendance signatures handwritten.
- [ ] Actual grade and TA signature fields left for teaching staff.
- [ ] Final technical report converted to the TA-required format, if necessary.
- [ ] Updated IEEE PDF is **16 pages** and contains the Phase II clustering/neural/evaluation work; final author list, citation verification and TA acceptance remain pending.
- [ ] Related-work comparison CSV accompanies the IEEE manuscript.
- [ ] Figures/tables and bibliographic entries have been inspected in the final IEEE PDF.
- [ ] Phase II 5–10 minute presentation video is recorded and included.
- [ ] Final IEEE manuscript files are included: `DermAI_Updated_IEEE_Research_Paper_Phase_I_II.docx` and `.pdf`.
- [ ] `DermAI_Related_Work_Comparison.csv` is included and its paper citations match the final bibliography.
- [ ] No claim is made that the course awarded full marks or the optional research-paper bonus; grades are for the instructor/TA to determine.

---

## 19. Provenance and change-control notes

### Origin of the facts in this README

- **Official AID427 Phase I and Phase II cover-sheet requirements**, including the Phase I 20-point base + optional 7-point research paper and the listed Phase II item allocations.
- **Phase I source notebooks and stage audits** for Stages 1–7, plus the 30-page comprehensive Phase I–II technical report.
- **Phase II Part 1 V2 clustering archive**, including both representation tracks, metrics, tuning records, assignments and configuration/audit.
- **Phase II Part 3 V3.1 checkpointed archive**, including nested grouped CV, OOF predictions, per-class results, PSO histories, and 17/17 QA.
- **Phase II Part 4 evaluation archive**, which recomputes metrics from OOF predictions and records 17/17 QA without retraining.
- **Updated 16-page IEEE-style Phase I–II paper** and the separate related-work comparison CSV.
- Original HAM10000 and method references listed above.

### What was not independently accessible when this README was authored

The live Google Drive tree was not mounted as a filesystem during this README update. The Phase II Part 1 Drive inventory was confirmed by the user from Colab; the V3.1 checkpoint location is recorded in its configuration. The uploaded ZIP archives and their manifests were inspected locally, but this README does **not** claim a new end-to-end re-hash of every current Drive directory. Re-run the read-only verification against the actual Drive files before packaging.

The last reviewed Phase I Stage 7 export showed **`STAGE7 Drive publication DISABLED`**; the local Stage 7 QA result is 32/32, but a separate Drive publication success log or file inventory is still required. Phase II Part 1, Part 3 V3.1, and Part 4 also retain candidate/review statuses in their audits. Do not convert QA success into a claim of formal publication or TA approval. Actual executed notebooks with visible outputs must be included separately when requested by the evaluator.

### Change-control rule

- Never edit published historical model scores to match a later narrative.
- Do not change hashes without tracing and documenting why an artifact was regenerated.
- Do not overwrite upstream approved stage files.
- When making documentation-only fixes, record the revision separately from the model results.
- Never turn the already-opened Phase I final test or the previously inspected Phase II V1 20% holdout into a repeated model-selection resource.
- Keep Phase II mean-fold CV, pooled OOF, historical Phase I CV and historical Phase I final-test metrics in separately labeled tables.
- Keep the model-assisted Hellinger clustering track distinct from the frozen-image unsupervised reference track.
- Preserve the original Phase II V1/V2 and V3.1 candidate artifacts; document refinements as new versions rather than silently overwriting prior results.

### Current companion document files

The latest generated documents associated with this README are:

- `DermAI_Comprehensive_Technical_Report_Phase_I_II.docx`
- `DermAI_Comprehensive_Technical_Report_Phase_I_II.pdf`
- `DermAI_Updated_IEEE_Research_Paper_Phase_I_II.docx`
- `DermAI_Updated_IEEE_Research_Paper_Phase_I_II.pdf`
- `DermAI_Related_Work_Comparison.csv`

The 16-page IEEE PDF is the current expanded manuscript. The 30-page technical report is the implementation/marking evidence document. They serve different purposes and should remain separate.

**End of project README.**
