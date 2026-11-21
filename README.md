# DermAI — Explainable Multimodal Skin Lesion Classification

**AID 427 — New Trends in Data Science | Phase 1**  
**Egypt–Japan University of Science and Technology (E-JUST)**  
**Project type:** Reproducible, seven-class dermoscopic image classification and comparative experimental study  
**Primary dataset:** HAM10000  
**Project status:** Stages 1–6 conducted and reviewed; Stage 7 analysis and 32/32 checks produced. **Verify the separate Stage 7 Drive publication before submission** (the last source execution log inspected was at its pre-publication gate).  
**Final locked model:** `S6_ResNet18_Fusion`  
**Intended audience:** AID427 teaching staff, evaluators, teammates, and researchers reproducing the experiment.  
**Clinical status:** Research/education only. **Not** a clinical diagnostic system.

> **Critical distinction:** The **0.610948** score is mean **development cross-validation macro-F1** for the selected architecture. The **0.678871525** score is its **one-time held-out test macro-F1**. Other models' CV scores **must not** be portrayed as scores on that final test set.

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

**What this project establishes:** Within its particular lesion-disjoint training/CV protocol, **partial CNN fine-tuning and image–metadata fusion improved mean macro-F1 over the frozen-feature SVM baseline**. It does **not** establish clinical reliability, patient-level independence, or a controlled final-test comparison for every baseline.

### Questions examined

- What happens to classification performance when 512 frozen image-embedding dimensions are retained, reduced, or selected?
- Can supervised, task-specific fine-tuning outperform a frozen ImageNet representation under matched group-aware CV?
- Does adding age, sex, and anatomical localization improve development performance relative to image-only models?
- Under the chosen fixed compute budget, does weighted focal loss improve upon weighted cross-entropy?
- Which diagnosis categories are most often confused, and how much uncertainty remains in the fixed held-out sample?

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
- Technical report, related-work comparison, grading-sheet mapping, and an **IEEE manuscript draft**.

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
Stage 7: Read-only analysis of SAVED test predictions,
         confidence intervals, related work, technical reporting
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
- Six-source related-work table, official course marking-sheet mapping and a detailed technical report.
- An **IEEE research manuscript DRAFT**; it is **not** confirmed to be an IEEE-formatted article of at least 15 pages.

**Observed from last supplied Stage 7 execution export:** **32/32 QA**, **24 local candidate artifacts**, human-review gate completed, Drive publication **not yet shown**. The official publishing step is a separate opt-in Section 14. A reviewer should inspect the figures and the following publication acknowledgment before describing Stage 7 as archived:

```text
STAGE7 PUBLISHED + VERIFIED: .../Stage7/Complete_FinalAnalysisResearchDocumentation
Number of published files: 24
```

Publication folder, **once verified**: `Stage7/Complete_FinalAnalysisResearchDocumentation/`.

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
        └── Complete_FinalAnalysisResearchDocumentation/    # VERIFY PUBLICATION
            ├── stage7_audit.json
            ├── stage7_final_technical_report.md
            ├── stage7_ieee_research_manuscript_DRAFT.md
            ├── stage7_final_per_class_metrics.csv
            ├── stage7_final_confusion_counts.csv
            ├── stage7_lesion_bootstrap_ci.csv
            └── [remaining 18 published files, if Section 14 succeeded]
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
| IEEE bonus manuscript (draft) | `stage7_ieee_research_manuscript_DRAFT.md` |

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
| S7 | Read published predictions, build report | 32/32 QA, 24 candidates, then separate verified publication |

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

## 13. Submission package structure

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
└── 09_Cover_Sheet/                       # Only if cover PDF placed under Phase1
```

**Critical packaging limitation:** The existing packager adds notebooks only if they are actually located under `DermAI/Phase1/`. Notebooks stored elsewhere in Colab or `MyDrive` will **not** be automatically included. Export the **executed** notebooks (with outputs) from Colab and add them before submission. A source-only `.ipynb` is not the same as a notebook containing proof of execution.

**Also:** The existing submission builder's default `README_SUBMISSION.txt` is *not* this comprehensive `README.md`. Place this file at the **ZIP root** manually or modify the packager to include it. It is not included merely by saving a copy in `Phase1/` unless the builder explicitly adds it.

### 13.1 Essential deliverables

- [ ] Completed, correctly named **official Phase 1 cover sheet**.
- [ ] Executed notebooks, in stage order, with visible outputs as requested by the TA.
- [ ] Final technical report (convert to PDF if that is the instructor's specified format).
- [ ] Stage 3/4/5/6 development comparison tables and relevant plots.
- [ ] Stage 6 published locked-test metrics, per-image predictions, and model-lock record.
- [ ] Stage 7 seven-class precision/recall/F1, confusion counts/normalization and OvR ROC plots.
- [ ] Stage 7 related-work table and requirement-to-evidence map.
- [ ] SHA manifest / audits; this `README.md`.
- [ ] Optional model weights (`.pt`) **only if the evaluator requests trained model deliverables**; by default, the packager omits weights.
- [ ] Optional IEEE 15-page bonus submission **only once independently completed**.

### 13.2 Do not accidentally submit

- Original or processed **10,015-image dataset ZIP** when not required.
- Massive raw feature archives / temporary data files solely for reconstruction.
- Unverified **console-recovered** Stage 6 CSVs (file names containing `UNVERIFIED`).
- `*.part` partial publications, stale caches, runtime temp folders or contradictory duplicate reports.
- Both an old and a revised notebook without clearly identifying which one generated the official results.
- Patient-level/clinical claims that are not established by this research.

### 13.3 Official cover sheet requirements

According to the **two-page AID427 Phase 1 cover sheet**:

- State the **project name**.
- Fill team member IDs **ordered by ID**.
- Type each student's **full name in Arabic**.
- Provide **handwritten attendance signatures** in the specified field. Other team details are typed, not handwritten.
- Leave grading/TA sign-off fields to the teaching staff.
- The sheet provides **20 base points** and **+7 optional bonus** for a separately qualified research paper.

No student names, ID numbers or signatures are fabricated in this README or in any generated forms.

---

## 14. Official AID427 grading-sheet mapping

This maps the **actual source cover sheet's requirements** to existing project work. A mapped artifact documents work; it does **not** guarantee a particular awarded grade or prove that the teaching assistant accepted a submission.

| Official grading item | Points shown on sheet | Evidence in DermAI |
|---|---:|---|
| Problem introduction | **0** (listed) | Problem definition and motivation in report / this README |
| Dataset description (difficult/noisy dataset) | **0** (listed) | Stage 1; source documentation, imbalance and repeated-lesion analysis |
| Data visualization before/after reduction and clustering; data analysis/preprocessing | **2** | Stages 1, 2, 4; original vs reduced 2D and clustering figures |
| Linear feature reduction: PCA, LDA, SVD | **1** | Stage 4 linear methods and full-CV results |
| Nonlinear feature reduction: Kernel PCA, SNE, t-SNE, UMAP, metric/nonmetric MDS, Isomap, LLE | **6** | Stage 4 all 11 methods / figures / QA |
| Feature selection — filter | **1** | Stage 5 ANOVA, Mutual Information, Chi-Square, Variance |
| Feature selection — wrapper (forward/backward) | **2** | Stage 5 compact nested group-aware CV |
| Feature selection — embedded (L1, L2, Elastic Net) | **2** | Stage 5 train-fold fitted embedded rankers |
| Feature selection — GA and other metaheuristics | **2** | Stage 5 GA + PSO, search histories |
| Model implementations | **1** | Stage 3 classical baselines, Stage 6 CNNs/fusion |
| Model evaluations (80/20 split, metrics, K-fold average accuracy, confusion, over-/underfitting interpretation, related-work comparison) | **3** | Stages 2, 3, 6, 7; split audit, CV summaries, final metrics, confusion/ROC/error analysis, related work |
| **Course base score** | **20** | Complete evidence is distributed across approved stages |
| **Optional research paper bonus** | **+7** | **NOT YET COMPLETE**: IEEE-formatted article of **at least 15 pages**, proper figures, comparisons and interpretation |

The seven-point bonus accepts a comparative-analysis research paper or an article with an appropriate novel element, subject to the full sheet conditions. The generated `stage7_ieee_research_manuscript_DRAFT.md` is a starting text, **not** evidence that a 15-page IEEE submission is finished.

---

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
| `stage7_ieee_research_manuscript_DRAFT.md` has fewer than 15 pages | It is only a Markdown draft | Typeset in IEEE format, verify actual pagination, team affiliations, references and figure layout |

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

The following are the six references mapped in Stage 7. They play different roles; a paper about a method or another dataset **must not** be treated as a directly comparable final-test result.

1. **Tschandl, P., Rosendahl, C., & Kittler, H. (2018).** “The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.” *Scientific Data*, 5, 180161. https://doi.org/10.1038/sdata.2018.161 — **Dataset provenance**.
2. **Codella, N. C. F., et al. (2019).** “Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by the International Skin Imaging Collaboration (ISIC).” https://arxiv.org/abs/1902.03368 — **Challenge protocol/context**; not the same private split.
3. **Esteva, A., et al. (2017).** “Dermatologist-level classification of skin cancer with deep neural networks.” *Nature*, 542, 115–118. https://doi.org/10.1038/nature21056 — **Deep-learning background**; different disease hierarchy and imagery.
4. **Gessert, N., Nielsen, M., Shaikh, M., Werner, R., & Schlaefer, A. (2020).** “Skin lesion classification using ensembles of multi-resolution EfficientNets with meta data.” *MethodsX*, 7, 100864. https://doi.org/10.1016/j.mex.2020.100864 — **Metadata/CNN inspiration**; ISIC 2019 setting differs.
5. **“Skin Lesion Classification Using Collective Intelligence of Multiple Neural Networks” (2022).** *Sensors*, 22(12), 4399. https://doi.org/10.3390/s22124399 — **Related multi-network decision fusion**, not a matched-test ranking.
6. **Selvaraju, R. R., et al. (2017).** “Grad-CAM: Visual Explanations From Deep Networks via Gradient-Based Localization.” *ICCV*, 2017. https://doi.org/10.1109/ICCV.2017.74 — **Explainability method only**; not a claim that DermAI successfully ran Grad-CAM.

The final IEEE bonus document must use a correctly verified, complete bibliography with consistent author/title/venue details, not merely this README list. Research-data redistribution and figure permissions should also be checked before any public release.

---

## 18. Final pre-submission audit

**Treat this as a hard stop list.** Stage artifacts can be technically correct yet the coursework package can still be incomplete.

### A. Scientific and numerical integrity

- [ ] The final locked model is explicitly named **`S6_ResNet18_Fusion`**.
- [ ] The saved `stage6_final_test_metrics.json` matches macro-F1 `0.6788715249811569`, accuracy `0.814`, balanced accuracy `0.7016243179197797`, macro OvR AUC `0.960495135584334`.
- [ ] The final-test sample contains **2,000** unique images and **zero** lesion-group overlap with training.
- [ ] All **seven** per-class rows and the **7×7** confusion matrix are present.
- [ ] Only the locked S6 model has a documented holdout score; other models' test cells are blank.
- [ ] No new model tuning, calibration, threshold change, or repeated holdout inference occurred after the lock.
- [ ] Development CV and held-out test results are visibly labeled as **different evidence types**.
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
- [ ] The paper is explicitly labeled **DRAFT** unless the separate IEEE two-column, **≥15-page** verification is complete.
- [ ] Figures/tables and bibliographic entries have been inspected in any final IEEE PDF.
- [ ] No claim is made that the course awarded 20/20 or the optional 7-point bonus; grades are for the instructor/TA to determine.

---

## 19. Provenance and change-control notes

### Origin of the facts in this README

- **Official AID427 Phase 1 two-page cover sheet**, including the 20-point core marking scheme, separate +7 research-paper bonus, names/IDs/signatures convention, and methods/metrics checklist.
- **Source notebooks** for Stage 1, Stage 2 (four parts), Stage 3 (two parts), Stage 4, Stage 5, Stage 6, and Stage 7.
- **User-supplied executed Colab text exports and review logs**, including the Stage 4/5/6/7 quality checks, matched development metrics, final locked metrics and Stage 7 top confusion directions.
- **Published final metric values provided from `stage6_final_test_metrics.json`**, rather than fabricated estimates.
- Original HAM10000 and related-work primary references as linked above.

### What was not independently accessible when this README was authored

The live Google Drive contents themselves were **not mounted into the authoring environment**. File paths and publication claims derive from the supplied notebook code and execution logs. Therefore this README **does not claim** to have re-hashed the current Drive files. Run the above verification and inspect the actual ZIP before submission.

The last inspected Stage 7 text export ended with **`STAGE7 Drive publication DISABLED`**. Later publication may have been completed, but it requires a fresh success log or verified file inventory; update the submission-status line when that proof exists. Likewise, actual stage-specific notebook execution outputs must be included separately if requested by the evaluator.

### Change-control rule

- Never edit published historical model scores to match a later narrative.
- Do not change hashes without tracing and documenting why an artifact was regenerated.
- Do not overwrite upstream approved stage files.
- When making documentation-only fixes, record the revision separately from the model results.
- Never turn the already-opened final holdout into a repeated model-selection resource.

**End of project README.**
