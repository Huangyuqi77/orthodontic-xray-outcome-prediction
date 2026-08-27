# Knowledge-guided global/local and four-branch fusion protocol

Locked: 2026-07-29 Asia/Shanghai, before model execution.

## Question

Can leakage-safe, low-capacity attention or stacking improve global/local
fusion and the final Clinical/Structured/Deep/Radiomics fusion under the
active raw-after endpoint protocol?

The outcomes are continuous. Therefore the requested machine-learning
"classifiers" are implemented as regression counterparts and evaluated with
R2, MAE and RMSE. Outcomes are not discretized.

## Knowledge-base guidance used

- `wiki/concepts/nested-oof-multimodal-stacking.md`: every fusion head is fit
  only on inner out-of-fold predictions from the outer-training patients.
- `wiki/sources/model-stitching-and-representation-similarity.md`: branch
  representations require learned connectors or prediction-level interfaces;
  geometric similarity alone does not establish functional interchangeability.
- `wiki/papers/yangloballocalvisionlanguage.md`: global/local alignment is a
  relevant method direction, but the local note lacks verified implementation
  details, so no numerical or architectural claim is imported.
- `wiki/radiomics/radiomics-question-driven-learning-framework.md`: compare
  early, intermediate and late fusion; perform feature selection inside CV;
  require modality ablation and independent incremental value.
- `wiki/research-digest/2026-07-23-independent-nested-locking-of-multimodal-fusion-for-orthodontic-lower_move-predi.md`:
  prior nonnested gains did not survive independent nested locking.

## Data and validation lock

- Cohort: 771 old/manual-landmark patients.
- Inputs: pretreatment clinical variables, x0 JSON and x0 image only.
- Outcomes: after-row `Lower_Move=Dis_LL_EP`, `Upper_Move=Dis_UL_EP`,
  and `score=score`.
- Outer validation: patient-level repeated 5-fold CV x3, seed 42.
- Inner cross-fitting: three folds inside every outer-training partition.
- Records outside the active complete manual-landmark/QC boundary and historical change-score labels are excluded.
- Primary active comparator: existing raw-after CS90 ExtraTrees OOF predictions.

## Bottom branches

- C: pure clinical age/gender/ethnicity.
- S: 54 cephalometric + 33 JSON anatomical descriptors.
- DG/DL: whole-image and JSON-guided R2--R6 frozen ResNet18 features.
- RG/RL: whole-image and JSON-guided R2--R6 texture features.

Bottom branch learners remain fixed to the previous provenance-clean
experiment so that fusion-head comparisons isolate the fusion strategy:
ExtraTrees for C/S and fold-fitted selection plus Ridge for image branches.

## Global/local fusion heads

For Deep and Radiomics separately:

1. global only;
2. local only;
3. equal mean;
4. nonnegative simplex weighting;
5. standardized Ridge stacking;
6. standardized ElasticNet stacking;
7. sample-adaptive softmax attention gate.

The attention gate has only `2k+1` parameters for `k` branches. Its logits use
the standardized branch predictions, and its output is a convex weighted sum
plus an intercept. L2 regularization limits small-cohort overfitting.

The global/local method used by the final four-branch fusion is selected by
inner-OOF RMSE independently in each outer fold and endpoint.

## Four-branch post-feature fusion heads

Using C, S, selected Deep and selected Radiomics predictions:

1. Structured only;
2. equal mean;
3. nonnegative simplex;
4. standardized Ridge stacking;
5. standardized ElasticNet stacking;
6. sample-adaptive softmax attention;
7. Structured-anchored residual Ridge.

All heads are trained only on inner-OOF branch predictions.

## Machine-learning algorithm benchmark

Every algorithm is evaluated with identical outer folds on both CS90 early
features and complete six-branch early features. Preprocessing is fold-fitted:
median/mode imputation, one-hot encoding, scaling and supervised univariate
selection capped at 128 features.

Prespecified regression algorithms (13):

1. Ridge
2. ElasticNet
3. BayesianRidge
4. Huber
5. RBF-SVR
6. distance-weighted KNN
7. PLS
8. RandomForest
9. ExtraTrees
10. GradientBoosting
11. HistGradientBoosting
12. AdaBoost
13. one-hidden-layer MLP

Hyperparameters are fixed in code before results. This benchmark is
exploratory model robustness analysis, not outer-test-driven model selection.

## Required reporting

- All three endpoints.
- Global, local and all five fusion alternatives for Deep/Radiomics.
- All seven four-branch fusion alternatives.
- All 13 algorithms on CS90 and full early features.
- Patient-level aggregation across repeats.
- Paired 5,000-bootstrap comparisons against active CS90 and relevant
  ablation parents.
- Attention weight distribution and global/local selection frequency.
- No primary-model promotion without favorable R2 confidence intervals and no
  MAE/RMSE deterioration.

## Lock mechanism

This protocol file is version-controlled with the public source release. Its
SHA-256 was recorded in the controlled private run manifest before experiment
outputs were interpreted.
