# Six-branch global-local fusion protocol (locked before execution)

Locked: 2026-07-29 Asia/Shanghai

## Research questions

1. Does the historical `Clinical only` feature set mix non-imaging clinical
   variables with landmark-derived cephalometric measurements?
2. After removing this semantic overlap, what is the independent predictive
   contribution of Clinical, Structured, Deep and Radiomics branches?
3. Within Deep and Radiomics, do whole-image global features and
   JSON-landmark-guided local features contribute complementary information?

## Active protocol boundary

- Cohort: the locked 771-patient old/manual-landmark cohort.
- Predictors: pretreatment (`treatment=before`) clinical values and x0 images /
  x0 JSON landmarks only.
- Outcomes: the active raw-after labels:
  - `Lower_Move = after.Dis_LL_EP` (primary)
  - `Upper_Move = after.Dis_UL_EP` (secondary)
  - `score = after.score` (exploratory)
- Validation: the existing patient-level repeated 5-fold cross-validation x3,
  random seed 42.
- The historical `clinical_processed` change-score labels are not used.
- The 78-case table is excluded.

## Non-overlapping feature taxonomy

### Bottom-level branches (six)

1. `clinical`: age, gender and ethnicity only.
2. `structured`: 54 pretreatment cephalometric measurements plus 33 x0-JSON
   anatomical descriptors. No image embedding or texture feature is included.
3. `deep_global`: frozen ImageNet ResNet18 embedding of the entire x0 image,
   resized without landmark cropping.
4. `deep_local`: frozen ImageNet ResNet18 embeddings of landmark-guided local
   R2--R6 ROIs. The R1 craniofacial bounding ROI is excluded from the local
   branch.
5. `rad_global`: 93 whole-image two-dimensional PyRadiomics features from
   the original first-order, GLCM, GLRLM, GLSZM, GLDM and NGTDM classes.
6. `rad_local`: 93 PyRadiomics features per landmark-guided R2--R6 ROI
   (558 features in total). ROI geometry/shape variables are excluded because
   they belong to Structured; PyRadiomics shape features are disabled.
   The extractor uses binWidth=5, no normalization, no resampling, a unit
   image-pixel spacing because physical spacing is unavailable, and a
   one-pixel-border mask.

### First fusion level

- `deep = fuse(deep_global, deep_local)`
- `radiomics = fuse(rad_global, rad_local)`

Fusion weights are non-negative and sum to one. They are selected using only
inner out-of-fold predictions inside each outer training partition.

### Second fusion level

The four high-level branches are:

- Clinical
- Structured
- Deep
- Radiomics

Every non-empty subset of these four branches is evaluated. Subset weights are
selected on a non-negative simplex using only inner out-of-fold predictions.

## Branch models

- Clinical and Structured: the active-lock Extra Trees definition
  (`n_estimators=240`, `min_samples_leaf=4`, `max_features=0.75`,
  `random_state=42`), with fold-fitted imputation and categorical encoding.
- Deep and Radiomics bottom branches: fold-fitted median imputation,
  standardization, univariate selection capped at 64 features, and
  `Ridge(alpha=10)`.
- No outer-test outcome is used for feature selection, branch weighting or
  model selection.

## Required ablations and comparisons

1. Historical mixed clinical 57-feature reference.
2. Pure Clinical (3).
3. Pretreatment cephalometric Structured (54).
4. JSON Structured (33).
5. Clean combined Structured (87).
6. Direct Clinical + Structured early fusion (90; active-lock comparator).
7. Deep-global, Deep-local and their nested fusion.
8. Rad-global, Rad-local and their nested fusion.
9. All 15 non-empty subsets of Clinical, Structured, Deep and Radiomics.
10. Leave-one-high-level-branch-out comparisons against complete fusion.
11. Paired patient bootstrap (5,000 iterations) for R2, MAE, RMSE and
    within-1-unit rate.

## Interpretation gate

A branch is not called useful merely because its point estimate is larger.
Incremental value requires favorable paired-bootstrap confidence intervals for
R2 and no deterioration in MAE/RMSE. Results remain internal exploratory
evidence because no external or temporal validation set is available.

## Protocol-lock mechanism

This protocol file is version-controlled with the public source release. Its
content was locked before feature extraction/model fitting in the controlled
research run; the private run manifest records the corresponding protocol
hash.
