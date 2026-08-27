# Orthodontic X-ray outcome prediction — reproducible code

This repository is a source-only public release of the reproducible
experiments for the raw-after-label orthodontic outcome protocol. It contains
code, environment specifications, and protocol documentation only. It does
not contain clinical data, radiographs, landmark JSON files, patient-level
predictions, preprocessed feature tables, checkpoints, result tables, figures,
or manuscript files.

The public code was organized from the controlled source snapshot at commit
`6c8a3bc8e53ee68bf541f9bc132a3d8ace291701` in the research workspace. The
source layout was flattened from the internal snapshot so the experiment
scripts can be run from this repository root when authorized local inputs are
provided beside it.

## Scientific protocol boundary

- Cohort: the locked old/manual-landmark cohort (`n = 771`).
- Predictors: pretreatment clinical values and pretreatment `x0` landmark
  descriptors/images only.
- Outcomes: recorded after-row `Dis_LL_EP` (primary), `Dis_UL_EP` (secondary),
  and `score` (exploratory).
- Primary reference: 240-tree Extra Trees regression on the active structured
  feature set.
- Validation: patient-level repeated five-fold cross-validation with three
  repeats; bootstrap/statistical procedures are implemented in the relevant
  scripts.
- Interpretation: internal evaluation only; this code does not establish
  causal treatment effects, clinical utility, deployment readiness, or
  external generalization.

## Included code

- `check_after_label_relock_inputs.py` — input/cohort preflight.
- `pipeline/` — landmark JSON parsing and anatomical descriptor construction.
- `experiments/protocol_revision_after_clinical_labels/` — active primary
  model and same-variable baseline comparator.
- `experiments/ceph_global_local_roi_fusion/` — landmark-guided ROI and
  complete-pipeline image comparison implementation.
- `experiments/six_branch_global_local_fusion_raw_after/` — deep/radiomics
  preparation, nested ablation, reporting, and equal-weight controls.
- `experiments/knowledge_guided_attention_fusion_raw_after/` — bounded
  global/local and multi-branch fusion experiments.
- `environment/` — conda and package-version specifications.
- `src/check_image_dimensions.py` and `src/run_active_protocol.ps1` — local
  audit and execution helpers.

Publication figure/asset generators and manuscript/submission sources are
intentionally outside this code-only release.

## Local input boundary

To run the code, an authorized research workspace must provide the restricted
inputs at the paths expected by the scripts, including the clinical workbook,
the pretreatment `images_all/*-x0.jpg` and `*-x0.json` files, and the retained
structured landmark table. These files are not distributed here and must not
be copied into a public clone.

The scripts write generated data, feature caches, predictions, metrics,
reports, and other intermediate products under experiment directories. Those
paths and file types are ignored by `.gitignore`; generated products should
remain in the private research workspace.

## Reproduction outline

From PowerShell at the repository root, after installing the locked
environment and supplying authorized local inputs:

```powershell
conda env create -f environment/radiomics-environment.yml
python check_after_label_relock_inputs.py
python experiments/protocol_revision_after_clinical_labels/run_after_label_relock.py
python experiments/protocol_revision_after_clinical_labels/compute_same_variable_baselines.py
```

For the configured complete-pipeline comparisons, follow the ordered commands
and input boundary in `experiments/six_branch_global_local_fusion_raw_after/protocol.md`:

```powershell
python experiments/six_branch_global_local_fusion_raw_after/scripts/01_prepare_and_audit_branches.py
python experiments/six_branch_global_local_fusion_raw_after/scripts/02_run_nested_ablation.py
python experiments/six_branch_global_local_fusion_raw_after/scripts/03_write_report.py
python experiments/six_branch_global_local_fusion_raw_after/scripts/04_add_equal_weight_controls_and_validate.py
python experiments/knowledge_guided_attention_fusion_raw_after/01_run_experiment.py
python experiments/knowledge_guided_attention_fusion_raw_after/02_validate_and_report.py
```

These commands are provided for authorized local reproduction. They may take
substantial time and require the locked dependencies, restricted inputs, and
the expected private workspace layout. No result is bundled or represented by
this repository.

## Data, access, and license

The study data are not included in this repository. Any data or code access
terms beyond this public source release must be determined by the responsible
authors and institution. No additional license, data-sharing permission, DOI,
credential, or institutional approval is asserted by this repository.
