# Reproducibility and public-release boundary

This repository is a code-only release. It records the executable protocol and
environment needed for an authorized researcher to reproduce the analysis
locally, but it is not a data release and does not contain completed results.

## Versioned source

The code was selected from the controlled active source snapshot at
`6c8a3bc8e53ee68bf541f9bc132a3d8ace291701`. The public tree includes the
primary raw-after-label runner, fold-contained feature construction, ROI and
image-branch comparison code, nested fusion code, protocol notes, and
environment locks. Manuscript generation, publication figures, submission
metadata, and completed result artifacts are not included.

## Required private inputs

The scripts expect an authorized private workspace containing, as applicable:

- `clinical_data.xlsx` with paired before/after rows;
- `clinical_data_images_all.xlsx` for the retained cohort manifest;
- `images_all/*-x0.jpg` and `images_all/*-x0.json` pretreatment inputs;
- `data_v4_structured/landmark_features.csv` for the configured structured
  comparison branches;
- private feature/cache files when continuing a staged comparison pipeline.

No item above is included in the public repository. Do not place these files,
or copies of patient-level outputs, in a public clone or public issue.

## Execution boundary

The active protocol uses pretreatment predictors and recorded after-row
outcomes. It uses patient-level repeated 5-fold cross-validation with three
repeats. Preprocessing and supervised feature selection are implemented inside
the permitted training partitions in the relevant experiment scripts. The
result-producing scripts write local data, feature, cache, result, report, and
figure products; those products are ignored and remain private.

## Environment

The recommended environment is described by
`environment/radiomics-environment.yml`. The accompanying explicit and
package-list files document the versions used for the controlled local run.
Install the environment only in a private or otherwise authorized workspace.

## Safety checks before sharing changes

Before committing any local change, inspect:

```powershell
git status --short
git ls-files
git diff --cached --name-only
```

The repository `.gitignore` excludes workbooks, images, landmark JSON, CSV
tables, NumPy/model artifacts, PDFs, and generated experiment directories. A
local review is still required before every push; ignore rules do not replace
human review of newly added files.
