"""Write a manuscript-oriented audit and ablation report from completed results."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments" / "six_branch_global_local_fusion_raw_after"
RESULTS = EXP / "results"
AUDIT = EXP / "audit"
REPORTS = EXP / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)


DISPLAY = {
    "H_C": "Clinical (3)",
    "H_S": "Structured clean (87)",
    "B_DG": "Deep-global",
    "B_DL": "Deep-local",
    "B_D": "Deep global-local fusion",
    "CTRL_D_equal": "Deep global-local equal-weight control",
    "B_RG": "PyRadiomics global",
    "B_RL": "PyRadiomics local",
    "B_R": "PyRadiomics global-local fusion",
    "CTRL_R_equal": "PyRadiomics global-local equal-weight control",
    "REF_mixed_clinical57_active": "Historical mixed Clinical (57)",
    "REF_json33_active": "JSON Structured only (33)",
    "REF_ceph54": "Cephalometric Structured only (54)",
    "REF_CS90_active": "Clinical + Structured direct ET (90; active reference)",
    "H_C+S": "Clinical + Structured branch fusion",
    "H_C+S+D": "Clinical + Structured + Deep",
    "H_C+S+R": "Clinical + Structured + PyRadiomics",
    "H_C+S+D+R": "Complete four-branch fusion",
    "CTRL_full_equal_high_with_learned_DR": "Equal high-level control (learned D/R)",
    "CTRL_full_equal_all_levels": "Equal-weight control (all levels)",
    "H_C+D+R": "Complete minus Structured",
    "H_S+D+R": "Complete minus Clinical",
}


def markdown_table(frame: pd.DataFrame) -> str:
    try:
        return frame.to_markdown(index=False)
    except Exception:
        return "```csv\n" + frame.to_csv(index=False) + "```"


def evidence_label(row: pd.Series) -> str:
    benefit = (
        row["Delta_R2_CI_low"] > 0
        and row["Delta_MAE_CI_high"] <= 0
        and row["Delta_RMSE_CI_high"] <= 0
    )
    worse = (
        row["Delta_R2_CI_high"] < 0
        and row["Delta_MAE_CI_low"] >= 0
        and row["Delta_RMSE_CI_low"] >= 0
    )
    if benefit:
        return "supported incremental benefit"
    if worse:
        return "supported deterioration"
    return "inconclusive or metric-mixed"


def weight_summary(weights: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (target, configuration), part in weights.groupby(["target", "configuration"]):
        members = json.loads(part.iloc[0]["members"])
        matrix = np.vstack(part["weights"].map(json.loads))
        rec = {
            "target": target,
            "configuration": configuration,
            "n_outer_splits": len(part),
        }
        for index, member in enumerate(members):
            rec[f"mean_weight_{member}"] = float(matrix[:, index].mean())
            rec[f"zero_fraction_{member}"] = float(np.mean(matrix[:, index] == 0))
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    metrics = pd.read_csv(RESULTS / "all_configuration_metrics.csv")
    comparisons = pd.read_csv(RESULTS / "paired_bootstrap_comparisons.csv")
    weights = pd.read_csv(RESULTS / "nested_fusion_weights.csv")
    overlap = json.loads(
        (AUDIT / "clinical_structured_overlap_summary.json").read_text(
            encoding="utf-8"
        )
    )
    parity = json.loads(
        (AUDIT / "json_to_local_roi_coordinate_parity.json").read_text(
            encoding="utf-8"
        )
    )
    top_corr = pd.read_csv(AUDIT / "ceph_vs_json_top_correlate.csv").head(15)
    comparisons["evidence"] = comparisons.apply(evidence_label, axis=1)
    weight_table = weight_summary(weights)
    weight_table.to_csv(RESULTS / "fusion_weight_summary.csv", index=False)

    selected_configs = [
        "H_C",
        "REF_mixed_clinical57_active",
        "REF_ceph54",
        "REF_json33_active",
        "H_S",
        "REF_CS90_active",
        "B_DG",
        "B_DL",
        "B_D",
        "CTRL_D_equal",
        "B_RG",
        "B_RL",
        "B_R",
        "CTRL_R_equal",
        "H_C+S",
        "H_C+S+D",
        "H_C+S+R",
        "H_C+S+D+R",
        "CTRL_full_equal_high_with_learned_DR",
        "CTRL_full_equal_all_levels",
    ]
    main_metrics = metrics[metrics["configuration"].isin(selected_configs)].copy()
    main_metrics["model"] = main_metrics["configuration"].map(DISPLAY).fillna(
        main_metrics["configuration"]
    )
    main_metrics = main_metrics[
        [
            "target",
            "configuration",
            "model",
            "R2",
            "MAE",
            "RMSE",
            "within_1_0",
        ]
    ].sort_values(["target", "R2"], ascending=[True, False])
    main_metrics.to_csv(RESULTS / "paper_ready_ablation_metrics.csv", index=False)
    complete_metrics = metrics[
        ["target", "configuration", "R2", "MAE", "RMSE", "within_1_0"]
    ].copy()
    complete_metrics.to_csv(
        RESULTS / "complete_experiment_configuration_metrics.csv", index=False
    )

    key_families = [
        "deep_fusion_vs_global",
        "deep_fusion_vs_local",
        "rad_fusion_vs_global",
        "rad_fusion_vs_local",
        "full_vs_no_rad",
        "full_vs_no_deep",
        "full_vs_no_structured",
        "full_vs_no_clinical",
        "late_vs_early_CS",
        "clean_structured_vs_json_only",
        "mixed_clinical57_vs_pure_clinical3",
        "deep_learned_vs_equal",
        "rad_learned_vs_equal",
        "full_learned_high_vs_equal_high",
        "full_learned_vs_equal_all_levels",
    ]
    key_comparisons = comparisons[
        comparisons["comparison_family"].isin(key_families)
    ].copy()
    key_comparisons.to_csv(
        RESULTS / "paper_ready_key_paired_comparisons.csv", index=False
    )

    best_rows = (
        metrics.sort_values(["target", "R2"], ascending=[True, False])
        .groupby("target", as_index=False)
        .first()
    )
    best_lines = [
        f"- {row.target}: `{row.configuration}`, R2={row.R2:.4f}, "
        f"MAE={row.MAE:.4f}, RMSE={row.RMSE:.4f}."
        for row in best_rows.itertuples(index=False)
    ]

    full_vs_active = comparisons[
        (comparisons["candidate"].eq("H_C+S+D+R"))
        & (comparisons["reference"].eq("REF_CS90_active"))
        & (comparisons["comparison_family"].eq("vs_active_CS90"))
    ].copy()
    full_lines = []
    for row in full_vs_active.itertuples(index=False):
        full_lines.append(
            f"- {row.target}: Delta R2={row.Delta_R2:+.4f} "
            f"[{row.Delta_R2_CI_low:+.4f}, {row.Delta_R2_CI_high:+.4f}], "
            f"Delta MAE={row.Delta_MAE:+.4f}, "
            f"Delta RMSE={row.Delta_RMSE:+.4f}; {row.evidence}."
        )

    within_weights = weight_table[
        weight_table["configuration"].isin(
            ["deep_global_local", "rad_global_local", "H_C+S+D+R"]
        )
    ].copy()
    lines = [
        "# Six-branch global-local fusion: raw-after ablation report",
        "",
        "## Locked scope",
        "",
        "- Cohort: 771 old/manual-landmark patients.",
        "- Labels: raw after-row Lower_Move, Upper_Move and score.",
        "- Predictors: pretreatment clinical rows, x0 images and x0 JSON only.",
        "- Validation: patient-level repeated 5-fold CV x3; all fusion weights "
        "are selected from inner OOF predictions.",
        "- This exploratory experiment does not change the active primary lock.",
        "",
        "## Architecture",
        "",
        "```mermaid",
        "flowchart LR",
        "  B[Before-row data] --> C[Clinical: age, gender, ethnicity]",
        "  B --> S1[54 cephalometric measurements]",
        "  J[x0 JSON landmarks] --> S2[33 anatomical descriptors]",
        "  S1 --> S[Structured: 87]",
        "  S2 --> S",
        "  X[x0 whole image] --> DG[Deep-global]",
        "  J --> ROI[Landmark-guided R2-R6 crops]",
        "  ROI --> DL[Deep-local]",
        "  DG --> D[Deep fusion]",
        "  DL --> D",
        "  X --> RG[Rad-global]",
        "  ROI --> RL[Rad-local texture; no shape]",
        "  RG --> R[Radiomics fusion]",
        "  RL --> R",
        "  C --> F[Four-branch nested fusion]",
        "  S --> F",
        "  D --> F",
        "  R --> F",
        "  F --> Y[Lower / Upper / score]",
        "```",
        "",
        "## Clinical-Structured separation",
        "",
        f"- Historical Clinical only: {overlap['historical_clinical_only_features']} variables.",
        f"- Pure Clinical retained: {overlap['pure_clinical_features']} variables.",
        f"- Cephalometric variables reassigned to Structured: "
        f"{overlap['cephalometric_features_reassigned_to_structured']}.",
        f"- Clean Structured: {overlap['clean_structured_features']} variables "
        f"(54 cephalometric + 33 JSON descriptors).",
        f"- Ceph-JSON pairs with |rho| >= 0.50 / 0.70 / 0.90: "
        f"{overlap['pairs_abs_rho_ge_0_50']} / "
        f"{overlap['pairs_abs_rho_ge_0_70']} / "
        f"{overlap['pairs_abs_rho_ge_0_90']}.",
        f"- JSON-to-local-ROI coordinate parity: {parity['landmark_coordinates_compared']} "
        f"coordinates checked; maximum error "
        f"{parity['max_euclidean_error_px']:.3e} pixels; "
        f"pass={parity['parity_pass']}.",
        "",
        "Top cross-source correlations:",
        "",
        markdown_table(
            top_corr[
                [
                    "cephalometric_feature",
                    "json_descriptor",
                    "spearman_rho",
                    "abs_spearman_rho",
                ]
            ]
        ),
        "",
        "## Main metrics",
        "",
        markdown_table(main_metrics),
        "",
        "## Complete experiment registry",
        "",
        "This table contains every bottom branch, learned within-modality fusion, "
        "all 15 non-empty subsets of C/S/D/R, active raw-after references, and "
        "equal-weight controls.",
        "",
        markdown_table(complete_metrics),
        "",
        "## Best point estimates",
        "",
        *best_lines,
        "",
        "## Complete fusion versus active Clinical+Structured reference",
        "",
        *full_lines,
        "",
        "## Key paired ablations",
        "",
        markdown_table(
            key_comparisons[
                [
                    "target",
                    "comparison_family",
                    "candidate",
                    "reference",
                    "Delta_R2",
                    "Delta_R2_CI_low",
                    "Delta_R2_CI_high",
                    "Delta_MAE",
                    "Delta_RMSE",
                    "evidence",
                ]
            ]
        ),
        "",
        "## Fusion-weight audit",
        "",
        markdown_table(within_weights),
        "",
        "## Interpretation boundary",
        "",
        "The clean branch decomposition separates feature provenance. It does not "
        "turn an exploratory numerical difference into evidence of independent "
        "clinical utility. A modality is considered incremental only when its "
        "paired confidence intervals are favorable without MAE/RMSE deterioration.",
    ]
    report_path = REPORTS / "six_branch_global_local_fusion_raw_after_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    zh_lines = [
        "# 六分支全局—局部融合：raw-after 消融与对比实验报告",
        "",
        "## 结论边界",
        "",
        "- 队列：771例旧人工标志点队列；不使用78例表。",
        "- 标签：after 行的 Lower_Move、Upper_Move、score。",
        "- 输入：治疗前临床变量、x0 图像和 x0 JSON。",
        "- 验证：患者级重复5折交叉验证×3；融合权重仅由外层训练集内的OOF预测确定。",
        "- 本实验是分支来源审计与探索性消融，不自动修改已锁定主模型。",
        "",
        "## 六个底层分支与四个高层分支",
        "",
        "```mermaid",
        "flowchart LR",
        "  C0[年龄/性别/族群] --> C[Clinical]",
        "  C1[54个治疗前头影测量] --> S[Structured]",
        "  J[x0 JSON的33个解剖描述符] --> S",
        "  X[x0整图] --> DG[Deep-global: ResNet18 512维]",
        "  J --> ROI[JSON引导R2-R6局部区]",
        "  ROI --> DL[Deep-local: 6×512维]",
        "  DG --> D[Deep内层OOF融合]",
        "  DL --> D",
        "  X --> RG[PyRadiomics global: 93维]",
        "  ROI --> RL[PyRadiomics local: 6×93维]",
        "  RG --> R[PyRadiomics内层OOF融合]",
        "  RL --> R",
        "  C --> F[四分支内层OOF融合]",
        "  S --> F",
        "  D --> F",
        "  R --> F",
        "  F --> Y[Lower / Upper / score]",
        "```",
        "",
        "Clinical、Structured采用ExtraTrees（240棵树，min_samples_leaf=4，"
        "max_features=0.75）；Deep、PyRadiomics底层分支采用折内中位数填补、"
        "标准化、f_regression最多64维及Ridge(alpha=10)。",
        "",
        "## Clinical 与 Structured 重叠审计",
        "",
        f"- 历史 Clinical only 共{overlap['historical_clinical_only_features']}项，"
        f"其中真正普通临床变量仅{overlap['pure_clinical_features']}项；"
        f"{overlap['cephalometric_features_reassigned_to_structured']}项头影测量已移入Structured。",
        f"- clean Structured 共{overlap['clean_structured_features']}项："
        "54项头影测量 + 33项JSON解剖描述符。",
        f"- 54×33共{overlap['pairwise_ceph_json_correlations']}对跨来源相关性中，"
        f"|ρ|≥0.50/0.70/0.90分别为{overlap['pairs_abs_rho_ge_0_50']}/"
        f"{overlap['pairs_abs_rho_ge_0_70']}/{overlap['pairs_abs_rho_ge_0_90']}对。",
        f"- 局部ROI与x0 JSON核对{parity['landmark_coordinates_compared']}个坐标，"
        f"最大误差{parity['max_euclidean_error_px']:.3e}像素，"
        f"parity_pass={parity['parity_pass']}。",
        "",
        "## 主要消融结果",
        "",
        markdown_table(main_metrics),
        "",
        "## 完整实验清单",
        "",
        markdown_table(complete_metrics),
        "",
        "## 完整四分支融合相对 active CS90",
        "",
        *full_lines,
        "",
        "## 关键配对消融（5,000次bootstrap）",
        "",
        markdown_table(
            key_comparisons[
                [
                    "target",
                    "comparison_family",
                    "candidate",
                    "reference",
                    "Delta_R2",
                    "Delta_R2_CI_low",
                    "Delta_R2_CI_high",
                    "Delta_MAE",
                    "Delta_RMSE",
                    "evidence",
                ]
            ]
        ),
        "",
        "## 融合权重审计",
        "",
        markdown_table(within_weights),
        "",
        "只有当R²配对置信区间支持增益且MAE/RMSE不恶化时，才可称某分支具有"
        "增量价值；单纯点估计变大不视为证据。",
    ]
    zh_report_path = (
        REPORTS / "six_branch_global_local_fusion_raw_after_report_zh.md"
    )
    zh_report_path.write_text("\n".join(zh_lines) + "\n", encoding="utf-8")
    print(report_path)
    print(zh_report_path)


if __name__ == "__main__":
    main()
