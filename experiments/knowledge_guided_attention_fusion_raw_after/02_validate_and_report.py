"""Validate artifacts and write a Chinese manuscript-oriented report."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "knowledge_guided_attention_fusion_raw_after"
RESULTS = EXP / "results"
REPORTS = EXP / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)
TARGETS = ["Lower_Move", "Upper_Move", "score"]
N_BOOT = 5000


def table(frame: pd.DataFrame) -> str:
    try:
        return frame.to_markdown(index=False)
    except Exception:
        return "```csv\n" + frame.to_csv(index=False) + "```"


def evidence(row: pd.Series) -> str:
    if (
        row["Delta_R2_CI_low"] > 0
        and row["Delta_MAE_CI_high"] <= 0
        and row["Delta_RMSE_CI_high"] <= 0
    ):
        return "支持增益"
    if (
        row["Delta_R2_CI_high"] < 0
        and row["Delta_MAE_CI_low"] >= 0
        and row["Delta_RMSE_CI_low"] >= 0
    ):
        return "支持恶化"
    return "不确定或指标混合"


def attention_summary(attention: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (target, level), part in attention.groupby(["target", "level"]):
        members = json.loads(part.iloc[0]["members"])
        weights = np.vstack(part["test_mean_weights"].map(json.loads))
        row = {
            "target": target,
            "level": level,
            "n_outer_splits": len(part),
            "success_fraction": float(part["success"].mean()),
        }
        for index, member in enumerate(members):
            row[f"mean_attention_{member}"] = float(weights[:, index].mean())
            row[f"sd_across_splits_{member}"] = float(weights[:, index].std())
        rows.append(row)
    return pd.DataFrame(rows)


def metric_basic(y: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    error = prediction - y
    return {
        "R2": 1.0 - float(np.sum(error**2))
        / float(np.sum((y - y.mean()) ** 2)),
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(math.sqrt(np.mean(error**2))),
    }


def paired_basic(
    y: np.ndarray,
    candidate: np.ndarray,
    reference: np.ndarray,
    seed: int,
) -> dict[str, float]:
    point_a = metric_basic(y, candidate)
    point_b = metric_basic(y, reference)
    rng = np.random.RandomState(seed)
    samples = {name: np.empty(N_BOOT) for name in ["R2", "MAE", "RMSE"]}
    for iteration in range(N_BOOT):
        index = rng.randint(0, len(y), len(y))
        a = metric_basic(y[index], candidate[index])
        b = metric_basic(y[index], reference[index])
        for name in samples:
            samples[name][iteration] = a[name] - b[name]
    out = {}
    for name, values in samples.items():
        out[f"Delta_{name}"] = point_a[name] - point_b[name]
        out[f"Delta_{name}_CI_low"] = float(np.quantile(values, 0.025))
        out[f"Delta_{name}_CI_high"] = float(np.quantile(values, 0.975))
    return out


def main() -> None:
    raw = pd.read_csv(RESULTS / "outer_test_predictions.csv")
    patient = pd.read_csv(RESULTS / "patient_aggregated_predictions.csv")
    metrics = pd.read_csv(RESULTS / "all_metrics.csv")
    comparisons = pd.read_csv(RESULTS / "paired_bootstrap.csv")
    attention = pd.read_csv(RESULTS / "attention_gate_audit.csv")
    selection = pd.read_csv(RESULTS / "global_local_method_selection.csv")
    fit_status = pd.read_csv(RESULTS / "algorithm_fit_status.csv")
    manifest = json.loads(
        (RESULTS / "run_manifest.json").read_text(encoding="utf-8")
    )
    stderr_path = EXP / "run3.stderr.log"
    stderr_text = (
        stderr_path.read_text(encoding="utf-8", errors="replace")
        if stderr_path.exists()
        else ""
    )
    comparisons["evidence"] = comparisons.apply(evidence, axis=1)

    prediction_columns = [
        column
        for column in raw.columns
        if column
        not in {"target", "split_id", "repeat", "fold", "patient_id", "y_true"}
    ]
    checks = {
        "raw_rows_expected": 3 * 771 * 3,
        "raw_rows_observed": int(len(raw)),
        "patient_rows_expected": 3 * 771,
        "patient_rows_observed": int(len(patient)),
        "prediction_configurations_raw": len(prediction_columns),
        "metric_configurations_with_active_reference": int(
            metrics["configuration"].nunique()
        ),
        "every_target_patient_has_three_outer_predictions": bool(
            raw.groupby(["target", "patient_id"]).size().eq(3).all()
        ),
        "all_numeric_predictions_finite": bool(
            np.isfinite(
                raw[prediction_columns + ["y_true"]].to_numpy(float)
            ).all()
        ),
        "algorithm_fallback_count": int(
            (~fit_status["status"].eq("ok")).sum()
        ),
        "attention_fit_success_fraction": float(attention["success"].mean()),
        "n_algorithms": int(manifest["n_algorithms"]),
        "mlp_convergence_warning_count": stderr_text.count(
            "Stochastic Optimizer: Maximum iterations"
        ),
    }
    if (
        checks["raw_rows_observed"] != checks["raw_rows_expected"]
        or checks["patient_rows_observed"] != checks["patient_rows_expected"]
        or not checks["every_target_patient_has_three_outer_predictions"]
        or not checks["all_numeric_predictions_finite"]
        or checks["algorithm_fallback_count"] != 0
        or checks["n_algorithms"] < 10
    ):
        raise RuntimeError(f"Integrity validation failed: {checks}")
    (RESULTS / "integrity_validation.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    fusion_metrics = metrics[
        metrics["configuration"].str.startswith(("GL_", "HIGH_", "REF_"))
    ].copy()
    algorithm_metrics = metrics[
        metrics["configuration"].str.startswith("ML_")
    ].copy()
    fusion_metrics.to_csv(RESULTS / "fusion_ablation_metrics.csv", index=False)
    algorithm_metrics.to_csv(
        RESULTS / "thirteen_algorithm_metrics.csv", index=False
    )

    attention_table = attention_summary(attention)
    attention_table.to_csv(RESULTS / "attention_weight_summary.csv", index=False)
    selection_table = (
        selection.groupby(["target", "family", "selected_method"])
        .size()
        .rename("n_outer_splits_selected")
        .reset_index()
    )
    selection_table["selection_fraction"] = (
        selection_table["n_outer_splits_selected"] / 15.0
    )
    selection_table.to_csv(
        RESULTS / "global_local_selection_frequency.csv", index=False
    )

    high_table = fusion_metrics[
        fusion_metrics["configuration"].str.startswith(("HIGH_", "REF_"))
    ][["target", "configuration", "R2", "MAE", "RMSE", "within_1_0"]]
    within_table = fusion_metrics[
        fusion_metrics["configuration"].str.startswith("GL_")
    ][["target", "configuration", "R2", "MAE", "RMSE"]]
    algorithms_wide = algorithm_metrics.pivot(
        index="configuration", columns="target", values="R2"
    ).reset_index()
    algorithms_wide = algorithms_wide[
        ["configuration", "Lower_Move", "Upper_Move", "score"]
    ]

    best_algorithm = (
        algorithm_metrics.sort_values(
            ["target", "R2"], ascending=[True, False]
        )
        .groupby("target", as_index=False)
        .first()
    )
    best_fusion = (
        fusion_metrics.sort_values(
            ["target", "R2"], ascending=[True, False]
        )
        .groupby("target", as_index=False)
        .first()
    )
    high_vs_active = comparisons[
        comparisons["comparison_family"].eq("high_vs_active_CS90")
    ][
        [
            "target",
            "candidate",
            "Delta_R2",
            "Delta_R2_CI_low",
            "Delta_R2_CI_high",
            "Delta_MAE",
            "Delta_RMSE",
            "evidence",
        ]
    ]
    attention_comparisons = comparisons[
        comparisons["candidate"].str.contains("attention")
    ][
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
    full_vs_cs = comparisons[
        comparisons["comparison_family"].eq("same_algorithm_full6_vs_CS90")
    ][
        [
            "target",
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
    high_vs_active.to_csv(
        RESULTS / "high_fusion_vs_active_CS90.csv", index=False
    )
    attention_comparisons.to_csv(
        RESULTS / "attention_key_comparisons.csv", index=False
    )
    full_vs_cs.to_csv(
        RESULTS / "same_algorithm_full6_vs_CS90.csv", index=False
    )
    algorithms = manifest["algorithms"]
    cs90_vs_active_rows = []
    for target_index, target in enumerate(TARGETS):
        part = patient[patient["target"].eq(target)]
        y = part["y_true"].to_numpy(float)
        reference = part["REF_active_CS90"].to_numpy(float)
        for algorithm_index, algorithm in enumerate(algorithms):
            candidate_name = f"ML_CS90_{algorithm}"
            result = {
                "target": target,
                "candidate": candidate_name,
                "reference": "REF_active_CS90",
                **paired_basic(
                    y,
                    part[candidate_name].to_numpy(float),
                    reference,
                    700000 + 1000 * target_index + algorithm_index,
                ),
            }
            result["evidence"] = evidence(pd.Series(result))
            cs90_vs_active_rows.append(result)
    cs90_vs_active = pd.DataFrame(cs90_vs_active_rows)
    cs90_vs_active.to_csv(
        RESULTS / "thirteen_algorithms_CS90_vs_active.csv", index=False
    )

    best_lines = [
        f"- {row.target}: `{row.configuration}`, R²={row.R2:.4f}, "
        f"MAE={row.MAE:.4f}, RMSE={row.RMSE:.4f}。"
        for row in best_fusion.itertuples(index=False)
    ]
    best_algorithm_lines = [
        f"- {row.target}: `{row.configuration}`, R²={row.R2:.4f}, "
        f"MAE={row.MAE:.4f}, RMSE={row.RMSE:.4f}。"
        for row in best_algorithm.itertuples(index=False)
    ]
    lines = [
        "# 知识库引导的全局–局部注意力与四分支融合实验",
        "",
        "## 方法学结论",
        "",
        "本实验将连续终点保持为回归问题，使用13种回归算法。所有注意力、"
        "stacking和融合权重均只在外层训练集的inner-OOF预测上拟合，"
        "外层测试患者不参与融合选择。",
        "",
        "MLP若达到迭代上限，仅作为敏感性分析保留；最终判断至少由其余12种"
        "无异常回退的回归算法支持。",
        "",
        "知识库支持采用低容量预测级注意力，而不支持在771例样本上直接训练"
        "高维端到端Transformer。样本自适应注意力使用softmax生成分支权重，"
        "并与等权、单纯形、Ridge、ElasticNet及Structured锚定残差融合比较。",
        "",
        "## 网络与验证流程",
        "",
        "```mermaid",
        "flowchart LR",
        "  X[\"x0整图\"] --> DG[\"Deep-global\"]",
        "  J[\"x0 JSON\"] --> ROI[\"R2–R6局部区\"]",
        "  ROI --> DL[\"Deep-local\"]",
        "  X --> RG[\"Rad-global\"]",
        "  ROI --> RL[\"Rad-local\"]",
        "  DG --> DA[\"Deep: 7种全局/局部策略\"]",
        "  DL --> DA",
        "  RG --> RA[\"Radiomics: 7种全局/局部策略\"]",
        "  RL --> RA",
        "  C[\"Clinical\"] --> F[\"C/S/D/R: 7种后融合头\"]",
        "  S[\"Structured\"] --> F",
        "  DA --> F",
        "  RA --> F",
        "  F --> Y[\"Lower / Upper / score\"]",
        "```",
        "",
        "## 完整性检查",
        "",
        "```json",
        json.dumps(checks, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 四分支后融合消融",
        "",
        table(high_table),
        "",
        "最佳融合点估计：",
        "",
        *best_lines,
        "",
        "## 全局–局部融合消融",
        "",
        table(within_table),
        "",
        "## 注意力权重",
        "",
        table(attention_table),
        "",
        "## 全局–局部方法的内层选择频率",
        "",
        table(selection_table),
        "",
        "## 13种机器学习回归器",
        "",
        table(algorithms_wide),
        "",
        "各终点最佳算法点估计：",
        "",
        *best_algorithm_lines,
        "",
        "## 四分支融合相对active CS90",
        "",
        table(high_vs_active),
        "",
        "## 注意力关键配对比较",
        "",
        table(attention_comparisons),
        "",
        "## 相同算法下FULL6相对CS90",
        "",
        table(full_vs_cs),
        "",
        "## 13种CS90算法相对active CS90",
        "",
        table(cs90_vs_active),
        "",
        "## 解释边界",
        "",
        "算法或注意力点估计最高不等于已验证改进。只有配对R²置信区间完全大于0，"
        "且MAE/RMSE不恶化，才称为支持增益。本实验仍缺少外部或时间验证队列，"
        "因此不会仅凭内部算法筛选修改主模型锁定。",
    ]
    report = REPORTS / "knowledge_guided_attention_fusion_report_zh.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    print(report)


if __name__ == "__main__":
    main()
