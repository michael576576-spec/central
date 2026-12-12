"""Paired ablation of the + (1-p) normal-threshold center correction.

Reuses saved MC decisions and the exact null-calibration graphs' spectral radii.
Recreates observed benchmark graphs and re-times both analytic full tests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from compare_spectral_thresholds import summarize
from real_network_test import load_networks
from simulate_graph_test import make_benchmark_graphs
from spectral_thresholds import spectral_threshold, test_hub_threshold


VARIANTS = ("normal_gnp_proxy", "normal_gnp_first_order")


def markdown_table(frame, decimals=None):
    def cell(x):
        if isinstance(x, float):
            return "—" if pd.isna(x) else (f"{x:.{decimals}f}" if decimals is not None else f"{x:.6g}")
        return str(x)
    return "\n".join(["| " + " | ".join(frame.columns) + " |",
                       "| " + " | ".join("---" for _ in frame.columns) + " |"]
                      + ["| " + " | ".join(map(cell, row)) + " |"
                         for row in frame.itertuples(index=False, name=None)])


def write_combined_summary(out):
    """Combine both comparisons with macro means over the three graph seeds."""
    per_seed = pd.read_csv(out / "per_seed_summary.csv")
    if per_seed.duplicated(["method", "graph_seed"]).any():
        raise ValueError("Duplicate per-seed records")
    if not per_seed.groupby("method").graph_seed.apply(lambda x: set(x) == {42, 43, 44}).all():
        raise ValueError("Expected the same three seeds for every method")
    if not per_seed.graphs.eq(40).all():
        raise ValueError("Expected 40 benchmark graphs per seed")
    order = ["monte_carlo_gnm", "monte_carlo_gnp", "normal_gnp_proxy", "normal_gnp_first_order"]
    columns = ["TP", "FP", "TN", "FN", "precision", "recall", "F1", "elapsed_sec"]
    means = per_seed.groupby("method")[columns].mean().reindex(order).reset_index()
    means.to_csv(out / "simulated_seed_mean.csv", index=False, encoding="utf-8-sig")
    # Use original numeric values and round only the displayed report.
    real = pd.read_csv(out / "summary.csv")
    real = real.loc[real.dataset == "real", ["method", "graphs", "detected", "detection_rate", "elapsed_sec"]].copy()
    real["detection_rate"] = real.detection_rate.map(lambda x: f"{100 * x:.2f}%")
    real_table = markdown_table(real, decimals=2)
    report = ["# GNM、GNP 蒙特卡洛与正态近似消融结果汇总", "",
              "## 模拟网络：3 个 seed 的平均结果", "",
              "seed 为 42、43、44；每个 seed 包含 40 个图（20 个正例、20 个负例）。"
              "显著性水平为 0.05，蒙特卡洛每图采样 500 次。", "",
              "先对每个 seed 分别计算 precision、recall、F1，再对 3 个 seed 取算术平均；"
              "不将 120 次评估合并后计算指标。TP、FP、TN、FN 也按 seed 取平均。"
              "elapsed_sec 是每个 seed 完成全部 40 个图检测的总时间，再对 3 个 seed 取平均，单位为秒。", "",
              markdown_table(means, decimals=2), "",
              "## 真实网络", "",
              "以下沿用消融报告的真实网络结果，仅调整显示精度；共 55 个网络，elapsed_sec 为全部网络的检测总时间（秒）。"
              "指标及耗时保留两位小数，检出率以百分比显示并保留两位小数；计数保持整数，原始数据精度不变。"
              "检出率不代表有独立真值的准确率。", "", real_table, "",
              "方法说明：monte_carlo_gnm 为原 GNM 蒙特卡洛；monte_carlo_gnp 为 GNP 蒙特卡洛；"
              "normal_gnp_proxy 为保留二阶均值修正的正态近似；normal_gnp_first_order 为去掉 +(1-p) 的版本，方差不变。", "",
              "蒙特卡洛结果及耗时复用 GNP/GNM 对比实验；两个正态版本的耗时采用消融实验的重新计时。"
              "本报告仅汇总已保存结果，没有重新运行检测。", ""]
    (out / "COMBINED_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    return means


def run(source, out):
    if source.resolve() == out.resolve():
        raise ValueError("Use a separate output directory")
    cfg = json.loads((source / "config.json").read_text(encoding="utf-8"))
    old = pd.read_csv(source / "detail.csv")
    originals = old[old.method == "normal_gnp_proxy"].set_index(
        ["dataset", "graph_seed", "graph_type"])
    if not originals.index.is_unique:
        raise ValueError("Duplicate corrected-method graph records in source")
    mc = old[old.method.isin(["monte_carlo_gnm", "monte_carlo_gnp"])].copy()
    mc["result_source"] = "saved_previous_run"
    jobs = []
    for seed in cfg["seeds"]:
        jobs.extend(("simulated", seed, e["graph_type"], e["G"])
                    for e in make_benchmark_graphs(seed))
    jobs.extend(("real", cfg["real_seed"], e["name"], e["G"]) for e in load_networks())
    if len(jobs) != len(originals):
        raise ValueError("Observed graph inventory differs from source run")
    for method in VARIANTS:
        test_hub_threshold(nx.path_graph(10), method=method)
    rows = []
    for i, (dataset, seed, name, g) in enumerate(jobs):
        previous = originals.loc[(dataset, seed, name)]
        if (len(g), g.number_of_edges()) != (previous.N, previous.M):
            raise ValueError(f"Graph size changed: {name}")
        # Rotate method order to reduce systematic timing-order effects.
        for method in (VARIANTS if i % 2 == 0 else VARIANTS[::-1]):
            times = []
            for _ in range(cfg["timing_repeats"]):
                started = time.perf_counter()
                result = test_hub_threshold(g, alpha=cfg["alpha"], method=method)
                times.append(time.perf_counter() - started)
            if not np.isclose(result["observed"], previous.observed, rtol=1e-8, atol=1e-8):
                raise ValueError(f"Observed spectrum changed: {name}")
            if method == "normal_gnp_proxy" and result["reject_H0"] != previous.reject_H0:
                raise ValueError(f"Corrected decision changed: {name}")
            row = previous.to_dict()
            row.update(dataset=dataset, graph_seed=seed, graph_type=name,
                       method=method, elapsed_sec=float(np.median(times)),
                       result_source="fresh_analytic_run", **result)
            rows.append(row)
    detail = pd.concat([pd.DataFrame(rows), mc], ignore_index=True)
    summary = summarize(detail)
    decisions = detail.pivot(index=["dataset", "graph_seed", "graph_type", "N", "M"],
                             columns="method", values="reject_H0")
    if (decisions.normal_gnp_proxy & ~decisions.normal_gnp_first_order).any():
        raise AssertionError("A lower ablated threshold must not lose rejections")
    changed = decisions[decisions.normal_gnp_proxy != decisions.normal_gnp_first_order].reset_index()

    # Paired calibration uses exactly the previous null graphs and observed radii.
    base = pd.read_csv(source / "null_calibration_detail.csv")
    base = base[base.method == "normal_gnp_proxy"].copy()
    calibration = []
    for method in VARIANTS:
        frame = base.copy()
        frame["method"] = method
        frame["threshold"] = [spectral_threshold(int(r.N), int(r.actual_M), cfg["alpha"], method)
                              for r in frame.itertuples()]
        frame["reject_H0"] = frame.observed > frame.threshold + 1e-10 * np.maximum(1, abs(frame.threshold))
        calibration.append(frame)
    calibration = pd.concat(calibration, ignore_index=True)
    cal = calibration.groupby(["null_model", "N", "M", "method"], as_index=False).agg(
        graphs=("reject_H0", "size"), rejected=("reject_H0", "sum"),
        false_positive_rate=("reject_H0", "mean"), threshold_mean=("threshold", "mean"))
    intervals = [binomtest(int(r.rejected), int(r.graphs)).proportion_ci() for r in cal.itertuples()]
    cal["fpr_ci95_low"] = [ci.low for ci in intervals]
    cal["fpr_ci95_high"] = [ci.high for ci in intervals]
    per_seed = []
    for seed, group in detail[detail.dataset == "simulated"].groupby("graph_seed"):
        s = summarize(group)
        s.insert(0, "graph_seed", seed)
        per_seed.append(s)
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in (("detail", detail), ("summary", summary), ("decisions", decisions.reset_index()),
                        ("changed_decisions", changed), ("null_calibration_detail", calibration),
                        ("null_calibration_summary", cal), ("per_seed_summary", pd.concat(per_seed))):
        frame.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    config = dict(source_dir=str(source.resolve()), source_config=cfg,
                  ablation="Remove only +(1-p) from center; variance stays 2p(1-p)",
                  source_sha256={f: hashlib.sha256((source / f).read_bytes()).hexdigest()
                                 for f in ("detail.csv", "null_calibration_detail.csv", "config.json")},
                  timing="Analytic methods freshly timed (median of full tests); MC timings reused from source run, not contemporaneous.")
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    sim = summary[summary.dataset == "simulated"]
    real = summary[summary.dataset == "real"]
    report = ["# Ablation of the normal-threshold center correction", "",
              "Corrected: (n-1)p + (1-p) + z*sqrt(2p(1-p)).",
              "Ablated: (n-1)p + z*sqrt(2p(1-p)).", "",
              "Only the center correction changes. Alpha, density estimate, variance, graph realizations "
              "and calibration spectra are identical. This removes the approximate mean contribution "
              "of the second-order perturbation; it does not subtract structural effects from the observed graph.", "",
              "## Synthetic benchmark", "",
              "3 seeds x 40 families, 60 positives / 60 negatives. Deterministic graph families repeat across seeds.", "",
              markdown_table(sim[["method", "TP", "FP", "TN", "FN", "precision", "recall", "F1", "elapsed_sec"]]), "",
              "## Real networks", "",
              "Detection rate is not accuracy against verified ground truth.", "",
              markdown_table(real[["method", "graphs", "detected", "detection_rate", "elapsed_sec"]]), "",
              "## Paired independent-null calibration", "",
              "1,000 graphs per null model/configuration. Exact 95% binomial intervals. "
              "GNP density is refitted using each graph's realized edge count, as in the source workflow.", "",
              markdown_table(cal), "", "## Changed benchmark decisions", "",
              markdown_table(changed), "", "## Timing and provenance", "", config["timing"], "",
              "MC decisions are reused without modification. Both corrected decisions and graph spectra "
              "were checked against the source run. Source file hashes and settings are in config.json. "
              "Ablation results provide empirical evidence on these benchmarks, not a universal theorem.", ""]
    (out / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    write_combined_summary(out)
    print(summary.to_string(index=False))
    print(cal.to_string(index=False))
    print(f"Changed benchmark decisions: {len(changed)}; report: {out / 'REPORT.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent / "experiment_results"
    parser.add_argument("--source-dir", type=Path, default=root / "gnp_gnm_normal_comparison")
    parser.add_argument("--output-dir", type=Path, default=root / "normal_second_order_ablation")
    args = parser.parse_args()
    run(args.source_dir, args.output_dir)
