"""Compare analytic thresholds with GNM and/or GNP Monte Carlo tests.

Example: python compare_spectral_thresholds.py --samples 500 --seeds 42 43 44
Each method includes its own observed-eigenvalue calculation in timing.
Analytic timing is the median of repeated complete tests. Loading graphs,
imports, calibration and result writing are excluded from inference timings.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import networkx as nx
import numpy as np
import pandas as pd

from centrality_test import compute_spectral_radius, test_hub
from real_network_test import load_networks
from simulate_graph_test import make_benchmark_graphs
from spectral_thresholds import METHODS, spectral_threshold, test_hub_threshold


def write_report(out):
    """Rebuild a readable report from saved results, without rerunning tests."""
    summary = pd.read_csv(out / "summary.csv")
    calibration = pd.read_csv(out / "null_calibration_summary.csv")
    detail = pd.read_csv(out / "detail.csv")
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))

    def table(frame):
        def cell(value):
            if isinstance(value, (float, np.floating)):
                return "—" if pd.isna(value) else f"{value:.6g}"
            return str(value)
        lines = ["| " + " | ".join(frame.columns) + " |",
                 "| " + " | ".join("---" for _ in frame.columns) + " |"]
        lines.extend("| " + " | ".join(cell(x) for x in row) + " |"
                     for row in frame.itertuples(index=False, name=None))
        return "\n".join(lines)

    simulated = summary[summary.dataset == "simulated"]
    real = summary[summary.dataset == "real"]
    per_seed = []
    for seed, group in detail[detail.dataset == "simulated"].groupby("graph_seed"):
        s = summarize(group)
        s.insert(0, "graph_seed", seed)
        per_seed.append(s)
    decisions = detail.pivot(index=["dataset", "graph_seed", "graph_type", "N", "M"],
                             columns="method", values="reject_H0")
    agreement = []
    for dataset, group in decisions.groupby(level="dataset"):
        for i, reference in enumerate(group.columns):
            for method in group.columns[i + 1:]:
                agreement.append(dict(dataset=dataset, method=method,
                                      compared_with=reference, graphs=len(group),
                                      disagreements=int((group[method] != group[reference]).sum()),
                                      agreement_rate=float((group[method] == group[reference]).mean())))
    agreement = pd.DataFrame(agreement)
    agreement.to_csv(out / "agreement.csv", index=False)
    decisions.reset_index().to_csv(out / "decisions.csv", index=False)
    text = ["# Spectral threshold comparison", "",
            f"alpha={config['alpha']}; MC null samples per graph={config['samples']}; "
            f"synthetic seeds={config['seeds']}; real seed={config['real_seed']}.", "",
            "## Synthetic graphs", "",
            "The same 40 benchmark families are evaluated for each seed (20 positive / 20 negative). "
            "Deterministic families such as stars repeat across seeds; the pooled scores are not "
            "an estimate from 120 independent graph families.", "",
            table(simulated[["method", "graphs", "TP", "FP", "TN", "FN", "precision", "recall", "F1", "elapsed_sec", "speedup_vs_mc"]]), "",
            "## Real networks", "",
            "Detection rates describe rejections of each method's null, not accuracy against verified hub labels.", "",
            table(real[["method", "graphs", "detected", "detection_rate", "elapsed_sec", "speedup_vs_mc"]]), "",
            "## Pairwise decision agreement", "", table(agreement), "",
            "## Independent null calibration", "",
            "Each configuration uses fresh null graphs. Confidence intervals are exact 95% binomial intervals.", "",
            table(calibration), "", "## Per-seed synthetic results", "",
            table(pd.concat(per_seed)[["graph_seed", "method", "TP", "FP", "TN", "FN", "precision", "recall", "F1"]]), "",
            "## Interpretation and timing", "",
            "normal_gnp_proxy substitutes observed density into a dense-GNP asymptotic threshold. "
            "Its finite-sample calibration is not guaranteed for either model, especially in the sparse regime. "
            + ("gnm_degree_bound uses rho <= maximum degree and a hypergeometric union bound; "
               "it controls GNM size in exact arithmetic but can sacrifice substantial power."
               if "gnm_degree_bound" in detail.method.values else ""), "",
            config["timing"], "",
            "Every method recomputes the observed spectral radius. Analytic repetitions are not "
            "summed into inference time. MC resamples all null graphs separately for each input. "
            "Speedups are relative to this original workflow, without a shared null-distribution cache. "
            "These measurements are one benchmark run, not repeated timing confidence intervals.", "",
            "GNP draws use NetworkX fast_gnp_random_graph (same law as independent Bernoulli edges). "
            "For input graphs both the GNP null and normal threshold use p_hat=M/binom(N,2). "
            "This is a fitted null; it differs from testing a known externally specified p. "
            "Calibration graphs are drawn at the reference density, then the analytic threshold "
            "is recomputed using each graph's realized edge count, matching the detection procedure.", "",
            "Versions: " + json.dumps(config["versions"]), ""]
    (out / "REPORT.md").write_text("\n".join(text), encoding="utf-8")


def summarize(detail):
    rows = []
    for (dataset, method), group in detail.groupby(["dataset", "method"]):
        rejected = group.reject_H0.to_numpy(dtype=bool)
        row = dict(dataset=dataset, method=method, graphs=len(group),
                   detected=int(rejected.sum()), detection_rate=float(rejected.mean()),
                   elapsed_sec=float(group.elapsed_sec.sum()),
                   mean_sec=float(group.elapsed_sec.mean()))
        if dataset == "simulated":
            truth = group.has_hub.to_numpy(dtype=bool)
            tp, fp = int((truth & rejected).sum()), int((~truth & rejected).sum())
            tn, fn = int((~truth & ~rejected).sum()), int((truth & ~rejected).sum())
            row.update(TP=tp, FP=fp, TN=tn, FN=fn,
                       precision=tp / (tp + fp) if tp + fp else np.nan,
                       recall=tp / (tp + fn) if tp + fn else np.nan,
                       F1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
                       false_positive_rate=fp / (fp + tn) if fp + tn else np.nan)
        rows.append(row)
    summary = pd.DataFrame(rows)
    baseline = summary[summary.method == "monte_carlo_gnm"].set_index("dataset").elapsed_sec
    summary["speedup_vs_mc"] = [baseline[r.dataset] / r.elapsed_sec
                                for r in summary.itertuples()]
    return summary


def run(args):
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    # Warm up imports / numerical solver before measuring any method.
    warm = nx.path_graph(10)
    for method in args.analytic_methods:
        test_hub_threshold(warm, method=method)
    for model in args.mc_models:
        test_hub(warm, n_samples=2, model=model, seed=0)
    rows = []
    jobs = []
    for seed in args.seeds:
        graphs = make_benchmark_graphs(seed)
        child_seeds = np.random.default_rng(seed + 1).integers(0, 2**31, len(graphs))
        jobs.extend(("simulated", seed, int(cs), e["graph_type"], e["has_hub"], e["G"])
                    for e, cs in zip(graphs, child_seeds))
    jobs.extend(("real", args.real_seed, args.real_seed, e["name"], None, e["G"])
                for e in load_networks())
    for index, (dataset, graph_seed, null_seed, name, truth, g) in enumerate(jobs):
        metadata = dict(dataset=dataset, graph_seed=graph_seed, null_seed=null_seed,
                        graph_type=name, has_hub=truth, N=len(g), M=g.number_of_edges(),
                        alpha=args.alpha)
        for method in args.analytic_methods:
            times = []
            for _ in range(args.timing_repeats):
                start = time.perf_counter()
                result = test_hub_threshold(g, alpha=args.alpha, method=method)
                times.append(time.perf_counter() - start)
            rows.append(dict(metadata, method=method, elapsed_sec=float(np.median(times)),
                             p_value=np.nan, n_samples=0, **result))
        for model in args.mc_models:
            start = time.perf_counter()
            mc = test_hub(g, n_samples=args.samples, model=model, alpha=args.alpha,
                          seed=null_seed).iloc[0]
            rows.append(dict(metadata, method=f"monte_carlo_{model}",
                             elapsed_sec=time.perf_counter() - start, p_value=mc.p_value,
                             observed=mc.observed, reject_H0=bool(mc.reject_H0),
                             threshold=np.nan, n_samples=args.samples,
                             guarantee=f"monte_carlo_{model}"))
        pd.DataFrame(rows).to_csv(out / "detail.csv", index=False, encoding="utf-8-sig")
        print(f"[{index + 1}/{len(jobs)}] {dataset}: {name}", flush=True)
    detail = pd.DataFrame(rows)
    summary = summarize(detail)
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    # Independent null-only calibration at the two sparse scales in this project.
    calibration = []
    rng = np.random.default_rng(args.calibration_seed)
    for model in args.calibration_models:
        for n, m in ((50, 100), (100, 200)):
            for repeat in range(args.calibration_graphs):
                seed = int(rng.integers(0, 2**31))
                p = m / (n * (n - 1) / 2)
                g = (nx.gnm_random_graph(n, m, seed=seed) if model == "gnm"
                     else nx.fast_gnp_random_graph(n, p, seed=seed))
                observed = compute_spectral_radius(g)
                for method in args.analytic_methods:
                    threshold = spectral_threshold(n, g.number_of_edges(), args.alpha, method)
                    calibration.append(dict(null_model=model, N=n, M=m,
                                            actual_M=g.number_of_edges(), repeat=repeat, seed=seed,
                                            method=method, observed=observed, threshold=threshold,
                                            reject_H0=observed > threshold + 1e-10))
    calibration_df = pd.DataFrame(calibration)
    calibration_df.to_csv(out / "null_calibration_detail.csv", index=False)
    cal = calibration_df.groupby(["null_model", "N", "M", "method"], as_index=False).agg(
        graphs=("reject_H0", "size"), rejected=("reject_H0", "sum"),
        false_positive_rate=("reject_H0", "mean"), threshold_mean=("threshold", "mean"))
    from scipy.stats import binomtest
    intervals = [binomtest(int(r.rejected), int(r.graphs)).proportion_ci()
                 for r in cal.itertuples()]
    cal["fpr_ci95_low"] = [ci.low for ci in intervals]
    cal["fpr_ci95_high"] = [ci.high for ci in intervals]
    cal.to_csv(out / "null_calibration_summary.csv", index=False)
    config = vars(args).copy()
    config["output_dir"] = str(out.resolve())
    import scipy
    config["versions"] = dict(numpy=np.__version__, pandas=pd.__version__,
                              scipy=scipy.__version__, networkx=nx.__version__)
    config["timing"] = "MC: one full test; analytic: median of repeated full tests. Graph I/O excluded. No threshold cache."
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    write_report(out)
    print(summary.to_string(index=False), flush=True)
    print(cal.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--real-seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument("--mc-models", nargs="+", choices=("gnm", "gnp"), default=["gnm"])
    parser.add_argument("--analytic-methods", nargs="+", choices=METHODS,
                        default=["normal_gnp_proxy", "gnm_degree_bound"])
    parser.add_argument("--calibration-models", nargs="+", choices=("gnm", "gnp"), default=["gnm"])
    parser.add_argument("--calibration-graphs", type=int, default=1000)
    parser.add_argument("--calibration-seed", type=int, default=20261211)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "experiment_results" / "spectral_threshold_comparison")
    arguments = parser.parse_args()
    if arguments.samples < 1 or arguments.timing_repeats < 1 or arguments.calibration_graphs < 1:
        parser.error("sample counts and timing repeats must be positive")
    if "gnm" not in arguments.mc_models:
        parser.error("Include gnm in --mc-models as the speedup baseline")
    run(arguments)
