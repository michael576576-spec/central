# Hub Structure Experiments

Run the commands below from the project directory. Dependencies: `numpy`, `pandas`, `scipy`, `networkx`, and `matplotlib`.

## Synthetic network test

```bash
python simulate_graph_test.py
```

Entry point: `simulate_graph_test.evaluate()`. The script builds synthetic graphs with known positive and negative labels, tests for significant hub structure, and prints per-graph results plus precision, recall, and F1. To change the null model or sample count, edit the settings at the end of the file.

## Real network test

```bash
python real_network_test.py
```

Entry point: `real_network_test.evaluate()`. The script reads `.txt` edge lists from `network/`, tests each graph, and prints the results. The current loader labels every real network as positive, so its evaluation metrics depend on that assumption.

## Hub weight experiment

```bash
python multi_hub_pvalue_experiment.py
```

Entry point: `multi_hub_pvalue_experiment.run_hub_weight_sweep_experiment()`. With node and edge counts fixed, the script varies hub connection weights (`hub_weights`) and compares spectral-radius p-values. The current script settings use `N=50`, `M=100`, 1–15 hub nodes (up to `0.3N`), 50 random seeds per condition, and 100 null graphs per test. CSV files and plots are saved under `experiment_results/hub_weight_sweep_N50_M100_K1_15_gnm_50seed/`.

## Batch experiment

```bash
python batch_experiment.py
```

Entry point: `batch_experiment.run_model_sample_grid()`. The script combines real and synthetic data with four null models (`gnm`, `configuration-base`, `configuration-swap`, `hidden`) and three sample counts (100, 500, 1000), for 24 experiment groups. It writes `experiment_results/summary_grid.csv`, `detail_grid.csv`, and one log per model. Rerunning it overwrites files with those names.

## Simulation-free threshold comparison

```bash
python -B -m unittest test_spectral_thresholds -v
python -B compare_spectral_thresholds.py --samples 500 --seeds 42 43 44
```

`spectral_thresholds.py` provides `spectral_threshold(n, m, alpha, method)` and
`test_hub_threshold(G, alpha, method)` for simple undirected graphs. The methods are:

- `normal_gnp_proxy`: threshold `(n-1)*p + 1-p + norm.isf(alpha)*sqrt(2*p*(1-p))`,
  where `p=m/binom(n,2)`. This is a dense-GNP asymptotic approximation used as an
  **unvalidated heuristic for GNM**, especially at small sizes / constant mean degree.
- `gnm_degree_bound`: the smallest integer `r` satisfying
  `n*hypergeom.sf(r-1, binom(n,2), n-1, m) <= alpha` gives threshold `r-1`.
  Since `rho <= maximum_degree`, the union bound guarantees GNM false rejection
  probability at most `alpha` in exact arithmetic. It can be very conservative.

Both methods reject for `observed > threshold` with a conservative numerical
tolerance. Empty and complete null ensembles are handled explicitly. They return
a threshold and decision, not a Monte Carlo p-value.

The comparison uses the existing GNM Monte Carlo implementation unchanged, with
add-one p-values and strict `p < alpha`. It evaluates the original 40 synthetic
graphs per seed and all 55 real networks. Real-network output reports detection
rate, without treating the assumed positive labels as verified truth. Timing
includes a separate observed eigensolve for every method; analytic timings are
medians of three full tests, MC timings are a single full test. Graph loading,
imports and output writing are excluded; thresholds are not cached. Full MC
distributions are resampled for each graph, as in the original workflow.

Results go to `experiment_results/spectral_threshold_comparison/`: `detail.csv`,
`summary.csv`, two independent GNM null-calibration CSVs (1,000 graphs at each
of N=50/M=100 and N=100/M=200), and `config.json` with seeds and library versions.
Null calibration includes exact binomial confidence intervals. Synthetic F1 is
computed directly as `2TP/(2TP+FP+FN)`; undefined precision is NaN. Reruns overwrite
these comparison files only. Use `--output-dir` to retain separate runs.

Background: [Janson, The First Eigenvalue of Random Graphs](https://www2.math.uu.se/~svantejs/papers/sj159.pdf).

To compare GNM Monte Carlo, GNP Monte Carlo and the same normal approximation:

```bash
python -B compare_spectral_thresholds.py --samples 500 --seeds 42 43 44 --mc-models gnm gnp --analytic-methods normal_gnp_proxy --calibration-models gnm gnp --output-dir experiment_results/gnp_gnm_normal_comparison
```

Both MC methods are rerun and timed on identical observed graphs, using the same
null seed per graph, add-one p-values, and strict `p < alpha`. GNP and normal use
the fitted density `p_hat=M/binom(N,2)`; GNP null draws have random edge counts.
GNP generation uses `nx.fast_gnp_random_graph`, with the same GNP probability law
and expected O(N+M) work; exact seeded graph realizations differ from the former
`nx.erdos_renyi_graph` implementation. The normal formula is unchanged.
Null calibration for GNP draws at a reference density and refits the density for
each observed graph, matching the inference workflow. It does not measure the
size of a known-p test. Reports also save paired decisions and agreement with GNM.

To ablate only the normal threshold's second-order center correction:

```bash
python -B ablate_normal_correction.py
```

`normal_gnp_first_order` removes `+(1-p)` from the threshold center, retaining
the same `2*p*(1-p)` variance, fitted density and alpha. The ablation recreates
the observed graphs from the GNP/GNM comparison and freshly times both analytic
variants. MC decisions/timings and null-calibration spectra are reused from that
comparison, with source hashes recorded. Corrected decisions and observed spectra
are checked against the source; calibration uses paired identical null graphs.
Results and a report are saved in `experiment_results/normal_second_order_ablation/`.
This ablates the approximate second-order mean correction, not the underlying
graph's structural contribution to the exact eigenvalue. The original comparison
script's default analytic methods remain unchanged.
