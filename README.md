# ML-IDS Benchmark: Anomaly-Based Intrusion Detection on CIC-IDS2017 Web Attacks

A replication and methodological audit of Maseer et al. (*IEEE Access*, 2021) on web-attack traffic from CIC-IDS2017. It evaluates 13 supervised and clustering configurations from 9 algorithm families (ANN, decision tree, k-NN with k = 1 to 5, naive Bayes, random forest, SVM, K-Means, EM, SOM) alongside a strictly benign-only calibrated `Isolation Forest` baseline under 5-fold stratified cross-validation.

"Anomaly-based" follows Maseer et al.'s ML-AIDS terminology. All 13 replicated configurations are supervised or clustering models; only the `Isolation Forest` baseline is trained strictly on benign traffic.

Originally a class project (CS 446, Summer 2026) run in Google Colab (`notebooks/Final_Project.ipynb`), extended with a reproducible, `pytest`-tested evaluation CLI ([`src/ids_eval.py`](src/ids_eval.py)) to expose failure modes that overall accuracy hides on heavily imbalanced network traffic (see [Extended evaluation](#extended-evaluation)).

## Dataset

`Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` from [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html). It is not included in this repository; see [`data/README.md`](data/README.md).

After dropping rows with missing or infinite values: **170,231 flows x 78 numeric features**.

| Class | Flows | Share |
| :--- | ---: | ---: |
| Benign (0) | 168,051 | 98.72% |
| Web Attack - Brute Force (1) | 1,507 | 0.89% |
| Web Attack - XSS (2) | 652 | 0.38% |
| Web Attack - SQL Injection (3) | 21 | 0.01% |

A classifier that always predicts `Benign` scores **98.72% accuracy** (`0.2484` Macro-F1). Every accuracy figure below must be judged against that baseline.

## Key Findings

Re-evaluating all 13 models with inside-fold scaling, majority-vote cluster mapping, false-positive rates, deduplication, port ablation, and a calibrated benign-only anomaly baseline exposes five operational findings:

1. **99.6% accuracy hides a 20-point Macro-F1 spread:** `Decision Tree`, `Random Forest`, `k-NN (k=2)`, and `k-NN (k=4)` all tie at `99.57%` accuracy, yet Macro-F1 ranges from `0.7468` down to `0.5491`. `ANN` reaches `99.35%` accuracy while missing `97.2%` of XSS and `81.0%` of SQL Injection. Bootstrap 95% intervals on Macro-F1 show `Decision Tree` (`0.704-0.780`) and `Random Forest` (`0.644-0.744`) overlapping, driven largely by `18/21` vs. `11/21` SQLi flows caught, while `k-NN (k=4)` (`0.507-0.596`) and `ANN` (`0.463-0.570`) clearly trail.
2. **L3/L4 flow features separate attack-window traffic from benign far better than they separate attack types:** `Decision Tree` catches `99.17%` of attacks as *some* attack (`1.07` false alerts per 10k benign flows; `4.0 ms` inference per 34k-flow fold vs. `245.9 ms` for `Random Forest` and `51.7 s` for `k-NN`), while `Random Forest` cuts false alarms to `0.18 / 10k` (3 total false positives vs. 18 for `Decision Tree`). The two are comparable on Macro-F1 with an operational tradeoff: speed vs. fewer false alarms. Both heavily confuse Brute Force and XSS (`340` XSS → Brute Force and `351` Brute Force → XSS for `Decision Tree`). Two competing explanations are plausible and neither is tested here: flow statistics omit HTTP payloads, and the original CICFlowMeter labels contain noise (Engelen et al., 2021). It is also untested whether the flow features separate attacks themselves or the attacker host's network-stack fingerprint (for example, TCP window sizes); the planned v2 ablation addresses this.
3. **Clustering collapses under class imbalance; SVM fails to converge under the notebook's settings:** Fixing arbitrary cluster-ID numbering via training-fold majority vote reveals that `K-Means`, `EM`, and `SOM` assign all clusters to `Benign` (`0.00%` attack recall, matching the always-Benign baseline). That is the expected outcome of majority-vote mapping when `98.7%` of flows are benign, so it shows the imbalance rather than a ceiling for clustering. The notebook's original accuracies for these models (`0.30` / `0.26` / `0.29`) came from comparing raw cluster IDs to class labels. `SVM` hits the notebook's `max_iter=1000` cap (`Hit iteration cap = True`), inflating false alarms to `2,819 / 10k` (`28.2%` FPR); this reflects that setting, not SVMs in general.
4. **Ablations show port sensitivity in some models and rare-class noise:**
   - **Deduplication (`--dedupe`):** Removes `6,052` exact duplicates (`3.56%`; `0` label conflicts; `99.4%` Benign). `k-NN (k=1)` Macro-F1 barely shifts (`0.6405 → 0.6403`), showing exact row repeats are not the primary inflation source, while `Random Forest` SQLi recall swings from `52.4%` (`11/21`) to `28.6%` (`6/21`), highlighting small-sample variance on 21 SQLi flows.
   - **Dropping `Destination Port` (`--drop-ports`):** `Naive Bayes` false positives surge `586 → 13,353` flows (`34.9 → 794.6 / 10k`, **22.8×**) and `k-NN (k=1)` rises `21 → 58`, so those models lean on the port. `Random Forest` moves `3 → 6` false positives, too few to interpret. `Decision Tree` is unchanged (`18 → 18` false positives; Macro-F1 `0.7468 → 0.7355`), consistent with it relying on other, non-port features that remain untested.
5. **A calibrated benign-only `Isolation Forest` performs below chance on single flows:** Fitting `Isolation Forest` strictly on raw benign flows (default settings, all 78 features) and calibrating thresholds on a held-out 20% benign validation split yields realized FPRs of `1.00%` and `0.10%`. This is a calibration sanity check, because validation and test benign flows come from the same distribution under random CV. At `1%` FPR it catches only `5 of 2,180` attacks (`0.23%` recall; about `22` expected by chance), with `0.0218` PR-AUC (vs. `0.0128` random baseline), and `0.00%` recall at `0.1%` FPR. This is a result for this detector and feature set, not for single-flow features in general: the supervised models reach `97.7%` or higher any-attack recall on the same 78 features. Why attacks score as typical is untested; one hypothesis is that the roughly 1,500 brute-force flows are near-duplicates that form a dense cluster. LOF, One-Class SVM, ROC-AUC, and time-window features are planned for v2.

**Replication note:** In `benchmark_results_notebook.csv`, `Recall` equals `Accuracy` on all 13 rows, because weighted-average recall is accuracy by definition, so that column adds no information about rare classes.

![Accuracy vs Macro-F1 and Per-Class Recall](results/figures/fig1_accuracy_vs_macro_f1.png)
![Ablation False-Alarm Stability and Benign-Only Anomaly Limits](results/figures/fig2_ablation_and_anomaly.png)

### Summary Results (5-Fold Stratified CV, Full 170,231 Flows)

| Algorithm | Accuracy | Macro-F1 | Any-Attack Recall | False Alerts / 10k Benign | Recall BF | Recall XSS | Recall SQLi *(n=21)* | T2 (ms/fold) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority baseline (always Benign) | 0.9872 | 0.2484 | 0.00% | 0.00 | 0.000 | 0.000 | 0.000 | — |
| **Decision Tree** | **0.9957** | **0.7468** | **99.17%** | 1.07 | 0.761 | 0.460 | 0.857 | **4.0** |
| **Random Forest** | **0.9957** | 0.6996 | 97.80% | **0.18** | 0.823 | 0.298 | 0.524 | 245.9 |
| k-NN (k=1) | 0.9952 | 0.6405 | 99.31% | 1.25 | 0.745 | 0.390 | 0.429 | 51,663.5 |
| ANN | 0.9935 | 0.5162 | 97.71% | 26.06 | 0.989 | 0.028 | 0.191 | 257.2 |
| Naive Bayes | 0.9884 | 0.4554 | 99.63% | 34.87 | 0.098 | 0.946 | 1.000 | 89.3 |
| SVM *(iter cap hit)* | 0.7138 | 0.2301 | 98.44% | 2,819.20 | 0.123 | 0.969 | 0.952 | 14,781.1 |
| K-Means / EM / SOM *(mapped)* | 0.9872 | 0.2484 | 0.00% | 0.00 | 0.000 | 0.000 | 0.000 | 12–789 |

*Any-Attack Recall is computed from `confusion_matrices.json` (it is not a column of `extended_cv.csv`). T2 is batch inference time per 34k-flow fold, from a single run on a 2-vCPU Colab instance.*

### Calibrated Benign-Only Anomaly Baseline (`Isolation Forest`)

| Variant | Target FPR | Realized FPR | False Alerts / 10k Benign | PR-AUC | Any-Attack Recall | Detect BF | Detect XSS | Detect SQLi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full (78 features) | 1.0% | 1.00% | 99.8 | 0.0218 | 0.23% | 0.00% | 0.77% | 0.00% |
| Full (78 features) | 0.1% | 0.10% | 10.0 | 0.0218 | 0.00% | 0.00% | 0.00% | 0.00% |
| Deduplicated (78 features) | 1.0% | 1.01% | 100.9 | 0.0224 | 0.33% | 0.00% | 1.07% | 0.00% |
| No Destination Port (77 features) | 1.0% | 1.03% | 102.9 | 0.0211 | 2.02% | 1.86% | 2.45% | 0.00% |

*At roughly 1% FPR, chance-level recall is about 1%. The no-port variant's 2.02% is 44 of 2,180 flows (about 2× chance) and is not interpreted as an improvement.*

*Full tables (`extended_cv*.csv`, `anomaly_cv*.csv`), original notebook output (`benchmark_results_notebook.csv`), confusion matrices (`confusion_matrices*.json`), and hardware/library metadata (`data_report*.json`) are committed in [`results/`](results/).*

## Extended Evaluation

[`src/ids_eval.py`](src/ids_eval.py) preserves the original 13 paper configurations (`notebooks/Final_Project.ipynb` is kept unchanged for comparison) while fixing evaluation leaks and adding security-relevant checks:

- **Encoding-safe label mapping:** maps raw labels by substring match so corrupted dash characters in Kaggle/UTF-8 copies do not silently drop attack rows.
- **Leakage-free preprocessing:** fits `StandardScaler` + `[-3, 3]` clipping strictly inside each CV fold for the 13 benchmark models (the original notebook scaled before splitting).
- **Benign-only calibrated anomaly baseline:** fits `Isolation Forest` on raw unclipped benign training flows only (`y == 0`), calibrates `1%` and `0.1%` FPR thresholds on an internal 20% benign validation slice, and evaluates binary PR-AUC plus per-attack detection rates.
- **Fair cluster evaluation & convergence checks:** maps K-Means / EM / SOM cluster IDs via training-fold majority vote and records `ConvergenceWarning` flags (`Hit iteration cap`).
- **Operational metrics & ablations:** reports Macro-F1, per-class recall/F1, FPR, false alerts per 10k benign flows, confusion matrices, exact vs. feature-only duplicate audits (`--dedupe`), and port-shortcut removal (`--drop-ports`).
- **Tests:** a `pytest` suite ([`tests/test_ids_eval.py`](tests/test_ids_eval.py)) covering label parsing, cluster mapping, FPR math, `drop_ports`-before-`dedupe` ordering, and a synthetic benign-only invariance test showing that attack rows never influence `Isolation Forest` training or threshold calibration. A dedicated test for in-fold scaling is planned.

## Reproduce

```bash
git clone https://github.com/jaydenxaf/ML-IDS-Benchmark.git
cd ML-IDS-Benchmark
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest

# Download the Thursday CSV into data/ (see data/README.md), then run:
python -m src.ids_eval --csv data/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
python -m src.ids_eval --csv data/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv --dedupe
python -m src.ids_eval --csv data/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv --drop-ports

# Regenerate README figures from results/:
python scripts/plot_results.py
```

Use `--models "decision tree,random forest,isolation forest"` for fast local subsets; full 13-model 5-fold runs were executed on Google Colab (`x86_64`, 2 vCPU; exact package versions logged in `results/data_report*.json`).

## Repository Structure

```text
.
├── notebooks/Final_Project.ipynb   # original Colab replication notebook, with outputs
├── src/ids_eval.py                 # leakage-audited evaluation CLI & benign-only anomaly baseline
├── scripts/plot_results.py         # generates README summary figures from results/
├── tests/test_ids_eval.py          # pytest unit tests & benign-only invariance test
├── results/                        # committed CSV tables, JSON confusion matrices, metadata & figures
├── data/                           # place CIC-IDS2017 CSV here (gitignored)
├── requirements.txt
└── requirements-dev.txt
```

## Limitations & Roadmap

**Current limitations:**
- **One day, random splits:** Evaluating on Thursday morning alone with random stratified folds allows flows from the same session to cross train/test splits and omits cross-day benign drift.
- **Single run:** All results come from one 5-fold run with seed 42. The bootstrap intervals above resample the pooled out-of-fold confusion matrix (2,000 draws) and capture test-set sampling noise only, not training or split variance.
- **Original CICFlowMeter labels & tiny SQLi class:** SQL Injection has only 21 flows (~4 per fold), making point estimates noisy. Engelen et al. (2021) corrected CIC-IDS2017's labels and flow construction and separate successful attacks from unsuccessful attempts, so the original web-attack labels likely include many attempts rather than completed payloads.
- **One unsupervised detector:** Only a default `Isolation Forest` was tested as a benign-only model, so the anomaly-detection conclusions apply to that detector and feature set only.
- **No CNN:** Maseer et al.'s CNN configuration is not implemented.

**Roadmap:**
- [x] Re-run all 13 models with inside-fold scaling, majority-vote cluster mapping, per-class metrics, and FPR (`results/extended_cv.csv`)
- [x] Audit exact/feature-only duplicates (`--dedupe`) and port-shortcut dependence (`--drop-ports`)
- [x] Add a strictly benign-only calibrated `Isolation Forest` baseline (`1%` and `0.1%` FPR) with a `pytest` benign-only invariance test
- [x] Record Python, library, and hardware metadata alongside every result artifact
- [ ] **v2 (Planned):**
  - Migrate to Engelen et al. (2021) corrected CIC-IDS2017 labels, separating *Attempted* vs. *Successful* web attacks. Filter or separate `Attempted` flows before the substring label match, which would otherwise fold them into the Brute Force class; make `map_label()` case-insensitive.
  - Evaluate cross-day benign drift (Monday train → Tuesday threshold calibration → Thursday test).
  - Ablate TCP window-size shortcuts and check for duplicated columns (Rosay et al., 2022).
  - Repeat CV over multiple seeds.
  - Add LOF (`novelty=True`), One-Class SVM, and ROC-AUC to the benign-only benchmark, and report cluster attack-enrichment against the 1.28% base rate.
  - Add rolling per-source time-window features to test whether burst context rescues benign-only detection.
  - Add `Any-Attack Recall` to `summarize()` and a dedicated in-fold-scaling test; remove hardcoded values from `plot_results.py`.

## References

- Z. K. Maseer, R. Yusof, N. Bahaman, S. A. Mostafa, C. F. M. Foozy, "Benchmarking of Machine Learning for Anomaly Based Intrusion Detection Systems in the CICIDS2017 Dataset," *IEEE Access*, vol. 9, pp. 22351–22370, 2021. doi:10.1109/ACCESS.2021.3056614
- I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization," *ICISSP*, 2018. (CIC-IDS2017)
- G. Engelen, V. Rimmer, W. Joosen, "Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study," *IEEE Security and Privacy Workshops (SPW)*, pp. 7–12, 2021. doi:10.1109/SPW53761.2021.00009

## License

Released under the MIT License. See [LICENSE](LICENSE).

## Author

Built by [@jaydenxaf](https://github.com/jaydenxaf).
