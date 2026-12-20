"""Tests on small synthetic data. They check the evaluation logic, not the
real CIC-IDS2017 results."""
import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score

from src import ids_eval


def make_blobs_imbalanced(seed=0, counts=(3000, 150, 60, 12), d=8):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 6, size=(4, d))
    X = np.vstack(
        [centers[k] + rng.normal(0, 1, size=(n, d)) for k, n in enumerate(counts)]
    )
    y = np.concatenate([np.full(n, k) for k, n in enumerate(counts)])
    return X, y, centers


def test_map_label_handles_corrupted_dash():
    assert ids_eval.map_label("BENIGN") == 0
    assert ids_eval.map_label("Web Attack � Brute Force") == 1
    assert ids_eval.map_label("Web Attack – XSS") == 2
    assert ids_eval.map_label("Web Attack � Sql Injection") == 3
    assert np.isnan(ids_eval.map_label("DDoS"))
    assert np.isnan(ids_eval.map_label(np.nan))


def test_majority_baseline_equals_benign_share():
    _, y, _ = make_blobs_imbalanced()
    base = ids_eval.majority_baseline(y)
    assert base["Accuracy"] == pytest.approx((y == 0).mean())
    assert base["Recall Benign"] == 1.0
    assert base["Recall SQL Injection"] == 0.0


def test_cluster_mapper_fixes_label_permutation():
    X, y, centers = make_blobs_imbalanced()
    # Start the centers permuted so cluster ids do NOT line up with label ids.
    init = centers[[1, 2, 3, 0]]
    raw = KMeans(n_clusters=4, init=init, n_init=1, random_state=0).fit(X).predict(X)
    assert accuracy_score(y, raw) < 0.2  # raw cluster ids look terrible

    mapped = ids_eval.ClusterLabelMapper(
        KMeans(n_clusters=4, init=init, n_init=1, random_state=0)
    ).fit(X, y).predict(X)
    assert accuracy_score(y, mapped) > 0.99  # same clusters, correctly named


def test_loader_cleans_and_dedupes(tmp_path):
    text = (
        " Flow Duration, Feature B, Label\n"
        "1,2,BENIGN\n"
        "3,4,BENIGN\n"
        "3,4,BENIGN\n"  # exact duplicate
        "inf,5,BENIGN\n"  # dropped (inf)
        "6,,BENIGN\n"  # dropped (NaN)
        "7,8,Web Attack – Brute Force\n"
        "9,10,Web Attack – XSS\n"
        "11,12,Web Attack – Sql Injection\n"
        "13,14,DDoS\n"  # not a target class
    )
    path = tmp_path / "toy.csv"
    path.write_bytes(text.encode("cp1252"))  # en dash is byte 0x96, invalid UTF-8

    X, y, info = ids_eval.load_web_attacks(path)
    assert X.shape == (6, 2)
    assert X.dtype == np.float32
    assert info["duplicate_rows"] == 1
    assert info["class_counts"] == {
        "Benign": 3, "Brute Force": 1, "XSS": 1, "SQL Injection": 1,
    }

    X2, y2, info2 = ids_eval.load_web_attacks(path, dedupe=True)
    assert X2.shape == (5, 2) and info2["rows_used"] == 5

    X3, y3, info3 = ids_eval.load_web_attacks(path, drop_ports=True)
    assert X3.shape[1] == 2 and info3["drop_ports"] is True

    


def test_evaluate_cv_reports_per_class_metrics():
    X, y, _ = make_blobs_imbalanced()
    models = ids_eval.build_models(X.shape[1])
    keep = {k: v for k, v in models.items() if k in {"Decision Tree", "K-Means"}}
    table, matrices = ids_eval.evaluate_cv(keep, X, y)

    assert table["Algorithm"].tolist()[0].startswith("Majority class")
    for col in ["Accuracy", "Macro-F1", "Recall SQL Injection", "T1(s)"]:
        assert col in table.columns
    tree = table.set_index("Algorithm").loc["Decision Tree"]
    assert tree["Accuracy"] > 0.95
    assert tree["Recall Benign"] > 0.95
    assert matrices["Decision Tree"].sum() == len(y)  # every row predicted once

def test_summarize_fpr_and_benign_only():
    y_true = np.array([0,0,0,0,1,2,3])
    y_pred = np.array([0,0,2,3,1,0,3])
    # Indices 2 and 3: true=0 (Benign), predicted=2,3 (malicious)
    row = ids_eval.summarize(y_true, y_pred)
    assert row["FPR"] == pytest.approx(0.5)
    assert row["False Alerts / 10k Benign"] == pytest.approx(5000.0)

    # Edge case: all Benign
    benign_only = ids_eval.summarize(np.array([0,0]), np.array([0,0]))
    assert benign_only["FPR"] == 0.0

def test_benign_anomaly_detector_ignores_attack_rows():
    X, y, _ = make_blobs_imbalanced(seed=1, counts=(200, 20, 10, 5), d=4)
    X_corrupted = X.copy()
    X_corrupted[y != 0] = 1e9  # massively corrupt every attack row

    base_est = IsolationForest(n_estimators=50, random_state=42)
    det_clean = ids_eval.BenignAnomalyDetector(base_est, seed=42).fit(X, y)
    det_corrupt = ids_eval.BenignAnomalyDetector(base_est, seed=42).fit(X_corrupted, y)

    X_probe = X[:30]
    assert np.array_equal(det_clean.anomaly_score(X_probe), det_corrupt.anomaly_score(X_probe))
    assert det_clean.thresholds_ == det_corrupt.thresholds_


def test_evaluate_anomaly_cv_detects_xss():
    rng = np.random.default_rng(7)
    X_benign = rng.normal(0, 1, size=(400, 4))
    X_bf = rng.normal(25, 0.5, size=(10, 4))
    X_xss = rng.normal(50, 0.5, size=(10, 4))
    X_sqli = rng.normal(-50, 0.5, size=(10, 4))
    X = np.vstack([X_benign, X_bf, X_xss, X_sqli]).astype(np.float32)
    y = np.concatenate([
        np.zeros(len(X_benign), dtype=int),
        np.full(len(X_bf), 1, dtype=int),
        np.full(len(X_xss), 2, dtype=int),
        np.full(len(X_sqli), 3, dtype=int),
    ])

    detector = ids_eval.BenignAnomalyDetector(
        IsolationForest(n_estimators=50, random_state=42),
        target_fprs=(0.01, 0.001),
        val_frac=0.2,
        seed=42,
    )
    table = ids_eval.evaluate_anomaly_cv(detector, X, y, n_splits=2, seed=42)
    assert len(table) == 2
    assert (table["Detect XSS"] == 1.0).all()
    assert (table["Detect SQL Injection"] == 1.0).all()
    assert (table["PR-AUC"] > 0.99).all()


def test_drop_ports_runs_before_dedupe(tmp_path):
    text = (
        "Flow Duration, Destination Port, Label\n"
        "100,80,BENIGN\n"
        "100,443,BENIGN\n"  # differs only in Destination Port
        "200,80,Web Attack - XSS\n"
    )
    path = tmp_path / "ports.csv"
    path.write_text(text, encoding="utf-8")

    # Without drop_ports, rows 1 and 2 are distinct -> 3 rows remain
    X_kept, _, info_kept = ids_eval.load_web_attacks(path, dedupe=True, drop_ports=False)
    assert X_kept.shape == (3, 2)
    assert info_kept["dropped_columns"] == []

    # With drop_ports before dedupe, rows 1 and 2 collapse to 1 -> 2 rows remain
    X_drop, _, info_drop = ids_eval.load_web_attacks(path, dedupe=True, drop_ports=True)
    assert X_drop.shape == (2, 1)
    assert info_drop["duplicate_rows"] == 1
    assert info_drop["dropped_columns"] == ["Destination Port"]
    assert info_drop["drop_ports"] is True