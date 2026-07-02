"""Calibrate an SVM with Platt scaling and visualize the improvement.

Pipeline:
  1. Train an RBF-kernel SVM on the training split.  SVMs output margins
     (decision-function scores), not probabilities, and pushing margins
     through a naive sigmoid produces badly miscalibrated "probabilities".
  2. Score the held-out calibration split with the frozen SVM and fit a
     1-D logistic regression (Platt scaling) on (score, label) pairs.
  3. On the test split, compare naive-sigmoid probabilities against
     Platt-scaled probabilities via reliability diagrams, ECE and Brier
     score.  Output: calibration_curves.png.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from platt import PlattScaler, brier_score, expected_calibration_error

SEED = 7


def main() -> None:
    X, y = make_classification(
        n_samples=6000,
        n_features=20,
        n_informative=8,
        n_redundant=4,
        class_sep=0.8,
        flip_y=0.06,
        random_state=SEED,
    )
    # 50% train / 25% calibration (a.k.a. validation) / 25% test.
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.5, random_state=SEED, stratify=y
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.5, random_state=SEED, stratify=y_tmp
    )

    print("== 1) Train the uncalibrated model (RBF SVM) ==")
    svm = SVC(kernel="rbf", gamma="scale", C=1.0, random_state=SEED)
    svm.fit(X_train, y_train)
    acc = (svm.predict(X_test) == y_test).mean()
    print(f"   test accuracy: {acc:.4f}")

    # Raw margins on calibration and test sets (the frozen model's "logits").
    s_cal = svm.decision_function(X_cal)
    s_test = svm.decision_function(X_test)

    # Naive probabilities: squash the margin with a plain sigmoid.
    p_naive = 1.0 / (1.0 + np.exp(-s_test))

    print("== 2) Fit Platt scaling on the calibration split ==")
    scaler = PlattScaler().fit(s_cal, y_cal)
    a, b = scaler.coef
    print(f"   learned mapping: sigma({a:.3f} * score + {b:+.3f})")
    p_platt = scaler.predict_proba(s_test)

    print("== 3) Compare calibration on the test split ==")
    rows = [("naive sigmoid(margin)", p_naive), ("Platt-scaled", p_platt)]
    header = f"{'probabilities':<24}{'ECE':>8}{'Brier':>9}"
    print(header)
    print("-" * len(header))
    for name, probs in rows:
        ece = expected_calibration_error(y_test, probs)
        brier = brier_score(y_test, probs)
        print(f"{name:<24}{ece:>8.4f}{brier:>9.4f}")

    # ------------------------------------------------------------------ #
    # Reliability diagram + confidence histograms
    # ------------------------------------------------------------------ #
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.plot([0, 1], [0, 1], "k--", label="perfect calibration")
    for name, probs in rows:
        frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=10)
        ax1.plot(mean_pred, frac_pos, marker="o", label=name)
    ax1.set_xlabel("mean predicted probability")
    ax1.set_ylabel("empirical fraction of positives")
    ax1.set_title("Reliability diagram (test set)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    for name, probs in rows:
        ax2.hist(probs, bins=20, range=(0, 1), alpha=0.55, label=name)
    ax2.set_xlabel("predicted probability")
    ax2.set_ylabel("count")
    ax2.set_title("Confidence distribution")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig("calibration_curves.png", dpi=150)
    print("Saved calibration_curves.png")


if __name__ == "__main__":
    main()
