"""Fit the supplied Iris classifiers and generate the seven assignment figures."""

import argparse
from functools import partial
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import (plot_boundary_3d, plot_probabilities, plot_probability_3d,
                   plot_regions, plot_uncertainty_3d)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--completed", action="store_true",
                        help="Return a failure status for an unfinished plotting call.")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    # Task #1：准备二维数据，比较逻辑回归与随机森林。
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])
    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
    grid = np.column_stack((xx.ravel(), yy.ravel()))
    classifiers = [
        ("logistic", "Logistic regression", LogisticRegression(max_iter=500)),
        ("forest", "Random forest", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]
    jobs = []
    for name, title, model in classifiers:
        model.fit(scaler.transform(X[train]), y[train])
        p = model.predict_proba(scaler.transform(grid))
        region = model.classes_[p.argmax(axis=1)].reshape(xx.shape)
        accuracy = model.score(scaler.transform(X[val]), y[val])
        print(name, "validation accuracy", accuracy)
        # Task #1A：分类区域图。
        jobs.append((name + "_regions", title + " · Predicted regions", "2d",
                     partial(plot_regions, xx=xx, yy=yy, region=region, X=X, y=y)))
        # Task #1B：三个品种的概率子图。
        jobs.append((name + "_probabilities", title + " · Class probabilities", "panels",
                     partial(plot_probabilities, xx=xx, yy=yy, probabilities=p.reshape(*xx.shape, -1),
                             class_names=iris.target_names[model.classes_])))

    # This model describes geometry in raw centimeters, using both non-setosa species.
    mask = y > 0
    X3, y3 = iris.data[mask, 1:4], y[mask]
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)
    jobs.extend([
        # Task #2：三维决策面。
        ("boundary_3d", "Observed flowers and the P(virginica) = 0.5 plane", "3d",
         partial(plot_boundary_3d, model=model3, X=X3, y=y3)),
        # Task #3：三维概率图。
        ("probability_3d", "Predicted probability across the feature space", "3d",
         partial(plot_probability_3d, model=model3, X=X3, y=y3)),
        # Task #4：自选扩展，展示决策面附近的不确定区域。
        ("uncertainty_3d", "Where is the classifier uncertain?\nProbes with P(virginica) from 0.4 to 0.6 around the 0.5 plane",
         "3d", partial(plot_uncertainty_3d, model=model3, X=X3)),
    ])

    unfinished = 0
    for filename, title, kind, draw in jobs:
        if kind == "panels":
            fig, ax = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
        elif kind == "3d":
            fig, ax = plt.subplots(figsize=(9, 6), subplot_kw={"projection": "3d"})
            fig.subplots_adjust(left=0.04, right=0.92, top=0.88, bottom=0.10)
        else:
            fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        try:
            fig.suptitle(title)
            draw(ax)
            fig.savefig(args.out / (filename + ".png"), dpi=160, bbox_inches="tight", pad_inches=0.2)
            print("SAVED", filename)
        except NotImplementedError as exc:
            unfinished += 1
            print("TODO", exc)
        finally:
            plt.close(fig)
    print("Unfinished plotting calls:", unfinished)
    raise SystemExit(1 if args.completed and unfinished else 0)


if __name__ == "__main__":
    main()
