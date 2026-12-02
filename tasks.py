"""Matplotlib views of the fitted Iris models. Feature axes use centimeters."""

import numpy as np


SPECIES = ("setosa", "versicolor", "virginica")
POINT_COLORS = ("#258479", "#bd641a", "#7154a1")
REGION_COLORS = ("#d6eee9", "#fbe6ca", "#e9def4")
MARKERS = ("o", "^", "s")
FEATURES_3D = ("Sepal width (cm)", "Petal length (cm)", "Petal width (cm)")


def _observations(ax, X, y):
    for species in np.unique(y):
        ax.scatter(*X[y == species].T, label=SPECIES[species], marker=MARKERS[species],
                   color=POINT_COLORS[species], edgecolors="white", linewidths=0.6, s=34)
    ax.legend(title="Observed species", loc="upper left")


# Task #1A — 二维分类区域（课件第 43–46 页）
def plot_regions(ax, xx, yy, region, X, y):
    """Fill discrete predictions, then place the labeled measurements over them."""
    ax.contourf(xx, yy, region, levels=np.arange(4) - 0.5, colors=REGION_COLORS)
    _observations(ax, X, y)
    ax.set(xlabel="Petal length (cm)", ylabel="Petal width (cm)",
           xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()))


# Task #1B — 三个品种的概率图（课件第 47–49 页）
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Each probability column has its own panel, with identical contour levels."""
    levels = np.linspace(0, 1, 21)
    for column, (ax, name) in enumerate(zip(axes, class_names)):
        layer = ax.contourf(xx, yy, probabilities[..., column], levels=levels, cmap="viridis")
        ax.set(title=name, xlabel="Petal length (cm)", ylabel="Petal width (cm)")
    axes[0].figure.colorbar(layer, ax=list(axes), ticks=np.linspace(0, 1, 5),
                            label="Species probability")


def _feature_ranges(X):
    margin = 0.05 * np.ptp(X, axis=0)
    return X.min(axis=0) - margin, X.max(axis=0) + margin


def _set_3d_axes(ax, X):
    lower, upper = _feature_ranges(X)
    ax.set(xlabel=FEATURES_3D[0], ylabel=FEATURES_3D[1], zlabel=FEATURES_3D[2],
           xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), zlim=(lower[2], upper[2]))
    ax.view_init(elev=20, azim=-42)


def _decision_plane(ax, model, X):
    # 决策面满足 w @ x + b = 0。选绝对值最大的系数求解，避免除以过小的数。
    weights = model.coef_[0]
    solved = int(np.argmax(np.abs(weights)))
    first, second = [i for i in range(3) if i != solved]
    lower, upper = _feature_ranges(X)
    u, v = np.meshgrid(np.linspace(lower[first], upper[first], 60),
                       np.linspace(lower[second], upper[second], 60))
    h = -(model.intercept_[0] + weights[first] * u + weights[second] * v) / weights[solved]
    coords = [None] * 3
    coords[first], coords[second] = u, v
    coords[solved] = np.where((lower[solved] <= h) & (h <= upper[solved]), h, np.nan)
    ax.plot_surface(*coords, color="#556474", alpha=0.28, linewidth=0, shade=False)


# Task #2 — 三维决策面（课件第 50–52 页）
def plot_boundary_3d(ax, model, X, y):
    """Show the 100 measured flowers alongside the equal-probability plane."""
    _decision_plane(ax, model, X)
    _observations(ax, X, y)
    _set_3d_axes(ax, X)


def _probe_probabilities(model, X):
    lower, upper = _feature_ranges(X)
    grid = np.meshgrid(*(np.linspace(lo, hi, n) for lo, hi, n in zip(lower, upper, (9, 15, 9))),
                       indexing="ij")
    probes = np.column_stack([coordinate.ravel() for coordinate in grid])
    column = list(model.classes_).index(2)  # virginica is Iris label 2.
    return probes, model.predict_proba(probes)[:, column]


def _plot_probes(ax, probes, probability):
    colors = ax.scatter(*probes.T, c=probability, cmap="viridis", vmin=0, vmax=1,
                        s=14, depthshade=False, linewidths=0)
    ax.figure.colorbar(colors, ax=ax, label="P(virginica)", ticks=np.linspace(0, 1, 5),
                       shrink=0.75, pad=0.11)


# Task #3 — 三维概率图（课件第 53 页）
def plot_probability_3d(ax, model, X, y):
    """Query the fitted model at synthetic coordinates spanning all three features."""
    probes, probability = _probe_probabilities(model, X)
    _plot_probes(ax, probes, probability)
    _set_3d_axes(ax, X)


# Task #4 — 决策面附近的不确定区域
def plot_uncertainty_3d(ax, model, X):
    """Locate ambiguous predictions by plotting the 0.4–0.6 band against the plane."""
    probes, probability = _probe_probabilities(model, X)
    ambiguous = (probability >= 0.4) & (probability <= 0.6)
    _decision_plane(ax, model, X)
    _plot_probes(ax, probes[ambiguous], probability[ambiguous])
    _set_3d_axes(ax, X)
