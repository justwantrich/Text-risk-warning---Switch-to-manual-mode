"""Plot helpers (matplotlib). All functions no-op gracefully if matplotlib
is missing, and always save to disk rather than showing interactively."""

from __future__ import annotations

import os
from typing import Dict

import numpy as np


def _ax():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def risk_coverage_curves(scores_by_method, losses, out_path, alpha=None, title=""):
    plt = _ax()
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for name, s in scores_by_method.items():
        s = np.asarray(s, float)
        order = np.argsort(s)
        l = np.asarray(losses)[order]
        risks = np.cumsum(l) / np.arange(1, len(l) + 1)
        covs = np.arange(1, len(l) + 1) / len(l)
        ax.plot(covs, risks, label=name, lw=1.8)
    if alpha is not None:
        ax.axhline(alpha, ls="--", c="k", lw=1, label=f"target alpha={alpha}")
    ax.set_xlabel("coverage (fraction answered)")
    ax.set_ylabel("selective risk (error among answered)")
    ax.set_title(title or "Risk-coverage curves")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def violation_bar(rows, alpha, delta, out_path, title=""):
    plt = _ax()
    methods = [r["method"] for r in rows]
    viol = [r["violation_rate"] for r in rows]
    cov = [r["mean_coverage"] for r in rows]
    x = np.arange(len(methods))
    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    bars = ax1.bar(x - 0.2, viol, width=0.4, label="risk-violation rate", color="#c0392b")
    ax1.axhline(delta, ls="--", c="k", lw=1, label=f"delta={delta} (allowed)")
    ax1.set_ylabel("P[realized risk > alpha]")
    ax1.set_ylim(0, max(0.6, max(viol) * 1.2 + 1e-6))
    ax2 = ax1.twinx()
    ax2.bar(x + 0.2, cov, width=0.4, label="mean coverage", color="#2980b9", alpha=0.8)
    ax2.set_ylabel("mean coverage")
    ax2.set_ylim(0, 1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, rotation=20, ha="right", fontsize=8)
    ax1.set_title(title or f"Validity vs efficiency (alpha threshold)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper center")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def sweep_line(xvals, series: Dict[str, list], xlabel, ylabel, out_path, title="",
               hline=None, hline_label=None):
    plt = _ax()
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for name, ys in series.items():
        ax.plot(xvals, ys, marker="o", ms=4, label=name, lw=1.8)
    if hline is not None:
        ax.axhline(hline, ls="--", c="k", lw=1, label=hline_label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
