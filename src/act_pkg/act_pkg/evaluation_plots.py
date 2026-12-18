"""Descriptive plots from per-frame and per-episode evaluation outputs."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def boxplot(values: dict[str, list[float]], title: str, ylabel: str, path: Path) -> None:
    labels = list(values)
    fig, ax = plt.subplots(figsize=(max(8, len(labels)*1.3), 5))
    ax.boxplot([values[label] for label in labels], tick_labels=labels, showfliers=True)
    ax.set(title=title, ylabel=ylabel)
    ax.tick_params(axis='x', labelrotation=25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
