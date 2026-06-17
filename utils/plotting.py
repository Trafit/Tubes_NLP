# utils/plotting.py — Semua fungsi visualisasi (confusion matrix, loss curve, dll)
 

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.figure
import seaborn as sns

# Warna tema dark dashboard
DARK_BG   = "#0F1117"
CARD_BG   = "#161B27"
BORDER    = "#1E2D3D"
TEXT_DIM  = "#6B7A8D"
TEXT_MAIN = "#C9D1D9"


def _apply_dark_axes(ax):
    """Terapkan tema dark ke satu axis matplotlib."""
    ax.set_facecolor(CARD_BG)
    ax.spines[:].set_color(BORDER)
    ax.tick_params(colors=TEXT_DIM, labelsize=9)
    ax.grid(color=BORDER, linewidth=0.6, alpha=0.8)


def plot_confusion_matrix(cm_data: list, model_name: str, color: str) -> plt.Figure:
    """
    Heatmap confusion matrix untuk satu model.

    Args:
        cm_data   : list 2x2, misalnya [[54,2],[6,76]]
        model_name: nama model untuk judul
        color     : hex color untuk colormap
    """
    cm  = np.array(cm_data)
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    fig.patch.set_facecolor(CARD_BG)
    ax.set_facecolor(CARD_BG)

    cmap = sns.light_palette(color, as_cmap=True)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap=cmap, ax=ax,
        xticklabels=["SDG 2", "SDG 15"],
        yticklabels=["SDG 2", "SDG 15"],
        linewidths=1, linecolor="#0D1117",
        annot_kws={"size": 16, "weight": "bold", "color": "white"},
        cbar=False,
    )

    ax.set_title(f"Confusion Matrix\n{model_name}",
                 color=TEXT_MAIN, fontsize=11, pad=12, fontweight="600")
    ax.set_xlabel("Predicted", color=TEXT_DIM, fontsize=10, labelpad=8)
    ax.set_ylabel("Actual",    color=TEXT_DIM, fontsize=10, labelpad=8)
    ax.tick_params(colors=TEXT_DIM, labelsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout()
    return fig


def plot_probability_bar(prob_sdg2: float, prob_sdg15: float) -> plt.Figure:
    """
    Horizontal bar chart distribusi probabilitas prediksi.

    Args:
        prob_sdg2 : probabilitas kelas SDG 2
        prob_sdg15: probabilitas kelas SDG 15
    """
    fig, ax = plt.subplots(figsize=(6, 2.2))
    fig.patch.set_facecolor(CARD_BG)
    ax.set_facecolor(CARD_BG)

    bars = ax.barh(
        ["SDG 15", "SDG 2"],
        [prob_sdg15, prob_sdg2],
        color=["#3B82F6", "#10B981"],
        height=0.45,
        alpha=0.9,
    )
    ax.set_xlim(0, 1.15)

    for bar, val in zip(bars, [prob_sdg15, prob_sdg2]):
        ax.text(
            val + 0.02, bar.get_y() + bar.get_height() / 2,
            f"{val:.1%}", va="center",
            color=TEXT_MAIN, fontsize=11, fontweight="600",
            fontfamily="monospace",
        )

    ax.tick_params(colors=TEXT_DIM, labelsize=10)
    ax.spines[:].set_color(BORDER)
    ax.grid(axis="x", color=BORDER, linewidth=0.5)
    plt.tight_layout()
    return fig


def plot_training_curves(training_data: dict) -> plt.Figure:
    """
    Loss curve dan validation accuracy untuk BERT dan DistilBERT.

    Args:
        training_data: dict berisi history per model
                       {"BERT": {"train_loss":[], "val_loss":[], "val_acc":[]}, ...}
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    fig.patch.set_facecolor(DARK_BG)
    for ax in axes:
        _apply_dark_axes(ax)

    COLORS = {"BERT": "#3B82F6", "DistilBERT": "#10B981"}

    for model_name, hist in training_data.items():
        c  = COLORS.get(model_name, "#8B5CF6")
        ep = range(1, len(hist["train_loss"]) + 1)

        axes[0].plot(ep, hist["train_loss"], "o--", color=c,
                     alpha=0.5, linewidth=1.5, markersize=5,
                     label=f"{model_name} Train")
        axes[0].plot(ep, hist["val_loss"], "o-", color=c,
                     linewidth=2, markersize=6,
                     label=f"{model_name} Val")

        axes[1].plot(ep, [v * 100 for v in hist["val_acc"]],
                     "o-", color=c, linewidth=2, markersize=6,
                     label=model_name)

    for ax, title, ylabel in zip(
        axes,
        ["Training & Validation Loss", "Validation Accuracy (%)"],
        ["Cross-Entropy Loss", "Accuracy (%)"],
    ):
        ax.set_title(title, color=TEXT_MAIN, fontsize=11, fontweight="600", pad=10)
        ax.set_xlabel("Epoch", color=TEXT_DIM, fontsize=9)
        ax.set_ylabel(ylabel, color=TEXT_DIM, fontsize=9)
        ax.legend(fontsize=8, facecolor=CARD_BG,
                  edgecolor=BORDER, labelcolor=TEXT_MAIN)

    plt.tight_layout(pad=2)
    return fig


def plot_f1_comparison(results: dict) -> plt.Figure:
    """
    Grouped bar chart perbandingan F1-score semua model.

    Args:
        results: dict hasil evaluasi per model
    """
    models   = list(results.keys())
    f1_sdg2  = [results[m]["f1_sdg2"]  for m in models]
    f1_sdg15 = [results[m]["f1_sdg15"] for m in models]
    f1_macro = [results[m]["f1_macro"] for m in models]

    x = np.arange(len(models))
    w = 0.26

    fig, ax = plt.subplots(figsize=(10, 4.5))
    fig.patch.set_facecolor(DARK_BG)
    _apply_dark_axes(ax)
    ax.grid(axis="y", color=BORDER, linewidth=0.6, alpha=0.8)

    b1 = ax.bar(x - w, f1_sdg2,  w, label="F1 — SDG 2",  color="#10B981", alpha=0.9)
    b2 = ax.bar(x,     f1_sdg15, w, label="F1 — SDG 15", color="#3B82F6", alpha=0.9)
    b3 = ax.bar(x + w, f1_macro, w, label="F1 — Macro",  color="#8B5CF6", alpha=0.9)

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 0.004,
                f"{h:.3f}", ha="center", va="bottom",
                fontsize=8.5, fontweight="600",
                color=TEXT_MAIN, fontfamily="monospace",
            )

    # Garis baseline
    baseline_f1 = results["Decision Tree + TF-IDF"]["f1_macro"]
    ax.axhline(y=baseline_f1, color="#F59E0B",
               linestyle="--", linewidth=1.2, alpha=0.6)
    ax.text(len(models) - 0.3, baseline_f1 + 0.008,
            f"Baseline {baseline_f1:.3f}", color="#F59E0B", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(models, color=TEXT_MAIN, fontsize=10)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("F1-Score", color=TEXT_DIM, fontsize=9)
    ax.set_title("Perbandingan F1-Score — Semua Model",
                 color=TEXT_MAIN, fontsize=12, fontweight="600", pad=12)
    ax.legend(fontsize=9, facecolor=CARD_BG,
              edgecolor=BORDER, labelcolor=TEXT_MAIN)

    plt.tight_layout()
    return fig