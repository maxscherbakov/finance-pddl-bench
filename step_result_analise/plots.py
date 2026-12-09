"""Графики для ноутбука ``result_analise.ipynb``.

Каждая функция ``fig_*`` возвращает готовую ``matplotlib.figure.Figure``.
Ноутбук отвечает только за компоновку разделов, отображение и (опционально)
сохранение картинок в ``step_result_analise/figures``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .data import (
    ERROR_CATEGORIES,
    ERROR_LABELS,
    FAMILY_LABELS,
    FAMILY_ORDER,
    FORCED_METRICS,
    LENGTH_CLASS_LABELS,
    LENGTH_CLASS_ORDER,
    METRIC_LABELS,
    MODEL_COLORS,
    MODEL_ORDER,
    MODEL_SHORT,
    PAIRED_METRICS,
    STRICT_METRICS,
    VARIANT_LABELS,
    VARIANT_ORDER,
    topology_family,
)

FAMILY_COLORS: dict[str, str] = {
    "chain": "#1f77b4",
    "linear_20": "#17becf",
    "linear_60": "#0d7f8c",
    "bottleneck": "#ff7f0e",
    "mesh": "#9467bd",
    "graph_d3": "#2ca02c",
    "graph_d5": "#6ba64a",
    "cycles": "#d62728",
    "producer_consumer": "#8c564b",
    "other": "#7f7f7f",
}

LENGTH_COLORS: dict[str, str] = {
    "shorter": "#d95f02",
    "equal": "#1b9e77",
    "longer": "#7570b3",
}


# ---------------------------------------------------------------------------
# Общие помощники
# ---------------------------------------------------------------------------


def apply_theme() -> None:
    """Единый стиль графиков."""
    sns.set_theme(style="whitegrid", context="notebook")
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_figure(
    fig: plt.Figure,
    name: str,
    out_dir: str | Path,
    *,
    enabled: bool = True,
    dpi: int = 150,
) -> Path | None:
    """Сохраняет фигуру в ``out_dir/name`` (PNG), если сохранение включено."""
    if not enabled:
        return None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", dpi=dpi)
    return path


def _present_models(df: pd.DataFrame, column: str = "model") -> list[str]:
    present = set(df[column].dropna().unique())
    ordered = [model for model in MODEL_ORDER if model in present]
    ordered += sorted(present - set(ordered))
    return ordered


def _model_ticks(models: Sequence[str]) -> list[str]:
    return [MODEL_SHORT.get(model, model).replace(" ", "\n", 1) for model in models]


def _set_model_xticks(ax, models: Sequence[str], rotation: int = 18) -> None:
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels(_model_ticks(models), rotation=rotation, ha="right")

def _annotate_bars(
    ax,
    fmt: str = "{:.2f}",
    *,
    fontsize: int = 8,
    dy: float = 3,
    min_abs: float = 0.0,
) -> None:
    for patch in ax.patches:
        height = patch.get_height()
        width = patch.get_width()
        if not np.isfinite(height) or width == 0:
            continue
        if abs(height) < min_abs:
            continue

        x = patch.get_x() + width / 2
        offset = dy if height >= 0 else -dy
        va = "bottom" if height >= 0 else "top"

        ax.annotate(
            fmt.format(height),
            (x, height),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=fontsize,
        )

def _heatmap(
    ax,
    data: pd.DataFrame,
    *,
    title: str,
    cmap: str = "RdYlGn",
    vmin: float | None = 0,
    vmax: float | None = 1,
    center: float | None = None,
    fmt: str = ".2f",
    annot_size: int = 8,
    cbar_label: str = "",
    linewidths: float = 0.4,
    annot_data: pd.DataFrame | None = None,
    bad_color: str = "#ececec",
):
    colormap = plt.get_cmap(cmap).copy()
    colormap.set_bad(bad_color)
    sns.heatmap(
        data,
        ax=ax,
        cmap=colormap,
        vmin=vmin,
        vmax=vmax,
        center=center,
        annot=True if annot_data is None else annot_data,
        fmt=fmt if annot_data is None else "",
        annot_kws={"size": annot_size},
        linewidths=linewidths,
        linecolor="white",
        cbar_kws={"shrink": 0.8, "label": cbar_label},
    )
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("")
    return ax


def _family_separators(ax, families: Sequence[str], *, axis_vertical: bool = True) -> None:
    """Рисует границы между семействами на теплокарте."""
    boundaries = []
    for idx in range(1, len(families)):
        if families[idx] != families[idx - 1]:
            boundaries.append(idx)
    for boundary in boundaries:
        if axis_vertical:
            ax.axhline(boundary, color="black", lw=1.1, alpha=0.8)
        else:
            ax.axvline(boundary, color="black", lw=1.1, alpha=0.8)


def _ordered_configs(df: pd.DataFrame) -> list[str]:
    configs = (
        df[["config", "add_actions", "add_types", "add_predicates"]]
        .drop_duplicates()
        .sort_values(["add_actions", "add_types", "add_predicates"])
    )
    return configs["config"].tolist()


def _topology_order(df: pd.DataFrame, metric: str = "ForcedCompleteness") -> list[str]:
    means = df.groupby("topology_id")[metric].mean()
    families = {topology: topology_family(topology) for topology in means.index}

    def key(topology: str):
        family = families[topology]
        family_rank = FAMILY_ORDER.index(family) if family in FAMILY_ORDER else len(FAMILY_ORDER)
        return family_rank, -means[topology]

    return sorted(means.index, key=key)


# ---------------------------------------------------------------------------
# 1. Обзор: модели между собой
# ---------------------------------------------------------------------------


def fig_overview_heatmap(
    summary: pd.DataFrame, counts: pd.DataFrame | None = None
) -> plt.Figure:
    metrics = [
        "Executability",
        "Completeness",
        "Optimality",
        "ForcedExecutability",
        "ForcedCompleteness",
        "ForcedOptimality",
    ]
    models = [model for model in MODEL_ORDER if model in summary.index]
    data = summary.loc[models, metrics]
    data.index = [MODEL_SHORT.get(model, model) for model in models]
    data.columns = [
        "Exec\nstrict",
        "Compl\nstrict",
        "Opt\nstrict\n| Compl=1",
        "Exec\nforced",
        "Compl\nforced",
        "Opt\nforced\n| FCompl=1",
    ]

    # Для условной Optimality показываем и значение, и знаменатель.
    annot = data.map(lambda value: "—" if pd.isna(value) else f"{value:.3f}")
    if counts is not None:
        for row, model in enumerate(models):
            for col, metric in enumerate(metrics):
                if metric not in ("Optimality", "ForcedOptimality"):
                    continue
                if model not in counts.index or metric not in counts.columns:
                    continue
                n = counts.loc[model, metric]
                annot.iloc[row, col] = f"{annot.iloc[row, col]}\nn={int(n)}"

    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    _heatmap(
        ax,
        data,
        title="", # "Сводный профиль моделей: Optimality — только среди задач с достигнутой целью",
        fmt=".3f",
        annot_size=8.5,
        annot_data=annot,
        cbar_label="доля (0–1)",
    )
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    return fig


def fig_strict_vs_forced_bars(
    summary: pd.DataFrame, counts: pd.DataFrame | None = None
) -> plt.Figure:
    models = [model for model in MODEL_ORDER if model in summary.index]
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.6), sharey=True)
    for row, metrics in enumerate((STRICT_METRICS, FORCED_METRICS)):
        for col, metric in enumerate(metrics):
            ax = axes[row, col]
            values = summary.loc[models, metric]
            colors = [MODEL_COLORS.get(model, "#777777") for model in models]
            ax.bar(np.arange(len(models)), values, color=colors, width=0.72)
            ax.set_title(METRIC_LABELS[metric])
            ax.set_xticks(np.arange(len(models)))
            if counts is not None and metric in ("Optimality", "ForcedOptimality"):
                labels = [
                    f"{MODEL_SHORT.get(model, model)}\nn={int(counts.loc[model, metric])}"
                    for model in models
                ]
                ax.set_xticklabels(labels, rotation=18, ha="right")
            else:
                _set_model_xticks(ax, models)
            ax.set_ylim(0, 1.06)
            ax.grid(axis="x", visible=False)
            _annotate_bars(ax, fontsize=8)
            if col == 0:
                ax.set_ylabel("среднее значение")
                ax.text(
                    -0.28,
                    0.5,
                    "строгий\n(strict)" if row == 0 else "с прощением\n(forced)",
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=12,
                    fontweight="bold",
                    color="#444444",
                )
    fig.suptitle(
        "Строгие и forced-метрики по моделям; Optimality — только на задачах с достигнутой целью",
        fontsize=13.5,
        fontweight="bold",
        y=1.00,
    )
    fig.tight_layout()
    return fig


def fig_strict_forced_gap(summary: pd.DataFrame, df: pd.DataFrame) -> plt.Figure:
    models = [model for model in MODEL_ORDER if model in summary.index]
    pairs = list(zip(STRICT_METRICS, FORCED_METRICS))
    labels = ["Executability", "Completeness", "Optimality*"]
    rows = []
    for model in models:
        for (strict_metric, forced_metric), label in zip(pairs, labels):
            rows.append(
                {
                    "model": model,
                    "metric": label,
                    "gap": summary.loc[model, forced_metric] - summary.loc[model, strict_metric],
                }
            )
    gap = pd.DataFrame(rows)

    recovery = []
    for model in models:
        group = df[df["model"] == model]
        failed = ~group["strict_ok"]
        recovered = failed & group["forced_ok"]
        rate = recovered.sum() / failed.sum() if failed.sum() else np.nan
        recovery.append({"model": model, "recovery_rate": rate, "failed": int(failed.sum())})
    recovery = pd.DataFrame(recovery)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})

    ax = axes[0]
    sns.barplot(
        data=gap,
        x="model",
        y="gap",
        hue="metric",
        order=models,
        palette={"Executability": "#4477aa", "Completeness": "#66aa55", "Optimality*": "#cc6677"},
        ax=ax,
    )
    # ax.set_title("Прирост forced-метрик относительно strict (forced − strict)")
    ax.set_xlabel("")
    ax.set_ylabel("разница метрик")
    ax.tick_params(axis="x", rotation=18)
    _set_model_xticks(ax, models)
    ax.axhline(0, color="black", lw=0.8)
    ax.legend(title="", loc="upper right")
    _annotate_bars(ax, fmt="{:.2f}", fontsize=7, dy=0.012)

    ax = axes[1]
    colors = [MODEL_COLORS.get(model, "#777777") for model in models]
    ax.bar(np.arange(len(models)), recovery["recovery_rate"], color=colors, width=0.7)
    # ax.set_title("Доля strict-провалов, которые forced-прогон доводит до цели")
    ax.set_xticks(np.arange(len(models)))
    _set_model_xticks(ax, models)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("доля восстановленных задач")
    for idx, row in recovery.iterrows():
        ax.text(
            idx,
            row["recovery_rate"] + 0.015,
            f"{row['recovery_rate']:.2f}\n(n={row['failed']})",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    # fig.suptitle(
    #     "Ключевая идея: forced спасает executability/completeness; *Optimality — условная метрика (при Completeness=1)",
    #     fontsize=12.5,
    #     fontweight="bold",
    # )
    fig.tight_layout()
    return fig


def fig_metric_violins(df: pd.DataFrame) -> plt.Figure:
    metrics = ["Executability", "Completeness", "Optimality", "ForcedOptimality"]
    models = _present_models(df)
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.6), sharey=False)
    for ax, metric in zip(axes.ravel(), metrics):
        sns.violinplot(
            data=df,
            x="model",
            y=metric,
            order=models,
            hue="model",
            palette=MODEL_COLORS,
            hue_order=models,
            cut=0,
            inner="quartile",
            density_norm="width",
            linewidth=0.8,
            legend=False,
            ax=ax,
        )
        means = df.groupby("model")[metric].mean().reindex(models)
        ax.scatter(
            np.arange(len(models)),
            means.values,
            color="black",
            s=22,
            zorder=5,
            label="среднее",
        )
        ax.set_title(METRIC_LABELS[metric])
        ax.set_xlabel("")
        if metric in ("Optimality", "ForcedOptimality"):
            ax.set_ylim(0.55, 1.02)
        else:
            ax.set_ylim(-0.03, 1.03)
        ax.set_xticks(np.arange(len(models)))
        if metric in ("Optimality", "ForcedOptimality"):
            counts = df.groupby("model")[metric].count().reindex(models)
            labels = [
                f"{MODEL_SHORT.get(model, model)}\nn={int(counts[model])}"
                for model in models
            ]
            ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
        else:
            _set_model_xticks(ax, models)
        ax.grid(axis="x", visible=False)
        if ax is axes.ravel()[0]:
            ax.legend(loc="lower right", frameon=True)
    fig.suptitle(
        "Распределение метрик по задачам; для Optimality — только задачи с достигнутой целью",
        fontsize=13.5,
        fontweight="bold",
        y=1.00,
    )
    fig.tight_layout()
    return fig


def fig_ecdf(df: pd.DataFrame) -> plt.Figure:
    metrics = ["Executability", "ForcedOptimality"]
    models = _present_models(df)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), sharey=True)
    for ax, metric in zip(axes, metrics):
        for model in models:
            values = df.loc[df["model"] == model, metric].dropna().sort_values()
            if values.empty:
                continue
            y = np.arange(1, len(values) + 1) / len(values)
            success = (values >= 1.0).mean()
            ax.step(
                values,
                y,
                where="post",
                color=MODEL_COLORS.get(model, None),
                lw=2,
                label=f"{MODEL_SHORT.get(model, model)} (n={len(values)}, =1: {success:.0%})",
            )
        ax.set_title(METRIC_LABELS[metric])
        ax.set_xlabel("значение метрики")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.axvline(1.0, color="gray", ls=":", lw=1)
        ax.grid(alpha=0.3)
        if ax is axes[0]:
            ax.set_ylabel("доля задач ≤ x")
    axes[0].legend(loc="upper left", frameon=True)
    fig.suptitle(
        "ECDF по задачам, где метрика определена; для Optimality — только Completeness=1",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return fig


def fig_success_outcomes(df: pd.DataFrame) -> plt.Figure:
    models = _present_models(df)
    rows = []
    for model in models:
        group = df[df["model"] == model]
        strict = group["strict_ok"]
        forced = group["forced_ok"]
        rows.append(
            {
                "model": model,
                "strict и forced": (strict & forced).mean(),
                "только forced (восстановлен)": ((~strict) & forced).mean(),
                "оба провалили": ((~strict) & (~forced)).mean(),
            }
        )
    outcomes = pd.DataFrame(rows).set_index("model").reindex(models)
    categories = ["strict и forced", "только forced (восстановлен)", "оба провалили"]
    colors = ["#2e7d32", "#8da0cb", "#c62828"]

    fig, ax = plt.subplots(figsize=(12, 4.8))
    bottom = np.zeros(len(models))
    for category, color in zip(categories, colors):
        values = outcomes[category].values
        ax.barh(np.arange(len(models)), values, left=bottom, color=color, label=category)
        bottom += values
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels([MODEL_SHORT.get(model, model) for model in models])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("доля задач")
    # ax.set_title("Исход задачи: строгий успех, спасение forced-прогоном или полный провал")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
    for idx, (_, row) in enumerate(outcomes.iterrows()):
        ax.text(
            row["strict и forced"] / 2 if row["strict и forced"] > 0.12 else row["strict и forced"] + 0.01,
            idx,
            f"{row['strict и forced']:.0%}",
            va="center",
            ha="center" if row["strict и forced"] > 0.12 else "left",
            fontsize=8,
            color="white" if row["strict и forced"] > 0.12 else "black",
        )
        recovered = row["только forced (восстановлен)"]
        if recovered > 0.03:
            ax.text(
                row["strict и forced"] + recovered / 2,
                idx,
                f"+{recovered:.0%}",
                va="center",
                ha="center",
                fontsize=8,
            )
    fig.tight_layout()
    return fig


def fig_repair_steps(df: pd.DataFrame) -> plt.Figure:
    models = _present_models(df)
    means = df.groupby("model")["ForcedSteps"].mean().reindex(models)
    share = (df.assign(needs=df["ForcedSteps"] > 0).groupby("model")["needs"].mean()).reindex(models)

    bins = pd.cut(
        df["ForcedSteps"],
        bins=[-0.1, 0.1, 2.1, 5.1, 10.1, np.inf],
        labels=["0", "1–2", "3–5", "6–10", ">10"],
    )
    distribution = (
        pd.crosstab(df["model"], bins, normalize="index")
        .reindex(index=models, columns=["0", "1–2", "3–5", "6–10", ">10"])
        .fillna(0)
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    colors = [MODEL_COLORS.get(model, "#777777") for model in models]
    ax.barh(np.arange(len(models)), means.values, color=colors)
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels([MODEL_SHORT.get(model, model) for model in models])
    ax.invert_yaxis()
    ax.set_xlabel("среднее число repair-шагов на задачу")
    ax.set_title("Сколько шагов приходится «прощать» forced-прогону")
    for idx, (value, need) in enumerate(zip(means.values, share.values)):
        ax.text(value + 0.05, idx, f"{value:.2f}  (нужен ремонт: {need:.0%})", va="center", fontsize=8)
    ax.set_xlim(0, max(means.values.max() * 1.45, 0.5))

    ax = axes[1]
    bottom = np.zeros(len(models))
    palette = ["#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08519c"]
    for column, color in zip(distribution.columns, palette):
        values = distribution[column].values
        ax.bar(np.arange(len(models)), values, bottom=bottom, color=color, label=column, width=0.72)
        bottom += values
    ax.set_xticks(np.arange(len(models)))
    _set_model_xticks(ax, models)
    ax.set_ylabel("доля задач")
    ax.set_ylim(0, 1.0)
    ax.set_title("Распределение числа repair-шагов")
    ax.legend(title="шагов", ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False)
    fig.suptitle(
        "ForcedSteps: насколько план отличается от валидного после прощения некритичных ошибок",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def fig_length_profile(df: pd.DataFrame) -> plt.Figure:
    models = _present_models(df)
    length = (
        pd.crosstab(df["model"], df["length_class"], normalize="index")
        .reindex(index=models, columns=LENGTH_CLASS_ORDER)
        .fillna(0)
    )
    empty = df.assign(empty=df["llm_steps"] == 0).groupby("model")["empty"].mean().reindex(models)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.7), gridspec_kw={"width_ratios": [1.5, 1, 0.7]})
    ax = axes[0]
    bottom = np.zeros(len(models))
    for column in LENGTH_CLASS_ORDER:
        values = length[column].values
        ax.barh(
            np.arange(len(models)),
            values,
            left=bottom,
            color=LENGTH_COLORS[column],
            label=LENGTH_CLASS_LABELS[column],
        )
        bottom += values
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels([MODEL_SHORT.get(model, model) for model in models])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("доля задач")
    ax.set_title("Длина ответа относительно gold-плана")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, frameon=False)

    ax = axes[1]
    clipped = df.assign(length_clipped=df["LengthRatio"].clip(upper=2.0))
    sns.boxplot(
        data=clipped,
        y="model",
        x="length_clipped",
        order=models,
        hue="model",
        palette=MODEL_COLORS,
        hue_order=models,
        showfliers=False,
        width=0.65,
        linewidth=0.8,
        legend=False,
        ax=ax,
    )
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels([MODEL_SHORT.get(model, model) for model in models])
    ax.set_xlabel("LLM / gold (обрезано на 2.0)")
    ax.set_title("LengthRatio")
    ax.axvline(1.0, color="black", ls=":", lw=1)

    ax = axes[2]
    colors = [MODEL_COLORS.get(model, "#777777") for model in models]
    ax.barh(np.arange(len(models)), empty.values, color=colors)
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels([MODEL_SHORT.get(model, model) for model in models])
    ax.invert_yaxis()
    ax.set_xlabel("доля пустых планов")
    ax.set_title("Пустые планы")
    ax.set_xlim(0, max(empty.max() * 1.35, 0.05))
    for idx, value in enumerate(empty.values):
        ax.text(value + 0.005, idx, f"{value:.1%}", va="center", fontsize=8)

    fig.suptitle(
        "Профиль длины плана: ранняя остановка, пустые ответы и «лишние» действия",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def fig_plan_length_scatter(df: pd.DataFrame) -> plt.Figure:
    models = _present_models(df)
    ncols = 3
    nrows = int(np.ceil(len(models) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(17, 9), squeeze=False)
    for ax in axes.ravel()[len(models) :]:
        ax.set_visible(False)
    for ax, model in zip(axes.ravel(), models):
        group = df[df["model"] == model].copy()
        group = group[(group["gold_steps"] > 0) & (group["llm_steps"] > 0)]
        colors = np.where(group["strict_ok"], "#2e7d32", "#c62828")
        ax.scatter(
            group["gold_steps"],
            group["llm_steps"],
            s=9,
            alpha=0.35,
            c=colors,
            linewidths=0,
        )
        low = max(min(group["gold_steps"].min(), group["llm_steps"].min()), 1)
        high = max(group["gold_steps"].max(), group["llm_steps"].max()) * 1.2
        ax.plot([low, high], [low, high], color="black", ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_title(MODEL_SHORT.get(model, model))
        ax.set_xlabel("gold steps (log)")
        ax.set_ylabel("LLM steps (log)")
        ax.text(
            0.03,
            0.97,
            f"пустых: {(df.loc[df['model'] == model, 'llm_steps'] == 0).mean():.1%}",
            transform=ax.transAxes,
            va="top",
            fontsize=8,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
        )
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2e7d32", markersize=7, label="strict goal reached"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#c62828", markersize=7, label="strict fail"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(
        "LLM steps vs gold steps: где модель останавливается раньше и где генерирует лишнее",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def fig_error_composition(df: pd.DataFrame) -> plt.Figure:
    models = _present_models(df)
    fig, axes = plt.subplots(1, 2, figsize=(17, 5.4))
    settings = [
        ("FailedErrorCategory", "strict_ok", "no_error", "no error", "Ошибка strict-прогона (первая)"),
        (
            "ForcedErrorCategory",
            "forced_ok",
            "no_critical_error",
            "no critical error",
            "Критическая ошибка forced-прогона",
        ),
    ]
    colors = {
        "no_error": "#d9d9d9",
        "no_critical_error": "#d9d9d9",
        "incomplete_plan": "#636363",
        "mode_variant_mismatch": "#1f77b4",
        "mode_argument_mismatch": "#aec7e8",
        "static_requirement_missing": "#17becf",
        "ordering_violation": "#ff7f0e",
        "invalid_transition": "#d62728",
        "empty_plan": "#9467bd",
        "unknown_action": "#8c564b",
        "arg_count_mismatch": "#e377c2",
    }
    for ax, (category_col, ok_col, ok_label, ok_text, title) in zip(axes, settings):
        categories = [ok_label] + ERROR_CATEGORIES + ["incomplete_plan"]
        rows = []
        for model in models:
            group = df[df["model"] == model]
            values = np.where(
                group[ok_col].values,
                ok_label,
                group[category_col].fillna("incomplete_plan").astype(str).values,
            )
            counts = pd.Series(values).value_counts(normalize=True)
            for category in categories:
                rows.append({"model": model, "category": category, "share": counts.get(category, 0.0)})
        shares = pd.DataFrame(rows)
        pivot = shares.pivot(index="model", columns="category", values="share").reindex(index=models).fillna(0)
        # Оставляем только встречающиеся категории, сохраняя порядок.
        ordered = [category for category in categories if category in pivot.columns and pivot[category].sum() > 0]
        pivot = pivot[ordered]
        bottom = np.zeros(len(models))
        for category in ordered:
            values = pivot[category].values
            label = ERROR_LABELS.get(category, category)
            ax.barh(
                np.arange(len(models)),
                values,
                left=bottom,
                color=colors.get(category, "#999999"),
                label=label,
            )
            bottom += values
        ax.set_yticks(np.arange(len(models)))
        ax.set_yticklabels([MODEL_SHORT.get(model, model) for model in models])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("доля задач")
        # ax.set_title(title)
        handles = [Patch(facecolor=colors.get(cat, "#999999"), label=ERROR_LABELS.get(cat, cat)) for cat in ordered]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8, frameon=False)
    # fig.suptitle(
    #     "Из чего состоят ошибки: strict останавливается на mode/clone, forced добирается до ordering/invalid_transition",
    #     fontsize=13,
    #     fontweight="bold",
    # )
    fig.tight_layout()
    return fig


def fig_error_counts_heatmap(df: pd.DataFrame) -> plt.Figure:
    models = _present_models(df)
    columns = [f"forced_count_{category}" for category in ERROR_CATEGORIES]
    counts = df.groupby("model")[columns].mean().reindex(models)
    counts.index = [MODEL_SHORT.get(model, model) for model in models]
    counts.columns = [ERROR_LABELS[category] for category in ERROR_CATEGORIES]

    total = df.groupby("model")["forced_error_total"].mean().reindex(models)
    fig, axes = plt.subplots(1, 2, figsize=(17, 4.6), gridspec_kw={"width_ratios": [3.2, 1]})
    _heatmap(
        axes[0],
        counts,
        title="Среднее число явных ошибок на задачу (forced-прогон)",
        cmap="Reds",
        vmin=0,
        vmax=max(counts.values.max(), 0.01),
        fmt=".2f",
        annot_size=8,
        cbar_label="ошибок на задачу",
    )
    plt.setp(axes[0].get_xticklabels(), rotation=28, ha="right")

    ax = axes[1]
    colors = [MODEL_COLORS.get(model, "#777777") for model in models]
    ax.barh(np.arange(len(models)), total.values, color=colors)
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels([MODEL_SHORT.get(model, model) for model in models])
    ax.invert_yaxis()
    ax.set_xlabel("суммарно ошибок на задачу")
    ax.set_title("Все категории вместе")
    for idx, value in enumerate(total.values):
        ax.text(value + total.max() * 0.02, idx, f"{value:.2f}", va="center", fontsize=8)
    ax.set_xlim(0, max(total.max() * 1.3, 0.1))
    fig.tight_layout()
    return fig


def fig_error_timing(df: pd.DataFrame) -> plt.Figure:
    models = _present_models(df)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
    settings = [
        ("failed_progress", "FailedAtStep", "Где падает strict-прогон"),
        ("forced_failed_progress", "ForcedFailedAtStep", "Где падает forced-прогон"),
    ]
    for ax, (progress_col, step_col, title) in zip(axes, settings):
        subset = df[df[step_col].notna() & df[progress_col].notna()]
        for model in models:
            values = subset.loc[subset["model"] == model, progress_col].sort_values()
            if len(values) < 2:
                continue
            y = np.arange(1, len(values) + 1) / len(values)
            median = values.median()
            ax.step(
                values,
                y,
                where="post",
                color=MODEL_COLORS.get(model, None),
                lw=2,
                label=f"{MODEL_SHORT.get(model, model)} (медиана {median:.0%}, n={len(values)})",
            )
        ax.set_title(title)
        ax.set_xlabel("прогресс плана к цели (FailedAtStep / gold_steps)")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.axvline(0.5, color="gray", ls=":", lw=1)
    axes[0].set_ylabel("доля провалов ≤ x")
    axes[0].legend(loc="lower right", fontsize=8, frameon=True)
    fig.suptitle(
        "Когда именно ломается план: в начале (не понял схему) или в конце (не удержал порядок)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def fig_pass_rate_curves(df: pd.DataFrame) -> plt.Figure:
    metrics = ["Executability", "ForcedOptimality"]
    models = _present_models(df)
    thresholds = np.linspace(0, 1, 101)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), sharey=True)
    for ax, metric in zip(axes, metrics):
        for model in models:
            values = df.loc[df["model"] == model, metric].dropna().values
            rates = [(values >= threshold).mean() for threshold in thresholds]
            ax.plot(
                thresholds,
                rates,
                color=MODEL_COLORS.get(model, None),
                lw=2,
                label=f"{MODEL_SHORT.get(model, model)} (n={len(values)})",
            )
        ax.set_title(METRIC_LABELS[metric])
        ax.set_xlabel("порог качества t")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower left", frameon=True, fontsize=8)
        if ax is axes[0]:
            ax.set_ylabel("доля задач с метрикой ≥ t")
    fig.suptitle(
        "Кривые «доля задач выше порога»: n — знаменатель метрики (для Optimality только Completeness=1)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def fig_cost_quality(summary: pd.DataFrame) -> plt.Figure:
    models = [model for model in MODEL_ORDER if model in summary.index]
    panels = [
        ("Executability", "Executability (strict)", (0, 1.05)),
        ("Completeness", "Completeness (strict)", (0, 1.05)),
        ("Optimality", "Optimality | Completeness=1", (0.90, 1.005)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.3))
    for ax, (metric, title, ylim) in zip(axes, panels):
        x = summary.loc[models, "api_cost_usd"]
        y = summary.loc[models, metric]
        sizes = summary.loc[models, "output_tokens"]
        size_scaled = 60 + 500 * (sizes - sizes.min()) / max(sizes.max() - sizes.min(), 1e-9)
        ax.scatter(
            x,
            y,
            s=size_scaled,
            c=[MODEL_COLORS.get(model, "#777777") for model in models],
            alpha=0.85,
            edgecolor="black",
            linewidth=0.6,
        )
        ax.set_xlim(0, x.max() * 1.18)
        ax.set_xlabel("средняя стоимость задачи, $")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.set_ylim(*ylim)
        ax.grid(alpha=0.3)
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=MODEL_COLORS.get(model, "#777777"),
            markeredgecolor="black",
            markersize=9,
            label=MODEL_SHORT.get(model, model),
        )
        for model in models
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    # fig.suptitle(
    #     "Цена качества: стоимость покупает покрытие (Exec/Compl), а не оптимальность завершённых планов",
    #     fontsize=13,
    #     fontweight="bold",
    # )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def fig_resources(summary: pd.DataFrame) -> plt.Figure:
    models = [model for model in MODEL_ORDER if model in summary.index]
    metrics = [
        ("api_cost_usd", "Стоимость задачи, $", "{:.4f}"),
        ("latency_sec", "Латентность, с", "{:.1f}"),
        ("total_tokens", "Токенов на задачу", "{:.0f}"),
        ("output_tokens", "Output-токенов на задачу", "{:.0f}"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 8))
    for ax, (metric, title, fmt) in zip(axes.ravel(), metrics):
        values = summary.loc[models, metric]
        colors = [MODEL_COLORS.get(model, "#777777") for model in models]
        ax.bar(np.arange(len(models)), values, color=colors, width=0.72)
        ax.set_title(title)
        ax.set_xticks(np.arange(len(models)))
        _set_model_xticks(ax, models)
        ax.grid(axis="x", visible=False)
        for idx, value in enumerate(values):
            ax.text(idx, value, fmt.format(value), ha="center", va="bottom", fontsize=8)
    fig.suptitle(
        "Ресурсы: gpt-6.1-sol платит за качество, luna и nemotron дешёвые, но слабые",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def fig_family_heatmap(df: pd.DataFrame) -> plt.Figure:
    models = _present_models(df)
    mean = df.groupby(["model", "family"])[["Executability", "ForcedOptimality"]].mean()
    counts = df.groupby(["model", "family"])["ForcedOptimality"].count()
    families = [family for family in FAMILY_ORDER if family in mean.index.get_level_values("family")]
    fig, axes = plt.subplots(1, 2, figsize=(18, 5))
    for ax, metric in zip(axes, ["Executability", "ForcedOptimality"]):
        pivot = mean[metric].unstack("family").reindex(index=models, columns=families)
        title = METRIC_LABELS[metric] + " по семействам топологий"
        if metric == "ForcedOptimality":
            n_pivot = counts.unstack("family").reindex(index=models, columns=families)
            pivot = pivot.where(n_pivot >= 10)
            title += "\n(серые ячейки — меньше 10 завершённых задач)"
        pivot.columns = [FAMILY_LABELS.get(family, family) for family in families]
        pivot.index = [MODEL_SHORT.get(model, model) for model in models]
        _heatmap(
            ax,
            pivot,
            title=title,
            fmt=".2f",
            annot_size=8,
            vmin=0.8 if metric == "ForcedOptimality" else 0,
            vmax=1,
        )
        plt.setp(ax.get_xticklabels(), rotation=28, ha="right")
        plt.setp(ax.get_yticklabels(), rotation=0)
    fig.suptitle(
        "Сильные и слабые семейства топологий: покрытие падает на graph_d5, а Optimality — условная",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def fig_topology_heatmap(df: pd.DataFrame) -> plt.Figure:
    models = _present_models(df)
    topologies = _topology_order(df, "ForcedCompleteness")
    families = [topology_family(topology) for topology in topologies]

    fig, axes = plt.subplots(1, 2, figsize=(14, 14), sharey=True)
    for ax, metric in zip(axes, ["Executability", "ForcedCompleteness"]):
        pivot = (
            df.groupby(["topology_id", "model"])[metric]
            .mean()
            .unstack("model")
            .reindex(index=topologies, columns=models)
        )
        pivot.index = topologies
        pivot.columns = [MODEL_SHORT.get(model, model) for model in models]
        _heatmap(
            ax,
            pivot,
            title=METRIC_LABELS[metric] + " по 35 топологиям",
            fmt=".2f",
            annot_size=6.5,
            linewidths=0.3,
        )
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
        _family_separators(ax, families, axis_vertical=True)
    # При sharey вторая heatmap стирает подписи; ставим их после обеих панелей.
    axes[0].set_yticks(np.arange(len(topologies)))
    axes[0].set_yticklabels(topologies, rotation=0, fontsize=7.5)
    fig.suptitle(
        "Детальная карта топологий (строки сгруппированы по семействам, внутри — от лёгких к сложным)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    return fig


def fig_topology_wins(df: pd.DataFrame) -> plt.Figure:
    models = _present_models(df)
    metrics = [
        ("Executability", "strict Executability"),
        ("ForcedExecutability", "forced Executability"),
        ("ForcedCompleteness", "forced Completeness"),
    ]
    rows = []
    for metric, label in metrics:
        pivot = df.groupby(["topology_id", "model"])[metric].mean().unstack("model")
        best = pivot.max(axis=1)
        for model in models:
            wins = int(np.isclose(pivot[model], best, atol=1e-9).sum())
            rows.append({"model": model, "metric": label, "wins": wins})
    wins = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(12, 4.8))
    sns.barplot(
        data=wins,
        x="model",
        y="wins",
        hue="metric",
        order=models,
        palette=["#4c72b0", "#55a868", "#c44e52"],
        ax=ax,
    )
    ax.set_title("Сколько из 35 топологий модель выигрывает у остальных (включая ничьи)")
    ax.set_xlabel("")
    ax.set_ylabel("число топологий")
    _set_model_xticks(ax, models)
    ax.legend(title="", loc="upper right")
    _annotate_bars(ax, fmt="{:.0f}", fontsize=8)
    fig.tight_layout()
    return fig


def fig_recovery_quadrant(df: pd.DataFrame) -> plt.Figure:
    models = _present_models(df)
    ncols = 3
    nrows = int(np.ceil(len(models) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(17, 10), squeeze=False, sharex=True, sharey=True)
    for ax in axes.ravel()[len(models) :]:
        ax.set_visible(False)

    family_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=FAMILY_COLORS[family], markersize=8, label=FAMILY_LABELS[family])
        for family in FAMILY_ORDER
    ]
    for ax, model in zip(axes.ravel(), models):
        group = df[df["model"] == model]
        means = group.groupby("topology_id")[["Completeness", "ForcedCompleteness"]].mean()
        families = [topology_family(topology) for topology in means.index]
        colors = [FAMILY_COLORS.get(family, "#777777") for family in families]
        ax.scatter(means["Completeness"], means["ForcedCompleteness"], c=colors, s=45, alpha=0.85, edgecolor="black", linewidth=0.4)
        ax.plot([0, 1], [0, 1], color="gray", ls="--", lw=1)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(MODEL_SHORT.get(model, model))
        ax.set_xlabel("strict Completeness (топология)")
        ax.set_ylabel("forced Completeness (топология)")
        ax.grid(alpha=0.3)
        gap = means["ForcedCompleteness"] - means["Completeness"]
        for topology in gap[gap > 0.15].nlargest(1).index:
            ax.annotate(
                topology,
                (means.loc[topology, "Completeness"], means.loc[topology, "ForcedCompleteness"]),
                xytext=(7, -11),
                textcoords="offset points",
                fontsize=6.5,
                color="#222222",
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
            )
    fig.legend(handles=family_handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "Карта восстановления: x — strict Completeness, y — forced Completeness; выше диагонали — forced спасает провал",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


# ---------------------------------------------------------------------------
# 2. Варианты: shortcut vs detour
# ---------------------------------------------------------------------------


def _summary_by(df: pd.DataFrame, by: Sequence[str], metrics: Iterable[str]) -> pd.DataFrame:
    return df.groupby(list(by))[list(metrics)].mean()


def fig_variant_bars(df: pd.DataFrame) -> plt.Figure:
    models = _present_models(df)
    metrics = ["Executability", "ForcedOptimality"]
    summary = _summary_by(df, ["model", "variant"], metrics).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.9), sharey=True)
    for ax, metric in zip(axes, metrics):
        sns.barplot(
            data=summary,
            x="model",
            y=metric,
            hue="variant",
            order=models,
            hue_order=VARIANT_ORDER,
            palette=["#4c72b0", "#dd8452"],
            ax=ax,
        )
        ax.set_title(METRIC_LABELS[metric])
        ax.set_xlabel("")
        ax.set_ylim(0, 1.05)
        _set_model_xticks(ax, models)
        _annotate_bars(ax, fmt="{:.2f}", fontsize=7)
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        [VARIANT_LABELS[v].replace("\n", " ") for v in VARIANT_ORDER],
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.03),
    )
    fig.suptitle(
        "Shortcut vs detour: detour почти не меняет forced Optimality (при завершённых задачах), но бьёт по strict Executability",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def fig_variant_slope(df: pd.DataFrame) -> plt.Figure:
    models = _present_models(df)
    metrics = [
        "Executability",
        "Completeness",
        "Optimality",
        "ForcedExecutability",
        "ForcedCompleteness",
        "ForcedOptimality",
    ]
    summary = _summary_by(df, ["model", "variant"], metrics).reset_index()
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True)
    x = np.arange(len(VARIANT_ORDER))
    for ax, metric in zip(axes.ravel(), metrics):
        for model in models:
            subset = summary[summary["model"] == model].set_index("variant").reindex(VARIANT_ORDER)
            ax.plot(
                x,
                subset[metric].values,
                marker="o",
                lw=2,
                color=MODEL_COLORS.get(model, None),
                label=MODEL_SHORT.get(model, model),
            )
            delta = subset[metric].iloc[-1] - subset[metric].iloc[0]
            if abs(delta) < 0.02 or metric in ("Optimality", "ForcedOptimality"):
                continue
            dy = (models.index(model) - (len(models) - 1) / 2) * 4.5
            ax.annotate(
                f"{delta:+.2f}",
                (x[-1], subset[metric].iloc[-1]),
                xytext=(5, dy),
                textcoords="offset points",
                fontsize=7,
                va="center",
                color=MODEL_COLORS.get(model, "#777777"),
            )
        ax.set_title(METRIC_LABELS[metric])
        ax.set_xticks(x)
        ax.set_xticklabels([VARIANT_LABELS[variant] for variant in VARIANT_ORDER])
        ax.set_xlim(-0.25, 1.45)
        ax.set_ylim((0.90, 1.005) if metric in ("Optimality", "ForcedOptimality") else (0, 1.02))
        ax.grid(alpha=0.3)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.03))
    # fig.suptitle(
    #     "Что меняется при переходе shortcut → detour (подписи справа — дельта для Executability/Completeness)",
    #     fontsize=12.5,
    #     fontweight="bold",
    # )
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    return fig


def fig_variant_family_delta(df: pd.DataFrame) -> plt.Figure:
    models = _present_models(df)
    families = [family for family in FAMILY_ORDER if family in df["family"].unique()]
    fig, axes = plt.subplots(1, 2, figsize=(18, 5.2))
    for ax, metric in zip(axes, ["Executability", "ForcedCompleteness"]):
        pivot = (
            df.groupby(["model", "family", "variant"])[metric]
            .mean()
            .unstack("variant")
            .reindex(columns=VARIANT_ORDER)
        )
        delta = (pivot[VARIANT_ORDER[1]] - pivot[VARIANT_ORDER[0]]).unstack("family")
        delta = delta.reindex(index=models, columns=families)
        vmax = np.nanmax(np.abs(delta.values))
        vmax = max(vmax, 0.01)
        delta.index = [MODEL_SHORT.get(model, model) for model in models]
        delta.columns = [FAMILY_LABELS.get(family, family) for family in families]
        _heatmap(
            ax,
            delta,
            title=f"{METRIC_LABELS[metric]}: detour − shortcut",
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            center=0,
            fmt="+.2f",
            annot_size=8,
            cbar_label="дельта",
        )
        plt.setp(ax.get_xticklabels(), rotation=28, ha="right")
        plt.setp(ax.get_yticklabels(), rotation=0)
    fig.suptitle(
        "Где detour помогает или вредит (forced Completeness): синее — detour хуже, красное — лучше",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Конфигурации: вклад added actions / types / predicates
# ---------------------------------------------------------------------------


def fig_config_curves(df: pd.DataFrame) -> plt.Figure:
    models = _present_models(df)
    configs = [
        ("add_actions", "добавлено actions", [0, 5, 15]),
        ("add_types", "добавлено types", [0, 3, 7]),
        ("add_predicates", "добавлено predicates", [0, 4, 8]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(17, 8.5), sharey="row")
    for row, metric in enumerate(["Executability", "ForcedOptimality"]):
        for col, (level_col, level_label, levels) in enumerate(configs):
            ax = axes[row, col]
            for model in models:
                group = df[df["model"] == model]
                means = group.groupby(level_col)[metric].mean().reindex(levels)
                ax.plot(
                    levels,
                    means.values,
                    marker="o",
                    lw=2,
                    color=MODEL_COLORS.get(model, None),
                    label=MODEL_SHORT.get(model, model) if row == 0 and col == 0 else None,
                )
            ax.set_title(f"{METRIC_LABELS[metric]}\nvs {level_label}")
            ax.set_xlabel(level_label)
            ax.set_xticks(levels)
            ax.set_ylim((0.90, 1.005) if metric == "ForcedOptimality" else (0, 1.02))
            ax.grid(alpha=0.3)
            if col == 0:
                ax.set_ylabel(
                    "среднее (шкала 0.90–1.00)"
                    if metric == "ForcedOptimality"
                    else "среднее значение"
                )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(
        "Чувствительность к дистракторам: actions роняют Executability, но Optimality (при завершённых задачах) почти не меняется",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def fig_config_heatmap(df: pd.DataFrame) -> plt.Figure:
    models = _present_models(df)
    configs = _ordered_configs(df)
    fig, axes = plt.subplots(2, 1, figsize=(22, 7.5), sharex=True)
    for ax, metric in zip(axes, ["Executability", "Completeness"]):
        pivot = (
            df.groupby(["config", "model"])[metric]
            .mean()
            .unstack("model")
            .reindex(index=configs, columns=models)
        )
        pivot = pivot.T
        pivot.index = [MODEL_SHORT.get(model, model) for model in models]
        _heatmap(
            ax,
            pivot,
            title=METRIC_LABELS[metric],
            fmt=".2f",
            annot_size=6.5,
            cbar_label="",
        )
        plt.setp(ax.get_xticklabels(), rotation=90, fontsize=7)
        plt.setp(ax.get_yticklabels(), rotation=0)
        for boundary in (9, 18):
            ax.axvline(boundary, color="black", lw=1.5)
    # fig.suptitle(
    #     "Матрица 27 конфигураций: actions бьют по Executability и Completeness (Optimality почти не меняется)",
    #     fontsize=13,
    #     fontweight="bold",
    # )
    fig.tight_layout()
    return fig


def fig_config_sensitivity(df: pd.DataFrame, forced: bool = False) -> plt.Figure:
    models = _present_models(df)
    metrics_names = ["Executability", "Completeness"]
    if forced:
        metrics_names = ["ForcedExecutability", "ForcedCompleteness"]

    knobs = [
        ("add_actions", 0, 15, "actions"),
        ("add_types", 0, 7, "types"),
        ("add_predicates", 0, 8, "predicates"),
    ]
    rows = []
    for metric in metrics_names:
        for model in models:
            group = df[df["model"] == model]
            for level_col, low, high, label in knobs:
                mean_low = group.loc[group[level_col] == low, metric].mean()
                mean_high = group.loc[group[level_col] == high, metric].mean()
                rows.append(
                    {
                        "model": model,
                        "metric": metric,
                        "knob": label,
                        "drop": max(0.0, mean_low - mean_high),
                    }
                )
    data = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
    for ax, metric in zip(axes, metrics_names):
        subset = data[data["metric"] == metric]
        sns.barplot(
            data=subset,
            x="model",
            y="drop",
            hue="knob",
            order=models,
            palette=["#c44e52", "#55a868", "#4c72b0"],
            ax=ax,
        )
        ax.set_title(METRIC_LABELS[metric])
        ax.set_xlabel("")
        ax.set_ylabel("деградация: low level − high level")
        _set_model_xticks(ax, models)
        ax.axhline(0, color="black", lw=0.8)
        ax.legend(title="добавлено", loc="upper right")
        _annotate_bars(ax, fmt="{:.2f}", fontsize=7, min_abs=0.02)
    # fig.suptitle(
    #     f"Цена дистракторов: добавленные actions сильнее всего роняют {' и '.join(metrics_names)}",
    #     fontsize=12.5,
    #     fontweight="bold",
    # )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Abstract vs semantic на одинаковых задачах
# ---------------------------------------------------------------------------


def fig_domain_coverage(abstract: pd.DataFrame) -> plt.Figure:
    models = _present_models(abstract)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, variant in zip(axes, VARIANT_ORDER):
        subset = abstract[abstract["variant"] == variant].copy()
        subset["status"] = np.where(subset["call_status"].eq("ok"), "ok", "api_error")
        counts = (
            subset.groupby(["model", "status"]).size().unstack(fill_value=0)
            .reindex(index=models, columns=["ok", "api_error"], fill_value=0)
        )
        bottom = np.zeros(len(models))
        for status, color in (("ok", "#2e7d32"), ("api_error", "#c62828")):
            values = counts[status].values
            ax.bar(np.arange(len(models)), values, bottom=bottom, color=color, label=status, width=0.7)
            bottom += values
        ax.set_xticks(np.arange(len(models)))
        _set_model_xticks(ax, models)
        ax.set_title(VARIANT_LABELS[variant].replace("\n", " "))
        ax.set_ylabel("строк в results_abst.csv")
        for idx, value in enumerate(counts["ok"].values):
            ax.text(idx, bottom[idx] + 0.3, f"ok: {value}", ha="center", va="bottom", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(
        "Покрытие abstract-смоука: 3 модели, 1 конфигурация, часть вызовов упала с api_error",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def fig_domain_bars(matched: pd.DataFrame) -> plt.Figure:
    common = matched[matched["common_task"]].copy()
    models = [model for model in MODEL_ORDER if model in common["model"].unique()]
    metrics = PAIRED_METRICS
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharey=True)
    n_common = common[["variant", "topology_id", "config"]].drop_duplicates().shape[0]
    for ax, metric in zip(axes.ravel(), metrics):
        rows = []
        for model in models:
            group = common[common["model"] == model]
            rows.append(
                {
                    "model": model,
                    "domain": "abstract",
                    "value": group[f"{metric}_abstract"].mean(),
                }
            )
            rows.append(
                {
                    "model": model,
                    "domain": "semantic",
                    "value": group[f"{metric}_semantic"].mean(),
                }
            )
        data = pd.DataFrame(rows)
        sns.barplot(
            data=data,
            x="model",
            y="value",
            hue="domain",
            order=models,
            hue_order=["abstract", "semantic"],
            palette={"abstract": "#8da0cb", "semantic": "#e78ac3"},
            ax=ax,
        )
        ax.set_title(METRIC_LABELS[metric])
        ax.set_xlabel("")
        ax.set_ylim(0, 1.05)
        if metric in ("Optimality", "ForcedOptimality"):
            labels = []
            for model in models:
                group = common[common["model"] == model]
                n_abs = int(group[f"{metric}_abstract"].notna().sum())
                n_sem = int(group[f"{metric}_semantic"].notna().sum())
                labels.append(f"{MODEL_SHORT.get(model, model)}\nn={n_abs}/{n_sem}")
            ax.set_xticks(np.arange(len(models)))
            ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
            ax.set_title(METRIC_LABELS[metric] + "  (n: abstract/semantic)")
        else:
            _set_model_xticks(ax, models)
        _annotate_bars(ax, fmt="{:.2f}", fontsize=7)
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        if ax in axes[:, 0]:
            ax.set_ylabel("среднее значение")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    # fig.suptitle(
    #     f"Abstract vs semantic на общих задачах (n={n_common}); для Optimality n — только завершённые задачи",
    #     fontsize=12.5,
    #     fontweight="bold",
    # )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def fig_domain_scatter(matched: pd.DataFrame) -> plt.Figure:
    models = [model for model in MODEL_ORDER if model in matched["model"].unique()]
    metrics = ["Executability", "Completeness"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, metric in zip(axes, metrics):
        for model in models:
            group = matched[matched["model"] == model]
            ax.scatter(
                group[f"{metric}_abstract"],
                group[f"{metric}_semantic"],
                s=48,
                alpha=0.7,
                color=MODEL_COLORS.get(model, None),
                edgecolor="black",
                linewidth=0.3,
                label=MODEL_SHORT.get(model, model),
            )
        ax.plot([0, 1], [0, 1], color="black", ls="--", lw=1)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel(f"{METRIC_LABELS[metric]}: abstract")
        ax.set_ylabel(f"{METRIC_LABELS[metric]}: semantic")
        ax.set_title(f"Пары по задачам: {metric}")
        ax.grid(alpha=0.3)
        higher = (matched[f"diff_{metric}"] > 1e-9).sum()
        lower = (matched[f"diff_{metric}"] < -1e-9).sum()
        equal = len(matched) - higher - lower
        ax.text(
            0.03,
            0.90,
            f"semantic выше: {higher}\nabstract выше: {lower}\nравно: {equal}",
            transform=ax.transAxes,
            va="top",
            fontsize=8.5,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
        )
    axes[0].legend(loc="lower right", frameon=True)
    fig.suptitle(
        "Abstract vs semantic на одинаковых задачах: точки выше диагонали — semantic сложнее (Executability и Completeness)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def fig_domain_delta(matched: pd.DataFrame) -> plt.Figure:
    models = [model for model in MODEL_ORDER if model in matched["model"].unique()]
    metrics = ["Executability", "Completeness", "ForcedOptimality"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=False)
    for ax, metric in zip(axes, metrics):
        column = f"diff_{metric}"
        sns.violinplot(
            data=matched,
            x="model",
            y=column,
            order=models,
            hue="model",
            hue_order=models,
            palette=MODEL_COLORS,
            cut=0,
            inner="quartile",
            density_norm="width",
            legend=False,
            ax=ax,
        )
        means = matched.groupby("model")[column].mean().reindex(models)
        counts = matched.groupby("model")[column].count().reindex(models)
        ax.scatter(np.arange(len(models)), means.values, color="black", s=30, zorder=5)
        for idx, value in enumerate(means.values):
            ax.annotate(
                f"{value:+.2f}\n(n={int(counts.iloc[idx])})",
                (idx, value),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=7.5,
            )
        ax.axhline(0, color="black", lw=1)
        ax.set_title(f"semantic − abstract: {metric}")
        ax.set_xlabel("")
        ax.set_xticks(np.arange(len(models)))
        _set_model_xticks(ax, models)
        ax.grid(axis="x", visible=False)
    fig.suptitle(
        "Направление и величина доменного сдвига на уровне отдельных задач (среднее — чёрная точка)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def fig_domain_topology(matched: pd.DataFrame) -> plt.Figure:
    models = [model for model in MODEL_ORDER if model in matched["model"].unique()]
    # Сортируем строки по семейству и среднему доменному сдвигу.
    order_metric = "diff_Completeness"
    order = (
        matched.groupby("topology_id")[order_metric]
        .mean()
        .sort_values()
        .index.tolist()
    )
    families = [topology_family(topology) for topology in order]
    counts = matched.groupby("topology_id").size().reindex(order)
    labels = [f"{topology} (n={counts[topology]})" for topology in order]

    fig, axes = plt.subplots(1, 2, figsize=(17, 13), sharey=True)
    for ax, metric in zip(axes, ["Executability", "Completeness"]):
        pivot = (
            matched.groupby(["topology_id", "model"])[f"diff_{metric}"]
            .mean()
            .unstack("model")
            .reindex(index=order, columns=models)
        )
        pivot.index = labels
        pivot.columns = [MODEL_SHORT.get(model, model) for model in models]
        vmax = np.nanmax(np.abs(pivot.values))
        vmax = max(vmax, 0.01)
        _heatmap(
            ax,
            pivot,
            title=f"semantic − abstract: {METRIC_LABELS[metric]}",
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            center=0,
            fmt="+.2f",
            annot_size=6.5,
            linewidths=0.3,
            cbar_label="дельта",
        )
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
        _family_separators(ax, families, axis_vertical=True)
    axes[0].set_yticks(np.arange(len(labels)))
    axes[0].set_yticklabels(labels, rotation=0, fontsize=7)
    fig.suptitle(
        "Доменный сдвиг по топологиям: где semantic теряет Executability/Completeness относительно abstract",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    return fig
