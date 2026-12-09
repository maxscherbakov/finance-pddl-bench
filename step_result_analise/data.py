"""Загрузка и подготовка данных финального прогона.

Все производные колонки (домен, семейство топологии, уровни сложности
конфигурации, класс длины плана, счётчики forced-ошибок) считаются здесь,
чтобы ноутбук работал только с готовым DataFrame.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_RESULTS_DIRS = (
    PROJECT_ROOT / "output" / "final_progon",
    PROJECT_ROOT / "results" / "v0.1.0",
)


def _results_path(name: str) -> Path:
    """Return fresh run output when present, otherwise the published v0.1.0 copy."""
    for directory in _RESULTS_DIRS:
        candidate = directory / name
        if candidate.exists():
            return candidate
    return _RESULTS_DIRS[0] / name


RESULTS_CSV = _results_path("results.csv")
ABST_CSV = _results_path("results_abst.csv")

# ---------------------------------------------------------------------------
# Справочники
# ---------------------------------------------------------------------------

# Порядок моделей: от самой сильной к самой слабой по среднему forced quality.
MODEL_ORDER: list[str] = [
    "openai/gpt-6.1-sol",
    "meta/muse-ember",
    "deepseek/deepseek-v4.1-flash-1017",
    "openai/gpt-6-luna",
    "nvidia/nemotron-3.5-lightning",
]

MODEL_SHORT: dict[str, str] = {
    "openai/gpt-6.1-sol": "GPT-6.1 Sol",
    "meta/muse-ember": "Muse Ember",
    "deepseek/deepseek-v4.1-flash-1017": "DeepSeek v4.1 Flash",
    "openai/gpt-6-luna": "GPT-6 Luna",
    "nvidia/nemotron-3.5-lightning": "Nemotron 3.5 Lightning",
}

MODEL_COLORS: dict[str, str] = {
    "openai/gpt-6.1-sol": "#2e7d32",
    "meta/muse-ember": "#1565c0",
    "deepseek/deepseek-v4.1-flash-1017": "#6a1b9a",
    "openai/gpt-6-luna": "#ef6c00",
    "nvidia/nemotron-3.5-lightning": "#c62828",
}

STRICT_METRICS: list[str] = ["Executability", "Completeness", "Optimality"]
FORCED_METRICS: list[str] = [
    "ForcedExecutability",
    "ForcedCompleteness",
    "ForcedOptimality",
]
PAIRED_METRICS: list[str] = [
    "Executability",
    "Completeness",
    "Optimality",
    "ForcedExecutability",
    "ForcedCompleteness",
    "ForcedOptimality",
]

METRIC_LABELS: dict[str, str] = {
    "Executability": "Executability (strict)",
    "Completeness": "Completeness (strict)",
    "Optimality": "Optimality | Completeness=1 (strict)",
    "ForcedExecutability": "Executability (forced)",
    "ForcedCompleteness": "Completeness (forced)",
    "ForcedOptimality": "Optimality | ForcedCompleteness=1 (forced)",
    "GoalReached": "Goal reached (strict)",
    "ForcedGoalReached": "Goal reached (forced)",
    "ForcedSteps": "Repair steps (forced)",
    "LengthRatio": "Plan length ratio (LLM / gold)",
    "api_cost_usd": "Cost per task, $",
    "latency_sec": "Latency per task, s",
    "total_tokens": "Total tokens per task",
    "output_tokens": "Output tokens per task",
}

VARIANT_ORDER: list[str] = ["suboptimal", "suboptimal_config_3_2_3_4"]
VARIANT_LABELS: dict[str, str] = {
    "suboptimal": "shortcut\n(suboptimal)",
    "suboptimal_config_3_2_3_4": "detour\n(config 3/2/3/4)",
}
VARIANT_SHORT: dict[str, str] = {
    "suboptimal": "shortcut",
    "suboptimal_config_3_2_3_4": "detour",
}

FAMILY_ORDER: list[str] = [
    "chain",
    "linear_20",
    "linear_60",
    "bottleneck",
    "mesh",
    "graph_d3",
    "graph_d5",
    "cycles",
    "producer_consumer",
]

FAMILY_LABELS: dict[str, str] = {
    "chain": "chain",
    "linear_20": "linear 20",
    "linear_60": "linear 60",
    "bottleneck": "bottleneck",
    "mesh": "mesh",
    "graph_d3": "graph d3",
    "graph_d5": "graph d5",
    "cycles": "cycles",
    "producer_consumer": "producer-consumer",
}

ERROR_CATEGORIES: list[str] = [
    "mode_variant_mismatch",
    "mode_argument_mismatch",
    "static_requirement_missing",
    "ordering_violation",
    "invalid_transition",
    "empty_plan",
    "unknown_action",
    "arg_count_mismatch",
]

ERROR_LABELS: dict[str, str] = {
    "mode_variant_mismatch": "mode_variant_mismatch",
    "mode_argument_mismatch": "mode_argument_mismatch",
    "static_requirement_missing": "static_requirement_missing",
    "ordering_violation": "ordering_violation",
    "invalid_transition": "invalid_transition",
    "empty_plan": "empty_plan",
    "unknown_action": "unknown_action",
    "arg_count_mismatch": "arg_count_mismatch",
    "no_error": "no error",
    "no_critical_error": "no critical error",
}

LENGTH_CLASS_ORDER: list[str] = ["shorter", "equal", "longer"]
LENGTH_CLASS_LABELS: dict[str, str] = {
    "shorter": "shorter than gold",
    "equal": "equal to gold",
    "longer": "longer than gold",
}


# ---------------------------------------------------------------------------
# Производные признаки
# ---------------------------------------------------------------------------

_CONFIG_RE = re.compile(r"a(\d+)_t(\d+)_p(\d+)")


def topology_family(topology_id: str) -> str:
    """Группирует 35 топологий в 9 читаемых семейств."""
    if topology_id.startswith("linear_20"):
        return "linear_20"
    if topology_id.startswith("linear_60"):
        return "linear_60"
    if topology_id.startswith("graph_d3"):
        return "graph_d3"
    if topology_id.startswith("graph_d5"):
        return "graph_d5"
    for family in ("bottleneck", "chain", "cycles", "mesh", "producer_consumer"):
        if topology_id.startswith(family):
            return family
    return "other"


def _parse_error_counts(value: object) -> dict[str, int]:
    if not isinstance(value, str) or not value.strip():
        return {}
    counts: dict[str, int] = {}
    for chunk in value.split(","):
        if "=" not in chunk:
            continue
        key, _, raw = chunk.partition("=")
        try:
            counts[key.strip()] = int(float(raw.strip()))
        except ValueError:
            continue
    return counts


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет домен, семейство, уровни конфигурации и удобные флаги."""
    out = df.copy()

    # Домен берём из пути задачи: .../<variant>/abstract|semantic/<topology>/<config>
    out["domain"] = out["task_path"].str.extract(r"/(semantic|abstract)/")[0]
    out["family"] = out["topology_id"].map(topology_family)

    config = out["config"].astype(str).str.extract(_CONFIG_RE)
    out["add_actions"] = pd.to_numeric(config[0], errors="coerce").fillna(0).astype(int)
    out["add_types"] = pd.to_numeric(config[1], errors="coerce").fillna(0).astype(int)
    out["add_predicates"] = pd.to_numeric(config[2], errors="coerce").fillna(0).astype(int)
    out["distractors"] = out["add_actions"] + out["add_types"] + out["add_predicates"]

    out["model_short"] = out["model"].map(MODEL_SHORT).fillna(out["model"])
    out["variant_short"] = out["variant"].map(VARIANT_SHORT).fillna(out["variant"])

    for col in ("GoalReached", "ForcedGoalReached"):
        out[col] = out[col].astype(str).str.lower().isin(["true", "1", "1.0"])

    out["strict_ok"] = out["GoalReached"]
    out["forced_ok"] = out["ForcedGoalReached"]

    # Optimality имеет смысл только там, где цель достигнута. При
    # Completeness=0 метрика в CSV равна 0 и не должна тянуть вниз среднюю
    # оптимальность: иначе она превращается в ещё одну метрику покрытия.
    out["OptimalityRaw"] = out["Optimality"]
    out["ForcedOptimalityRaw"] = out["ForcedOptimality"]
    out["Optimality"] = out["Optimality"].where(out["Completeness"] >= 0.999)
    out["ForcedOptimality"] = out["ForcedOptimality"].where(
        out["ForcedCompleteness"] >= 0.999
    )

    out["length_class"] = np.select(
        [
            out["llm_steps"] < out["gold_steps"],
            out["llm_steps"] == out["gold_steps"],
            out["llm_steps"] > out["gold_steps"],
        ],
        ["shorter", "equal", "longer"],
        default="unknown",
    )

    out["failed_progress"] = np.clip(
        out["FailedAtStep"] / out["gold_steps"].replace(0, np.nan), 0, 1.2
    )
    out["forced_failed_progress"] = np.clip(
        out["ForcedFailedAtStep"] / out["gold_steps"].replace(0, np.nan), 0, 1.2
    )

    # Разбор строки ForcedErrorCounts ("mode_variant_mismatch=3,ordering_violation=1").
    parsed = out["ForcedErrorCounts"].map(_parse_error_counts)
    for category in ERROR_CATEGORIES:
        out[f"forced_count_{category}"] = parsed.map(lambda item: item.get(category, 0))
    out["forced_error_total"] = out["ForcedErrorCounts"].map(
        lambda value: sum(_parse_error_counts(value).values())
    )

    return out


def load_results(path: str | Path, *, require_domain: str | None = None) -> pd.DataFrame:
    """Читает CSV результатов и добавляет производные колонки."""
    df = pd.read_csv(path)
    df = add_derived_columns(df)
    if require_domain is not None:
        df = df[df["domain"] == require_domain].copy()
    return df


# ---------------------------------------------------------------------------
# Агрегация и сопоставление доменов
# ---------------------------------------------------------------------------


def summary_table(
    df: pd.DataFrame,
    by: str | Sequence[str],
    metrics: Iterable[str] = PAIRED_METRICS,
) -> pd.DataFrame:
    """Средние значения метрик по группе."""
    metrics = list(metrics)
    table = df.groupby(list(np.atleast_1d(by)), dropna=False)[metrics].mean()
    return table


def metric_counts(
    df: pd.DataFrame,
    by: str | Sequence[str],
    metrics: Iterable[str] = PAIRED_METRICS,
) -> pd.DataFrame:
    """Число задач, на которых определена каждая метрика.

    Для ``Optimality``/``ForcedOptimality`` это знаменатель условной метрики:
    только задачи с ``Completeness == 1`` (или ``ForcedCompleteness == 1``).
    """
    metrics = list(metrics)
    return df.groupby(list(np.atleast_1d(by)), dropna=False)[metrics].count()


DOMAIN_KEY: list[str] = ["model", "variant", "topology_id", "config"]
TASK_KEY: list[str] = ["variant", "topology_id", "config"]


def matched_domain_pairs(
    semantic: pd.DataFrame,
    abstract: pd.DataFrame,
    *,
    metrics: Iterable[str] = PAIRED_METRICS,
) -> pd.DataFrame:
    """Сопоставляет abstract- и semantic-прогоны на одинаковых задачах.

    Abstract — только смоук: там не все модели и не все конфигурации, плюс
    часть вызовов упала с ``api_error``. Поэтому сравнивать домены можно
    только на пересечении ключей ``(model, variant, topology, config)``.

    Возвращает объединённый DataFrame с суффиксами ``_abstract`` / ``_semantic``
    и колонками ``diff_<metric> = semantic - abstract``. Колонка
    ``common_task`` отмечает задачи, для которых abstract-результат есть у
    **всех** моделей (честное сравнение моделей между собой).
    """
    metrics = list(metrics)
    abstract_ok = abstract[abstract["call_status"].eq("ok")].copy()
    semantic = semantic[semantic["domain"].eq("semantic")].copy()

    abstract_ok = abstract_ok.drop_duplicates(DOMAIN_KEY)
    semantic = semantic.drop_duplicates(DOMAIN_KEY)

    keep = DOMAIN_KEY + metrics
    merged = abstract_ok[keep].merge(
        semantic[keep],
        on=DOMAIN_KEY,
        how="inner",
        suffixes=("_abstract", "_semantic"),
        validate="one_to_one",
    )

    # Общие задачи (независимо от модели): abstract есть у всех моделей.
    task_sets = [
        set(map(tuple, group[TASK_KEY].values))
        for _, group in abstract_ok.groupby("model")
    ]
    common_tasks = set.intersection(*task_sets) if task_sets else set()
    merged["common_task"] = merged[TASK_KEY].apply(
        lambda row: tuple(row) in common_tasks, axis=1
    )

    merged["family"] = merged["topology_id"].map(topology_family)
    merged["variant_short"] = merged["variant"].map(VARIANT_SHORT)
    merged["model_short"] = merged["model"].map(MODEL_SHORT).fillna(merged["model"])

    for metric in metrics:
        merged[f"diff_{metric}"] = (
            merged[f"{metric}_semantic"] - merged[f"{metric}_abstract"]
        )

    return merged
