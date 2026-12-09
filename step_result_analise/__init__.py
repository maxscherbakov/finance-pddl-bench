"""Утилиты для анализа результатов бенчмарка LLM-планировщиков.

Пакет используется ноутбуком ``result_analise.ipynb`` (лежит в корне проекта).
"""

from .data import (  # noqa: F401
    ABST_CSV,
    RESULTS_CSV,
    ERROR_CATEGORIES,
    FAMILY_ORDER,
    FORCED_METRICS,
    METRIC_LABELS,
    MODEL_COLORS,
    MODEL_ORDER,
    MODEL_SHORT,
    STRICT_METRICS,
    VARIANT_LABELS,
    VARIANT_ORDER,
    add_derived_columns,
    load_results,
    matched_domain_pairs,
    metric_counts,
    summary_table,
    topology_family,
)
from .plots import (  # noqa: F401
    apply_theme,
    save_figure,
)
