"""Helpers extracted from ``models_evalute.ipynb``.

The notebook keeps its configuration variables and calls these modules:

* :mod:`step_evalutor.utils.tasks` — dataset discovery and task loading;
* :mod:`step_evalutor.utils.llm_client` — OpenRouter request/usage helpers;
* :mod:`step_evalutor.utils.rate_limit` — async calls-per-minute limiter;
* :mod:`step_evalutor.utils.runner` — the evaluation loop and result schema;
* :mod:`step_evalutor.utils.reports` — failure/gold-plan reports;
* :mod:`step_evalutor.utils.pricing` — full-run cost estimation.
"""

from step_evalutor.utils.llm_client import (
    get_llm_response,
    get_llm_response_async,
    usage_to_dict,
)
from step_evalutor.utils.pricing import (
    dataset_totals,
    estimate_full_run,
    fetch_openrouter_pricing,
)
from step_evalutor.utils.rate_limit import AsyncRateLimiter
from step_evalutor.utils.reports import failure_report, validate_gold_plans
from step_evalutor.utils.runner import (
    FORCED_RESULT_COLUMNS,
    METRIC_ROW_COLUMNS,
    RESULT_COLUMNS,
    run_evaluation,
    run_evaluation_async,
)
from step_evalutor.utils.tasks import (
    build_gold_check_cases,
    discover_variant_tasks,
    discover_variant_topologies,
    load_manifest,
    load_task,
    read_optional_json,
    selected_tasks,
    task_dir,
)

__all__ = [
    "get_llm_response",
    "get_llm_response_async",
    "usage_to_dict",
    "AsyncRateLimiter",
    "dataset_totals",
    "estimate_full_run",
    "fetch_openrouter_pricing",
    "failure_report",
    "validate_gold_plans",
    "FORCED_RESULT_COLUMNS",
    "METRIC_ROW_COLUMNS",
    "RESULT_COLUMNS",
    "run_evaluation",
    "run_evaluation_async",
    "build_gold_check_cases",
    "discover_variant_tasks",
    "discover_variant_topologies",
    "load_manifest",
    "load_task",
    "read_optional_json",
    "selected_tasks",
    "task_dir",
]
