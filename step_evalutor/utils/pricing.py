"""Full-run cost estimation from a sample of model calls."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pandas as pd

__all__ = ["fetch_openrouter_pricing", "dataset_totals", "estimate_full_run"]


def fetch_openrouter_pricing(timeout: int = 30) -> dict[str, dict[str, float]]:
    url = "https://openrouter.ai/api/v1/models"
    try:
        request = urllib.request.Request(
            url, headers={"User-Agent": "PDDL-Benchmark-Project/1.0"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
    except Exception as exc:  # noqa: BLE001
        print(f"Не удалось получить каталог OpenRouter: {exc}")
        return {}

    prices: dict[str, dict[str, float]] = {}
    for item in payload.get("data", []):
        model_id = item.get("id")
        pricing = item.get("pricing") or {}
        if not model_id:
            continue
        try:
            prices[model_id] = {
                "prompt": float(pricing.get("prompt", 0.0)) * 1_000_000,
                "completion": float(pricing.get("completion", 0.0)) * 1_000_000,
                "request": float(pricing.get("request", 0.0) or 0.0),
            }
        except (TypeError, ValueError):
            continue
    print(f"Каталог OpenRouter: {len(prices)} моделей")
    return prices


def dataset_totals(
    variants: list[dict[str, str]], variants_root: Path
) -> tuple[int, int]:
    total_tasks = 0
    total_steps = 0
    for variant in variants:
        manifest = variants_root / variant["id"] / "manifest.csv"
        if not manifest.is_file():
            print(f"Нет manifest.csv: {manifest}")
            continue
        frame = pd.read_csv(manifest)
        total_tasks += len(frame)
        total_steps += int(
            pd.to_numeric(frame.get("steps_semantic"), errors="coerce").fillna(0).sum()
        )
    return total_tasks, total_steps


def estimate_full_run(
    results: pd.DataFrame,
    pricing: dict[str, dict[str, float]],
    *,
    variants: list[dict[str, str]],
    variants_root: Path,
    manual_prices: dict[str, dict[str, float]] | None = None,
) -> pd.DataFrame:
    if results is None or results.empty:
        print("Нет результатов прогона — оценивать нечего.")
        return pd.DataFrame()

    manual_prices = manual_prices or {}
    total_tasks, total_steps = dataset_totals(variants, variants_root)
    print(f"Полный датасет выбранных вариантов: {total_tasks} задач, {total_steps} шагов gold-планов")

    rows = []
    for model_name, group in results.groupby("model", dropna=False):
        calls = len(group)
        input_tokens = pd.to_numeric(group["input_tokens"], errors="coerce").fillna(0).sum()
        output_tokens = pd.to_numeric(group["output_tokens"], errors="coerce").fillna(0).sum()
        sample_steps = pd.to_numeric(group["gold_steps"], errors="coerce").fillna(0).sum()
        mean_input = input_tokens / calls if calls else 0.0
        mean_output = output_tokens / calls if calls else 0.0
        input_per_step = input_tokens / sample_steps if sample_steps else 0.0
        output_per_step = output_tokens / sample_steps if sample_steps else 0.0

        naive_input = mean_input * total_tasks
        naive_output = mean_output * total_tasks
        scaled_input = input_per_step * total_steps
        scaled_output = output_per_step * total_steps

        price = pricing.get(str(model_name)) or manual_prices.get(str(model_name))
        if price:
            request_price = float(price.get("request", 0.0) or 0.0)
            sample_cost = (
                input_tokens / 1_000_000 * price["prompt"]
                + output_tokens / 1_000_000 * price["completion"]
                + request_price * calls
            )
            naive_cost = (
                naive_input / 1_000_000 * price["prompt"]
                + naive_output / 1_000_000 * price["completion"]
                + request_price * total_tasks
            )
            scaled_cost = (
                scaled_input / 1_000_000 * price["prompt"]
                + scaled_output / 1_000_000 * price["completion"]
                + request_price * total_tasks
            )
            price_source = "openrouter"
        else:
            sample_cost = naive_cost = scaled_cost = None
            price_source = "unknown"

        actual_costs = pd.to_numeric(group.get("api_cost_usd"), errors="coerce").dropna()
        actual_sample_cost = float(actual_costs.sum()) if len(actual_costs) else None
        actual_per_call = actual_sample_cost / calls if actual_sample_cost is not None and calls else None
        actual_full_cost = actual_per_call * total_tasks if actual_per_call is not None else None

        rows.append({
            "model": model_name,
            "calls": calls,
            "smoke_input_tokens": int(input_tokens),
            "smoke_output_tokens": int(output_tokens),
            "mean_input_tokens": round(mean_input, 1),
            "mean_output_tokens": round(mean_output, 1),
            "input_tokens_per_step": round(input_per_step, 3),
            "output_tokens_per_step": round(output_per_step, 3),
            "naive_full_input_tokens": int(naive_input),
            "naive_full_output_tokens": int(naive_output),
            "scaled_full_input_tokens": int(scaled_input),
            "scaled_full_output_tokens": int(scaled_output),
            "price_source": price_source,
            "smoke_cost_usd": round(sample_cost, 6) if sample_cost is not None else None,
            "naive_full_cost_usd": round(naive_cost, 2) if naive_cost is not None else None,
            "scaled_full_cost_usd": round(scaled_cost, 2) if scaled_cost is not None else None,
            "actual_smoke_cost_usd": round(actual_sample_cost, 6) if actual_sample_cost is not None else None,
            "actual_full_cost_usd": round(actual_full_cost, 2) if actual_full_cost is not None else None,
        })
    return pd.DataFrame(rows)
