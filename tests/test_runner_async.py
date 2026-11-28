"""Tests for the async evaluation runner and its resume/rate-limit rules."""

from __future__ import annotations

import asyncio
import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from step_evalutor.utils import runner  # noqa: E402
from step_evalutor.utils.rate_limit import AsyncRateLimiter  # noqa: E402


class FakeCompletions:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
        if self.fail:
            raise RuntimeError("network down")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="(do thing)"))],
            usage={
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
            id="req-1",
            model=kwargs["model"],
        )


class FakeClient:
    def __init__(self, *, fail: bool = False) -> None:
        self.completions = FakeCompletions(fail=fail)
        self.chat = SimpleNamespace(completions=self.completions)


def _write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=runner.RESULT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in runner.RESULT_COLUMNS})


def _row(model: str, topology: str, *, status: str, api_error: str = "") -> dict:
    return {
        "timestamp": "2026-01-01T00:00:00Z",
        "model": model,
        "variant": "v",
        "topology_id": topology,
        "config": "c",
        "call_status": status,
        "api_error": api_error,
    }


class ResumeRulesTests(unittest.TestCase):
    def test_api_error_rows_are_not_considered_done(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "results.csv"
            _write_rows(
                path,
                [
                    _row("m", "t1", status="api_error", api_error="boom"),
                    _row("m", "t2", status="ok"),
                ],
            )
            self.assertEqual(runner._load_processed(path, resume=True), {("m", "v", "t2", "c")})

    def test_old_csv_without_call_status_uses_api_error(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "results.csv"
            rows = [
                {"model": "m", "variant": "v", "topology_id": "t1", "config": "c", "api_error": "boom"},
                {"model": "m", "variant": "v", "topology_id": "t2", "config": "c", "api_error": ""},
            ]
            _write_rows(path, rows)
            self.assertEqual(runner._load_processed(path, resume=True), {("m", "v", "t2", "c")})

    def test_compaction_keeps_success_and_latest_failed_row(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "results.csv"
            _write_rows(
                path,
                [
                    _row("m", "t1", status="api_error", api_error="boom"),
                    _row("m", "t1", status="ok"),
                    _row("m", "t2", status="api_error", api_error="first"),
                    _row("m", "t2", status="api_error", api_error="second"),
                ],
            )
            runner._compact_results(path)
            frame = pd.read_csv(path)
            self.assertEqual(len(frame), 2)
            t1 = frame[frame["topology_id"] == "t1"].iloc[0]
            t2 = frame[frame["topology_id"] == "t2"].iloc[0]
            self.assertEqual(t1["call_status"], "ok")
            self.assertEqual(t2["call_status"], "api_error")
            self.assertEqual(t2["api_error"], "second")


class RateLimiterTests(unittest.IsolatedAsyncioTestCase):
    async def test_calls_are_spaced(self):
        limiter = AsyncRateLimiter(4, period_sec=0.4)
        loop = asyncio.get_running_loop()
        started = loop.time()
        for _ in range(4):
            await limiter.acquire()
        elapsed = loop.time() - started
        # Three gaps of 0.1 s; allow a little scheduling overhead.
        self.assertGreaterEqual(elapsed, 0.25)

    def test_rejects_non_positive_limit(self):
        with self.assertRaises(ValueError):
            AsyncRateLimiter(0)


class AsyncRunnerTests(unittest.IsolatedAsyncioTestCase):
    def _task(self):
        return {"topology_id": "t1", "config": "c1"}

    def _case(self):
        return {
            "variant_id": "v",
            "variant_kind": "kind",
            "topology_id": "t1",
            "config": "c1",
            "task_path": "tasks/v/t1/c1",
            "domain_pddl": "(define (domain d))",
            "problem_pddl": "(define (problem p))",
            "gold_text": "(do thing)",
            "gold_steps": 1,
            "domain_chars": 10,
            "problem_chars": 10,
            "metadata": None,
        }

    async def _run(self, temp: Path, client, *, resume=True):
        task = self._task()
        variants = [{"id": "v", "kind": "kind"}]
        tasks_by_variant = {"v": [task]}
        with mock.patch.object(runner, "load_task", return_value=self._case()), \
             mock.patch.object(runner, "build_prompt", return_value="prompt"), \
             mock.patch.object(runner, "evaluate_plan", return_value=runner._empty_metrics(1, "")):
            return await runner.run_evaluation_async(
                ["m"],
                variants=variants,
                tasks_by_variant=tasks_by_variant,
                smoke_tasks=[task],
                run_scope="smoke",
                client=client,
                repo_root=temp,
                variants_root=temp / "variants",
                results_csv=temp / "results.csv",
                summary_json=temp / "summary.json",
                raw_dir=temp / "raw",
                resume=resume,
                dry_run=False,
                max_calls_per_minute=0,
                max_concurrency=2,
            )

    async def test_api_error_is_retried_on_next_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            first = FakeClient(fail=True)
            frame = await self._run(temp, first)
            self.assertEqual(frame["call_status"].tolist(), ["api_error"])
            self.assertEqual(first.completions.calls, 1)

            second = FakeClient()
            frame = await self._run(temp, second)
            self.assertEqual(frame["call_status"].tolist(), ["ok"])
            self.assertEqual(second.completions.calls, 1)
            self.assertEqual(len(frame), 1)

            third = FakeClient()
            frame = await self._run(temp, third)
            self.assertEqual(frame["call_status"].tolist(), ["ok"])
            self.assertEqual(third.completions.calls, 0)


if __name__ == "__main__":
    unittest.main()
