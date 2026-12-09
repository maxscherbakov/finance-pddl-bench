# Агрегированные результаты v0.1.0

Каталог содержит результаты финального LLM-прогона, на которые ссылается отчёт. Сырые ответы моделей и полные логи сюда не входят.

## Состав

| Файл | Содержимое |
|---|---|
| `results.csv` | построчные метрики полного semantic-прогона: 5 моделей × 2 варианта × 945 задач = 9 450 строк |
| `results_abst.csv` | abstract-смоук: 3 модели, конфигурация `a05_t03_p04`, 151 строка (часть вызовов завершилась `api_error`) |
| `summary.json` | агрегированные средние по моделям и служебная сводка прогона |
| `full_run_estimate.csv` | оценка стоимости полного прогона |
| `SHA256SUMS` | контрольные суммы файлов |

В `results.csv` хранятся только метрики, идентификаторы задач и служебные поля (`actual_model`, токены, стоимость, задержка, `request_id`). Тексты ответов моделей заменены ссылкой `raw_response_path`; сами файлы `output/final_progon/raw/` не публикуются и предоставляются по запросу.

## Происхождение

- Дата прогона: 2026-11-28 — 2026-12-06.
- Модели: `openai/gpt-6.1-sol`, `meta/muse-ember`, `deepseek/deepseek-v4.1-flash-1017`, `openai/gpt-6-luna`, `nvidia/nemotron-3.5-lightning`.
- Варианты: `suboptimal` (shortcut) и `suboptimal_config_3_2_3_4` (detour).
- Параметры запуска: `max_calls_per_minute=15`, `max_concurrency=25`; подробности — в `summary.json`.

## Проверка целостности

```bash
cd results/v0.1.0
sha256sum -c SHA256SUMS
```

## Воспроизведение анализа

`step_result_analise` читает `results/v0.1.0/results.csv` и `results_abst.csv`, если каталога `output/final_progon/` нет. Для нового прогона положите свежие CSV в `output/final_progon/` — они имеют приоритет.
