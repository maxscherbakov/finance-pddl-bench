# Финансовый PDDL-бенчмарк для оценки LLM-планировщиков

Репозиторий содержит генератор синтетического PDDL-бенчмарка в банковской/финансовой предметной области и пайплайн оценки того, насколько хорошо LLM-агенты решают задачи логического планирования.

Бенчмарк строится из 35 базовых топологий PlanBench. Для каждой топологии генерируется сетка `3 × 3 × 3 = 27` конфигураций процедурного усложнения, а вся матрица повторяется для четырёх версий набора данных. Итог: **35 × 27 × 4 = 3 780 задач**.

## Что делает проект

- **Процедурно усложняет PDDL-задачи**, сохраняя длину эталонного плана. Сложность добавляется по трём осям: действия-клоны (`add_actions`), полиморфные типы (`add_types`) и унарные предикаты (`add_predicates`).
- **Выполняет семантическое заземление**: абстрактные имена (`ext_type_*`, `mode_*`, `execute_task_clone_*`, ...) заменяются на терминологию из банковского пака `packs/finance_banking_v1.json`.
- **Проверяет инварианты** на нескольких уровнях: V1–V6 в `semantic_validate`, независимые проверки P0–P5 в `step_generator/validation/`, а также проверку правдоподобности бизнес-плана.
- **Строит gold-планы** оптимальным планировщиком Fast Downward (`seq-opt-lmcut`, для ADL-доменов с аксиомами — `astar(cea())`).
- **Оценивает LLM-планы** через OpenRouter: строгие метрики (`Executability`, `Completeness`, `Optimality`) и их forced-аналоги, которые «прощают» некритичные ошибки и позволяют измерить, сколько шагов модель всё-таки довела бы до цели.
- **Анализирует результаты**: ноутбук `result_analise.ipynb` и пакет `step_result_analise/` строят таблицы и графики по метрикам, моделям, топологиям, конфигурациям и вариантам.

## Структура репозитория

```text
.
├── main.ipynb                     # сборка датасета и сквозная проверка пайплайна
├── models_evalute.ipynb           # прогон LLM через OpenRouter
├── result_analise.ipynb           # анализ результатов и графики
├── pddl_parser.py                 # PDDL -> AST и обратная сериализация
├── data/                          # четыре версии исходного PlanBench
├── packs/
│   └── finance_banking_v1.json    # словари и правила банковской семантики
├── step_generator/
│   ├── pddl_expander.py           # процедурное усложнение задач
│   ├── semantic_mapper.py         # семантическое заземление
│   ├── semantic_validate.py       # проверки V1–V6
│   ├── benchmark_builder.py       # сборка финального датасета
│   ├── shuffler.py                # перемешивание presentation-порядка
│   ├── cyclic_utils.py            # структурные оценки для cyclic-топологий
│   ├── producer_consumer_utils.py # структурный решатель producer-consumer
│   ├── downward_utils.py          # обёртка над Fast Downward
│   └── validation/                # независимый харнесс P0–P5 и проверка планов
├── step_evalutor/
│   ├── metric_evalutor.py         # ADL-симулятор и strict/forced-метрики
│   ├── prompts.py                 # промпты для LLM
│   ├── diagnose_llm_results.py    # разбор первых ошибок в планах
│   └── utils/                     # runner, задачи, OpenRouter-клиент, отчёты
├── step_result_analise/           # загрузка результатов и построение графиков
├── tests/                         # unit/integration-тесты (unittest)
├── context.md                     # подробное описание архитектуры и инвариантов
└── step_generator/validation/README.md
```

Исходные задачи лежат в `data/`. Каталоги `output*/`, `downward/`, `.venv/`, файл `.env` и `data/*/results/` в репозиторий не попадают: это результаты прогонов, внешний планировщик и локальные секреты.

## Требования

- Python 3.10+ (рекомендуется 3.12+).
- [Fast Downward](https://www.fast-downward.org/) в каталоге `downward/`.
- Исходные датасеты PlanBench уже лежат в `data/`:

```text
data/
├── planbench_data/
├── planbench_data_shuffled/
├── planbench_data_suboptimal/
└── planbench_data_suboptimal_config_3_2_3_4/
```

В git входят только PDDL-задачи и gold-планы. Каталоги `data/*/results/` с результатами прошлых LLM-прогонов исключены через `.gitignore`. Для запуска сборки нужны все четыре версии; для части тестов достаточно `data/planbench_data`.

## Установка

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# откройте .env и укажите OPENROUTER_API_KEY
```

Для запуска ноутбуков установите Jupyter (например, `pip install jupyterlab`) или откройте их в VS Code.

## Сборка датасета

Основная точка входа — `step_generator/benchmark_builder.py`:

```bash
# все четыре версии набора данных
python -m step_generator.benchmark_builder \
    --variants all \
    --workers 4 \
    --planner-mode optimal \
    --planner-timeout 0
```

Результаты по умолчанию:

```text
output/benchmark/                         # base
output/benchmark_variants/shuffled/
output/benchmark_variants/suboptimal/
output/benchmark_variants/suboptimal_config_3_2_3_4/
```

В каждом дереве лежат `abstract/` и `semantic/` версии задач, файлы `manifest.csv` и `summary.json`. У каждой semantic-задачи также есть `mapping.json` и `report.json`.

Полезные опции:

```bash
# только base и shuffled
python -m step_generator.benchmark_builder --variants base,shuffled --workers 4

# точечная пересборка одной топологии
python -m step_generator.benchmark_builder --only graph_d5_b4 --limit 27 --force

# продолжить прерванный прогон (по умолчанию кэш переиспользуется)
python -m step_generator.benchmark_builder --variants all --workers 4
```

`--planner-timeout 0` отключает таймаут планировщика и подходит для ночной сборки. `--force` перегенерирует и abstract-, и semantic-стадии; `--force-expand` и `--force-semantic` управляют стадиями по отдельности.

## Отдельные стадии

### Семантическое заземление

Обычно вызывается из `benchmark_builder`, но может запускаться отдельно по готовому дереву `abstract/`:

```bash
python -m step_generator.semantic_mapper \
    --abstract-root output/benchmark/abstract \
    --output-root output/benchmark/semantic \
    --workers 4 \
    --verify-planner sample
```

### Перемешивание presentation-порядка

```bash
python -m step_generator.shuffler \
    --input output/benchmark/abstract \
    --output output/benchmark_shuffled/abstract \
    --workers 4
```

Перемешиваются `:objects` и `:init`; домен и план остаются неизменными. Повторный запуск с тем же seed идемпотентен.

### Валидация

```bash
# сквозная проверка expander -> semantic -> Fast Downward
python -m step_generator.validation.pipeline_validation --level all --workers 6

# проверка правдоподобности бизнес-планов
python -m step_generator.validation.plan_plausibility \
    --root output/benchmark \
    --workers 8
```

Результаты складываются в `output/validation/` и `output/plausibility/` соответственно. Подробности проверок — в `step_generator/validation/README.md`.

## Оценка LLM

Оценка выполняется ноутбуком `models_evalute.ipynb`. Ключ читается из `.env`:

```bash
OPENROUTER_API_KEY=...
```

Основные настройки в ноутбуке:

- `RUN_SCOPE`: `smoke` (несколько задач), `topologies` (по одной конфигурации на топологию) или `all` (вся матрица);
- `RUN_EVAL = False` — только локальные проверки без вызовов API;
- `DRY_RUN = True` — подставить gold-план вместо ответа модели;
- `RESUME = True` — продолжить с места остановки, пропуская успешные вызовы;
- `MAX_CALLS_PER_MINUTE` и `MAX_CONCURRENCY` — ограничения нагрузки на OpenRouter.

Результаты по умолчанию пишутся в `output/final_progon/`: CSV с метриками, JSON-summary, сырые ответы моделей и оценка стоимости полного прогона.

Для строгих метрик план исполняется как есть и останавливается на первой ошибке. Forced-режим прощает ошибки выбора варианта действия, режима/канала и отсутствующего статического требования, но по-прежнему останавливается на нарушении порядка, невалидном переходе и неизвестных действиях/объектах. Это позволяет отдельно измерять покрытие задачи и качество уже завершённых планов.

## Анализ результатов

Ноутбук `result_analise.ipynb` читает:

- `output/final_progon/results.csv` — полный semantic-прогон;
- `output/final_progon/results_abst.csv` — abstract-смоук.

Он строит сводные таблицы и графики по моделям, семействам топологий, конфигурациям (`aXX_tYY_pZZ`), вариантам (`shortcut`/`detour`) и ошибкам. При включении `SAVE_FIGURES = True` графики сохраняются в `step_result_analise/figures/`.

## Тесты

```bash
python -m unittest discover -s tests -v
```

Тесты используют стандартный `unittest`. Сейчас в наборе 129 тестов; часть из них пропускается, если отсутствуют `data/planbench_data` или Fast Downward в `downward/`.

## Соглашения по коммитам

Формат сообщения:

```text
type(module): short description
```

Допустимые типы: `feat`, `fix`, `refactor`, `docs`. Примеры:

```text
feat(benchmark): generate optimal gold plans
fix(semantic): make object naming order-independent
refactor(evaluator): move pipeline into step_evalutor/utils
```

## Документация

- `context.md` — подробное описание архитектуры, инвариантов и решений.
- `step_generator/validation/README.md` — устройство и запуск проверок.
