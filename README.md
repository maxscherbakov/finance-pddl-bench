# Финансовый PDDL-бенчмарк для оценки LLM-планировщиков

Репозиторий содержит генератор синтетического PDDL-бенчмарка в банковской/финансовой предметной области и пайплайн оценки того, насколько хорошо LLM-агенты решают задачи логического планирования.

Бенчмарк строится из 35 базовых топологий PlanBench. Для каждой топологии генерируется сетка `3 × 3 × 3 = 27` конфигураций процедурного усложнения, а вся матрица повторяется для четырёх версий набора данных. Итог: **35 × 27 × 4 = 3 780 задач**.

## Версия

Актуальный релиз — **v0.1.0** (2026-12-09). В отчёте и в ссылках используйте тег, а не ветку `master`:

- дерево релиза: <https://github.com/maxscherbakov/finance-pddl-bench/tree/v0.1.0>;
- точный commit hash: `git rev-parse v0.1.0`.

Тег фиксирует код, исходные данные `data/`, пак семантики `packs/` и агрегированные результаты `results/v0.1.0/`. Зависимости зафиксированы в `requirements.txt`, версия Fast Downward — ниже.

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
├── results/
│   └── v0.1.0/                    # агрегированные метрики прогона (без сырых ответов)
├── tests/                         # unit/integration-тесты (unittest)
├── context.md                     # подробное описание архитектуры и инвариантов
├── CITATION.cff                   # метаданные цитирования (CFF)
├── CHANGELOG.md                   # история версий
└── step_generator/validation/README.md
```

Исходные задачи лежат в `data/`. Каталоги `output*/`, `downward/`, `.venv/`, файл `.env` и `data/*/results/` в репозиторий не попадают: это результаты прогонов, внешний планировщик и локальные секреты.

## Что публикуется

В публичную версию входят:

- генератор (`step_generator/`), верификатор и метрики (`step_generator/validation/`, `step_evalutor/metric_evalutor.py`), промпты (`step_evalutor/prompts.py`);
- исходные PDDL-задачи и gold-планы (`data/`, около 20 МБ в git);
- пак банковской семантики (`packs/finance_banking_v1.json`);
- агрегированные результаты полного прогона (`results/v0.1.0/`): построчные метрики по задачам, сводка по моделям и оценка стоимости, **без сырых ответов моделей**;
- ноутбуки, тесты и документация.

Не публикуются: сырые ответы моделей и полные логи (`output/final_progon/raw/`), промежуточные деревья сборки (`output/benchmark*`), `.env` и собранный Fast Downward. Сырые ответы и логи предоставляются по запросу; их отсутствие не мешает пересобрать бенчмарк и проверить метрики по `results/v0.1.0/`.

## Требования

- **Python 3.12+** (проект проверен на Python 3.14.4; `numpy==2.5.5` требует минимум 3.12).
- [Fast Downward](https://www.fast-downward.org/) в каталоге `downward/`. Проверенная версия — `release-24.06.0-45-gb01b32108`:

  ```bash
  git clone https://github.com/aibasel/downward.git downward
  git -C downward checkout b01b32108
  (cd downward && ./build.py)
  ```

- Исходные датасеты PlanBench уже лежат в `data/`:

```text
data/
├── planbench_data/
├── planbench_data_shuffled/
├── planbench_data_suboptimal/
└── planbench_data_suboptimal_config_3_2_3_4/
```

Из `data/` в git входят только PDDL-задачи и gold-планы; каталоги `data/*/results/` с результатами прошлых LLM-прогонов исключены через `.gitignore`. Для запуска сборки нужны все четыре версии; для части тестов достаточно `data/planbench_data`.

## Установка

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# откройте .env и укажите OPENROUTER_API_KEY
```

Все версии Python-зависимостей зафиксированы в `requirements.txt`. Для запуска ноутбуков установите Jupyter отдельно (например, `pip install "jupyterlab==4.6.7"`) или откройте их в VS Code.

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

Корректный полный прогон должен дать `status_counts.ok = 3780` в `output/benchmark_variants/summary.json` (945 задач на каждую из четырёх версий). Seed по умолчанию — `42`; он же записан в `summary.json`.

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

Если каталога `output/` нет (например, после чистого клона), `step_result_analise` автоматически берёт те же файлы из `results/v0.1.0/`. Это позволяет воспроизвести таблицы и графики без повторного вызова LLM; для нового прогона положите свежие CSV в `output/final_progon/`.

Он строит сводные таблицы и графики по моделям, семействам топологий, конфигурациям (`aXX_tYY_pZZ`), вариантам (`shortcut`/`detour`) и ошибкам. При включении `SAVE_FIGURES = True` графики сохраняются в `step_result_analise/figures/`.

## Воспроизводимость

| Компонент | Что зафиксировано |
|---|---|
| Код и данные | тег `v0.1.0`; ссылка для цитирования — `/tree/v0.1.0` |
| Python-зависимости | точные версии в `requirements.txt` |
| Python | 3.12+; проверено на 3.14.4 |
| Fast Downward | `release-24.06.0-45-gb01b32108` (commit `b01b32108`) |
| Генератор | seed `42`, сетка `35 × 27 × 4`, `planner_mode=optimal` |
| Метрики | `results/v0.1.0/results.csv` (9 450 строк) и SHA-256 в `results/v0.1.0/SHA256SUMS` |

Быстрая проверка после установки:

```bash
python -m unittest discover -s tests -v
# ожидается: Ran 129 tests ... OK (skipped=2)

python -m step_generator.benchmark_builder \
    --variants all --workers 4 --planner-mode optimal --planner-timeout 0
# ожидается: status_counts.ok = 3780 в output/benchmark_variants/summary.json
```

Ограничение: результаты LLM-прогона воспроизводятся не побитово. Модели в OpenRouter — внешние и обновляемые; в `results/v0.1.0/summary.json` и `results.csv` зафиксированы `actual_model`, дата и стоимость вызовов. При повторном прогоне метрики могут отличаться из-за версии модели на стороне провайдера.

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

## Лицензия

Код и материалы репозитория распространяются по [Apache License 2.0](LICENSE), если для отдельного файла или набора данных не указано иное. Исходные PDDL-задачи происходят из PlanBench и сохраняют условия их исходной публикации.

## Цитирование

Метаданные для GitHub и Zenodo лежат в `CITATION.cff`. Ссылка на релиз:

```text
Scherbakov, M. (2026). Финансовый PDDL-бенчмарк для оценки LLM-планировщиков (v0.1.0).
https://github.com/maxscherbakov/finance-pddl-bench/tree/v0.1.0
```

После архивации релиза в Zenodo в `CITATION.cff` и этот раздел будет добавлен DOI; до этого момента цитируйте тег `v0.1.0`.
