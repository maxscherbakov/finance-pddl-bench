# КОНТЕКСТ ПРОЕКТА ДЛЯ НОВОЙ СЕССИИ

## 1. Цель проекта
Мы разрабатываем бенчмарк (945 PDDL-задач на каждую из четырёх версий сета, 3 780 суммарно) для оценки способностей LLM-агентов к логическому планированию (reasoning) в **финансовой/банковской бизнес-среде**.
Главная проблема существующих бенчмарков: при попытке усложнить задачу они либо переполняют контекст LLM мусором, либо провоцируют «деградацию домена» (LLM читерит, удаляя сложные условия). 

Наш подход: мы берем минималистичные графы различных топологий (Linear, Bottleneck, Chain, Mesh и т.д.) и **процедурно раздуваем их структурную сложность**, строго сохраняя при этом изначальную длину эталонного плана.

## 2. Текущая архитектура пайплайна (Что уже сделано)
Пайплайн разбит на модули:

*   **`pddl_parser.py`** — парсинг PDDL в AST (LISP-дерево) и обратная сериализация. Парсер вынесен из `pddl_expander.py` в отдельный файл.
*   **`pddl_expander.py`** — ядро генерации: применяет трансформации к AST и собирает обратно в отформатированный PDDL.
*   **`downward_utils.py`** — обёртка над Fast Downward (`run_fast_downward`), изолированный запуск планировщика.
*   **`semantic_mapper.py`** — семантическое заземление абстрактных имён в банковскую терминологию. Вся лексика и правила именования читаются из пака.
*   **`semantic_validate.py`** — независимая валидация семантического слоя (проверки V1–V6) и артефакты `mapping.json` / `report.json`.
*   **`packs/finance_banking_v1.json`** — пак конфигурации: словари, шаблоны имён, lint-правила и regex-паттерны исходных имён.
*   **`benchmark_builder.py`** — сборка финального датасета: реестр 35 отфильтрованных топологий, сетка экспандера 3×3×3, двухфазный resumable-прогон (`abstract` → `semantic`), фаза 1b перемешивания и `manifest.csv` / `summary.json`.
*   **`shuffler.py`** — пост-экспансионное перемешивание `:objects`/`:init` (и опционально домена), идемпотентное по `shuffle.json`.
*   **`cyclic_utils.py`** — комбинаторная нижняя оценка и ADL-симулятор для `cycles_*`; **`producer_consumer_utils.py`** — структурный решатель producer-consumer по main-DAG.
*   **`validation/`** — независимый харнесс сквозной проверки (P0–P5, `semantic_checks.py`, `plan_plausibility.py`) и `README.md`.
*   **`step_evalutor/`** — оценка LLM-планов: ADL-симулятор, strict/forced-метрики, промпты, асинхронный runner и `utils/` (задачи, OpenRouter-клиент, rate limiter, отчёты, стоимость).
*   **`tests/`** — unit/integration-тесты: 11 модулей, **129 тестов** (1 skip без готовых артефактов), включая `test_benchmark_builder.py` (24), `test_shuffler.py` (22), `test_metric_evaluator.py` (18), `test_semantic_mapper.py` (14) и `test_runner_async.py` (6).

Для верификации планов интегрирован `run_fast_downward`; gold-планы датасета по умолчанию строит оптимальный `seq-opt-lmcut` (для ADL-доменов с аксиомами — допустимый `astar(cea())`). `LAMA-first` оставлен для быстрых проверок и legacy-воспроизведения.

Мы расширяем 3 вектора сложности по **Правилу 80/20** (чтобы не забить контекст LLM, усложнения касаются только 20% узлов графа):

*   **Расширение действий (Actions Routing):**
    Мы не плодим предикаты `next_task`. Вместо этого мы создаем объекты-ключи (`mode_0`, `mode_1`...) и один предикат `transition_mode`. 80% шагов выполняются базовым действием. Оставшиеся 20% (выбираются случайно) заменяются в `:init` на `transition_mode` и требуют применения **специализированных действий-клонов**. Клон создаётся для каждого действия, которое реально может обойти выбранное ребро (см. раздел 6.2), а моды распределяются между клонами Round-Robin.
*   **Расширение типов (Subtyping Polymorphism):**
    Мы генерируем **строгое бинарное дерево** наследования (например, `ext_type_1 - ext_type_0`, а `ext_type_0 - task`). 20% объектов меняют свой базовый тип на эти глубокие подтипы. LLM должна понять полиморфизм (что подтип всё еще удовлетворяет требованиям базового типа).
*   **Расширение предикатов (Унарные свойства):**
    Унарные предикаты (вида `ext_pred_1(?x)`) распределяются между клонами действий по **Нормальному (Гауссову) закону**. По краям колокола клоны остаются простыми, а в центре появляются "боссы" — действия, требующие проверки сразу 3-4 свойств. Если клонов нет (абляционный тест), предикаты вешаются на 20% тасок как "отвлекающий мусор".

## 3. Масштаб бенчмарка
Мы отфильтровали 35 самых информативных базовых топологий. Для каждой генерируется полная абляционная сетка **3 × 3 × 3 = 27** конфигураций:

*   `add_actions ∈ {0, 5, 15}`;
*   `add_types ∈ {0, 3, 7}`;
*   `add_predicates ∈ {0, 4, 8}`.

Слаг конфигурации — `a<actions>_t<types>_p<preds>` (например, `a15_t07_p08` — максимальная ячейка, `a00_t00_p00` — абляционный baseline). Итого: 35 × 27 = **945 уникальных задач** (1 абстрактная + 1 семантическая версия на задачу).

Матрица собирается для четырёх версий исходного сета: `base` — 945 задач, `shuffled` — 945, `suboptimal` — 945, `suboptimal_config_3_2_3_4` — 945. Всего **3 780 задач**. В актуальном реестре все 35 исходников валидны во всех четырёх версиях, поэтому исключений и досборки нет. Прежние значения `918` / `3 753` относились к старому составу, где отдельной топологией был битый `graph_d3_b4`; сейчас этот слот занят графом с зависимостями `graph_d3_b4_cross_sync_high` (в прежних обсуждениях — `graph_d4_b3`), а plain `graph_d3_b4` в 35 не входит.

---

## 4. Семантическое заземление (Semantic Grounding)
Реализовано в `semantic_mapper.py` + `semantic_validate.py`, конфигурация — в `packs/finance_banking_v1.json`.

Абстрактные имена (`execute_task_clone_2`, `ext_pred_4`, `ext_type_1`, `phase_1_branch_2_task_3`) заменяются на терминологию из **финансовой сферы (банкинг, кредитование, комплаенс)**. Маппинг полностью детерминированный (seed оставлен только для совместимости API).

Ключевые принципы:
1.  **Пак — единственный источник лексики.** В `packs/finance_banking_v1.json` лежат `base_types`, `base_predicates`, `generated_predicates`, `base_actions`, `stage_names`, `segment_lexicon`, `case_step_verbs`, `type_taxonomy`, `handler_channel_pairs`, `case_profiles`, `worker_roles`, `capacity_tiers`, `branch_offices`, `variable_names`, а также секции `naming`, `lint`, `source_patterns`. Хардкода словарей в коде больше нет.
2.  **Шаблоны имён без структурных индексов.** `naming` задаёт `open_step`, `close_step`, `branch_template`, `department_template`, `worker_template`, `main_template`, `fallback_template`, `step_bare_template`. В именах задач нет `case_k` / `step_n`: ветка получает бизнес-профиль (`case_<business_line>_<channel>`), а шаг — глагол стадии (`verify_income`, `score_credit`, ...). `validate_pack` отклоняет шаблоны с `{branch}`, `{step}`, `{number}` или `{depth}`.
3.  **Regex исходных имён.** `source_patterns` описывает, как разбирать `ext_type_N`, `ext_pred_N`, `mode_N`, `phase_N_branch_N_task_X`, `t_<dept>_<stage>_<step>`, `worker_N_step_N`, `main_step_N`, `level_N`, `location_N`, `*_clone_N`.
4.  **Логическая консистентность.** Замены идут по AST и одновременно применяются к домену (`:types`, `:predicates`, `:precondition`, `:effect`), проблеме (`:objects`, `:init`, `:goal`) и gold-плану.
5.  **Двухслойная проверка.** `semantic_mapper` строит `mapping` и применяет его; `semantic_validate` независимо проверяет результат (V1–V6) и пишет `mapping.json` + `report.json` в каждую выходную папку.
6.  **Batch-режим.** `run(abstract_root, output_root, ...)` обходит дерево инстансов, поддерживает `--workers`, `--only`, `--force`, `--verify-planner {none,sample,all}` и ведёт resumable `manifest.csv`.

Точки входа:
*   `SemanticMapper(domain_ast, problem_ast, pack=...).apply()` — низкоуровневый API;
*   `apply_semantics_and_replan(folder_path, output_path, planner_dir='downward', verify_planner=False, pack_path=None)` — обработать одну папку;
*   `run(abstract_root, output_root, ...)` / `python3 semantic_mapper.py --abstract-root ... --output-root ...` — пакетная обработка;
*   `extract_profile`, `build_mapping`, `apply_mapping`, `rename_plan`, `invert_mapping` — чистые функции для тестов и повторного использования.

---

## 5. Структура модулей (актуально)

### 5.1. `pddl_parser.py`
Парсер и AST-утилиты, вынесенные из `pddl_expander.py`:

*   `strip_comments(text)` — удаляет `;`-комментарии;
*   `parse_pddl(pddl_str)` — строка → AST;
*   `unparse_pddl(ast, level=0)` — AST → отформатированный PDDL (умные переносы для `:types`, `:objects`, `:constants`, `:init`, `:predicates`, `:action`);
*   `dump_pddl = unparse_pddl` — исторический алиас;
*   `replace_pred_in_ast(ast, old_name, new_name, extra_arg=None)` — рекурсивная замена предиката;
*   `add_to_precondition(action_ast, new_cond)` — аккуратное добавление условия в `:precondition`.

`pddl_expander.py` и `semantic_mapper.py` импортируют эти функции из `pddl_parser`.

### 5.2. `pddl_expander.py`
Класс `PDDLExpander(domain_ast, problem_ast, targets, debug=False, main_seed=42)`:

*   `expand_actions()` — маршрутизация 20% рёбер через клоны и `transition_mode`;
*   `expand_types()` — бинарное дерево `ext_type_*` и ретипизация 20% тасок;
*   `expand_predicates()` — `ext_pred_*` по Гауссу на клонах либо «пустышки» на тасках;
*   `process()` — порядок применения: `actions → types → predicates`.

Вспомогательные методы: `_get_section`, `_insert_section`, `_ensure_typing`, `_get_task_type`, `_normalize_types`, `_walk`, `_find_pred_atoms`, `_precondition_of`, `_collect_dynamic_predicates`, `_eval_literal`, `_strip_pred`, `_edge_compatible`.

Точка входа:

```python
process_task_folder(
    input_folder, output_folder, targets,
    planner_dir='downward', seed=42, suffix='common',
    debug=False, planner_timeout=300,
    planner_fallback=FALLBACK_MODE, planner_mode='lama-first',
    cyclic_kind=None, producer_kind=None,
)
```

`planner_mode='optimal'` вызывает `run_optimal_planner(...)`, остальные значения сохраняют прежнее поведение alias/поиска. `benchmark_builder` явно передаёт `optimal`. `cyclic_kind` включает обработчик циклических топологий, `producer_kind="producer_consumer"` — структурный обработчик `producer_consumer` (см. 6.3).

### 5.3. `downward_utils.py`

```python
run_fast_downward(
    domain_file, problem_file, plan_file='sas_plan',
    mode='lama-first', planner_dir='downward', timeout=300,
    fallback_mode=None, fallback_timeout=None, require_optimal=False,
)

run_optimal_planner(
    domain_file, problem_file, plan_file='sas_plan',
    planner_dir='downward', timeout=300,
)
```

Возвращает словарь `{success, plan_content, steps, stdout, stderr, returncode}` (+ `timeout=True` при превышении лимита). `timeout=None` или `0` отключает таймаут целиком.

`run_optimal_planner` сначала запускает `seq-opt-lmcut`; если домен содержит аксиомы (ADL `forall`/`imply`) и cost partitioning отказывается, используется `astar(cea())`. Оба режима оптимальны. При `require_optimal=True` успехом считается только код `0`: коды `1/2/3` означают «план найден, но ресурсный лимит/доказательство оптимальности не завершено», и частичный `plan_file` удаляется. Greedy-fallback в оптимальном режиме не используется.

### 5.4. `semantic_mapper.py`
Модуль разбит на слои:

*   **Загрузка пака:** `load_pack(pack_path=None)`, `validate_pack(pack)` — проверяет обязательные секции, ключи `naming` / `lint` / `source_patterns` и валидность regex.
*   **Извлечение профиля:** `extract_profile(domain_ast, problem_ast)` → `SemanticProfile` (типы, предикаты, действия, константы, объекты, переменные, иерархия типов).
*   **Построение маппинга:** `build_mapping(profile, pack)` → `Mapping`; использует `_map_instance_symbol`, `_step_label`, `_type_depth`, `_stage_verbs`, `_detect_registers`, `_fallback`.
*   **Применение:** `apply_mapping(domain_ast, problem_ast, mapping)` и `rename_plan(gold_plan_text, mapping)`; обратное преобразование — `invert_mapping`.
*   **Уникальность имён:** `_NameAllocator` + `_fit` / `_sanitize` / `_append_suffix` (лимит `MAX_NAME_LEN = 92`). Коллизии разрешаются словами из `disambiguators` (`_secondary`, `_tertiary`, ...), а не числовыми суффиксами.
*   **Бизнес-профиль ветки:** `case_qualifier(pack, branch)` детерминированно комбинирует `case_profiles.business_lines` и `case_profiles.service_channels` (32 × 32 = 1024 профиля); при выходе за ёмкость добавляется слово из `alternative_markers`. Шаг именуется глаголом из `case_step_verbs` (`stage_verb`), поэтому `case_k` / `step_n` не нужны.
*   **Порядок-независимость:** символы выделяются в естественном (natural-sort) порядке, а объекты — сначала канонические, затем альтернативные (`_alt_depth` / `_ordered_objects`). Поэтому перемешивание `:objects` в проблеме не меняет семантические имена.
*   **Альтернативные/обходные узлы:** хвостовые `_` в исходных именах (`phase_1_branch_1_task_2_`) получают явный маркер из `alternative_markers` (`..._verify_income_rework`, `..._close_case_rework`) вместо числового `_alt_<depth>`.
*   **Обработка папки:** `_ground_folder(...)` — читает PDDL + план, строит mapping, пишет themed-файлы, вызывает `validate_instance` и `write_artifacts`.
*   **Batch:** `discover_instances`, `process_instance`, `run`, `main`, `manifest.csv`.
*   **Совместимость:** фасад `SemanticMapper`, функция `apply_semantics_and_replan`.

### 5.5. `semantic_validate.py`
Независимая проверка результата:

*   **V1_parse** — themed-домен и проблема парсятся, `:domain` в проблеме совпадает с именем домена;
*   **V2_injective** — маппинг инъективен, нет коллизий между категориями;
*   **V3_format** — имена соответствуют `NAME_RE` и не являются зарезервированными словами;
*   **V4_no_leaks** — в домене, проблеме и плане не осталось абстрактных имён (`ext_type_*`, `ext_pred_*`, `mode_*`, `*_clone_*`, `phase_*`, `worker_*_step_*`, `transition_mode` и т.п.);
*   **V5_equivalence** — структурная эквивалентность исходного и themed-домена после обратного маппинга;
*   **V6_plan** — план непустой, число шагов сохранилось, все действия/объекты замаплены; при `verify_planner=True` themed-задача независимо перерешается Fast Downward. Успешность перерешки обязательна, а расхождение длины с gold — нет: `LAMA-first` неоптимален, и в suboptimal-наборах gold-планы намеренно неоптимальны. Такое расхождение пишется в `details.planner_length_mismatch` как информация и не валит V6.

Дополнительно: `_lint(mapping, pack)` проверяет префиксы предикатов/действий и суффиксы типов по правилам из пака. `write_artifacts` пишет `mapping.json` и `report.json`.

### 5.6. `packs/finance_banking_v1.json`
Версионируемый пак (`pack_id=finance_banking_v1`, `version=2.0.0`). Содержит:
*   базовые и генерируемые словари (`base_types`, `base_predicates`, `generated_predicates`, `base_actions`, `base_constants`);
*   стадии, алиасы, лексику сегментов и глаголы шагов;
*   `case_profiles` — бизнес-линии и каналы для профилей веток; `worker_roles`, `capacity_tiers`, `branch_offices` — словари для worker/level/location-объектов; `alternative_markers` — маркеры обходных узлов; `disambiguators` — слова для разрешения коллизий;
*   `naming` — шаблоны имён (`branch_template = {stage}_case_{case}_{label}`, `worker_template = operator_{worker}_{label}`, `main_template = main_flow_{label}`); числовые плейсхолдеры запрещены валидатором пака;
*   `lint` — допустимые префиксы/суффиксы и `leak_patterns`;
*   `source_patterns` — regex для разбора абстрактных имён;
*   `variable_names` — имена переменных.

Примеры имён после v2.0.0:
```
phase_1_branch_1_task_0            -> application_intake_case_retail_branch_open_case
phase_1_branch_1_task_1            -> application_intake_case_retail_branch_verify_income
phase_1_branch_2_task_2            -> application_intake_case_sme_branch_check_identity
phase_2_branch_1_task_1            -> underwriting_review_case_retail_branch_score_credit
worker_3_step_2                    -> operator_risk_manager_validate
main_step_7                        -> main_flow_check
phase_1_branch_1_task_2_           -> application_intake_case_retail_branch_check_identity_rework
```

### 5.7. `tests/`
Запуск:

```bash
python3 -m unittest discover -s tests -v
```

*   `tests/test_semantic_mapper.py` — 14 тестов: typed-list roundtrip, профиль по всем семействам, fallback неизвестных символов, отсутствие утечек на `combo_max`, инъективность, структурная эквивалентность, сохранение длины плана, детерминизм, схема пака, batch-runner + resume, не-фатальность расхождения длины при неоптимальном планировщике, отсутствие структурных индексов в шаблонах/именах, покрытие 1024 бизнес-профилей.
*   `tests/test_benchmark_builder.py` — 24 теста: сетка 3×3×3 = 27 уникальных слагов, 35 уникальных топологий, наличие всех исходных папок, распределение по семействам, семантика `--only` (точное совпадение / `*`), политика `--verify-planner` (`none` / `sample` / `all` / список), resume/force-политика и инвалидация кэшей.
*   `tests/test_shuffler.py` — 22 теста: сохранение структуры, перестановка `:objects`/`:init`, копирование плана, неизменность длины и маппинга, детерминизм по seed, влияние `--domain`, кэш, tree-runner, `--only`, идемпотентность и `shuffle.json`.
*   `tests/test_plan_plausibility.py` — 11 тестов: разбор всех семейств имён, монотонность стадий/шагов по рёбрам, cross-chain, `unknown_*` и проверка длины плана.
*   `tests/test_semantic_checks.py` — 4 теста P2.3: последовательные шаги, легальный шорткат `2 → 4`, обратный ход и сброс в `step 0`.
*   `tests/test_pddl_expander_input.py` — 5 тестов защиты от пустых/битых `domain.pddl`/`problem.pddl` и не-`define` входа.
*   `tests/test_cyclic_utils.py` — 6 тестов комбинаторной нижней оценки и симулятора циклических топологий.
*   `tests/test_producer_consumer_utils.py` — 14 тестов структурного решателя producer-consumer (main-DAG, worker-ветки, нижняя оценка, ADL-сброс).
*   `tests/test_downward_utils.py` — 5 тестов обёртки Fast Downward: нормализация timeout, приоритетный оптимальный запуск, axiom-fallback на допустимый `astar(cea())`, отсутствие greedy-повтора после timeout.
*   `tests/test_metric_evaluator.py` — 18 тестов оценщика LLM-планов: парсинг «грязного» ответа, ADL-симулятор, идеальный gold-план, forced-политика (`mode_variant_mismatch`, `static_requirement_missing`, `ordering_violation`, `invalid_transition`, `unknown_action`) и опциональная проверка аргументов.
*   `tests/test_runner_async.py` — 6 тестов асинхронного runner'а: `api_error` не считается готовой строкой, старый CSV без `call_status`, компакция с сохранением успеха/последней ошибки, равномерный rate limiter и повтор ошибки при `resume=True`.

Итого **129 тестов** (1 skip, если `output/benchmark_variants/*` или `output/abstract/combo_max` не сгенерированы).

### 5.8. `validation/` (сквозная проверка)
*   `validation/pipeline_validation.py` — драйвер полного пайплайна: уровни A/B/C, `--workers`, `--limit`, `--only`, `--reuse` (переоценка готовых артефактов), `--skip-optimal/determinism/batch`. Пишет `output/validation/{summary.csv,failures.json,summary.md}`.
*   `validation/semantic_checks.py` — независимые проверки P2 (имена/порядок/клоны) и P3 (предикаты/типы), не входящие в V1–V6.
*   `validation/plan_plausibility.py` — проверка «бизнес-правдоподобности» исполненного плана: монотонность стадий и шагов по рёбрам, отсутствие `unknown_*`, равенство длин abstract/semantic. Пишет `checks.csv`, `summary.json`, `summary.md`.
*   `validation/README.md` — описание запуска и проверок.

### 5.9. `benchmark_builder.py` (финальный датасет)

Две части датасета описаны в коде как данные, а не как циклы по всему `data/`:

*   **`EXPANSION_GRID`** — 27 конфигураций, слаг `config_slug(add_actions, add_types, add_predicates)`;
*   **`TOPOLOGIES`** — ровно 35 записей `{topology_id, rel_path, family, group, description, ...params}`. Состав: 24 сценария (`linear`, `bottleneck_low/high`, `chain_low/high`, `mesh_high` × 20/60 действий × 5/20 веток), 3 graph/tree (`depth 3/b2`, `depth 5/b2`, `depth 5/b4`), 5 graph+sync (4 варианта `cross_sync`/`long_range` low/high на depth 5 + `graph_d3_b4_cross_sync_high` — граф с зависимостями, занимающий слот прежнего `graph_d4_b3`), `producer_consumer_b5_cycles3` и 2 cycles-кейса (`battery_low` 299 шагов, `loc_high` 202 шага). По семействам: linear 4, bottleneck 8, chain 8, mesh 4, graph 3, graph_sync 5, producer_consumer 1, cycles 2.

Версии данных заданы реестром `DATASET_VARIANTS` (`base`, `shuffled`, `suboptimal`, `suboptimal_config_3_2_3_4`); `DEFAULT_VARIANT_IDS` содержит все четыре id, `VARIANT_BY_ID` даёт доступ по id. `base` пишет в исторический `output/benchmark`, остальные — в `output/benchmark_variants/<variant_id>`.

Каждая запись реестра содержит флаг `shuffle`: `False` только у `base`, у остальных трёх — `True`. После фазы экспансии `benchmark_builder` выполняет фазу 1b — перемешивание presentation-порядка уже расширенного инстанса (см. 5.10). Это важно, потому что экспандер всегда пересобирает AST канонически и дописывает `transition_mode` / `ext_pred_*` в конец `:init`: без пост-экспансионного перемешивания сложные факты стояли бы сплошным блоком.

Функции:

*   `validate_topologies(topologies, source_root)` — проверяет уникальность `topology_id` и наличие `domain.pddl` / `problem.pddl` / `gold_plan.txt` в каждой исходной папке;
*   `split_valid_topologies(...)` — отделяет топологии, у которых обязательный файл существует, но пуст, и возвращает их список для общего summary вместо падения всей матрицы. В текущем реестре таких топологий нет; исторический пример — plain `graph_d3_b4` в `suboptimal_config_3_2_3_4`, который больше не входит в 35;
*   `build_dataset(...)` — публичная точка входа для одной версии: валидирует топологии и пак, строит пары «топология × конфигурация», затем выполняет фазу 1 (`process_task_folder` → `abstract/`) и фазу 2 (`apply_semantics_and_replan` → `semantic/`); параметр `scope` позволяет пометить срез как `full`, если топологии были отфильтрованы заранее;
*   `build_variants(...)` — прогоняет выбранные версии подряд тем же `build_dataset` и пишет общий `output/benchmark_variants/summary.json`: `status_counts`, `selected_tasks`, `failures` с полем `variant`, `excluded_topologies`, несовпадения длин планов;
*   `resolve_variant_ids(...)` / `variant_output_root(...)` — нормализация `all` / `base,shuffled` и вычисление каталога версии;
*   `_execute_jobs(...)` — `ProcessPoolExecutor` с `fork`-контекстом (работает и из Jupyter), последовательный режим при `workers=1`;
*   `_overall_status`, `_semantic_ready`, `_semantic_is_fresh` — resume-политика: готовые и не устаревшие артефакты переиспользуются, `--force-expand` / `--force-semantic` / `--force` перегенерируют стадию;
*   `_summarise(...)` — `summary.json`: `status_counts`, `by_family`, `by_config`, `plan_lengths_by_topology`, `inconsistent_plan_lengths`, `failures`.

Параметры: `--variants` (по умолчанию `all`; можно `base,shuffled`), `--variants-root` (по умолчанию `output/benchmark_variants`), `--workers`, `--only` (точный id или префикс с `*`), `--limit`, `--planner-mode {optimal,lama-first}` (по умолчанию `optimal`), `--planner-timeout` (`0` — без таймаута), `--verify-planner {none,sample,all}`, `--pack`, `--seed`, `--skip-expand`, `--skip-semantic`, `--progress-every`. `--source-root` включает legacy-режим одного источника и переопределяет `--variants`. `sample` независимо перерешает планировщиком baseline (`a00_t00_p00`) и максимальную ячейку (`a15_t07_p08`) для каждой топологии.

Выход:

```
output/benchmark/                          # base
    abstract/<topology_id>/<config>/{domain.pddl,problem.pddl,gold_plan.txt,expander_result.json}
    semantic/<topology_id>/<config>/{domain.pddl,problem.pddl,gold_plan.txt,mapping.json,report.json}
    manifest.csv
    summary.json          # полная матрица
    summary_partial.json  # срезы --only/--limit

output/benchmark_variants/
    shuffled/...                       # тот же layout
    suboptimal/...
    suboptimal_config_3_2_3_4/...      # 35 топологий × 27
    summary.json          # combined: status_counts/failures/excluded_topologies по версиям
```

`output/` в `.gitignore`, поэтому в репозиторий попадает генератор, а не PDDL-артефакты.

### 5.10. `shuffler.py` (перемешивание после экспансии)

Экспандер перестраивает AST канонически, поэтому перемешивание исходной
`problem.pddl` до экспансии теряется. `shuffler.py` применяется к **уже
расширенному** инстансу и переставляет только presentation-порядок:

*   `:objects` — объекты перемешиваются и группируются по типу в одну строку
    `obj_a obj_b ... - type` (а не по одному объекту на строку);
*   `:init` — факты;
*   `--domain` — дополнительно `:predicates` и блоки `:action`.

`:types`, `:constants`, `:goal`, `gold_plan.txt` и метаданные копируются без
изменений. Для каждого инстанса проверяется структурная сигнатура (набор
объектов, мультимножество фактов, goal, предикаты, действия) и — по умолчанию
— совпадение семантического маппинга до/после (`--check-mapping`). Seed
смешивается с относительным путём инстанса, поэтому одинаковые слаги в разных
топологиях не получают одинаковую перестановку; `--domain` использует
отдельный RNG-поток и не меняет перемешивание проблемы.

Три точки входа:
*   `shuffle_instance(source, target, ...)` — копирует инстанс в новое дерево
    (CLI/tree-runner);
*   `shuffle_in_place(directory, ...)` — переписывает `domain.pddl`/
    `problem.pddl` на месте, не трогая `gold_plan.txt` и `expander_result.json`;
*   `benchmark_builder` вызывает `shuffle_in_place` как **фазу 1b** для версий
    с `shuffle=True` (`shuffled`, `suboptimal`, `suboptimal_config_3_2_3_4`)
    после экспансии и до семантики. Поэтому `transition_mode` и `ext_pred_*`
    перемешиваются вместе со всеми остальными фактами `:init`, а не стоят
    блоком в конце. Каждый инстанс получает `shuffle.json` с seed,
    `shuffle_domain` и SHA-256 обоих PDDL-файлов: повторный запуск видит
    совпадение и помечает шаг `cached`, а пересобранный экспандером инстанс
    перемешивается заново. Семантическая фаза считается устаревшей, если
    `shuffle.json` новее её артефактов, поэтому `semantic/` пересобирается.

```bash
python3 shuffler.py --input output/benchmark/abstract \
    --output output/benchmark_shuffled/abstract --workers 8 --seed 42

# в составе сборки: включено автоматически для shuffled/suboptimal/suboptimal_config_3_2_3_4
python3 benchmark_builder.py --variants suboptimal --workers 4
python3 benchmark_builder.py --variants suboptimal --shuffle on   # принудительно
python3 benchmark_builder.py --shuffle off                        # канонический порядок
```

Выход tree-runner'а: копия дерева + `shuffle_manifest.csv` и
`shuffle_summary.json`. В `manifest.csv` сборщика появляются поля
`shuffle_status`, `shuffle_objects`, `shuffle_init_facts`, `shuffle_seconds`,
`shuffle_error`; провал перемешивания делает задачу `failed` и не пропускает её
в семантику.

### 5.11. `step_evalutor/` (оценка LLM-планов)

Слой оценки отделён от генератора: он не импортирует expander/маппер и работает
с готовыми `semantic/<topology>/<config>/{domain.pddl,problem.pddl,gold_plan.txt}`.

*   **`metric_evalutor.py`** — независимый ADL-симулятор `PDDLStateSimulatorAdvanced`
    и метрики. Понимает `:strips`, `:typing`, `:adl`-фрагменты (`and`/`or`/`not`/
    `imply`/`forall`/`exists`/`when`), иерархию типов (объект виден через все
    супертипы), `when`/`forall`-эффекты (сброс producer-consumer). Публичные
    точки входа: `calculate_metrics(plan, gold_plan_len, metadata=..., validate_arguments=...)`
    и `evaluate_plan(domain_pddl, problem_pddl, plan, gold_plan_len, ...)`.
*   **`prompts.py`** — `PROMPT_TEMPLATE_NEW` (few-shot из приложения Corrêa,
    Pereira & Seipp, NeurIPS 2025) с примерами Gripper и Logistics и требованием
    вернуть план в тегах `<plan>...</plan>`; `PROMPT_TEMPLATE_BASIC` — минимальный
    вариант только с domain/problem. `build_prompt` подставляет PDDL одним
    regex-проходом, поэтому фигурные скобки внутри PDDL не ломают шаблон.
*   **`utils/tasks.py`** — `load_task`, `discover_variant_tasks`,
    `discover_variant_topologies`, `selected_tasks`, `build_gold_check_cases`.
    Задача ищется в `<variants_root>/<variant>/semantic/<topology>/<config>/`;
    `gold_steps` считается парсером плана, а `mapping.json` передаётся оценщику
    как необязательные metadata для классификации forced-ошибок.
*   **`utils/llm_client.py`** — `get_llm_response` / `get_llm_response_async`,
    `usage_to_dict`. Параметры модели берутся из `MODEL_PARAMS` ноутбука
    (`temperature`, `top_p`, `reasoning`), в `extra_body` всегда добавляется
    `usage={"include": True}`, чтобы OpenRouter вернул стоимость. Ретраи в
    клиенте отключены (`max_retries=0`): ошибка фиксируется в CSV и повторяется
    следующим `resume`-прогоном.
*   **`utils/rate_limit.py`** — `AsyncRateLimiter`: один процессный лимитер
    равномерно разносит вызовы (`15`/мин → интервал 4 с), а не отправляет их
    пачками.
*   **`utils/runner.py`** — асинхронный цикл оценки `run_evaluation_async`
    (синхронный фасад `run_evaluation` запрещён внутри работающего event loop).
    Схема: очередь задач → `MAX_CONCURRENCY` воркеров → очередь результатов →
    один writer-корутин, который последовательно дописывает CSV (без гонок за
    файл). Модели перемежаются в очереди, чтобы один медленный провайдер не занял
    все слоты. Оценка плана CPU-bound и выносится в `asyncio.to_thread`.
    Поддерживает `resume`, `dry_run`, `backfill_forced`, `model_params`,
    `max_tokens`, `request_timeout`, `max_calls_per_minute`, `max_concurrency`.
*   **`utils/reports.py`** — `failure_report` (первое упавшее действие и ложные
    предусловия для strict/forced) и `validate_gold_plans` (gold обязан давать
    все метрики `1.0` и `ForcedSteps = 0`).
*   **`utils/pricing.py`** — `fetch_openrouter_pricing`, `dataset_totals`,
    `estimate_full_run`: оценка полного прогона по средней стоимости вызова
    (`naive_*`), по токенам на шаг gold-плана (`scaled_*`) и по фактической
    стоимости смоука (`actual_full_*`).
*   **`diagnose_llm_results.py`** — CLI-диагностика: находит первое расхождение
    с gold-планом, ложные precondition-атомы и gold-действия с теми же
    аргументами, которые были бы применимы в этом состоянии.

Асинхронный runner:

*   ключ строки — `(model, variant, topology_id, config)`, один вызов на ключ;
*   строки с `call_status = "api_error"` не считаются готовыми и повторяются при
  `RESUME = True`; старые CSV без `call_status` интерпретируются по `api_error`;
*   `_ensure_csv_schema` добавляет новые колонки (включая forced-метрики) в
  старый CSV, `_compact_results` оставляет последнюю успешную строку на кейс, а
  если успеха ещё нет — последнюю неуспешную, `_backfill_forced_metrics`
  пересчитывает forced-метрики по сохранённым `raw_response_path` без повторного
  вызова модели;
*   сырые ответы пишутся в `output/<run>/raw/<safe_model>/<variant>__<topology>__<config>.txt`;
*   `summary.json` содержит scope, модели, варианты, число вызовов, ошибки,
  elapsed и средние метрики `by_model`.

Схема результата (`RESULT_COLUMNS`): строгие метрики
(`Executability`, `Completeness`, `Optimality`, `LengthRatio`, `GoalReached`,
`FailedAtStep/Action/Preconditions/Error`), forced-метрики
(`forced_valid_steps`, `ForcedExecutability`, `ForcedCompleteness`,
`ForcedOptimality`, `ForcedSteps`, `ForcedGoalReached`,
`ForcedFailedAtStep/Action/Preconditions/Error`, `ForcedErrorCategory/Severity`,
`ForcedErrorCounts`), API-поля (`call_status`, `api_error`, токены, reasoning/
cache-токены, `api_cost_usd`, `latency_sec`, `request_id`) и пути к артефактам.

Строгие и forced-метрики считаются **двумя независимыми прогонами одного плана
из начального состояния**:

*   strict останавливается на первом действии с ложными предусловиями, поэтому
  `Executability` — доля непрерывного валидного префикса, а не «доля верных
  действий»;
*   forced продолжает выполнение после **некритичных** ошибок, применяя
  объявленные эффекты действия. Критичные ошибки по-прежнему прерывают прогон.

Классификация ошибок (`_classify_precondition_failure`):

| Категория | Severity | Смысл |
|---|---|---|
| `mode_variant_mismatch` | non-critical | выбрано базовое действие вместо клона или другой клон; sibling-действие с тем же эффектом применимо в этом состоянии |
| `mode_argument_mismatch` | non-critical | статический факт отличается только mode/channel-аргументом |
| `static_requirement_missing` | non-critical | не хватает статического унарного requirement-флага |
| `ordering_violation` | critical | не выполнено динамическое предусловие: порядок шагов/предшественник/стадия |
| `invalid_transition` | critical | переход не объясняется ни mode-вариантом, ни статическим требованием |
| `parse_error`, `unknown_action`, `arg_count_mismatch`, `unknown_object`, `type_mismatch` | critical | структурная ошибка шага (тип/объект проверяются только при `validate_arguments=True`) |

`mapping.json` (или явный `metadata` с `transition_predicates`,
`requirement_predicates`, `completion_predicates`, `clone_groups`) уточняет
классификацию: какие предикаты считать переходными/статическими требованиями и
какие действия — клонами. От этого зависит severity и, значит, какие ошибки
forced-прогон прощает; strict-метрики от metadata не зависят. `validate_arguments`
по умолчанию выключен, чтобы сохранить историческое поведение строгих метрик.

---

## 6. Исправления стабильности expander / Fast Downward

### 6.1. `expand_types`: нормализация `:types`
Раньше в types-only режиме секция

```pddl
(:types phase task)
```

после добавления `ext_type_0 - task` превращалась в

```pddl
(:types phase task ext_type_0 - task)
```

то есть `phase` и `task` ошибочно становились подтипами `task`, а `task` — собственным родителем. Это ломало иерархию типов.

Теперь `_normalize_types` перестраивает плоский список в пары с явными родителями:

```pddl
(:types
  phase - object
  task - object
  ext_type_0 - task
  ...)
```

Дополнительно:
*   `_ensure_typing()` добавляет `:typing` в `:requirements`;
*   `_get_task_type()` определяет базовый тип по объявлению `next_task`;
*   `_insert_section()` вставляет `:types` / `:constants` в корректное место, а не жёстко в позицию 2.

### 6.2. `expand_actions`: несколько действий с `next_task`
Раньше клонировалось только **первое** найденное действие с `next_task` — `execute_worker_task`. Но в Producer-Consumer рёбра к `main_step_*` должно обходить `execute_main_and_reset`, у которого есть `(is_main ?m_next)`. В результате часть задач становилась нерешаемой.

Теперь алгоритм такой:
1.  Находятся **все** действия, использующие `next_task`.
2.  Клонировать можно только действие с единственным атомом `next_task` (иначе одна замена не покроет все атомы).
3.  Для каждого выбранного ребра `prev → next` проверяется совместимость действия по статическим литералам, зависящим от `?t_prev` / `?t_next` (`_edge_compatible`, `is_main` и т.п.). Динамические предикаты и кванторы считаются совместимыми.
4.  Рёбра распределяются по совместимым действиям с балансировкой нагрузки.
5.  `delta` клонов распределяются между реально используемыми действиями; каждое получает хотя бы один клон, если `delta` это позволяет.
6.  Если для ребра нет подходящего действия, оно остаётся обычным `next_task` — задача не становится нерешаемой.
7.  В `:init` рёбра из выбранных 20% заменяются на `(transition_mode prev next mode_X)`, а `clone_routes` заполняется для следующего этапа (предикатов).

### 6.3. `downward_utils`: коды возврата, timeout, изоляция
*   Fast Downward возвращает `0/1/2/3` — план найден, `10/11/12` — плана нет / поиск не завершён. Старый код `success = returncode in [0, 12]` считал «нет плана» успехом. Теперь успех только при `0/1/2/3` **и** наличии непустого `plan_file`.
*   Добавлен `timeout`; при `subprocess.TimeoutExpired` возвращается `success=False, timeout=True`, а не падение наружу. `TimeoutExpired.stdout/stderr` могут быть `bytes` даже при `text=True` — теперь они нормализуются в строку (иначе был `TypeError: can't concat str to bytes`).
*   Fast Downward пишет `output.sas`, `output` и другие файлы в cwd. Каждый запуск выполняется в собственной `tempfile.TemporaryDirectory(prefix='fd_run_')`, все пути делаются абсолютными — параллельная генерация больше не перезаписывает файлы друг друга.
*   **Opt-in fallback.** Константа `FALLBACK_MODE = 'eager_greedy([ff()])'`; `run_fast_downward(..., fallback_mode=...)` повторяет запуск, если основной режим не дал плана. Fallback включён в `process_task_folder`, V6-перерешке (`semantic_validate`) и в `semantic_mapper._ground_folder`. Результат помечается полями `fallback_used` и `primary`. Причина: на `experiment_graph/depth_6/node_branches_4_cross_sync_low` LAMA-first не укладывается в 300 с из-за взрыва landmark-графа (5.4k landmark'ов, 3.5M порядков), а FF-greedy находит тот же план из 1364 шагов за ~22 с.
*   **Оптимальный gold-планировщик.** `OPTIMAL_MODE = 'seq-opt-lmcut'`, `OPTIMAL_AXIOM_FALLBACK = 'astar(cea())'`, `run_optimal_planner(...)`. При `require_optimal=True` успех — только код `0` и непустой `plan_file`; коды `1/2/3` считаются ошибкой, а частичный план удаляется. Greedy-fallback не применяется. `_normalise_timeout` трактует `None`/`0`/отрицательное значение как «без таймаута».
*   **Инвалидация старых кэшей.** `expander_result.json` теперь хранит `planner_mode`; `_abstract_matches_planner(...)` пересобирает abstract-артефакты без отметки `optimal`/`seq-opt-lmcut`, чтобы старые LAMA-планы не попали в оптимальный датасет.
*   **V6 и неоптимальный LAMA.** `_semantic_ready(...)` больше не требует равенства длины независимой LAMA-перерешки: успешность перерешки обязательна, а `planner_length_mismatch` остаётся информационным. Иначе любой оптимальный gold-план инвалидировал бы semantic-кэш при resume.
*   **Циклические топологии.** Для `cycles_b20_battery_low` и `cycles_b20_loc_high` общий оптимальный A* практически недоказуем (200 задач, ветвление ~20). `CYCLIC_OPTIMAL_FALLBACKS = {...}` включает специальный режим:
    1. `LAMA-first` строит план;
    2. `cyclic_utils.lower_bound(...)` считает комбинаторную нижнюю оценку (battery: выполнения + обязательные перезарядки; location: выполнения + минимальные перемещения);
    3. если длина LAMA-плана равна нижней оценке — план оптимален, поле `optimal_proof = "lama-lower-bound"`;
    4. иначе `cyclic_utils.source_optimal_plan(...)` берёт исходный `gold_plan.txt`, заменяет `execute_task` на `execute_task_clone_k` для `transition_mode`-рёбер, проверяет план симулятором и требует совпадения с нижней оценкой; поле `optimal_proof = "source-lower-bound"`;
    5. если ни один путь не дал доказательства, задача падает, а неоптимальный план удаляется.
    Это покрывает все четыре версии сета: для `base`/`shuffled` оптимум 299/202, для `suboptimal` — 239/162, для detours — 299/202.
*   **`producer_consumer` (структурный оптимум).** Для `producer_consumer_b5_cycles3` общий оптимальный A* зависает: main-шаги сбрасывают worker-ветки, и `seq-opt-lmcut` перебирает миллионы состояний. `PRODUCER_CONSUMER_OPTIMAL = {"producer_consumer_b5_cycles3": "producer_consumer"}` включает модуль `producer_consumer_utils.py`:
    1. проверяется структура: один leaf на ветку, worker-рёбра не пересекают ветки, `step_0` не сбрасывается, у каждого main-шага есть `requires_cycle`, цель — один `task_completed`;
    2. для каждой ветки BFS считает `d(leaf)` — кратчайший worker-путь от `step_0` до leaf;
    3. по main-DAG ищется кратчайший путь из стартового узла в цель, где вход в `v` стоит `1 + d(branch(v))`; это точная нижняя оценка;
    4. план строится как worker-путь + `execute_main_and_reset` (или `_clone_k` для `transition_mode`-ребра) и проверяется ADL-симулятором, поддерживающим `forall/when`-сброс;
    5. принимается только план, у которого `len(plan) == lower_bound`; поле `optimal_proof = "producer-consumer-shortest-path"`. Иначе fallback: LAMA-first (проверка длины по той же оценке, `lama-lower-bound`), затем переписанный исходный план (`source-lower-bound`), иначе задача падает без файла плана.
    Ожидаемые оптимумы: `base`/`shuffled` 90, `suboptimal` 65, detours 90; они одинаковы для всех 27 конфигураций каждой версии. Проверено 108/108 задач (4 версии × 27 конфигураций) примерно за 0.5 с. В `expander_result.json` дополнительно пишутся `main_steps` и `worker_steps`.

### 6.4. Защитные проверки
В `expand_actions` / `expand_predicates` добавлены проверки на отсутствие `:predicates`, `:init`, `next_task`, пустой список рёбер и т.п. — вместо `AttributeError` печатается предупреждение и расширение пропускается.

### 6.5. Семантический слой: переход на пак
*   Убраны хардкод-словари и паттерны из `semantic_mapper.py` / `semantic_validate.py`; они перенесены в `packs/finance_banking_v1.json`.
*   Добавлены валидация пака (`validate_pack`), проверка regex и обязательных ключей.
*   `semantic_validate` получает `leak_patterns` и lint-правила из пака, а не из констант.
*   Добавлен batch-runner с `manifest.csv`, resume по `report.json`, `--workers`, `--only`, `--force`.
*   Добавлены `--verify-planner {none,sample,all}` и независимая перерешка themed-задачи в V6.

---

## 7. Проверка (результаты прогонов)

*   **1068 прогонов**: 267 репрезентативных входов × 4 конфигурации (`acts5`, `types7`, `preds8`, `combo`) — **0 отказов планировщика, 0 структурных ошибок**.
*   **88 граничных прогонов**: `acts1/2/3`, `types1/3`, `preds1/20`, `types+preds`, `acts+types`, `acts+preds`, `min=1/1/1` — **0 ошибок**.
*   **Оптимальный планировщик `seq-opt-lmcut`**: базовая и расширенная задачи имеют одинаковую оптимальную длину во всех **24** проверках (6 архитектур × 4 конфигурации).
*   **Тяжёлые задачи**: `experiment_graph/depth_6/node_branches_4` (1364 шага), `depth_5/node_branches_4`, `cycles branches_20_cyclic_battery_low`, `60_actions/branches_20` — все конфигурации проходят.
*   **Параллельный запуск**: два набора тестов одновременно после изоляции временных директорий — ошибок нет.

Проверялись семейства: Linear/Phases, Chain, Bottleneck, Mesh, Cycles linear, Location, Battery, Producer-Consumer, Graph/Tree (`depends_on`, `cross_sync`, `long_range`, depth 3–6).

Семантический слой: `python3 -m unittest discover -s tests -v` — **10/10 OK** (включая отсутствие утечек на `combo_max`, инъективность, структурную эквивалентность, сохранение длины плана и batch-runner).

Полный сквозной прогон «expander + семантика» по всем архитектурам из `data/planbench_data` **выполнен** — см. 7.1.

### 7.1. Сквозная валидация `expander + semantic` (2026-11-13)

Харнесс: `validation/pipeline_validation.py` (драйвер, P0–P5) + `validation/semantic_checks.py` (независимые P2/P3-проверки) + `validation/README.md`. Артефакты: `output/validation/{abstract,semantic,summary.csv,failures.json,summary.md}`.

Прогон `--level all --workers 6` по **244 инстансам** `data/planbench_data`:

*   **1400 прогонов**: 1150 уровня A (5 конфигураций × 244), 180 уровня B (10 граничных конфигураций × 18 инстансов, по 2 на семейство), 70 прогонов дополнительно помечены уровнем C (тяжёлые кейсы; конфигурации уже входят в A).
*   **P0: 0 отказов** — у всех 1400 прогонов `checks_passed = 6/6`, `status = ok`; исключений, таймаутов и «тихих» `success=True` без плана нет.
*   **P2: 0 замечаний** — round-trip всех имён, сохранение stage/branch/step/worker/dept-атрибутов, монотонность шагов и стадий внутри цепочек (включая сбросы producer-consumer), согласованность `*_clone_N ↔ mode_N ↔ handler_channel_pairs`.
*   **P3: 0 замечаний** — `ext_pred_*` попадают в правильный пул (requirement/background), объекты в `:init` сохраняются, предусловия клонов проверяют тот же объект, что и `:init`, висячих предикатов нет, арность базовых предикатов и иерархия/ретипизация `ext_type_*` сохранены.
*   **P4: 0 расхождений** — `rename_plan(abstract) == semantic gold_plan` и обратный `invert_mapping` пошагово восстанавливают абстрактный план; независимый LAMA-first в V6 находит план той же длины во всех 1400 случаях; `direct_plan_match`/`inverse_plan_match` = 100%.
*   **Оптимальность**: выборка 9 семейств × 5 конфигураций = **45/45 совпадений** оптимальной длины. Для доменов, где ADL-`forall/imply` компилируется в аксиомы (bottleneck/chain), `seq-opt-lmcut` отказывается работать («does not support axioms»), поэтому используется допустимая эвристика `astar(cea())` — 10 из 45 проверок.
*   **P4.5/P5**: повторная генерация с тем же seed/паком побайтово совпадает; `run(--workers 1)` и `run(--workers 3)` дают одинаковые файлы; resume не перезаписывает успешные артефакты; `--force` сохраняет содержимое; `manifest.csv` содержит `6/6` для всех строк.
*   **Утечки/lint**: 0 утечек абстрактных имён, 0 lint-предупреждений на 1400 прогонах.
*   **Тяжёлые кейсы**: `depth_6/node_branches_4` (1364 шага) и все `60_actions/branches_20` проходят; единственный проблемный вход — `depth_6/node_branches_4_cross_sync_low`, где LAMA-first превышает 300 с и срабатывает FF-greedy fallback (5 прогонов, план 1364 шага).
*   `tests/test_semantic_mapper.py`: **10/10 OK**.

Найденные и исправленные по ходу валидации баги: `TimeoutExpired` с `bytes` (6.3) и отсутствие fallback для LAMA-first на `cross_sync_low` (6.3). Других расхождений не обнаружено.

### 7.2. Сборка финального датасета (2026-11-14)

Прогон: `python3 benchmark_builder.py --workers 4 --verify-planner sample` (то же из ячейки 18 `main.ipynb`), `seed=42`, `pack=finance_banking_v1@1.0.0` (исторический прогон; актуальная версия пака — `2.0.0`), `planner_timeout=300`.

Артефакты: `output/benchmark/{abstract,semantic,manifest.csv,summary.json}`, 145 MB.

*   **Полнота матрицы**: `scope = full`, `topology_count = 35`, `config_count = 27`, `expected_tasks = selected_tasks = manifest_rows = 945`; по каждой конфигурации ровно 35 строк.
*   **Статусы**: `status = ok` у всех 945 задач, `expand_status = ok` и `semantic_status = ok` — без cached-строк, `failures = []`.
*   **Проверки**: `checks_passed = 6/6` во всех 945 папках; обязательные файлы (`domain.pddl`, `problem.pddl`, `gold_plan.txt` в abstract; + `mapping.json`, `report.json` в semantic) присутствуют и непусты — 0 пропусков.
*   **Длины планов**: `steps_abstract = steps_semantic` для каждой задачи, диапазон 6–340 шагов (совпадает с исходными `gold_plan.txt`); `inconsistent_plan_lengths` и `inconsistent_semantic_plan_lengths` пусты.
*   **Распределение по семействам** (исторический прогон; после замены `graph_d3_b4` → `graph_d3_b4_cross_sync_high` актуальные числа — linear 108, bottleneck 216, chain 216, mesh 108, graph 81, graph_sync 135, producer_consumer 27, cycles 54; сумма по-прежнему 945).
*   **Независимая перерешка (`--verify-planner sample`)**: 70 задач (2 конфигурации × 35 топологий), `planner_success = True`, длина плана планировщика совпадает с `steps_semantic`; таймаутов и fallback-запусков в финальном прогоне нет.
*   **Тесты**: `python3 -m unittest discover -s tests -v` — на момент прогона 17 тестов OK; актуальный набор — 129 тестов, 1 skip без готовых артефактов.

Датасет готов к прогону LLM-моделей.

### 7.3. Усложнённые наборы данных (2026-11-16)

Проверены три дополнительных корня `data/` (по 154 задачи в каждом; набор задач совпадает с базовым):

*   **`planbench_data_shuffled`** — домены байт-в-байт совпадают с базовыми, `gold_plan.txt` идентичны; отличается только порядок `:objects` и `:init` в `problem.pddl`.
*   **`planbench_data_suboptimal`** — добавлены альтернативные/шорткат-узлы и тупиковые деструкторы: 5 542 новых объекта, 12 653 новых факта, 6 794 новых `next_task`-ребра в 99 из 154 задач. Gold-планы короче базовых в 56 задачах (до −60 шагов); неисполняемые альтернативы остаются в `:init`, но не попадают в план.
*   **`planbench_data_suboptimal_config_3_2_3_4`** — добавлены обходные цепочки (`task_2 → task_2__ → task_3`); длины gold-планов совпадают с базовыми.

Исправления маппера, выявленные на этих данных:

*   выделение имён больше не зависит от порядка объявления `:objects` (проверено на обратном и циклическом порядке — 0 расхождений);
*   альтернативные узлы получают явные имена `..._step_N_alt_K` / `..._close_case_alt_K` вместо обрезанных коллизий вида `check_identit_2`;
*   для всех 945 базовых инстансов свежепостроенные маппинги совпали с уже лежащими в `output/benchmark/semantic/**/mapping.json` (0 расхождений), поэтому кэш датасета не инвалидирован.

Результаты:

*   **Probe 48 запусков** (8 архитектур × 2 конфигурации `a00_t00_p00` / `a15_t07_p08` × 3 корня): expander и semantic — `ok`, `checks = 6/6`, `unknown = 0`, `fallbacks = 0`, `steps_semantic = steps_source`.
*   **Полный прогон вариантов**: все 154 задачи × 3 корня × конфигурация `a15_t07_p08` = 462 ячейки. 461 задача — `ok`, `6/6`, P2/P3 = 0; единственный сбой — битый исходник `planbench_data_suboptimal_config_3_2_3_4/experiment_graph/depth_3/node_branches_4/problem.pddl` (0 байт, единственный пустой файл во всех `data/`). Пайплайн теперь обнаруживает это до записи артефактов и возвращает `invalid PDDL input (... problem.pddl ...)`, не создавая `()`.
*   **Исправления по итогам полного прогона**: (1) V6 больше не валит задачу при расхождении длины с неоптимальным `LAMA-first` — успешная перерешка обязательна, разница длин пишется как `planner_length_mismatch`; (2) P2.3 разрешает легальные шорткаты вперёд (`step 2 → 4`) и по-прежнему ловит обратный ход; (3) `process_task_folder` валидирует, что вход — `(define ...)`, до вызова планировщика.
*   **Полное перемешивание**: `shuffler.py` по всем 945 абстрактным задачам — `status = ok`, `mapping_stable = True` для всех.
*   **Перемешанный датасет сквозь пайплайн**: по одной задаче на каждую из 35 топологий (конфиг `a15_t07_p08`) — `6/6`, независимая перерешка планировщиком успешна, `unknown = 0`, P2/P3 = 0.
*   **Plausibility (база 945)**: 138 807 рёбер плана, 0 нарушений порядка стадий, 0 нарушений порядка шагов, 0 `unknown_*`, 0 расхождений длин.
*   **Plausibility (все валидные задачи вариантов)**: `_shuffled` — 154 задачи / 24 380 рёбер, `_suboptimal` — 154 / 20 596, `_config_3_2_3_4` — 153 / 24 360 (без битой задачи); во всех случаях 0 нарушений и 0 `unknown_*`.
*   **Читаемость планов**: для `linear`/`chain`/`mesh` порядок веток branch 1 — `application_intake → underwriting_review → disbursement`; в graph/cycles планы остаются в пределах одной стадии (`application_intake_case_retail_branch_*`); в producer-consumer — `operator_<role>_<verb>` с монотонным шагом; в suboptimal исполняются `..._<verb>_rework → ..._<verb>_rework`, а «выдача кредита» не может предшествовать «рассмотрению заявки» по построению проверки.
*   **Naming v2 (без чисел)**: пересканированы все 706 исходных `problem.pddl` из четырёх корней; в `mapping.objects` не осталось имён с цифрами, `fallbacks = 0`, максимальная длина имени — 83 (`MAX_NAME_LEN = 92`).

### 7.4. Мульти-версионная сборка (2026-11-16)

`benchmark_builder.py` собирает одну и ту же матрицу `35 × 27` для четырёх версий сета в одном запуске:

| id | источник | артефакты | задач |
|----|----------|-----------|-------|
| `base` | `data/planbench_data` | `output/benchmark` | 945 |
| `shuffled` | `data/planbench_data_shuffled` | `output/benchmark_variants/shuffled` | 945 |
| `suboptimal` | `data/planbench_data_suboptimal` | `output/benchmark_variants/suboptimal` | 945 |
| `suboptimal_config_3_2_3_4` | `data/planbench_data_suboptimal_config_3_2_3_4` | `output/benchmark_variants/suboptimal_config_3_2_3_4` | 945 |

*   **Smoke-тест `build_variants`**: четыре версии × топология `graph_d3_b2` (полные 27 конфигураций) — 108/108 `ok`, длины планов совпадают, P2/P3 = 0; каждый вариант получил свой `manifest.csv` / `summary.json`, общий `summary.json` записан, `failures = []`. Отдельный `limit=1`-прогон дал те же 4/4 `ok`.
*   **Пустой исходник**: в актуальном реестре все 35 топологий валидны во всех версиях, `excluded_topologies` пуст, `expected_tasks = 945`. Историческое исключение plain `graph_d3_b4` (918 задач) больше не применимо: эта топология не входит в 35.
*   **Полная проверка вариантов (секция 7.3)**: 461/462 задачи `ok`, 69 336 рёбер планов, 0 нарушений порядка стадий/шагов, 0 `unknown_*`, 0 цифр в именах, `fallbacks = 0`.
*   **Ноутбук**: раздел 6 собирает все версии через `build_variants`, затем независимо проверяет матрицу, файлы и P2/P3 по каждому `manifest.csv`; пример задачи печатается для каждой версии.
*   **CLI**: `python3 benchmark_builder.py --workers 4` (все версии), `--variants base,shuffled`, `--variants-root output/my_variants`; `--source-root` оставлен для одиночного legacy-прогона.
*   **Оптимальная перегенерация gold-планов (2026-11-17)**: `build_dataset` / `build_variants` / CLI получили `planner_mode` (`optimal` по умолчанию) и `--planner-timeout 0` (без лимита). Полный ночной прогон:
    ```bash
    python3 benchmark_builder.py --workers 4 \
        --planner-mode optimal --planner-timeout 0 --force --verify-planner none
    ```
    `--force` перегенерирует и abstract, и semantic. Старые abstract-кэши без `planner_mode` инвалидируются автоматически.
*   **Циклические топологии**: `cycles_b20_battery_low` и `cycles_b20_loc_high` не запускают общий оптимальный A* — для них работает LAMA + проверка по нижней оценке + исходный план как доказанный fallback (см. 6.3). В `expander_result.json` появляются `optimal_proof`, `lower_bound`, `lama_steps`, `source_steps`; старые кэши без `planner_mode` всё равно инвалидируются.
*   **`producer_consumer`**: `producer_consumer_b5_cycles3` тоже не идёт в общий A* — структурный решатель строит план по main-DAG и доказывает его оптимальность (см. 6.3), поэтому `--planner-timeout 0` для этой топологии больше не приводит к зависанию. В `expander_result.json` к тем же полям добавляются `main_steps` и `worker_steps`.
*   **Досборка `graph_d3_b4`**: историческая ячейка `main.ipynb` (копирование `problem.pddl` из `suboptimal`, проверка SHA-256, `planner_timeout=0`, запись в `output/benchmark_variants/recovered/...`). После замены топологии она не нужна: `graph_d3_b4_cross_sync_high` имеет валидные исходники во всех версиях.
*   **Пост-экспансионное перемешивание (2026-11-21)**: раньше `planbench_data_suboptimal*` приходили с перемешанными `:objects`/`:init`, но экспандер дописывал `transition_mode` и `ext_pred_*` сплошным блоком в конец `:init` (22 + 8 фактов на примере `bottleneck_low_20_b5/a15_t07_p08`). Теперь для `shuffled`, `suboptimal` и `suboptimal_config_3_2_3_4` включён флаг `shuffle`: фаза 1b перемешивает весь `:objects` и весь `:init` после экспансии. Проверено на копии инстанса: первый `transition_mode` оказался на позиции 6 из 277, после него остались `next_task`/`task_in_phase`/`depends_on`; структурная сигнатура и семантический маппинг не изменились, повторный запуск дал `shuffle_status = cached`.

### 7.5. Финальный смоук LLM (2026-11-28)

Ноутбук: `models_evalute.ipynb`. Каталог результатов: `output/final_progon/`
(`smoke_results.csv`, `smoke_summary.json`, `raw/<model>/...`,
`full_run_estimate.csv`).

**Дизайн смоука.** `RUN_SCOPE = "smoke"`, `VARIANTS = [suboptimal (shortcut),
suboptimal_config_3_2_3_4 (detour)]`, конфигурация `a05_t03_p04`, по четыре
топологии на вариант: `bottleneck_low_20_b5`, `cycles_b20_battery_low`,
`producer_consumer_b5_cycles3`, `graph_d5_b4_long_range_low`. Итого
6 моделей × 2 варианта × 4 задачи = **48 вызовов**, `0` API-ошибок.

**Модели и параметры финального смоука** (`MODELS`, `MODEL_PARAMS`):

| Модель | temperature | top_p | reasoning | max_tokens |
|---|---|---|---|---|
| `openai/gpt-6.1-sol` | default | default | `{"effort": "medium"}` | `None` |
| `openai/gpt-6-luna` | default | default | `{"effort": "medium"}` | `None` |
| `meta/muse-ember` | default | default | `{"effort": "medium"}` | `None` |
| `z-ai/glm-5.3-flash` | `1.0` | `0.95` | `{"effort": "low"}` (у Z.ai доступны low/high/max) | `None` |
| `deepseek/deepseek-v4.1-flash-1017` | `1.0` | `0.95` | `{"effort": "medium"}` | `None` |
| `nvidia/nemotron-3.5-lightning` | `1.0` | `0.95` | `{"effort": "medium"}` | `None` |

Общие параметры: `REQUEST_TIMEOUT = 900` с, `MAX_CALLS_PER_MINUTE = 15`,
`MAX_CONCURRENCY = 25`, `MAX_TOKENS = None`, `RESUME = True`,
`VALIDATE_ARGUMENTS = False`, `DRY_RUN = False`, клиент OpenRouter с
`max_retries = 0`; промпт — `PROMPT_TEMPLATE_NEW` (few-shot Gripper + Logistics,
ответ в `<plan>...</plan>`).

**Результаты смоука** (средние по 8 задачам на модель):

| Модель | Executability | ForcedExecutability | ForcedCompleteness | ForcedOptimality | ForcedSteps | Оценка полного прогона, $ |
|---|---:|---:|---:|---:|---:|---:|
| `openai/gpt-6.1-sol` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.00 | 165.11 |
| `meta/muse-ember` | 0.4070 | 1.0000 | 0.7500 | 0.6682 | 2.63 | 16.54 |
| `deepseek/deepseek-v4.1-flash-1017` | 0.2398 | 0.9659 | 0.7500 | 0.6588 | 11.00 | 20.76 |
| `z-ai/glm-5.3-flash` | 0.3209 | 0.6581 | 0.6250 | 0.5868 | 3.63 | 63.06 |
| `openai/gpt-6-luna` | 0.3023 | 0.6332 | 0.3750 | 0.2867 | 8.25 | 9.76 |
| `nvidia/nemotron-3.5-lightning` | 0.0580 | 0.1205 | 0.0000 | 0.0000 | 0.13 | 9.54 |

Главный вывод смоука: strict-метрика почти у всех моделей низкая из-за одной
неверной action-схемы в начале плана, а forced-метрика показывает, что
muse-ember и deepseek в основном выбирают правильный маршрут и ошибаются только
в mode/clone-обёртке. `gpt-6.1-sol` решает все 8 задач идеально.

**Полный прогон.** Запланирован на две версии (`suboptimal` +
`suboptimal_config_3_2_3_4`), все 945 задач каждой версии:
**1 890 задач на модель**, `1 890 × 6 = 11 340` вызовов. По фактической
стоимости смоука (`actual_full_cost_usd`) суммарная оценка — около **$285**
(диапазон оценок `naive`/`scaled`: ~$312 / ~$246). Для всех задач используются
gold-планы и `problem.pddl` **того же варианта**: в `suboptimal`/`detour` другие
длины и узлы `*_rework`/`*_alternate`, сравнивать с `base` нельзя.

В текущем рабочем списке `MODELS` ноутбука после смоука оставлены **5 моделей**:
`z-ai/glm-5.3-flash` исключён (параметры и результаты сохранены в истории).
Тогда полный прогон — `1 890 × 5 = 9 450` вызовов и около **$222** по той же
оценке. Если GLM вернуть в `MODELS`, действует вариант на 11 340 вызовов / ~$285.


---

## 8. Известный не-баг: неоптимальный `gold_plan.txt`

Кейс:

```
data/planbench_data_suboptimal/experiment_producer_consumer/branches_5_cycles_2
gold_plan.txt: 45 шагов
expanded:      40 шагов
```

Исходный `gold_plan.txt` неоптимален: повторный запуск LAMA-first на **базовой** (нерасширенной) задаче тоже даёт 40 шагов. Оптимальный планировщик подтверждает совпадение оптимальных длин. Это не ошибка expander'а.

---

## 9. Пример запуска (актуально)

Полный пайплайн «базовая задача → абстрактная → семантическая»:

```python
import os
from pddl_expander import process_task_folder
from semantic_mapper import apply_semantics_and_replan

BASE_DATA_DIR = "data/planbench_data/experiment_scenarios_3_phases/20_actions_in_phase/linear_without_semantic/branches_5"
ABSTRACT_ROOT = "output/abstract"
SEMANTIC_ROOT = "output/semantic"
FD_DIR = "downward"

EXPANSION_CONFIGS = [
    ("acts_5",    {"add_actions": 5,  "add_types": 0, "add_predicates": 0}),
    ("types_7",   {"add_actions": 0,  "add_types": 7, "add_predicates": 0}),
    ("preds_8",   {"add_actions": 0,  "add_types": 0, "add_predicates": 8}),
    ("combo_max", {"add_actions": 15, "add_types": 7, "add_predicates": 8}),
]

for suffix, config in EXPANSION_CONFIGS:
    process_task_folder(
        input_folder=BASE_DATA_DIR,
        output_folder=ABSTRACT_ROOT,
        targets=config,
        planner_dir=FD_DIR,
        suffix=suffix,
        debug=False,
        planner_timeout=300,
    )
    apply_semantics_and_replan(
        folder_path=os.path.join(ABSTRACT_ROOT, suffix),
        output_path=os.path.join(SEMANTIC_ROOT, suffix),
        planner_dir=FD_DIR,
        verify_planner=True,
    )
```

Пакетная обработка уже сгенерированного дерева:

```bash
python3 semantic_mapper.py \
  --abstract-root output/abstract \
  --output-root output/semantic \
  --workers 4 \
  --verify-planner sample
```

---

## 10. Что дальше
*   Сквозная проверка пайплайна по `spec/changes/full_pipeline_validation.md` **выполнена** (см. 7.1): 1400 прогонов, 0 провалов P0–P4, 45/45 оптимальных проверок. При изменениях кода/пака повторять:
    ```bash
    python3 validation/pipeline_validation.py --level all --workers 6          # полный прогон
    python3 validation/pipeline_validation.py --level all --reuse --workers 6  # только переоценка готовых артефактов
    ```
*   Финальный датасет **собран** (см. 7.2): 35 топологий × 27 конфигураций = 945 задач, все `ok`/`6/6`. Для **оптимальных** gold-планов пересборка:
    ```bash
    python3 benchmark_builder.py --workers 4 \
        --planner-mode optimal --planner-timeout 0 --force --verify-planner none
    python3 benchmark_builder.py --workers 2 --only graph_d5_b4 --limit 27 \
        --planner-mode optimal --force                               # точечный срез
    ```
    После замены `graph_d3_b4` → `graph_d3_b4_cross_sync_high` все 35 топологий валидны во всех версиях; досборка `recovered/` больше не требуется. Ожидаемая матрица — 4 × 945 = 3 780 задач.
*   Финальный смоук LLM **выполнен** (см. 7.5): 6 моделей × 2 версии × 4 задачи,
    48 вызовов, 0 API-ошибок. Следующий шаг — полный прогон по двум версиям
    (`suboptimal` + `suboptimal_config_3_2_3_4`), 1 890 задач на модель:
    ```python
    # models_evalute.ipynb
    RUN_SCOPE = "all"
    VARIANTS = [
        {"id": "suboptimal", "kind": "shortcut"},
        {"id": "suboptimal_config_3_2_3_4", "kind": "detour"},
    ]
    MAX_CALLS_PER_MINUTE = 15   # 15 вызовов/мин, 4 с между вызовами
    MAX_CONCURRENCY = 25
    RESUME = True
    ```
    Результаты: `output/final_progon/full_results.csv` и `full_summary.json`,
    сырые ответы — `output/final_progon/raw/<model>/`. Оценка стоимости полного
    прогона (~$222 для текущих 5 моделей, ~$285 с возвращённым GLM) — в
    `full_run_estimate.csv`.
    Вход модели — `semantic/<topology_id>/<config>/{domain.pddl,problem.pddl}`
    выбранной версии, эталон — `gold_plan.txt` **того же варианта**.
*   Для интерпретации результатов использовать пару strict + forced: strict
    (`Executability`/`Completeness`/`Optimality`) показывает исполняемость
    плана как есть, forced — насколько модель поняла маршрут, если простить
    неверный mode/clone-вариант и отсутствующий статический requirement.
    `ForcedErrorCounts` даёт разбивку по категориям, `failure_report` — первые
    упавшие действия и ложные предусловия.

*   При добавлении новых архитектур проверять, что в них есть действие с единственным `next_task`; иначе `expand_actions` корректно пропустит расширение с предупреждением.
*   Для новых тяжёлых топологий использовать `planner_timeout` (`0` — без лимита). В режиме `planner_mode='optimal'` greedy-fallback отключён: если оптимальный поиск не завершился, задача честно помечается ошибкой, а не получает неоптимальный план. Для доменов с аксиомами использовать `astar(cea())`, а не `seq-opt-lmcut`.
*   Новые правила именования/лексику добавлять в пак, а не в код; после правки пака поднимать `version` и прогонять `tests/test_semantic_mapper.py`.
