# КОНТЕКСТ ПРОЕКТА ДЛЯ НОВОЙ СЕССИИ

## 1. Цель проекта
Мы разрабатываем бенчмарк (набор данных из ~1000 PDDL-задач) для оценки способностей LLM-агентов к логическому планированию (reasoning) в **финансовой/банковской бизнес-среде**. 
Главная проблема существующих бенчмарков: при попытке усложнить задачу они либо переполняют контекст LLM мусором, либо провоцируют «деградацию домена» (LLM читерит, удаляя сложные условия). 

Наш подход: мы берем минималистичные графы различных топологий (Linear, Bottleneck, Chain, Mesh и т.д.) и **процедурно раздуваем их структурную сложность**, строго сохраняя при этом изначальную длину эталонного плана.

## 2. Текущая архитектура пайплайна (Что уже сделано)
Пайплайн разбит на модули:

*   **`pddl_parser.py`** — парсинг PDDL в AST (LISP-дерево) и обратная сериализация. Парсер вынесен из `pddl_expander.py` в отдельный файл.
*   **`pddl_expander.py`** — ядро генерации: применяет трансформации к AST и собирает обратно в отформатированный PDDL.
*   **`downward_utils.py`** — обёртка над Fast Downward (`run_fast_downward`), изолированный запуск планировщика.
*   **`semantic_mapper.py`** — семантическое заземление абстрактных имён в банковскую терминологию.

Для верификации планов интегрирован `run_fast_downward` (A* с эвристикой LAMA-first).

Мы расширяем 3 вектора сложности по **Правилу 80/20** (чтобы не забить контекст LLM, усложнения касаются только 20% узлов графа):

*   **Расширение действий (Actions Routing):**
    Мы не плодим предикаты `next_task`. Вместо этого мы создаем объекты-ключи (`mode_0`, `mode_1`...) и один предикат `transition_mode`. 80% шагов выполняются базовым действием. Оставшиеся 20% (выбираются случайно) заменяются в `:init` на `transition_mode` и требуют применения **специализированных действий-клонов**. Клон создаётся для каждого действия, которое реально может обойти выбранное ребро (см. раздел 6.2), а моды распределяются между клонами Round-Robin.
*   **Расширение типов (Subtyping Polymorphism):**
    Мы генерируем **строгое бинарное дерево** наследования (например, `ext_type_1 - ext_type_0`, а `ext_type_0 - task`). 20% объектов меняют свой базовый тип на эти глубокие подтипы. LLM должна понять полиморфизм (что подтип всё еще удовлетворяет требованиям базового типа).
*   **Расширение предикатов (Унарные свойства):**
    Унарные предикаты (вида `ext_pred_1(?x)`) распределяются между клонами действий по **Нормальному (Гауссову) закону**. По краям колокола клоны остаются простыми, а в центре появляются "боссы" — действия, требующие проверки сразу 3-4 свойств. Если клонов нет (абляционный тест), предикаты вешаются на 20% тасок как "отвлекающий мусор".

## 3. Масштаб бенчмарка
Мы отфильтровали 35 самых информативных базовых топологий. Для каждой мы генерируем 26 комбинаций сложности (абляционная сетка: от `+0/+0/+0` до `+15 acts/+7 types/+8 preds`). Итого: **910 уникальных задач**.

---

## 4. Семантическое заземление (Semantic Grounding)
Реализовано в `semantic_mapper.py`.

Абстрактные имена (`execute_task_clone_2`, `ext_pred_4`, `ext_type_1`, `phase_1_branch_2_task_3`) заменяются на терминологию из **финансовой сферы (банкинг, кредитование, комплаенс)**.

Что есть в маппере:
1.  **Словари подмен с приоритетом:** `BASE_MAPPING` для базовых сущностей и списки `SEMANTIC_TYPES`, `SEMANTIC_PREDICATES`, `SEMANTIC_ACTIONS`, `SEMANTIC_MODES`, `SEMANTIC_TASK_NAMES` — по 30 элементов, с запасом под максимальную конфигурацию.
2.  **Логическая консистентность:** маппинг идёт по AST, поэтому `ext_pred_0` заменяется одновременно в домене (`:predicates`, `:precondition`) и в проблеме (`:init`).
3.  **Точка входа:** `apply_semantics_and_replan(folder_path, output_path, planner_dir='downward', seed=42)` — читает сгенерированные PDDL-файлы, применяет семантику, пересобирает план.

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
)
```

### 5.3. `downward_utils.py`

```python
run_fast_downward(
    domain_file, problem_file, plan_file='sas_plan',
    mode='lama-first', planner_dir='downward', timeout=300,
)
```

Возвращает словарь `{success, plan_content, steps, stdout, stderr}` (+ `timeout=True` при превышении лимита).

### 5.4. `semantic_mapper.py`
Словари банковской терминологии, класс `SemanticMapper`, функция `apply_semantics_and_replan`. Импортирует `parse_pddl` / `unparse_pddl` из `pddl_parser`.

---

## 6. Исправления стабильности (последняя сессия)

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
*   Добавлен `timeout`; при `subprocess.TimeoutExpired` возвращается `success=False, timeout=True`, а не падение наружу.
*   Fast Downward пишет `output.sas`, `output` и другие файлы в cwd. Каждый запуск выполняется в собственной `tempfile.TemporaryDirectory(prefix='fd_run_')`, все пути делаются абсолютными — параллельная генерация больше не перезаписывает файлы друг друга.

### 6.4. Защитные проверки
В `expand_actions` / `expand_predicates` добавлены проверки на отсутствие `:predicates`, `:init`, `next_task`, пустой список рёбер и т.п. — вместо `AttributeError` печатается предупреждение и расширение пропускается.

---

## 7. Проверка (результаты прогонов)

*   **1068 прогонов**: 267 репрезентативных входов × 4 конфигурации (`acts5`, `types7`, `preds8`, `combo`) — **0 отказов планировщика, 0 структурных ошибок**.
*   **88 граничных прогонов**: `acts1/2/3`, `types1/3`, `preds1/20`, `types+preds`, `acts+types`, `acts+preds`, `min=1/1/1` — **0 ошибок**.
*   **Оптимальный планировщик `seq-opt-lmcut`**: базовая и расширенная задачи имеют одинаковую оптимальную длину во всех **24** проверках (6 архитектур × 4 конфигурации).
*   **Тяжёлые задачи**: `experiment_graph/depth_6/node_branches_4` (1364 шага), `depth_5/node_branches_4`, `cycles branches_20_cyclic_battery_low`, `60_actions/branches_20` — все конфигурации проходят.
*   **Параллельный запуск**: два набора тестов одновременно после изоляции временных директорий — ошибок нет.

Проверялись семейства: Linear/Phases, Chain, Bottleneck, Mesh, Cycles linear, Location, Battery, Producer-Consumer, Graph/Tree (`depends_on`, `cross_sync`, `long_range`, depth 3–6).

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

```python
import os
from pddl_expander import process_task_folder

BASE_DATA_DIR = "data/planbench_data/experiment_scenarios_3_phases/20_actions_in_phase/linear_without_semantic/branches_5"
OUTPUT_DATA_DIR = "output/explaned"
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
        output_folder=OUTPUT_DATA_DIR,
        targets=config,
        planner_dir=FD_DIR,
        suffix=suffix,
        debug=False,
        planner_timeout=300,
    )
```

---

## 10. Что дальше
*   Семантический маппер уже реализован; при доработке следить, чтобы замены шли по AST и не рассинхронизировали домен/проблему/план.
*   При добавлении новых архитектур проверять, что в них есть действие с единственным `next_task`; иначе `expand_actions` корректно пропустит расширение с предупреждением.
*   Для новых тяжёлых топологий использовать `planner_timeout`, чтобы генерация не зависала.
