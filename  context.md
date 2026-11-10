# КОНТЕКСТ ПРОЕКТА ДЛЯ НОВОЙ СЕССИИ

## 1. Цель проекта
Мы разрабатываем бенчмарк (набор данных из ~1000 PDDL-задач) для оценки способностей LLM-агентов к логическому планированию (reasoning) в **финансовой/банковской бизнес-среде**. 
Главная проблема существующих бенчмарков: при попытке усложнить задачу они либо переполняют контекст LLM мусором, либо провоцируют «деградацию домена» (LLM читерит, удаляя сложные условия). 

Наш подход: мы берем минималистичные графы различных топологий (Linear, Bottleneck, Chain, Mesh и т.д.) и **процедурно раздуваем их структурную сложность**, строго сохраняя при этом изначальную длину эталонного плана.

## 2. Текущая архитектура пайплайна (Что уже сделано)
У нас написан скрипт `pddl_expander.py`, который выступает ядром генерации. Он парсит PDDL в AST (LISP-дерево), применяет трансформации и собирает обратно в красиво отформатированный код. Для верификации планов интегрирован `run_fast_downward` (A* с эвристикой LAMA-first).

Мы расширяем 3 вектора сложности по **Правилу 80/20** (чтобы не забить контекст LLM, усложнения касаются только 20% узлов графа):

*   **Расширение действий (Actions Routing):**
    Мы не плодим предикаты `next_task`. Вместо этого мы создаем объекты-ключи (`mode_0`, `mode_1`...) и один предикат `transition_mode`. 80% шагов выполняются базовым действием. Оставшиеся 20% (выбираются случайно) заменяются в `:init` на `transition_mode` и требуют применения **специализированных действий-клонов** (Round-Robin распределение).
*   **Расширение типов (Subtyping Polymorphism):**
    Мы генерируем **строгое бинарное дерево** наследования (например, `ext_type_1 - ext_type_0`, а `ext_type_0 - task`). 20% объектов меняют свой базовый тип на эти глубокие подтипы. LLM должна понять полиморфизм (что подтип всё еще удовлетворяет требованиям базового типа).
*   **Расширение предикатов (Унарные свойства):**
    Унарные предикаты (вида `ext_pred_1(?x)`) распределяются между клонами действий по **Нормальному (Гауссову) закону**. По краям колокола клоны остаются простыми, а в центре появляются "боссы" — действия, требующие проверки сразу 3-4 свойств. Если клонов нет (абляционный тест), предикаты вешаются на 20% тасок как "отвлекающий мусор".

## 3. Масштаб бенчмарка
Мы отфильтровали 35 самых информативных базовых топологий. Для каждой мы генерируем 26 комбинаций сложности (абляционная сетка: от `+0/+0/+0` до `+15 acts/+7 types/+8 preds`). Итого: **910 уникальных задач**.

---

## 4. Следующая задача: Семантическое заземление (Semantic Grounding)
Сейчас наш генератор выдает структурно идеальные, но абстрактные имена: `execute_task_clone_2`, `ext_pred_4`, `ext_type_1`, `phase_1_branch_2_task_3`. 

**Цель:** Написать новый Python-скрипт (семантический маппер), который заменит эту абстракцию на терминологию из **финансовой сферы (банкинг, кредитование, комплаенс)**.

**Требования к мапперу:**
1.  **Осмысленные имена тасок:** Базовые таски должны получить связные имена (например, `verify_income`, `check_credit_history`, `approve_loan`).
2.  **Словари подмен с приоритетом:** Нам нужны упорядоченные словари (списки) для Действий, Типов и Предикатов. Размер словарей должен с запасом покрывать максимальную конфигурацию (не менее 25 элементов в каждом словаре).
    *   *Пример предикатов:* `is_vip_client`, `requires_manager_approval`, `aml_check_passed`...
    *   *Пример типов:* `financial_document`, `risk_assessment_form`...
3.  **Логическая консистентность:** Маппинг должен сохранять AST-структуру. То есть, если `ext_pred_0` везде заменяется на `requires_audit`, он должен замениться и в домене (`:predicates`, `:precondition`), и в проблеме (`:init`).
4.  Маппер должен принимать на вход наши "сгенерированные" PDDL-файлы с абстракциями и выдавать PDDL-файлы с бизнес-семантикой.

*** 

Вот текущая реализация файлов:

```
import os
import copy
import random
import re
from downward_utils import run_fast_downward


# ==========================================
# 1. AST Парсер
# ==========================================
def strip_comments(text):
    return re.sub(r';.*$', '', text, flags=re.MULTILINE)

def parse_pddl(pddl_str):
    pddl_str = strip_comments(pddl_str)
    tokens = pddl_str.replace('(', ' ( ').replace(')', ' ) ').split()
    
    def parse_tokens(tokens):
        if not tokens:
            raise SyntaxError('Unexpected EOF')
        token = tokens.pop(0)
        if token == '(':
            lst = []
            while tokens[0] != ')':
                lst.append(parse_tokens(tokens))
            tokens.pop(0) 
            return lst
        elif token == ')':
            raise SyntaxError('Unexpected )')
        else:
            return token
            
    ast = []
    while tokens:
        ast.append(parse_tokens(tokens))
    return ast[0] if len(ast) == 1 else ast

def unparse_pddl(ast, level=0):
    if isinstance(ast, list):
        if not ast: return "()"
        header = ast[0]
        
        # Форматирование для (define ...)
        if isinstance(header, str) and header == 'define':
            inner = "".join(unparse_pddl(x, level+1) for x in ast[1:])
            return f"(define {inner}\n)"
            
        elif isinstance(header, str) and header.startswith(':'):
            indent = '  ' * level
            
            # Умный перенос для списков с типами (чтобы не было каши)
            if header in [':objects', ':types', ':constants']:
                res = f"\n{indent}({header}"
                sub_indent = '\n' + '  ' * (level + 1)
                i = 1
                current_line = []
                while i < len(ast):
                    if ast[i] == '-':
                        res += sub_indent + " ".join(current_line) + f" - {ast[i+1]}"
                        current_line = []
                        i += 2
                    else:
                        current_line.append(str(ast[i]))
                        i += 1
                if current_line:
                    res += sub_indent + " ".join(current_line)
                res += ")"
                return res
                
            # Каждое условие/факт с новой строки
            elif header in [':init', ':predicates']:
                res = f"\n{indent}({header}"
                sub_indent = '\n' + '  ' * (level + 1)
                for item in ast[1:]:
                    res += sub_indent + unparse_pddl(item, level+1).lstrip('\n ')
                res += ")"
                return res
                
            # Красивое форматирование действий
            elif header == ':action':
                res = f"\n{indent}({header} {ast[1]}"
                sub_indent = '\n' + '  ' * (level + 1)
                i = 2
                while i < len(ast):
                    res += sub_indent + f"{ast[i]} {unparse_pddl(ast[i+1], level+2).lstrip('\n ')}"
                    i += 2
                res += ")"
                return res
                
            else:
                inner = " ".join(unparse_pddl(x, level+1).lstrip('\n ') for x in ast[1:])
                return f"\n{indent}({header} {inner})"
        else:
            inner = " ".join(unparse_pddl(x, level) for x in ast)
            return f"({inner})"
    else:
        return str(ast)

def replace_pred_in_ast(ast, old_name, new_name, extra_arg=None):
    """Рекурсивно ищет предикат old_name и меняет его на new_name + extra_arg"""
    if isinstance(ast, list):
        if len(ast) > 0 and ast[0] == old_name:
            ast[0] = new_name
            if extra_arg:
                ast.append(extra_arg)
        else:
            for item in ast:
                replace_pred_in_ast(item, old_name, new_name, extra_arg)

def add_to_precondition(action_ast, new_cond):
        if ':precondition' not in action_ast:
            action_ast.extend([':precondition', ['and', new_cond]])
            return
        idx = action_ast.index(':precondition')
        precond = action_ast[idx+1]
        if not precond:
            action_ast[idx+1] = ['and', new_cond]
        elif precond[0] == 'and':
            precond.append(new_cond)
        else:
            action_ast[idx+1] = ['and', precond, new_cond]
        
# ==========================================
# 2. Логика расширения (Expander)
# ==========================================
class PDDLExpander:
    def __init__(self, domain_ast, problem_ast, targets, debug=False, main_seed=42):
        self.domain = copy.deepcopy(domain_ast)
        self.problem = copy.deepcopy(problem_ast)
        self.targets = targets
        self.debug = debug
        self.main_seed = main_seed
        self.clone_routes = {}

    def _get_section(self, ast, name):
        for item in ast[1:]:
            if isinstance(item, list) and item and item[0] == name:
                return item
        return None
        
    def expand_types(self):
        delta = self.targets.get('add_types', 0)
        if delta <= 0: return

        # Локальный генератор случайных чисел со смещенным сидом
        rng = random.Random(self.main_seed + 11)

        # ==========================================
        # 1. Генерируем бинарное дерево типов
        # ==========================================
        new_types = [f"ext_type_{i}" for i in range(delta)]
        
        types_sec = self._get_section(self.domain, ':types')
        if not types_sec:
            types_sec = [':types']
            self.domain.insert(2, types_sec)
            
        for i, nt in enumerate(new_types):
            # Строгая формула бинарного дерева:
            parent_idx = (i - 1) // 2
            if parent_idx < 0:
                parent = 'task' # Корень дерева наследуется от task
            else:
                parent = new_types[parent_idx]
                
            types_sec.extend([nt, '-', parent])
            
        if self.debug:
            print(f"  [Дебаг] Создано бинарное дерево типов: {new_types}")

        # ==========================================
        # 2. Парсим объекты из проблемы
        # ==========================================
        obj_sec = self._get_section(self.problem, ':objects')
        if not obj_sec: return

        # Читаем PDDL-список в словарь {объект: тип}
        obj_mapping = {}
        current_objs = []
        i = 1
        while i < len(obj_sec):
            if obj_sec[i] == '-':
                if i + 1 < len(obj_sec):
                    t = obj_sec[i+1]
                    for obj in current_objs:
                        obj_mapping[obj] = t
                    current_objs = []
                    i += 2
                    continue
            else:
                current_objs.append(obj_sec[i])
            i += 1
            
        # Объекты без явного типа (в конце списка) получают тип object
        for obj in current_objs:
            obj_mapping[obj] = 'object'

        # ==========================================
        # 3. Выбираем 20% тасок
        # ==========================================
        task_objs = [obj for obj, t in obj_mapping.items() if t == 'task']
        if not task_objs: return
        
        num_to_replace = max(1, int(len(task_objs) * 0.2))
        tasks_to_replace = rng.sample(task_objs, num_to_replace)

        # ==========================================
        # 4. Равномерно раздаем типы (Round-Robin)
        # ==========================================
        type_stats = {t: 0 for t in new_types}
        for i, task in enumerate(tasks_to_replace):
            t = new_types[i % len(new_types)]
            obj_mapping[task] = t
            type_stats[t] += 1
            
        if self.debug:
            print(f"  [Дебаг] Распределение типов по таскам: {type_stats}")

        # ==========================================
        # 5. Собираем секцию :objects обратно
        # ==========================================
        by_type = {}
        for obj, t in obj_mapping.items():
            by_type.setdefault(t, []).append(obj)
            
        new_obj_sec = [':objects']
        for t, objs in by_type.items():
            new_obj_sec.extend(objs)
            new_obj_sec.extend(['-', t])
            
        # Обновляем AST проблемы
        for idx, item in enumerate(self.problem):
            if isinstance(item, list) and item and item[0] == ':objects':
                self.problem[idx] = new_obj_sec
                break

    def expand_predicates(self):
        delta = self.targets.get('add_predicates', 0)
        if delta <= 0: return

        rng = random.Random(self.main_seed + 22)
        
        # 1. Находим базовый тип таски
        pred_sec = self._get_section(self.domain, ':predicates')
        next_task_def = next((p for p in pred_sec[1:] if isinstance(p, list) and p[0] == 'next_task'), None)
        task_type = 'object'
        if next_task_def and len(next_task_def) >= 4 and next_task_def[2] == '-':
            task_type = next_task_def[3]

        init_sec = self._get_section(self.problem, ':init')

        # Смотрим, есть ли активные маршруты клонов
        active_clones = [c for c, tasks in getattr(self, 'clone_routes', {}).items() if tasks]

        # ==========================================
        # СЦЕНАРИЙ А: Есть клоны (Нормальное распределение)
        # ==========================================
        if active_clones:
            n_clones = len(active_clones)
            mu = (n_clones - 1) / 2.0
            sigma = n_clones / 6.0 if n_clones > 1 else 1.0 

            clone_pred_stats = {c: 0 for c in active_clones}

            for i in range(delta):
                if n_clones == 1:
                    idx = 0
                else:
                    # Генерируем индекс по Гауссу
                    while True:
                        idx = int(round(rng.gauss(mu, sigma)))
                        if 0 <= idx < n_clones:
                            break
                
                chosen_clone = active_clones[idx]
                clone_pred_stats[chosen_clone] += 1
                pred_name = f"ext_pred_{i}"
                
                # А. Объявляем в домене
                pred_sec.append([pred_name, '?x', '-', task_type])
                
                # Б. Вешаем в precondition клона
                clone_ast = next((item for item in self.domain if isinstance(item, list) and item[0] == ':action' and item[1] == chosen_clone), None)
                if clone_ast:
                    def find_t_prev(ast):
                        if isinstance(ast, list):
                            if len(ast) > 0 and ast[0] == 'transition_mode':
                                return ast[1]
                            for item in ast:
                                res = find_t_prev(item)
                                if res: return res
                        return None
                    t_prev_var = find_t_prev(clone_ast) or '?x'
                    add_to_precondition(clone_ast, [pred_name, t_prev_var])
                
                # В. Раздаем в :init таскам этого клона
                for t_prev, t_next in self.clone_routes[chosen_clone]:
                    init_sec.append([pred_name, t_prev])
                    
            if self.debug:
                print(f"  [Дебаг] Предикаты по клонам (Гаусс): {clone_pred_stats}")

        # ==========================================
        # СЦЕНАРИЙ Б: Клонов нет (Предикаты-пустышки)
        # ==========================================
        else:
            next_task_facts = [item for item in init_sec[1:] if isinstance(item, list) and item[0] == 'next_task']
            if not next_task_facts: return
            
            num_to_replace = max(1, int(len(next_task_facts) * 0.2))
            sampled_facts = rng.sample(next_task_facts, num_to_replace)
            
            task_pred_stats = {fact[1]: 0 for fact in sampled_facts}
            
            for i in range(delta):
                pred_name = f"ext_pred_{i}"
                pred_sec.append([pred_name, '?x', '-', task_type])
                
                # Просто кидаем пустышку на случайную таску из выбранных 20%
                chosen_fact = rng.choice(sampled_facts)
                chosen_task = chosen_fact[1]
                
                init_sec.append([pred_name, chosen_task])
                task_pred_stats[chosen_task] += 1
                
            if self.debug:
                print(f"  [Дебаг] Предикаты-пустышки по таскам (без действий-клонов): {task_pred_stats}")

    def expand_actions(self):
        delta = self.targets.get('add_actions', 0)
        if delta <= 0: return

        # 1. Ищем, как описан next_task в домене, чтобы узнать типы аргументов
        pred_sec = self._get_section(self.domain, ':predicates')
        next_task_def = next((p for p in pred_sec[1:] if isinstance(p, list) and p[0] == 'next_task'), None)
        
        if not next_task_def:
            print("Warning: Предикат next_task не найден! Расширение действий пропущено.")
            return

        # Достаем тип таски (например, task) из (next_task ?t1 - task ?t2 - task)
        task_type = 'object'
        if len(next_task_def) >= 4 and next_task_def[2] == '-':
            task_type = next_task_def[3]

        # 2. Добавляем type_mode в :types
        types_sec = self._get_section(self.domain, ':types')
        if not types_sec:
            types_sec = [':types']
            self.domain.insert(2, types_sec)
        types_sec.extend(['type_mode', '-', 'object'])

        # 3. Добавляем transition_mode в :predicates
        pred_sec.append(['transition_mode', '?t1', '-', task_type, '?t2', '-', task_type, '?m', '-', 'type_mode'])

        # 4. Добавляем mode_X в :constants
        const_sec = self._get_section(self.domain, ':constants')
        if not const_sec:
            const_sec = [':constants']
            # Вставляем после :types (или 2 индексом)
            idx = 2
            for i, sec in enumerate(self.domain):
                if isinstance(sec, list) and sec[0] in [':requirements', ':types']:
                    idx = i + 1
            self.domain.insert(idx, const_sec)
        
        modes = [f"mode_{i}" for i in range(delta)]
        const_sec.extend(modes + ['-', 'type_mode'])

        # 5. Ищем базовые действия, которые используют next_task (наше 80% действие)
        actions = [(i, item) for i, item in enumerate(self.domain) if isinstance(item, list) and item and item[0] == ':action']
        main_actions = []
        for i, act in actions:
            if "'next_task'" in str(act):  # Быстрая проверка на наличие предиката
                main_actions.append(act)

        if not main_actions:
            return

        # Возьмем первое найденное действие как основное (например, execute_task)
        orig_act = main_actions[0]
        act_name = orig_act[1]
        
        # 6. Генерируем клоны
        new_actions = []
        for i in range(delta):
            clone_ast = copy.deepcopy(orig_act)
            clone_ast[1] = f"{act_name}_clone_{i}"
            
            # МАГИЯ ЗДЕСЬ: заменяем next_task на transition_mode + mode_i
            precond_idx = clone_ast.index(':precondition')
            replace_pred_in_ast(clone_ast[precond_idx+1], 'next_task', 'transition_mode', f'mode_{i}')
            
            new_actions.append(clone_ast)

        # Добавляем клоны в домен
        self.domain.extend(new_actions)

        # 7. Модифицируем :init в проблеме (Разделяем 80/20)    
        init_sec = self._get_section(self.problem, ':init')
        next_task_facts = [item for item in init_sec[1:] if isinstance(item, list) and item[0] == 'next_task']
        
        # Считаем 20%
        num_to_replace = max(1, int(len(next_task_facts) * 0.2))
        
        # Выбираем случайные факты для переназначения клонам
        rng = random.Random(self.main_seed)
        facts_to_replace = rng.sample(next_task_facts, num_to_replace)

        # Инициализируем хранилище маршрутов для следующего этапа (предикатов)
        for i in range(delta):
            self.clone_routes[f"{act_name}_clone_{i}"] = [] 

        # Равномерно распределяем моды по выбранным фактам (Round-Robin)
        mode_stats = {m: 0 for m in modes}
        for i, fact in enumerate(facts_to_replace):
            # Удаляем оригинальный (next_task A B) -> Базовое действие больше не сработает!
            init_sec.remove(fact)
            
            # Выбираем mode строго по очереди
            m = modes[i % len(modes)]
            clone_name = f"{act_name}_clone_{i % len(modes)}" # Узнаем имя клона

            # Добавляем (transition_mode A B mode_X) -> Сработает только клон!
            init_sec.append(['transition_mode', fact[1], fact[2], m])
            
            mode_stats[m] += 1

            self.clone_routes[clone_name].append((fact[1], fact[2]))

        if self.debug:
            print(f"  [Дебаг] Распределение клонов по уникальным ребрам графа (в :init): {mode_stats}")
    
    def process(self):
        self.expand_actions()
        self.expand_types()
        self.expand_predicates()
        return self.domain, self.problem

# ==========================================
# 3. Пайплайн запуска
# ==========================================
def process_task_folder(input_folder, output_folder, targets, planner_dir='downward', seed=42, suffix='common', debug=False):
    # Фиксируем сид для 100% воспроизводимости бенчмарка
    random.seed(seed)
    output_folder = os.path.join(output_folder, suffix)
    os.makedirs(output_folder, exist_ok=True)
    
    in_domain = os.path.join(input_folder, 'domain.pddl')
    in_problem = os.path.join(input_folder, 'problem.pddl')

    with open(in_domain, 'r', encoding='utf-8') as f:
        dom_ast = parse_pddl(f.read())
    with open(in_problem, 'r', encoding='utf-8') as f:
        prob_ast = parse_pddl(f.read())

    expander = PDDLExpander(dom_ast, prob_ast, targets, debug=debug, main_seed=seed)    

    new_dom_ast, new_prob_ast = expander.process()

    out_domain = os.path.join(output_folder, 'domain.pddl')
    out_problem = os.path.join(output_folder, 'problem.pddl')
    out_plan = os.path.join(output_folder, 'gold_plan.txt')

    with open(out_domain, 'w', encoding='utf-8') as f:
        f.write(unparse_pddl(new_dom_ast))
    with open(out_problem, 'w', encoding='utf-8') as f:
        f.write(unparse_pddl(new_prob_ast))

    # Запускаем планировщик, чтобы сгенерировать ГОЛД ПЛАН
    result = run_fast_downward(
        domain_file=out_domain, 
        problem_file=out_problem, 
        plan_file=out_plan, 
        mode='lama-first',
        planner_dir=planner_dir
    )
    
    if result['success']:
        print(f"[OK] Сгенерировано: {output_folder} | Длина плана: {result['steps']}")
    else:
        print(f"[FAIL] Ошибка планировщика в: {output_folder}")
        
    return result
```


и исполняющий файлик

```
import os
from pddl_expander import process_task_folder

# Корневые папки
BASE_DATA_DIR = "data/planbench_data/experiment_scenarios_3_phases/20_actions_in_phase/linear_without_semantic/branches_5" 
OUTPUT_DATA_DIR = "output/explaned"

EXPANSION_CONFIGS = [
    # Формат ключа: folder_suffix, config_dict
    # ("base_0_0_0", {"add_actions": 0, "add_types": 0, "add_predicates": 0}),
    
    ("acts_5",   {"add_actions": 0,  "add_types": 0, "add_predicates": 20}),
    # ("acts_15",  {"add_actions": 15, "add_types": 0, "add_predicates": 0}),
    
    # ("types_3",  {"add_actions": 0,  "add_types": 3, "add_predicates": 0}),
    # ("types_7",  {"add_actions": 0,  "add_types": 7, "add_predicates": 0}),
    
    # ("preds_4",  {"add_actions": 0,  "add_types": 0, "add_predicates": 4}),
    # ("preds_8",  {"add_actions": 0,  "add_types": 0, "add_predicates": 8}),
    
    # ("combo_max", {"add_actions": 15, "add_types": 7, "add_predicates": 8})
]

FD_DIR = "downward" 
for suffix, config in EXPANSION_CONFIGS:
    process_task_folder(
        input_folder=BASE_DATA_DIR,
        output_folder=OUTPUT_DATA_DIR,
        targets=config,
        planner_dir=FD_DIR,
        suffix=suffix,
        debug=True
    )
```

Мы создадим новый файл который будет применять семантику к доменам, проблеме и, как следствие, к плану. 

