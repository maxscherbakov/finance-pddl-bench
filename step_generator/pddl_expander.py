import os
import copy
import random

from step_generator.downward_utils import (
    FALLBACK_MODE,
    OPTIMAL_MODE,
    run_fast_downward,
    run_optimal_planner,
)
from pddl_parser import (
    parse_pddl,
    unparse_pddl,
    replace_pred_in_ast,
    add_to_precondition,
)
from step_generator.cyclic_utils import lower_bound as cyclic_lower_bound
from step_generator.cyclic_utils import source_optimal_plan
from step_generator.producer_consumer_utils import StructureError as ProducerStructureError
from step_generator.producer_consumer_utils import optimal_plan as producer_consumer_plan
from step_generator.producer_consumer_utils import (
    rewrite_source_plan as rewrite_producer_consumer_source_plan,
)


# ==========================================
# 1. Логика расширения (Expander)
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

    def _insert_section(self, section, after_names=(':requirements',)):
        """Вставляет секцию после последней из after_names (или в позицию 2)."""
        idx = 2
        for i, sec in enumerate(self.domain):
            if isinstance(sec, list) and sec and sec[0] in after_names:
                idx = i + 1
        self.domain.insert(idx, section)
        return section

    def _ensure_typing(self):
        req = self._get_section(self.domain, ':requirements')
        if req is None:
            req = self._insert_section([':requirements', ':strips', ':typing'])
            return req
        if ':typing' not in req[1:]:
            req.append(':typing')
        return req

    def _get_task_type(self):
        """Определяет базовый тип задачи по объявлению next_task."""
        pred_sec = self._get_section(self.domain, ':predicates')
        if pred_sec:
            next_task_def = next(
                (p for p in pred_sec[1:] if isinstance(p, list) and p and p[0] == 'next_task'),
                None,
            )
            if next_task_def and len(next_task_def) >= 4 and next_task_def[2] == '-':
                return next_task_def[3]
        types_sec = self._get_section(self.domain, ':types')
        if types_sec and 'task' in types_sec[1:]:
            return 'task'
        return 'object'

    @staticmethod
    def _normalize_types(types_sec):
        """Перестраивает плоский список :types с явными родителями.

        Без этого добавление `ext_type_0 - task` к исходному
        `(:types phase task)` превращается в `phase task ext_type_0 - task`,
        т.е. phase и task ошибочно становятся подтипами task (а task —
        собственным родителем).
        """
        pairs = []
        pending = []
        i = 1
        while i < len(types_sec):
            tok = types_sec[i]
            if tok == '-':
                parent = types_sec[i + 1] if i + 1 < len(types_sec) else 'object'
                for t in pending:
                    pairs.append((t, parent))
                pending = []
                i += 2
            else:
                pending.append(tok)
                i += 1
        for t in pending:
            pairs.append((t, 'object'))

        seen = set()
        normalized = [':types']
        for t, parent in pairs:
            if t in seen:
                continue
            seen.add(t)
            normalized.extend([t, '-', parent])
        return normalized

    def _walk(self, ast):
        if isinstance(ast, list):
            yield ast
            for item in ast:
                yield from self._walk(item)

    def _find_pred_atoms(self, ast, name):
        result = []
        if isinstance(ast, list):
            if ast and ast[0] == name:
                result.append(ast)
            else:
                for item in ast:
                    result.extend(self._find_pred_atoms(item, name))
        return result

    @staticmethod
    def _precondition_of(action_ast):
        try:
            idx = action_ast.index(':precondition')
        except ValueError:
            return None
        return action_ast[idx + 1] if idx + 1 < len(action_ast) else None

    def _collect_dynamic_predicates(self):
        """Предикаты, которые встречаются в эффектах действий (меняются)."""
        operators = {'and', 'or', 'not', 'when', 'forall', 'exists', 'imply'}
        dynamic = set()
        for item in self.domain:
            if not (isinstance(item, list) and item and item[0] == ':action'):
                continue
            try:
                idx = item.index(':effect')
            except ValueError:
                continue
            if idx + 1 >= len(item):
                continue
            for node in self._walk(item[idx + 1]):
                if (isinstance(node, list) and node and isinstance(node[0], str)
                        and node[0] not in operators):
                    dynamic.add(node[0])
        return dynamic

    def _eval_literal(self, literal, binding, init_facts, dynamic_preds):
        """Трёхзначная проверка литерала по начальному состоянию.

        True/False — литерал гарантированно истинен/ложен для данного ребра,
        None — проверить нельзя (динамический предикат, квантор или
        несвязанная переменная).
        """
        if not isinstance(literal, list) or not literal:
            return None
        op = literal[0]

        if op == 'not':
            value = self._eval_literal(literal[1], binding, init_facts, dynamic_preds)
            return None if value is None else not value
        if op == 'and':
            values = [self._eval_literal(x, binding, init_facts, dynamic_preds)
                      for x in literal[1:]]
            if any(v is False for v in values):
                return False
            if all(v is True for v in values):
                return True
            return None
        if op == 'or':
            values = [self._eval_literal(x, binding, init_facts, dynamic_preds)
                      for x in literal[1:]]
            if any(v is True for v in values):
                return True
            if all(v is False for v in values):
                return False
            return None
        if op in {'forall', 'exists', 'imply', 'when'}:
            return None
        if not isinstance(op, str) or op in dynamic_preds:
            return None

        args = []
        for arg in literal[1:]:
            if isinstance(arg, list):
                return None
            if isinstance(arg, str) and arg.startswith('?'):
                if arg not in binding:
                    return None
                args.append(binding[arg])
            else:
                args.append(arg)
        return tuple([op] + args) in init_facts

    @staticmethod
    def _strip_pred(ast, name):
        """Заменяет атомы name на нейтрально-истинное (and)."""
        if isinstance(ast, list):
            if ast and ast[0] == name:
                return ['and']
            return [PDDLExpander._strip_pred(x, name) if isinstance(x, list) else x
                    for x in ast]
        return ast

    def _edge_compatible(self, action_ast, prev, nxt, init_facts, dynamic_preds):
        """Может ли данное действие обойти ребро (prev -> nxt).

        Проверяются только статические литералы, зависящие от ?t_prev/?t_next
        (например, `is_main` в producer-consumer). Динамические предикаты и
        кванторы считаются совместимыми.
        """
        precond = self._precondition_of(action_ast)
        if precond is None:
            return False
        nt_atoms = self._find_pred_atoms(precond, 'next_task')
        if len(nt_atoms) != 1 or len(nt_atoms[0]) < 3:
            return False
        prev_var, next_var = nt_atoms[0][1], nt_atoms[0][2]
        if not (isinstance(prev_var, str) and isinstance(next_var, str)):
            return False

        stripped = self._strip_pred(precond, 'next_task')
        value = self._eval_literal(
            stripped, {prev_var: prev, next_var: nxt}, init_facts, dynamic_preds
        )
        return value is not False

    def expand_types(self):
        delta = self.targets.get('add_types', 0)
        if delta <= 0: return

        # Локальный генератор случайных чисел со смещенным сидом
        rng = random.Random(self.main_seed + 11)

        # ==========================================
        # 1. Генерируем бинарное дерево типов
        # ==========================================
        new_types = [f"ext_type_{i}" for i in range(delta)]
        task_type = self._get_task_type()
        root_type = task_type if task_type != 'object' else 'object'

        self._ensure_typing()
        types_sec = self._get_section(self.domain, ':types')
        if not types_sec:
            types_sec = self._insert_section([':types'], (':requirements',))
        else:
            normalized = self._normalize_types(types_sec)
            types_sec.clear()
            types_sec.extend(normalized)

        for i, nt in enumerate(new_types):
            # Строгая формула бинарного дерева:
            parent_idx = (i - 1) // 2
            if parent_idx < 0:
                parent = root_type  # Корень дерева наследуется от task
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
        task_objs = sorted(obj for obj, t in obj_mapping.items() if t == 'task')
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
        if pred_sec is None:
            return
        next_task_def = next((p for p in pred_sec[1:] if isinstance(p, list) and p[0] == 'next_task'), None)
        task_type = 'object'
        if next_task_def and len(next_task_def) >= 4 and next_task_def[2] == '-':
            task_type = next_task_def[3]

        init_sec = self._get_section(self.problem, ':init')
        if init_sec is None:
            return

        # Смотрим, есть ли активные маршруты клонов
        active_clones = sorted(
            c for c, tasks in getattr(self, 'clone_routes', {}).items() if tasks
        )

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
            # Канонический порядок: сид не должен зависеть от порядка :init.
            next_task_facts.sort(key=lambda fact: tuple(str(part) for part in fact))
            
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
        if pred_sec is None:
            print("Warning: Секция :predicates не найдена! Расширение действий пропущено.")
            return
        next_task_def = next((p for p in pred_sec[1:] if isinstance(p, list) and p[0] == 'next_task'), None)
        
        if not next_task_def:
            print("Warning: Предикат next_task не найден! Расширение действий пропущено.")
            return

        # Достаем тип таски (например, task) из (next_task ?t1 - task ?t2 - task)
        task_type = 'object'
        if len(next_task_def) >= 4 and next_task_def[2] == '-':
            task_type = next_task_def[3]

        # 2. Добавляем type_mode в :types
        self._ensure_typing()
        types_sec = self._get_section(self.domain, ':types')
        if not types_sec:
            types_sec = self._insert_section([':types'], (':requirements',))
        types_sec.extend(['type_mode', '-', 'object'])

        # 3. Добавляем transition_mode в :predicates
        pred_sec.append(['transition_mode', '?t1', '-', task_type, '?t2', '-', task_type, '?m', '-', 'type_mode'])

        # 4. Добавляем mode_X в :constants
        const_sec = self._get_section(self.domain, ':constants')
        if not const_sec:
            const_sec = self._insert_section([':constants'], (':requirements', ':types'))
        
        modes = [f"mode_{i}" for i in range(delta)]
        const_sec.extend(modes + ['-', 'type_mode'])

        # 5. Ищем действия, которые используют next_task.
        # Важно: одного действия недостаточно. В producer-consumer, например,
        # есть execute_worker_task и execute_main_and_reset, и ребро к main-узлу
        # не может быть выполнено клоном worker-действия.
        task_actions = []
        next_task_actions = []
        for item in self.domain:
            if not (isinstance(item, list) and item and item[0] == ':action'):
                continue
            precond = self._precondition_of(item)
            if precond is None:
                continue
            nt_atoms = self._find_pred_atoms(precond, 'next_task')
            if not nt_atoms:
                continue
            next_task_actions.append(item)
            # Клонировать можно только действие с единственным next_task:
            # иначе одна замена ребра не покроет все атомы предусловия.
            if len(nt_atoms) == 1 and len(nt_atoms[0]) >= 3:
                task_actions.append(item)

        if not task_actions:
            if next_task_actions:
                print("Warning: next_task используется только в действиях с несколькими "
                      "атомами next_task; расширение действий пропущено.")
            else:
                print("Warning: Действия, использующие next_task, не найдены! "
                      "Расширение действий пропущено.")
            return

        # 6. Готовим данные для выбора совместимого действия под каждое ребро
        init_sec = self._get_section(self.problem, ':init')
        if init_sec is None:
            return
        next_task_facts = [item for item in init_sec[1:]
                           if isinstance(item, list) and item[0] == 'next_task']
        if not next_task_facts:
            return
        # Канонический порядок: выбор 20% рёбер не должен зависеть от того,
        # в каком порядке `:init` записан в исходном файле (например, у
        # перемешанного варианта датасета).
        next_task_facts.sort(key=lambda fact: tuple(str(part) for part in fact))

        num_to_replace = max(1, int(len(next_task_facts) * 0.2))
        rng = random.Random(self.main_seed)
        facts_to_replace = rng.sample(next_task_facts, num_to_replace)

        dynamic_preds = self._collect_dynamic_predicates()
        init_facts = set()
        for item in init_sec[1:]:
            if (isinstance(item, list) and item and isinstance(item[0], str)
                    and all(not isinstance(arg, list) for arg in item)):
                init_facts.add(tuple(item))

        action_order = {act[1]: i for i, act in enumerate(task_actions)}
        loads = {act[1]: 0 for act in task_actions}
        assignments = []
        for fact in facts_to_replace:
            prev, nxt = fact[1], fact[2]
            compatible = [act[1] for act in task_actions
                          if self._edge_compatible(act, prev, nxt, init_facts, dynamic_preds)]
            if not compatible:
                # Для этого ребра нет действия, способного его обойти.
                # Оставляем обычный next_task — задача останется решаемой.
                continue
            chosen = min(compatible, key=lambda n: (loads[n], action_order[n]))
            loads[chosen] += 1
            assignments.append((fact, chosen, compatible))

        if not assignments:
            if self.debug:
                print("  [Дебаг] Ни одно выбранное ребро не совместимо с действиями; "
                      "расширение действий пропущено.")
            return

        # 7. Распределяем delta клонов между реально используемыми действиями.
        # Каждое действие получает хотя бы один клон, если delta это позволяет.
        used = [name for name, _ in sorted(
            loads.items(), key=lambda kv: (-kv[1], action_order[kv[0]])
        ) if loads[name] > 0]
        used = used[:delta]
        used_set = set(used)

        # Если какое-то действие не получило клонов, пробуем перенаправить его
        # рёбра на совместимое действие из used.
        final_assignments = []
        for fact, chosen, compatible in assignments:
            if chosen in used_set:
                final_assignments.append((fact, chosen))
            else:
                alternative = next((c for c in compatible if c in used_set), None)
                if alternative is not None:
                    final_assignments.append((fact, alternative))

        if not final_assignments:
            return

        action_modes = {name: [] for name in used}
        for i, mode_name in enumerate(modes):
            action_modes[used[i % len(used)]].append((i, mode_name))

        # 8. Создаём клоны
        action_by_name = {act[1]: act for act in task_actions}
        for name in used:
            orig_act = action_by_name[name]
            for mode_idx, mode_name in action_modes[name]:
                clone_ast = copy.deepcopy(orig_act)
                clone_ast[1] = f"{name}_clone_{mode_idx}"

                precond_idx = clone_ast.index(':precondition')
                replace_pred_in_ast(clone_ast[precond_idx + 1],
                                    'next_task', 'transition_mode', mode_name)

                self.domain.append(clone_ast)
                self.clone_routes[clone_ast[1]] = []

        # 9. Модифицируем :init (80% обычных рёбер / 20% через transition_mode)
        mode_stats = {m: 0 for m in modes}
        route_cursor = {name: 0 for name in used}
        for fact, name in final_assignments:
            options = action_modes[name]
            mode_idx, mode_name = options[route_cursor[name] % len(options)]
            route_cursor[name] += 1

            init_sec.remove(fact)
            init_sec.append(['transition_mode', fact[1], fact[2], mode_name])
            mode_stats[mode_name] += 1

            clone_name = f"{name}_clone_{mode_idx}"
            self.clone_routes[clone_name].append((fact[1], fact[2]))

        if self.debug:
            print(f"  [Дебаг] Клоны по действиям: "
                  f"{ {n: len(v) for n, v in action_modes.items()} }")
            print(f"  [Дебаг] Распределение клонов по уникальным ребрам графа (в :init): {mode_stats}")
    
    def process(self):
        self.expand_actions()
        self.expand_types()
        self.expand_predicates()
        return self.domain, self.problem

# ==========================================
# 3. Пайплайн запуска
# ==========================================
def _is_define_form(ast):
    """True when ``parse_pddl`` returned a real ``(define ...)`` form."""
    return (
        isinstance(ast, list)
        and len(ast) >= 2
        and isinstance(ast[0], str)
        and ast[0].lower() == "define"
    )


def _run_cyclic_optimal(
    input_folder, out_domain, out_problem, out_plan,
    new_dom_ast, new_prob_ast, cyclic_kind,
    planner_dir, planner_timeout,
):
    """LAMA-first + lower-bound proof; fall back to the proven source plan.

    Generic optimal search is intractable on the two ``Cycles`` topologies.
    LAMA-first is fast there.  If its plan length equals the combinatorial
    lower bound, the plan is optimal and is kept.  Otherwise the source
    ``gold_plan.txt`` is rewritten for the expanded task and used only when it
    is valid and also matches the lower bound.
    """
    lama = run_fast_downward(
        domain_file=out_domain,
        problem_file=out_problem,
        plan_file=out_plan,
        mode='lama-first',
        planner_dir=planner_dir,
        timeout=planner_timeout,
        # No greedy fallback: a plan from a different search would make the
        # ``lama-lower-bound`` proof label misleading.  The proven source plan
        # below is the deterministic safety net.
    )
    bound = cyclic_lower_bound(new_dom_ast, new_prob_ast, cyclic_kind)

    def _as_primary(result):
        return {
            'success': bool(result.get('success')),
            'steps': result.get('steps', 0),
            'timeout': bool(result.get('timeout', False)),
            'fallback_used': bool(result.get('fallback_used', False)),
            'fallback_reason': result.get('fallback_reason'),
            'returncode': result.get('returncode'),
        }

    if lama.get('success') and bound is not None and lama.get('steps') == bound:
        lama = dict(lama)
        lama['optimal_proof'] = 'lama-lower-bound'
        lama['lower_bound'] = bound
        lama['lama_steps'] = lama.get('steps')
        lama['source_steps'] = None
        return lama

    primary = _as_primary(lama)
    fallback = source_optimal_plan(
        input_folder, new_dom_ast, new_prob_ast, cyclic_kind
    )
    if fallback.get('success'):
        with open(out_plan, 'w', encoding='utf-8') as handle:
            handle.write(fallback['plan_content'])
        return {
            'success': True,
            'steps': fallback['steps'],
            'plan_content': fallback['plan_content'],
            'stdout': lama.get('stdout', ''),
            'stderr': lama.get('stderr', ''),
            'returncode': lama.get('returncode'),
            'timeout': False,
            'fallback_used': True,
            'fallback_reason': 'lama-not-optimal',
            'primary': primary,
            'optimal_proof': 'source-lower-bound',
            'lower_bound': fallback['lower_bound'],
            'lama_steps': lama.get('steps'),
            'source_steps': fallback['steps'],
        }

    # Never leave a non-optimal LAMA plan behind.
    if os.path.exists(out_plan):
        os.remove(out_plan)
    return {
        'success': False,
        'steps': 0,
        'plan_content': '',
        'stdout': lama.get('stdout', ''),
        'stderr': lama.get('stderr', ''),
        'returncode': lama.get('returncode'),
        'timeout': bool(lama.get('timeout', False)),
        'fallback_used': False,
        'fallback_reason': 'lama-not-optimal',
        'primary': primary,
        'lower_bound': bound,
        'lama_steps': lama.get('steps'),
        'source_steps': fallback.get('steps'),
        'error': (
            'LAMA plan is not optimal and the source-plan fallback failed: '
            f"{fallback.get('reason')}"
        ),
    }


def _run_producer_consumer_optimal(
    input_folder, out_domain, out_problem, out_plan,
    new_dom_ast, new_prob_ast, producer_kind,
    planner_dir, planner_timeout,
):
    """Prove optimality structurally, with LAMA/source safety nets.

    ``producer_consumer`` has a small main DAG and independent worker branches
    that are reset after every main step.  The structural solver builds a plan
    and a shortest-path lower bound; when the two lengths agree, the plan is
    optimal by construction.  If the structural check does not apply, the
    handler falls back to LAMA-first and then to the rewritten source plan,
    accepting either only when it matches the same lower bound.  A plan that
    is not proven optimal is never left on disk.
    """
    if producer_kind != 'producer_consumer':
        raise ValueError(f'unknown producer kind: {producer_kind!r}')

    structural = None
    try:
        structural = producer_consumer_plan(new_dom_ast, new_prob_ast)
    except ProducerStructureError as exc:
        structural = {
            'success': False,
            'lower_bound': None,
            'reason': f'structure check failed: {exc}',
        }

    bound = structural.get('lower_bound')

    if structural.get('success'):
        with open(out_plan, 'w', encoding='utf-8') as handle:
            handle.write(structural['plan_content'])
        return {
            'success': True,
            'steps': structural['steps'],
            'plan_content': structural['plan_content'],
            'stdout': '',
            'stderr': '',
            'returncode': 0,
            'timeout': False,
            'fallback_used': False,
            'fallback_reason': None,
            'optimal_proof': 'producer-consumer-shortest-path',
            'lower_bound': bound,
            'main_steps': structural.get('main_steps'),
            'worker_steps': structural.get('worker_steps'),
            'lama_steps': None,
            'source_steps': None,
        }

    primary = {
        'mode': 'structural',
        'success': False,
        'reason': structural.get('reason'),
        'lower_bound': bound,
    }

    lama = run_fast_downward(
        domain_file=out_domain,
        problem_file=out_problem,
        plan_file=out_plan,
        mode='lama-first',
        planner_dir=planner_dir,
        # ``0`` means "no limit" for the primary planner.  A structural
        # mismatch is unexpected, so keep this safety net bounded even then.
        timeout=planner_timeout or 300,
    )
    if lama.get('success') and bound is not None and lama.get('steps') == bound:
        lama = dict(lama)
        lama['optimal_proof'] = 'lama-lower-bound'
        lama['lower_bound'] = bound
        lama['main_steps'] = None
        lama['worker_steps'] = None
        lama['lama_steps'] = lama.get('steps')
        lama['source_steps'] = None
        lama['fallback_used'] = True
        lama['fallback_reason'] = 'structural-not-applicable'
        lama['primary'] = primary
        return lama

    fallback = rewrite_producer_consumer_source_plan(
        input_folder, new_dom_ast, new_prob_ast, bound
    )
    if fallback.get('success'):
        with open(out_plan, 'w', encoding='utf-8') as handle:
            handle.write(fallback['plan_content'])
        return {
            'success': True,
            'steps': fallback['steps'],
            'plan_content': fallback['plan_content'],
            'stdout': lama.get('stdout', ''),
            'stderr': lama.get('stderr', ''),
            'returncode': lama.get('returncode'),
            'timeout': False,
            'fallback_used': True,
            'fallback_reason': 'structural-and-lama-not-optimal',
            'primary': primary,
            'optimal_proof': 'source-lower-bound',
            'lower_bound': bound,
            'main_steps': None,
            'worker_steps': None,
            'lama_steps': lama.get('steps'),
            'source_steps': fallback['steps'],
        }

    # Never leave a non-optimal (or absent) plan behind.
    if os.path.exists(out_plan):
        os.remove(out_plan)
    return {
        'success': False,
        'steps': 0,
        'plan_content': '',
        'stdout': lama.get('stdout', ''),
        'stderr': lama.get('stderr', ''),
        'returncode': lama.get('returncode'),
        'timeout': bool(lama.get('timeout', False)),
        'fallback_used': False,
        'fallback_reason': 'structural-and-lama-not-optimal',
        'primary': primary,
        'optimal_proof': None,
        'lower_bound': bound,
        'main_steps': None,
        'worker_steps': None,
        'lama_steps': lama.get('steps'),
        'source_steps': fallback.get('steps'),
        'error': (
            'no proven-optimal plan: '
            f"structural={structural.get('reason')}; "
            f"lama_steps={lama.get('steps')}; "
            f"source={fallback.get('reason')}"
        ),
    }


def process_task_folder(
    input_folder, output_folder, targets, planner_dir='downward', seed=42,
    suffix='common', debug=False, planner_timeout=300,
    planner_fallback=FALLBACK_MODE, planner_mode='lama-first',
    cyclic_kind=None, producer_kind=None,
):
    # Все случайные выборки ниже используют локальные RNG, засеянные от
    # ``seed`` (``PDDLExpander.main_seed``).  Глобальное состояние ``random``
    # намеренно не трогаем, чтобы не влиять на вызывающий код.
    output_folder = os.path.join(output_folder, suffix)
    os.makedirs(output_folder, exist_ok=True)
    
    in_domain = os.path.join(input_folder, 'domain.pddl')
    in_problem = os.path.join(input_folder, 'problem.pddl')

    with open(in_domain, 'r', encoding='utf-8') as f:
        dom_ast = parse_pddl(f.read())
    with open(in_problem, 'r', encoding='utf-8') as f:
        prob_ast = parse_pddl(f.read())

    if not _is_define_form(dom_ast) or not _is_define_form(prob_ast):
        # A few upstream folders are incomplete (e.g. an empty problem.pddl).
        # Fail before writing ``()`` and before invoking the planner.
        broken = []
        if not _is_define_form(dom_ast):
            broken.append('domain.pddl')
        if not _is_define_form(prob_ast):
            broken.append('problem.pddl')
        message = f"invalid PDDL input ({', '.join(broken)} is empty or not a (define ...) form)"
        print(f"[FAIL] {message}: {input_folder}")
        return {
            'success': False,
            'steps': 0,
            'error': message,
            'timeout': False,
            'fallback_used': False,
        }

    expander = PDDLExpander(dom_ast, prob_ast, targets, debug=debug, main_seed=seed)    

    new_dom_ast, new_prob_ast = expander.process()

    out_domain = os.path.join(output_folder, 'domain.pddl')
    out_problem = os.path.join(output_folder, 'problem.pddl')
    out_plan = os.path.join(output_folder, 'gold_plan.txt')

    with open(out_domain, 'w', encoding='utf-8') as f:
        f.write(unparse_pddl(new_dom_ast))
    with open(out_problem, 'w', encoding='utf-8') as f:
        f.write(unparse_pddl(new_prob_ast))

    # Запускаем планировщик, чтобы сгенерировать ГОЛД ПЛАН.
    # ``planner_mode='optimal'`` guarantees a minimum-cost plan (and therefore
    # a minimum-length plan for these unit-cost tasks); any other value keeps
    # the historical alias / search string behaviour.
    if (
        (planner_mode == 'optimal' or planner_mode == OPTIMAL_MODE)
        and producer_kind
    ):
        result = _run_producer_consumer_optimal(
            input_folder=input_folder,
            out_domain=out_domain,
            out_problem=out_problem,
            out_plan=out_plan,
            new_dom_ast=new_dom_ast,
            new_prob_ast=new_prob_ast,
            producer_kind=producer_kind,
            planner_dir=planner_dir,
            planner_timeout=planner_timeout,
        )
    elif (
        (planner_mode == 'optimal' or planner_mode == OPTIMAL_MODE)
        and cyclic_kind
    ):
        result = _run_cyclic_optimal(
            input_folder=input_folder,
            out_domain=out_domain,
            out_problem=out_problem,
            out_plan=out_plan,
            new_dom_ast=new_dom_ast,
            new_prob_ast=new_prob_ast,
            cyclic_kind=cyclic_kind,
            planner_dir=planner_dir,
            planner_timeout=planner_timeout,
        )
    elif planner_mode == 'optimal' or planner_mode == OPTIMAL_MODE:
        result = run_optimal_planner(
            domain_file=out_domain,
            problem_file=out_problem,
            plan_file=out_plan,
            planner_dir=planner_dir,
            timeout=planner_timeout,
        )
    else:
        result = run_fast_downward(
            domain_file=out_domain,
            problem_file=out_problem,
            plan_file=out_plan,
            mode=planner_mode,
            planner_dir=planner_dir,
            timeout=planner_timeout,
            fallback_mode=planner_fallback,
        )
    
    if result['success']:
        print(f"[OK] Сгенерировано: {output_folder} | Длина плана: {result['steps']}")
    else:
        print(f"[FAIL] Ошибка планировщика в: {output_folder}")
        
    return result