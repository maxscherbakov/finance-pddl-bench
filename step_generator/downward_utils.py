import subprocess
import os
import tempfile


FALLBACK_MODE = 'eager_greedy([ff()])'

# Optimal configurations.  ``seq-opt-lmcut`` is the fast default, but cost
# partitioning rejects tasks with axioms (ADL ``forall/imply`` compiles to
# axioms).  A* with the admissible ``cea`` heuristic supports axioms and is
# also optimal, so it is used as the fallback for those domains.
OPTIMAL_MODE = 'seq-opt-lmcut'
OPTIMAL_AXIOM_FALLBACK = 'astar(cea())'


def _normalise_timeout(timeout):
    """``None``/``0``/negative means "no timeout" for the planner."""
    if timeout is None:
        return None
    if isinstance(timeout, (int, float)) and timeout <= 0:
        return None
    return timeout


def _run_once(
    domain_file, problem_file, plan_file, mode, planner_dir, timeout,
    require_optimal=False,
):
    # Fast Downward writes auxiliary files (output.sas, output, etc.) into the
    # current working directory. Run every invocation in its own temporary
    # directory so that parallel benchmark generation cannot clobber itself.
    planner_script = os.path.abspath(os.path.join(planner_dir, 'fast-downward.py'))
    domain_file = os.path.abspath(domain_file)
    problem_file = os.path.abspath(problem_file)
    plan_file = os.path.abspath(plan_file)

    if os.path.exists(plan_file):
        os.remove(plan_file)

    known_aliases = [
        'lama-first', 'seq-opt-lmcut', 'seq-sat-lama-2011',
        'seq-opt-bjolp', 'seq-opt-fdss-1', 'seq-opt-fdss-2'
    ]

    cmd = ['python3', planner_script]

    if mode in known_aliases:
        cmd.extend(['--alias', mode])
        cmd.extend(['--plan-file', plan_file])
        cmd.extend([domain_file, problem_file])
    else:
        cmd.extend(['--plan-file', plan_file])
        cmd.extend([domain_file, problem_file])
        cmd.extend(['--search', mode])

    print(f"Запуск Fast Downward...\nКоманда: {' '.join(cmd)}\n")

    effective_timeout = _normalise_timeout(timeout)
    try:
        with tempfile.TemporaryDirectory(prefix='fd_run_') as work_dir:
            result = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=effective_timeout, cwd=work_dir,
            )
    except subprocess.TimeoutExpired as exc:
        def _text(value):
            if value is None:
                return ''
            if isinstance(value, bytes):
                return value.decode('utf-8', errors='replace')
            return value

        if require_optimal and os.path.exists(plan_file):
            # A partial plan from an interrupted optimal search is worthless:
            # optimality was not proven.
            os.remove(plan_file)
        return {
            'success': False,
            'plan_content': '',
            'steps': 0,
            'stdout': _text(exc.stdout),
            'stderr': _text(exc.stderr)
            + f'\n[TIMEOUT] planner exceeded {effective_timeout}s',
            'timeout': True,
            'returncode': None,
        }

    # Fast Downward exit codes: 0 = plan found and search completed,
    # 1/2/3 = plan found but a resource limit was hit.  An optimal run must
    # only accept 0: with 1/2/3 the planner did not finish the proof of
    # optimality. 10/11/12 mean "unsolvable / no plan found".
    success_codes = (0,) if require_optimal else (0, 1, 2, 3)
    success = (
        result.returncode in success_codes and os.path.exists(plan_file)
    )
    if require_optimal and not success and os.path.exists(plan_file):
        # Never leave a plan from an interrupted optimal run for the caller to
        # mistake for an optimal artifact.
        os.remove(plan_file)
    plan_content = ""
    steps = 0

    if success:
        with open(plan_file, 'r', encoding='utf-8') as f:
            plan_content = f.read()
        steps = len([
            line for line in plan_content.splitlines()
            if line.strip() and not line.lstrip().startswith(';')
        ])

    return {
        'success': success,
        'plan_content': plan_content,
        'steps': steps,
        'stdout': result.stdout,
        'stderr': result.stderr,
        'returncode': result.returncode,
    }


def run_fast_downward(domain_file, problem_file, plan_file='sas_plan',
                      mode='lama-first', planner_dir='downward', timeout=300,
                      fallback_mode=None, fallback_timeout=None,
                      require_optimal=False):
    """Run Fast Downward and return ``{success, plan_content, steps, ...}``.

    ``fallback_mode`` is an opt-in safety net for topologies where the
    landmark heuristic of ``lama-first`` explodes (for example
    ``experiment_graph/depth_6/node_branches_4_cross_sync_low``, where FF
    greedy finds the 1364-step plan in ~20 s while LAMA-first needs more than
    300 s).  The fallback is only attempted when the primary run produced no
    plan, and it is reported through ``fallback_used``/``primary``.

    ``timeout=None`` or ``0`` disables the subprocess timeout.  With
    ``require_optimal=True`` only exit code 0 counts as success and the
    greedy fallback is not used, so a truncated search never yields a plan
    that could be mistaken for an optimal one.
    """
    result = _run_once(
        domain_file, problem_file, plan_file, mode, planner_dir, timeout,
        require_optimal=require_optimal,
    )
    if result.get('success') or not fallback_mode or require_optimal:
        return result

    primary = {
        'mode': mode,
        'success': result.get('success'),
        'timeout': result.get('timeout', False),
        'steps': result.get('steps', 0),
    }
    fallback = _run_once(
        domain_file, problem_file, plan_file, fallback_mode, planner_dir,
        fallback_timeout if fallback_timeout is not None else timeout,
        require_optimal=False,
    )
    fallback['fallback_used'] = True
    fallback['primary'] = primary
    return fallback


def run_optimal_planner(
    domain_file, problem_file, plan_file='sas_plan', planner_dir='downward',
    timeout=300,
):
    """Generate a provably optimal plan.

    ``seq-opt-lmcut`` is tried first.  If the task contains axioms (ADL
    ``forall`` / ``imply`` preconditions) and the cost-partitioning heuristic
    refuses it, the admissible ``astar(cea())`` is used instead.  Both
    searches only return a plan after proving optimality; a timeout or an
    interrupted search is reported as a failure, never as a plan.
    """
    result = run_fast_downward(
        domain_file,
        problem_file,
        plan_file=plan_file,
        mode=OPTIMAL_MODE,
        planner_dir=planner_dir,
        timeout=timeout,
        require_optimal=True,
    )
    if result.get('success'):
        return result

    message = (
        str(result.get('stdout') or '') + '\n'
        + str(result.get('stderr') or '')
    ).lower()
    if (
        'does not support axioms' in message
        or 'cost partitioning does not support axioms' in message
    ):
        fallback = run_fast_downward(
            domain_file,
            problem_file,
            plan_file=plan_file,
            mode=OPTIMAL_AXIOM_FALLBACK,
            planner_dir=planner_dir,
            timeout=timeout,
            require_optimal=True,
        )
        fallback['fallback_used'] = True
        fallback['fallback_reason'] = 'axioms'
        return fallback
    return result
