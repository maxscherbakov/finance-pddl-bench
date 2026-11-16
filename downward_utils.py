import subprocess
import os
import tempfile


FALLBACK_MODE = 'eager_greedy([ff()])'


def _run_once(domain_file, problem_file, plan_file, mode, planner_dir, timeout):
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

    try:
        with tempfile.TemporaryDirectory(prefix='fd_run_') as work_dir:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout, cwd=work_dir
            )
    except subprocess.TimeoutExpired as exc:
        def _text(value):
            if value is None:
                return ''
            if isinstance(value, bytes):
                return value.decode('utf-8', errors='replace')
            return value
        return {
            'success': False,
            'plan_content': '',
            'steps': 0,
            'stdout': _text(exc.stdout),
            'stderr': _text(exc.stderr) + f'\n[TIMEOUT] planner exceeded {timeout}s',
            'timeout': True,
        }

    # Fast Downward exit codes: 0 = plan found, 1/2/3 = plan found but a
    # resource limit was hit. 10/11/12 mean "unsolvable / no plan found"
    # and must NOT be treated as success.
    success = result.returncode in [0, 1, 2, 3] and os.path.exists(plan_file)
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
        'stderr': result.stderr
    }


def run_fast_downward(domain_file, problem_file, plan_file='sas_plan',
                      mode='lama-first', planner_dir='downward', timeout=300,
                      fallback_mode=None, fallback_timeout=None):
    """Run Fast Downward and return ``{success, plan_content, steps, ...}``.

    ``fallback_mode`` is an opt-in safety net for topologies where the
    landmark heuristic of ``lama-first`` explodes (for example
    ``experiment_graph/depth_6/node_branches_4_cross_sync_low``, where FF
    greedy finds the 1364-step plan in ~20 s while LAMA-first needs more than
    300 s).  The fallback is only attempted when the primary run produced no
    plan, and it is reported through ``fallback_used``/``primary``.
    """
    result = _run_once(
        domain_file, problem_file, plan_file, mode, planner_dir, timeout
    )
    if result.get('success') or not fallback_mode:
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
    )
    fallback['fallback_used'] = True
    fallback['primary'] = primary
    return fallback
