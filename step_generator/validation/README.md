# Pipeline validation

Runs the full `expander -> semantic mapper -> Fast Downward` pipeline over
`data/planbench_data` and writes the artifacts of the end-to-end validation
harness (P0–P5).

## Usage

```bash
# full matrix: level A (all instances), boundary configs, heavy cases
python -m step_generator.validation.pipeline_validation --level all --workers 6

# quick smoke run
python -m step_generator.validation.pipeline_validation --level A --limit 3 --workers 4 \
    --skip-optimal --skip-determinism --skip-batch
```

Useful options:

| option | meaning |
|---|---|
| `--level {A,B,C,all}` | scope of the run (see the spec, section 5) |
| `--workers N` | parallel expander processes |
| `--semantic-workers N` | parallel semantic grounding threads |
| `--limit N` | first N instances, one representative per family guaranteed |
| `--only SUBSTRING` | filter instances by path substring |
| `--skip-optimal` | skip the `seq-opt-lmcut` optimality sample |
| `--skip-determinism` | skip the byte-for-byte repeatability check |
| `--skip-batch` | skip `workers=1 vs N`, resume and `--force` checks |

## Output

```
output/validation/
  abstract/<instance>/<config>/       # expander output (+ expander_result.json)
  semantic/<instance>/<config>/       # themed PDDL, mapping.json, report.json
  summary.csv                         # one row per (instance, config)
  failures.json                       # every recorded issue
  summary.md                          # human-readable report
```

`summary.csv` contains the columns required by the spec plus `family`,
`levels`, `direct_plan_match`, `p2_issues` and `p3_issues`.

## Checks

* **P0** — expander reports a plan, the mapper returns `status=ok`, V1–V6 all
  pass, no leaks, no planner timeout (the FF-greedy fallback in
  `downward_utils.run_fast_downward` covers topologies where LAMA-first
  exceeds the 300 s budget).
* **P1** — V1–V6 and `_lint` from `semantic_validate`.
* **P2** — `step_generator/validation/semantic_checks.py`: round-trip, embedded
  stage/business-profile/step-verb worker attributes, chain and plan order,
  clone/channel pairing. Names carry no numeric `case_k`/`step_n`: a branch is
  identified by its business profile (`case_retail_branch`, ...) and a step by
  its stage verb. In cyclic topologies a chain may legally skip steps (shortcut
  edges), so P2.3 requires forward movement and rejects only backwards jumps;
  an explicit reset to step 0 is allowed.
* **P3** — predicate register pools, object identity in `:init`, no dangling
  predicates, base-predicate arity, type taxonomy and object retyping.
* **P4** — `rename_plan` equality in both directions, independent LAMA-first
  re-solve (V6), optimal length equality on a per-family sample
  (`seq-opt-lmcut`, with the admissible `astar(cea())` for domains whose ADL
  preconditions compile to axioms), byte-for-byte repeatability. V6 requires a
  successful re-solve but treats a length difference as informational: the
  planner is not optimal and the suboptimal datasets contain non-optimal gold
  plans.
* **P5** — `workers=1` vs `workers=N` byte equality, resume without rewrites,
  `--force` content stability, `manifest.csv` with `6/6` checks.

`process_task_folder` validates that both inputs parse as `(define ...)` before
calling the planner. This turns incomplete upstream folders (for example an
empty `problem.pddl`) into a clean `invalid PDDL input` failure instead of a
corrupt `()` file.

## Plan plausibility

`step_generator/validation/plan_plausibility.py` answers a question the
rename-only checks do not: does the *executed* plan still read like a business
process? It discovers
every `mapping.json` under a root and, for each plan edge, checks that the
target does not move to an earlier stage and — inside one chain — to an earlier
step. A reset to step 0 (`open_case`) is the only allowed decrease; cross-chain
edges (graph fan-out) are only checked for stage monotonicity. It also reports
leaked `unknown_*` names and abstract/semantic plan-length mismatches.

```bash
# the 945-task base dataset
python -m step_generator.validation.plan_plausibility \
    --root output/benchmark --workers 8

# a built dataset variant (34 x 27 for detours, 35 x 27 otherwise)
python -m step_generator.validation.plan_plausibility \
    --root output/benchmark_variants/suboptimal --workers 8

# a validation/probe tree (abstract/ and semantic/ siblings are auto-detected)
python -m step_generator.validation.plan_plausibility \
    --root /tmp/opencode/probe_out/planbench_data_suboptimal --workers 8
```

Output (`output/plausibility/` by default): `checks.csv` (one row per
instance), `summary.json` (totals, failures, per-topology counts) and
`summary.md` (human-readable). Exit code is non-zero when any instance fails.

## Shuffled presentation order

`step_generator/shuffler.py` permutes the presentation order of an **already expanded**
instance (`:objects`, `:init`, optionally `:predicates`/`:action`), verifies
that the structure is unchanged, and checks that the semantic mapping is
identical before and after the shuffle. See the module docstring and
`context.md` §5.10 for the full contract; `tests/test_shuffler.py` covers it.

## Optimal gold-plan regeneration

`step_generator/benchmark_builder.py` generates gold plans with an optimal planner by default
(`--planner-mode optimal`): `seq-opt-lmcut`, falling back to the admissible
`astar(cea())` when ADL preconditions compile to axioms. With
`--planner-timeout 0` the subprocess timeout is disabled, which is the intended
mode for the overnight rebuild:

```bash
python -m step_generator.benchmark_builder --workers 4 \
    --planner-mode optimal --planner-timeout 0 --force --verify-planner none
```

An optimal run accepts only Fast Downward exit code `0`; codes `1/2/3` mean the
optimality proof did not finish, so the partial plan is deleted and the task is
reported as failed. Old abstract caches without `planner_mode: optimal` in
`expander_result.json` are invalidated automatically.

Two cyclic topologies, `cycles_b20_battery_low` and `cycles_b20_loc_high`,
are not solved by the generic optimal search: with ~200 tasks and branching
factor ~20, proving optimality takes hours. `benchmark_builder` therefore runs
`LAMA-first` for them and compares its plan length with a combinatorial lower
bound (`cyclic_utils.lower_bound`): battery executions plus mandatory
recharges, location executions plus minimum moves. If the lengths match, the
LAMA plan is optimal (`optimal_proof = lama-lower-bound`). Otherwise the source
`gold_plan.txt` is rewritten for `transition_mode` clone actions, simulated,
and accepted only if it also matches the bound (`source-lower-bound`). A
non-optimal plan is never kept.

The `producer_consumer_b5_cycles3` topology is handled by a structural exact
solver instead of the generic search. Every main step needs the leaf of a worker
branch and then resets that branch, so each use of a branch costs its shortest
worker path and the optimum is a shortest path over the main DAG with node cost
`1 + d(branch)`. `producer_consumer_utils.optimal_plan` builds that plan,
validates it with an ADL simulator (including the `forall/when` reset), and
accepts it only when its length equals the bound
(`optimal_proof = producer-consumer-shortest-path`). If the structure does not
match, the handler falls back to LAMA-first (`lama-lower-bound`) and then to the
rewritten source plan (`source-lower-bound`); an unproven plan is deleted. The
expected optima are 90 (`base`, `shuffled`), 65 (`suboptimal`) and 90 (detours)
for every expansion configuration.

`suboptimal_config_3_2_3_4/graph_d3_b4` has an empty source `problem.pddl` and
is excluded from the main matrix. `main.ipynb` contains a separate cell that
copies `problem.pddl` from the byte-identical `suboptimal` topology, verifies
`domain.pddl`/`gold_plan.txt` with SHA-256, and runs the planner with no
timeout. Its output goes to `output/benchmark_variants/recovered/...` and does
not modify the main dataset.
