# Pipeline validation

Runs the full `expander -> semantic mapper -> Fast Downward` pipeline over
`data/planbench_data` and writes the artifacts required by
`spec/changes/full_pipeline_validation.md`.

## Usage

```bash
# full matrix: level A (all instances), boundary configs, heavy cases
python3 validation/pipeline_validation.py --level all --workers 6

# quick smoke run
python3 validation/pipeline_validation.py --level A --limit 3 --workers 4 \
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
* **P2** — `validation/semantic_checks.py`: round-trip, embedded
  stage/branch/step/worker attributes, chain and plan order, clone/channel
  pairing.
* **P3** — predicate register pools, object identity in `:init`, no dangling
  predicates, base-predicate arity, type taxonomy and object retyping.
* **P4** — `rename_plan` equality in both directions, independent LAMA-first
  re-solve (V6), optimal length equality on a per-family sample
  (`seq-opt-lmcut`, with the admissible `astar(cea())` for domains whose ADL
  preconditions compile to axioms), byte-for-byte repeatability.
* **P5** — `workers=1` vs `workers=N` byte equality, resume without rewrites,
  `--force` content stability, `manifest.csv` with `6/6` checks.
