# Исходные данные бенчмарка

В каталоге лежат четыре версии исходного набора PlanBench, подготовленные на предыдущем этапе исследования:

```text
data/
├── planbench_data/                         # base
├── planbench_data_shuffled/                # перемешанный presentation-порядок
├── planbench_data_suboptimal/              # shortcut-маршруты и альтернативные пути
└── planbench_data_suboptimal_config_3_2_3_4/  # detour-маршруты
```

Каждая задача — это папка с тремя файлами:

- `domain.pddl` — PDDL-домен;
- `problem.pddl` — PDDL-задача;
- `gold_plan.txt` — эталонный план.

Эти данные являются входом для `step_generator/benchmark_builder.py`, который строит финальную матрицу `35 × 27 × 4`.

Каталоги `results/` с результатами прошлых LLM-прогонов в git не входят и перечислены в `.gitignore`.
