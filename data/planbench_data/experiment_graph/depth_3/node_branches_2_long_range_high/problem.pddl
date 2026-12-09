(define (problem tree-d3-b2)
  (:domain tree_traversal)
  (:objects
    phase_1_branch_1_task_0 phase_1_branch_1_task_1 phase_1_branch_2_task_1 phase_1_branch_1_task_2 phase_1_branch_3_task_2 phase_1_branch_2_task_2 phase_1_branch_4_task_2 - task
  )

  (:init
    (task_completed phase_1_branch_1_task_0)
    (next_task phase_1_branch_1_task_0 phase_1_branch_1_task_1)
    (next_task phase_1_branch_1_task_0 phase_1_branch_2_task_1)
    (next_task phase_1_branch_1_task_1 phase_1_branch_1_task_2)
    (next_task phase_1_branch_1_task_1 phase_1_branch_3_task_2)
    (next_task phase_1_branch_2_task_1 phase_1_branch_2_task_2)
    (next_task phase_1_branch_2_task_1 phase_1_branch_4_task_2)
  
    ;; Injected Long-Range Dependencies
    (depends_on phase_1_branch_3_task_2 phase_1_branch_1_task_1)
    (depends_on phase_1_branch_2_task_2 phase_1_branch_1_task_1)
    (depends_on phase_1_branch_1_task_2 phase_1_branch_2_task_1)
    (depends_on phase_1_branch_4_task_2 phase_1_branch_2_task_1)
    (depends_on phase_1_branch_3_task_2 phase_1_branch_2_task_1)
    (depends_on phase_1_branch_4_task_2 phase_1_branch_1_task_1)
  )

(:goal (and
    (task_completed phase_1_branch_1_task_2)
    (task_completed phase_1_branch_3_task_2)
    (task_completed phase_1_branch_2_task_2)
    (task_completed phase_1_branch_4_task_2)
  ))
)