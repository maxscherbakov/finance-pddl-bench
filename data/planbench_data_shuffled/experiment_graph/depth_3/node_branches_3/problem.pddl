(define (problem tree-d3-b3)
  (:domain tree_traversal)
  (:objects
    phase_1_branch_1_task_0 phase_1_branch_1_task_1 phase_1_branch_2_task_1 phase_1_branch_3_task_1
    phase_1_branch_1_task_2 phase_1_branch_4_task_2 phase_1_branch_5_task_2 phase_1_branch_2_task_2
    phase_1_branch_6_task_2 phase_1_branch_7_task_2 phase_1_branch_3_task_2 phase_1_branch_8_task_2
    phase_1_branch_9_task_2 - task
  )
  (:init
    (next_task phase_1_branch_3_task_1 phase_1_branch_8_task_2)
    (next_task phase_1_branch_2_task_1 phase_1_branch_2_task_2)
    (next_task phase_1_branch_3_task_1 phase_1_branch_9_task_2)
    (next_task phase_1_branch_3_task_1 phase_1_branch_3_task_2)
    (next_task phase_1_branch_1_task_0 phase_1_branch_1_task_1)
    (next_task phase_1_branch_1_task_0 phase_1_branch_2_task_1)
    (next_task phase_1_branch_2_task_1 phase_1_branch_6_task_2)
    (next_task phase_1_branch_1_task_1 phase_1_branch_4_task_2)
    (task_completed phase_1_branch_1_task_0)
    (next_task phase_1_branch_2_task_1 phase_1_branch_7_task_2)
    (next_task phase_1_branch_1_task_1 phase_1_branch_5_task_2)
    (next_task phase_1_branch_1_task_0 phase_1_branch_3_task_1)
    (next_task phase_1_branch_1_task_1 phase_1_branch_1_task_2)
  )
  (:goal (and
      (task_completed phase_1_branch_3_task_2)
      (task_completed phase_1_branch_1_task_2)
      (task_completed phase_1_branch_6_task_2)
      (task_completed phase_1_branch_5_task_2)
      (task_completed phase_1_branch_8_task_2)
      (task_completed phase_1_branch_9_task_2)
      (task_completed phase_1_branch_4_task_2)
      (task_completed phase_1_branch_2_task_2)
      (task_completed phase_1_branch_7_task_2)
    ))
)