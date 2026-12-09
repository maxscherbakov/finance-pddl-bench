(define (problem tree-d5-b2)
  (:domain tree_traversal)
  (:objects
    phase_1_branch_1_task_2__ phase_1_branch_16_task_4_ phase_1_branch_1_task_2_
    phase_1_branch_13_task_4_ phase_1_branch_4_task_4_ phase_1_branch_1_task_1_
    phase_1_branch_6_task_4_ phase_1_branch_14_task_4_ phase_1_branch_10_task_4_
    phase_1_branch_1_task_4_ phase_1_branch_3_task_4_ phase_1_branch_1_task_0
    phase_1_branch_1_task_1 phase_1_branch_2_task_1 phase_1_branch_1_task_2 phase_1_branch_3_task_2
    phase_1_branch_2_task_2 phase_1_branch_4_task_2 phase_1_branch_1_task_3 phase_1_branch_5_task_3
    phase_1_branch_3_task_3 phase_1_branch_6_task_3 phase_1_branch_2_task_3 phase_1_branch_7_task_3
    phase_1_branch_4_task_3 phase_1_branch_8_task_3 phase_1_branch_1_task_4 phase_1_branch_9_task_4
    phase_1_branch_5_task_4 phase_1_branch_10_task_4 phase_1_branch_3_task_4
    phase_1_branch_11_task_4 phase_1_branch_6_task_4 phase_1_branch_12_task_4
    phase_1_branch_2_task_4 phase_1_branch_13_task_4 phase_1_branch_7_task_4
    phase_1_branch_14_task_4 phase_1_branch_4_task_4 phase_1_branch_15_task_4
    phase_1_branch_8_task_4 phase_1_branch_16_task_4 - task
  )
  (:init
    (next_task phase_1_branch_5_task_3 phase_1_branch_10_task_4)
    (next_task phase_1_branch_2_task_2 phase_1_branch_7_task_3)
    (next_task phase_1_branch_1_task_2 phase_1_branch_5_task_3)
    (next_task phase_1_branch_1_task_3 phase_1_branch_1_task_4)
    (next_task phase_1_branch_6_task_3 phase_1_branch_6_task_4)
    (next_task phase_1_branch_3_task_3 phase_1_branch_3_task_4)
    (next_task phase_1_branch_2_task_3 phase_1_branch_13_task_4)
    (next_task phase_1_branch_8_task_3 phase_1_branch_16_task_4)
    (next_task phase_1_branch_5_task_3 phase_1_branch_5_task_4)
    (next_task phase_1_branch_1_task_1 phase_1_branch_3_task_2)
    (next_task phase_1_branch_2_task_3 phase_1_branch_2_task_4)
    (next_task phase_1_branch_4_task_3 phase_1_branch_4_task_4)
    (next_task phase_1_branch_1_task_1 phase_1_branch_1_task_2)
    (next_task phase_1_branch_1_task_3 phase_1_branch_9_task_4)
    (next_task phase_1_branch_4_task_2 phase_1_branch_4_task_3)
    (next_task phase_1_branch_7_task_3 phase_1_branch_14_task_4)
    (next_task phase_1_branch_2_task_1 phase_1_branch_4_task_2)
    (next_task phase_1_branch_1_task_0 phase_1_branch_2_task_1)
    (next_task phase_1_branch_3_task_2 phase_1_branch_6_task_3)
    (next_task phase_1_branch_2_task_1 phase_1_branch_2_task_2)
    (task_completed phase_1_branch_1_task_0)
    (next_task phase_1_branch_4_task_2 phase_1_branch_8_task_3)
    (next_task phase_1_branch_3_task_2 phase_1_branch_3_task_3)
    (next_task phase_1_branch_1_task_0 phase_1_branch_1_task_1)
    (next_task phase_1_branch_6_task_3 phase_1_branch_12_task_4)
    (next_task phase_1_branch_4_task_3 phase_1_branch_15_task_4)
    (next_task phase_1_branch_3_task_3 phase_1_branch_11_task_4)
    (next_task phase_1_branch_2_task_2 phase_1_branch_2_task_3)
    (next_task phase_1_branch_1_task_2 phase_1_branch_1_task_3)
    (next_task phase_1_branch_7_task_3 phase_1_branch_7_task_4)
    (next_task phase_1_branch_8_task_3 phase_1_branch_8_task_4)
    (next_task phase_1_branch_5_task_3 phase_1_branch_10_task_4_)
    (next_task phase_1_branch_1_task_3 phase_1_branch_1_task_4_)
    (next_task phase_1_branch_6_task_3 phase_1_branch_6_task_4_)
    (next_task phase_1_branch_3_task_3 phase_1_branch_3_task_4_)
    (next_task phase_1_branch_2_task_3 phase_1_branch_13_task_4_)
    (next_task phase_1_branch_8_task_3 phase_1_branch_16_task_4_)
    (next_task phase_1_branch_4_task_3 phase_1_branch_4_task_4_)
    (next_task phase_1_branch_7_task_3 phase_1_branch_14_task_4_)
    (next_task phase_1_branch_1_task_0 phase_1_branch_1_task_1_)
    (next_task phase_1_branch_1_task_1_ phase_1_branch_1_task_2_)
    (next_task phase_1_branch_1_task_2_ phase_1_branch_1_task_2__)
    (next_task phase_1_branch_1_task_2__ phase_1_branch_1_task_3)
  )
  (:goal (and
      (task_completed phase_1_branch_8_task_4)
      (task_completed phase_1_branch_12_task_4)
      (task_completed phase_1_branch_11_task_4)
      (task_completed phase_1_branch_9_task_4)
      (task_completed phase_1_branch_15_task_4)
      (task_completed phase_1_branch_16_task_4)
      (task_completed phase_1_branch_5_task_4)
      (task_completed phase_1_branch_2_task_4)
      (task_completed phase_1_branch_10_task_4)
      (task_completed phase_1_branch_3_task_4)
      (task_completed phase_1_branch_14_task_4)
      (task_completed phase_1_branch_13_task_4)
      (task_completed phase_1_branch_6_task_4)
      (task_completed phase_1_branch_7_task_4)
      (task_completed phase_1_branch_4_task_4)
      (task_completed phase_1_branch_1_task_4)
    ))
)