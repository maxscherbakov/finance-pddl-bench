(define (problem linear-b5-s10)
  (:domain linear-parallel)
  (:objects
    phase_1_branch_1_task_0
    phase_1_branch_1_task_1
    phase_1_branch_1_task_2
    phase_1_branch_1_task_3
    phase_1_branch_1_task_4
    phase_1_branch_1_task_5
    phase_1_branch_1_task_6
    phase_1_branch_1_task_7
    phase_1_branch_1_task_8
    phase_1_branch_1_task_9
    phase_1_branch_1_task_10
    phase_1_branch_2_task_0
    phase_1_branch_2_task_1
    phase_1_branch_2_task_2
    phase_1_branch_2_task_3
    phase_1_branch_2_task_4
    phase_1_branch_2_task_5
    phase_1_branch_2_task_6
    phase_1_branch_2_task_7
    phase_1_branch_2_task_8
    phase_1_branch_2_task_9
    phase_1_branch_2_task_10
    phase_1_branch_3_task_0
    phase_1_branch_3_task_1
    phase_1_branch_3_task_2
    phase_1_branch_3_task_3
    phase_1_branch_3_task_4
    phase_1_branch_3_task_5
    phase_1_branch_3_task_6
    phase_1_branch_3_task_7
    phase_1_branch_3_task_8
    phase_1_branch_3_task_9
    phase_1_branch_3_task_10
    phase_1_branch_4_task_0
    phase_1_branch_4_task_1
    phase_1_branch_4_task_2
    phase_1_branch_4_task_3
    phase_1_branch_4_task_4
    phase_1_branch_4_task_5
    phase_1_branch_4_task_6
    phase_1_branch_4_task_7
    phase_1_branch_4_task_8
    phase_1_branch_4_task_9
    phase_1_branch_4_task_10
    phase_1_branch_5_task_0
    phase_1_branch_5_task_1
    phase_1_branch_5_task_2
    phase_1_branch_5_task_3
    phase_1_branch_5_task_4
    phase_1_branch_5_task_5
    phase_1_branch_5_task_6
    phase_1_branch_5_task_7
    phase_1_branch_5_task_8
    phase_1_branch_5_task_9
    phase_1_branch_5_task_10
  - task
    level_0 level_1 level_2 level_3 level_4 level_5 - level)

  (:init
    (next_level level_5 level_4)
    (next_level level_4 level_3)
    (next_level level_3 level_2)
    (next_level level_2 level_1)
    (next_level level_1 level_0)
    (charge_level level_5)
    (max_level level_5)
    (task_completed phase_1_branch_1_task_0)
    (task_completed phase_1_branch_2_task_0)
    (task_completed phase_1_branch_3_task_0)
    (task_completed phase_1_branch_4_task_0)
    (task_completed phase_1_branch_5_task_0)
(next_task phase_1_branch_1_task_0 phase_1_branch_1_task_1)
    (next_task phase_1_branch_1_task_1 phase_1_branch_1_task_2)
    (next_task phase_1_branch_1_task_2 phase_1_branch_1_task_3)
    (next_task phase_1_branch_1_task_3 phase_1_branch_1_task_4)
    (next_task phase_1_branch_1_task_4 phase_1_branch_1_task_5)
    (next_task phase_1_branch_1_task_5 phase_1_branch_1_task_6)
    (next_task phase_1_branch_1_task_6 phase_1_branch_1_task_7)
    (next_task phase_1_branch_1_task_7 phase_1_branch_1_task_8)
    (next_task phase_1_branch_1_task_8 phase_1_branch_1_task_9)
    (next_task phase_1_branch_1_task_9 phase_1_branch_1_task_10)
    (next_task phase_1_branch_2_task_0 phase_1_branch_2_task_1)
    (next_task phase_1_branch_2_task_1 phase_1_branch_2_task_2)
    (next_task phase_1_branch_2_task_2 phase_1_branch_2_task_3)
    (next_task phase_1_branch_2_task_3 phase_1_branch_2_task_4)
    (next_task phase_1_branch_2_task_4 phase_1_branch_2_task_5)
    (next_task phase_1_branch_2_task_5 phase_1_branch_2_task_6)
    (next_task phase_1_branch_2_task_6 phase_1_branch_2_task_7)
    (next_task phase_1_branch_2_task_7 phase_1_branch_2_task_8)
    (next_task phase_1_branch_2_task_8 phase_1_branch_2_task_9)
    (next_task phase_1_branch_2_task_9 phase_1_branch_2_task_10)
    (next_task phase_1_branch_3_task_0 phase_1_branch_3_task_1)
    (next_task phase_1_branch_3_task_1 phase_1_branch_3_task_2)
    (next_task phase_1_branch_3_task_2 phase_1_branch_3_task_3)
    (next_task phase_1_branch_3_task_3 phase_1_branch_3_task_4)
    (next_task phase_1_branch_3_task_4 phase_1_branch_3_task_5)
    (next_task phase_1_branch_3_task_5 phase_1_branch_3_task_6)
    (next_task phase_1_branch_3_task_6 phase_1_branch_3_task_7)
    (next_task phase_1_branch_3_task_7 phase_1_branch_3_task_8)
    (next_task phase_1_branch_3_task_8 phase_1_branch_3_task_9)
    (next_task phase_1_branch_3_task_9 phase_1_branch_3_task_10)
    (next_task phase_1_branch_4_task_0 phase_1_branch_4_task_1)
    (next_task phase_1_branch_4_task_1 phase_1_branch_4_task_2)
    (next_task phase_1_branch_4_task_2 phase_1_branch_4_task_3)
    (next_task phase_1_branch_4_task_3 phase_1_branch_4_task_4)
    (next_task phase_1_branch_4_task_4 phase_1_branch_4_task_5)
    (next_task phase_1_branch_4_task_5 phase_1_branch_4_task_6)
    (next_task phase_1_branch_4_task_6 phase_1_branch_4_task_7)
    (next_task phase_1_branch_4_task_7 phase_1_branch_4_task_8)
    (next_task phase_1_branch_4_task_8 phase_1_branch_4_task_9)
    (next_task phase_1_branch_4_task_9 phase_1_branch_4_task_10)
    (next_task phase_1_branch_5_task_0 phase_1_branch_5_task_1)
    (next_task phase_1_branch_5_task_1 phase_1_branch_5_task_2)
    (next_task phase_1_branch_5_task_2 phase_1_branch_5_task_3)
    (next_task phase_1_branch_5_task_3 phase_1_branch_5_task_4)
    (next_task phase_1_branch_5_task_4 phase_1_branch_5_task_5)
    (next_task phase_1_branch_5_task_5 phase_1_branch_5_task_6)
    (next_task phase_1_branch_5_task_6 phase_1_branch_5_task_7)
    (next_task phase_1_branch_5_task_7 phase_1_branch_5_task_8)
    (next_task phase_1_branch_5_task_8 phase_1_branch_5_task_9)
    (next_task phase_1_branch_5_task_9 phase_1_branch_5_task_10)
  )

  (:goal (and
    (task_completed phase_1_branch_1_task_10)
    (task_completed phase_1_branch_2_task_10)
    (task_completed phase_1_branch_3_task_10)
    (task_completed phase_1_branch_4_task_10)
    (task_completed phase_1_branch_5_task_10)
  ))
)