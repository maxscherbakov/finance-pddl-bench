(define (problem pc-b5-c3-d5)
  (:domain producer_consumer)
  (:objects
    main_step_0
    main_step_1
    main_step_2
    main_step_3
    main_step_4
    main_step_5
    main_step_6
    main_step_7
    main_step_8
    main_step_9
    main_step_10
    main_step_11
    main_step_12
    main_step_13
    main_step_14
    main_step_15
    worker_1_step_0
    worker_1_step_1
    worker_1_step_2
    worker_1_step_3
    worker_1_step_4
    worker_1_step_5
    worker_2_step_0
    worker_2_step_1
    worker_2_step_2
    worker_2_step_3
    worker_2_step_4
    worker_2_step_5
    worker_3_step_0
    worker_3_step_1
    worker_3_step_2
    worker_3_step_3
    worker_3_step_4
    worker_3_step_5
    worker_4_step_0
    worker_4_step_1
    worker_4_step_2
    worker_4_step_3
    worker_4_step_4
    worker_4_step_5
    worker_5_step_0
    worker_5_step_1
    worker_5_step_2
    worker_5_step_3
    worker_5_step_4
    worker_5_step_5
  - task)

  (:init
    (task_completed main_step_0)
    (is_main main_step_1)
    (next_task main_step_0 main_step_1)
    (is_main main_step_2)
    (next_task main_step_1 main_step_2)
    (is_main main_step_3)
    (next_task main_step_2 main_step_3)
    (is_main main_step_4)
    (next_task main_step_3 main_step_4)
    (is_main main_step_5)
    (next_task main_step_4 main_step_5)
    (is_main main_step_6)
    (next_task main_step_5 main_step_6)
    (is_main main_step_7)
    (next_task main_step_6 main_step_7)
    (is_main main_step_8)
    (next_task main_step_7 main_step_8)
    (is_main main_step_9)
    (next_task main_step_8 main_step_9)
    (is_main main_step_10)
    (next_task main_step_9 main_step_10)
    (is_main main_step_11)
    (next_task main_step_10 main_step_11)
    (is_main main_step_12)
    (next_task main_step_11 main_step_12)
    (is_main main_step_13)
    (next_task main_step_12 main_step_13)
    (is_main main_step_14)
    (next_task main_step_13 main_step_14)
    (is_main main_step_15)
    (next_task main_step_14 main_step_15)
    (task_completed worker_1_step_0)
    (next_task worker_1_step_0 worker_1_step_1)
    (belongs_to_branch worker_1_step_1 worker_1_step_5)
    (next_task worker_1_step_1 worker_1_step_2)
    (belongs_to_branch worker_1_step_2 worker_1_step_5)
    (next_task worker_1_step_2 worker_1_step_3)
    (belongs_to_branch worker_1_step_3 worker_1_step_5)
    (next_task worker_1_step_3 worker_1_step_4)
    (belongs_to_branch worker_1_step_4 worker_1_step_5)
    (next_task worker_1_step_4 worker_1_step_5)
    (belongs_to_branch worker_1_step_5 worker_1_step_5)
    (task_completed worker_2_step_0)
    (next_task worker_2_step_0 worker_2_step_1)
    (belongs_to_branch worker_2_step_1 worker_2_step_5)
    (next_task worker_2_step_1 worker_2_step_2)
    (belongs_to_branch worker_2_step_2 worker_2_step_5)
    (next_task worker_2_step_2 worker_2_step_3)
    (belongs_to_branch worker_2_step_3 worker_2_step_5)
    (next_task worker_2_step_3 worker_2_step_4)
    (belongs_to_branch worker_2_step_4 worker_2_step_5)
    (next_task worker_2_step_4 worker_2_step_5)
    (belongs_to_branch worker_2_step_5 worker_2_step_5)
    (task_completed worker_3_step_0)
    (next_task worker_3_step_0 worker_3_step_1)
    (belongs_to_branch worker_3_step_1 worker_3_step_5)
    (next_task worker_3_step_1 worker_3_step_2)
    (belongs_to_branch worker_3_step_2 worker_3_step_5)
    (next_task worker_3_step_2 worker_3_step_3)
    (belongs_to_branch worker_3_step_3 worker_3_step_5)
    (next_task worker_3_step_3 worker_3_step_4)
    (belongs_to_branch worker_3_step_4 worker_3_step_5)
    (next_task worker_3_step_4 worker_3_step_5)
    (belongs_to_branch worker_3_step_5 worker_3_step_5)
    (task_completed worker_4_step_0)
    (next_task worker_4_step_0 worker_4_step_1)
    (belongs_to_branch worker_4_step_1 worker_4_step_5)
    (next_task worker_4_step_1 worker_4_step_2)
    (belongs_to_branch worker_4_step_2 worker_4_step_5)
    (next_task worker_4_step_2 worker_4_step_3)
    (belongs_to_branch worker_4_step_3 worker_4_step_5)
    (next_task worker_4_step_3 worker_4_step_4)
    (belongs_to_branch worker_4_step_4 worker_4_step_5)
    (next_task worker_4_step_4 worker_4_step_5)
    (belongs_to_branch worker_4_step_5 worker_4_step_5)
    (task_completed worker_5_step_0)
    (next_task worker_5_step_0 worker_5_step_1)
    (belongs_to_branch worker_5_step_1 worker_5_step_5)
    (next_task worker_5_step_1 worker_5_step_2)
    (belongs_to_branch worker_5_step_2 worker_5_step_5)
    (next_task worker_5_step_2 worker_5_step_3)
    (belongs_to_branch worker_5_step_3 worker_5_step_5)
    (next_task worker_5_step_3 worker_5_step_4)
    (belongs_to_branch worker_5_step_4 worker_5_step_5)
    (next_task worker_5_step_4 worker_5_step_5)
    (belongs_to_branch worker_5_step_5 worker_5_step_5)
    (requires_cycle main_step_1 worker_1_step_5)
    (requires_cycle main_step_2 worker_2_step_5)
    (requires_cycle main_step_3 worker_3_step_5)
    (requires_cycle main_step_4 worker_4_step_5)
    (requires_cycle main_step_5 worker_5_step_5)
    (requires_cycle main_step_6 worker_1_step_5)
    (requires_cycle main_step_7 worker_2_step_5)
    (requires_cycle main_step_8 worker_3_step_5)
    (requires_cycle main_step_9 worker_4_step_5)
    (requires_cycle main_step_10 worker_5_step_5)
    (requires_cycle main_step_11 worker_1_step_5)
    (requires_cycle main_step_12 worker_2_step_5)
    (requires_cycle main_step_13 worker_3_step_5)
    (requires_cycle main_step_14 worker_4_step_5)
    (requires_cycle main_step_15 worker_5_step_5)
  )

  (:goal (and
    (task_completed main_step_15)
  ))
)