(define (problem pc-b2-c3-d5)
  (:domain producer_consumer)
  (:objects
    main_step_0
    main_step_1
    main_step_2
    main_step_3
    main_step_4
    main_step_5
    main_step_6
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
    (requires_cycle main_step_1 worker_1_step_5)
    (requires_cycle main_step_2 worker_2_step_5)
    (requires_cycle main_step_3 worker_1_step_5)
    (requires_cycle main_step_4 worker_2_step_5)
    (requires_cycle main_step_5 worker_1_step_5)
    (requires_cycle main_step_6 worker_2_step_5)
  )

  (:goal (and
    (task_completed main_step_6)
  ))
)