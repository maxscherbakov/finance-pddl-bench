(define (domain business-process-n20)
  (:requirements :strips :typing :adl)
  (:types phase task)

  (:constants
    phase_1 phase_2 phase_3 - phase
    ;; Critical end-tasks used in transition logic
    phase_1_branch_1_task_end phase_1_branch_2_task_end phase_1_branch_3_task_end - task
    phase_1_branch_4_task_end phase_1_branch_5_task_end phase_1_branch_6_task_end - task
    phase_1_branch_7_task_end phase_1_branch_8_task_end phase_1_branch_9_task_end - task
    phase_1_branch_10_task_end phase_1_branch_11_task_end phase_1_branch_12_task_end - task
    phase_1_branch_13_task_end phase_1_branch_14_task_end phase_1_branch_15_task_end - task
    phase_1_branch_16_task_end phase_1_branch_17_task_end phase_1_branch_18_task_end - task
    phase_1_branch_19_task_end phase_1_branch_20_task_end phase_2_branch_1_task_end - task
    phase_2_branch_2_task_end phase_2_branch_3_task_end phase_2_branch_4_task_end - task
    phase_2_branch_5_task_end phase_2_branch_6_task_end phase_2_branch_7_task_end - task
    phase_2_branch_8_task_end phase_2_branch_9_task_end phase_2_branch_10_task_end - task
    phase_2_branch_11_task_end phase_2_branch_12_task_end phase_2_branch_13_task_end - task
    phase_2_branch_14_task_end phase_2_branch_15_task_end phase_2_branch_16_task_end - task
    phase_2_branch_17_task_end phase_2_branch_18_task_end phase_2_branch_19_task_end - task
    phase_2_branch_20_task_end phase_3_branch_1_task_end phase_3_branch_2_task_end - task
    phase_3_branch_3_task_end phase_3_branch_4_task_end phase_3_branch_5_task_end - task
    phase_3_branch_6_task_end phase_3_branch_7_task_end phase_3_branch_8_task_end - task
    phase_3_branch_9_task_end phase_3_branch_10_task_end phase_3_branch_11_task_end - task
    phase_3_branch_12_task_end phase_3_branch_13_task_end phase_3_branch_14_task_end - task
    phase_3_branch_15_task_end phase_3_branch_16_task_end phase_3_branch_17_task_end - task
    phase_3_branch_18_task_end phase_3_branch_19_task_end phase_3_branch_20_task_end - task
  )

  (:predicates
    (depends_on ?t1 - task ?t2 - task)
    (phase_active ?p - phase)
    (task_completed ?t - task)
    (next_task ?t1 - task ?t2 - task)
    (task_in_phase ?t - task ?p - phase)
  )

  (:action execute_task
    :parameters (?p - phase ?t_prev - task ?t_next - task)
    :precondition (and 
        (phase_active ?p)
        (forall (?req - task)
            (imply (depends_on ?t_next ?req)
                   (task_completed ?req)))
        (task_in_phase ?t_next ?p)
        (task_completed ?t_prev)
        (next_task ?t_prev ?t_next)
    )
    :effect (and 
        (task_completed ?t_next)
        )
  )

  (:action advance_phase_1_to_phase_2
    :parameters ()
    :precondition (and 
        (phase_active phase_1)
        (task_completed phase_1_branch_1_task_end)
        (task_completed phase_1_branch_2_task_end)
        (task_completed phase_1_branch_3_task_end)
        (task_completed phase_1_branch_4_task_end)
        (task_completed phase_1_branch_5_task_end)
        (task_completed phase_1_branch_6_task_end)
        (task_completed phase_1_branch_7_task_end)
        (task_completed phase_1_branch_8_task_end)
        (task_completed phase_1_branch_9_task_end)
        (task_completed phase_1_branch_10_task_end)
        (task_completed phase_1_branch_11_task_end)
        (task_completed phase_1_branch_12_task_end)
        (task_completed phase_1_branch_13_task_end)
        (task_completed phase_1_branch_14_task_end)
        (task_completed phase_1_branch_15_task_end)
        (task_completed phase_1_branch_16_task_end)
        (task_completed phase_1_branch_17_task_end)
        (task_completed phase_1_branch_18_task_end)
        (task_completed phase_1_branch_19_task_end)
        (task_completed phase_1_branch_20_task_end)
    )
    :effect (and 
        (not (phase_active phase_1))
        (phase_active phase_2)
    )
  )

  (:action advance_phase_2_to_phase_3
    :parameters ()
    :precondition (and 
        (phase_active phase_2)
        (task_completed phase_2_branch_1_task_end)
        (task_completed phase_2_branch_2_task_end)
        (task_completed phase_2_branch_3_task_end)
        (task_completed phase_2_branch_4_task_end)
        (task_completed phase_2_branch_5_task_end)
        (task_completed phase_2_branch_6_task_end)
        (task_completed phase_2_branch_7_task_end)
        (task_completed phase_2_branch_8_task_end)
        (task_completed phase_2_branch_9_task_end)
        (task_completed phase_2_branch_10_task_end)
        (task_completed phase_2_branch_11_task_end)
        (task_completed phase_2_branch_12_task_end)
        (task_completed phase_2_branch_13_task_end)
        (task_completed phase_2_branch_14_task_end)
        (task_completed phase_2_branch_15_task_end)
        (task_completed phase_2_branch_16_task_end)
        (task_completed phase_2_branch_17_task_end)
        (task_completed phase_2_branch_18_task_end)
        (task_completed phase_2_branch_19_task_end)
        (task_completed phase_2_branch_20_task_end)
    )
    :effect (and 
        (not (phase_active phase_2))
        (phase_active phase_3)
    )
  )

)
