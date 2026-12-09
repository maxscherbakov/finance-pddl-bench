(define (domain linear-parallel)
  (:requirements :strips :typing :adl)
  (:types task level)

  (:predicates
    (charge_level ?l - level)
    (next_level ?high - level ?low - level)
    (max_level ?l - level)
    (task_completed ?t - task)
    (next_task ?t1 - task ?t2 - task)
  )

  (:action execute_task
    :parameters (?t_prev - task ?t_next - task ?l_curr - level ?l_next - level)
    :precondition (and
        (task_completed ?t_prev)
        (next_task ?t_prev ?t_next)
        
        ;; Battery check
        (charge_level ?l_curr)
        (next_level ?l_curr ?l_next)
    )
    :effect (and
        (task_completed ?t_next)
        (not (charge_level ?l_curr))
        (charge_level ?l_next)
    )
  )

  (:action recharge
    :parameters (?l_curr - level ?l_max - level)
    :precondition (and
        (charge_level ?l_curr)
        (max_level ?l_max)
        (not (charge_level ?l_max))
    )
    :effect (and
        (not (charge_level ?l_curr))
        (charge_level ?l_max)
    )
  )
)