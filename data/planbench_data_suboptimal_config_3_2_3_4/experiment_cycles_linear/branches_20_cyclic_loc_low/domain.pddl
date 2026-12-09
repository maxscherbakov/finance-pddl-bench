(define (domain linear-parallel)
  (:requirements :strips :typing :adl)
  (:types task location)

  (:predicates
    (at ?loc - location)
    (branch_at ?t - task ?loc - location)
    (task_completed ?t - task)
    (next_task ?t1 - task ?t2 - task)
  )

  (:action execute_task
    :parameters (?t_prev - task ?t_next - task ?loc - location)
    :precondition (and
        (task_completed ?t_prev)
        (next_task ?t_prev ?t_next)
        
        ;; Location check
        (at ?loc)
        (branch_at ?t_next ?loc)
    )
    :effect (and
        (task_completed ?t_next)
    )
  )

  (:action move
    :parameters (?from - location ?to - location)
    :precondition (and
        (at ?from)
    )
    :effect (and
        (not (at ?from))
        (at ?to)
    )
  )
)