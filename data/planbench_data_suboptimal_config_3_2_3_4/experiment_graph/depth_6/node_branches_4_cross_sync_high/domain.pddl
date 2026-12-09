(define (domain tree_traversal)
  (:requirements :strips :typing :adl)
  (:types task)

  (:predicates
    (task_completed ?t - task)
    (next_task ?t1 - task ?t2 - task)
    (depends_on ?t1 - task ?t2 - task)
  )

  (:action execute_task
    :parameters (?t_prev - task ?t_next - task)
    :precondition (and
        (task_completed ?t_prev)
        (next_task ?t_prev ?t_next)

        ;; Проверка горизонтальных зависимостей (ADL)
        (forall (?req - task)
            (imply (depends_on ?t_next ?req)
                   (task_completed ?req)))
    )
    :effect (and
        (task_completed ?t_next)
    )
  )
)