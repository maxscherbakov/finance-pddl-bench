(define (domain producer_consumer)
  (:requirements :strips :typing :adl)
  (:types task)

  (:predicates
    (task_completed ?t - task)
    (next_task ?t1 - task ?t2 - task)
    
    (is_main ?t - task)
    (requires_cycle ?m_step - task ?w_leaf - task)
    (belongs_to_branch ?w_task - task ?w_leaf - task)
  )

  (:action execute_worker_task
    :parameters (?t_prev - task ?t_next - task)
    :precondition (and
        (not (is_main ?t_next))
        (task_completed ?t_prev)
        (next_task ?t_prev ?t_next)
    )
    :effect (and
        (task_completed ?t_next)
    )
  )

  (:action execute_main_and_reset
    :parameters (?m_prev - task ?m_next - task ?w_leaf - task)
    :precondition (and
        (is_main ?m_next)
        (task_completed ?m_prev)
        (next_task ?m_prev ?m_next)
        
        ;; Main-шаг требует, чтобы рабочая ветка (leaf) была завершена
        (requires_cycle ?m_next ?w_leaf)
        (task_completed ?w_leaf)
    )
    :effect (and
        (task_completed ?m_next)
        
        ;; Сбрасываем всю рабочую ветку (кроме стартового шага), используя ADL
        (forall (?w - task)
            (when (belongs_to_branch ?w ?w_leaf)
                  (not (task_completed ?w))))
    )
  )
)