(define (domain business-process-n20)
  (:requirements :strips :typing :adl)
  (:types phase task)

  (:constants
    p_planning p_development p_rollout - phase
    ;; Critical end-tasks used in transition logic
    t_management_planning_end t_it_planning_end t_marketing_planning_end - task
    t_hr_planning_end t_finance_planning_end t_legal_planning_end - task
    t_sales_planning_end t_research_planning_end t_engineering_planning_end - task
    t_design_planning_end t_product_planning_end t_operations_planning_end - task
    t_logistics_planning_end t_support_planning_end t_security_planning_end - task
    t_compliance_planning_end t_qa_planning_end t_procurement_planning_end - task
    t_facilities_planning_end t_strategy_planning_end t_management_development_end - task
    t_it_development_end t_marketing_development_end t_hr_development_end - task
    t_finance_development_end t_legal_development_end t_sales_development_end - task
    t_research_development_end t_engineering_development_end t_design_development_end - task
    t_product_development_end t_operations_development_end t_logistics_development_end - task
    t_support_development_end t_security_development_end t_compliance_development_end - task
    t_qa_development_end t_procurement_development_end t_facilities_development_end - task
    t_strategy_development_end t_management_rollout_end t_it_rollout_end - task
    t_marketing_rollout_end t_hr_rollout_end t_finance_rollout_end - task
    t_legal_rollout_end t_sales_rollout_end t_research_rollout_end - task
    t_engineering_rollout_end t_design_rollout_end t_product_rollout_end - task
    t_operations_rollout_end t_logistics_rollout_end t_support_rollout_end - task
    t_security_rollout_end t_compliance_rollout_end t_qa_rollout_end - task
    t_procurement_rollout_end t_facilities_rollout_end t_strategy_rollout_end - task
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

  (:action advance_planning_to_development
    :parameters ()
    :precondition (and 
        (phase_active p_planning)
        (task_completed t_management_planning_end)
        (task_completed t_it_planning_end)
        (task_completed t_marketing_planning_end)
        (task_completed t_hr_planning_end)
        (task_completed t_finance_planning_end)
        (task_completed t_legal_planning_end)
        (task_completed t_sales_planning_end)
        (task_completed t_research_planning_end)
        (task_completed t_engineering_planning_end)
        (task_completed t_design_planning_end)
        (task_completed t_product_planning_end)
        (task_completed t_operations_planning_end)
        (task_completed t_logistics_planning_end)
        (task_completed t_support_planning_end)
        (task_completed t_security_planning_end)
        (task_completed t_compliance_planning_end)
        (task_completed t_qa_planning_end)
        (task_completed t_procurement_planning_end)
        (task_completed t_facilities_planning_end)
        (task_completed t_strategy_planning_end)
    )
    :effect (and 
        (not (phase_active p_planning))
        (phase_active p_development)
    )
  )

  (:action advance_development_to_rollout
    :parameters ()
    :precondition (and 
        (phase_active p_development)
        (task_completed t_management_development_end)
        (task_completed t_it_development_end)
        (task_completed t_marketing_development_end)
        (task_completed t_hr_development_end)
        (task_completed t_finance_development_end)
        (task_completed t_legal_development_end)
        (task_completed t_sales_development_end)
        (task_completed t_research_development_end)
        (task_completed t_engineering_development_end)
        (task_completed t_design_development_end)
        (task_completed t_product_development_end)
        (task_completed t_operations_development_end)
        (task_completed t_logistics_development_end)
        (task_completed t_support_development_end)
        (task_completed t_security_development_end)
        (task_completed t_compliance_development_end)
        (task_completed t_qa_development_end)
        (task_completed t_procurement_development_end)
        (task_completed t_facilities_development_end)
        (task_completed t_strategy_development_end)
    )
    :effect (and 
        (not (phase_active p_development))
        (phase_active p_rollout)
    )
  )

)
