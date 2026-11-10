import os
import copy
import random
import re
from pddl_expander import parse_pddl, unparse_pddl
from downward_utils import run_fast_downward 

# ==========================================
# 1. БИЗНЕС-СЛОВАРИ (Финансовый домен / Банкинг)
# ==========================================

# Базовые термины графа
BASE_MAPPING = {
    'task': 'workflow_step',                     # Базовый тип
    'next_task': 'next_step',                    # Базовое ребро
    'execute_task': 'process_standard_step',     # Базовое действие (80%)
    'transition_mode': 'transition_channel',     # Предикат выбора клона
    'type_mode': 'channel_type'                  # Тип мода
}

# Расширенные типы (20%) - 30 элементов с запасом
SEMANTIC_TYPES = [
    'risk_assessment_step', 'compliance_check_step', 'legal_review_step', 'financial_audit_step', 
    'credit_scoring_step', 'identity_verification_step', 'collateral_evaluation_step', 
    'management_approval_step', 'document_preparation_step', 'contract_signing_step', 
    'funds_disbursement_step', 'account_setup_step', 'regulatory_reporting_step', 
    'fraud_detection_step', 'tax_verification_step', 'insurance_processing_step', 
    'syndication_review_step', 'treasury_clearance_step', 'guarantor_check_step', 
    'margin_validation_step', 'cross_border_clearance_step', 'escrow_setup_step', 
    'notary_certification_step', 'portfolio_allocation_step', 'settlement_execution_step',
    'kyc_update_step', 'aml_investigation_step', 'credit_committee_step', 'board_resolution_step', 'final_audit_step'
]

# Расширенные предикаты (условия) - 30 элементов
SEMANTIC_PREDICATES = [
    'is_vip_client', 'aml_cleared', 'kyc_completed', 'requires_board_approval', 
    'credit_history_clean', 'collateral_sufficient', 'fraud_check_passed', 'docs_notarized', 
    'income_verified', 'tax_records_valid', 'insurance_approved', 'funds_reserved', 
    'signature_verified', 'is_corporate_entity', 'audit_passed', 'risk_score_acceptable', 
    'compliance_cleared', 'legal_review_done', 'guarantor_approved', 'margin_met', 
    'sanctions_cleared', 'biometrics_verified', 'fatca_crs_reported', 'scoring_model_passed', 
    'is_cross_border_tx', 'debt_ratio_optimal', 'credit_limit_approved', 'blacklist_checked', 'funds_origin_proved', 'pledge_registered'
]

# Расширенные действия (Клоны) - 30 элементов
SEMANTIC_ACTIONS = [
    'process_vip_step', 'process_high_risk_step', 'process_corporate_step', 'process_foreign_step', 
    'process_secured_loan_step', 'process_unsecured_loan_step', 'process_retail_step', 'process_sme_step', 
    'process_syndicated_step', 'process_restructuring_step', 'process_compliance_alert_step', 
    'process_audit_escalation_step', 'process_legal_exception_step', 'process_fraud_investigation_step', 
    'process_urgent_step', 'process_backoffice_step', 'process_clearing_step', 'process_settlement_step', 
    'process_treasury_step', 'process_nostro_step', 'process_regulatory_step', 'process_margin_call_step', 
    'process_liquidation_step', 'process_collection_step', 'process_write_off_step',
    'process_escalation_step', 'process_manual_review_step', 'process_automated_step', 'process_priority_step', 'process_deferral_step'
]

# Режимы перехода (Моды) - 30 элементов
SEMANTIC_MODES = [
    'vip_channel', 'high_risk_channel', 'corporate_channel', 'foreign_channel', 
    'secured_channel', 'unsecured_channel', 'retail_channel', 'sme_channel', 
    'syndicated_channel', 'restructuring_channel', 'compliance_channel', 'audit_channel', 
    'legal_channel', 'fraud_channel', 'urgent_channel', 'backoffice_channel', 
    'clearing_channel', 'settlement_channel', 'treasury_channel', 'nostro_channel', 
    'regulatory_channel', 'margin_channel', 'liquidation_channel', 'collection_channel', 'write_off_channel',
    'escalation_channel', 'manual_channel', 'automated_channel', 'priority_channel', 'deferral_channel'
]

# Семантические суффиксы для конкретных тасок (объектов)
SEMANTIC_TASK_NAMES = [
    'verify_id', 'check_score', 'appraise_asset', 'draft_contract', 'sign_nda', 
    'approve_terms', 'transfer_cash', 'book_trade', 'run_aml', 'check_sanctions',
    'notify_client', 'freeze_account', 'issue_card', 'open_acc', 'close_acc'
]


# ==========================================
# 2. ЯДРО МАППЕРА
# ==========================================
class SemanticMapper:
    def __init__(self, domain_ast, problem_ast, seed=42):
        self.domain = copy.deepcopy(domain_ast)
        self.problem = copy.deepcopy(problem_ast)
        self.rng = random.Random(seed)
        
        self.exact_mapping = copy.deepcopy(BASE_MAPPING)
        self.obj_mapping = {}

    def _build_mappings(self):
        # 1. Генерируем маппинг абстракций (по индексу)
        for i in range(len(SEMANTIC_TYPES)):
            self.exact_mapping[f'ext_type_{i}'] = SEMANTIC_TYPES[i]
            self.exact_mapping[f'ext_pred_{i}'] = SEMANTIC_PREDICATES[i]
            self.exact_mapping[f'execute_task_clone_{i}'] = SEMANTIC_ACTIONS[i]
            self.exact_mapping[f'mode_{i}'] = SEMANTIC_MODES[i]

        # 2. Ищем все объекты в проблеме (секция :objects)
        obj_sec = next((item for item in self.problem if isinstance(item, list) and item and item[0] == ':objects'), None)
        if obj_sec:
            # Извлекаем названия всех абстрактных тасок
            abstract_objects = []
            for token in obj_sec[1:]:
                if token == '-': break # Дошли до типизации
                if isinstance(token, str) and 'task' in token:
                    abstract_objects.append(token)
            
            # Маппим каждую таску: phase_1_branch_2_task_3 -> step_p1_b2_t3_verify_id
            for obj in abstract_objects:
                clean_name = obj.replace('phase_', 'p').replace('_branch_', '_b').replace('_task_', '_t')
                semantic_suffix = self.rng.choice(SEMANTIC_TASK_NAMES)
                self.obj_mapping[obj] = f"op_{clean_name}_{semantic_suffix}"

    def _replace_in_ast(self, ast):
        """Рекурсивная точечная замена токенов в AST дереве."""
        if isinstance(ast, list):
            for i in range(len(ast)):
                if isinstance(ast[i], list):
                    self._replace_in_ast(ast[i])
                elif isinstance(ast[i], str):
                    token = ast[i]
                    # Приоритет 1: Объекты графа
                    if token in self.obj_mapping:
                        ast[i] = self.obj_mapping[token]
                    # Приоритет 2: Типы, предикаты, действия
                    elif token in self.exact_mapping:
                        ast[i] = self.exact_mapping[token]


    def apply(self):
        self._build_mappings()
        self._replace_in_ast(self.domain)
        self._replace_in_ast(self.problem)
        return self.domain, self.problem

def apply_semantics_and_replan(folder_path, output_path, planner_dir='downward', seed=42):
    """
    Читает абстрактные файлы, применяет бизнес-семантику к AST и 
    запускает Fast Downward для генерации заземленного плана.
    """
    os.makedirs(output_path, exist_ok=True)

    in_domain = os.path.join(folder_path, 'domain.pddl')
    in_problem = os.path.join(folder_path, 'problem.pddl')

    if not os.path.exists(in_domain) or not os.path.exists(in_problem):
        print(f"[SKIP] Нет исходных файлов в {folder_path}")
        return None

    # 1. Читаем абстрактный AST
    with open(in_domain, 'r', encoding='utf-8') as f:
        dom_ast = parse_pddl(f.read())
    with open(in_problem, 'r', encoding='utf-8') as f:
        prob_ast = parse_pddl(f.read())

    # 2. Применяем семантику к домену и проблеме
    mapper = SemanticMapper(dom_ast, prob_ast, seed=seed)
    new_dom_ast, new_prob_ast = mapper.apply()

    out_domain = os.path.join(output_path, 'domain.pddl')
    out_problem = os.path.join(output_path, 'problem.pddl')
    out_plan = os.path.join(output_path, 'gold_plan.txt')

    # 3. Сохраняем семантические файлы
    with open(out_domain, 'w', encoding='utf-8') as f:
        f.write(unparse_pddl(new_dom_ast))
    with open(out_problem, 'w', encoding='utf-8') as f:
        f.write(unparse_pddl(new_prob_ast))
        
    # 4. Вызываем Fast Downward на новых файлах
    result = run_fast_downward(
        domain_file=out_domain, 
        problem_file=out_problem, 
        plan_file=out_plan, 
        mode='lama-first',
        planner_dir=planner_dir
    )
    
    if result['success']:
        print(f"[SEMANTIC OK] Заземлено: {output_path} | Длина плана: {result['steps']}")
    else:
        print(f"[SEMANTIC FAIL] Ошибка планировщика в: {output_path}")
        
    return result