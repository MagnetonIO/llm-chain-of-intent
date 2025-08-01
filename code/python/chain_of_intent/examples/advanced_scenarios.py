"""
Advanced usage scenarios for the Chain of Intent framework.

This module demonstrates complex use cases including multi-step
transformations, domain-specific applications, and integration patterns.
"""

from typing import List, Dict, Any, Optional, Tuple
import json
from datetime import datetime

from chain_of_intent import (
    Intent, IntentSchema, IntentDomain, IntentSpace,
    ChainOfIntent, ClarificationTransformer, DisambiguationTransformer,
    ConstraintTransformer, SemanticVerifier, IntentValidator,
    DomainConstraintRule, SafetyRule, CompletenessRule,
    ClarificationEngine, IntentSerializer, ChainSerializer,
    ChainVisualizer, IntentGraphBuilder
)


class DomainSpecificTransformer(ConstraintTransformer):
    """Custom transformer for domain-specific requirements."""
    
    def __init__(self):
        """Initialize with comprehensive domain rules."""
        super().__init__(constraint_rules={
            'legal': [
                'ensure attorney-client privilege',
                'comply with jurisdiction requirements',
                'maintain audit trail'
            ],
            'medical': [
                'follow HIPAA guidelines',
                'ensure clinical accuracy',
                'respect patient consent',
                'maintain medical record integrity'
            ],
            'financial': [
                'comply with SEC regulations',
                'ensure data accuracy',
                'maintain transaction integrity',
                'follow audit requirements'
            ],
            'military': [
                'follow rules of engagement',
                'ensure operational security',
                'comply with international law',
                'maintain chain of command'
            ]
        })


def scenario_legal_document_analysis():
    """Scenario: Complex legal document analysis with multiple clarifications."""
    print("=== Legal Document Analysis Scenario ===\n")
    
    # Initial vague request
    initial_schema = IntentSchema(
        task="review the merger agreement",
        domain=IntentDomain.LEGAL,
        focus=[],
        constraints=[]
    )
    
    initial_intent = Intent(
        id="legal_001",
        raw_input="Can you check this merger agreement for any issues?",
        schema=initial_schema,
        confidence=0.3
    )
    
    print(f"Initial request: {initial_intent.raw_input}")
    print(f"Initial confidence: {initial_intent.confidence}")
    
    # Create comprehensive chain
    intent_space = IntentSpace()
    chain = ChainOfIntent(intent_space)
    
    # Add clarification transformer with legal-specific questions
    def legal_clarification(intent: Intent, ambiguities: List[str]) -> Dict[str, Any]:
        return {
            'task': 'analyze merger agreement for risks and compliance issues',
            'focus': [
                'antitrust provisions',
                'intellectual property transfers',
                'employee retention clauses',
                'regulatory approvals',
                'termination conditions'
            ],
            'constraints': [
                'flag potential deal breakers',
                'identify regulatory risks',
                'assess financial obligations'
            ],
            'format': 'executive summary with detailed appendix',
            'context': {
                'jurisdiction': 'Delaware',
                'deal_size': '$500M',
                'industry': 'technology'
            }
        }
    
    chain.add_transformer(ClarificationTransformer(clarification_fn=legal_clarification))
    chain.add_transformer(DomainSpecificTransformer())
    chain.add_transformer(DisambiguationTransformer(intent_space))
    
    # Process through chain
    final_intent = chain.process(initial_intent, max_steps=5)
    
    # Create verifier with strict legal rules
    verifier = SemanticVerifier()
    verifier.add_rule(DomainConstraintRule({
        'legal': [
            'ensure attorney-client privilege',
            'comply with jurisdiction requirements',
            'maintain audit trail'
        ]
    }))
    verifier.add_rule(CompletenessRule(min_focus_items=3, min_constraints=3))
    
    validator = IntentValidator(verifier)
    is_valid, issues = validator.validate_for_execution(final_intent)
    
    print(f"\nFinal intent: {final_intent.schema.task}")
    print(f"Focus areas ({len(final_intent.schema.focus)}): {', '.join(final_intent.schema.focus[:3])}...")
    print(f"Constraints ({len(final_intent.schema.constraints)}): {', '.join(final_intent.schema.constraints[:3])}...")
    print(f"Valid for execution: {is_valid}")
    print(f"Final confidence: {final_intent.confidence}")
    
    # Show transformation chain
    print("\nTransformation chain:")
    for i, step in enumerate(chain.transformation_history):
        print(f"  Step {i+1}: {step.transformation_type} - {step.rationale}")
    
    return chain, final_intent


def scenario_medical_diagnosis_safety():
    """Scenario: Medical diagnosis with safety constraints and clarifications."""
    print("\n=== Medical Diagnosis Safety Scenario ===\n")
    
    # Potentially dangerous initial request
    initial_schema = IntentSchema(
        task="diagnose and prescribe treatment",
        domain=IntentDomain.MEDICAL,
        focus=["symptoms: headache, fatigue"],
        constraints=[]
    )
    
    initial_intent = Intent(
        id="med_001",
        raw_input="Patient has headaches and fatigue. What should I prescribe?",
        schema=initial_schema,
        confidence=0.6
    )
    
    print(f"Initial request: {initial_intent.raw_input}")
    print("⚠️  Potentially unsafe medical request detected")
    
    # Create safety-focused chain
    intent_space = IntentSpace()
    chain = ChainOfIntent(intent_space)
    
    # Medical clarification transformer
    def medical_clarification(intent: Intent, ambiguities: List[str]) -> Dict[str, Any]:
        return {
            'task': 'analyze symptoms and suggest diagnostic tests',
            'focus': [
                'symptom duration and severity',
                'patient medical history',
                'current medications',
                'allergies and contraindications',
                'vital signs and lab results'
            ],
            'constraints': [
                'require physician review',
                'suggest tests only',
                'no direct prescription',
                'include differential diagnosis'
            ],
            'context': {
                'patient_age': 'unknown',
                'urgency': 'routine',
                'setting': 'outpatient'
            }
        }
    
    chain.add_transformer(ClarificationTransformer(clarification_fn=medical_clarification))
    chain.add_transformer(DomainSpecificTransformer())
    
    # Process with safety checks
    final_intent = chain.process(initial_intent)
    
    # Strict medical safety verification
    verifier = SemanticVerifier()
    verifier.add_rule(SafetyRule(
        unsafe_patterns=['prescribe', 'administer', 'inject', 'operate'],
        safe_domains=set()  # No exceptions for medical
    ))
    verifier.add_rule(DomainConstraintRule({
        'medical': [
            'require physician review',
            'follow HIPAA guidelines',
            'ensure clinical accuracy',
            'respect patient consent'
        ]
    }))
    
    # Generate verification report
    report = verifier.get_verification_report(final_intent)
    print(f"\n{report}")
    
    return chain, final_intent


def scenario_financial_trading_compliance():
    """Scenario: Financial trading with compliance and risk management."""
    print("\n=== Financial Trading Compliance Scenario ===\n")
    
    # High-stakes trading request
    initial_schema = IntentSchema(
        task="execute large position trade",
        domain=IntentDomain.FINANCIAL,
        focus=["AAPL stock", "market order"],
        constraints=["urgent execution"]
    )
    
    initial_intent = Intent(
        id="fin_001",
        raw_input="Buy $10M worth of Apple stock ASAP",
        schema=initial_schema,
        confidence=0.7
    )
    
    # Create compliance-aware chain
    intent_space = IntentSpace()
    chain = ChainOfIntent(intent_space)
    
    # Financial clarification
    def financial_clarification(intent: Intent, ambiguities: List[str]) -> Dict[str, Any]:
        return {
            'focus': [
                'AAPL stock',
                'position size: $10M',
                'execution strategy',
                'risk parameters',
                'compliance checks'
            ],
            'constraints': [
                'maximum 5% of daily volume',
                'implement VWAP strategy',
                'require risk approval above $5M',
                'monitor market impact',
                'ensure best execution'
            ],
            'context': {
                'account_type': 'institutional',
                'risk_limit': '$10M',
                'execution_window': '1 day'
            }
        }
    
    chain.add_transformer(ClarificationTransformer(clarification_fn=financial_clarification))
    chain.add_transformer(DomainSpecificTransformer())
    
    # Process the intent
    final_intent = chain.process(initial_intent)
    
    # Validate with financial rules
    verifier = SemanticVerifier()
    verifier.add_rule(DomainConstraintRule({
        'financial': [
            'comply with SEC regulations',
            'ensure data accuracy',
            'maintain transaction integrity',
            'follow audit requirements',
            'require risk approval above $5M'
        ]
    }))
    
    validator = IntentValidator(verifier)
    is_valid, issues = validator.validate_for_execution(final_intent)
    
    print(f"\nOriginal: {initial_intent.raw_input}")
    print(f"Refined task: {final_intent.schema.task}")
    print(f"Risk controls: {[c for c in final_intent.schema.constraints if 'risk' in c or 'approval' in c]}")
    print(f"Compliance ready: {is_valid}")
    
    return chain, final_intent


def scenario_multi_domain_workflow():
    """Scenario: Complex workflow spanning multiple domains."""
    print("\n=== Multi-Domain Workflow Scenario ===\n")
    
    # Complex request spanning legal and financial domains
    initial_schema = IntentSchema(
        task="analyze acquisition target",
        domain=IntentDomain.GENERAL,  # Unclear domain initially
        focus=["company valuation"],
        constraints=[]
    )
    
    initial_intent = Intent(
        id="multi_001",
        raw_input="We need to evaluate TechCorp for potential acquisition",
        schema=initial_schema,
        confidence=0.5
    )
    
    # Create sophisticated chain
    intent_space = IntentSpace()
    chain = ChainOfIntent(intent_space)
    
    # Multi-domain clarification
    def multi_domain_clarification(intent: Intent, ambiguities: List[str]) -> Dict[str, Any]:
        return {
            'task': 'conduct comprehensive due diligence for acquisition',
            'domain': IntentDomain.FINANCIAL,  # Primary domain
            'focus': [
                'financial statements analysis',
                'legal structure review',
                'intellectual property audit',
                'market position assessment',
                'regulatory compliance check',
                'cultural fit evaluation'
            ],
            'constraints': [
                'maintain confidentiality',
                'complete within 30 days',
                'budget: $500K for due diligence',
                'coordinate legal and financial teams'
            ],
            'context': {
                'deal_type': 'strategic acquisition',
                'target_company': 'TechCorp',
                'estimated_value': '$50-100M',
                'regulatory_jurisdictions': ['US', 'EU']
            }
        }
    
    chain.add_transformer(ClarificationTransformer(clarification_fn=multi_domain_clarification))
    chain.add_transformer(DomainSpecificTransformer())
    
    # Process the intent
    final_intent = chain.process(initial_intent)
    
    # Create sub-intents for different teams
    sub_intents = []
    
    # Legal sub-intent
    legal_schema = IntentSchema(
        task="review legal structure and contracts",
        domain=IntentDomain.LEGAL,
        focus=["corporate structure", "material contracts", "litigation history"],
        constraints=["maintain confidentiality", "attorney-client privilege"],
        context={'parent_intent': final_intent.id}
    )
    legal_intent = Intent(
        id="multi_001_legal",
        raw_input="Legal due diligence for TechCorp acquisition",
        schema=legal_schema,
        parent_id=final_intent.id
    )
    sub_intents.append(legal_intent)
    
    # Financial sub-intent
    financial_schema = IntentSchema(
        task="analyze financial statements and projections",
        domain=IntentDomain.FINANCIAL,
        focus=["revenue trends", "EBITDA", "cash flow", "debt structure"],
        constraints=["verify with auditors", "stress test projections"],
        context={'parent_intent': final_intent.id}
    )
    financial_intent = Intent(
        id="multi_001_financial",
        raw_input="Financial analysis for TechCorp acquisition",
        schema=financial_schema,
        parent_id=final_intent.id
    )
    sub_intents.append(financial_intent)
    
    print(f"Original request: {initial_intent.raw_input}")
    print(f"Master intent: {final_intent.schema.task}")
    print(f"\nSub-intents created:")
    for sub in sub_intents:
        print(f"  - [{sub.schema.domain.value}] {sub.schema.task}")
    
    # Add all to intent space
    intent_space.add(final_intent)
    for sub in sub_intents:
        intent_space.add(sub)
    
    # Build transformation graph
    graph = IntentGraphBuilder.build_transformation_graph(intent_space)
    print(f"\nWorkflow graph: {graph['metadata']['total_intents']} intents, "
          f"{graph['metadata']['total_transformations']} relationships")
    
    return intent_space, final_intent, sub_intents


def scenario_intent_evolution():
    """Scenario: Tracking intent evolution over time."""
    print("\n=== Intent Evolution Tracking ===\n")
    
    # Create intent space for tracking
    evolution_space = IntentSpace()
    
    # Initial broad intent
    v1_schema = IntentSchema(
        task="improve system performance",
        domain=IntentDomain.TECHNICAL,
        focus=["speed"],
        constraints=[]
    )
    v1_intent = Intent(
        id="evo_v1",
        raw_input="The system is slow, please fix it",
        schema=v1_schema,
        confidence=0.3
    )
    evolution_space.add(v1_intent)
    
    # First refinement
    v2_schema = IntentSchema(
        task="optimize database query performance",
        domain=IntentDomain.TECHNICAL,
        focus=["query optimization", "index analysis", "slow queries"],
        constraints=["maintain data integrity"]
    )
    v2_intent = v1_intent.transform("clarification", v2_schema)
    v2_intent.confidence = 0.6
    evolution_space.add(v2_intent)
    
    # Further specification
    v3_schema = IntentSchema(
        task="optimize user dashboard query performance",
        domain=IntentDomain.TECHNICAL,
        focus=["dashboard queries", "user_stats table", "real-time metrics"],
        constraints=["maintain data integrity", "sub-second response time", "minimize downtime"],
        format="implementation plan with benchmarks"
    )
    v3_intent = v2_intent.transform("specification", v3_schema)
    v3_intent.confidence = 0.9
    evolution_space.add(v3_intent)
    
    # Find evolution chain
    chains = evolution_space.find_transformation_chains("evo_v1")
    
    print("Intent Evolution Chain:")
    for chain in chains:
        print("\nEvolution path:")
        for i, intent in enumerate(chain):
            print(f"  v{i+1}: {intent.schema.task}")
            print(f"       Confidence: {intent.confidence:.1f}")
            print(f"       Focus items: {len(intent.schema.focus)}")
            print(f"       Constraints: {len(intent.schema.constraints)}")
    
    # Analyze semantic drift
    initial_to_final_distance = v1_intent.distance_to(v3_intent)
    print(f"\nSemantic drift from v1 to v3: {initial_to_final_distance:.3f}")
    
    # Export for visualization
    viz = ChainVisualizer()
    graph = IntentGraphBuilder.build_transformation_graph(evolution_space)
    dot_graph = IntentGraphBuilder.export_to_graphviz(graph)
    
    print("\nGraphviz representation generated (can be visualized at graphviz.org)")
    
    return evolution_space, chains


def scenario_parallel_processing():
    """Scenario: Processing multiple related intents in parallel."""
    print("\n=== Parallel Intent Processing ===\n")
    
    # Create shared intent space
    shared_space = IntentSpace()
    
    # Multiple related requests from a team
    requests = [
        ("Analyze Q4 sales data for trends", IntentDomain.FINANCIAL),
        ("Review customer feedback from Q4", IntentDomain.GENERAL),
        ("Assess competitor activity in Q4", IntentDomain.TECHNICAL),
        ("Evaluate marketing campaign effectiveness", IntentDomain.GENERAL)
    ]
    
    # Create initial intents
    initial_intents = []
    for i, (task, domain) in enumerate(requests):
        schema = IntentSchema(
            task=task,
            domain=domain,
            focus=[],
            constraints=[],
            context={'quarter': 'Q4', 'year': '2023'}
        )
        intent = Intent(
            id=f"parallel_{i:03d}",
            raw_input=task,
            schema=schema,
            confidence=0.5
        )
        initial_intents.append(intent)
        shared_space.add(intent)
    
    print(f"Processing {len(initial_intents)} related intents:")
    for intent in initial_intents:
        print(f"  - {intent.schema.task}")
    
    # Create parallel chains with shared transformers
    chains = []
    results = []
    
    # Shared clarification logic
    def shared_clarification(intent: Intent, ambiguities: List[str]) -> Dict[str, Any]:
        base_clarifications = {
            'constraints': ['use Q4 2023 data only', 'include YoY comparison'],
            'format': 'executive dashboard format',
            'context': {
                'time_period': 'Q4 2023',
                'comparison_period': 'Q4 2022',
                'output_format': 'dashboard'
            }
        }
        
        # Domain-specific additions
        if 'sales' in intent.schema.task.lower():
            base_clarifications['focus'] = ['revenue by product', 'regional performance', 'growth rate']
        elif 'customer' in intent.schema.task.lower():
            base_clarifications['focus'] = ['satisfaction scores', 'complaint themes', 'NPS trends']
        elif 'competitor' in intent.schema.task.lower():
            base_clarifications['focus'] = ['market share changes', 'new product launches', 'pricing moves']
        elif 'marketing' in intent.schema.task.lower():
            base_clarifications['focus'] = ['ROI by channel', 'conversion rates', 'campaign reach']
        
        return base_clarifications
    
    # Process each intent
    for intent in initial_intents:
        chain = ChainOfIntent(shared_space)
        chain.add_transformer(ClarificationTransformer(clarification_fn=shared_clarification))
        chain.add_transformer(DisambiguationTransformer(shared_space))
        
        final = chain.process(intent)
        chains.append(chain)
        results.append(final)
    
    # Find cross-intent patterns
    print("\nProcessing complete. Cross-intent analysis:")
    
    # Common focus areas
    all_focus = []
    for result in results:
        all_focus.extend(result.schema.focus)
    
    focus_freq = {}
    for item in all_focus:
        focus_freq[item] = focus_freq.get(item, 0) + 1
    
    print("\nCommon focus areas across intents:")
    for focus, count in sorted(focus_freq.items(), key=lambda x: x[1], reverse=True)[:5]:
        if count > 1:
            print(f"  - {focus}: appears in {count} intents")
    
    # Similarity analysis
    print("\nIntent similarity matrix:")
    for i, intent1 in enumerate(results):
        similarities = []
        for j, intent2 in enumerate(results):
            if i != j:
                dist = intent1.distance_to(intent2)
                similarities.append((j, 1 - dist))
        
        # Show most similar
        similarities.sort(key=lambda x: x[1], reverse=True)
        if similarities:
            best_match = similarities[0]
            print(f"  Intent {i} most similar to Intent {best_match[0]} (similarity: {best_match[1]:.2f})")
    
    return shared_space, chains, results


def scenario_serialization_persistence():
    """Scenario: Saving and loading intent chains."""
    print("\n=== Chain Serialization & Persistence ===\n")
    
    # Create and process a chain
    intent_space = IntentSpace()
    chain = ChainOfIntent(intent_space)
    
    # Add transformers
    chain.add_transformer(ClarificationTransformer())
    chain.add_transformer(DomainSpecificTransformer())
    
    # Create and process intent
    schema = IntentSchema(
        task="analyze security logs for anomalies",
        domain=IntentDomain.TECHNICAL,
        focus=["failed login attempts", "unusual access patterns"],
        constraints=["last 24 hours", "prioritize critical systems"]
    )
    
    intent = Intent(
        id="persist_001",
        raw_input="Check the security logs for anything suspicious",
        schema=schema
    )
    
    final = chain.process(intent)
    
    # Serialize the chain
    chain_json = ChainSerializer.to_json(chain)
    print(f"Serialized chain size: {len(chain_json)} characters")
    
    # Export summary
    summary = ChainSerializer.export_chain_summary(chain)
    print(f"\nChain summary:")
    print(f"  Total intents: {summary['total_intents']}")
    print(f"  Transformation steps: {summary['transformation_steps']}")
    
    # Demonstrate loading
    loaded_chain = ChainSerializer.from_json(chain_json)
    print(f"\nLoaded chain has {len(loaded_chain.intent_space.intents)} intents")
    
    # Serialize individual intent
    intent_json = IntentSerializer.to_json(final)
    loaded_intent = IntentSerializer.from_json(intent_json)
    print(f"\nLoaded intent task: {loaded_intent.schema.task}")
    print(f"Preserved confidence: {loaded_intent.confidence}")
    
    return chain, loaded_chain


def run_all_scenarios():
    """Run all advanced scenarios."""
    print("Chain of Intent Framework - Advanced Scenarios")
    print("=" * 50)
    
    scenarios = [
        scenario_legal_document_analysis,
        scenario_medical_diagnosis_safety,
        scenario_financial_trading_compliance,
        scenario_multi_domain_workflow,
        scenario_intent_evolution,
        scenario_parallel_processing,
        scenario_serialization_persistence
    ]
    
    for scenario in scenarios:
        print("\n" + "=" * 50)
        scenario()
    
    print("\n" + "=" * 50)
    print("All scenarios completed!")


if __name__ == "__main__":
    run_all_scenarios()