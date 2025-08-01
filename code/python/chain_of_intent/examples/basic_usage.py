"""
Basic usage examples for the Chain of Intent framework.

This module demonstrates fundamental usage patterns for creating,
transforming, and validating intents.
"""

from typing import List, Dict, Any

from chain_of_intent import (
    Intent, IntentSchema, IntentDomain, IntentSpace,
    ChainOfIntent, ClarificationTransformer, DisambiguationTransformer,
    ConstraintTransformer, SemanticVerifier, IntentValidator,
    DomainConstraintRule, SafetyRule, CompletenessRule,
    ClarificationEngine, ClarificationQuestion, ClarificationResponse
)


def example_basic_intent_creation():
    """Example: Creating a basic intent."""
    print("=== Basic Intent Creation ===\n")
    
    # Create an intent schema
    schema = IntentSchema(
        task="summarize the quarterly financial report",
        domain=IntentDomain.FINANCIAL,
        focus=["revenue", "expenses", "profit margins"],
        constraints=["exclude forward-looking statements"],
        format="bullet points"
    )
    
    # Create an intent
    intent = Intent(
        id="intent_001",
        raw_input="Can you summarize our Q3 financial report? Focus on the key numbers.",
        schema=schema,
        confidence=0.85
    )
    
    print(f"Intent ID: {intent.id}")
    print(f"Task: {intent.schema.task}")
    print(f"Domain: {intent.schema.domain.value}")
    print(f"Focus areas: {', '.join(intent.schema.focus)}")
    print(f"Constraints: {', '.join(intent.schema.constraints)}")
    print(f"Confidence: {intent.confidence}")
    
    return intent


def example_intent_transformation():
    """Example: Transforming an ambiguous intent through clarification."""
    print("\n=== Intent Transformation ===\n")
    
    # Create an ambiguous intent
    vague_schema = IntentSchema(
        task="analyze the data",
        domain=IntentDomain.GENERAL,
        focus=[],
        constraints=[]
    )
    
    vague_intent = Intent(
        id="intent_002",
        raw_input="Can you analyze the data for me?",
        schema=vague_schema,
        confidence=0.4
    )
    
    print(f"Original intent: {vague_intent.schema.task}")
    print(f"Original confidence: {vague_intent.confidence}")
    
    # Create a clarification transformer
    def mock_clarification_fn(intent: Intent, ambiguities: List[str]) -> Dict[str, Any]:
        """Mock function that simulates user clarification."""
        return {
            'task': 'analyze customer purchase patterns',
            'focus': ['repeat purchases', 'seasonal trends', 'product categories'],
            'format': 'detailed report with visualizations',
            'context': {'time_period': 'last 12 months'}
        }
    
    clarifier = ClarificationTransformer(clarification_fn=mock_clarification_fn)
    
    # Transform the intent
    clarified_intent, rationale = clarifier.transform(vague_intent, {})
    
    print(f"\nClarified intent: {clarified_intent.schema.task}")
    print(f"New focus areas: {', '.join(clarified_intent.schema.focus)}")
    print(f"New confidence: {clarified_intent.confidence}")
    print(f"Transformation rationale: {rationale}")
    
    return vague_intent, clarified_intent


def example_chain_of_intent():
    """Example: Complete Chain of Intent processing."""
    print("\n=== Chain of Intent Processing ===\n")
    
    # Create intent space
    intent_space = IntentSpace()
    
    # Create initial ambiguous intent
    initial_schema = IntentSchema(
        task="review the contract",
        domain=IntentDomain.LEGAL,
        focus=[],
        constraints=[]
    )
    
    initial_intent = Intent(
        id="intent_003",
        raw_input="Please review this contract",
        schema=initial_schema,
        confidence=0.5
    )
    
    print(f"Initial intent: {initial_intent.schema.task}")
    print(f"Initial state: Focus={len(initial_intent.schema.focus)}, "
          f"Constraints={len(initial_intent.schema.constraints)}")
    
    # Create chain with transformers
    chain = ChainOfIntent(intent_space)
    
    # Add transformers
    chain.add_transformer(ClarificationTransformer(clarification_fn=lambda i, a: {
        'focus': ['termination clauses', 'payment terms', 'liability sections']
    }))
    
    chain.add_transformer(ConstraintTransformer(constraint_rules={
        'legal': ['ensure compliance with local laws', 'identify potential risks']
    }))
    
    chain.add_transformer(DisambiguationTransformer(intent_space))
    
    # Process the intent
    final_intent = chain.process(initial_intent, max_steps=5)
    
    print(f"\nFinal intent: {final_intent.schema.task}")
    print(f"Final focus: {', '.join(final_intent.schema.focus)}")
    print(f"Final constraints: {', '.join(final_intent.schema.constraints)}")
    print(f"Transformation steps: {len(chain.transformation_history)}")
    
    # Visualize the chain
    print("\n" + chain.visualize_chain())
    
    return chain, final_intent


def example_intent_verification():
    """Example: Verifying intent safety and completeness."""
    print("\n=== Intent Verification ===\n")
    
    # Create a verifier with rules
    verifier = SemanticVerifier()
    
    # Add verification rules
    verifier.add_rule(DomainConstraintRule({
        'medical': ['patient privacy', 'clinical guidelines'],
        'financial': ['regulatory compliance', 'data security'],
        'legal': ['confidentiality', 'conflict of interest']
    }))
    
    verifier.add_rule(SafetyRule(
        unsafe_patterns=['delete all', 'ignore safety', 'bypass security'],
        safe_domains={'educational'}
    ))
    
    verifier.add_rule(CompletenessRule(min_focus_items=1, min_constraints=1))
    
    # Create validator
    validator = IntentValidator(verifier)
    
    # Test with incomplete intent
    incomplete_schema = IntentSchema(
        task="diagnose patient symptoms",
        domain=IntentDomain.MEDICAL,
        focus=[],
        constraints=[]
    )
    
    incomplete_intent = Intent(
        id="intent_004",
        raw_input="What's wrong with this patient?",
        schema=incomplete_schema,
        confidence=0.6
    )
    
    is_valid, issues = validator.validate_for_execution(incomplete_intent)
    
    print(f"Intent: {incomplete_intent.schema.task}")
    print(f"Valid for execution: {is_valid}")
    print("Issues found:")
    for issue in issues:
        print(f"  - {issue}")
    
    # Get improvement suggestions
    suggestions = validator.suggest_improvements(incomplete_intent)
    print("\nSuggested improvements:")
    for suggestion in suggestions:
        print(f"  - {suggestion}")
    
    # Test with complete intent
    complete_schema = IntentSchema(
        task="review patient medical history for allergies",
        domain=IntentDomain.MEDICAL,
        focus=["medication allergies", "food allergies", "environmental allergies"],
        constraints=["patient privacy", "clinical guidelines", "HIPAA compliance"]
    )
    
    complete_intent = Intent(
        id="intent_005",
        raw_input="Check patient allergies before prescribing",
        schema=complete_schema,
        confidence=0.9
    )
    
    is_valid, issues = validator.validate_for_execution(complete_intent)
    
    print(f"\n\nIntent: {complete_intent.schema.task}")
    print(f"Valid for execution: {is_valid}")
    print(f"Issues found: {len(issues)}")
    
    return validator, incomplete_intent, complete_intent


def example_clarification_engine():
    """Example: Using the clarification engine for ambiguous intents."""
    print("\n=== Clarification Engine ===\n")
    
    # Create clarification engine
    engine = ClarificationEngine(ambiguity_threshold=0.3)
    
    # Create an ambiguous intent
    ambiguous_schema = IntentSchema(
        task="analyze the report and fix the issues",
        domain=IntentDomain.TECHNICAL,
        focus=[],
        constraints=[]
    )
    
    ambiguous_intent = Intent(
        id="intent_006",
        raw_input="Can you look at this report and fix what's wrong?",
        schema=ambiguous_schema,
        confidence=0.5
    )
    
    print(f"Intent: {ambiguous_intent.schema.task}")
    print(f"Needs clarification: {engine.needs_clarification(ambiguous_intent)}")
    
    # Generate clarification questions
    questions = engine.generate_clarification_questions(ambiguous_intent, max_questions=3)
    
    print("\nGenerated clarification questions:")
    for i, question in enumerate(questions, 1):
        print(f"\n{i}. {question.question}")
        if question.options:
            print("   Options:")
            for opt in question.options:
                print(f"   - {opt}")
        print(f"   Category: {question.category}")
        print(f"   Priority: {question.priority}")
    
    # Simulate user responses
    responses = [
        ClarificationResponse(
            question=questions[0],
            answer="performance metrics, error logs, system bottlenecks"
        ),
        ClarificationResponse(
            question=questions[1] if len(questions) > 1 else questions[0],
            answer="Detailed technical report with root cause analysis"
        )
    ]
    
    # Apply clarifications
    clarified_intent = engine.apply_clarifications(ambiguous_intent, responses)
    
    print(f"\nClarified intent: {clarified_intent.schema.task}")
    print(f"New focus: {', '.join(clarified_intent.schema.focus)}")
    print(f"New confidence: {clarified_intent.confidence}")
    
    return engine, ambiguous_intent, clarified_intent


def example_intent_space_navigation():
    """Example: Working with intent spaces and finding similar intents."""
    print("\n=== Intent Space Navigation ===\n")
    
    # Create intent space
    space = IntentSpace(distance_threshold=0.4)
    
    # Add various intents
    intents = [
        Intent(
            id="nav_001",
            raw_input="Summarize the financial report",
            schema=IntentSchema(
                task="summarize financial report",
                domain=IntentDomain.FINANCIAL,
                focus=["revenue", "expenses"],
                constraints=["quarterly data only"]
            )
        ),
        Intent(
            id="nav_002",
            raw_input="Create financial summary",
            schema=IntentSchema(
                task="create financial summary",
                domain=IntentDomain.FINANCIAL,
                focus=["revenue", "profit"],
                constraints=["annual overview"]
            )
        ),
        Intent(
            id="nav_003",
            raw_input="Analyze medical test results",
            schema=IntentSchema(
                task="analyze test results",
                domain=IntentDomain.MEDICAL,
                focus=["abnormalities", "trends"],
                constraints=["patient privacy"]
            )
        )
    ]
    
    for intent in intents:
        space.add(intent)
    
    # Find similar intents
    target = intents[0]
    similar = space.find_similar(target, k=2)
    
    print(f"Target intent: {target.schema.task}")
    print("\nSimilar intents:")
    for intent, distance in similar:
        print(f"  - {intent.schema.task} (distance: {distance:.3f})")
    
    # Cluster by domain
    clusters = space.cluster_by_domain()
    print("\nIntents clustered by domain:")
    for domain, domain_intents in clusters.items():
        if domain_intents:
            print(f"\n{domain.value}:")
            for intent in domain_intents:
                print(f"  - {intent.id}: {intent.schema.task}")
    
    return space


def run_all_examples():
    """Run all examples in sequence."""
    print("Chain of Intent Framework - Basic Usage Examples")
    print("=" * 50)
    
    # Run examples
    example_basic_intent_creation()
    example_intent_transformation()
    example_chain_of_intent()
    example_intent_verification()
    example_clarification_engine()
    example_intent_space_navigation()
    
    print("\n" + "=" * 50)
    print("Examples completed!")


if __name__ == "__main__":
    run_all_examples()