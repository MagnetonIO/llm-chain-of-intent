# Chain of Intent Python Framework

A Python implementation of the Chain of Intent (CoI) framework for ensuring semantic preservation of user intent throughout AI reasoning processes.

## Overview

The Chain of Intent framework addresses the critical gap between what users intend and what AI systems execute. By treating intent as a first-class, structured object that can be transformed, validated, and traced, CoI ensures that AI systems maintain alignment with human goals throughout their operation.

## Key Features

- **Intent as First-Class Objects**: Structured representation of user intentions with domains, focus areas, and constraints
- **Semantic-Preserving Transformations**: Ensure intent meaning is maintained through clarification and refinement steps
- **Multi-Domain Support**: Built-in support for legal, medical, financial, military, and other high-stakes domains
- **Safety Verification**: Comprehensive verification rules to prevent unsafe or incomplete intent execution
- **Clarification Engine**: Intelligent detection and resolution of ambiguous intents
- **Chain Visualization**: Tools for visualizing and understanding intent transformation chains

## Installation

```bash
pip install chain-of-intent
```

For development:
```bash
git clone https://github.com/yonedai/chain-of-intent.git
cd chain-of-intent/code/python
pip install -e ".[dev]"
```

## Quick Start

```python
from chain_of_intent import (
    Intent, IntentSchema, IntentDomain, IntentSpace,
    ChainOfIntent, ClarificationTransformer,
    SemanticVerifier, IntentValidator
)

# Create an intent
schema = IntentSchema(
    task="summarize the quarterly report",
    domain=IntentDomain.FINANCIAL,
    focus=["revenue", "key metrics"],
    constraints=["exclude projections"],
    format="bullet points"
)

intent = Intent(
    id="intent_001",
    raw_input="Can you summarize our Q3 results?",
    schema=schema,
    confidence=0.85
)

# Create a chain to process the intent
intent_space = IntentSpace()
chain = ChainOfIntent(intent_space)

# Add transformers
chain.add_transformer(ClarificationTransformer())

# Process the intent
final_intent = chain.process(intent)

# Verify it's safe to execute
verifier = SemanticVerifier()
validator = IntentValidator(verifier)
is_valid, issues = validator.validate_for_execution(final_intent)
```

## Core Concepts

### Intent

An Intent represents what a user wants to achieve, independent of how it's expressed:

```python
intent = Intent(
    id="unique_id",
    raw_input="user's original request",
    schema=IntentSchema(...),
    confidence=0.8
)
```

### Intent Schema

The structured representation of an intent:

```python
schema = IntentSchema(
    task="what to do",
    domain=IntentDomain.LEGAL,  # domain context
    focus=["specific", "areas"],  # what to focus on
    constraints=["limitations"],  # what to avoid/ensure
    format="output format"  # how to present results
)
```

### Chain of Intent

A sequence of semantic-preserving transformations:

```python
chain = ChainOfIntent(intent_space)
chain.add_transformer(ClarificationTransformer())
chain.add_transformer(ConstraintTransformer())
final = chain.process(initial_intent)
```

### Verification

Ensure intents are safe and complete before execution:

```python
verifier = SemanticVerifier()
verifier.add_rule(DomainConstraintRule({...}))
verifier.add_rule(SafetyRule([...]))
verifier.add_rule(CompletenessRule())
```

## Advanced Usage

### Domain-Specific Processing

```python
# Legal domain with specific constraints
legal_intent = Intent(
    schema=IntentSchema(
        task="review contract for risks",
        domain=IntentDomain.LEGAL,
        focus=["termination clauses", "liability"],
        constraints=["maintain privilege", "flag risks"]
    )
)

# Medical domain with safety rules
medical_intent = Intent(
    schema=IntentSchema(
        task="analyze patient symptoms",
        domain=IntentDomain.MEDICAL,
        focus=["diagnostic indicators"],
        constraints=["HIPAA compliance", "require physician review"]
    )
)
```

### Clarification Dialogues

```python
engine = ClarificationEngine()

if engine.needs_clarification(intent):
    questions = engine.generate_clarification_questions(intent)
    # Present questions to user
    responses = get_user_responses(questions)
    clarified = engine.apply_clarifications(intent, responses)
```

### Intent Space Navigation

```python
space = IntentSpace()

# Find similar intents
similar = space.find_similar(intent, k=5)

# Cluster by domain
clusters = space.cluster_by_domain()

# Track transformation chains
chains = space.find_transformation_chains(intent.id)
```

## Examples

See the `examples/` directory for comprehensive examples:

- `basic_usage.py`: Fundamental patterns and simple use cases
- `advanced_scenarios.py`: Complex multi-domain workflows and safety-critical applications

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   User Input    │────▶│  Intent Parser   │────▶│  Intent Space   │
└─────────────────┘     └──────────────────┘     └─────────────────┘
                                                           │
                                                           ▼
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│ Clarification   │◀────│ Chain of Intent  │────▶│   Verifier      │
│    Engine       │     │  Transformers    │     │   & Validator   │
└─────────────────┘     └──────────────────┘     └─────────────────┘
                                                           │
                                                           ▼
                                                  ┌─────────────────┐
                                                  │ Validated Intent│
                                                  │  Ready for      │
                                                  │   Execution     │
                                                  └─────────────────┘
```

## Safety Considerations

The Chain of Intent framework is designed with safety as a primary concern:

1. **Domain-Specific Constraints**: Each domain has required safety constraints
2. **Semantic Preservation**: All transformations must preserve intent meaning
3. **Verification Rules**: Multiple layers of verification before execution
4. **Audit Trail**: Complete history of all transformations and decisions

## Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Research

Based on the paper "Chain of Intent: Preserving Semantic Alignment in Large Language Models" and the Kalamagrove-Arnold Relational Network theory.

## Contact

- **Author**: Matthew Long
- **Email**: mlong@yonedai.ai
- **Organization**: YonedaAI

For bug reports and feature requests, please use the [GitHub issue tracker](https://github.com/yonedai/chain-of-intent/issues).