# Chain of Intent: Semantic Alignment for AI Systems

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/paper-arXiv-red.svg)](papers/src/chain_of_intent_theory.tex)

A novel framework that addresses the fundamental challenge of maintaining semantic alignment between user intent and AI system execution. Chain of Intent (CoI) treats intent as a first-class mathematical object that can be formally transformed, verified, and traced throughout the reasoning process.

## 🎯 Overview

Chain of Intent solves the critical **intent-outcome gap** in AI systems - the disconnect between what users want to achieve and what AI systems actually execute. Unlike existing approaches that constrain outputs or fine-tune behavior, CoI provides a formal framework for understanding, clarifying, and preserving user intent.

### Key Innovation

**Intent as a First-Class Object**: Rather than treating user input as a simple prompt, CoI models intent as a structured, transformable object with:
- Semantic meaning that must be preserved
- Domain-specific constraints that must be satisfied
- Ambiguities that can be systematically resolved
- Safety properties that can be formally verified

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        Chain of Intent Pipeline                          │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  User Input ──► Intent Parser ──► Initial Intent (I₀)                   │
│                                          │                               │
│                                          ▼                               │
│                              ┌────────────────────┐                      │
│                              │ Ambiguity Detector │                      │
│                              └─────────┬──────────┘                      │
│                                        │                                 │
│                     ┌──────────────────┴────────────────┐               │
│                     ▼                                   ▼               │
│            Clarification Engine              Constraint Transformer      │
│                     │                                   │               │
│                     └──────────────┬────────────────────┘               │
│                                    ▼                                    │
│                            Refined Intent (I₁)                          │
│                                    │                                    │
│                                    ▼                                    │
│                          Semantic Verifier                              │
│                                    │                                    │
│                                    ▼                                    │
│                         Validated Intent (Iₙ)                           │
│                                    │                                    │
│                                    ▼                                    │
│                           LLM/AI Execution                              │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘

Key Properties:
• Semantic Preservation: ∀i ∈ [1,n]: Sem(Iᵢ) ≈ Sem(Iᵢ₋₁)
• Monotonic Specificity: |φᵢ| ≥ |φᵢ₋₁| (focus increases)
• Safety Invariance: Safe(I₀) ∧ (∀f: Safe(f)) ⟹ Safe(Iₙ)
```

## 🚀 Quick Start

### Installation

```bash
# Install from PyPI (coming soon)
pip install chain-of-intent

# Install from source
git clone https://github.com/yonedai/llm-chain-of-intent.git
cd llm-chain-of-intent/code/python
pip install -e .
```

### Basic Usage

```python
from chain_of_intent import (
    Intent, IntentSchema, IntentDomain,
    ChainOfIntent, IntentSpace
)

# Create an intent from user input
schema = IntentSchema(
    task="analyze financial report",
    domain=IntentDomain.FINANCIAL,
    focus=["revenue trends", "key metrics"],
    constraints=["Q3 2023 data only"],
    format="executive summary"
)

intent = Intent(
    raw_input="Can you look at our latest financials?",
    schema=schema
)

# Process through Chain of Intent
chain = ChainOfIntent(IntentSpace())
final_intent = chain.process(intent)

# The result is a clarified, verified intent ready for execution
print(f"Clarified task: {final_intent.schema.task}")
print(f"Constraints: {final_intent.schema.constraints}")
```

## 📊 Empirical Results

Our evaluation across 1,400 tasks in high-stakes domains shows:

| Metric | Traditional LLMs | Chain of Intent | Improvement |
|--------|-----------------|-----------------|-------------|
| Intent Alignment | 67% | 89% | +32.8% |
| Safety Violations | 15% | 4% | -73.3% |
| User Satisfaction | 3.4/5 | 4.3/5 | +26.5% |

## 🧠 Theoretical Foundation

Chain of Intent is built on rigorous mathematical foundations:

### Intent Space
- Intents exist in a metric space with semantic distance function
- Transformations are morphisms that preserve semantic meaning
- Category-theoretic framework ensures composability

### Key Theorems
1. **Semantic Preservation**: Transformation chains maintain intent meaning
2. **Safety Preservation**: Safety properties are invariant under transformation
3. **Convergence**: Clarification process converges to maximally specific intent

See our [paper](papers/src/chain_of_intent_theory.tex) for complete theoretical treatment.

## 💻 Code Structure

```
chain_of_intent/
├── core/
│   ├── intent.py          # Intent and IntentSpace definitions
│   ├── chain.py           # Chain of Intent implementation
│   ├── verifier.py        # Semantic verification system
│   └── clarifier.py       # Ambiguity detection and resolution
├── utils/
│   ├── serialization.py   # Save/load functionality
│   └── visualization.py   # Chain visualization tools
└── examples/
    ├── basic_usage.py     # Simple examples
    ├── advanced_scenarios.py  # Complex use cases
    └── llm_demo.py        # LLM integration demo
```

## 🔍 Example: Legal Document Analysis

```python
# Ambiguous request
initial = "Review this contract"

# Chain of Intent processing
# Step 1: Clarification
"What aspects should I focus on?"
→ "termination clauses, liability sections"

# Step 2: Domain constraints
→ Added: "maintain attorney-client privilege"
→ Added: "comply with jurisdiction requirements"

# Step 3: Verification
✓ Completeness check passed
✓ Safety constraints satisfied
✓ Domain requirements met

# Final intent ready for execution
"Review merger agreement sections 3-7 for termination 
conditions and liability provisions, ensuring compliance 
with Delaware corporate law and maintaining privilege"
```

## 🛡️ Safety Features

### Built-in Safety Rules
- **Domain Constraints**: Automatic enforcement of domain-specific requirements
- **Unsafe Pattern Detection**: Identifies and blocks potentially harmful requests
- **Verification Pipeline**: Multi-stage validation before execution

### High-Stakes Domain Support
- **Medical**: HIPAA compliance, no direct diagnosis
- **Legal**: Privilege protection, jurisdiction awareness  
- **Financial**: Regulatory compliance, risk disclaimers
- **Military**: Rules of engagement, operational security

## 🤝 Integration with LLMs

Chain of Intent works as a preprocessing layer for any LLM:

```python
from chain_of_intent.examples.llm_demo import LLMIntentProcessor

# Initialize processor
processor = LLMIntentProcessor(model="gpt-4")

# Process ambiguous request
result = await processor.process_request(
    "Help me with my code",
    context={"language": "python", "project": "web_app"}
)

# Get clarified prompt for LLM
print(result['llm_prompt'])
# Output:
# Task: provide step-by-step guidance for Python web application
# Focus on: functionality, performance, security, maintainability
# Requirements:
# - include error handling
# - consider edge cases
# - follow best practices
```

## 📚 Documentation

- **[Python Module Documentation](code/python/README.md)** - Detailed API reference
- **[Research Paper](papers/src/chain_of_intent_theory.tex)** - Theoretical foundations
- **[Examples](code/python/chain_of_intent/examples/)** - Comprehensive usage examples

## 🔬 Research Context

This work builds on the **Kalamagrove-Arnold Network** theory and addresses the intent-outcome misalignment problem identified in our research. The framework provides the first formal treatment of intent as a structured, traceable object in AI systems.

### Related Work
- Category-theoretic approaches to AI
- Intent recognition in dialogue systems
- AI safety and alignment research
- Semantic preservation in transformations

## 🛠️ Development

### Setup Development Environment
```bash
cd code/python
pip install -e ".[dev]"
```

### Run Tests
```bash
pytest tests/
```

### Build Documentation
```bash
cd docs
make html
```

## 📈 Roadmap

- [ ] **v0.2**: Multi-modal intent support (text + visual)
- [ ] **v0.3**: Distributed intent processing
- [ ] **v0.4**: Real-time intent evolution tracking
- [ ] **v0.5**: Cross-lingual intent preservation

## 🤝 Contributing

We welcome contributions! Areas of interest:
- Additional domain-specific transformers
- Improved ambiguity detection algorithms
- Integration with more LLM providers
- Visualization and debugging tools

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.

## 📬 Contact

- **Author**: Matthew Long
- **Email**: mlong@yonedai.ai
- **Organization**: YonedaAI
- **Paper**: [arXiv:2024.xxxxx](https://arxiv.org)

## 🙏 Acknowledgments

Special thanks to Claude (Anthropic) and GPT-4 (OpenAI) for collaborative development and to the AI safety research community for valuable feedback.

---

<div align="center">
  <i>Ensuring AI systems understand not just what you say, but what you mean.</i>
</div>
