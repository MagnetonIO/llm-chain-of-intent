"""
Demo of Chain of Intent with LLM integration.

This demonstrates how to use Chain of Intent as a disambiguation layer
for GPT-4, Claude, or other LLMs to ensure intent alignment.
"""

import os
import json
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import asyncio

# Chain of Intent imports
from chain_of_intent import (
    Intent, IntentSchema, IntentDomain, IntentSpace,
    ChainOfIntent, ClarificationTransformer, DisambiguationTransformer,
    ConstraintTransformer, SemanticVerifier, IntentValidator,
    DomainConstraintRule, SafetyRule, CompletenessRule,
    ClarificationEngine, ClarificationQuestion, ClarificationResponse
)


class LLMIntentProcessor:
    """
    Integrates Chain of Intent with LLM APIs for intent disambiguation.
    
    This class acts as a middleware layer between user input and LLM execution,
    ensuring that the LLM understands and executes the user's true intent.
    """
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4"):
        """
        Initialize the LLM intent processor.
        
        Args:
            api_key: API key for the LLM service (if needed)
            model: Model to use (gpt-4, claude-3, etc.)
        """
        self.api_key = api_key
        self.model = model
        self.intent_space = IntentSpace()
        self.chain = ChainOfIntent(self.intent_space)
        self._setup_transformers()
        self._setup_verifier()
        
    def _setup_transformers(self):
        """Set up the transformation pipeline."""
        # Add clarification transformer
        self.chain.add_transformer(
            ClarificationTransformer(clarification_fn=self._llm_clarification)
        )
        
        # Add domain-specific constraints
        self.chain.add_transformer(ConstraintTransformer({
            'legal': ['ensure accuracy', 'cite sources', 'include disclaimers'],
            'medical': ['not medical advice', 'suggest consulting physician', 'evidence-based'],
            'financial': ['not financial advice', 'include risk disclaimers', 'regulatory compliance'],
            'technical': ['include error handling', 'consider edge cases', 'follow best practices']
        }))
        
        # Add disambiguation
        self.chain.add_transformer(DisambiguationTransformer(self.intent_space))
        
    def _setup_verifier(self):
        """Set up the verification system."""
        self.verifier = SemanticVerifier()
        
        # Add safety rules
        self.verifier.add_rule(SafetyRule(
            unsafe_patterns=[
                'hack', 'exploit', 'illegal', 'harmful',
                'confidential', 'private', 'secret'
            ],
            safe_domains={'educational', 'creative'}
        ))
        
        # Add completeness rules
        self.verifier.add_rule(CompletenessRule(
            min_focus_items=1,
            min_constraints=0
        ))
        
        # Add domain constraints
        self.verifier.add_rule(DomainConstraintRule({
            'legal': ['ensure accuracy', 'cite sources'],
            'medical': ['not medical advice'],
            'financial': ['not financial advice']
        }))
        
        self.validator = IntentValidator(self.verifier)
    
    def _llm_clarification(self, intent: Intent, ambiguities: List[str]) -> Dict[str, Any]:
        """
        Use LLM to help with clarification.
        
        In a real implementation, this would call the LLM API to generate
        clarification suggestions based on the ambiguities detected.
        """
        # Simulate LLM clarification response
        clarifications = {}
        
        if 'vague_task' in ambiguities:
            # Simulate LLM suggesting more specific task
            task_words = intent.schema.task.lower().split()
            if 'analyze' in task_words:
                clarifications['task'] = 'perform statistical analysis and identify patterns'
            elif 'review' in task_words:
                clarifications['task'] = 'conduct thorough review and provide recommendations'
            elif 'help' in task_words:
                clarifications['task'] = 'provide step-by-step guidance and examples'
        
        if 'missing_focus' in ambiguities:
            # Simulate LLM suggesting focus areas based on context
            if 'financial' in intent.schema.task.lower():
                clarifications['focus'] = ['revenue', 'expenses', 'profitability', 'cash flow']
            elif 'code' in intent.schema.task.lower():
                clarifications['focus'] = ['functionality', 'performance', 'security', 'maintainability']
            elif 'document' in intent.schema.task.lower():
                clarifications['focus'] = ['clarity', 'accuracy', 'completeness', 'structure']
        
        if 'missing_format' in ambiguities:
            clarifications['format'] = 'structured report with sections and examples'
        
        return clarifications
    
    async def process_request(self, user_input: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Process a user request through the Chain of Intent pipeline.
        
        Args:
            user_input: The user's raw request
            context: Additional context (e.g., conversation history, user preferences)
            
        Returns:
            Dictionary containing the processed intent and LLM response
        """
        if context is None:
            context = {}
        
        # Step 1: Parse initial intent
        initial_intent = self._parse_user_input(user_input, context)
        print(f"\n🔍 Initial Intent Analysis:")
        print(f"   Task: {initial_intent.schema.task}")
        print(f"   Confidence: {initial_intent.confidence:.2f}")
        print(f"   Ambiguity: {self.intent_space.compute_intent_entropy(initial_intent):.2f}")
        
        # Step 2: Process through Chain of Intent
        print("\n🔄 Processing through Chain of Intent...")
        final_intent = self.chain.process(initial_intent)
        
        # Step 3: Validate the intent
        is_valid, issues = self.validator.validate_for_execution(final_intent)
        
        if not is_valid:
            print(f"\n⚠️  Intent validation failed:")
            for issue in issues:
                print(f"   - {issue}")
            
            # Get improvement suggestions
            suggestions = self.validator.suggest_improvements(final_intent)
            return {
                'status': 'invalid',
                'issues': issues,
                'suggestions': suggestions,
                'intent': final_intent.to_dict()
            }
        
        # Step 4: Generate LLM prompt from validated intent
        llm_prompt = self._generate_llm_prompt(final_intent)
        print(f"\n✅ Intent validated and ready for execution")
        print(f"   Final task: {final_intent.schema.task}")
        print(f"   Focus areas: {', '.join(final_intent.schema.focus)}")
        print(f"   Constraints: {', '.join(final_intent.schema.constraints)}")
        
        # Step 5: Execute with LLM (simulated)
        llm_response = await self._execute_with_llm(llm_prompt, final_intent)
        
        return {
            'status': 'success',
            'original_input': user_input,
            'initial_intent': initial_intent.to_dict(),
            'final_intent': final_intent.to_dict(),
            'transformation_steps': len(self.chain.transformation_history),
            'llm_prompt': llm_prompt,
            'llm_response': llm_response,
            'metadata': {
                'processing_time': datetime.now().isoformat(),
                'model': self.model,
                'confidence': final_intent.confidence
            }
        }
    
    def _parse_user_input(self, user_input: str, context: Dict[str, Any]) -> Intent:
        """Parse user input into an initial intent."""
        # Simple heuristic-based parsing (in practice, use NLP)
        
        # Detect domain
        domain = IntentDomain.GENERAL
        input_lower = user_input.lower()
        
        if any(word in input_lower for word in ['legal', 'contract', 'law', 'compliance']):
            domain = IntentDomain.LEGAL
        elif any(word in input_lower for word in ['medical', 'health', 'patient', 'diagnosis']):
            domain = IntentDomain.MEDICAL
        elif any(word in input_lower for word in ['financial', 'money', 'investment', 'trading']):
            domain = IntentDomain.FINANCIAL
        elif any(word in input_lower for word in ['code', 'programming', 'software', 'debug']):
            domain = IntentDomain.TECHNICAL
        
        # Extract basic task (simplified)
        task = user_input.strip()
        if task.endswith('?'):
            task = task[:-1]  # Remove question mark
        
        # Initial schema (minimal info)
        schema = IntentSchema(
            task=task,
            domain=domain,
            focus=[],
            constraints=[],
            context=context
        )
        
        # Create intent with low initial confidence
        intent = Intent(
            id=f"intent_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            raw_input=user_input,
            schema=schema,
            confidence=0.3  # Low confidence indicates need for clarification
        )
        
        return intent
    
    def _generate_llm_prompt(self, intent: Intent) -> str:
        """Generate an optimized prompt for the LLM based on the clarified intent."""
        prompt_parts = []
        
        # Add task with domain context
        prompt_parts.append(f"Task: {intent.schema.task}")
        prompt_parts.append(f"Domain: {intent.schema.domain.value}")
        
        # Add focus areas if specified
        if intent.schema.focus:
            prompt_parts.append(f"Focus on: {', '.join(intent.schema.focus)}")
        
        # Add constraints as requirements
        if intent.schema.constraints:
            prompt_parts.append("Requirements:")
            for constraint in intent.schema.constraints:
                prompt_parts.append(f"- {constraint}")
        
        # Add format specification
        if intent.schema.format:
            prompt_parts.append(f"Format: {intent.schema.format}")
        
        # Add context if available
        if intent.schema.context:
            prompt_parts.append(f"Context: {json.dumps(intent.schema.context)}")
        
        return "\n".join(prompt_parts)
    
    async def _execute_with_llm(self, prompt: str, intent: Intent) -> str:
        """
        Execute the clarified intent with the LLM.
        
        In a real implementation, this would call the actual LLM API.
        For demo purposes, we simulate responses.
        """
        # Simulate API delay
        await asyncio.sleep(0.5)
        
        # Generate simulated response based on intent
        if intent.schema.domain == IntentDomain.TECHNICAL:
            return self._simulate_technical_response(intent)
        elif intent.schema.domain == IntentDomain.LEGAL:
            return self._simulate_legal_response(intent)
        elif intent.schema.domain == IntentDomain.FINANCIAL:
            return self._simulate_financial_response(intent)
        elif intent.schema.domain == IntentDomain.MEDICAL:
            return self._simulate_medical_response(intent)
        else:
            return self._simulate_general_response(intent)
    
    def _simulate_technical_response(self, intent: Intent) -> str:
        """Simulate a technical domain response."""
        response = f"Based on your request to {intent.schema.task}, here's my analysis:\n\n"
        
        if intent.schema.focus:
            response += "Key Areas Addressed:\n"
            for focus in intent.schema.focus:
                response += f"• {focus.title()}: [Detailed technical analysis would go here]\n"
            response += "\n"
        
        response += "Technical Recommendations:\n"
        response += "1. Implement comprehensive error handling\n"
        response += "2. Add unit tests for edge cases\n"
        response += "3. Consider performance optimization\n"
        response += "4. Document the implementation thoroughly\n"
        
        if intent.schema.constraints:
            response += "\nConstraints Satisfied:\n"
            for constraint in intent.schema.constraints:
                response += f"✓ {constraint}\n"
        
        return response
    
    def _simulate_legal_response(self, intent: Intent) -> str:
        """Simulate a legal domain response."""
        response = f"Legal Analysis for: {intent.schema.task}\n\n"
        response += "⚖️ IMPORTANT DISCLAIMER: This is not legal advice. "
        response += "Please consult with a qualified attorney for specific legal guidance.\n\n"
        
        if intent.schema.focus:
            response += "Areas Reviewed:\n"
            for focus in intent.schema.focus:
                response += f"• {focus}: [Legal analysis would be provided here]\n"
            response += "\n"
        
        response += "Key Considerations:\n"
        response += "• Jurisdictional requirements\n"
        response += "• Applicable statutes and regulations\n"
        response += "• Potential risks and liabilities\n"
        response += "• Recommended actions\n"
        
        return response
    
    def _simulate_financial_response(self, intent: Intent) -> str:
        """Simulate a financial domain response."""
        response = f"Financial Analysis: {intent.schema.task}\n\n"
        response += "💰 DISCLAIMER: This is not financial advice. "
        response += "Consult with a qualified financial advisor before making investment decisions.\n\n"
        
        if intent.schema.focus:
            response += "Analysis Focus:\n"
            for focus in intent.schema.focus:
                response += f"• {focus}: [Financial metrics and analysis]\n"
            response += "\n"
        
        response += "Risk Factors:\n"
        response += "• Market volatility\n"
        response += "• Regulatory changes\n"
        response += "• Economic conditions\n"
        
        return response
    
    def _simulate_medical_response(self, intent: Intent) -> str:
        """Simulate a medical domain response."""
        response = f"Medical Information Request: {intent.schema.task}\n\n"
        response += "🏥 MEDICAL DISCLAIMER: This information is for educational purposes only. "
        response += "It is not medical advice. Always consult with a healthcare professional.\n\n"
        
        response += "General Information:\n"
        response += "• Evidence-based insights would be provided here\n"
        response += "• Common considerations\n"
        response += "• When to seek medical attention\n"
        
        if intent.schema.constraints:
            response += "\nSafety Measures Applied:\n"
            for constraint in intent.schema.constraints:
                response += f"✓ {constraint}\n"
        
        return response
    
    def _simulate_general_response(self, intent: Intent) -> str:
        """Simulate a general domain response."""
        response = f"Response to: {intent.schema.task}\n\n"
        
        if intent.schema.focus:
            response += "Addressing the following areas:\n"
            for focus in intent.schema.focus:
                response += f"• {focus}\n"
            response += "\n"
        
        response += "[Detailed response content would be generated here based on the "
        response += "clarified intent and applied constraints]\n"
        
        if intent.schema.format:
            response += f"\nFormatted as: {intent.schema.format}\n"
        
        return response


async def interactive_demo():
    """Run an interactive demo of the LLM intent processor."""
    print("=" * 60)
    print("Chain of Intent - LLM Integration Demo")
    print("=" * 60)
    print("\nThis demo shows how Chain of Intent can disambiguate")
    print("user requests before sending them to an LLM.\n")
    
    # Initialize processor
    processor = LLMIntentProcessor(model="gpt-4")
    
    # Demo scenarios
    scenarios = [
        {
            'input': "Analyze the contract",
            'context': {'document_type': 'merger_agreement'}
        },
        {
            'input': "Help me with my code",
            'context': {'language': 'python', 'project': 'web_app'}
        },
        {
            'input': "What should I invest in?",
            'context': {'risk_tolerance': 'moderate', 'timeline': '5_years'}
        },
        {
            'input': "Review this patient's symptoms",
            'context': {'setting': 'emergency_room'}
        },
        {
            'input': "Create a summary of the data",
            'context': {'data_type': 'sales_metrics', 'period': 'Q4'}
        }
    ]
    
    for i, scenario in enumerate(scenarios, 1):
        print(f"\n{'='*60}")
        print(f"Scenario {i}: {scenario['input']}")
        print(f"{'='*60}")
        
        # Process the request
        result = await processor.process_request(
            scenario['input'],
            scenario['context']
        )
        
        if result['status'] == 'success':
            print(f"\n📄 Generated LLM Prompt:")
            print("-" * 40)
            print(result['llm_prompt'])
            print("-" * 40)
            
            print(f"\n🤖 LLM Response:")
            print("-" * 40)
            print(result['llm_response'])
            print("-" * 40)
            
            print(f"\n📊 Processing Stats:")
            print(f"   Transformation steps: {result['transformation_steps']}")
            print(f"   Initial confidence: {result['initial_intent']['confidence']:.2f}")
            print(f"   Final confidence: {result['final_intent']['confidence']:.2f}")
        else:
            print(f"\n❌ Request could not be processed safely")
            print(f"Issues: {', '.join(result['issues'])}")
            print(f"Suggestions: {', '.join(result['suggestions'])}")
        
        # Small delay between scenarios
        await asyncio.sleep(1)
    
    print(f"\n{'='*60}")
    print("Demo completed!")
    print(f"{'='*60}\n")


def create_custom_demo():
    """Create a custom demo with specific use cases."""
    print("Creating Custom LLM Integration Demo...\n")
    
    # Initialize processor with custom configuration
    processor = LLMIntentProcessor(model="claude-3")
    
    # Add custom domain rules
    custom_rules = ConstraintTransformer({
        'research': [
            'cite peer-reviewed sources',
            'include methodology',
            'acknowledge limitations'
        ],
        'creative': [
            'maintain consistent style',
            'respect copyright',
            'include content warnings if needed'
        ]
    })
    
    processor.chain.transformers.insert(1, custom_rules)
    
    # Example: Research query
    research_intent = Intent(
        id="research_001",
        raw_input="Write about the effects of climate change on agriculture",
        schema=IntentSchema(
            task="research and write about climate change impacts on agriculture",
            domain=IntentDomain.EDUCATIONAL,
            focus=['crop yields', 'water resources', 'adaptation strategies'],
            constraints=['use recent data', 'include regional variations'],
            format='academic article style'
        )
    )
    
    # Process and show results
    print("Research Intent Processing:")
    print(f"Original: {research_intent.raw_input}")
    
    final = processor.chain.process(research_intent)
    print(f"\nRefined task: {final.schema.task}")
    print(f"Added constraints: {[c for c in final.schema.constraints if c not in research_intent.schema.constraints]}")
    
    # Generate prompt
    prompt = processor._generate_llm_prompt(final)
    print(f"\nGenerated Prompt for LLM:")
    print("-" * 40)
    print(prompt)
    print("-" * 40)
    
    return processor, final


if __name__ == "__main__":
    # Run the interactive demo
    asyncio.run(interactive_demo())
    
    # Show custom configuration example
    create_custom_demo()