"""
Chain of Intent implementation - the core reasoning framework.

This module implements the Chain of Intent (CoI) which maintains
semantic preservation across intent transformations.
"""

from typing import List, Optional, Callable, Dict, Any, Tuple
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import logging
from datetime import datetime

from .intent import Intent, IntentSchema, IntentSpace


logger = logging.getLogger(__name__)


@dataclass
class TransformationStep:
    """Represents a single transformation in the chain."""
    from_intent: Intent
    to_intent: Intent
    transformation_type: str
    rationale: str
    semantic_preserved: bool = True
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


class IntentTransformer(ABC):
    """Abstract base class for intent transformers."""
    
    @abstractmethod
    def transform(self, intent: Intent, context: Dict[str, Any]) -> Tuple[Intent, str]:
        """
        Transform an intent based on context.
        
        Returns:
            Tuple of (transformed_intent, rationale)
        """
        pass
    
    @abstractmethod
    def can_transform(self, intent: Intent) -> bool:
        """Check if this transformer can handle the given intent."""
        pass


class ClarificationTransformer(IntentTransformer):
    """Transformer that clarifies ambiguous intents."""
    
    def __init__(self, clarification_fn: Optional[Callable] = None):
        """
        Initialize the clarification transformer.
        
        Args:
            clarification_fn: Optional function to get clarification from user
        """
        self.clarification_fn = clarification_fn
    
    def transform(self, intent: Intent, context: Dict[str, Any]) -> Tuple[Intent, str]:
        """Transform intent by seeking clarification."""
        ambiguities = self._identify_ambiguities(intent)
        
        if not ambiguities:
            return intent, "No ambiguities detected"
        
        clarifications = {}
        if self.clarification_fn:
            clarifications = self.clarification_fn(intent, ambiguities)
        
        # Create clarified schema
        new_schema = IntentSchema(
            task=clarifications.get('task', intent.schema.task),
            domain=intent.schema.domain,
            focus=clarifications.get('focus', intent.schema.focus),
            constraints=clarifications.get('constraints', intent.schema.constraints),
            format=clarifications.get('format', intent.schema.format),
            context={**intent.schema.context, **clarifications.get('context', {})}
        )
        
        transformed = intent.transform("clarification", new_schema)
        rationale = f"Clarified {len(ambiguities)} ambiguities: {', '.join(ambiguities)}"
        
        return transformed, rationale
    
    def can_transform(self, intent: Intent) -> bool:
        """Check if intent has ambiguities that need clarification."""
        return len(self._identify_ambiguities(intent)) > 0
    
    def _identify_ambiguities(self, intent: Intent) -> List[str]:
        """Identify ambiguous aspects of the intent."""
        ambiguities = []
        
        # Check for vague task descriptions
        vague_terms = ['something', 'stuff', 'things', 'it', 'that']
        if any(term in intent.schema.task.lower() for term in vague_terms):
            ambiguities.append('vague_task')
        
        # Check for missing focus when task is broad
        broad_tasks = ['analyze', 'review', 'check', 'look at', 'process']
        if any(task in intent.schema.task.lower() for task in broad_tasks) and not intent.schema.focus:
            ambiguities.append('missing_focus')
        
        # Check for missing format specification
        output_tasks = ['summarize', 'report', 'list', 'generate', 'create']
        if any(task in intent.schema.task.lower() for task in output_tasks) and not intent.schema.format:
            ambiguities.append('missing_format')
        
        return ambiguities


class DisambiguationTransformer(IntentTransformer):
    """Transformer that disambiguates intents with multiple interpretations."""
    
    def __init__(self, intent_space: IntentSpace):
        """
        Initialize with an intent space for finding similar intents.
        
        Args:
            intent_space: The intent space to search for similar intents
        """
        self.intent_space = intent_space
    
    def transform(self, intent: Intent, context: Dict[str, Any]) -> Tuple[Intent, str]:
        """Transform intent by disambiguating between similar intents."""
        similar_intents = self.intent_space.find_similar(intent, k=3)
        
        if not similar_intents:
            return intent, "No similar intents found for disambiguation"
        
        # For now, select the most specific intent (most constraints/focus)
        candidates = [intent] + [i[0] for i in similar_intents]
        most_specific = max(
            candidates,
            key=lambda i: len(i.schema.focus) + len(i.schema.constraints)
        )
        
        if most_specific.id == intent.id:
            return intent, "Current intent is already most specific"
        
        # Create disambiguated version
        new_schema = IntentSchema(
            task=most_specific.schema.task,
            domain=intent.schema.domain,  # Keep original domain
            focus=list(set(intent.schema.focus + most_specific.schema.focus)),
            constraints=list(set(intent.schema.constraints + most_specific.schema.constraints)),
            format=intent.schema.format or most_specific.schema.format,
            context={**intent.schema.context, **most_specific.schema.context}
        )
        
        transformed = intent.transform("disambiguation", new_schema)
        rationale = f"Disambiguated using similar intent {most_specific.id}"
        
        return transformed, rationale
    
    def can_transform(self, intent: Intent) -> bool:
        """Check if there are similar intents for disambiguation."""
        similar = self.intent_space.find_similar(intent, k=1)
        return len(similar) > 0 and similar[0][1] < 0.2  # Very similar intent exists


class ConstraintTransformer(IntentTransformer):
    """Transformer that adds domain-specific constraints."""
    
    def __init__(self, constraint_rules: Dict[str, List[str]]):
        """
        Initialize with domain-specific constraint rules.
        
        Args:
            constraint_rules: Mapping from domain to required constraints
        """
        self.constraint_rules = constraint_rules
    
    def transform(self, intent: Intent, context: Dict[str, Any]) -> Tuple[Intent, str]:
        """Add required constraints based on domain."""
        domain_rules = self.constraint_rules.get(intent.schema.domain.value, [])
        
        # Find missing constraints
        current_constraints = set(intent.schema.constraints)
        required_constraints = set(domain_rules)
        missing = required_constraints - current_constraints
        
        if not missing:
            return intent, "All required constraints already present"
        
        # Add missing constraints
        new_schema = IntentSchema(
            task=intent.schema.task,
            domain=intent.schema.domain,
            focus=intent.schema.focus,
            constraints=intent.schema.constraints + list(missing),
            format=intent.schema.format,
            context=intent.schema.context
        )
        
        transformed = intent.transform("constraint_addition", new_schema)
        rationale = f"Added required constraints: {', '.join(missing)}"
        
        return transformed, rationale
    
    def can_transform(self, intent: Intent) -> bool:
        """Check if required constraints are missing."""
        domain_rules = self.constraint_rules.get(intent.schema.domain.value, [])
        current = set(intent.schema.constraints)
        required = set(domain_rules)
        return len(required - current) > 0


class ChainOfIntent:
    """
    The main Chain of Intent implementation.
    
    This class orchestrates the transformation of intents through a series
    of semantic-preserving steps to arrive at a well-specified, unambiguous
    intent that can be safely executed.
    """
    
    def __init__(self, intent_space: IntentSpace):
        """
        Initialize the Chain of Intent.
        
        Args:
            intent_space: The intent space for managing intents
        """
        self.intent_space = intent_space
        self.transformers: List[IntentTransformer] = []
        self.transformation_history: List[TransformationStep] = []
        self.semantic_threshold = 0.8  # Minimum semantic preservation score
    
    def add_transformer(self, transformer: IntentTransformer) -> None:
        """Add a transformer to the chain."""
        self.transformers.append(transformer)
    
    def process(self, initial_intent: Intent, max_steps: int = 10) -> Intent:
        """
        Process an intent through the chain of transformations.
        
        Args:
            initial_intent: The starting intent
            max_steps: Maximum transformation steps to prevent infinite loops
            
        Returns:
            The final transformed intent
        """
        current_intent = initial_intent
        self.intent_space.add(current_intent)
        step_count = 0
        
        logger.info(f"Starting Chain of Intent processing for intent {initial_intent.id}")
        
        while step_count < max_steps:
            # Find applicable transformers
            applicable = [t for t in self.transformers if t.can_transform(current_intent)]
            
            if not applicable:
                logger.info("No more applicable transformers, chain complete")
                break
            
            # Apply first applicable transformer
            transformer = applicable[0]
            logger.info(f"Applying transformer: {transformer.__class__.__name__}")
            
            try:
                new_intent, rationale = transformer.transform(
                    current_intent,
                    context={"step": step_count, "history": self.transformation_history}
                )
                
                # Verify semantic preservation
                if not self._verify_semantic_preservation(current_intent, new_intent):
                    logger.warning(f"Semantic preservation check failed, skipping transformation")
                    continue
                
                # Record transformation
                step = TransformationStep(
                    from_intent=current_intent,
                    to_intent=new_intent,
                    transformation_type=transformer.__class__.__name__,
                    rationale=rationale,
                    semantic_preserved=True
                )
                self.transformation_history.append(step)
                
                # Update current intent
                self.intent_space.add(new_intent)
                current_intent = new_intent
                step_count += 1
                
                logger.info(f"Transformation complete: {rationale}")
                
            except Exception as e:
                logger.error(f"Error in transformation: {e}")
                break
        
        if step_count >= max_steps:
            logger.warning(f"Reached maximum transformation steps ({max_steps})")
        
        return current_intent
    
    def _verify_semantic_preservation(self, from_intent: Intent, to_intent: Intent) -> bool:
        """
        Verify that semantic meaning is preserved in transformation.
        
        This is a simplified check - in practice, this would use more
        sophisticated semantic similarity measures.
        """
        # Check that core task is preserved
        if from_intent.schema.domain != to_intent.schema.domain:
            return False
        
        # Check that transformations only add, not remove information
        if not all(f in to_intent.schema.focus for f in from_intent.schema.focus):
            return False
        
        if not all(c in to_intent.schema.constraints for c in from_intent.schema.constraints):
            return False
        
        # Calculate semantic similarity
        distance = from_intent.distance_to(to_intent)
        similarity = 1 - distance
        
        return similarity >= self.semantic_threshold
    
    def get_transformation_chain(self) -> List[Intent]:
        """Get the complete chain of intents from the processing history."""
        if not self.transformation_history:
            return []
        
        chain = [self.transformation_history[0].from_intent]
        chain.extend(step.to_intent for step in self.transformation_history)
        
        return chain
    
    def visualize_chain(self) -> str:
        """Generate a text visualization of the transformation chain."""
        chain = self.get_transformation_chain()
        if not chain:
            return "Empty chain"
        
        lines = ["Chain of Intent Transformation:"]
        lines.append("=" * 50)
        
        for i, intent in enumerate(chain):
            lines.append(f"\nStep {i}: Intent {intent.id}")
            lines.append(f"  Task: {intent.schema.task}")
            lines.append(f"  Focus: {', '.join(intent.schema.focus) if intent.schema.focus else 'None'}")
            lines.append(f"  Constraints: {', '.join(intent.schema.constraints) if intent.schema.constraints else 'None'}")
            
            if i < len(self.transformation_history):
                step = self.transformation_history[i]
                lines.append(f"  ↓ {step.transformation_type}: {step.rationale}")
        
        return "\n".join(lines)
    
    def validate_final_intent(self, intent: Intent) -> Tuple[bool, List[str]]:
        """
        Validate that the final intent is ready for execution.
        
        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        issues = []
        
        # Check schema completeness
        if not intent.schema.validate():
            issues.append("Intent schema validation failed")
        
        # Check ambiguity level
        entropy = self.intent_space.compute_intent_entropy(intent)
        if entropy > 0.3:
            issues.append(f"Intent still has high ambiguity (entropy: {entropy:.2f})")
        
        # Check for required elements based on domain
        if intent.schema.domain.value in ['legal', 'medical', 'military']:
            if not intent.schema.constraints:
                issues.append(f"High-stakes domain '{intent.schema.domain.value}' requires explicit constraints")
        
        # Check transformation chain integrity
        if len(self.transformation_history) > 0:
            if not all(step.semantic_preserved for step in self.transformation_history):
                issues.append("Semantic preservation violated in transformation chain")
        
        return len(issues) == 0, issues