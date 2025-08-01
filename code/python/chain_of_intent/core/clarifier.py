"""
Clarification and ambiguity detection for Chain of Intent.

This module provides tools for detecting ambiguous intents and
generating clarification questions to resolve them.
"""

from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import numpy as np
from datetime import datetime
import re
import logging

from .intent import Intent, IntentSchema, IntentDomain


logger = logging.getLogger(__name__)


@dataclass
class AmbiguityPattern:
    """Pattern that indicates ambiguity in an intent."""
    pattern: str
    category: str
    priority: float
    clarification_template: str


@dataclass
class ClarificationQuestion:
    """A question to clarify an ambiguous intent."""
    question: str
    options: List[str]
    category: str
    priority: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ClarificationResponse:
    """User's response to clarification questions."""
    question: ClarificationQuestion
    answer: str
    confidence: float = 1.0
    timestamp: datetime = field(default_factory=datetime.now)


class AmbiguityDetector:
    """
    Detects various types of ambiguity in intents.
    """
    
    def __init__(self):
        """Initialize the ambiguity detector with patterns."""
        self.patterns = self._initialize_patterns()
        self.vague_terms = {
            'task': ['something', 'stuff', 'things', 'it', 'that', 'handle', 'process', 'deal with'],
            'quantity': ['some', 'few', 'many', 'several', 'various', 'multiple'],
            'time': ['soon', 'later', 'eventually', 'recently', 'quickly'],
            'quality': ['good', 'bad', 'better', 'best', 'nice', 'okay'],
            'location': ['there', 'here', 'somewhere', 'place', 'area']
        }
    
    def _initialize_patterns(self) -> List[AmbiguityPattern]:
        """Initialize ambiguity detection patterns."""
        return [
            AmbiguityPattern(
                pattern=r'\b(analyze|review|check|look at)\b',
                category='broad_action',
                priority=0.8,
                clarification_template="What specific aspects should I {action}?"
            ),
            AmbiguityPattern(
                pattern=r'\b(all|everything|any|every)\b',
                category='scope_unclear',
                priority=0.7,
                clarification_template="Can you specify the exact scope?"
            ),
            AmbiguityPattern(
                pattern=r'\b(maybe|possibly|might|could|should)\b',
                category='uncertainty',
                priority=0.6,
                clarification_template="Is this a definite requirement or optional?"
            ),
            AmbiguityPattern(
                pattern=r'\b(like|similar to|kind of|sort of)\b',
                category='imprecise_comparison',
                priority=0.5,
                clarification_template="Can you provide specific criteria instead of comparison?"
            )
        ]
    
    def detect_ambiguities(self, intent: Intent) -> List[Tuple[str, float]]:
        """
        Detect ambiguities in an intent.
        
        Returns:
            List of (ambiguity_type, severity) tuples
        """
        ambiguities = []
        
        # Check for vague terms
        vague_score = self._check_vague_terms(intent)
        if vague_score > 0:
            ambiguities.append(('vague_terms', vague_score))
        
        # Check for pattern-based ambiguities
        pattern_ambiguities = self._check_patterns(intent)
        ambiguities.extend(pattern_ambiguities)
        
        # Check for missing specifications
        spec_ambiguities = self._check_specifications(intent)
        ambiguities.extend(spec_ambiguities)
        
        # Check for referential ambiguity
        ref_score = self._check_referential_ambiguity(intent)
        if ref_score > 0:
            ambiguities.append(('referential_ambiguity', ref_score))
        
        return ambiguities
    
    def _check_vague_terms(self, intent: Intent) -> float:
        """Check for vague terms in the intent."""
        text = intent.schema.task.lower()
        vague_count = 0
        total_words = len(text.split())
        
        for category, terms in self.vague_terms.items():
            for term in terms:
                if term in text:
                    vague_count += 1
        
        return min(vague_count / max(total_words, 1), 1.0)
    
    def _check_patterns(self, intent: Intent) -> List[Tuple[str, float]]:
        """Check for pattern-based ambiguities."""
        ambiguities = []
        text = intent.schema.task.lower()
        
        for pattern in self.patterns:
            if re.search(pattern.pattern, text):
                ambiguities.append((pattern.category, pattern.priority))
        
        return ambiguities
    
    def _check_specifications(self, intent: Intent) -> List[Tuple[str, float]]:
        """Check for missing specifications based on domain and task."""
        ambiguities = []
        
        # Check if output format is needed but missing
        output_keywords = ['generate', 'create', 'produce', 'write', 'summarize', 'list']
        needs_format = any(kw in intent.schema.task.lower() for kw in output_keywords)
        if needs_format and not intent.schema.format:
            ambiguities.append(('missing_format', 0.7))
        
        # Check if scope is needed but missing
        scope_keywords = ['all', 'analyze', 'review', 'find', 'search']
        needs_scope = any(kw in intent.schema.task.lower() for kw in scope_keywords)
        if needs_scope and not intent.schema.focus:
            ambiguities.append(('missing_scope', 0.8))
        
        # Domain-specific checks
        if intent.schema.domain in [IntentDomain.LEGAL, IntentDomain.MEDICAL, IntentDomain.FINANCIAL]:
            if not intent.schema.constraints:
                ambiguities.append(('missing_domain_constraints', 0.9))
        
        return ambiguities
    
    def _check_referential_ambiguity(self, intent: Intent) -> float:
        """Check for pronouns and references without clear antecedents."""
        pronouns = ['it', 'they', 'them', 'this', 'that', 'these', 'those']
        text = intent.schema.task.lower()
        words = text.split()
        
        pronoun_count = sum(1 for word in words if word in pronouns)
        
        # Higher score if pronouns appear without sufficient context
        if pronoun_count > 0 and len(intent.schema.context) == 0:
            return min(pronoun_count * 0.3, 1.0)
        
        return 0.0
    
    def compute_ambiguity_score(self, intent: Intent) -> float:
        """
        Compute overall ambiguity score for an intent.
        
        Returns:
            Score between 0 (no ambiguity) and 1 (highly ambiguous)
        """
        ambiguities = self.detect_ambiguities(intent)
        
        if not ambiguities:
            return 0.0
        
        # Weighted average of ambiguity severities
        total_severity = sum(severity for _, severity in ambiguities)
        return min(total_severity / len(ambiguities), 1.0)


class QuestionGenerator(ABC):
    """Abstract base class for clarification question generators."""
    
    @abstractmethod
    def generate(self, intent: Intent, ambiguity_type: str) -> List[ClarificationQuestion]:
        """Generate clarification questions for a specific ambiguity type."""
        pass


class TemplateQuestionGenerator(QuestionGenerator):
    """Generates questions using templates."""
    
    def __init__(self):
        """Initialize with question templates."""
        self.templates = {
            'vague_terms': [
                "When you say '{term}', what specifically do you mean?",
                "Can you provide more details about '{term}'?",
                "What exact {category} are you referring to?"
            ],
            'missing_format': [
                "What format would you like the output in?",
                "How should I present the results?",
                "Do you prefer a specific structure for the output?"
            ],
            'missing_scope': [
                "What specific aspects should I focus on?",
                "Are there particular areas you want me to examine?",
                "What scope should this analysis cover?"
            ],
            'broad_action': [
                "What specific type of {action} do you need?",
                "Which aspects are most important to {action}?",
                "What criteria should I use for this {action}?"
            ],
            'missing_domain_constraints': [
                "What {domain} regulations or constraints should I consider?",
                "Are there specific {domain} requirements to follow?",
                "What compliance or safety rules apply here?"
            ]
        }
        
        self.options = {
            'missing_format': [
                "Detailed report with sections",
                "Bullet-point summary",
                "Table or structured data",
                "Narrative explanation",
                "Visual diagram or chart"
            ],
            'missing_scope': [
                "Comprehensive analysis of all aspects",
                "Focus on critical issues only",
                "Specific subsections or components",
                "High-level overview",
                "Detailed deep-dive"
            ]
        }
    
    def generate(self, intent: Intent, ambiguity_type: str) -> List[ClarificationQuestion]:
        """Generate questions for the given ambiguity type."""
        questions = []
        
        if ambiguity_type not in self.templates:
            # Generic question for unknown types
            return [ClarificationQuestion(
                question="Can you provide more specific details?",
                options=[],
                category=ambiguity_type,
                priority=0.5
            )]
        
        # Get appropriate templates
        templates = self.templates[ambiguity_type]
        options = self.options.get(ambiguity_type, [])
        
        # Generate questions based on context
        if ambiguity_type == 'vague_terms':
            # Find vague terms in the intent
            vague_detector = AmbiguityDetector()
            text = intent.schema.task.lower()
            
            for category, terms in vague_detector.vague_terms.items():
                for term in terms:
                    if term in text:
                        question = templates[0].format(term=term)
                        questions.append(ClarificationQuestion(
                            question=question,
                            options=[],
                            category=ambiguity_type,
                            priority=0.7,
                            metadata={'term': term, 'category': category}
                        ))
                        break
        
        elif ambiguity_type == 'broad_action':
            # Extract the broad action verb
            action_match = re.search(r'\b(analyze|review|check|look at)\b', 
                                   intent.schema.task.lower())
            if action_match:
                action = action_match.group(1)
                question = templates[0].format(action=action)
                questions.append(ClarificationQuestion(
                    question=question,
                    options=[],
                    category=ambiguity_type,
                    priority=0.8,
                    metadata={'action': action}
                ))
        
        elif ambiguity_type == 'missing_domain_constraints':
            # Domain-specific question
            domain = intent.schema.domain.value
            question = templates[0].format(domain=domain)
            questions.append(ClarificationQuestion(
                question=question,
                options=[],
                category=ambiguity_type,
                priority=0.9,
                metadata={'domain': domain}
            ))
        
        else:
            # Use first template with options
            questions.append(ClarificationQuestion(
                question=templates[0],
                options=options,
                category=ambiguity_type,
                priority=0.6
            ))
        
        return questions


class ClarificationEngine:
    """
    Main engine for intent clarification.
    
    Coordinates ambiguity detection and question generation to
    resolve unclear intents through dialogue.
    """
    
    def __init__(self, ambiguity_threshold: float = 0.3):
        """
        Initialize the clarification engine.
        
        Args:
            ambiguity_threshold: Minimum ambiguity score to trigger clarification
        """
        self.ambiguity_threshold = ambiguity_threshold
        self.detector = AmbiguityDetector()
        self.question_generator = TemplateQuestionGenerator()
        self.clarification_history: List[Tuple[Intent, List[ClarificationQuestion]]] = []
    
    def needs_clarification(self, intent: Intent) -> bool:
        """Check if an intent needs clarification."""
        ambiguity_score = self.detector.compute_ambiguity_score(intent)
        return ambiguity_score > self.ambiguity_threshold
    
    def generate_clarification_questions(self, intent: Intent, max_questions: int = 3) -> List[ClarificationQuestion]:
        """
        Generate clarification questions for an ambiguous intent.
        
        Args:
            intent: The intent to clarify
            max_questions: Maximum number of questions to generate
            
        Returns:
            List of clarification questions sorted by priority
        """
        # Detect ambiguities
        ambiguities = self.detector.detect_ambiguities(intent)
        
        if not ambiguities:
            return []
        
        # Sort by severity
        ambiguities.sort(key=lambda x: x[1], reverse=True)
        
        # Generate questions for top ambiguities
        all_questions = []
        for ambiguity_type, severity in ambiguities[:max_questions]:
            questions = self.question_generator.generate(intent, ambiguity_type)
            all_questions.extend(questions)
        
        # Sort by priority and limit
        all_questions.sort(key=lambda q: q.priority, reverse=True)
        selected_questions = all_questions[:max_questions]
        
        # Record in history
        self.clarification_history.append((intent, selected_questions))
        
        return selected_questions
    
    def apply_clarifications(self, intent: Intent, responses: List[ClarificationResponse]) -> Intent:
        """
        Apply clarification responses to create a refined intent.
        
        Args:
            intent: Original intent
            responses: User's responses to clarification questions
            
        Returns:
            New intent with clarifications applied
        """
        # Build updates from responses
        new_focus = list(intent.schema.focus)
        new_constraints = list(intent.schema.constraints)
        new_format = intent.schema.format
        new_context = dict(intent.schema.context)
        
        for response in responses:
            question = response.question
            
            if question.category == 'missing_format':
                new_format = response.answer
            
            elif question.category == 'missing_scope':
                # Add scope elements to focus
                scope_elements = response.answer.split(',')
                new_focus.extend([elem.strip() for elem in scope_elements])
            
            elif question.category == 'missing_domain_constraints':
                # Add constraints
                constraint_elements = response.answer.split(',')
                new_constraints.extend([elem.strip() for elem in constraint_elements])
            
            elif question.category == 'vague_terms':
                # Store clarification in context
                if 'clarifications' not in new_context:
                    new_context['clarifications'] = {}
                term = question.metadata.get('term', 'unknown')
                new_context['clarifications'][term] = response.answer
            
            elif question.category == 'broad_action':
                # Refine the task description
                action = question.metadata.get('action', '')
                if action and action in intent.schema.task.lower():
                    # This is simplified - in practice would use NLP to properly substitute
                    new_context['refined_action'] = response.answer
        
        # Create refined schema
        refined_schema = IntentSchema(
            task=intent.schema.task,  # Could be refined based on clarifications
            domain=intent.schema.domain,
            focus=list(set(new_focus)),  # Remove duplicates
            constraints=list(set(new_constraints)),
            format=new_format,
            priority=intent.schema.priority,
            context=new_context
        )
        
        # Create new intent
        clarified_intent = intent.transform("clarification", refined_schema)
        clarified_intent.confidence = min(1.0, intent.confidence + 0.2)  # Boost confidence
        
        return clarified_intent
    
    def interactive_clarify(self, intent: Intent, interaction_fn: Callable) -> Intent:
        """
        Interactively clarify an intent using a provided interaction function.
        
        Args:
            intent: Intent to clarify
            interaction_fn: Function that takes questions and returns responses
            
        Returns:
            Clarified intent
        """
        if not self.needs_clarification(intent):
            logger.info(f"Intent {intent.id} does not need clarification")
            return intent
        
        questions = self.generate_clarification_questions(intent)
        if not questions:
            return intent
        
        # Get responses through interaction function
        responses = interaction_fn(questions)
        
        # Apply clarifications
        clarified = self.apply_clarifications(intent, responses)
        
        # Check if further clarification is needed
        if self.needs_clarification(clarified):
            logger.info("Additional clarification may be needed")
            # Could recursively clarify, but limit iterations
        
        return clarified