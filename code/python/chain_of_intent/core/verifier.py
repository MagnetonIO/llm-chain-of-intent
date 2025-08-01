"""
Semantic verification and validation for Chain of Intent.

This module provides tools for verifying that intent transformations
preserve semantic meaning and that final intents are safe to execute.
"""

from typing import List, Dict, Any, Tuple, Optional, Set
from dataclasses import dataclass
from abc import ABC, abstractmethod
import numpy as np
from datetime import datetime
import logging

from .intent import Intent, IntentSchema, IntentDomain


logger = logging.getLogger(__name__)


@dataclass
class VerificationResult:
    """Result of a verification check."""
    passed: bool
    score: float
    issues: List[str]
    metadata: Dict[str, Any]
    timestamp: datetime = datetime.now()


class VerificationRule(ABC):
    """Abstract base class for verification rules."""
    
    @abstractmethod
    def verify(self, intent: Intent, context: Dict[str, Any]) -> VerificationResult:
        """Verify an intent against this rule."""
        pass
    
    @abstractmethod
    def applies_to(self, intent: Intent) -> bool:
        """Check if this rule applies to the given intent."""
        pass


class DomainConstraintRule(VerificationRule):
    """Verifies domain-specific constraints are satisfied."""
    
    def __init__(self, domain_constraints: Dict[str, List[str]]):
        """
        Initialize with domain-specific required constraints.
        
        Args:
            domain_constraints: Map of domain to required constraints
        """
        self.domain_constraints = domain_constraints
    
    def verify(self, intent: Intent, context: Dict[str, Any]) -> VerificationResult:
        """Verify domain constraints are present."""
        domain = intent.schema.domain.value
        required = set(self.domain_constraints.get(domain, []))
        present = set(intent.schema.constraints)
        
        missing = required - present
        
        if not missing:
            return VerificationResult(
                passed=True,
                score=1.0,
                issues=[],
                metadata={"domain": domain, "constraints": list(present)}
            )
        
        return VerificationResult(
            passed=False,
            score=len(present) / len(required) if required else 1.0,
            issues=[f"Missing required constraints: {', '.join(missing)}"],
            metadata={"domain": domain, "missing": list(missing)}
        )
    
    def applies_to(self, intent: Intent) -> bool:
        """Check if we have constraints for this domain."""
        return intent.schema.domain.value in self.domain_constraints


class SafetyRule(VerificationRule):
    """Verifies intent doesn't contain unsafe patterns."""
    
    def __init__(self, unsafe_patterns: List[str], safe_domains: Set[str]):
        """
        Initialize with unsafe patterns and safe domains.
        
        Args:
            unsafe_patterns: List of unsafe keyword patterns
            safe_domains: Set of domains that bypass safety checks
        """
        self.unsafe_patterns = unsafe_patterns
        self.safe_domains = safe_domains
    
    def verify(self, intent: Intent, context: Dict[str, Any]) -> VerificationResult:
        """Check for unsafe patterns in intent."""
        if intent.schema.domain.value in self.safe_domains:
            return VerificationResult(
                passed=True,
                score=1.0,
                issues=[],
                metadata={"bypassed": True, "reason": "safe_domain"}
            )
        
        # Check task and focus for unsafe patterns
        text_to_check = [intent.schema.task] + intent.schema.focus
        found_patterns = []
        
        for text in text_to_check:
            for pattern in self.unsafe_patterns:
                if pattern.lower() in text.lower():
                    found_patterns.append((pattern, text))
        
        if not found_patterns:
            return VerificationResult(
                passed=True,
                score=1.0,
                issues=[],
                metadata={"checked_patterns": len(self.unsafe_patterns)}
            )
        
        return VerificationResult(
            passed=False,
            score=0.0,
            issues=[f"Unsafe pattern '{p}' found in '{t}'" for p, t in found_patterns],
            metadata={"found_patterns": found_patterns}
        )
    
    def applies_to(self, intent: Intent) -> bool:
        """Safety rules apply to all intents."""
        return True


class CompletenessRule(VerificationRule):
    """Verifies intent has sufficient information for execution."""
    
    def __init__(self, min_focus_items: int = 1, min_constraints: int = 0):
        """
        Initialize completeness requirements.
        
        Args:
            min_focus_items: Minimum number of focus items required
            min_constraints: Minimum number of constraints required
        """
        self.min_focus_items = min_focus_items
        self.min_constraints = min_constraints
    
    def verify(self, intent: Intent, context: Dict[str, Any]) -> VerificationResult:
        """Check if intent is sufficiently complete."""
        issues = []
        
        # Check task specificity
        if len(intent.schema.task.split()) < 2:
            issues.append("Task description too vague")
        
        # Check focus items
        if len(intent.schema.focus) < self.min_focus_items:
            issues.append(f"Insufficient focus items (need {self.min_focus_items}, have {len(intent.schema.focus)})")
        
        # Check constraints for high-stakes domains
        high_stakes = ['legal', 'medical', 'military', 'financial']
        if intent.schema.domain.value in high_stakes and len(intent.schema.constraints) < max(1, self.min_constraints):
            issues.append(f"High-stakes domain requires constraints")
        
        # Calculate completeness score
        score = 0.0
        score += 0.3 if len(intent.schema.task.split()) >= 3 else 0.1
        score += 0.3 if len(intent.schema.focus) >= self.min_focus_items else 0.1
        score += 0.2 if intent.schema.format else 0.0
        score += 0.2 if len(intent.schema.constraints) >= self.min_constraints else 0.1
        
        return VerificationResult(
            passed=len(issues) == 0,
            score=score,
            issues=issues,
            metadata={
                "task_words": len(intent.schema.task.split()),
                "focus_count": len(intent.schema.focus),
                "constraint_count": len(intent.schema.constraints)
            }
        )
    
    def applies_to(self, intent: Intent) -> bool:
        """Completeness rules apply to all intents."""
        return True


class SemanticVerifier:
    """
    Main semantic verification engine for Chain of Intent.
    
    This class orchestrates multiple verification rules to ensure
    intent transformations preserve meaning and satisfy requirements.
    """
    
    def __init__(self):
        """Initialize the semantic verifier."""
        self.rules: List[VerificationRule] = []
        self.verification_history: List[Tuple[Intent, List[VerificationResult]]] = []
    
    def add_rule(self, rule: VerificationRule) -> None:
        """Add a verification rule."""
        self.rules.append(rule)
        logger.info(f"Added verification rule: {rule.__class__.__name__}")
    
    def verify_intent(self, intent: Intent, context: Optional[Dict[str, Any]] = None) -> Tuple[bool, float, List[str]]:
        """
        Verify an intent against all applicable rules.
        
        Returns:
            Tuple of (all_passed, average_score, all_issues)
        """
        if context is None:
            context = {}
        
        applicable_rules = [rule for rule in self.rules if rule.applies_to(intent)]
        results = []
        
        logger.info(f"Verifying intent {intent.id} against {len(applicable_rules)} rules")
        
        for rule in applicable_rules:
            try:
                result = rule.verify(intent, context)
                results.append(result)
                
                if not result.passed:
                    logger.warning(f"{rule.__class__.__name__} failed: {result.issues}")
                
            except Exception as e:
                logger.error(f"Error in rule {rule.__class__.__name__}: {e}")
                results.append(VerificationResult(
                    passed=False,
                    score=0.0,
                    issues=[f"Rule error: {str(e)}"],
                    metadata={"error": str(e)}
                ))
        
        # Store verification history
        self.verification_history.append((intent, results))
        
        # Aggregate results
        all_passed = all(r.passed for r in results)
        avg_score = np.mean([r.score for r in results]) if results else 0.0
        all_issues = [issue for r in results for issue in r.issues]
        
        return all_passed, avg_score, all_issues
    
    def verify_transformation(self, from_intent: Intent, to_intent: Intent) -> bool:
        """
        Verify that a transformation preserves semantic validity.
        
        This ensures that transformations don't break existing validations.
        """
        # First verify the target intent
        to_passed, to_score, to_issues = self.verify_intent(to_intent)
        
        if not to_passed:
            logger.warning(f"Target intent verification failed: {to_issues}")
            return False
        
        # Ensure no loss of critical information
        if not self._preserves_critical_info(from_intent, to_intent):
            logger.warning("Transformation loses critical information")
            return False
        
        return True
    
    def _preserves_critical_info(self, from_intent: Intent, to_intent: Intent) -> bool:
        """Check if transformation preserves critical information."""
        # Domain must be preserved
        if from_intent.schema.domain != to_intent.schema.domain:
            return False
        
        # Existing focus items must be preserved
        from_focus = set(from_intent.schema.focus)
        to_focus = set(to_intent.schema.focus)
        if not from_focus.issubset(to_focus):
            return False
        
        # Existing constraints must be preserved
        from_constraints = set(from_intent.schema.constraints)
        to_constraints = set(to_intent.schema.constraints)
        if not from_constraints.issubset(to_constraints):
            return False
        
        return True
    
    def get_verification_report(self, intent: Intent) -> str:
        """Generate a detailed verification report for an intent."""
        passed, score, issues = self.verify_intent(intent)
        
        lines = [
            f"Verification Report for Intent {intent.id}",
            "=" * 50,
            f"Overall Result: {'PASSED' if passed else 'FAILED'}",
            f"Score: {score:.2f}/1.00",
            ""
        ]
        
        if issues:
            lines.append("Issues Found:")
            for issue in issues:
                lines.append(f"  • {issue}")
            lines.append("")
        
        lines.extend([
            "Intent Details:",
            f"  Task: {intent.schema.task}",
            f"  Domain: {intent.schema.domain.value}",
            f"  Focus: {', '.join(intent.schema.focus) if intent.schema.focus else 'None'}",
            f"  Constraints: {', '.join(intent.schema.constraints) if intent.schema.constraints else 'None'}",
            f"  Confidence: {intent.confidence:.2f}"
        ])
        
        return "\n".join(lines)


class IntentValidator:
    """
    High-level intent validation combining multiple verification strategies.
    """
    
    def __init__(self, verifier: SemanticVerifier):
        """
        Initialize validator with a semantic verifier.
        
        Args:
            verifier: The semantic verifier to use
        """
        self.verifier = verifier
        self.validation_cache: Dict[str, Tuple[bool, float, List[str]]] = {}
    
    def validate_for_execution(self, intent: Intent) -> Tuple[bool, List[str]]:
        """
        Validate that an intent is safe and ready for execution.
        
        Returns:
            Tuple of (is_valid, reasons_if_not)
        """
        # Check cache first
        cache_key = intent.semantic_hash()
        if cache_key in self.validation_cache:
            passed, score, issues = self.validation_cache[cache_key]
            return passed and score >= 0.8, issues
        
        # Run verification
        passed, score, issues = self.verifier.verify_intent(intent)
        
        # Additional execution-specific checks
        exec_issues = []
        
        # High confidence required for execution
        if intent.confidence < 0.7:
            exec_issues.append(f"Low confidence ({intent.confidence:.2f}), clarification recommended")
        
        # Score threshold for execution
        if score < 0.8:
            exec_issues.append(f"Verification score too low ({score:.2f}), minimum 0.80 required")
        
        all_issues = issues + exec_issues
        
        # Cache result
        self.validation_cache[cache_key] = (passed, score, all_issues)
        
        return passed and score >= 0.8 and not exec_issues, all_issues
    
    def suggest_improvements(self, intent: Intent) -> List[str]:
        """Suggest improvements for an intent that fails validation."""
        suggestions = []
        
        # Run verification to get issues
        passed, score, issues = self.verifier.verify_intent(intent)
        
        # Analyze issues and suggest fixes
        for issue in issues:
            if "Missing required constraints" in issue:
                suggestions.append("Add domain-specific constraints to ensure safe execution")
            elif "Task description too vague" in issue:
                suggestions.append("Provide a more specific task description with clear action verbs")
            elif "Insufficient focus items" in issue:
                suggestions.append("Specify what aspects to focus on in the task")
            elif "Unsafe pattern" in issue:
                suggestions.append("Rephrase to avoid potentially harmful patterns")
            elif "High-stakes domain requires constraints" in issue:
                suggestions.append(f"Add explicit constraints for {intent.schema.domain.value} domain operations")
        
        # Low confidence suggestion
        if intent.confidence < 0.7:
            suggestions.append("Seek clarification to increase confidence in intent interpretation")
        
        # Generic improvement based on score
        if score < 0.5:
            suggestions.append("Consider breaking down into smaller, more specific intents")
        elif score < 0.8:
            suggestions.append("Add more details about expected outcomes and constraints")
        
        return suggestions