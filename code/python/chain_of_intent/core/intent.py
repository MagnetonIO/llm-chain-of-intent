"""
Intent representation and management in the Chain of Intent framework.

This module defines the fundamental Intent class and IntentSpace for
modeling user intentions as structured, traceable objects.
"""

from typing import Dict, List, Optional, Any, Set, Tuple
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from datetime import datetime
import hashlib
import json


class IntentDomain(Enum):
    """Domains that an intent can belong to."""
    GENERAL = "general"
    LEGAL = "legal"
    FINANCIAL = "financial"
    MEDICAL = "medical"
    MILITARY = "military"
    TECHNICAL = "technical"
    CREATIVE = "creative"
    EDUCATIONAL = "educational"


@dataclass
class IntentSchema:
    """Schema for structured intent representation."""
    task: str
    domain: IntentDomain
    focus: List[str] = field(default_factory=list)
    constraints: List[str] = field(default_factory=list)
    format: Optional[str] = None
    priority: Optional[str] = None
    context: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert schema to dictionary representation."""
        return {
            "task": self.task,
            "domain": self.domain.value,
            "focus": self.focus,
            "constraints": self.constraints,
            "format": self.format,
            "priority": self.priority,
            "context": self.context
        }
    
    def validate(self) -> bool:
        """Validate the intent schema for completeness and consistency."""
        if not self.task or not self.task.strip():
            return False
        if not isinstance(self.focus, list) or not isinstance(self.constraints, list):
            return False
        return True


@dataclass
class Intent:
    """
    Represents a user intent as a first-class object in the system.
    
    An Intent captures the semantic meaning of what a user wants to achieve,
    independent of how it's expressed or how it will be executed.
    """
    
    id: str
    raw_input: str
    schema: IntentSchema
    embedding: Optional[np.ndarray] = None
    confidence: float = 1.0
    timestamp: datetime = field(default_factory=datetime.now)
    parent_id: Optional[str] = None
    transformations: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Generate ID if not provided."""
        if not self.id:
            content = f"{self.raw_input}{self.timestamp.isoformat()}"
            self.id = hashlib.sha256(content.encode()).hexdigest()[:16]
    
    def semantic_hash(self) -> str:
        """Generate a hash based on semantic content, not surface form."""
        semantic_content = {
            "task": self.schema.task,
            "domain": self.schema.domain.value,
            "focus": sorted(self.schema.focus),
            "constraints": sorted(self.schema.constraints)
        }
        return hashlib.sha256(
            json.dumps(semantic_content, sort_keys=True).encode()
        ).hexdigest()[:16]
    
    def distance_to(self, other: 'Intent') -> float:
        """Calculate semantic distance to another intent."""
        if self.embedding is None or other.embedding is None:
            # Fallback to simple feature comparison
            return self._feature_distance(other)
        
        # Cosine distance between embeddings
        cos_sim = np.dot(self.embedding, other.embedding) / (
            np.linalg.norm(self.embedding) * np.linalg.norm(other.embedding)
        )
        return 1 - cos_sim
    
    def _feature_distance(self, other: 'Intent') -> float:
        """Simple feature-based distance calculation."""
        distance = 0.0
        
        # Domain mismatch
        if self.schema.domain != other.schema.domain:
            distance += 0.5
        
        # Task similarity (simplified)
        if self.schema.task != other.schema.task:
            distance += 0.3
        
        # Focus overlap
        focus_overlap = len(set(self.schema.focus) & set(other.schema.focus))
        max_focus = max(len(self.schema.focus), len(other.schema.focus))
        if max_focus > 0:
            distance += 0.1 * (1 - focus_overlap / max_focus)
        
        # Constraint overlap
        constraint_overlap = len(set(self.schema.constraints) & set(other.schema.constraints))
        max_constraints = max(len(self.schema.constraints), len(other.schema.constraints))
        if max_constraints > 0:
            distance += 0.1 * (1 - constraint_overlap / max_constraints)
        
        return min(distance, 1.0)
    
    def transform(self, transformation: str, new_schema: IntentSchema) -> 'Intent':
        """Create a transformed version of this intent."""
        new_intent = Intent(
            id=f"{self.id}_t{len(self.transformations)+1}",
            raw_input=self.raw_input,
            schema=new_schema,
            embedding=self.embedding,  # Will be recomputed later
            confidence=self.confidence,
            parent_id=self.id,
            transformations=self.transformations + [transformation],
            metadata={**self.metadata, "transformed_at": datetime.now().isoformat()}
        )
        return new_intent
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert intent to dictionary representation."""
        return {
            "id": self.id,
            "raw_input": self.raw_input,
            "schema": self.schema.to_dict(),
            "confidence": self.confidence,
            "timestamp": self.timestamp.isoformat(),
            "parent_id": self.parent_id,
            "transformations": self.transformations,
            "metadata": self.metadata
        }


class IntentSpace:
    """
    A metric space for intents with distance and similarity operations.
    
    This class manages a collection of intents and provides operations
    for finding similar intents, clustering, and navigation.
    """
    
    def __init__(self, distance_threshold: float = 0.3):
        """
        Initialize an intent space.
        
        Args:
            distance_threshold: Maximum distance for intents to be considered similar
        """
        self.intents: Dict[str, Intent] = {}
        self.distance_threshold = distance_threshold
        self._distance_cache: Dict[Tuple[str, str], float] = {}
    
    def add(self, intent: Intent) -> None:
        """Add an intent to the space."""
        self.intents[intent.id] = intent
        # Invalidate relevant cache entries
        self._invalidate_cache_for(intent.id)
    
    def remove(self, intent_id: str) -> None:
        """Remove an intent from the space."""
        if intent_id in self.intents:
            del self.intents[intent_id]
            self._invalidate_cache_for(intent_id)
    
    def get(self, intent_id: str) -> Optional[Intent]:
        """Retrieve an intent by ID."""
        return self.intents.get(intent_id)
    
    def find_similar(self, intent: Intent, k: int = 5) -> List[Tuple[Intent, float]]:
        """
        Find the k most similar intents to the given intent.
        
        Returns:
            List of (intent, distance) tuples sorted by distance
        """
        distances = []
        
        for other_id, other_intent in self.intents.items():
            if other_id == intent.id:
                continue
            
            distance = self._get_distance(intent, other_intent)
            if distance <= self.distance_threshold:
                distances.append((other_intent, distance))
        
        # Sort by distance and return top k
        distances.sort(key=lambda x: x[1])
        return distances[:k]
    
    def cluster_by_domain(self) -> Dict[IntentDomain, List[Intent]]:
        """Group intents by their domain."""
        clusters = {domain: [] for domain in IntentDomain}
        
        for intent in self.intents.values():
            clusters[intent.schema.domain].append(intent)
        
        return clusters
    
    def find_transformation_chains(self, start_id: str) -> List[List[Intent]]:
        """Find all transformation chains starting from a given intent."""
        chains = []
        
        def build_chain(intent_id: str, current_chain: List[Intent]):
            intent = self.get(intent_id)
            if not intent:
                return
            
            current_chain.append(intent)
            
            # Find children (intents with this as parent)
            children = [i for i in self.intents.values() if i.parent_id == intent_id]
            
            if not children:
                # Leaf node - add complete chain
                chains.append(current_chain.copy())
            else:
                for child in children:
                    build_chain(child.id, current_chain.copy())
        
        build_chain(start_id, [])
        return chains
    
    def _get_distance(self, intent1: Intent, intent2: Intent) -> float:
        """Get distance between two intents, using cache when possible."""
        cache_key = tuple(sorted([intent1.id, intent2.id]))
        
        if cache_key in self._distance_cache:
            return self._distance_cache[cache_key]
        
        distance = intent1.distance_to(intent2)
        self._distance_cache[cache_key] = distance
        return distance
    
    def _invalidate_cache_for(self, intent_id: str) -> None:
        """Invalidate cache entries involving the given intent."""
        keys_to_remove = [
            key for key in self._distance_cache
            if intent_id in key
        ]
        for key in keys_to_remove:
            del self._distance_cache[key]
    
    def compute_intent_entropy(self, intent: Intent) -> float:
        """
        Compute the entropy of an intent based on its ambiguity.
        
        Higher entropy indicates more ambiguity and need for clarification.
        """
        # Simplified entropy calculation based on schema completeness
        entropy = 0.0
        
        # Missing or vague task increases entropy
        if len(intent.schema.task.split()) < 3:
            entropy += 0.3
        
        # No focus points increases entropy
        if not intent.schema.focus:
            entropy += 0.2
        
        # No constraints might indicate ambiguity
        if not intent.schema.constraints:
            entropy += 0.1
        
        # Low confidence increases entropy
        entropy += (1 - intent.confidence) * 0.4
        
        return min(entropy, 1.0)