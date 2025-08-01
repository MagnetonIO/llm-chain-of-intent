"""
Chain of Intent: A Framework for Intent Preservation in AI Systems

This module implements the Chain of Intent (CoI) framework, which ensures
semantic preservation of user intent throughout AI reasoning processes.
"""

from .core.intent import Intent, IntentSpace
from .core.chain import ChainOfIntent, IntentTransformer
from .core.verifier import SemanticVerifier, IntentValidator
from .core.clarifier import ClarificationEngine, AmbiguityDetector
from .utils.serialization import IntentSerializer, ChainSerializer

__version__ = "0.1.0"
__author__ = "Matthew Long"

__all__ = [
    "Intent",
    "IntentSpace",
    "ChainOfIntent",
    "IntentTransformer",
    "SemanticVerifier",
    "IntentValidator",
    "ClarificationEngine",
    "AmbiguityDetector",
    "IntentSerializer",
    "ChainSerializer",
]