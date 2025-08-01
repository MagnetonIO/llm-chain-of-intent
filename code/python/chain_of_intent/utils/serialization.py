"""
Serialization utilities for Chain of Intent objects.

Provides JSON serialization/deserialization for intents and chains.
"""

import json
from typing import Dict, Any, List, Optional
from datetime import datetime
import numpy as np
import base64

from ..core.intent import Intent, IntentSchema, IntentDomain, IntentSpace
from ..core.chain import ChainOfIntent, TransformationStep


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy arrays."""
    
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return {
                '_type': 'ndarray',
                'data': base64.b64encode(obj.tobytes()).decode('utf-8'),
                'shape': obj.shape,
                'dtype': str(obj.dtype)
            }
        elif isinstance(obj, datetime):
            return {
                '_type': 'datetime',
                'value': obj.isoformat()
            }
        elif isinstance(obj, IntentDomain):
            return obj.value
        return super().default(obj)


class NumpyDecoder(json.JSONDecoder):
    """JSON decoder that handles numpy arrays."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(object_hook=self.object_hook, *args, **kwargs)
    
    def object_hook(self, obj):
        if '_type' not in obj:
            return obj
        
        if obj['_type'] == 'ndarray':
            data = base64.b64decode(obj['data'])
            dtype = np.dtype(obj['dtype'])
            return np.frombuffer(data, dtype=dtype).reshape(obj['shape'])
        elif obj['_type'] == 'datetime':
            return datetime.fromisoformat(obj['value'])
        
        return obj


class IntentSerializer:
    """Serializes and deserializes Intent objects."""
    
    @staticmethod
    def to_json(intent: Intent) -> str:
        """Serialize an Intent to JSON string."""
        data = {
            'id': intent.id,
            'raw_input': intent.raw_input,
            'schema': {
                'task': intent.schema.task,
                'domain': intent.schema.domain.value,
                'focus': intent.schema.focus,
                'constraints': intent.schema.constraints,
                'format': intent.schema.format,
                'priority': intent.schema.priority,
                'context': intent.schema.context
            },
            'embedding': intent.embedding,
            'confidence': intent.confidence,
            'timestamp': intent.timestamp,
            'parent_id': intent.parent_id,
            'transformations': intent.transformations,
            'metadata': intent.metadata
        }
        return json.dumps(data, cls=NumpyEncoder, indent=2)
    
    @staticmethod
    def from_json(json_str: str) -> Intent:
        """Deserialize an Intent from JSON string."""
        data = json.loads(json_str, cls=NumpyDecoder)
        
        # Reconstruct schema
        schema = IntentSchema(
            task=data['schema']['task'],
            domain=IntentDomain(data['schema']['domain']),
            focus=data['schema']['focus'],
            constraints=data['schema']['constraints'],
            format=data['schema']['format'],
            priority=data['schema']['priority'],
            context=data['schema']['context']
        )
        
        # Reconstruct intent
        intent = Intent(
            id=data['id'],
            raw_input=data['raw_input'],
            schema=schema,
            embedding=data.get('embedding'),
            confidence=data['confidence'],
            timestamp=data['timestamp'],
            parent_id=data.get('parent_id'),
            transformations=data.get('transformations', []),
            metadata=data.get('metadata', {})
        )
        
        return intent
    
    @staticmethod
    def to_dict(intent: Intent) -> Dict[str, Any]:
        """Convert Intent to dictionary."""
        return json.loads(IntentSerializer.to_json(intent))
    
    @staticmethod
    def from_dict(data: Dict[str, Any]) -> Intent:
        """Create Intent from dictionary."""
        return IntentSerializer.from_json(json.dumps(data))


class ChainSerializer:
    """Serializes and deserializes Chain of Intent objects."""
    
    @staticmethod
    def to_json(chain: ChainOfIntent, include_history: bool = True) -> str:
        """
        Serialize a ChainOfIntent to JSON string.
        
        Args:
            chain: The chain to serialize
            include_history: Whether to include transformation history
        """
        data = {
            'semantic_threshold': chain.semantic_threshold,
            'transformers': [t.__class__.__name__ for t in chain.transformers],
            'intents': {}
        }
        
        # Serialize all intents in the space
        for intent_id, intent in chain.intent_space.intents.items():
            data['intents'][intent_id] = IntentSerializer.to_dict(intent)
        
        # Serialize transformation history if requested
        if include_history:
            data['transformation_history'] = []
            for step in chain.transformation_history:
                step_data = {
                    'from_intent_id': step.from_intent.id,
                    'to_intent_id': step.to_intent.id,
                    'transformation_type': step.transformation_type,
                    'rationale': step.rationale,
                    'semantic_preserved': step.semantic_preserved,
                    'timestamp': step.timestamp,
                    'metadata': step.metadata
                }
                data['transformation_history'].append(step_data)
        
        return json.dumps(data, cls=NumpyEncoder, indent=2)
    
    @staticmethod
    def from_json(json_str: str, intent_space: Optional[IntentSpace] = None) -> ChainOfIntent:
        """
        Deserialize a ChainOfIntent from JSON string.
        
        Args:
            json_str: JSON string to deserialize
            intent_space: Optional existing intent space to use
            
        Returns:
            Reconstructed ChainOfIntent (without transformers)
        """
        data = json.loads(json_str, cls=NumpyDecoder)
        
        # Create or use provided intent space
        if intent_space is None:
            intent_space = IntentSpace()
        
        # Reconstruct intents
        for intent_id, intent_data in data['intents'].items():
            intent = IntentSerializer.from_dict(intent_data)
            intent_space.add(intent)
        
        # Create chain
        chain = ChainOfIntent(intent_space)
        chain.semantic_threshold = data['semantic_threshold']
        
        # Reconstruct transformation history if present
        if 'transformation_history' in data:
            for step_data in data['transformation_history']:
                from_intent = intent_space.get(step_data['from_intent_id'])
                to_intent = intent_space.get(step_data['to_intent_id'])
                
                if from_intent and to_intent:
                    step = TransformationStep(
                        from_intent=from_intent,
                        to_intent=to_intent,
                        transformation_type=step_data['transformation_type'],
                        rationale=step_data['rationale'],
                        semantic_preserved=step_data['semantic_preserved'],
                        timestamp=step_data['timestamp'],
                        metadata=step_data.get('metadata', {})
                    )
                    chain.transformation_history.append(step)
        
        return chain
    
    @staticmethod
    def export_chain_summary(chain: ChainOfIntent) -> Dict[str, Any]:
        """Export a summary of the chain for analysis."""
        summary = {
            'total_intents': len(chain.intent_space.intents),
            'transformation_steps': len(chain.transformation_history),
            'semantic_threshold': chain.semantic_threshold,
            'transformer_types': [t.__class__.__name__ for t in chain.transformers]
        }
        
        # Add chain progression
        if chain.transformation_history:
            summary['chain_progression'] = []
            
            # Start with first intent
            current = chain.transformation_history[0].from_intent
            summary['chain_progression'].append({
                'step': 0,
                'intent_id': current.id,
                'task': current.schema.task,
                'confidence': current.confidence
            })
            
            # Add each transformation
            for i, step in enumerate(chain.transformation_history):
                summary['chain_progression'].append({
                    'step': i + 1,
                    'intent_id': step.to_intent.id,
                    'task': step.to_intent.schema.task,
                    'confidence': step.to_intent.confidence,
                    'transformation': step.transformation_type,
                    'rationale': step.rationale
                })
        
        return summary
    
    @staticmethod
    def save_to_file(chain: ChainOfIntent, filepath: str) -> None:
        """Save chain to a JSON file."""
        with open(filepath, 'w') as f:
            f.write(ChainSerializer.to_json(chain))
    
    @staticmethod
    def load_from_file(filepath: str, intent_space: Optional[IntentSpace] = None) -> ChainOfIntent:
        """Load chain from a JSON file."""
        with open(filepath, 'r') as f:
            return ChainSerializer.from_json(f.read(), intent_space)