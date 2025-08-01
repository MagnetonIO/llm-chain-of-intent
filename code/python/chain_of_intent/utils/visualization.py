"""
Visualization utilities for Chain of Intent.

Provides tools for visualizing intent chains and transformations.
"""

from typing import List, Dict, Any, Optional, Tuple
import json
from datetime import datetime

from ..core.intent import Intent, IntentSpace
from ..core.chain import ChainOfIntent, TransformationStep


class ChainVisualizer:
    """Visualizes Chain of Intent transformations."""
    
    @staticmethod
    def to_mermaid(chain: ChainOfIntent) -> str:
        """
        Generate Mermaid diagram code for the chain.
        
        Returns:
            Mermaid diagram definition as string
        """
        lines = ["graph TD"]
        
        # Get transformation history
        history = chain.transformation_history
        if not history:
            return "graph TD\n    A[No transformations]"
        
        # Add nodes and edges
        seen_intents = set()
        
        # Add initial intent
        initial = history[0].from_intent
        lines.append(f"    {initial.id}[\"{ChainVisualizer._format_intent_label(initial)}\"]")
        seen_intents.add(initial.id)
        
        # Add transformations
        for i, step in enumerate(history):
            # Add target intent if not seen
            if step.to_intent.id not in seen_intents:
                lines.append(f"    {step.to_intent.id}[\"{ChainVisualizer._format_intent_label(step.to_intent)}\"]")
                seen_intents.add(step.to_intent.id)
            
            # Add edge with transformation info
            label = f"{step.transformation_type}<br/>{ChainVisualizer._truncate(step.rationale, 30)}"
            lines.append(f"    {step.from_intent.id} -->|{label}| {step.to_intent.id}")
        
        # Add styling
        lines.extend([
            "",
            "    classDef default fill:#f9f,stroke:#333,stroke-width:2px;",
            "    classDef clarified fill:#9f9,stroke:#333,stroke-width:2px;",
            "    classDef final fill:#99f,stroke:#333,stroke-width:3px;"
        ])
        
        # Apply styles based on transformation type
        for step in history:
            if "clarification" in step.transformation_type.lower():
                lines.append(f"    class {step.to_intent.id} clarified;")
        
        # Style final intent
        if history:
            lines.append(f"    class {history[-1].to_intent.id} final;")
        
        return "\n".join(lines)
    
    @staticmethod
    def to_ascii(chain: ChainOfIntent) -> str:
        """
        Generate ASCII art visualization of the chain.
        
        Returns:
            ASCII representation as string
        """
        history = chain.transformation_history
        if not history:
            return "No transformations recorded"
        
        lines = ["Chain of Intent Transformation Flow", "=" * 40]
        
        # Initial intent
        initial = history[0].from_intent
        lines.append(f"[{initial.id[:8]}] {ChainVisualizer._format_intent_summary(initial)}")
        
        # Each transformation
        for step in history:
            lines.append(f"    ↓")
            lines.append(f"    {step.transformation_type}: {ChainVisualizer._truncate(step.rationale, 50)}")
            lines.append(f"    ↓")
            lines.append(f"[{step.to_intent.id[:8]}] {ChainVisualizer._format_intent_summary(step.to_intent)}")
        
        lines.append("=" * 40)
        
        # Summary statistics
        lines.extend([
            f"Total Steps: {len(history)}",
            f"Semantic Preservation: {'✓' if all(s.semantic_preserved for s in history) else '✗'}",
            f"Final Confidence: {history[-1].to_intent.confidence:.2f}"
        ])
        
        return "\n".join(lines)
    
    @staticmethod
    def to_html(chain: ChainOfIntent) -> str:
        """
        Generate HTML visualization of the chain.
        
        Returns:
            HTML string with embedded styles
        """
        html = """
<!DOCTYPE html>
<html>
<head>
    <title>Chain of Intent Visualization</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        .intent-chain { display: flex; flex-direction: column; gap: 20px; }
        .intent-node { 
            border: 2px solid #333; 
            border-radius: 8px; 
            padding: 15px;
            background-color: #f5f5f5;
        }
        .intent-node.initial { background-color: #ffe6e6; }
        .intent-node.final { background-color: #e6f3ff; }
        .intent-id { font-weight: bold; color: #666; }
        .intent-task { font-size: 1.1em; margin: 5px 0; }
        .intent-details { font-size: 0.9em; color: #666; }
        .transformation {
            margin: 10px 20px;
            padding: 10px;
            background-color: #f0f0f0;
            border-left: 3px solid #666;
        }
        .arrow { text-align: center; font-size: 1.5em; color: #666; }
    </style>
</head>
<body>
    <h1>Chain of Intent Visualization</h1>
    <div class="intent-chain">
"""
        
        history = chain.transformation_history
        if not history:
            html += "<p>No transformations recorded</p>"
        else:
            # Initial intent
            initial = history[0].from_intent
            html += ChainVisualizer._format_intent_html(initial, "initial")
            
            # Transformations
            for step in history:
                html += '<div class="arrow">↓</div>'
                html += f"""
                <div class="transformation">
                    <strong>{step.transformation_type}</strong><br>
                    {step.rationale}<br>
                    <small>Semantic Preserved: {'✓' if step.semantic_preserved else '✗'}</small>
                </div>
                """
                html += '<div class="arrow">↓</div>'
                
                is_final = step == history[-1]
                html += ChainVisualizer._format_intent_html(step.to_intent, "final" if is_final else "")
        
        html += """
    </div>
</body>
</html>
"""
        return html
    
    @staticmethod
    def _format_intent_label(intent: Intent) -> str:
        """Format intent for graph node label."""
        task = ChainVisualizer._truncate(intent.schema.task, 30)
        return f"{intent.id[:8]}<br/>{task}<br/>({intent.confidence:.2f})"
    
    @staticmethod
    def _format_intent_summary(intent: Intent) -> str:
        """Format intent for text summary."""
        task = ChainVisualizer._truncate(intent.schema.task, 60)
        return f"{task} (conf: {intent.confidence:.2f})"
    
    @staticmethod
    def _format_intent_html(intent: Intent, css_class: str = "") -> str:
        """Format intent as HTML node."""
        focus = ", ".join(intent.schema.focus) if intent.schema.focus else "None"
        constraints = ", ".join(intent.schema.constraints) if intent.schema.constraints else "None"
        
        return f"""
        <div class="intent-node {css_class}">
            <div class="intent-id">Intent: {intent.id[:12]}...</div>
            <div class="intent-task">{intent.schema.task}</div>
            <div class="intent-details">
                <strong>Domain:</strong> {intent.schema.domain.value}<br>
                <strong>Focus:</strong> {focus}<br>
                <strong>Constraints:</strong> {constraints}<br>
                <strong>Confidence:</strong> {intent.confidence:.2f}
            </div>
        </div>
        """
    
    @staticmethod
    def _truncate(text: str, max_length: int) -> str:
        """Truncate text to max length with ellipsis."""
        return text if len(text) <= max_length else text[:max_length-3] + "..."


class IntentGraphBuilder:
    """Builds graph representations of intent relationships."""
    
    @staticmethod
    def build_similarity_graph(intent_space: IntentSpace, threshold: float = 0.5) -> Dict[str, Any]:
        """
        Build a graph of intent similarities.
        
        Args:
            intent_space: The intent space to analyze
            threshold: Maximum distance for edge creation
            
        Returns:
            Graph data structure with nodes and edges
        """
        nodes = []
        edges = []
        
        # Create nodes
        for intent_id, intent in intent_space.intents.items():
            nodes.append({
                'id': intent_id,
                'label': IntentGraphBuilder._make_label(intent),
                'domain': intent.schema.domain.value,
                'confidence': intent.confidence,
                'metadata': {
                    'task': intent.schema.task,
                    'focus': intent.schema.focus,
                    'constraints': intent.schema.constraints
                }
            })
        
        # Create edges based on similarity
        processed_pairs = set()
        for id1, intent1 in intent_space.intents.items():
            for id2, intent2 in intent_space.intents.items():
                if id1 >= id2:  # Skip self and already processed pairs
                    continue
                
                pair = tuple(sorted([id1, id2]))
                if pair in processed_pairs:
                    continue
                
                distance = intent1.distance_to(intent2)
                if distance <= threshold:
                    edges.append({
                        'source': id1,
                        'target': id2,
                        'weight': 1 - distance,  # Convert distance to similarity
                        'label': f"sim: {1-distance:.2f}"
                    })
                
                processed_pairs.add(pair)
        
        return {
            'nodes': nodes,
            'edges': edges,
            'metadata': {
                'total_intents': len(nodes),
                'total_edges': len(edges),
                'threshold': threshold
            }
        }
    
    @staticmethod
    def build_transformation_graph(intent_space: IntentSpace) -> Dict[str, Any]:
        """
        Build a graph showing transformation relationships.
        
        Returns:
            Graph with parent-child transformation relationships
        """
        nodes = []
        edges = []
        
        # Create nodes
        for intent_id, intent in intent_space.intents.items():
            nodes.append({
                'id': intent_id,
                'label': IntentGraphBuilder._make_label(intent),
                'domain': intent.schema.domain.value,
                'confidence': intent.confidence,
                'transformations': intent.transformations,
                'is_root': intent.parent_id is None
            })
        
        # Create edges based on parent-child relationships
        for intent_id, intent in intent_space.intents.items():
            if intent.parent_id and intent.parent_id in intent_space.intents:
                # Determine transformation type
                trans_type = intent.transformations[-1] if intent.transformations else "unknown"
                
                edges.append({
                    'source': intent.parent_id,
                    'target': intent_id,
                    'label': trans_type,
                    'type': 'transformation'
                })
        
        return {
            'nodes': nodes,
            'edges': edges,
            'metadata': {
                'total_intents': len(nodes),
                'total_transformations': len(edges),
                'root_intents': sum(1 for n in nodes if n['is_root'])
            }
        }
    
    @staticmethod
    def export_to_graphviz(graph_data: Dict[str, Any]) -> str:
        """
        Export graph data to Graphviz DOT format.
        
        Returns:
            DOT format string
        """
        lines = ["digraph IntentGraph {"]
        lines.append("    rankdir=TB;")
        lines.append("    node [shape=box, style=rounded];")
        
        # Add nodes
        for node in graph_data['nodes']:
            label = node['label'].replace('"', '\\"')
            color = IntentGraphBuilder._get_domain_color(node.get('domain', 'general'))
            lines.append(f'    "{node["id"]}" [label="{label}", fillcolor="{color}", style="filled,rounded"];')
        
        # Add edges
        for edge in graph_data['edges']:
            label = edge.get('label', '').replace('"', '\\"')
            lines.append(f'    "{edge["source"]}" -> "{edge["target"]}" [label="{label}"];')
        
        lines.append("}")
        return "\n".join(lines)
    
    @staticmethod
    def _make_label(intent: Intent) -> str:
        """Create a concise label for an intent node."""
        task = ChainVisualizer._truncate(intent.schema.task, 25)
        return f"{intent.id[:8]}\\n{task}\\n[{intent.confidence:.2f}]"
    
    @staticmethod
    def _get_domain_color(domain: str) -> str:
        """Get color for domain visualization."""
        colors = {
            'general': '#e0e0e0',
            'legal': '#ffe6e6',
            'medical': '#e6ffe6',
            'financial': '#e6e6ff',
            'military': '#ffffe6',
            'technical': '#ffe6ff',
            'creative': '#e6ffff',
            'educational': '#f0e6ff'
        }
        return colors.get(domain, '#ffffff')