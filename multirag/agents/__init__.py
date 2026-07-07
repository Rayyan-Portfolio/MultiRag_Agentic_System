"""RAG agents and a registry for building them from a shared context."""
from __future__ import annotations

from multirag.agents.agentic_rag import AgenticRAGAgent
from multirag.agents.base import BaseRAGAgent
from multirag.agents.corrective_rag import CorrectiveRAGAgent
from multirag.agents.graph_rag import GraphRAGAgent
from multirag.agents.hybrid_rag import HybridRAGAgent
from multirag.agents.hyde_rag import HyDERAGAgent
from multirag.agents.lora_rag import LoraRAGAgent
from multirag.agents.multimodal_rag import MultimodalRAGAgent
from multirag.agents.naive_rag import NaiveRAGAgent
from multirag.agents.parent_child_rag import ParentChildRAGAgent
from multirag.agents.sentence_window_rag import SentenceWindowRAGAgent
from multirag.agents.table_rag import TableRAGAgent
from multirag.deps import RagContext

AGENT_CLASSES: tuple[type[BaseRAGAgent], ...] = (
    NaiveRAGAgent,
    SentenceWindowRAGAgent,
    ParentChildRAGAgent,
    AgenticRAGAgent,
    MultimodalRAGAgent,
    TableRAGAgent,
    GraphRAGAgent,
    HybridRAGAgent,
    HyDERAGAgent,
    CorrectiveRAGAgent,
    LoraRAGAgent,
)

# Canonical agent name ordering used by the RL router.
AGENT_NAMES: list[str] = [cls.name for cls in AGENT_CLASSES]


def build_agents(ctx: RagContext) -> dict[str, BaseRAGAgent]:
    """Instantiate every agent wired to the shared context."""
    return {cls.name: cls(ctx) for cls in AGENT_CLASSES}


__all__ = [
    "AGENT_CLASSES",
    "AGENT_NAMES",
    "BaseRAGAgent",
    "build_agents",
    "AgenticRAGAgent",
    "CorrectiveRAGAgent",
    "GraphRAGAgent",
    "HybridRAGAgent",
    "HyDERAGAgent",
    "LoraRAGAgent",
    "MultimodalRAGAgent",
    "NaiveRAGAgent",
    "ParentChildRAGAgent",
    "SentenceWindowRAGAgent",
    "TableRAGAgent",
]
