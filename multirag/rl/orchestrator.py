"""RL orchestrator: classify -> route (bandit) -> run agent -> log -> learn from feedback."""
from __future__ import annotations

import asyncio
import uuid
from collections import OrderedDict
from typing import Optional

from multirag.agents import build_agents
from multirag.deps import RagContext, build_context
from multirag.logging_config import get_logger
from multirag.rl.bandit_router import BanditRouter
from multirag.rl.question_classifier import classify_question
from multirag.rl.reward_store import load_all_interactions, log_interaction
from multirag.rl.self_improver import SelfImprover

logger = get_logger(__name__)

# Cap on the in-memory interaction lookup cache (avoids full-log rescan on feedback).
_CACHE_SIZE = 2048


class RLOrchestrator:
    def __init__(self, ctx: Optional[RagContext] = None, *, bandit: BanditRouter | None = None) -> None:
        self.ctx = ctx or build_context()
        self.ctx.settings.ensure_dirs()
        self.agents = build_agents(self.ctx)
        self.bandit = bandit or BanditRouter(base_dir=self.ctx.settings.base_dir)
        self.improver = SelfImprover(self.bandit)
        self._interaction_cache: "OrderedDict[str, dict]" = OrderedDict()

    def list_agents(self) -> list[dict]:
        return [{"name": a.name, "description": a.description} for a in self.agents.values()]

    def _cache_interaction(self, record: dict) -> None:
        self._interaction_cache[record["interaction_id"]] = record
        while len(self._interaction_cache) > _CACHE_SIZE:
            self._interaction_cache.popitem(last=False)

    async def query(self, question: str, agent_name: str | None = None, top_k: int = 5) -> dict:
        category = classify_question(question)

        if agent_name:
            selected = agent_name
            bandit_info = {"mode": "manual_override", "category": category}
        else:
            selected, bandit_info = self.bandit.select_agent(category)

        agent = self.agents.get(selected)
        if not agent:
            return {"error": f"Unknown agent: {selected}", "available": list(self.agents.keys())}

        try:
            result = await agent.run(question, top_k)
        except Exception as exc:  # noqa: BLE001 - surface agent failures as structured errors
            logger.exception("Agent %s failed for question %r", selected, question[:80])
            return {"error": f"Agent {selected} failed: {exc}", "agent": selected, "category": category}

        interaction_id = str(uuid.uuid4())[:8]
        result["interaction_id"] = interaction_id
        result["category"] = category
        result["routing"] = bandit_info
        result["routed_to"] = selected
        result["feedback_hint"] = (
            f"Rate this with POST /feedback: interaction_id={interaction_id}, reward=0.0-1.0"
        )

        record = {
            "interaction_id": interaction_id,
            "question": question,
            "agent": selected,
            "category": category,
            "top_k": top_k,
            "num_sources": result.get("num_sources", 0),
        }
        self._cache_interaction(record)
        log_interaction(record)
        return result

    async def compare(self, question: str, agent_names: list[str], top_k: int = 5) -> dict:
        category = classify_question(question)
        valid = [n for n in agent_names if n in self.agents]
        tasks = [self.agents[n].run(question, top_k) for n in valid]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        comparison: dict[str, dict] = {}
        for name, result in zip(valid, results):
            if isinstance(result, Exception):
                logger.warning("Compare: agent %s failed: %s", name, result)
                comparison[name] = {"error": str(result)}
            else:
                comparison[name] = result
        return {"question": question, "category": category, "comparisons": comparison}

    def _find_interaction(self, interaction_id: str) -> dict | None:
        cached = self._interaction_cache.get(interaction_id)
        if cached:
            return cached
        for record in load_all_interactions():
            if record.get("interaction_id") == interaction_id and "reward" not in record:
                return record
        return None

    def submit_feedback(self, interaction_id: str, reward: float) -> dict:
        original = self._find_interaction(interaction_id)
        if not original:
            return {"error": f"Interaction {interaction_id} not found"}

        self.bandit.update(
            category=original["category"], agent=original["agent"], reward=reward
        )
        log_interaction(
            {
                "interaction_id": interaction_id,
                "type": "feedback",
                "agent": original["agent"],
                "category": original["category"],
                "question": original.get("question", ""),
                "reward": reward,
            }
        )
        return {
            "status": "feedback_recorded",
            "interaction_id": interaction_id,
            "agent": original["agent"],
            "category": original["category"],
            "reward": reward,
            "updated_agent_stats": self.bandit.state.get(original["category"], {}).get(
                original["agent"], {}
            ),
        }
