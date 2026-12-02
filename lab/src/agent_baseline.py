from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    answer_from_profile,
    estimate_tokens,
    extract_facts,
    merge_profile_text,
    parse_profile,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages

ACK = "Mình đã ghi nhận."
LIVE_SYSTEM = "Bạn là trợ lý trò chuyện. Trả lời ngắn gọn bằng tiếng Việt, chỉ dựa vào những gì người dùng đã nói trong cuộc trò chuyện này."
KEY_SEPARATOR = "\x1f"


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0
    profile_text: str = ""


class BaselineAgent:
    """Agent A: remembers only inside one (user, thread) session; never writes `User.md`."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self._threads: dict[str, set[str]] = {}
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def _key(self, user_id: str, thread_id: str) -> str:
        key = f"{user_id}{KEY_SEPARATOR}{thread_id}"
        self._threads.setdefault(thread_id, set()).add(key)
        return key

    def _sessions_of(self, thread_id: str) -> list[SessionState]:
        return [self.sessions[key] for key in self._threads.get(thread_id, ()) if key in self.sessions]

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = self._key(user_id, thread_id)
        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(key, message)
        return self._reply_offline(key, message)

    def token_usage(self, thread_id: str) -> int:
        return sum(s.token_usage for s in self._sessions_of(thread_id))

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(s.prompt_tokens_processed for s in self._sessions_of(thread_id))

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """`thread_id` here is the internal (user, thread) key built by `reply`."""
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        session.profile_text = merge_profile_text(session.profile_text, extract_facts(message, self.config.confidence_threshold))
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        response = answer_from_profile(parse_profile(session.profile_text), message) or ACK
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _reply_live(self, key: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(key, SessionState())
        result = self.langchain_agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            {"configurable": {"thread_id": key}},
        )
        response = message_text(result["messages"][-1])
        prompt_tokens = input_tokens_from_usage(turn_messages(result["messages"]))
        if prompt_tokens is None:
            prompt_tokens = sum(estimate_tokens(message_text(m)) for m in result["messages"])
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "live"}

    def _maybe_build_langchain_agent(self):
        from langchain.agents import create_agent
        from langgraph.checkpoint.memory import InMemorySaver

        return create_agent(
            build_chat_model(self.config.model),
            tools=[],
            system_prompt=LIVE_SYSTEM,
            checkpointer=InMemorySaver(),
        )
