from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent_baseline import ACK, KEY_SEPARATOR
from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    ProfileDecay,
    UserProfileStore,
    answer_from_profile,
    asked_fields,
    estimate_tokens,
    extract_facts,
    parse_profile,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages

# Resolved by name when langchain builds the tool schemas; absent in the offline-only install.
try:
    from langchain.agents.middleware import ModelRequest
    from langchain.tools import ToolRuntime
except ImportError:
    ModelRequest = ToolRuntime = None

LIVE_SYSTEM = (
    "Bạn là trợ lý có bộ nhớ dài hạn. Trả lời ngắn gọn bằng tiếng Việt.\n"
    "Hồ sơ người dùng (User.md) nằm bên dưới và là nguồn sự thật về người dùng.\n"
    "Khi người dùng nói một thông tin ổn định về chính họ (tên, nơi ở, nghề, style trả lời, sở thích, đồ uống, món ăn, thú cưng), "
    "hãy lưu bằng công cụ edit_user_profile hoặc write_user_profile, mỗi dòng dạng '- Nhãn: giá trị', rồi mới trả lời.\n"
    "Khi có đính chính, thay giá trị cũ bằng giá trị mới; không giữ cả hai.\n"
    "Không lưu câu hỏi, câu đùa, nơi chỉ đi họp hay công tác, kế hoạch chưa chắc chắn.\n"
    "Khi được hỏi, chỉ trả lời giá trị hiện tại từ hồ sơ."
)
SUMMARY_SOURCE = "summarization"


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: thread history with compaction, plus a persistent `User.md` per user."""

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        *,
        decay_half_life: float | None = None,
        decay_min_strength: float = 0.25,
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.decay = ProfileDecay(self.profile_store, decay_half_life, decay_min_strength) if decay_half_life else None
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._threads: dict[str, set[str]] = {}
        self._live_compactions: dict[str, int] = {}
        self._live_summary: dict[str, str] = {}
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def _key(self, user_id: str, thread_id: str) -> str:
        key = f"{user_id}{KEY_SEPARATOR}{thread_id}"
        self._threads.setdefault(thread_id, set()).add(key)
        return key

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return sum(self.thread_tokens.get(key, 0) for key in self._threads.get(thread_id, ()))

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(self.thread_prompt_tokens.get(key, 0) for key in self._threads.get(thread_id, ()))

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(
            self.compact_memory.compaction_count(key) + self._live_compactions.get(key, 0)
            for key in self._threads.get(thread_id, ())
        )

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = self._key(user_id, thread_id)
        if self.decay:
            self.decay.begin_turn(user_id)
        facts = extract_facts(message, self.config.confidence_threshold)
        if facts:
            self.profile_store.upsert_facts(user_id, facts)
            if self.decay:
                self.decay.record(user_id, facts)
        self.compact_memory.append(key, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)
        if self.decay:
            self.decay.touch(user_id, asked_fields(message) or [])
        self.compact_memory.append(key, "assistant", response)
        self.thread_tokens[key] = self.thread_tokens.get(key, 0) + estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[key] = self.thread_prompt_tokens.get(key, 0) + prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        context = self.compact_memory.context(self._key(user_id, thread_id))
        return (
            estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(context["summary"])
            + sum(estimate_tokens(m["content"]) for m in context["messages"])
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        profile = parse_profile(self.profile_store.read_text(user_id))
        return answer_from_profile(profile, message) or ACK

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = self._key(user_id, thread_id)
        context = AgentContext(user_id=user_id, memory_path=str(self.profile_store.path_for(user_id)))
        result = self.langchain_agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            {"configurable": {"thread_id": key}},
            context=context,
        )
        response = message_text(result["messages"][-1])
        prompt_tokens = input_tokens_from_usage(turn_messages(result["messages"]))
        if prompt_tokens is None:
            prompt_tokens = sum(estimate_tokens(message_text(m)) for m in result["messages"])
        for item in result["messages"]:
            if item.additional_kwargs.get("lc_source") == SUMMARY_SOURCE and message_text(item) != self._live_summary.get(key):
                self._live_summary[key] = message_text(item)
                self._live_compactions[key] = self._live_compactions.get(key, 0) + 1
        self.thread_tokens[key] = self.thread_tokens.get(key, 0) + estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[key] = self.thread_prompt_tokens.get(key, 0) + prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "live"}

    def _maybe_build_langchain_agent(self):
        from langchain.agents import create_agent
        from langchain.agents.middleware import SummarizationMiddleware, dynamic_prompt
        from langchain.tools import tool
        from langgraph.checkpoint.memory import InMemorySaver

        store = self.profile_store
        model = build_chat_model(self.config.model)

        @tool
        def read_user_profile(runtime: ToolRuntime[AgentContext]) -> str:
            """Read the user's User.md profile."""
            return store.read_text(runtime.context.user_id)

        @tool
        def write_user_profile(content: str, runtime: ToolRuntime[AgentContext]) -> str:
            """Replace the whole User.md with `content` (one '- Label: value' line per fact)."""
            store.write_text(runtime.context.user_id, content.rstrip() + "\n")
            return "saved"

        @tool
        def edit_user_profile(search_text: str, replacement: str, runtime: ToolRuntime[AgentContext]) -> str:
            """Replace the first occurrence of `search_text` in User.md; append `replacement` as a new line when there is no match."""
            user = runtime.context.user_id
            if not store.edit_text(user, search_text, replacement):
                store.write_text(user, store.read_text(user) + replacement.rstrip() + "\n")
            return "saved"

        @dynamic_prompt
        def profile_prompt(request: ModelRequest) -> str:
            profile = store.read_text(request.runtime.context.user_id) or "(trống)"
            return f"{LIVE_SYSTEM}\n\nUser.md:\n{profile}"

        return create_agent(
            model,
            tools=[read_user_profile, write_user_profile, edit_user_profile],
            middleware=[
                profile_prompt,
                SummarizationMiddleware(
                    model=model,
                    trigger=("tokens", self.config.compact_threshold_tokens),
                    keep=("messages", self.config.compact_keep_messages),
                ),
            ],
            context_schema=AgentContext,
            checkpointer=InMemorySaver(),
        )
