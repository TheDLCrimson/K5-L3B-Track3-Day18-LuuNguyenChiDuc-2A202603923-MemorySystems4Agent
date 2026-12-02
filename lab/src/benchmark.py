from __future__ import annotations

import json
import sys
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import DEFAULT_CONFIDENCE, estimate_tokens

ADMISSIONS = ("chưa có thông tin", "không biết", "không nhớ", "chưa rõ")


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _found(answer: str, expected: list[str]) -> int:
    text = _norm(answer)
    return sum(1 for item in expected if _norm(item) in text)


def recall_points(answer: str, expected: list[str]) -> float:
    if not expected:
        return 0.0
    hits = _found(answer, expected)
    return 1.0 if hits == len(expected) else 0.5 if hits else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """0-5: 4 x fraction of expected strings present, +0.5 if it is a real answer (>= 3 words, no admission of not knowing), +0.5 if <= 60 tokens."""
    if not answer.strip():
        return 0.0
    score = 4.0 * (_found(answer, expected) / len(expected)) if expected else 0.0
    if len(answer.split()) >= 3 and not any(marker in _norm(answer) for marker in ADMISSIONS):
        score += 0.5
    if estimate_tokens(answer) <= 60:
        score += 0.5
    return round(min(5.0, score), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    threads: list[str] = []
    users: list[str] = []
    recalls: list[float] = []
    qualities: list[float] = []
    for conv in conversations:
        user = conv["user_id"]
        if user not in users:
            users.append(user)
    growth_before = sum(agent.memory_file_size(user) for user in users)
    for conv in conversations:
        user = conv["user_id"]
        train_thread = f"{conv['id']}-train"
        threads.append(train_thread)
        for turn in conv["turns"]:
            agent.reply(user, train_thread, turn)
        for index, item in enumerate(conv["recall_questions"], start=1):
            thread = f"{conv['id']}-recall-{index}"
            threads.append(thread)
            answer = agent.reply(user, thread, item["question"])["response"]
            recalls.append(recall_points(answer, item["expected_contains"]))
            qualities.append(heuristic_quality(answer, item["expected_contains"]))
    growth_after = sum(agent.memory_file_size(user) for user in users)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(recalls) / len(recalls), 3) if recalls else 0.0,
        response_quality=round(sum(qualities) / len(qualities), 2) if qualities else 0.0,
        memory_growth_bytes=growth_after - growth_before,
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    headers = [
        "Agent", "Agent tokens only", "Prompt tokens processed", "Cross-session recall",
        "Response quality", "Memory growth (bytes)", "Compactions",
    ]
    table = [
        [r.agent_name, r.agent_tokens_only, r.prompt_tokens_processed, f"{r.recall_score:.3f}",
         f"{r.response_quality:.2f}", r.memory_growth_bytes, r.compactions]
        for r in rows
    ]
    return tabulate(table, headers=headers, tablefmt="github")


def run_suite(title: str, path: Path, config, offline: bool = True) -> str:
    conversations = load_conversations(path)
    turns = sum(len(c["turns"]) for c in conversations)
    questions = sum(len(c["recall_questions"]) for c in conversations)
    rows = []
    with TemporaryDirectory(prefix="memory-bench-") as tmp:
        for name, factory in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
            suite_config = replace(config, state_dir=Path(tmp) / name.lower())
            suite_config.state_dir.mkdir(parents=True, exist_ok=True)
            rows.append(run_agent_benchmark(name, factory(suite_config, force_offline=offline), conversations, suite_config))
    header = f"## {title}: {len(conversations)} conversations, {turns} turns, {questions} recall questions"
    return f"{header}\n\n{format_rows(rows)}\n"


# Synthetic cases written for the bonus A/B runs; `forbidden` is read only by the scorer, never by an agent.
CONFIDENCE_CASES = [
    {"id": "hedged", "user_id": "bonus-hedged", "turns": [
        "Mình tên là Hà My. Mình đang sống ở Huế và làm data engineer.",
        "Hình như mình sắp chuyển sang Hà Nội.",
        "Có lẽ mình sẽ làm product manager nếu có cơ hội.",
    ], "recall_questions": [
        {"question": "Mình đang ở đâu và làm nghề gì?", "expected_contains": ["Huế", "data engineer"],
         "forbidden": ["Hà Nội", "product manager"]},
    ]},
    {"id": "confirmed", "user_id": "bonus-confirmed", "turns": [
        "Mình sống ở Huế.",
        "Mình đã chuyển sang sống ở Hà Nội.",
    ], "recall_questions": [
        {"question": "Mình đang ở đâu?", "expected_contains": ["Hà Nội"], "forbidden": ["Huế"]},
    ]},
]
DECAY_CASES = [
    {"id": "decay", "user_id": "bonus-decay", "turns": [
        "Mình tên là Hà My. Mình sống ở Huế.",
        "Món ăn yêu thích là bún bò.",
        "Đồ uống yêu thích là trà đá.",
        *["Hôm nay mình viết thêm test cho benchmark." if i % 3 else "Mình vẫn ở Huế." for i in range(1, 13)],
    ], "recall_questions": [
        {"question": "Mình tên gì?", "expected_contains": ["Hà My"]},
        {"question": "Món ăn yêu thích của mình là gì?", "expected_contains": ["bún bò"]},
        {"question": "Đồ uống yêu thích của mình là gì?", "expected_contains": ["trà đá"]},
        {"question": "Mình đang ở đâu?", "expected_contains": ["Huế"]},
    ]},
]


def probe(agent, conversations: list[dict[str, Any]]) -> tuple[float, int, int]:
    """Returns (recall, answers that contain a forbidden value, profile bytes) over fresh-thread questions."""
    recalls, wrong = [], 0
    for conv in conversations:
        for turn in conv["turns"]:
            agent.reply(conv["user_id"], conv["id"], turn)
        for index, item in enumerate(conv["recall_questions"]):
            answer = agent.reply(conv["user_id"], f"{conv['id']}-q{index}", item["question"])["response"]
            recalls.append(recall_points(answer, item["expected_contains"]))
            wrong += any(_norm(bad) in _norm(answer) for bad in item.get("forbidden", []))
    size = sum(agent.memory_file_size(conv["user_id"]) for conv in conversations)
    return round(sum(recalls) / len(recalls), 3), wrong, size


def run_bonus(config) -> str:
    headers = ["Setting", "Recall", "Answers with a wrong fact", "Profile bytes"]
    confidence_rows, decay_rows = [], []
    for threshold in (0.0, DEFAULT_CONFIDENCE):
        with TemporaryDirectory(prefix="memory-bonus-") as tmp:
            cfg = replace(config, state_dir=Path(tmp), confidence_threshold=threshold)
            confidence_rows.append([f"confidence_threshold={threshold}", *probe(AdvancedAgent(cfg, force_offline=True), CONFIDENCE_CASES)])
    for label, half_life in (("decay off", None), ("decay half_life=4 turns", 4), ("decay half_life=40 turns", 40)):
        with TemporaryDirectory(prefix="memory-bonus-") as tmp:
            cfg = replace(config, state_dir=Path(tmp))
            decay_rows.append([label, *probe(AdvancedAgent(cfg, force_offline=True, decay_half_life=half_life), DECAY_CASES)])
    sections = [
        "## B1 confidence threshold (synthetic hedged vs confirmed statements)",
        tabulate(confidence_rows, headers=headers, tablefmt="github"),
        "## B2 memory decay (name, food, drink said once; location repeated; 12 filler turns)",
        tabulate(decay_rows, headers=headers, tablefmt="github"),
    ]
    return "\n\n".join(sections) + "\n"


def main() -> None:
    config = load_config(Path(__file__).resolve().parents[2])
    if "--bonus" in sys.argv:
        print(run_bonus(config))
        return
    data = config.data_dir
    if "--live" in sys.argv:
        if not config.live_mode:
            raise SystemExit("Live mode is off: set LLM_PROVIDER, LLM_MODEL and the provider key in .env (see lab/config/env.example).")
        print(f"Live run: provider={config.model.provider}, model={config.model.model_name}")
        print()
        print(run_suite("Live standard benchmark", data / "conversations.json", config, offline=False))
        print(run_suite("Live long-context stress benchmark", data / "advanced_long_context.json", config, offline=False))
        return
    print(run_suite("Standard benchmark", data / "conversations.json", config))
    print(run_suite("Long-context stress benchmark", data / "advanced_long_context.json", config))
    print(
        "Quality = 4 x (expected strings found / expected) + 0.5 (real answer, no admission) + 0.5 (<= 60 tokens), capped at 5.\n"
        "Tokens use estimate_tokens (ceil(chars / 4)) for every counter; recall turns are included in every column."
    )


if __name__ == "__main__":
    main()
