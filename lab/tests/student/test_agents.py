from __future__ import annotations

from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def make_config(tmp_path: Path):
    config = load_config(tmp_path)
    config.state_dir = tmp_path / "state"
    config.compact_threshold_tokens = 80
    config.compact_keep_messages = 2
    return config


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("lan") == ""
    assert store.file_size("lan") == 0

    original = "- Tên: Lan Anh\n- Nơi ở hiện tại: Huế\n"
    path = store.write_text("lan", original)
    assert path.name == "User.md" and path.read_bytes() == original.encode("utf-8")
    assert store.file_size("lan") == len(original.encode("utf-8"))

    assert store.edit_text("lan", "Huế", "Đà Lạt") is True
    assert store.read_text("lan").splitlines()[1] == "- Nơi ở hiện tại: Đà Lạt"
    before = store.read_text("lan")
    assert store.edit_text("lan", "Huế", "x") is False
    assert store.read_text("lan") == before

    store.write_text("dup", "a a a")
    assert store.edit_text("dup", "a", "b") is True
    assert store.read_text("dup") == "b a a"

    store.write_text("minh", "Nha Trang")
    assert store.read_text("lan") == before
    assert UserProfileStore(tmp_path / "profiles").read_text("minh") == "Nha Trang"

    assert store.path_for("a/b") != store.path_for("a_b")
    for hostile in ("../../escape", "..\\escape", "C:/escape"):
        store.write_text(hostile, "x")
    assert all((tmp_path / "profiles") in p.parents for p in tmp_path.rglob("User.md"))


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    fact = "Mình tên là Ngọc An."
    long_texts = [f"Bối cảnh kỹ thuật dài về hệ thống số {i}. " * 12 for i in range(10)]
    manager.append("t", "user", fact)
    for text in long_texts:
        manager.append("t", "user", text)

    context = manager.context("t")
    assert manager.compaction_count("t") >= 2
    assert context["compactions"] == manager.compaction_count("t")
    assert context["messages"] == [{"role": "user", "content": text} for text in long_texts[-2:]]
    assert "ngọc an" in context["summary"].casefold()
    replaced = estimate_tokens(fact) + sum(estimate_tokens(text) for text in long_texts[:-2])
    assert 0 < estimate_tokens(context["summary"]) < replaced

    manager.append("short", "user", "xin chào")
    assert manager.compaction_count("short") == 0
    assert manager.context("short")["messages"] == [{"role": "user", "content": "xin chào"}]
    assert manager.context("short")["summary"] == ""


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    statement = "Mình tên là Lan Anh. Mình đang sống ở Đà Nẵng và làm backend engineer."

    first = AdvancedAgent(config, force_offline=True)
    first.reply("lan", "t1", statement)
    profile = first.profile_store.read_text("lan")
    assert "Lan Anh" in profile and "Đà Nẵng" in profile and "backend engineer" in profile

    restarted = AdvancedAgent(config, force_offline=True)
    answer = restarted.reply("lan", "t-new", "Tên mình, nơi ở và nghề của mình là gì?")["response"]
    assert "Lan Anh" in answer and "Đà Nẵng" in answer and "backend engineer" in answer

    baseline = BaselineAgent(config, force_offline=True)
    baseline.reply("lan", "t1", statement)
    assert "Lan Anh" in baseline.reply("lan", "t1", "Mình tên gì?")["response"]
    assert "Lan Anh" not in baseline.reply("lan", "t-new", "Mình tên gì?")["response"]
    assert baseline.memory_file_size("lan") == 0

    restarted.reply("lan", "t2", "Mình không còn ở Đà Nẵng, giờ mình chuyển sang sống ở Huế.")
    restarted.reply("lan", "t2", "Hà Nội chỉ là nơi mình đi họp.")
    restarted.reply("lan", "t2", "Mình có sống ở Đà Nẵng không?")
    corrected = AdvancedAgent(config, force_offline=True).reply("lan", "t3", "Mình đang ở đâu?")["response"]
    assert "Huế" in corrected and "Đà Nẵng" not in corrected and "Hà Nội" not in corrected

    other = restarted.reply("khoa", "t9", "Mình tên gì và ở đâu?")["response"]
    assert "Lan Anh" not in other and "Huế" not in other

    for agent in (restarted, baseline):
        agent.reply("lan", "same", "Mình tên là Lan Anh. " + "Bối cảnh dài. " * 30)
        assert agent.reply("khoa", "same", "Chào")["prompt_tokens"] == estimate_tokens("Chào")
        assert "Lan Anh" not in agent.reply("khoa", "same", "Mình tên gì?")["response"]


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    for agent in (baseline, advanced):
        agent.reply("lan", "short", "Mình tên là Lan Anh. Mình ở Huế.")
        agent.reply("lan", "short", "Cảm ơn bạn.")
    assert advanced.prompt_token_usage("short") > baseline.prompt_token_usage("short")

    last: dict[str, int] = {}
    for agent, name in ((baseline, "baseline"), (advanced, "advanced")):
        agent.reply("lan", "long", "Mình tên là Lan Anh.")
        for index in range(30):
            result = agent.reply("lan", "long", f"Tin kỹ thuật và bối cảnh dài về một hệ thống phần mềm. " * 10 + str(index))
        last[name] = result["prompt_tokens"]

    assert advanced.compaction_count("long") > 0 and baseline.compaction_count("long") == 0
    assert advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long") / 2
    assert last["advanced"] < last["baseline"] / 5
    assert "Lan Anh" in advanced.reply("lan", "long", "Mình tên gì?")["response"]
