from __future__ import annotations

from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from memory_store import ProfileDecay, UserProfileStore, extract_facts, extract_profile_updates
from test_agents import make_config


@pytest.mark.parametrize(
    "message,field,value",
    [
        ("Tôi tên là Minh Khoa, đang sống ở Cần Thơ.", "name", "Minh Khoa"),
        ("Mình sống ở Đồng Nai và làm data scientist.", "location", "Đồng Nai"),
        ("Mình sống ở Đồng Nai và làm data scientist.", "profession", "data scientist"),
        ("Giờ mình chuyển về Quy Nhơn rồi.", "location", "Quy Nhơn"),
        ("Mình là giáo viên toán.", "profession", "giáo viên toán"),
        ("Mình nuôi một bé mèo tên Mun.", "pet", "mèo tên Mun"),
        ("Món ăn yêu thích là bún bò.", "favorite_food", "bún bò"),
    ],
)
def test_extraction_outside_dataset(message: str, field: str, value: str) -> None:
    assert extract_profile_updates(message)[field] == value


@pytest.mark.parametrize(
    "message",
    [
        "Mình đang ở Huế phải không?",
        "Mình có sống ở Hà Nội không?",
        "Hà Nội chỉ là nơi mình đi họp.",
        "Tuần sau mình đi công tác ở Đà Nẵng.",
        "Đồng nghiệp mình ở Hà Nội.",
        "Bạn ở Huế à.",
        "Nếu mình ở Hà Nội thì sao.",
        "Product manager chỉ là câu đùa.",
        "Phần này giống case nghề nghiệp của mình từ backend sang MLOps.",
        "Mình không còn ở Đà Nẵng nữa.",
        "Mình không còn làm backend engineer nữa.",
    ],
)
def test_extraction_rejects_noise(message: str) -> None:
    assert extract_profile_updates(message, min_confidence=0.0) == {}


def test_confidence_threshold_blocks_hedged_facts(tmp_path: Path) -> None:
    hedged = "Hình như mình sắp chuyển sang Hà Nội."
    assert extract_profile_updates(hedged) == {}
    assert extract_profile_updates(hedged, min_confidence=0.0)["location"] == "Hà Nội"
    assert extract_facts("Giờ mình chuyển sang sống ở Hà Nội.")[0].confidence >= 0.9

    sizes = {}
    for threshold in (0.0, 0.7):
        config = make_config(tmp_path / str(threshold))
        config.confidence_threshold = threshold
        agent = AdvancedAgent(config, force_offline=True)
        agent.reply("u", "t", "Mình sống ở Huế.")
        agent.reply("u", "t", hedged)
        sizes[threshold] = agent.profile_store.read_text("u")
    assert "Hà Nội" in sizes[0.0] and "Huế" not in sizes[0.0]
    assert "Huế" in sizes[0.7] and "Hà Nội" not in sizes[0.7]


def test_decay_depends_on_age_and_frequency(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    decay = ProfileDecay(store, half_life=4, min_strength=0.25)

    decay.begin_turn("u")
    facts = extract_facts("Mình tên là Hà My. Mình sống ở Huế.")
    store.upsert_facts("u", facts)
    decay.record("u", facts)
    for _ in range(3):
        decay.begin_turn("u")
        decay.record("u", [f for f in facts if f.field == "location"])

    entry_name = decay._load("u")["facts"]["name"]
    entry_location = decay._load("u")["facts"]["location"]
    assert entry_name["count"] == 1 and entry_location["count"] == 4
    assert decay.strength(entry_location, 4) > decay.strength(entry_name, 4)

    dropped: list[str] = []
    for _ in range(12):
        dropped += decay.begin_turn("u")
    assert dropped == ["name"]
    assert store.facts("u") == {"location": "Huế"}


def test_decay_is_off_by_default_and_reads_reinforce(tmp_path: Path) -> None:
    plain = AdvancedAgent(make_config(tmp_path / "plain"), force_offline=True)
    assert plain.decay is None
    plain.reply("u", "t", "Mình tên là Hà My.")
    assert not list((tmp_path / "plain").rglob("User.meta.json"))

    forgetful = AdvancedAgent(make_config(tmp_path / "f"), force_offline=True, decay_half_life=4)
    reminded = AdvancedAgent(make_config(tmp_path / "r"), force_offline=True, decay_half_life=4)
    for agent in (forgetful, reminded):
        agent.reply("u", "t", "Mình tên là Hà My.")
    for index in range(14):
        forgetful.reply("u", "t", "Hôm nay mình viết test.")
        reminded.reply("u", "t", "Hôm nay mình viết test.")
        if index % 3 == 0:
            reminded.reply("u", "ask", "Mình tên gì?")
    assert "Hà My" not in forgetful.reply("u", "fresh", "Mình tên gì?")["response"]
    assert "Hà My" in reminded.reply("u", "fresh", "Mình tên gì?")["response"]
