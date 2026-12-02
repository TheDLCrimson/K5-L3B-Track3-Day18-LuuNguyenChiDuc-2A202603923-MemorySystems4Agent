from __future__ import annotations

import hashlib
import json
import math
import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}
LABEL_TO_FIELD = {label: key for key, label in PROFILE_FIELDS.items()}

# Fields that accumulate items instead of being replaced, with the number of items kept.
MULTI_FIELDS = {"interests": 6, "response_style": 4}
DEFAULT_CONFIDENCE = 0.7
ITEM_SEPARATOR = "; "


def estimate_tokens(text: str) -> int:
    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


@dataclass(frozen=True)
class Fact:
    field: str
    value: str
    confidence: float
    replace: bool = False


# --------------------------------------------------------------------------- profile text

_LINE = re.compile(r"^- ([^:\n]+):[ \t]*(.*)$")


def _line_field(line: str) -> tuple[str, str] | None:
    match = _LINE.match(line.strip())
    if not match:
        return None
    key = LABEL_TO_FIELD.get(match.group(1).strip())
    return (key, match.group(2).strip()) if key else None


def parse_profile(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in (text or "").splitlines():
        parsed = _line_field(line)
        if parsed:
            result[parsed[0]] = parsed[1]
    return result


def _add_item(items: list[str], new: str) -> None:
    key = new.casefold()
    for old in items:
        if key in old.casefold():
            items.remove(old)
            items.append(old)
            return
    items[:] = [old for old in items if old.casefold() not in key]
    items.append(new)


def _combine(fact: Fact, current: str) -> str:
    cap = MULTI_FIELDS.get(fact.field)
    if cap is None:
        return fact.value
    items = [] if fact.replace else [x.strip() for x in current.split(";") if x.strip()]
    for item in fact.value.split(";"):
        if item.strip():
            _add_item(items, item.strip())
    return ITEM_SEPARATOR.join(items[-cap:])


def merge_profile_text(text: str, facts: list[Fact]) -> str:
    lines = (text or "").splitlines()
    for fact in facts:
        label = PROFILE_FIELDS.get(fact.field)
        if not label:
            continue
        index = next((i for i, line in enumerate(lines) if (_line_field(line) or ("",))[0] == fact.field), None)
        current = _line_field(lines[index])[1] if index is not None else ""
        line = f"- {label}: {_combine(fact, current)}"
        if index is None:
            lines.append(line)
        else:
            lines[index] = line
    return "\n".join(lines) + "\n" if lines else ""


@dataclass
class UserProfileStore:
    """One `User.md` per user under `<root_dir>/<slug>-<hash>/`; the hash keeps distinct ids apart."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        slug = re.sub(r"[^\w-]+", "_", unicodedata.normalize("NFC", user_id.strip())).strip("_")[:40] or "user"
        digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:10]
        path = Path(self.root_dir) / f"{slug}-{digest}" / "User.md"
        if not path.resolve().is_relative_to(Path(self.root_dir).resolve()):
            raise ValueError(f"unsafe user_id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        return path.read_bytes().decode("utf-8") if path.is_file() else ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name("User.md.tmp")
        temp.write_bytes(content.encode("utf-8"))
        os.replace(temp, path)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        text = self.read_text(user_id)
        if not search_text or search_text not in text:
            return False
        self.write_text(user_id, text.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.is_file() else 0

    def facts(self, user_id: str) -> dict[str, str]:
        return parse_profile(self.read_text(user_id))

    def upsert_facts(self, user_id: str, facts: list[Fact]) -> bool:
        if not facts:
            return False
        before = self.read_text(user_id)
        after = merge_profile_text(before, facts)
        if after == before:
            return False
        self.write_text(user_id, after)
        return True

    def remove_field(self, user_id: str, field_name: str) -> bool:
        lines = self.read_text(user_id).splitlines()
        kept = [line for line in lines if (_line_field(line) or ("",))[0] != field_name]
        if len(kept) == len(lines):
            return False
        self.write_text(user_id, "\n".join(kept) + "\n" if kept else "")
        return True


# --------------------------------------------------------------------------- fact extraction

_I = re.IGNORECASE
_QUESTION = re.compile(
    r"\?|\b(?:là gì|là ai|ở đâu|thế nào|ra sao|bao nhiêu|phải không|đúng không|hay không|được không|nhớ không|biết không|có biết)\b"
    r"|(?:^|[,:]\s*)(?:(?:hãy|bạn|thử|giúp mình)\s+)*(?:nhắc|nhớ lại|kể lại|tóm tắt|mô tả|liệt kê|cho (?:mình|tôi) biết|nói cho)\b",
    _I,
)
_HYPOTHETICAL = re.compile(r"^(?:nếu|giả sử|giả dụ|ví dụ|hay là)\b", _I)
_LEAD = re.compile(r"^(?:đặc biệt\s+)?(?:bạn\s+)?(?:nhớ|ghi nhớ|lưu lại|lưu)(?:\s+(?:giúp|cho)\s+mình)?(?:\s+(?:là|rằng))?\s+", _I)
_CLAUSE_SPLIT = re.compile(r"[,;:]|\b(?:chứ|nhưng|mà|dù)\b", _I)
_NOISE = re.compile(
    r"\b(?:đùa|họp|công tác|du lịch|đi chơi|chuyến đi|bay (?:ra|sang|vào)|ghé|thăm|nghỉ mát|từng|nhắc|lúc đầu|trước đó|trước đây|hồi trước|hồi xưa|thông tin cũ)\b"
    r"|chỉ là (?:nơi|câu|ví dụ|chuyện|tạm)|ví dụ cũ",
    _I,
)
_JOKE = re.compile(r"\bđùa\b|chỉ là câu", _I)
_HEDGE = re.compile(
    r"\b(?:chắc|hình như|có lẽ|có thể|khoảng|tầm|nghĩ là|đoán|sắp|sẽ|định|dự định|cân nhắc|đang tính|muốn|ước|hy vọng|mong|thử)\b", _I
)
_UPDATE = re.compile(r"\b(?:giờ|bây giờ|hiện|hiện tại|chuyển|đính chính|cập nhật|mới)\b", _I)
_NEG_TAIL = re.compile(r"\b(?:không|chưa|chẳng|đừng)\b(?:\s+\S+){0,3}\s*$", _I)
_POSSESSIVE = re.compile(
    r"\b(?:đồng nghiệp|bạn bè|bạn|anh|chị|em|bố|ba|mẹ|vợ|chồng|sếp|con|cháu)\s+(?:của\s+)?(?:mình|tôi|tớ|tui)\b", _I
)
_SUBJECT = re.compile(r"\b(?:(?P<first>mình|tôi|tớ|tui|tao)|(?P<other>bạn|anh|chị|cậu|đồng nghiệp|họ|bố|mẹ|vợ|chồng|sếp|ông|bà|người_khác))\b", _I)

_LOCATION_CUE = re.compile(
    r"\b(?:nơi\s+(?:ở|sống)(?:\s+hiện\s+tại)?(?:\s+của\s+mình)?(?:\s+(?:vẫn|giờ))?\s+là"
    r"|từ\s+[^,;:]{1,25}?\s+(?:sang|qua|về)"
    r"|chuyển\s+(?:sang|về|đến|tới|vào|ra|qua)(?:\s+(?:sống|ở|làm việc))?(?:\s+(?:ở|tại))?"
    r"|dọn\s+(?:sang|về|đến|tới)"
    r"|(?:sống|cư trú|định cư|làm việc)(?:\s+(?:ở|tại))?"
    r"|ở|tại)\b",
    _I,
)
_NAME_CUE = re.compile(
    r"\b(?:(?P<self>(?:mình|tôi|tớ|tui)\s+tên)(?!\s+(?:là\s+)?(?:gì|chi)\b)(?:\s+là)?|(?P<bare>tên(?:\s+của)?(?:\s+(?:mình|tôi|tớ|tui))?\s+là))\s+", _I
)
_NAME_STOP = {
    "và", "hiện", "đang", "ở", "làm", "nhưng", "còn", "nhé", "nha", "thôi", "chứ", "vì", "nên", "là", "cho", "từ",
    "năm", "tuổi", "sống", "học", "thích", "gì", "ai", "sao", "đây", "nhá", "ạ",
}

_EN_TITLES = (
    "engineer|developer|programmer|designer|manager|scientist|analyst|architect|researcher|consultant|teacher|lecturer|professor"
    "|student|doctor|nurse|lawyer|accountant|writer|editor|tester|founder|ceo|cto|cfo|intern|administrator|specialist|director"
)
_VN_TITLES = (
    "kỹ sư|lập trình viên|giáo viên|giảng viên|sinh viên|bác sĩ|y tá|luật sư|kế toán|nhân viên|chuyên viên|giám đốc|quản lý"
    "|học sinh|dược sĩ|họa sĩ|nhạc sĩ|nhà (?:báo|văn|thiết kế|phát triển|nghiên cứu|khoa học)"
)
_PROFESSION = re.compile(
    r"(?:\blàm|\blà|\bnghề(?:\s+nghiệp)?(?:\s+hiện\s+tại)?(?:\s+của\s+mình)?(?:\s+thì)?(?:\s+(?:vẫn|giờ|mới))?(?:\s+là)?"
    r"|\bchuyển\s+(?:sang|qua)|\bvai\s+trò(?:\s+là)?)"
    rf"\s+(?:(?:một|1)\s+)?(?P<title>(?:[A-Za-z0-9+#./-]+\s+){{0,3}}?(?:{_EN_TITLES})\b"
    rf"|(?:{_VN_TITLES})(?:\s+(?!(?:cho|tại|ở|và|nhưng|nữa|nhé|rồi|chứ|của|với)\b)\w+){{0,2}})",
    _I,
)

_VALUE_CUT = re.compile(r"\s+(?:nhưng|vì|nên|nhé|nha|thôi|chứ|mà|khi|lúc|để|dù|rồi)\b", _I)
_DRINK = re.compile(
    r"(?:\b(?:đồ|thức|nước)\s+uống\s+(?:yêu\s+thích|ưa\s+thích|ruột|hay\s+uống)(?:\s+của\s+mình)?\s+(?:là|:)|\bthích\s+uống)\s+(?P<v>[^.!?;,\n]+)", _I
)
_FOOD = re.compile(
    r"(?:\b(?:món\s+ăn|món|đồ\s+ăn)\s+(?:yêu\s+thích|ưa\s+thích|ruột)(?:\s+của\s+mình)?\s+(?:là|:)|\bthích\s+ăn)\s+(?P<v>[^.!?;,\n]+)", _I
)
_PET = re.compile(
    r"(?:\bnuôi\s+(?:(?:một|1|hai|2)\s+)?(?:(?:bé|con|chú|em)\s+)?|\bcó\s+(?:một|1)\s+(?:bé|chú)\s+)(?P<v>[^.!?;,\n]+)", _I
)
_STYLE = [
    re.compile(
        r"\b(?:muốn|thích|cần|ưu tiên|mong)\s+(?:(?:bạn|các bạn)\s+)?(?:(?:câu|cách|kiểu|style|phong cách)\s+)?"
        r"(?:trả lời|giải thích|trình bày|phản hồi)\s+(?P<v>.+)$", _I),
    re.compile(r"\b(?:hãy|nên|cứ|luôn|vui lòng|giữ)\s+(?:luôn\s+)?(?:câu\s+)?(?:trả lời|giải thích|trình bày)\s+(?P<v>.+)$", _I),
    re.compile(r"\b(?:style|phong cách|kiểu)\s+(?:trả lời|giải thích|trình bày)(?:\s+của mình)?(?:\s+là)?\s*:?\s*(?P<v>.+)$", _I),
    re.compile(r"\b(?:cách|kiểu)\s+(?:giải thích|trả lời|trình bày)\s+(?P<v>.+)$", _I),
]
_STYLE_LEAD = re.compile(r"^(?:(?:cũng|vẫn|luôn|là|giữ nguyên|như|còn|thêm|rất|khá)\b[:\s,]*)+", _I)
_STYLE_CUT = re.compile(r"\s+(?:như mình|khi|vì|nên|nhé|nha|giúp mình|thôi)\b", _I)
_PRONOUN_START = re.compile(r"^(?:mình|bạn|tôi|tớ|tui|như thế nào|thế nào|ra sao|và|hoặc|hay|với)\b", _I)
_NEG_WORD = re.compile(r"\b(?:không|chẳng|đừng)\s*$", _I)
_INTEREST = re.compile(
    r"(?<!không )(?<!chẳng )(?<!ghét )(?<!giải )\b(?:thích|quan tâm(?:\s+nhiều)?(?:\s+(?:đến|tới))?|đam mê|hứng thú(?:\s+với)?|yêu thích)\s+(?P<v>[^.!?;\n]+)", _I
)
_INTEREST_CUT = re.compile(r"\s+(?:vì|nên|để|khi|nhưng|chứ|mà|hơn|do|nếu|bởi)\b", _I)
_NOT_INTEREST_START = {
    "là", "của", "như", "không", "cả", "bạn", "mình", "tôi", "cách", "kiểu", "câu", "việc", "rằng", "uống", "ăn", "khi", "nếu",
    "các", "những", "một", "được", "nói", "style",
}
_DRINKISH = re.compile(r"\b(?:cà phê|cafe|coffee|trà|tea|bia|rượu|nước|sinh tố|sữa|cacao)\b", _I)


def _tail(text: str, limit: int = 100) -> str:
    text = text.strip(" .,:;!-")
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(" ,:;")


def _clean_value(raw: str, max_words: int = 6) -> str:
    value = _VALUE_CUT.split(raw, maxsplit=1)[0].strip(" .,:;!")
    words = value.split()[:max_words]
    value = " ".join(words)
    return "" if value.casefold() in {"gì", "ai", "đâu", "sao"} else value


def _subject_is_other(prefix: str) -> bool:
    prefix = _POSSESSIVE.sub("người_khác", prefix)
    last = None
    for match in _SUBJECT.finditer(prefix):
        last = match
    return bool(last and last.group("other"))


def _confidence(prefix: str, base: float = 0.9) -> float:
    if _HEDGE.search(prefix):
        return 0.5
    return 0.95 if _UPDATE.search(prefix) else base


def _place_after(rest: str, generic: bool) -> str:
    rest = rest.lstrip()
    for name, start in find_known_locations(rest[:60]):
        if start == 0:
            return name
    if not generic:
        return ""
    tokens: list[str] = []
    for token in rest.split():
        word = token.strip(".,;:!?")
        if not word or not word[0].isupper() or len(tokens) == 4:
            break
        tokens.append(word)
        if token[-1] in ".,;:!?":
            break
    return " ".join(tokens) if tokens and len(" ".join(tokens)) >= 2 else ""


def _clause_facts(clause: str, hypothetical: bool) -> list[Fact]:
    facts: list[Fact] = []
    for match in _NAME_CUE.finditer(clause):
        if match.group("bare") and _subject_is_other(clause[: match.start()]):
            continue
        tokens: list[str] = []
        for token in clause[match.end():].split():
            word = token.strip(".,;:!?\"'")
            if not word or not word[0].isalpha() or word.casefold() in _NAME_STOP or len(tokens) == 4:
                break
            tokens.append(word)
            if token[-1] in ".,;:!?":
                break
        if tokens:
            facts.append(Fact("name", " ".join(tokens), 0.95))
        break
    if hypothetical or _NOISE.search(clause):
        return facts
    for match in _LOCATION_CUE.finditer(clause):
        prefix = clause[: match.end()]
        cue = match.group(0).casefold()
        generic = (cue.endswith("ở") or "sống" in cue or "nơi" in cue) and not cue.startswith("từ") and "làm việc" not in cue
        place = _place_after(clause[match.end():], generic)
        if not place or _NEG_TAIL.search(prefix) or _subject_is_other(clause[: match.start()]):
            continue
        facts.append(Fact("location", place, _confidence(prefix)))
        break
    match = _PROFESSION.search(clause)
    if match and not _NEG_TAIL.search(clause[: match.start("title")]) and not _subject_is_other(clause[: match.start()]):
        title = " ".join(match.group("title").split())
        facts.append(Fact("profession", title, _confidence(clause[: match.end()])))
    return facts


def _single_value(pattern: re.Pattern[str], sentence: str) -> str:
    match = pattern.search(sentence)
    return _clean_value(match.group("v")) if match else ""


def _style_fact(sentence: str) -> Fact | None:
    for pattern in _STYLE:
        match = pattern.search(sentence)
        if not match or _NEG_WORD.search(sentence[: match.start()]):
            continue
        value = _STYLE_LEAD.sub("", match.group("v").strip())
        value = _tail(_STYLE_CUT.split(value, maxsplit=1)[0]).replace(";", ",")
        if len(value) < 4 or _PRONOUN_START.match(value) or not any(c.isalpha() for c in value):
            continue
        replace = bool(re.search(r"\b(?:giờ|bây giờ|không còn|đổi sang|thay vì|từ nay|đính chính)\b", sentence[: match.start()], _I))
        return Fact("response_style", value, 0.85, replace)
    return None


def _interest_fact(sentence: str) -> Fact | None:
    match = _INTEREST.search(sentence)
    if not match:
        return None
    raw = _INTEREST_CUT.split(match.group("v"), maxsplit=1)[0]
    items: list[str] = []
    for part in re.split(r",|\s+và\s+|\s+&\s+|\s+/\s+", raw):
        item = re.sub(r"^(?:và|nhiều|cả)\s+", "", part.strip(" .,:;!"), flags=_I)
        words = item.split()
        if not words or len(words) > 4 or words[0].casefold() in _NOT_INTEREST_START:
            continue
        if words[-1].casefold() in {"này", "đó", "nọ", "kia", "ấy"} or _DRINKISH.search(item):
            continue
        items.append(item)
    return Fact("interests", ITEM_SEPARATOR.join(items), 0.8) if items else None


def _sentence_facts(sentence: str) -> list[Fact]:
    sentence = _LEAD.sub("", sentence)
    hypothetical = bool(_HYPOTHETICAL.match(sentence))
    facts: list[Fact] = []
    for clause in _CLAUSE_SPLIT.split(sentence):
        clause = clause.strip()
        if clause:
            facts.extend(_clause_facts(clause, hypothetical))
    style = _style_fact(sentence)
    if style:
        facts.append(style)
    if hypothetical or _JOKE.search(sentence):
        return facts
    for key, pattern in (("favorite_drink", _DRINK), ("favorite_food", _FOOD), ("pet", _PET)):
        value = _single_value(pattern, sentence)
        if value:
            facts.append(Fact(key, value, _confidence(sentence[: pattern.search(sentence).start()], 0.9)))
    interest = _interest_fact(sentence)
    if interest:
        facts.append(interest)
    return facts


def is_question(sentence: str) -> bool:
    return bool(_QUESTION.search(sentence))


def extract_facts(message: str, min_confidence: float = 0.0) -> list[Fact]:
    facts: list[Fact] = []
    for sentence in split_sentences(message):
        if not is_question(sentence):
            facts.extend(_sentence_facts(sentence))
    return [fact for fact in facts if fact.confidence >= min_confidence]


def extract_profile_updates(message: str, min_confidence: float = DEFAULT_CONFIDENCE) -> dict[str, str]:
    return parse_profile(merge_profile_text("", extract_facts(message, min_confidence)))


# --------------------------------------------------------------------------- answering

_INTENTS = (
    ("name", re.compile(r"\btên\b", _I)),
    ("location", re.compile(r"\bở\b|\bsống\b|nơi ở|nơi sống|\bquê\b|địa chỉ", _I)),
    ("profession", re.compile(r"\bnghề|làm gì|công việc|chức danh|vai trò", _I)),
    ("response_style", re.compile(r"style|phong cách|trả lời|giải thích|trình bày|\bkiểu\b", _I)),
    ("favorite_drink", re.compile(r"đồ uống|thức uống|\buống\b", _I)),
    ("favorite_food", re.compile(r"món ăn|đồ ăn|\bmón\b|\băn\b", _I)),
    ("pet", re.compile(r"\bnuôi\b|thú cưng|con gì|\bpet\b", _I)),
    ("interests", re.compile(r"quan tâm|sở thích|thích gì|đam mê|chủ đề|hứng thú", _I)),
)
_ANSWER = {
    "name": "Tên của bạn là {}.",
    "location": "Nơi ở hiện tại của bạn là {}.",
    "profession": "Nghề nghiệp hiện tại của bạn là {}.",
    "response_style": "Style trả lời bạn thích: {}.",
    "favorite_drink": "Đồ uống yêu thích của bạn là {}.",
    "favorite_food": "Món ăn yêu thích của bạn là {}.",
    "pet": "Bạn nuôi {}.",
    "interests": "Mối quan tâm của bạn: {}.",
}


def asked_fields(message: str) -> list[str] | None:
    """Fields a question asks for, in profile order; None when the message holds no question."""
    questions = [s for s in split_sentences(message) if is_question(s)]
    if not questions:
        return None
    text = " ".join(questions)
    return [key for key, pattern in _INTENTS if pattern.search(text)]


def answer_from_profile(profile: dict[str, str], message: str) -> str | None:
    fields = asked_fields(message)
    if fields is None:
        return None
    if not fields:
        fields = [key for key in PROFILE_FIELDS if key in profile]
        if not fields:
            return "Mình chưa có thông tin nào về bạn."
    parts = []
    for key in fields:
        if key in profile:
            parts.append(_ANSWER[key].format(profile[key].replace(ITEM_SEPARATOR, ", ")))
        else:
            parts.append(f"Mình chưa có thông tin về {PROFILE_FIELDS[key].lower()} của bạn.")
    return " ".join(parts)


# --------------------------------------------------------------------------- compact memory

_TOPICS_PREFIX = "Chủ đề: "
_PROFILE_HEADER = "Hồ sơ trong hội thoại:"


def _snippet(content: str, limit: int = 70) -> str:
    sentences = split_sentences(content)
    text = sentences[0] if sentences else normalize_text(content)
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _parse_summary(summary: str) -> tuple[str, list[str]]:
    profile_lines, topics = [], []
    for line in summary.splitlines():
        if line.startswith("- "):
            profile_lines.append(line)
        elif line.startswith(_TOPICS_PREFIX):
            topics = [t.strip() for t in line[len(_TOPICS_PREFIX):].split(" | ") if t.strip()]
    return ("\n".join(profile_lines) + "\n" if profile_lines else ""), topics


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Summary = stable facts (merged across calls) + the latest distinct topics; a `summary` role message carries the previous one."""
    profile_text, topics = "", []
    fallback: list[str] = []
    for message in messages:
        role, content = message.get("role", ""), message.get("content", "")
        if role == "summary":
            profile_text, topics = _parse_summary(content)
        elif role == "user":
            profile_text = merge_profile_text(profile_text, extract_facts(content))
            topics.append(_snippet(content))
        elif content.strip():
            fallback.append(_snippet(content))
    topics = topics or fallback
    unique: list[str] = []
    for topic in topics:
        unique = [t for t in unique if t.casefold() != topic.casefold()] + [topic]
    unique = unique[-max_items:]
    lines = []
    if profile_text:
        lines += [_PROFILE_HEADER, *profile_text.splitlines()]
    if unique:
        lines.append(_TOPICS_PREFIX + " | ".join(unique))
    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Keeps the last `keep_messages` verbatim; once the context passes the threshold, older messages fold into the summary."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread(self, thread_id: str) -> dict[str, object]:
        return self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})

    def _tokens(self, thread: dict[str, object]) -> int:
        return estimate_tokens(thread["summary"]) + sum(estimate_tokens(m["content"]) for m in thread["messages"])

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        thread["messages"].append({"role": role, "content": content})
        keep = max(1, self.keep_messages)
        if len(thread["messages"]) <= keep or self._tokens(thread) <= self.threshold_tokens:
            return
        old, recent = thread["messages"][:-keep], thread["messages"][-keep:]
        previous = [{"role": "summary", "content": thread["summary"]}] if thread["summary"] else []
        thread["summary"] = summarize_messages(previous + old)
        thread["messages"] = recent
        thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self._thread(thread_id)
        return {
            "messages": [dict(m) for m in thread["messages"]],
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        return int(self.state[thread_id]["compactions"]) if thread_id in self.state else 0


# --------------------------------------------------------------------------- decay (bonus B2)


@dataclass
class ProfileDecay:
    """Forgets profile fields by a logical clock (user turns): strength = (1 + log2(mentions)) * 0.5 ** (age / half_life)."""

    store: UserProfileStore
    half_life: float
    min_strength: float = 0.25

    def _path(self, user_id: str) -> Path:
        return self.store.path_for(user_id).with_name("User.meta.json")

    def _load(self, user_id: str) -> dict:
        path = self._path(user_id)
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"turn": 0, "facts": {}}

    def _save(self, user_id: str, meta: dict) -> None:
        path = self._path(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    def strength(self, entry: dict, turn: int) -> float:
        return (1 + math.log2(entry["count"])) * 0.5 ** ((turn - entry["last"]) / self.half_life)

    def begin_turn(self, user_id: str) -> list[str]:
        """Advance the clock, then drop fields whose strength fell below the floor; returns the dropped fields."""
        meta = self._load(user_id)
        meta["turn"] += 1
        profile = self.store.facts(user_id)
        for key in profile:
            meta["facts"].setdefault(key, {"last": meta["turn"], "count": 1, "value": profile[key]})
        dropped = [key for key in list(meta["facts"]) if key not in profile or self.strength(meta["facts"][key], meta["turn"]) < self.min_strength]
        for key in dropped:
            meta["facts"].pop(key)
            self.store.remove_field(user_id, key)
        self._save(user_id, meta)
        return [key for key in dropped if key in PROFILE_FIELDS]

    def record(self, user_id: str, facts: list[Fact]) -> None:
        meta = self._load(user_id)
        for fact in facts:
            entry = meta["facts"].get(fact.field)
            same = entry is not None and entry["value"].casefold() == fact.value.casefold()
            meta["facts"][fact.field] = {
                "last": meta["turn"],
                "count": entry["count"] + 1 if same else 1,
                "value": fact.value,
            }
        self._save(user_id, meta)

    def touch(self, user_id: str, fields: list[str]) -> None:
        meta = self._load(user_id)
        for key in fields:
            if key in meta["facts"]:
                meta["facts"][key]["last"] = meta["turn"]
        self._save(user_id, meta)
