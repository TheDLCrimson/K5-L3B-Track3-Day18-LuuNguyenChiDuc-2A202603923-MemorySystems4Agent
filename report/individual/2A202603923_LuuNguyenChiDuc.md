# Báo cáo cá nhân - Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Lưu Nguyễn Chí Đức (LuuNguyenChiDuc)
- MSSV: 2A202603923
- Link repo: https://github.com/TheDLCrimson/K5-L3B-Track3-Day18-LuuNguyenChiDuc-2A202603923-MemorySystems4Agent
- Commit của code đã chạy: `f6f4d9b`, the commit that contains this code and the logs in `lab/results/`; a later commit only replaces this hash.
- Environment: Python 3.12.1, Windows 11, packages from `lab/config/requirements.txt` installed with `uv sync` in the shared course environment.
  The live bonus uses a separate `.venv` with `lab/config/requirements-live.txt`.

Reproduce from the repo root:

```bash
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q
python lab/tools/test_lab.py lab/tests/student -q
python lab/src/benchmark.py
python lab/src/benchmark.py --bonus
```

## Thiết kế CP1–CP3

Three memory layers, each with its own code path.

1. **Short-term (thread history).**
   `CompactMemoryManager` keeps the messages of one thread.
   `BaselineAgent` keeps the same history in `SessionState`.
2. **Compact summary.**
   When the thread context (summary plus messages, measured with the shared estimator) passes `threshold_tokens` and more than `keep_messages` messages exist, everything older than the last `keep_messages` is folded into the summary.
   `compactions` increases only in that case, so a long single message or a short thread never counts.
3. **Persistent profile.**
   `UserProfileStore` writes one `User.md` per user and survives a new agent instance.

Decisions I can explain:

- **Estimator** (`estimate_tokens`): `ceil(len(text.strip()) / 4)`, and 0 for blank text.
  Both agents, the benchmark and the tests use this one function, so the counts are comparable.
- **User path** (`UserProfileStore.path_for`): `<root>/<slug>-<sha256(user_id)[:10]>/User.md`.
  The slug removes `/`, `\`, `:` and `..`, and the hash keeps `a/b` and `a_b` apart.
  The resolved path is also checked to be inside the root, otherwise `ValueError`.
  Writes are byte-exact UTF-8 (no CRLF translation on Windows) and atomic (`os.replace`), so `file_size` equals the UTF-8 length.
- **Profile format.**
  One `- Label: value` line per field, using the labels of `PROFILE_FIELDS`.
  Unknown lines are preserved.
  Single-valued fields are replaced (correction); `interests` (6 items) and `response_style` (4 items) accumulate, de-duplicate by substring and evict the oldest.
- **Extraction** (`extract_facts`, `extract_profile_updates`): rule-based and clause-level.
  Questions and requests to recall are skipped before any rule runs.
  A clause is dropped when it has a negation right before the cue (`không còn ở Đà Nẵng`), a noise marker (`họp`, `công tác`, `đùa`, `chỉ là nơi`, `từng`, `lúc đầu`), or a subject that is another person.
  `nếu ...` sentences are hypothetical and give no location or profession.
  A location needs a residence cue (`ở`, `sống ở`, `chuyển sang`, `nơi ở hiện tại là`, `từ X sang Y`).
  It is a known city from `vi_text` or, after `ở` and `sống`, a capitalised phrase, so `Đồng Nai` works although it is not in the list.
  A profession needs a job-title word (`engineer`, `kỹ sư`, `giáo viên`, ...) right after `làm`, `là`, `nghề ... là` or `chuyển sang`.
  Each fact carries a confidence (0.95 for explicit updates, 0.9 plain, 0.5 hedged), which is what bonus B1 thresholds.
- **Summary** (`summarize_messages`): the facts found in the compacted user messages (merged with the facts of the previous summary) plus the 6 latest distinct 70-character topic snippets.
  The previous summary is passed in as a `summary` role message, so repeated compaction inherits it.
  The size is bounded, which is why the summary is shorter than the history it replaces in a long thread.
- **Advanced turn order** (`_reply_offline`): extract facts, update `User.md`, append the user message, measure prompt context (`User.md` + summary + recent messages, current message once), answer, append the assistant message, add counters.
  The answer is composed from `User.md` only (`answer_from_profile`), never from the question text, so a question that mentions an old value cannot echo it.
- **Baseline** answers from facts it extracted from its own session, so it remembers inside a thread and forgets in a new one, and never writes a file.
- **Isolation.**
  Sessions, compaction state and counters are keyed by `(user_id, thread_id)`, so two users that reuse a thread name do not share history.
  `token_usage(thread_id)` sums the sessions of that thread name.

## Hai bảng benchmark CP4

From `lab/results/benchmark.txt` (the second run printed identical output, `diff` empty):

```text
## Standard benchmark: 10 conversations, 101 turns, 14 recall questions

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2664 |                     10935 |                      0 |               0.46 |                       0 |             0 |
| Advanced |                2939 |                     23437 |                      1 |               4.96 |                     502 |             0 |

## Long-context stress benchmark: 1 conversations, 16 turns, 3 recall questions

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2799 |                     22126 |                      0 |               0.5  |                       0 |             0 |
| Advanced |                2905 |                      9182 |                      1 |               4.67 |                     540 |            13 |
```

Protocol (`run_agent_benchmark`, `run_suite`):

- Each suite gets a new `TemporaryDirectory`, and each agent a sub-folder of it, so a run never sees a profile from an earlier run.
- Conversations run in file order.
  A conversation's turns go to a training thread `<id>-train`.
  Right after it, every recall question gets its own new thread `<id>-recall-<n>`.
  The profile of a user is kept across the conversations of the suite.
- `expected_contains` is read only by `recall_points` and `heuristic_quality`; the agent receives the question string only.
- Every counter sums the training threads and the recall threads.
- **Agent tokens only:** estimator on each user message plus each assistant reply.
- **Prompt tokens processed:** the context actually used on each turn (Baseline: all messages of the session including the current one; Advanced: `User.md` + summary + recent messages, current message once).
- **Cross-session recall:** NFC and `casefold()` on both sides; all expected strings found = 1, some = 0.5, none = 0, empty expected = 0; averaged over the questions.
- **Response quality (0–5):** `4 × (expected strings found / expected)` `+ 0.5` if the answer has at least 3 words and does not admit not knowing (`chưa có thông tin`, `không biết`, `không nhớ`, `chưa rõ`) `+ 0.5` if it is at most 60 estimated tokens, capped at 5.
  This is a string heuristic, not a semantic judgement.
- **Memory growth:** bytes of all `User.md` files of the suite users after the run minus before; Baseline is 0 by construction.
- **Compactions:** `compaction_count` summed over all training and recall threads.
- A spy agent in the autograder checks the order of calls, the fresh thread per question and the sums.

## Phân tích và test CP5

**Recall across instances.**
Advanced reads `User.md`, so a new instance in a new thread still answers (recall 1.000 on both suites).
Baseline answers from the thread only, so a fresh recall thread gives 0.000.

**Why Advanced costs more on short conversations.**
On the standard suite each conversation has only 10 short turns, so the Baseline history stays at about 20 short messages.
Advanced adds the whole profile (about 500 bytes at the end) to every one of 115 turns, so its prompt total is 23437 against 10935 (about 2.1 times) while it never reaches the compact threshold (0 compactions).
Memory is a fixed per-turn cost that only pays off when the history is longer than the profile.

**Why Advanced is cheaper on the stress suite.**
The 16 stress turns are 500 to 700 characters each.
Baseline reprocesses all earlier turns on every turn and totals 22126.
Advanced compacted 13 times and totals 9182 (about 58% less), while recall stays 1.000.
The student test `test_compact_reduces_prompt_load_on_long_thread` also checks this on a 31-turn thread: total prompt below half of Baseline, and the last turn at least 5 times smaller.

**Conversation tokens versus prompt tokens.**
Agent tokens are nearly equal (2939 against 2664, 2905 against 2799) because both agents say and hear about the same text.
Prompt tokens differ a lot because they count how often the same history is processed again.

**Memory growth.**
The profile grows by 502 bytes over the standard suite and 540 bytes over the stress suite.
The growth is bounded by the field caps (6 interests, 4 style variants), but a style preference said in many ways leaves overlapping variants in the profile (see limits).

**Limits I know about.**

- Recall is string matching, so an answer can contain the right string with a wrong meaning.
  I avoided the usual way to game it: the offline answer lists only the current value of each asked field and never echoes the question.
  The tests check that the old value is absent after a correction.
- The offline answers are templates built from `User.md`, so the benchmark measures memory behaviour, not language quality or API cost.
  Token counts are an estimate, not a bill.
- Extraction is rule-based Vietnamese.
  A hidden phrasing that none of the cue patterns cover is missed (for example a profession without a title word from my list).
  I tested 18 phrasings that are not in the datasets (`lab/tests/student/test_extra.py`), but this is still a heuristic.
- The summary keeps stable facts and 70-character topic snippets, so details of old messages are lost on purpose.
  Facts also sit in the profile, so they are counted twice in the Advanced prompt after a compaction.
- Style preferences accumulate as variants (`ngắn gọn, rõ ý và có ví dụ thực tế; thành bullet ngắn ...`).
  This keeps a preference alive when a new sentence only adds a fragment, but it can keep a variant the user would now call outdated.

**Bug found by reading the real profile after each conversation, and the check after the fix.**
The first version passed all 27 autograder tests, but dumping `User.md` after every conversation showed wrong content that the tests do not look at:

- `Phần này giống case nghề nghiệp của mình từ backend sang MLOps` set the location to `MLOps` (the cue `từ ... sang` accepted any capitalised word).
  Fix: that cue accepts known cities only, and the capitalised-phrase fallback is limited to the `ở`/`sống` cues.
- `giải thích kỹ thuật` was read as `thích kỹ thuật` and put `kỹ thuật` in the interests.
  Fix: a lookbehind that rejects `thích` when it follows the word `giải`.
- `Mình không thích câu trả lời quá lan man, hãy trả lời ngắn gọn` stored the rejected style `quá lan man` as a preference.
  Fix: negation is tested right before the cue word, not in the 3 words before the value.
- `Sang thread mới rồi, nhắc lại giúp mình tên, ...` was not recognised as a question (the recall verb was not at the sentence start), so the stress recall question 1 got the generic acknowledgement and scored 0.
  Fix: request verbs also count after a comma or colon.

After the fixes, the recall of all 17 questions (14 + 3) is 1.0, and the autograder, student tests and both benchmark runs were repeated.

**The four required tests** (`lab/tests/student/test_agents.py`, all with assertions on content):

1. `test_user_markdown_read_write_edit`: missing file reads as empty; write and byte-exact read; edit replaces one occurrence only; edit returns False and leaves the file unchanged when the text is absent; two users do not touch each other's file; a new store instance reads the same data; `a/b` and `a_b` map to different files; hostile ids (`../../escape`, `..\escape`, `C:/escape`) never write outside the profile root.
2. `test_compact_trigger`: 10 distinct long messages force repeated compaction; the last 2 messages are kept exactly; the earlier fact (`Ngọc An`) is still in the summary after the topic list has rotated; the summary is smaller than the history it replaced; a short thread is never compacted.
3. `test_cross_session_recall`: Advanced recalls name, city and job in a new instance and thread; Baseline recalls only in the same thread and writes no file; a correction replaces the city and the old city and a meeting city are absent from the answer; another user sees nothing; two users that reuse the thread name `same` do not share history.
4. `test_compact_reduces_prompt_load_on_long_thread`: on a short thread Advanced costs more than Baseline; on a 31-turn thread it costs less than half in total and at least 5 times less on the last turn; compaction happens only for Advanced; the name is still answered after compaction.

I also checked that these tests catch wrong behaviour by breaking the code in a scratch copy of the repository (not the submitted files).
Seven mutants were applied one at a time: summary without facts, compaction never triggered, prompt without the profile, edit replacing every occurrence, Baseline sharing memory across threads, a correction not replacing the old value, and users sharing a thread.
The first run missed two of them (summary without facts, shared thread), so I tightened tests 2 and 3; the second run caught all seven.

Logs: `lab/results/pytest-core.txt` (27 passed), `lab/results/pytest-student.txt` (25 passed), `lab/results/benchmark.txt`, and `python lab/tools/test_lab.py -q` gives 72 passed; `python lab/tools/check_frozen.py` prints `FROZEN OK: 39/39`.

## Bonus và tự đánh giá

The mandatory part and the bonus are scored separately.
Bonus logs: `lab/results/bonus-confidence-decay.txt` (B1, B2, offline, deterministic) and `lab/results/benchmark-live.txt` (B3).
The bonus cases are synthetic cases I wrote in `benchmark.py` (`CONFIDENCE_CASES`, `DECAY_CASES`); they are not the course datasets, and their `forbidden` list is read only by the scorer.

### B1 – confidence threshold

Every `Fact` has a confidence: 0.95 for an explicit update (`giờ`, `chuyển sang`, `hiện`), 0.9 for a plain statement, 0.5 when a hedge word comes before the cue (`hình như`, `có lẽ`, `sắp`, `sẽ`, `định`, `muốn`, `cân nhắc`, ...).
`AdvancedAgent` stores only facts with `confidence >= config.confidence_threshold` (default 0.7, from `PROFILE_CONFIDENCE_THRESHOLD`).

| Setting | Recall | Answers with a wrong fact | Profile bytes |
|---|---|---|---|
| `confidence_threshold=0.0` (before) | 0.5 | 1 | 133 |
| `confidence_threshold=0.7` (after) | 1 | 0 | 127 |

Case: two hedged sentences (`Hình như mình sắp chuyển sang Hà Nội.`, `Có lẽ mình sẽ làm product manager nếu có cơ hội.`) after the user said `Huế` and `data engineer`.
With threshold 0 the hedge overwrites the city, so the answer is wrong.
With 0.7 the hedges are not stored.
A confirmed move (`Mình đã chuyển sang sống ở Hà Nội.`, confidence 0.95) is still stored at both settings, so the threshold does not block real updates.
Risk: a true fact said with a hedge (`chắc mình ở Huế`) is ignored, and a wrong fact said confidently is still stored.
Test: `test_confidence_threshold_blocks_hedged_facts`.

### B2 – memory decay

`ProfileDecay` uses a logical clock (number of user turns of that user) stored in `User.meta.json` next to `User.md`, so the result is deterministic.
Strength of a field is `(1 + log2(mentions)) * 0.5 ** (age / half_life)`; a field below 0.25 is removed from `User.md`.
A repeated mention raises the count and resets the age, and being asked about a field resets its age too.
It is off by default (`decay_half_life=None`), so the mandatory benchmark does not use it and writes no meta file.
`User.meta.json` is not counted in memory growth; it holds only counters.

| Setting | Recall | Profile bytes |
|---|---|---|
| decay off | 1 | 117 |
| `decay_half_life=4` turns | 0.25 | 31 |
| `decay_half_life=40` turns | 1 | 117 |

Case: name, food and drink are said once, the city is repeated, then 12 filler turns.
With half-life 4 the three once-said facts are dropped (profile 117 → 31 bytes) and only the repeated city is recalled.
That is the risk: the name, food and drink were still true, so decay cut recall from 1 to 0.25 to save about 86 bytes and a few prompt tokens per turn.
A long half-life keeps everything in this short test, so the value must be tuned to how long real conversations last.
Tests: `test_decay_depends_on_age_and_frequency` (a fact mentioned 4 times survives 12 idle turns while the one-mention fact is dropped exactly once) and `test_decay_is_off_by_default_and_reads_reinforce` (the same user keeps the name when asked about it every 3 turns and loses it otherwise).

### B3 – live mode

Code: `_maybe_build_langchain_agent` and `_reply_live` in both agents, with `build_chat_model(config.model)` so the provider comes from `.env` (`LLM_PROVIDER`, `LLM_MODEL`, the provider key).
Baseline is `create_agent` with an `InMemorySaver` and no tools.
Advanced adds three tools (`read_user_profile`, `write_user_profile`, `edit_user_profile`) that act on the same `UserProfileStore`, a `dynamic_prompt` that injects `User.md` on every call, and `SummarizationMiddleware` with the lab's threshold and keep values.
Live compactions are counted from the summary messages that the middleware inserts.
Run: `python lab/src/benchmark.py --live` (`.venv` with `requirements-live.txt`, model `anthropic/claude-haiku-5.5` through OpenRouter).
The log has no key; `.env` is ignored by git.

| Suite | Agent | Agent tokens | Prompt tokens | Recall | Quality | Memory growth | Compactions |
|---|---|---|---|---|---|---|---|
| Standard, live | Baseline | 12548 | 147085 | 0.107 | 0.94 | 0 | 0 |
| Standard, live | Advanced | 11220 | 421896 | 0.893 | 4.63 | 1577 | 87 |
| Stress, live | Baseline | 5065 | 115376 | 0 | 0.50 | 0 | 0 |
| Stress, live | Advanced | 5847 | 120428 | 1 | 4.83 | 731 | 15 |

Offline against live:

- The ranking is the same: the memory agent recalls across threads (0.893 and 1 live; 1 and 1 offline) and Baseline does not.
- Live recall of Advanced on the standard suite is 0.893, below the offline 1.000; I did not inspect which of the 14 answers lost a string.
  The Baseline value 0.107 is not zero because the string match counts a short expected string such as `AI` inside an ordinary word of an answer that does not know the fact.
  This is a false positive of string matching.
- Live prompt tokens are the provider-reported input tokens, including the system prompt, the tool schemas and the tool-call messages, so they are not comparable with the offline estimate.
  Each Advanced call carries about 2000 extra tokens of instructions and tool definitions, and some turns need two model calls (save the fact, then answer).
  This is why live Advanced is not cheaper on the stress suite (120428 against 115376) although it compacted 15 times, while offline it is 58% cheaper.
  The summarizer calls are not included in these counts either.
- The live profile is larger (1577 bytes against 502 offline) because the model writes free-form lines.
- Cost: one full live run (both suites, both agents) moved the OpenRouter key usage counter from 3.7207 to 4.2011, about 0.48 USD.
- Risks: the result is not reproducible (the model is not deterministic and the summaries vary); the model decides what to store, so noise or a joke can be saved, and a user message can try to rewrite the profile (prompt injection); real personal data would leave the machine, so I used only the course datasets; a key in `.env` must never be committed, and the offline core needs none.

### Tự chấm (proposal, from the evidence above)

| Mã | Điểm tự chấm | Evidence and doubt |
|---|---:|---|
| C1 | 5 | `test_estimator_contract`; one function everywhere |
| C2 | 10 | CRUD, isolation and containment tests, plus my own hostile-id test |
| C3 | 15 | trigger, exact recent messages, summary that inherits facts, per-thread counter, prompt load cut |
| C4 | 10 | same thread yes, new thread no, no file, counters |
| C5 | 14 | recall after restart; extraction is rule-based, so unseen phrasings can fail |
| C6 | 8 | correction, noise and isolation pass on the dataset and on 18 extra phrasings; still heuristic |
| C7 | 9 | formula and scoring defined, same estimator; quality is a string heuristic |
| C8 | 10 | fresh thread per question, all threads counted, clean state, two identical runs |
| C9 | 5 | four tests with content assertions, checked by mutation |
| C10 | 9 | report, two tables, logs; the commit hash and the AI section need the final commit |
| | **95/100** | |
| B1 + B2 + B3 | **9/10** | B1 3, B2 3, B3 3 (one live run, not reproducible, answers not inspected) |

Missing or weak: no semantic evaluation of answers, no multi-language extraction, no per-question analysis of the live misses.

## AI, tài liệu tham khảo và khó khăn

| Kind of use | Tool | What it did | How it was checked |
|---|---|---|---|
| Drafting | Claude Code (Sonnet 5.5) | Drafted `memory_store.py`, both agents, `benchmark.py`, the student tests and this report from the lab documents | Ran the 27 autograder tests, the 25 student tests and both benchmarks; read the profile after every conversation |
| Critique | Claude Code | Compared the stored profiles with the datasets, found the four extraction bugs listed above, and proposed the fixes | Re-ran the dump (all 17 recall questions score 1.0) and the full test suite |
| Checking | Claude Code | Mutated a scratch copy of the code with seven bugs to test the quality of the student tests | Two mutants were first missed, the tests were tightened, then all seven failed the tests |
| Research | Claude Code | Read the installed LangChain 1.5 API (`create_agent`, `ToolRuntime`, `SummarizationMiddleware`) for the live mode | A smoke call with a real model, then the full live run |

Sources: the lab documents (`README.md`, `docs/contracts.md`, `docs/student_guide.md`, `docs/RUBRIC.md`), the datasets in `lab/raw-data/`, and the LangChain 1.5 source in the live `.venv`.
No dataset answer was read by an agent: `expected_contains` is used only by the scoring functions.

Hard parts and decisions I can explain:

- **Rules instead of a model for the mandatory part.**
  Extraction is rule-based, so the benchmark is deterministic and needs no API key.
  The price is a heuristic with known gaps, which the limits section lists.
- **Profile and summary kept apart.**
  `User.md` is the long-term source of truth and the only thing a new thread reads.
  The summary only carries one thread forward, so recall never depends on an old thread being alive.
- **Answers built from the profile only.**
  The offline reply lists the current value of each asked field and never repeats the question text.
  A question that mentions an old city therefore cannot raise the recall score by echoing it.
- **Reading the stored profile, not only the test result.**
  A green test run still hid four wrong facts in `User.md`.
  I found them by dumping the profile after each conversation, and I checked the fixes the same way.
