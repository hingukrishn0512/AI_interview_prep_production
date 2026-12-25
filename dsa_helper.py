"""DSA problem catalog, choice normalization, and formatting helpers."""

from functools import lru_cache
import json
from pathlib import Path
import random
import re

DATA_FILE = Path(__file__).resolve().parent / "data" / "leetcode_problems.json"

DSA_TOPICS: tuple[str, ...] = (
    "Arrays",
    "Strings",
    "Hashing",
    "Two Pointers",
    "Sliding Window",
    "Stack",
    "Queue",
    "Binary Search",
    "Linked List",
    "Trees",
    "BST",
    "Heap",
    "Trie",
    "Recursion",
    "Backtracking",
    "Graphs",
    "Greedy",
    "Dynamic Programming",
    "Intervals",
    "Bit Manipulation",
    "Math",
    "Union Find",
)

DIFFICULTIES: tuple[str, ...] = ("Easy", "Medium", "Hard")

STEP_TOPIC_PROMPT = "Which topic would you like to practice?"
STEP_SOURCE_PROMPT = "LeetCode problem or a new one made by me?"
RECOMMENDED_CHIP = "Recommended for you"
SOURCE_CHIPS: tuple[str, ...] = ("LeetCode problem", "New question (AI)")
SWITCH_TO_AI_CHIP = "New question (AI)"
SWITCH_TOPIC_CHIP = "Switch topic"

# Order matters: longer / multi-word aliases are checked before single words.
_TOPIC_ALIASES: tuple[tuple[str, str], ...] = (
    ("dynamic programming", "Dynamic Programming"),
    ("binary search tree", "BST"),
    ("sliding window", "Sliding Window"),
    ("bit manipulation", "Bit Manipulation"),
    ("binary search", "Binary Search"),
    ("two pointers", "Two Pointers"),
    ("two pointer", "Two Pointers"),
    ("linked list", "Linked List"),
    ("linked lists", "Linked List"),
    ("union find", "Union Find"),
    ("union-find", "Union Find"),
    ("prefix tree", "Trie"),
    ("priority queue", "Heap"),
    ("hash table", "Hashing"),
    ("hash map", "Hashing"),
    ("backtracking", "Backtracking"),
    ("backtrack", "Backtracking"),
    ("recursion", "Recursion"),
    ("recursive", "Recursion"),
    ("intervals", "Intervals"),
    ("interval", "Intervals"),
    ("hashing", "Hashing"),
    ("strings", "Strings"),
    ("string", "Strings"),
    ("arrays", "Arrays"),
    ("array", "Arrays"),
    ("graphs", "Graphs"),
    ("graph", "Graphs"),
    ("greedy", "Greedy"),
    ("trees", "Trees"),
    ("tree", "Trees"),
    ("stack", "Stack"),
    ("stacks", "Stack"),
    ("queue", "Queue"),
    ("queues", "Queue"),
    ("heaps", "Heap"),
    ("heap", "Heap"),
    ("tries", "Trie"),
    ("trie", "Trie"),
    ("maths", "Math"),
    ("math", "Math"),
    ("bst", "BST"),
    ("dsu", "Union Find"),
    ("bits", "Bit Manipulation"),
    ("bit", "Bit Manipulation"),
    ("dp", "Dynamic Programming"),
)

_RANDOM_WORDS = (
    "any",
    "random",
    "anything",
    "whatever",
    "surprise me",
    "you pick",
    "pick one",
    "any one",
    "either",
)


@lru_cache(maxsize=1)
def load_leetcode_problems() -> list[dict]:
    """Load the vetted free LeetCode problems from data/leetcode_problems.json."""
    with DATA_FILE.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return [dict(item) for item in raw]


def is_random_choice(text: str) -> bool:
    """Return True when the user leaves the choice up to the coach ('any' / 'random')."""
    clean = re.sub(r"[^a-z\s]", " ", (text or "").lower()).strip()
    if clean in _RANDOM_WORDS:
        return True
    return any(re.search(rf"\b{re.escape(w)}\b", clean) for w in ("any", "random", "surprise me"))


def is_recommended_choice(text: str) -> bool:
    """Return True when the user selects adaptive 'Recommended for you' DSA mode."""
    clean = re.sub(r"[^a-z\s]", " ", (text or "").lower()).strip()
    return clean in ("recommended for you", "recommended", "recommend", "recommend one", "suggest one") or "recommended for you" in clean


def normalize_topic(text: str) -> str:
    """Map free text or chip text to one of the 22 canonical DSA_TOPICS, or ''."""
    low = (text or "").strip().lower()
    if not low:
        return ""
    for topic in DSA_TOPICS:
        if low == topic.lower():
            return topic
    cleaned = re.sub(r"[-_/]", " ", low)
    for alias, canonical in _TOPIC_ALIASES:
        if re.search(rf"\b{re.escape(alias)}\b", cleaned):
            return canonical
    return ""


def normalize_source(text: str) -> str:
    """Map user wording to 'leetcode', 'ai', or ''."""
    low = (text or "").strip().lower()
    if not low:
        return ""
    if any(k in low for k in ("leetcode", "leet code", "lc ")):
        return "leetcode"
    if any(
        k in low
        for k in (
            "new question",
            "ai-generated",
            "ai generated",
            "made by you",
            "made by me",
            "create one",
            "make one",
            "your own",
            "new one",
            "custom question",
            "(ai)",
        )
    ) or re.search(r"\bai\b", low):
        return "ai"
    return ""


def normalize_difficulty(text: str) -> str:
    """Map user wording to 'Easy', 'Medium', 'Hard', or ''."""
    low = (text or "").strip().lower()
    if not low:
        return ""
    if any(w in low for w in ("try easy",)) or re.search(r"\b(easy|beginner|simple|basic|easier)\b", low):
        return "Easy"
    if any(w in low for w in ("try medium",)) or re.search(r"\b(medium|intermediate|mid|moderate)\b", low):
        return "Medium"
    if any(w in low for w in ("try hard",)) or re.search(r"\b(hard|tough|challenging|advanced|harder)\b", low):
        return "Hard"
    return ""


def available_difficulties_for_topic(topic: str, asked_ids: list[int] | None = None) -> list[str]:
    """Return ordered difficulties that have at least one unused free LeetCode problem."""
    used = set(asked_ids or [])
    present = {
        p["difficulty"]
        for p in load_leetcode_problems()
        if p["topic"] == topic and int(p["number"]) not in used
    }
    return [d for d in DIFFICULTIES if d in present]


def pick_leetcode_problem(
    topic: str,
    difficulty: str,
    asked_ids: list[int] | None = None,
) -> dict | None:
    """Pick a random unused free LeetCode problem matching topic and difficulty."""
    used = set(asked_ids or [])
    matches = [
        p
        for p in load_leetcode_problems()
        if p["topic"] == topic and p["difficulty"] == difficulty and int(p["number"]) not in used
    ]
    if not matches:
        return None
    return dict(random.choice(matches))


def pick_random_topic(source: str = "", asked_ids: list[int] | None = None) -> str:
    """Pick a random topic from DSA_TOPICS, favoring topics with unused LeetCode problems."""
    if source == "leetcode":
        with_unused = [t for t in DSA_TOPICS if available_difficulties_for_topic(t, asked_ids)]
        if with_unused:
            return random.choice(with_unused)
    return random.choice(DSA_TOPICS)


def pick_adaptive_dsa(
    progress_items: list[dict] | None = None,
    asked_ids: list[int] | None = None,
) -> tuple[str, str, str]:
    """Choose the highest-value (topic, difficulty, reason) from spaced-repetition history."""
    progress = list(progress_items or [])
    due_items = [p for p in progress if p.get("is_due")]
    if due_items:
        due_items.sort(key=lambda p: (-int(p.get("weak_count") or 0), p.get("due_in_days", 0)))
        pick = due_items[0]
        topic = pick.get("topic") or "Arrays"
        diff = pick.get("last_difficulty") or "Medium"
        if int(pick.get("weak_count") or 0) > 0:
            reason = f"due for spaced review (previously flagged for practice in {topic})"
        else:
            reason = f"due for spaced repetition review in {topic}"
        return topic, diff, reason

    weak_items = [p for p in progress if int(p.get("weak_count") or 0) > 0]
    if weak_items:
        weak_items.sort(key=lambda p: -int(p.get("weak_count") or 0))
        pick = weak_items[0]
        topic = pick.get("topic") or "Arrays"
        diff = pick.get("last_difficulty") or "Medium"
        return topic, diff, f"strengthening weak area in {topic}"

    seen_topics = {p.get("topic") for p in progress if p.get("topic")}
    starter_order = ["Arrays", "Hashing", "Two Pointers", "Sliding Window", "Stack", "Binary Search", "Trees", "Graphs"]
    for t in starter_order:
        if t not in seen_topics and available_difficulties_for_topic(t, asked_ids):
            avail = available_difficulties_for_topic(t, asked_ids)
            diff = "Easy" if "Easy" in avail else ("Medium" if "Medium" in avail else avail[0])
            return t, diff, f"core interview pattern you haven't practised yet ({t})"

    t = pick_random_topic("leetcode", asked_ids)
    avail = available_difficulties_for_topic(t, asked_ids)
    diff = avail[0] if avail else "Medium"
    return t, diff, f"fresh problem in {t}"


def build_difficulty_prompt_and_chips(
    topic: str,
    source: str,
    asked_ids: list[int] | None = None,
) -> tuple[str, list[str]]:
    """Build the difficulty prompt and valid chips for the active topic/source."""
    if source == "leetcode":
        avail = available_difficulties_for_topic(topic, asked_ids)
        if not avail:
            return (
                f"You have completed every free LeetCode problem I have for {topic}. "
                "Want a new AI question on this topic, or would you like to switch topics?",
                [SWITCH_TO_AI_CHIP, SWITCH_TOPIC_CHIP],
            )
        if len(avail) == len(DIFFICULTIES):
            return (
                f"Easy, medium or hard for {topic}?",
                list(DIFFICULTIES),
            )
        levels_str = " or ".join(avail)
        return (
            f"For {topic}, I have free LeetCode problems at {levels_str}. "
            "Which level do you want, or would you like a new AI question?",
            avail + [SWITCH_TO_AI_CHIP],
        )
    return (
        f"Easy, medium or hard for {topic}?",
        list(DIFFICULTIES),
    )


def format_dsa_card_markdown(
    *,
    title: str,
    source: str,
    difficulty: str,
    topic: str,
    problem: str,
    example_input: str,
    example_output: str,
    example_reason: str,
    constraints: list[str],
    key_points: list[str],
    hint: str,
    solution_code: str,
    number: int | None = None,
    link: str = "",
) -> str:
    """Format a DSA problem in the uniform structured markdown consumed by UI & chat reload."""
    header_title = f"#{number} {title}" if number else title
    source_label = "LeetCode" if source == "leetcode" else "AI-generated"
    lines = [
        f"**Title:** {header_title}",
        f"**Source:** {source_label}",
        f"**Difficulty:** {difficulty}",
        f"**Topic:** {topic}",
    ]
    if link:
        lines.append(f"**Link:** {link}")

    clean_constraints = "\n".join(f"- {c.lstrip('- ').strip()}" for c in constraints[:4] if str(c).strip())
    if not clean_constraints and link:
        clean_constraints = "- Check the LeetCode link for full constraints."

    clean_points = "\n".join(f"- {k.lstrip('- ').strip()}" for k in key_points[:3] if str(k).strip())
    code_text = (solution_code or "").strip()
    if not code_text.startswith("```"):
        code_text = f"```python\n{code_text}\n```"

    lines.extend([
        "",
        "**Problem:**",
        problem.strip(),
        "",
        "**Example:**",
        f"Input: `{example_input.strip()}`",
        f"Output: `{example_output.strip()}`",
        f"Reason: {example_reason.strip()}",
        "",
        "**Constraints:**",
        clean_constraints,
        "",
        "**Key points:**",
        clean_points or "- Think about time and space trade-offs first.",
        "",
        "**Hint:**",
        hint.strip(),
        "",
        "**Solution:**",
        "> AI-generated, please verify.",
        code_text,
    ])
    return "\n".join(lines).strip()
