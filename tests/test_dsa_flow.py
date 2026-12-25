"""Automated tests for the DSA coaching flow, dataset constraints, and restart persistence."""

import json
import os
from pathlib import Path
import pickle
import sys
from unittest.mock import MagicMock, patch

os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost/test")
os.environ.setdefault("CHECKPOINT_URL", "postgresql://test:test@localhost/test")
os.environ.setdefault("NEON_AUTH_URL", "https://example.neonauth.test/neondb/auth")
os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
os.environ.setdefault("TAVILY_API_KEY", "test-tavily-key")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langgraph.checkpoint.memory import InMemorySaver

import dsa_helper
import project_raw


def _mock_llm_response(payload: dict) -> MagicMock:
    msg = MagicMock()
    msg.content = json.dumps(payload)
    return msg


def _fake_safe_invoke(prompt, *args, **kwargs):
    p = prompt if isinstance(prompt, str) else str(prompt)
    if "Respond with only the category name in lowercase" in p:
        low = p.split("Candidate's newest message:")[-1].lower()
        if "what is " in low or "explain " in low:
            return MagicMock(content="general_chat")
        if "dsa" in low or "another" in low or "switch" in low or "problem" in low:
            return MagicMock(content="dsa")
        return MagicMock(content="general_chat")
    if "You are HireReady" in p and "human-like interview coach" in p:
        return MagicMock(content="Sliding window keeps a moving range over an array or string.")
    if "Problem reference:" in p:
        # LeetCode rewrite JSON
        title_line = [ln for ln in p.splitlines() if ln.startswith("Title:")][0]
        title = title_line.split(":", 1)[1].strip()
        return _mock_llm_response({
            "problem": f"Solve {title} in simple words.",
            "example_input": "nums = [1, 2, 3]",
            "example_output": "3",
            "example_reason": "Worked out example reason.",
            "constraints": ["1 <= nums.length <= 10^4", "Check the LeetCode link for full constraints."],
            "key_points": ["Check edge cases", "Keep linear time if possible"],
            "hint": "Track what you already saw.",
            "solution_code": "def solve(nums):\n    return max(nums)",
        })
    if "Check this newly created coding problem" in p:
        return _mock_llm_response({
            "example_input": "arr = [2, 4]",
            "example_output": "6",
            "example_reason": "2 + 4 equals 6 from solution_code.",
            "constraints": ["1 <= len(arr) <= 10^4"],
        })
    if "Create one brand-new DSA coding problem" in p:
        return _mock_llm_response({
            "title": "Unique Window Sum",
            "problem": "Find the sum of elements in a small array.",
            "example_input": "arr = [2, 4]",
            "example_output": "6",
            "example_reason": "2 + 4 equals 6.",
            "constraints": ["1 <= len(arr) <= 10^4"],
            "key_points": ["Single pass over arr"],
            "hint": "Accumulate into one variable.",
            "solution_code": "def solve(arr):\n    return sum(arr)",
        })
    return MagicMock(content="general_chat")


def test_dataset_coverage_and_additions():
    problems = dsa_helper.load_leetcode_problems()
    topics = {p["topic"] for p in problems}
    assert topics == set(dsa_helper.DSA_TOPICS)
    nums = {p["number"] for p in problems}
    assert {7, 204, 643}.issubset(nums)
    assert set(dsa_helper.available_difficulties_for_topic("Math")) == {"Easy", "Medium", "Hard"}
    assert "Easy" in dsa_helper.available_difficulties_for_topic("Sliding Window")
    assert set(dsa_helper.available_difficulties_for_topic("Trie")) == {"Medium", "Hard"}


def test_all_choices_at_once_and_no_repeats():
    saver = InMemorySaver()
    graph = project_raw.build_dsa_graph(saver)
    cfg = {"configurable": {"thread_id": "t-all-once"}}

    with patch.object(project_raw, "safe_llm_invoke", side_effect=_fake_safe_invoke):
        r1 = graph.invoke(
            {"user_input": "Give me a Hard LeetCode problem on Graphs", "resume_text": "Python dev"},
            config=cfg,
        )
        assert r1["classifier"] == "dsa"
        assert r1["dsa_topic"] == "Graphs"
        assert r1["dsa_source"] == "leetcode"
        assert r1["dsa_difficulty"] == "Hard"
        assert r1["chips"] == []
        assert "#127 Word Ladder" in r1["final_result"]
        assert "AI-generated, please verify." in r1["final_result"]
        assert r1["asked_dsa_ids"] == [127]

        # Ask for "another one" -> only 1 Hard Graphs problem in file -> no_match without inventing!
        r2 = graph.invoke({"user_input": "another one"}, config=cfg)
        assert "No unused free LeetCode Hard problems are left for Graphs" in r2["final_result"]
        assert any("Try Medium" in c for c in r2["chips"])
        assert "New question (AI)" in r2["chips"]


def test_step_by_step_no_repeats_another_one_and_switch_topic():
    saver = InMemorySaver()
    graph = project_raw.build_dsa_graph(saver)
    cfg = {"configurable": {"thread_id": "t-flow"}}

    with patch.object(project_raw, "safe_llm_invoke", side_effect=_fake_safe_invoke):
        # Step 1: Bare ask -> topic chips
        s1 = graph.invoke({"user_input": "Give me a DSA question", "resume_text": "SWE"}, config=cfg)
        assert s1["pending_dsa_step"] == "topic"
        assert s1["chips"][0] == "Recommended for you"
        assert len(s1["chips"]) == 23

        # Midway unrelated question -> answers it and does NOT force chips
        mid = graph.invoke({"user_input": "Wait, what is sliding window?"}, config=cfg)
        assert mid["classifier"] == "general_chat"
        assert mid["pending_dsa_step"] == ""
        assert mid["chips"] == []

        # Pick topic -> asks source
        s2 = graph.invoke({"user_input": "Arrays"}, config=cfg)
        assert s2["dsa_topic"] == "Arrays"
        assert s2["pending_dsa_step"] == "source"
        assert s2["chips"] == ["LeetCode problem", "New question (AI)"]

        # Pick source -> asks difficulty (Arrays has Easy, Medium, Hard)
        s3 = graph.invoke({"user_input": "LeetCode problem"}, config=cfg)
        assert s3["dsa_source"] == "leetcode"
        assert s3["pending_dsa_step"] == "difficulty"
        assert s3["chips"] == ["Easy", "Medium", "Hard"]

        # Pick Easy -> delivers either #1 or #121
        p1 = graph.invoke({"user_input": "Easy"}, config=cfg)
        assert len(p1["asked_dsa_ids"]) == 1
        first_id = p1["asked_dsa_ids"][0]
        assert first_id in (1, 121)

        # "another one" -> gets the OTHER Easy Arrays problem, never repeating!
        p2 = graph.invoke({"user_input": "another one"}, config=cfg)
        assert len(p2["asked_dsa_ids"]) == 2
        second_id = p2["asked_dsa_ids"][1]
        assert second_id in (1, 121) and second_id != first_id

        # "another one" again -> no more unused Easy Arrays -> no_match, no fake problem
        p3 = graph.invoke({"user_input": "another one"}, config=cfg)
        assert p3["pending_dsa_step"] == "no_match"
        assert "No unused free LeetCode Easy problems are left for Arrays" in p3["final_result"]

        # Switch topic to Trie -> skips source & asks ONLY available difficulties (Medium, Hard + AI)
        sw = graph.invoke({"user_input": "switch topic"}, config=cfg)
        assert sw["pending_dsa_step"] == "topic"
        t_pick = graph.invoke({"user_input": "Trie"}, config=cfg)
        assert t_pick["dsa_topic"] == "Trie"
        # Difficulty was Easy previously -> Easy doesn't exist in Trie -> triggers clean no_match!
        assert t_pick["pending_dsa_step"] == "no_match"
        assert "Available levels for Trie: Medium, Hard" in t_pick["final_result"]

        # Try Medium on Trie -> succeeds
        trie_med = graph.invoke({"user_input": "Try Medium"}, config=cfg)
        assert trie_med["dsa_difficulty"] == "Medium"
        assert trie_med["asked_dsa_ids"][-1] in (208, 211)

        # Switch to AI-generated question -> labels AI-generated & Solution warning
        ai_q = graph.invoke({"user_input": "New question (AI)"}, config=cfg)
        assert "**Source:** AI-generated" in ai_q["final_result"]
        assert "AI-generated, please verify." in ai_q["final_result"]
        assert "Unique Window Sum" in ai_q["asked_dsa_titles"]


def test_random_choice_and_server_restart_persistence(tmp_path):
    ckpt_file = tmp_path / "checkpoint_store.pkl"
    tid = "t-restart-persist"

    # Server Run 1: user selects topic/source/difficulty and gets a problem
    saver1 = InMemorySaver()
    graph1 = project_raw.build_dsa_graph(saver1)
    cfg = {"configurable": {"thread_id": tid}}

    with patch.object(project_raw, "safe_llm_invoke", side_effect=_fake_safe_invoke):
        res1 = graph1.invoke(
            {"user_input": "Give me a Medium LeetCode Math problem", "resume_text": "SWE"},
            config=cfg,
        )
        assert res1["dsa_topic"] == "Math"
        assert res1["asked_dsa_ids"][0] in (7, 204)
        first_num = res1["asked_dsa_ids"][0]

    # Simulate server restart by serializing checkpointer state to disk and loading into a new saver/graph
    snapshot_bytes = pickle.dumps({
        "storage": {k: {nk: dict(nv) for nk, nv in v.items()} for k, v in saver1.storage.items()},
        "blobs": dict(saver1.blobs),
        "writes": dict(saver1.writes),
    })
    ckpt_file.write_bytes(snapshot_bytes)

    saver2 = InMemorySaver()
    loaded = pickle.loads(ckpt_file.read_bytes())
    for k, v in loaded["storage"].items():
        for nk, nv in v.items():
            saver2.storage[k][nk] = nv
    for k, v in loaded["blobs"].items():
        saver2.blobs[k] = v
    for k, v in loaded["writes"].items():
        saver2.writes[k] = v
    graph2 = project_raw.build_dsa_graph(saver2)

    persisted = graph2.get_state(cfg).values
    assert persisted["dsa_topic"] == "Math"
    assert persisted["dsa_source"] == "leetcode"
    assert persisted["dsa_difficulty"] == "Medium"
    assert persisted["asked_dsa_ids"] == [first_num]

    # After restart, saying "another one" must deliver the OTHER Medium Math problem (7 or 204), never repeating!
    with patch.object(project_raw, "safe_llm_invoke", side_effect=_fake_safe_invoke):
        res2 = graph2.invoke({"user_input": "another one"}, config=cfg)
        second_num = res2["asked_dsa_ids"][1]
        assert second_num in (7, 204) and second_num != first_num


if __name__ == "__main__":
    import tempfile
    from pathlib import Path as _P
    test_dataset_coverage_and_additions()
    test_all_choices_at_once_and_no_repeats()
    test_step_by_step_no_repeats_another_one_and_switch_topic()
    with tempfile.TemporaryDirectory() as td:
        test_random_choice_and_server_restart_persistence(_P(td))
    print("ALL_DSA_FLOW_AND_RESTART_TESTS_PASSED")
