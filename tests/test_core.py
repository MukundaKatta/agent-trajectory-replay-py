from agent_trajectory_replay import summarize_trajectory, diff_trajectories, replay_trajectory


def test_summarize_counts_steps_and_tool_calls():
    events = [
        {"type": "tool_call", "tool": "search"},
        {"type": "tool_call", "tool": "fetch"},
        {"type": "error", "message": "boom"},
        {"type": "final", "content": "answer"},
    ]
    s = summarize_trajectory(events)
    assert s.steps == 4
    assert s.tool_calls == 2
    assert s.errors == 1
    assert s.final_output == "answer"


def test_summarize_no_final():
    s = summarize_trajectory([{"type": "tool_call", "tool": "x"}])
    assert s.final_output is None


def test_diff_identical_trajectories_empty():
    a = [{"type": "tool_call", "tool": "x"}, {"type": "final", "content": "ok"}]
    assert diff_trajectories(a, a) == []


def test_diff_volatile_keys_ignored():
    a = [{"type": "tool_call", "tool": "x", "timestamp": 1}]
    b = [{"type": "tool_call", "tool": "x", "timestamp": 999, "durationMs": 50}]
    assert diff_trajectories(a, b) == []


def test_diff_returns_indices():
    a = [{"type": "tool_call", "tool": "x"}]
    b = [{"type": "tool_call", "tool": "y"}]
    diffs = diff_trajectories(a, b)
    assert len(diffs) == 1
    assert diffs[0].index == 0


def test_diff_length_mismatch():
    a = [{"type": "tool_call", "tool": "x"}]
    b = [{"type": "tool_call", "tool": "x"}, {"type": "final", "content": "ok"}]
    diffs = diff_trajectories(a, b)
    assert len(diffs) == 1
    assert diffs[0].index == 1
    assert diffs[0].left is None


def test_replay_calls_handlers():
    seen = []
    handlers = {
        "tool_call": lambda e, s: seen.append(("tool", e["tool"])),
        "final": lambda e, s: s.update({"answer": e["content"]}),
    }
    state = replay_trajectory(
        [{"type": "tool_call", "tool": "x"}, {"type": "final", "content": "42"}],
        handlers,
    )
    assert state == {"answer": "42"}
    assert seen == [("tool", "x")]


def test_replay_skips_unhandled_types():
    state = replay_trajectory([{"type": "tool_call", "tool": "x"}], {})
    assert state == {}
