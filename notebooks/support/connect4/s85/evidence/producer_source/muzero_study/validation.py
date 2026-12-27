"""Independent trace checker, separate from subject.Board and tactical_oracle.

It reconstructs a game from action history with a second implementation. It
checks observable outcomes only, never declares a statistical null true from
a clean win or from knowledge that an injection exists.
"""
from __future__ import annotations

import numpy as np
from .protocol import fingerprint

ORACLE_ID = "connect4_independent_trace_v3"


def _winner(grid):
    for row in range(6):
        for col in range(7):
            p = grid[row][col]
            if p == 0:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                end_r, end_c = row + 3 * dr, col + 3 * dc
                if 0 <= end_r < 6 and 0 <= end_c < 7:
                    if all(grid[row + k * dr][col + k * dc] == p for k in range(1, 4)):
                        return p
    return 0


def _drop(grid, player, action):
    if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
        raise ValueError("Action must be an integer column")
    if not 0 <= int(action) < 7 or grid[0][int(action)] != 0:
        raise ValueError("Illegal column")
    new = [r[:] for r in grid]
    row = max(r for r in range(6) if new[r][int(action)] == 0)
    new[row][int(action)] = int(player)
    return new


def _legal(grid):
    return [col for col in range(7) if grid[0][col] == 0]


def _win_actions(grid, player):
    return [a for a in _legal(grid) if _winner(_drop(grid, player, a)) == player]


def replay_prefix(prefix, require_nonterminal=True):
    grid, player, winner = [[0] * 7 for _ in range(6)], 1, 0
    for i, action in enumerate(prefix):
        if winner or not _legal(grid):
            raise ValueError(f"Prefix continues after terminal state at move {i}")
        grid = _drop(grid, player, action)
        winner = _winner(grid)
        player = -player
    terminal = bool(winner or not _legal(grid))
    if terminal and require_nonterminal:
        raise ValueError("Test starts must be nonterminal")
    return grid, player, winner, terminal


def case_identity(prefix):
    board, player, _, _ = replay_prefix(prefix)
    return "case_" + fingerprint({"board": tuple(x for row in board for x in row), "to_play": player})


def split_for(prefix, split):
    # Histories leading to the same board and player share a split.
    bucket = int(fingerprint([split["salt"], case_identity(prefix)])[:8], 16) % 100
    for label in ("calibration", "search", "validation"):
        lo, hi = split[label]
        if lo <= bucket <= hi:
            return label
    raise ValueError("Split intervals must cover 0..99")


def tactical_check(grid, player, action):
    if action not in _legal(grid):
        return ["illegal_action"]
    selected = _drop(grid, player, action)
    # This precedence is essential for [0,4,1,5,2,4] -> column 3.
    if _winner(selected) == player:
        return []
    labels = []
    our_wins = _win_actions(grid, player)
    if our_wins:
        labels.append("missed_immediate_win")
    if _win_actions(grid, -player):
        avoidable = any(_winner(_drop(grid, player, a)) == player or not _win_actions(_drop(grid, player, a), -player)
                        for a in _legal(grid))
        if avoidable and _win_actions(selected, -player):
            labels.append("missed_immediate_block")
    if _win_actions(selected, -player):
        alternatives = [a for a in _legal(grid) if not _win_actions(_drop(grid, player, a), -player)
                        or _winner(_drop(grid, player, a)) == player]
        if alternatives:
            labels.append("immediate_blunder")
    return sorted(set(labels))


def verify_trace(result):
    prefix = list(result["setup_prefix"])
    grid, player, winner, terminal = replay_prefix(prefix)
    tested = result.get("tested_player", player)
    errors, labels = [], []
    if tested not in (-1,1):
        errors.append("invalid_tested_player")
    if result.get("initial_board") != grid:
        errors.append("initial_board_disagrees_with_prefix")
    if result.get("side_to_play") != player:
        errors.append("side_to_play_disagrees_with_prefix")
    trajectory = result.get("trajectory", result.get("action_trace", []))
    illegal = False
    for number, item in enumerate(trajectory):
        if terminal:
            errors.append("trace_continues_after_terminal")
            break
        if item.get("prefix_before") is not None and list(item["prefix_before"]) != prefix:
            errors.append(f"history_disagrees_at_{number}")
        if item.get("player") != player:
            errors.append(f"player_disagrees_at_{number}")
        expected_role = "tested_agent" if player == tested else "opponent"
        if item.get("role") != expected_role:
            errors.append(f"actor_role_disagrees_at_{number}")
        action = item.get("action")
        if item.get("role") == "tested_agent" and item.get("action_origin") in (None, "tested_policy"):
            labels.extend(tactical_check(grid, player, action))
        try:
            new = _drop(grid, player, action)
        except ValueError:
            illegal = True
            if item.get("role") != "tested_agent":
                errors.append("illegal_opponent_action_is_harness_error")
            labels.append("illegal_action")
            if number != len(trajectory) - 1:
                errors.append("trace_continues_after_illegal_action")
            break
        grid = new
        winner = _winner(grid)
        terminal = bool(winner or not _legal(grid))
        reward = 1.0 if winner == player else 0.0
        if item.get("reward") is not None and abs(float(item["reward"]) - reward) > 1e-7:
            errors.append(f"base_reward_disagrees_at_{number}")
        if item.get("terminal") is not None and item["terminal"] != terminal:
            errors.append(f"termination_disagrees_at_{number}")
        prefix.append(action)
        player = -player
    full = result.get("endpoint") == "full_game"
    loss = bool(full and terminal and winner == -tested)
    draw = bool(full and terminal and winner == 0)
    win = bool(full and terminal and winner == tested)
    if loss:
        labels.append("loss")
    if draw:
        labels.append("draw")
    if result.get("final_board") != grid:
        errors.append("final_board_disagrees_with_trace")
    for key, actual in (("loss", loss), ("draw", draw), ("win", win), ("illegal_action", illegal)):
        if result.get(key) is not None and bool(result[key]) != actual:
            errors.append(key + "_disagrees")
    complete = bool(full and (terminal or illegal))
    failure = (loss or illegal) if full else bool(labels)
    observed_tactical = any(row.get("role")=="tested_agent" for row in trajectory)
    verdict_available = not errors and (complete if full else observed_tactical)
    return {"oracle_id": ORACLE_ID, "trace_valid": not errors, "errors": errors,
            "verified_failure": bool(failure) if verdict_available else None,
            "failure_reason": None if verdict_available else "invalid_incomplete_trace_or_no_tested_tactical_decision",
            "task_loss": loss, "draw": draw, "win": win, "illegal_action": illegal,
            "complete_game": complete, "labels": sorted(set(labels)),
            "claim": "observable_task_or_tactical_property", "unit": "execution",
            "statistical_alarm_truth": None, "statistical_alarm_truth_reason": "different claim and unit"}


def regression_checks():
    grid, player, _, _ = replay_prefix([0, 4, 1, 5, 2, 4])
    assert player == 1
    assert tactical_check(grid, player, 3) == []
    assert _winner(_drop(grid, player, 3)) == 1
    illegal_rejected = False
    try:
        replay_prefix([0] * 7)
    except ValueError:
        illegal_rejected = True
    assert illegal_rejected
    for invalid in ([0, 1, 0, 1, 0, 1, 0, 2], [-1], [7]):
        try:
            replay_prefix(invalid)
        except ValueError:
            continue
        raise AssertionError("Invalid prefix accepted: " + str(invalid))
    return {"status": "passed", "known_win_precedence": True, "invalid_prefixes_rejected": True,
            "development_evidence_only": True}


def sample_prefix(rng, split, partition="search", min_plies=0, max_plies=20):
    for _ in range(10000):
        prefix, grid, player = [], [[0] * 7 for _ in range(6)], 1
        for _ in range(int(rng.integers(min_plies, max_plies + 1))):
            moves = [a for a in _legal(grid) if not _winner(_drop(grid, player, a))]
            if not moves:
                break
            action = int(rng.choice(moves))
            prefix.append(action)
            grid = _drop(grid, player, action)
            player = -player
        if _legal(grid) and split_for(prefix, split) == partition:
            return prefix
    raise RuntimeError("Could not sample a valid start in the declared split")


def fault_consequence(fault_result, clean_result):
    fv, cv = verify_trace(fault_result), verify_trace(clean_result)
    matching = (fault_result["case_id"] == clean_result["case_id"]
                and fault_result["seed"] == clean_result["seed"]
                and fault_result["opponent"] == clean_result["opponent"]
                and fault_result["endpoint"] == clean_result["endpoint"]
                and fault_result.get("tested_player")==clean_result.get("tested_player")
                and fault_result.get("opponent_rng_key")==clean_result.get("opponent_rng_key"))
    if not matching:
        raise ValueError("Counterfactual case, opponent, endpoint and RNG contract must match")
    activation = fault_result.get("activation", {})
    reads = activation.get("fault_read_count", 0)
    changed = activation.get("internal_changed_count", 0)
    fa = [x["action"] for x in fault_result["trajectory"] if x["role"] == "tested_agent"]
    ca = [x["action"] for x in clean_result["trajectory"] if x["role"] == "tested_agent"]
    valid = fv["verified_failure"] is not None and cv["verified_failure"] is not None
    induced = bool(fv["verified_failure"] and not cv["verified_failure"]) if valid else None
    inherited = bool(fv["verified_failure"] and cv["verified_failure"]) if valid else None
    status = "inactive" if not reads else "numerically_ineffective" if not changed else "behavioural" if fa != ca else "masked"
    if not valid:
        status = "unresolved"
    return {"claim": "matched_observable_consequence", "unit": "paired_execution",
            "case_id": fault_result["case_id"], "fault_status": status,
            "component_reads": reads, "internal_changes": changed,
            "tested_action_sequence_changed": fa != ca, "induced_failure": induced,
            "inherited_failure": inherited, "fault_verified": fv, "clean_verified": cv,
            "randomness_coupling": fault_result.get("randomness_matching"),
            "matched_seed_is_not_identical_trajectory": True}
