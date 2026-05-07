"""Tests for `compute_consensus` — the per-super-node value-merging
helper used by every layer's merger."""
from __future__ import annotations

from ds.agents.leeuwen.primitives import UNKNOWN
from ds.agents.leeuwen.reconcile.dag import compute_consensus
from ds.agents.leeuwen.trace import Call


def _call(call_id: str, result, fn: str = "extract") -> Call:
    return Call(
        id=call_id, fn=fn, args=(), kwargs={}, result=result,
        derived_from=[], elapsed_ms=0,
    )


def test_consensus_unanimous_value():
    members = (_call("a", "Pluto"), _call("b", "Pluto"), _call("c", "Pluto"))
    value, is_unknown, has_disagreement, groups = compute_consensus(members)
    assert value == "Pluto"
    assert not is_unknown
    assert not has_disagreement
    assert len(groups) == 1


def test_consensus_all_unknown():
    members = (_call("a", UNKNOWN), _call("b", UNKNOWN))
    value, is_unknown, has_disagreement, groups = compute_consensus(members)
    assert value is UNKNOWN
    assert is_unknown
    assert not has_disagreement


def test_consensus_modal_pick_with_disagreement():
    # 2 vs 1 — modal value wins, but `has_disagreement=True`.
    members = (
        _call("a", "Pluto"), _call("b", "Pluto"), _call("c", "Mars"),
    )
    value, is_unknown, has_disagreement, _groups = compute_consensus(members)
    assert value == "Pluto"
    assert not is_unknown
    assert has_disagreement


def test_consensus_normalizes_whitespace_and_case():
    """Two members write the same value differently; should still
    normalize to one group."""
    members = (
        _call("a", "Pluto"), _call("b", "  pluto  "), _call("c", "PLUTO"),
    )
    value, _is_unknown, has_disagreement, groups = compute_consensus(members)
    assert _normalize_to_str(value).lower() == "pluto"
    assert not has_disagreement
    assert len(groups) == 1


def test_consensus_excludes_unknown_from_disagreement():
    """One member returned UNKNOWN, two agreed on a value. Still
    unanimous on the non-UNKNOWN value; not flagged as disagreement."""
    members = (
        _call("a", "Pluto"), _call("b", "Pluto"), _call("c", UNKNOWN),
    )
    value, is_unknown, has_disagreement, _groups = compute_consensus(members)
    assert value == "Pluto"
    assert not is_unknown
    assert not has_disagreement


def test_consensus_lists_and_dicts_compared_by_canonical_json():
    members = (
        _call("a", {"name": "Pluto", "type": "dwarf"}),
        _call("b", {"type": "dwarf", "name": "Pluto"}),  # key-order differs
    )
    _value, _, has_disagreement, groups = compute_consensus(members)
    assert not has_disagreement
    assert len(groups) == 1


def test_consensus_member_groups_sorted_by_size_descending():
    members = (
        _call("a", "Pluto"), _call("b", "Pluto"), _call("c", "Pluto"),
        _call("d", "Mars"), _call("e", "Mars"),
        _call("f", "Charon"),
    )
    _value, _, _has_d, groups = compute_consensus(members)
    sizes = [len(member_ids) for _, member_ids in groups]
    assert sizes == sorted(sizes, reverse=True)


def test_consensus_empty_members_returns_unknown():
    value, is_unknown, has_disagreement, groups = compute_consensus(())
    assert value is UNKNOWN
    assert is_unknown
    assert not has_disagreement
    assert groups == ()


def _normalize_to_str(v) -> str:
    return str(v).strip()
