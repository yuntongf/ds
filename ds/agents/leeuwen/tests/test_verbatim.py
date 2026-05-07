"""Tests for the verbatim-excerpt check ported from dsql's sem_extract."""
from __future__ import annotations

from ds.agents.leeuwen.verbatim import (
    cap_excerpt,
    find_matching_source,
    is_excerpt_match,
    normalize_for_match,
    split_source_segments,
)


# ── Normalization ──


def test_normalize_lowercases_strips_punct_collapses_whitespace():
    assert normalize_for_match("Hello,  WORLD!") == "hello world"


def test_normalize_handles_smart_quotes_and_dashes():
    assert normalize_for_match("She said “hello” — then left.") == (
        "she said hello then left"
    )


def test_normalize_empty_returns_empty():
    assert normalize_for_match("   ") == ""
    assert normalize_for_match("...") == ""


# ── Literal substring path ──


def test_is_excerpt_match_literal_hit():
    src = "Pluto is a dwarf planet in the Kuiper belt."
    assert is_excerpt_match("dwarf planet", src)


def test_is_excerpt_match_tolerates_html_noise():
    # Real NBSP (U+00A0) plus collapsed whitespace — common after HTML
    # scraping. The clean excerpt should still match.
    src = "Pluto is a dwarf  planet."
    assert is_excerpt_match("Pluto is a dwarf planet.", src)


def test_is_excerpt_match_ignores_punctuation_diff():
    src = "Discovered in 1930 by Clyde Tombaugh."
    assert is_excerpt_match("Discovered in 1930, by Clyde Tombaugh", src)


# ── Multi-block fuzzy path ──


def test_is_excerpt_match_accepts_spliced_excerpt_with_ellipsis():
    src = (
        "Pluto is a dwarf planet in the Kuiper belt. It was discovered in "
        "1930 by Clyde Tombaugh, an American astronomer who worked at "
        "the Lowell Observatory."
    )
    # Model stitched two real spans together with `...` — should pass.
    spliced = "Pluto is a dwarf planet in the Kuiper belt ... discovered in 1930 by Clyde Tombaugh"
    assert is_excerpt_match(spliced, src)


def test_is_excerpt_match_rejects_fabrication():
    src = "Pluto is a dwarf planet."
    # No mention of mass anywhere in the source.
    assert not is_excerpt_match(
        "Pluto's mass is 1.303 × 10^22 kg according to NASA", src
    )


def test_is_excerpt_match_rejects_paraphrase():
    src = "Mars has the largest volcano in the solar system."
    assert not is_excerpt_match("Olympus Mons is on Mars and it's huge", src)


# ── Per-source attribution ──


def test_split_source_segments_pairs_headers_with_urls():
    text = (
        "--- SOURCE 0 (https://a) ---\nbody A\n"
        "--- SOURCE 1 (https://b) ---\nbody B"
    )
    segs = split_source_segments(text, ["https://a", "https://b"])
    assert len(segs) == 2
    assert segs[0][0] == "https://a" and "body A" in segs[0][1]
    assert segs[1][0] == "https://b" and "body B" in segs[1][1]


def test_split_source_segments_consumes_search_query_annotation_in_header():
    """The `[search: q]` annotation in the header line stays OUT of
    the segment body — search queries are non-quotable metadata."""
    text = (
        "--- SOURCE 0 (https://a) [search: pluto] ---\nbody A\n"
        "--- SOURCE 1 (https://b) [search: charon] ---\nbody B"
    )
    segs = split_source_segments(text, ["https://a", "https://b"])
    assert len(segs) == 2
    assert segs[0][1].strip() == "body A"
    assert segs[1][1].strip() == "body B"
    # The model can't pass verbatim by quoting the search query.
    assert not is_excerpt_match("pluto", segs[0][1])  # not in body A


def test_split_source_segments_falls_back_when_counts_disagree():
    text = "no source headers here"
    segs = split_source_segments(text, ["https://a", "https://b"])
    # Both URLs paired with the full text — fuzzy matching still works.
    assert len(segs) == 2
    assert all(seg == text for _, seg in segs)


def test_find_matching_source_returns_correct_url():
    text = (
        "--- SOURCE 0 (https://wiki/pluto) ---\nPluto is a dwarf planet.\n"
        "--- SOURCE 1 (https://wiki/charon) ---\nCharon is its largest moon."
    )
    segs = split_source_segments(text, ["https://wiki/pluto", "https://wiki/charon"])
    assert find_matching_source("dwarf planet", segs) == "https://wiki/pluto"
    assert find_matching_source("largest moon", segs) == "https://wiki/charon"
    assert find_matching_source("not anywhere", segs) is None


def test_cap_excerpt_clips_at_lenient_cap():
    long = "x" * 5_000
    assert len(cap_excerpt(long)) == 2_000
    short = "y" * 100
    assert cap_excerpt(short) == short
