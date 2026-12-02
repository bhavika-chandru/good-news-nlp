"""Unit tests for the clickbait / informativeness filter."""

from src.informative import content_words, informative, is_template, overlap, you_count


def test_templates_detected():
    assert is_template("You Won't Believe What Happened Next")
    assert is_template("This will leave you speechless")
    assert is_template("Click to read his words")
    assert not is_template("Matt Damon Talks Toilets at City Hall")


def test_you_count_handles_contractions():
    assert you_count("You'll see what your friends think, you know") == 3
    assert you_count("No second person here") == 0


def test_overlap_and_informative():
    story = "Matt Damon held a press conference about clean water and toilets."
    assert overlap("Matt Damon talks clean water", story, "")[0] >= 2
    assert informative("Matt Damon talks clean water", story, "")
    assert not informative("You won't believe this", story, "")
    assert "the" not in content_words("The water")
