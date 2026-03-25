from glm_extract.quality import assess_extraction_quality


def test_quality_placeholder():
    text = "```mark\n```mark"
    assert assess_extraction_quality(text, char_threshold=50) == "error_placeholder"


def test_quality_too_short():
    text = "short text"
    assert assess_extraction_quality(text, char_threshold=50) == "error_too_short"


def test_quality_ok():
    text = "a" * 100
    assert assess_extraction_quality(text, char_threshold=50) == "ok"
