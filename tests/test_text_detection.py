from glm_extract.text_detection import detect_script, is_valid_native_text


def test_detect_script_arabic():
    assert detect_script("سلام") == "arabic"


def test_detect_script_latin():
    assert detect_script("hello world") == "latin"


def test_detect_script_mixed():
    assert detect_script("hello سلام") == "mixed"


def test_is_valid_native_text():
    assert is_valid_native_text("a" * 200, min_chars=200, min_script_ratio=0.6)
    assert not is_valid_native_text("a" * 50, min_chars=200, min_script_ratio=0.6)
