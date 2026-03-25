from glm_extract.run_ocr import resolve_column_order


def test_column_order_precedence():
    assert resolve_column_order("rtl", "ltr") == "rtl"
    assert resolve_column_order(None, "ltr") == "ltr"
    assert resolve_column_order(None, None) == "auto"
