import json

from glm_extract.utils import should_skip_existing_output


def test_resume_skips_valid_output(tmp_path):
    path = tmp_path / "page.json"
    path.write_text(json.dumps({"extraction_status": "ok"}), encoding="utf-8")
    assert should_skip_existing_output(path, retry_errors=False) is True


def test_resume_retries_error(tmp_path):
    path = tmp_path / "page.json"
    path.write_text(json.dumps({"extraction_status": "timeout"}), encoding="utf-8")
    assert should_skip_existing_output(path, retry_errors=True) is False


def test_resume_reprocesses_corrupt_json(tmp_path):
    path = tmp_path / "page.json"
    path.write_text("{bad json", encoding="utf-8")
    assert should_skip_existing_output(path, retry_errors=False) is False
