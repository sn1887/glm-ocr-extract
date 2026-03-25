from glm_extract.sampling import compute_sample_indices


def test_compute_sample_indices_single_page():
    indices = compute_sample_indices(
        total_pages=100,
        pages_per_doc=1,
        skip_first_n_pages=5,
        doc_id="doc",
    )
    assert indices == [52]


def test_compute_sample_indices_skip_exceeds_pages():
    indices = compute_sample_indices(
        total_pages=4,
        pages_per_doc=3,
        skip_first_n_pages=5,
        doc_id="doc",
    )
    assert indices == [0]
