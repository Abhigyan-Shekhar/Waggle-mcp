from waggle.intelligence import extract_named_entities


def test_named_entities_preserve_word_boundaries_and_order() -> None:
    text = "We use HTTP2, FastAPI and DataFrameV2 at North Star Labs. FastAPI, API and myFastAPI are examples."

    assert extract_named_entities(text) == ["HTTP2", "FastAPI", "DataFrameV2", "North Star Labs"]
