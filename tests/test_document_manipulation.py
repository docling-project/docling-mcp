import json
from pathlib import Path

import pytest

from docling_core.types.doc.document import DoclingDocument

from docling_mcp.shared import _LRUCaches
from docling_mcp.tools.manipulation import (
    TextSearchOutput,
    search_for_text_in_document_anchors,
)


def test_search_for_text_in_document_anchors(monkeypatch: pytest.MonkeyPatch) -> None:
    source_path = Path("./tests/data/gt_search_results.json")

    if not source_path.exists():
        pytest.skip(
            "Golden file missing — run once to generate it, then commit the result."
        )

    with open(source_path) as f:
        golden_results = json.load(f)

    import docling_mcp.tools.manipulation as manipulation_mod

    isolated_caches = _LRUCaches(max_size=10)
    monkeypatch.setattr(
        manipulation_mod, "local_document_cache", isolated_caches.documents
    )

    # Load two documents into the isolated cache to search across
    file_path = Path("./tests/data/amt_handbook_sample.json")
    doc = DoclingDocument.load_from_json(filename=file_path)
    doc_1_key = "test_doc_1"
    isolated_caches.put(doc_1_key, doc, [])

    file_path = Path("./tests/data/lorem_ipsum.docx.json")
    doc = DoclingDocument.load_from_json(filename=file_path)
    doc_2_key = "test_doc_2"
    isolated_caches.put(doc_2_key, doc, [])

    # Test exact match searches
    doc_1_result = search_for_text_in_document_anchors(
        document_key=doc_1_key, text="load-carrying nut"
    )
    doc_2_result = search_for_text_in_document_anchors(
        document_key=doc_2_key, text="pellentesque vulputate"
    )
    assert isinstance(doc_1_result, TextSearchOutput)
    assert isinstance(doc_2_result, TextSearchOutput)
    assert doc_1_result.result == golden_results["exact_match"][0]
    assert doc_2_result.result == golden_results["exact_match"][1]

    # Test keyword match searches
    doc_1_result = search_for_text_in_document_anchors(
        document_key=doc_1_key, text="locking section spring mechanism"
    )
    doc_2_result = search_for_text_in_document_anchors(
        document_key=doc_2_key, text="porttitor varius"
    )
    assert isinstance(doc_1_result, TextSearchOutput)
    assert isinstance(doc_2_result, TextSearchOutput)
    assert doc_1_result.result == golden_results["keywords_match"][0]
    assert doc_2_result.result == golden_results["keywords_match"][1]

    # Test no match searches
    doc_1_result = search_for_text_in_document_anchors(
        document_key=doc_1_key, text="Banana Peel"
    )
    doc_2_result = search_for_text_in_document_anchors(
        document_key=doc_2_key, text="Banana Peel"
    )
    assert isinstance(doc_1_result, TextSearchOutput)
    assert isinstance(doc_2_result, TextSearchOutput)
    assert doc_1_result.result == golden_results["no_match"][0]
    assert doc_2_result.result == golden_results["no_match"][1]

    # Test doc key not found
    with pytest.raises(ValueError):
        search_for_text_in_document_anchors(
            document_key="banana_peel", text="load-carrying nut"
        )


def test_search_for_text_in_table_cells(monkeypatch: pytest.MonkeyPatch) -> None:
    import docling_mcp.tools.manipulation as manipulation_mod

    isolated_caches = _LRUCaches(max_size=10)
    monkeypatch.setattr(
        manipulation_mod, "local_document_cache", isolated_caches.documents
    )
    doc = DoclingDocument.load_from_json(Path("./tests/data/2203.01017v2.json"))
    isolated_caches.put("paper", doc, [])

    # This value is only in a cell of table 3 of the paper
    result = search_for_text_in_document_anchors(document_key="paper", text="87.7")
    assert result.result == (
        "Found exact text matches in the following anchors:\n[anchor:#/tables/4]"
    )

    # The words are in different cells, so only the keywords match
    result = search_for_text_in_document_anchors(
        document_key="paper", text="Traprange Tabula"
    )
    assert result.result.startswith("No exact text matches were found.")
    assert "[anchor:#/tables/5] keyword matches (2 total)" in result.result
