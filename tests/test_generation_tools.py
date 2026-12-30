"""Test the Docling MCP server generation tools."""

import asyncio
import base64
import re
from io import BytesIO
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ImageContent, TextContent
from PIL import Image as PILImage

from docling_core.types.doc.base import BoundingBox, CoordOrigin, ImageRefMode, Size
from docling_core.types.doc.common.reference import ImageRef, ProvenanceItem
from docling_core.types.doc.document import DoclingDocument
from docling_core.types.doc.items.text import ListItem as DoclingListItem
from docling_core.types.doc.labels import DocItemLabel

import docling_mcp.tools.generation as generation_mod
from docling_mcp.logger import setup_logger
from docling_mcp.settings.service_client import settings
from docling_mcp.shared import _LRUCaches, local_document_cache
from docling_mcp.tools.generation import (
    ExportDocumentMarkdownOutput,
    ListItem,
    NewDoclingDocumentOutput,
    SaveDocumentOutput,
    UpdateDocumentOutput,
    add_list_items_to_list_in_docling_document,
    add_paragraph_to_docling_document,
    add_table_in_html_format_to_docling_document,
    close_list_in_docling_document,
    create_new_docling_document,
    export_docling_document_to_markdown,
    get_page_thumbnail,
    open_list_in_docling_document,
    save_docling_document,
)
from docling_mcp.tools.manipulation import delete_document_items_at_anchors
from tests.conftest import MCPClient

logger = setup_logger()

DATA_DIR = Path(__file__).parent / "data"
PAGED_KEY = "paged"
# Page 2 exists but has no content.
PAGE_TEXTS = {1: "Alpha on page one", 3: "Gamma on page three"}
PAGE_TOOLS = (
    "export_docling_document_to_markdown",
    "save_docling_document",
    "get_page_thumbnail",
)


def _file_contents(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in directory.iterdir()}


@pytest.fixture
def doc_key() -> str:
    reply = create_new_docling_document(prompt="test-document")

    assert isinstance(reply, NewDoclingDocumentOutput)
    key = reply.document_key
    assert key in local_document_cache
    match = re.match(r"[a-fA-F0-9]{32}$", key)
    assert match is not None
    assert reply.prompt == "test-document"

    return key


def test_table_in_html_format_to_docling_document(doc_key: str) -> None:
    html_table: str = (
        "<table><tr><th colspan='2'>Demographics</th></tr><tr><th>Name</th><th>Age"
        "</th></tr><tr><td>John</td><td rowspan='2'>30</td></tr><tr><td>Jane</td></tr>"
        "</table>"
    )

    reply = add_table_in_html_format_to_docling_document(
        document_key=doc_key,
        html_table=html_table,
        table_captions=["Table 2: Complex demographic data with merged cells"],
    )

    assert isinstance(reply, UpdateDocumentOutput)
    assert reply.document_key == doc_key


def _add_item(doc_key: str, text: str) -> None:
    add_list_items_to_list_in_docling_document(
        document_key=doc_key, list_items=[ListItem(text, "-")]
    )


def test_open_list_nests_inside_open_list(doc_key: str) -> None:
    open_list_in_docling_document(document_key=doc_key)
    _add_item(doc_key, "outer a")
    open_list_in_docling_document(document_key=doc_key)
    _add_item(doc_key, "inner b")
    close_list_in_docling_document(document_key=doc_key)
    _add_item(doc_key, "outer c")
    close_list_in_docling_document(document_key=doc_key)

    doc = local_document_cache[doc_key]
    outer, inner = doc.groups
    assert outer.parent is not None
    assert outer.parent.cref == "#/body"
    assert inner.parent is not None
    inner_parent = inner.parent.resolve(doc)
    assert isinstance(inner_parent, DoclingListItem)
    assert inner_parent.text == "outer a"
    assert doc.export_to_markdown() == "- outer a\n    - inner b\n- outer c"
    assert (
        "<li style=\"list-style-type: '- ';\">\nouter a\n<ul>" in doc.export_to_html()
    )


def test_open_list_nests_three_levels(doc_key: str) -> None:
    open_list_in_docling_document(document_key=doc_key)
    _add_item(doc_key, "level 1")
    open_list_in_docling_document(document_key=doc_key)
    _add_item(doc_key, "level 2")
    open_list_in_docling_document(document_key=doc_key)
    _add_item(doc_key, "level 3")
    close_list_in_docling_document(document_key=doc_key)
    close_list_in_docling_document(document_key=doc_key)
    close_list_in_docling_document(document_key=doc_key)

    doc = local_document_cache[doc_key]
    _, second, third = doc.groups
    assert second.parent is not None
    assert second.parent.resolve(doc).text == "level 1"
    assert third.parent is not None
    assert third.parent.resolve(doc).text == "level 2"
    assert doc.export_to_markdown() == "- level 1\n    - level 2\n        - level 3"


def test_open_list_in_empty_list_raises(doc_key: str) -> None:
    open_list_in_docling_document(document_key=doc_key)

    with pytest.raises(ValueError, match="The open list has no items yet"):
        open_list_in_docling_document(document_key=doc_key)


def test_add_items_rejects_deleted_open_list(doc_key: str) -> None:
    open_list_in_docling_document(document_key=doc_key)
    _add_item(doc_key, "one")
    doc = local_document_cache[doc_key]

    delete_document_items_at_anchors(
        document_key=doc_key, document_anchors=[doc.groups[0].self_ref]
    )

    with pytest.raises(ValueError, match="No list is currently opened"):
        _add_item(doc_key, "lost")
    assert export_docling_document_to_markdown(document_key=doc_key).markdown == ""
    assert [text.text for text in doc.texts] == ["prompt: test-document"]


def test_delete_parent_of_open_inner_list_keeps_outer_list(doc_key: str) -> None:
    open_list_in_docling_document(document_key=doc_key)
    _add_item(doc_key, "outer a")
    open_list_in_docling_document(document_key=doc_key)
    _add_item(doc_key, "inner b")
    doc = local_document_cache[doc_key]
    outer_item = next(text for text in doc.texts if text.text == "outer a")

    delete_document_items_at_anchors(
        document_key=doc_key, document_anchors=[outer_item.self_ref]
    )
    _add_item(doc_key, "outer c")

    assert len(doc.groups) == 1
    assert doc.groups[0].self_ref == "#/groups/0"
    assert export_docling_document_to_markdown(document_key=doc_key).markdown == (
        "- outer c"
    )


def test_delete_written_paragraph_keeps_generation_working(doc_key: str) -> None:
    add_paragraph_to_docling_document(document_key=doc_key, paragraph="first")
    doc = local_document_cache[doc_key]

    delete_document_items_at_anchors(
        document_key=doc_key, document_anchors=[doc.texts[-1].self_ref]
    )
    add_paragraph_to_docling_document(document_key=doc_key, paragraph="second")

    assert doc.texts[-1].text == "second"


@pytest.fixture
def isolated_caches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _LRUCaches:
    caches = _LRUCaches(max_size=10)
    monkeypatch.setattr(generation_mod, "local_document_cache", caches.documents)
    monkeypatch.setattr(generation_mod, "get_cache_dir", lambda: tmp_path)
    return caches


@pytest.fixture
def paged_doc(isolated_caches: _LRUCaches) -> DoclingDocument:
    doc = DoclingDocument(name="paged")
    for page_no in (1, 2, 3):
        doc.add_page(page_no=page_no, size=Size(width=100, height=100))
    bbox = BoundingBox(l=0, t=0, r=10, b=10)
    for page_no, text in PAGE_TEXTS.items():
        doc.add_text(
            label=DocItemLabel.TEXT,
            text=text,
            prov=ProvenanceItem(page_no=page_no, bbox=bbox, charspan=(0, len(text))),
        )
    isolated_caches.put(PAGED_KEY, doc, [])
    return doc


@pytest.fixture(params=[(10, 3, 1), ()], ids=["unordered", "unpaged"])
def page_check_doc(
    request: pytest.FixtureRequest, isolated_caches: _LRUCaches
) -> DoclingDocument:
    doc = DoclingDocument(name="page-check")
    for page_no in request.param:
        doc.add_page(page_no=page_no, size=Size(width=100, height=100))
    doc.add_text(label=DocItemLabel.TEXT, text="The document is still readable.")
    isolated_caches.put(PAGED_KEY, doc, [])
    return doc


def test_export_markdown_defaults_to_all_pages(paged_doc: DoclingDocument) -> None:
    full = paged_doc.export_to_markdown(image_mode=settings.image_export_mode)

    reply = export_docling_document_to_markdown(document_key=PAGED_KEY)

    assert isinstance(reply, ExportDocumentMarkdownOutput)
    assert reply.markdown == full
    assert all(text in full for text in PAGE_TEXTS.values())
    explicit = export_docling_document_to_markdown(document_key=PAGED_KEY, page_no=None)
    assert explicit.markdown == full


@pytest.mark.parametrize(
    ("page_no", "expected"), [(1, PAGE_TEXTS[1]), (2, ""), (3, PAGE_TEXTS[3])]
)
def test_export_markdown_of_a_single_page(
    paged_doc: DoclingDocument, page_no: int, expected: str
) -> None:
    reply = export_docling_document_to_markdown(document_key=PAGED_KEY, page_no=page_no)

    assert reply.markdown == expected


def test_export_markdown_truncates_after_page_selection(
    paged_doc: DoclingDocument,
) -> None:
    # A positional max_size still truncates the whole document.
    assert export_docling_document_to_markdown(PAGED_KEY, 5).markdown == "Alpha"

    reply = export_docling_document_to_markdown(PAGED_KEY, max_size=5, page_no=3)

    assert reply.markdown == "Gamma"


@pytest.mark.parametrize("tool_name", PAGE_TOOLS)
def test_page_tools_reject_missing_page(
    page_check_doc: DoclingDocument, tmp_path: Path, tool_name: str
) -> None:
    before = page_check_doc.export_to_dict()
    pages = "1, 3, 10" if page_check_doc.pages else "none"
    message = f"page_no=99: not found in the document. Available pages are: {pages}"

    with pytest.raises(ToolError, match=re.escape(message) + "$"):
        getattr(generation_mod, tool_name)(document_key=PAGED_KEY, page_no=99)

    assert page_check_doc.export_to_dict() == before
    assert list(page_check_doc.pages) == ([10, 3, 1] if pages != "none" else [])
    assert list(tmp_path.iterdir()) == []


def test_export_markdown_rejects_page_of_unpaged_document(
    isolated_caches: _LRUCaches,
) -> None:
    doc = DoclingDocument.load_from_json(filename=DATA_DIR / "lorem_ipsum.docx.json")
    isolated_caches.put("docx", doc, [])

    with pytest.raises(ToolError, match="Available pages are: none"):
        export_docling_document_to_markdown(document_key="docx", page_no=1)
    assert export_docling_document_to_markdown(document_key="docx").markdown


def test_export_markdown_page_of_converted_document(
    isolated_caches: _LRUCaches,
) -> None:
    doc = DoclingDocument.load_from_json(filename=DATA_DIR / "2203.01017v2.json")
    isolated_caches.put("paper", doc, [])
    full = export_docling_document_to_markdown(document_key="paper").markdown

    page = export_docling_document_to_markdown(document_key="paper", page_no=5).markdown

    assert page
    assert len(page) < len(full)
    assert page == doc.export_to_markdown(
        image_mode=settings.image_export_mode, page_no=5
    )


def test_save_document_page_keeps_full_exports(
    paged_doc: DoclingDocument, tmp_path: Path
) -> None:
    full = save_docling_document(document_key=PAGED_KEY)
    page_1 = save_docling_document(document_key=PAGED_KEY, page_no=1)
    page_3 = save_docling_document(document_key=PAGED_KEY, page_no=3)

    assert isinstance(page_3, SaveDocumentOutput)
    assert full.md_file == str(tmp_path / f"{PAGED_KEY}.md")
    assert page_1.md_file == str(tmp_path / f"{PAGED_KEY}-p1.md")
    assert page_3.md_file == str(tmp_path / f"{PAGED_KEY}-p3.md")
    # Page saves leave the full markdown export in place.
    full_md = Path(full.md_file).read_text(encoding="utf-8")
    assert all(text in full_md for text in PAGE_TEXTS.values())
    assert Path(page_1.md_file).read_text(encoding="utf-8").strip() == PAGE_TEXTS[1]
    assert Path(page_3.md_file).read_text(encoding="utf-8").strip() == PAGE_TEXTS[3]
    # The JSON file always holds the full document.
    assert page_1.json_file == page_3.json_file == full.json_file
    saved = DoclingDocument.load_from_json(filename=Path(page_3.json_file))
    assert saved.export_to_dict() == paged_doc.export_to_dict()


@pytest.mark.anyio
@pytest.mark.parametrize("tool_name", PAGE_TOOLS)
async def test_missing_page_through_mcp(
    mcp_client: MCPClient,
    page_check_doc: DoclingDocument,
    tmp_path: Path,
    tool_name: str,
) -> None:
    res = await mcp_client.call_tool(
        tool_name, {"document_key": PAGED_KEY, "page_no": 99}
    )
    pages = "1, 3, 10" if page_check_doc.pages else "none"
    assert res.is_error
    assert isinstance(res.content[0], TextContent)
    assert (
        f"page_no=99: not found in the document. Available pages are: {pages}"
    ) in res.content[0].text
    assert await asyncio.to_thread(_file_contents, tmp_path) == {}

    res = await mcp_client.call_tool(
        "export_docling_document_to_markdown", {"document_key": PAGED_KEY}
    )
    assert not res.is_error
    assert res.structured_content is not None
    assert res.structured_content["markdown"] == "The document is still readable."


@pytest.mark.anyio
@pytest.mark.parametrize("page_no", [None, 3], ids=["default-page", "explicit-page"])
async def test_page_thumbnail_through_mcp(
    mcp_client: MCPClient,
    isolated_caches: _LRUCaches,
    tmp_path: Path,
    page_no: int | None,
) -> None:
    doc = DoclingDocument(name="page-images")
    colors = {1: (255, 0, 0), 3: (0, 0, 255)}
    for number, color in colors.items():
        doc.add_page(
            page_no=number,
            size=Size(width=80, height=40),
            image=ImageRef.from_pil(PILImage.new("RGB", (80, 40), color), dpi=72),
        )
    isolated_caches.put(PAGED_KEY, doc, [])
    arguments: dict[str, str | int] = {"document_key": PAGED_KEY, "size": 20}
    if page_no is not None:
        arguments["page_no"] = page_no
    selected_page = 1 if page_no is None else page_no

    for width, expected_size in ((20, (20, 10)), (60, (60, 30))):
        arguments["size"] = width
        res = await mcp_client.call_tool("get_page_thumbnail", arguments)

        assert not res.is_error
        assert len(res.content) == 1
        content = res.content[0]
        assert isinstance(content, ImageContent)
        assert content.mime_type == "image/png"
        image_bytes = base64.b64decode(content.data, validate=True)
        image_path = tmp_path / f"{PAGED_KEY}-{selected_page}.png"
        assert image_path.read_bytes() == image_bytes
        with PILImage.open(BytesIO(image_bytes)) as image:
            assert image.format == "PNG"
            assert image.size == expected_size
            assert image.getpixel((0, 0)) == colors[selected_page]


def test_page_thumbnail_preserves_cached_page_image_for_picture_export(
    isolated_caches: _LRUCaches,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(settings, "image_export_mode", ImageRefMode.REFERENCED)
    red = (255, 0, 0)
    doc = DoclingDocument(name="page-crop")
    doc.add_page(
        page_no=1,
        size=Size(width=80, height=40),
        image=ImageRef.from_pil(PILImage.new("RGB", (80, 40), red), dpi=72),
    )
    doc.add_picture(
        prov=ProvenanceItem(
            page_no=1,
            bbox=BoundingBox(l=40, t=20, r=80, b=40, coord_origin=CoordOrigin.TOPLEFT),
            charspan=(0, 0),
        )
    )
    isolated_caches.put(PAGED_KEY, doc, [])

    first_thumb = get_page_thumbnail(document_key=PAGED_KEY, page_no=1, size=20)
    assert first_thumb.path is not None
    with PILImage.open(first_thumb.path) as thumb_img:
        assert thumb_img.size == (20, 10)

    second_thumb = get_page_thumbnail(document_key=PAGED_KEY, page_no=1, size=60)
    assert second_thumb.path is not None
    with PILImage.open(second_thumb.path) as thumb_img:
        assert thumb_img.size == (60, 30)

    assert doc.pages[1].image is not None
    assert doc.pages[1].image.pil_image is not None
    assert doc.pages[1].image.pil_image.size == (80, 40)

    saved = save_docling_document(document_key=PAGED_KEY)
    md_text = Path(saved.md_file).read_text(encoding="utf-8")
    artifacts = list((tmp_path / f"{PAGED_KEY}_artifacts").glob("*.png"))
    assert len(artifacts) == 1
    assert artifacts[0].name in md_text
    with PILImage.open(artifacts[0]) as exported_img:
        assert exported_img.size == (40, 20)
        assert list(exported_img.get_flattened_data()) == [red] * (40 * 20)


@pytest.mark.anyio
async def test_export_page_through_mcp(
    mcp_client: MCPClient, paged_doc: DoclingDocument
) -> None:
    tool = "export_docling_document_to_markdown"

    res = await mcp_client.call_tool(tool, {"document_key": PAGED_KEY, "page_no": 3})
    assert not res.is_error
    assert res.structured_content == {
        "document_key": PAGED_KEY,
        "markdown": PAGE_TEXTS[3],
    }

    for page_args in ({}, {"page_no": None}):
        res = await mcp_client.call_tool(tool, {"document_key": PAGED_KEY, **page_args})
        assert not res.is_error
        assert res.structured_content is not None
        assert res.structured_content["markdown"] == paged_doc.export_to_markdown(
            image_mode=settings.image_export_mode
        )

    for invalid in (0, -1, "abc"):
        res = await mcp_client.call_tool(
            tool, {"document_key": PAGED_KEY, "page_no": invalid}
        )
        assert res.is_error
        assert isinstance(res.content[0], TextContent)
        assert "validation error" in res.content[0].text


@pytest.mark.anyio
async def test_save_page_through_mcp(
    mcp_client: MCPClient, paged_doc: DoclingDocument, tmp_path: Path
) -> None:
    res = await mcp_client.call_tool(
        "save_docling_document", {"document_key": PAGED_KEY, "page_no": 3}
    )

    assert not res.is_error
    assert res.structured_content == {
        "md_file": str(tmp_path / f"{PAGED_KEY}-p3.md"),
        "json_file": str(tmp_path / f"{PAGED_KEY}.json"),
    }
    assert (tmp_path / f"{PAGED_KEY}-p3.md").read_text().strip() == PAGE_TEXTS[3]

    for page_args in ({}, {"page_no": None}):
        res = await mcp_client.call_tool(
            "save_docling_document", {"document_key": PAGED_KEY, **page_args}
        )
        assert not res.is_error
        assert res.structured_content == {
            "md_file": str(tmp_path / f"{PAGED_KEY}.md"),
            "json_file": str(tmp_path / f"{PAGED_KEY}.json"),
        }
        markdown = (tmp_path / f"{PAGED_KEY}.md").read_text()
        assert all(text in markdown for text in PAGE_TEXTS.values())
        saved = DoclingDocument.load_from_json(tmp_path / f"{PAGED_KEY}.json")
        assert saved.export_to_dict() == paged_doc.export_to_dict()

    before = await asyncio.to_thread(_file_contents, tmp_path)
    for invalid in (0, -1, "abc", 99):
        res = await mcp_client.call_tool(
            "save_docling_document", {"document_key": PAGED_KEY, "page_no": invalid}
        )
        assert res.is_error
        assert isinstance(res.content[0], TextContent)
        if invalid == 99:
            assert "page_no=99" in res.content[0].text
            assert "Available pages are: 1, 2, 3" in res.content[0].text
        else:
            assert "validation error" in res.content[0].text
        assert await asyncio.to_thread(_file_contents, tmp_path) == before
