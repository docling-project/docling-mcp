"""Tools for generating Docling documents."""

import uuid
from dataclasses import dataclass
from io import BytesIO
from typing import Annotated

from mcp.server.mcpserver import Image as MCPImage
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.document import (
    ConversionResult,
)
from docling_core.types.doc.common.content_layer import ContentLayer
from docling_core.types.doc.common.scalars import LevelNumber
from docling_core.types.doc.document import DoclingDocument
from docling_core.types.doc.items.group import GroupItem
from docling_core.types.doc.items.node import NodeItem
from docling_core.types.doc.items.table.table_data import RichTableCell
from docling_core.types.doc.labels import (
    DocItemLabel,
    GroupLabel,
)
from docling_core.types.io import DocumentStream

from docling_mcp.docling_cache import get_cache_dir
from docling_mcp.logger import setup_logger
from docling_mcp.settings.service_client import settings
from docling_mcp.shared import (
    local_document_cache,
    local_stack_cache,
    mcp,
    put_document,
)

# Create a default project logger
logger = setup_logger()


@dataclass
class NewDoclingDocumentOutput:
    """Output of the create_new_docling_document tool."""

    document_key: Annotated[
        str, Field(description="The unique key that identifies the new document.")
    ]
    prompt: Annotated[str, Field(description="The original prompt.")]


@mcp.tool(
    title="Create new Docling document",
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False),
)
def create_new_docling_document(
    prompt: Annotated[
        str, Field(description="The prompt text to include in the new document.")
    ],
) -> NewDoclingDocumentOutput:
    """Create a new, empty Docling document ready for incremental authoring.

    Use this tool when you want to build a document from scratch by subsequently
    calling add_title_to_docling_document, add_section_heading_to_docling_document,
    add_paragraph_to_docling_document, open_list_in_docling_document, and related
    tools. To convert an already-existing file (PDF, DOCX, HTML, etc.) instead,
    use convert_document_into_docling_document.

    The document is stored in the local cache under a unique key and the prompt
    text is recorded as a furniture item for reference.
    """
    doc = DoclingDocument(name="Generated Document")

    item = doc.add_text(
        label=DocItemLabel.TEXT,
        text=f"prompt: {prompt}",
        content_layer=ContentLayer.FURNITURE,
    )

    document_key = str(uuid.uuid4()).replace("-", "")

    put_document(document_key, doc, [item])

    return NewDoclingDocumentOutput(document_key, prompt)


def _check_page_no(doc: DoclingDocument, page_no: int | None) -> None:
    """Validate that page_no, when set, refers to an existing page in doc.

    Args:
        doc: The document whose pages are checked.
        page_no: The requested page number, or None to skip validation.

    Raises:
        ToolError: If page_no is set but the document has no such page.
    """
    if page_no is not None and page_no not in doc.pages:
        available = ", ".join(str(k) for k in sorted(doc.pages)) or "none"
        raise ToolError(
            f"page_no={page_no}: not found in the document. Available pages are: {available}"
        )


@dataclass
class ExportDocumentMarkdownOutput:
    """Output of the export_docling_document_to_markdown tool."""

    document_key: Annotated[
        str,
        Field(description="The unique identifier of the document in the local cache."),
    ]
    markdown: Annotated[
        str,
        Field(
            description=(
                "Markdown content for the document, "
                "or for a single page when page_no is provided."
            )
        ),
    ]


@mcp.tool(
    title="Export Docling document to markdown format",
    annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False),
)
def export_docling_document_to_markdown(
    document_key: Annotated[
        str,
        Field(description="The unique identifier of the document in the local cache."),
    ],
    max_size: Annotated[
        int | None, Field(description="The maximum number of characters to return.")
    ] = None,
    page_no: Annotated[
        int | None,
        Field(
            ge=1,
            description="Page number to export (1-based). When omitted, all pages are exported.",
        ),
    ] = None,
) -> ExportDocumentMarkdownOutput:
    """Export a document from the local document cache to markdown format.

    This tool converts a Docling document that exists in the local cache into
    a markdown formatted string, which can be used for display or further processing.
    Set page_no to export a single page instead of the whole document.
    """
    if document_key not in local_document_cache:
        doc_keys = ", ".join(local_document_cache.keys())
        raise ValueError(
            f"document-key: {document_key} is not found. Existing document-keys are: {doc_keys}"
        )

    doc = local_document_cache[document_key]
    _check_page_no(doc, page_no)

    markdown = doc.export_to_markdown(
        image_mode=settings.image_export_mode, page_no=page_no
    )
    if max_size is not None:
        markdown = markdown[:max_size]

    return ExportDocumentMarkdownOutput(document_key, markdown)


@dataclass
class SaveDocumentOutput:
    """Output of the save_docling_document tool."""

    md_file: Annotated[
        str,
        Field(
            description="The path in the cache directory to the file in markdown format."
        ),
    ]
    json_file: Annotated[
        str,
        Field(
            description="The path in the cache directory to the file in JSON format."
        ),
    ]


@mcp.tool(
    title="Save Docling document",
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False),
)
def save_docling_document(
    document_key: Annotated[
        str,
        Field(description="The unique identifier of the document in the local cache."),
    ],
    page_no: Annotated[
        int | None,
        Field(
            ge=1,
            description=(
                "Page number to export to the markdown file (1-based). When omitted, "
                "all pages are exported. The JSON file always contains the full document."
            ),
        ),
    ] = None,
) -> SaveDocumentOutput:
    """Save a document from the local document cache to disk in both markdown and JSON formats.

    This tool takes a document that exists in the local cache and saves it to the specified
    cache directory with filenames based on the document key. Both markdown and JSON versions
    of the document are saved. When page_no is set, only that page is saved in markdown,
    to a page-specific file, while the JSON file still contains the full document.
    """
    if document_key not in local_document_cache:
        doc_keys = ", ".join(local_document_cache.keys())
        raise ValueError(
            f"document-key: {document_key} is not found. Existing document-keys are: {doc_keys}"
        )

    doc = local_document_cache[document_key]
    _check_page_no(doc, page_no)

    cache_dir = get_cache_dir()
    md_stem = document_key if page_no is None else f"{document_key}-p{page_no}"
    md_file = str(cache_dir / f"{md_stem}.md")
    json_file = str(cache_dir / f"{document_key}.json")

    doc.save_as_markdown(
        filename=md_file,
        text_width=72,
        image_mode=settings.image_export_mode,
        page_no=page_no,
    )
    doc.save_as_json(filename=json_file)

    return SaveDocumentOutput(md_file, json_file)


@mcp.tool(
    title="Get page thumbnail of Docling document",
    annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False),
)
def get_page_thumbnail(
    document_key: Annotated[
        str,
        Field(description="The unique identifier of the document in the local cache."),
    ],
    page_no: Annotated[
        int, Field(description="The number of the page starting at 1")
    ] = 1,
    size: Annotated[
        int, Field(description="The width of the thumbnail in pixels")
    ] = 300,
) -> MCPImage:
    """Generate a thumbnail image for the requested page of a document in the local cache."""
    if document_key not in local_document_cache:
        doc_keys = ", ".join(local_document_cache.keys())
        raise ValueError(
            f"document-key: {document_key} is not found. Existing document-keys are: {doc_keys}"
        )

    doc = local_document_cache[document_key]
    _check_page_no(doc, page_no)

    im_ref = doc.pages[page_no].image
    if im_ref is None:
        raise ValueError(
            "The DoclingDocument does not have page images. Please configure your server for generating page images using DOCLING_MCP_KEEP_IMAGES=true."
        )
    im = im_ref.pil_image
    if im is None:
        raise RuntimeError("Server error. The image cannot be loaded in PIL.")
    im = im.copy()
    width = size
    scale = float(width) / im.size[0]
    im.thumbnail((width, int(im.size[1] * scale)))

    cache_dir = get_cache_dir()
    im_file = cache_dir / f"{document_key}-{page_no}.png"
    im.save(im_file, format="PNG")

    return MCPImage(path=im_file, format="png")


@dataclass
class UpdateDocumentOutput:
    """Output of the Docling document content generation tools."""

    document_key: Annotated[
        str,
        Field(description="The unique identifier of the document in the local cache."),
    ]


@mcp.tool(
    title="Add or update title to Docling document",
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False),
)
def add_title_to_docling_document(
    document_key: Annotated[
        str,
        Field(description="The unique identifier of the document in the local cache."),
    ],
    title: Annotated[
        str, Field(description="The title text to add or update to the document.")
    ],
) -> UpdateDocumentOutput:
    """Add or update the title of a document in the local document cache.

    This tool modifies an existing document that has already been processed
    and stored in the local cache. It requires that the document already exists
    in the cache before a title can be added.
    """
    if document_key not in local_document_cache:
        doc_keys = ", ".join(local_document_cache.keys())
        raise ValueError(
            f"document-key: {document_key} is not found. Existing document-keys are: {doc_keys}"
        )

    if len(local_stack_cache[document_key]) == 0:
        raise ValueError(
            f"Stack size is zero for document with document-key: {document_key}. Abort document generation"
        )

    parent = local_stack_cache[document_key][-1]

    if isinstance(parent, GroupItem):
        if parent.label == GroupLabel.LIST or parent.label == GroupLabel.ORDERED_LIST:
            raise ValueError(
                "A list is currently opened. Please close the list before adding a title!"
            )

    item = local_document_cache[document_key].add_title(text=title)
    local_stack_cache[document_key][-1] = item

    return UpdateDocumentOutput(document_key)


@mcp.tool(
    title="Add section heading to Docling document",
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False),
)
def add_section_heading_to_docling_document(
    document_key: Annotated[
        str,
        Field(description="The unique identifier of the document in the local cache."),
    ],
    section_heading: Annotated[
        str, Field(description="The text to use for the section heading.")
    ],
    section_level: Annotated[
        LevelNumber,
        Field(
            description="The level of the heading, starting from 1, where 1 is the highest level."
        ),
    ],
) -> UpdateDocumentOutput:
    """Add a section heading to an existing document in the local document cache.

    This tool inserts a section heading with the specified heading text and level
    into a document that has already been processed and stored in the local cache.
    Section levels typically represent heading hierarchy (e.g., 1 for H1, 2 for H2).
    """
    if document_key not in local_document_cache:
        doc_keys = ", ".join(local_document_cache.keys())
        raise ValueError(
            f"document-key: {document_key} is not found. Existing document-keys are: {doc_keys}"
        )

    if len(local_stack_cache[document_key]) == 0:
        raise ValueError(
            f"Stack size is zero for document with document-key: {document_key}. Abort document generation"
        )

    parent = local_stack_cache[document_key][-1]

    if isinstance(parent, GroupItem):
        if parent.label == GroupLabel.LIST or parent.label == GroupLabel.ORDERED_LIST:
            raise ValueError(
                "A list is currently opened. Please close the list before adding a section-heading!"
            )

    item = local_document_cache[document_key].add_heading(
        text=section_heading, level=section_level
    )
    local_stack_cache[document_key][-1] = item

    return UpdateDocumentOutput(document_key)


@mcp.tool(
    title="Add paragraph to Docling document",
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False),
)
def add_paragraph_to_docling_document(
    document_key: Annotated[
        str,
        Field(description="The unique identifier of the document in the local cache."),
    ],
    paragraph: Annotated[
        str, Field(description="The text content to add as a paragraph.")
    ],
) -> UpdateDocumentOutput:
    """Add a paragraph of text to an existing document in the local document cache.

    This tool inserts a new paragraph under the specified section header and level
    into a document that has already been processed and stored in the cache.
    """
    if document_key not in local_document_cache:
        doc_keys = ", ".join(local_document_cache.keys())
        raise ValueError(
            f"document-key: {document_key} is not found. Existing document-keys are: {doc_keys}"
        )

    if len(local_stack_cache[document_key]) == 0:
        raise ValueError(
            f"Stack size is zero for document with document-key: {document_key}. Abort document generation"
        )

    parent = local_stack_cache[document_key][-1]

    if isinstance(parent, GroupItem):
        if parent.label == GroupLabel.LIST or parent.label == GroupLabel.ORDERED_LIST:
            raise ValueError(
                "A list is currently opened. Please close the list before adding a paragraph!"
            )

    item = local_document_cache[document_key].add_text(
        label=DocItemLabel.TEXT, text=paragraph
    )
    local_stack_cache[document_key][-1] = item

    return UpdateDocumentOutput(document_key)


@mcp.tool(
    title="Open list in Docling document",
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False),
)
def open_list_in_docling_document(
    document_key: Annotated[
        str,
        Field(description="The unique identifier of the document in the local cache."),
    ],
) -> UpdateDocumentOutput:
    """Open a new list group in an existing document in the local document cache.

    This tool begins a list context on the document's internal stack. Once a list
    is open, only add_list_items_to_list_in_docling_document may be called to
    populate it. Attempting to add a title, section heading or paragraph before
    calling close_list_in_docling_document will raise an error. Nested lists are
    supported: call open_list_in_docling_document again after adding items to
    start an inner list under the last item, then close each list with
    close_list_in_docling_document in reverse order.
    """
    if document_key not in local_document_cache:
        doc_keys = ", ".join(local_document_cache.keys())
        raise ValueError(
            f"document-key: {document_key} is not found. Existing document-keys are: {doc_keys}"
        )

    if len(local_stack_cache[document_key]) == 0:
        raise ValueError(
            f"Stack size is zero for document with document-key: {document_key}. Abort document generation"
        )

    # Nest the new list under the last item of the list that is currently open,
    # if any, as docling-core expects for nested lists.
    parent = local_stack_cache[document_key][-1]
    list_parent: NodeItem | None = None
    if isinstance(parent, GroupItem) and parent.label in (
        GroupLabel.LIST,
        GroupLabel.ORDERED_LIST,
    ):
        if not parent.children:
            raise ValueError(
                "The open list has no items yet. Please add a list item before opening a nested list!"
            )
        list_parent = parent.children[-1].resolve(local_document_cache[document_key])

    item = local_document_cache[document_key].add_group(
        label=GroupLabel.LIST, parent=list_parent
    )
    local_stack_cache[document_key].append(item)

    return UpdateDocumentOutput(document_key)


@mcp.tool(
    title="Close list in Docling document",
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False),
)
def close_list_in_docling_document(
    document_key: Annotated[
        str,
        Field(description="The unique identifier of the document in the local cache."),
    ],
) -> UpdateDocumentOutput:
    """Closes a list group in an existing document in the local document cache.

    This tool closes a previously opened list structure within a document.
    It requires that the document exists and that there is more than one item
    in the document's stack cache.
    """
    if document_key not in local_document_cache:
        doc_keys = ", ".join(local_document_cache.keys())
        raise ValueError(
            f"document-key: {document_key} is not found. Existing document-keys are: {doc_keys}"
        )

    if len(local_stack_cache[document_key]) <= 1:
        raise ValueError(
            f"Stack size is zero for document with document-key: {document_key}. Abort document generation"
        )

    local_stack_cache[document_key].pop()

    return UpdateDocumentOutput(document_key)


@dataclass
class ListItem:
    """A class to represent a list item pairing."""

    list_item_text: Annotated[str, Field(description="The text of a list item.")]
    list_marker_text: Annotated[str, Field(description="The marker of a list item.")]


@mcp.tool(
    title="Add items to list in Docling document",
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False),
)
def add_list_items_to_list_in_docling_document(
    document_key: Annotated[
        str,
        Field(description="The unique identifier of the document in the local cache."),
    ],
    list_items: Annotated[
        list[ListItem],
        Field(description="A list of list_item_text and list_marker_text items."),
    ],
) -> UpdateDocumentOutput:
    """Add list items to an open list in an existing document in the local document cache.

    This tool inserts new list items with the specified text and marker into an
    open list within a document. It requires that the document exists and that
    there is at least one item in the document's stack cache.
    """
    if document_key not in local_document_cache:
        doc_keys = ", ".join(local_document_cache.keys())
        raise ValueError(
            f"document-key: {document_key} is not found. Existing document-keys are: {doc_keys}"
        )

    if len(local_stack_cache[document_key]) == 0:
        raise ValueError(
            f"Stack size is zero for document with document-key: {document_key}. Abort document generation"
        )

    parent = local_stack_cache[document_key][-1]

    if isinstance(parent, GroupItem):
        if parent.label != GroupLabel.LIST and parent.label != GroupLabel.ORDERED_LIST:
            raise ValueError(
                "No list is currently opened. Please open a list before adding list-items!"
            )
    else:
        raise ValueError(
            "No list is currently opened. Please open a list before adding list-items!"
        )

    for list_item in list_items:
        local_document_cache[document_key].add_list_item(
            text=list_item.list_item_text,
            marker=list_item.list_marker_text,
            parent=parent,
        )

    return UpdateDocumentOutput(document_key)


@mcp.tool(
    title="Add HTML table to Docling document",
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False),
)
def add_table_in_html_format_to_docling_document(
    document_key: Annotated[
        str,
        Field(description="The unique identifier of the document in the local cache."),
    ],
    html_table: Annotated[
        str,
        Field(
            description="The HTML string representation of the table to add.",
            examples=[
                "<table><tr><th>Name</th><th>Age</th></tr><tr><td>John</td><td>30</td></tr></table>",
                "<table><tr><th colspan='2'>Demographics</th></tr><tr><th>Name</th><th>Age</th></tr><tr><td>John</td><td rowspan='2'>30</td></tr><tr><td>Jane</td></tr></table>",
            ],
        ),
    ],
    table_captions: Annotated[
        list[str] | None,
        Field(description="A list of caption strings to associate with the table.."),
    ] = None,
    table_footnotes: Annotated[
        list[str] | None,
        Field(description="A list of footnote strings to associate with the table."),
    ] = None,
) -> UpdateDocumentOutput:
    """Add an HTML-formatted table to an existing document in the local document cache.

    This tool parses the provided HTML table string, converts it to a structured table
    representation, and adds it to the specified document. It also supports optional
    captions and footnotes for the table.
    """
    if document_key not in local_document_cache:
        doc_keys = ", ".join(local_document_cache.keys())
        raise ValueError(
            f"document-key: {document_key} is not found. Existing document-keys are: {doc_keys}"
        )

    doc = local_document_cache[document_key]

    if len(local_stack_cache[document_key]) == 0:
        raise ValueError(
            f"Stack size is zero for document with document-key: {document_key}. Abort document generation"
        )

    html_doc: str = f"<html><body>{html_table}</body></html>"

    buff = BytesIO(html_doc.encode("utf-8"))
    doc_stream = DocumentStream(name="tmp", stream=buff)

    # Import DocumentConverter only when needed for HTML table parsing
    try:
        from docling.document_converter import DocumentConverter
    except ImportError as e:
        raise ImportError(
            "HTML table generation requires docling-mcp[local] extra. "
            "Install with: pip install docling-mcp[local]"
        ) from e

    converter = DocumentConverter(allowed_formats=[InputFormat.HTML])
    conv_result: ConversionResult = converter.convert(doc_stream)

    if (
        conv_result.status == ConversionStatus.SUCCESS
        and len(conv_result.document.tables) > 0
    ):
        source_doc = conv_result.document
        table = doc.add_table(data=source_doc.tables[0].data)

        # Rich cells refer to groups in the temporary document by index. Copy
        # each group under the new table and repoint the cell. Without this the
        # refs point at unrelated items and export and save fail.
        for cell in table.data.table_cells:
            if isinstance(cell, RichTableCell):
                previous_children = len(table.children)
                doc.add_node_items(
                    node_items=[cell.ref.resolve(source_doc)],
                    doc=source_doc,
                    parent=table,
                )
                cell.ref = table.children[previous_children]

        for caption_text in table_captions or []:
            caption = doc.add_text(label=DocItemLabel.CAPTION, text=caption_text)
            table.captions.append(caption.get_ref())

        for footnote_text in table_footnotes or []:
            footnote = doc.add_text(label=DocItemLabel.FOOTNOTE, text=footnote_text)
            table.footnotes.append(footnote.get_ref())
    else:
        raise ValueError(
            "Could not parse the html string of the table! Please fix the html and try again!"
        )

    return UpdateDocumentOutput(document_key)
