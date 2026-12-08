"""Local document converter using DocumentConverter."""

from pathlib import Path
from typing import cast

from docling_core.types.doc.common.content_layer import ContentLayer
from docling_core.types.doc.labels import DocItemLabel

from docling_mcp.docling_cache import get_cache_key, local_conversion_context
from docling_mcp.logger import setup_logger
from docling_mcp.settings.service_client import settings
from docling_mcp.shared import local_document_cache, put_document

from .base import ConversionOutput
from .sources import fetched_source

# Import DocumentConverter only if available
try:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        OcrOptions,
        PdfPipelineOptions,
        PictureDescriptionVlmEngineOptions,
    )
    from docling.document_converter import (
        DocumentConverter,
        FormatOption,
        PdfFormatOption,
    )
    from docling.models.factories import get_ocr_factory

    LOCAL_CONVERSION_AVAILABLE = True
except ImportError:
    LOCAL_CONVERSION_AVAILABLE = False

logger = setup_logger()


class LocalDocumentConverter:
    """Converter using local DocumentConverter."""

    def __init__(self) -> None:
        """Initialize local converter."""
        if not LOCAL_CONVERSION_AVAILABLE:
            raise ImportError(
                "Local conversion requires docling-mcp[local] extra. "
                "Install with: pip install docling-mcp[local]"
            )
        self._converter: DocumentConverter | None = None
        logger.info("Initialized local document converter")

    def _get_converter(self) -> "DocumentConverter":
        """Get or create DocumentConverter instance."""
        if self._converter is not None:
            return self._converter

        pipeline_options = PdfPipelineOptions()
        pipeline_options.generate_page_images = settings.keep_images
        pipeline_options.images_scale = settings.images_scale
        pipeline_options.do_ocr = settings.do_ocr
        if settings.do_ocr:
            ocr_kwargs = {"lang": settings.ocr_lang} if settings.ocr_lang else {}
            pipeline_options.ocr_options = cast(
                "OcrOptions",
                get_ocr_factory().create_options(
                    kind=settings.ocr_engine, **ocr_kwargs
                ),
            )
        pipeline_options.do_table_structure = settings.do_table_structure
        pipeline_options.do_picture_description = settings.do_picture_description
        if settings.do_picture_description and settings.picture_description_preset:
            pipeline_options.picture_description_options = (
                PictureDescriptionVlmEngineOptions.from_preset(
                    settings.picture_description_preset
                )
            )

        format_options: dict[InputFormat, FormatOption] = {
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
            InputFormat.IMAGE: PdfFormatOption(pipeline_options=pipeline_options),
        }

        logger.info(f"Creating DocumentConverter with options: {format_options}")
        self._converter = DocumentConverter(format_options=format_options)
        return self._converter

    def warm_up(self) -> None:
        """Eagerly initialize the DocumentConverter to pay the cold-start cost now.

        Calling this before the first user-facing request moves model loading
        (PyTorch import, OCR engine init, layout detector, table-structure
        pipeline) to server startup time.  Subsequent calls are a no-op because
        the converter instance is already initialised.
        """
        self._get_converter()

    def convert_document(self, source: str) -> ConversionOutput:
        """Convert document using local converter.

        The cache is resolved before the source is fetched, so a repeat call
        for an object-storage URI does not download the body again only to
        discard it.
        """
        source = source.strip("\"'")
        cache_key = get_cache_key(source, conversion=local_conversion_context())

        if cache_key in local_document_cache:
            logger.info(f"Document found in cache: {cache_key}")
            return ConversionOutput(True, cache_key)

        logger.info(f"Converting document locally: {source}")
        with fetched_source(source) as local_source:
            return self._convert_local_source(source, local_source, cache_key)

    def _convert_local_source(
        self, source: str, local_source: str, cache_key: str
    ) -> ConversionOutput:
        """Convert a locally readable source, recording the original source."""
        # Get converter and convert
        converter = self._get_converter()
        result = converter.convert(local_source)

        # Check for errors
        has_error = False
        if hasattr(result, "status"):
            if hasattr(result.status, "is_error"):
                has_error = result.status.is_error
            elif hasattr(result.status, "error"):
                has_error = result.status.error

        if has_error:
            raise Exception(f"Local conversion failed: {result.errors}")

        item = result.document.add_text(
            label=DocItemLabel.TEXT,
            text=f"source: {source}",
            content_layer=ContentLayer.FURNITURE,
        )
        put_document(cache_key, result.document, [item])

        logger.info(f"Successfully converted document: {cache_key}")
        return ConversionOutput(False, cache_key)

    def convert_directory(self, source: str) -> list[ConversionOutput]:
        """Convert all files in a directory using local converter."""
        source = source.strip("\"'")
        directory = Path(source)
        files: list[Path] = [f for f in directory.iterdir() if f.is_file()]
        out: list[ConversionOutput] = []

        logger.info(f"Converting {len(files)} files from directory: {source}")

        for file in files:
            try:
                result = self.convert_document(str(file))
                out.append(result)
            except Exception as e:
                logger.error(f"Failed to convert {file}: {e}")
                # Continue with other files
                continue

        return out

    def is_available(self) -> bool:
        """Check if local converter is available."""
        return LOCAL_CONVERSION_AVAILABLE
