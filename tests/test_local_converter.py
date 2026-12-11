"""Unit tests for local document converter."""

from typing import Any
from unittest.mock import Mock, patch

import pytest

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    OcrAutoOptions,
    OcrOptions,
    TesseractCliOcrOptions,
)

from docling_mcp.tools.converters.base import ConversionOutput
from docling_mcp.tools.converters.local import (
    LocalDocumentConverter,
)


class TestLocalDocumentConverter:
    """Test suite for LocalDocumentConverter."""

    @patch("docling_mcp.tools.converters.local.LOCAL_CONVERSION_AVAILABLE", False)
    def test_init_without_local_extra_raises_error(self) -> None:
        """Test that initialization fails without local extra installed."""
        with pytest.raises(
            ImportError, match="Local conversion requires docling-mcp\\[local\\]"
        ):
            LocalDocumentConverter()

    @patch("docling_mcp.tools.converters.local.LOCAL_CONVERSION_AVAILABLE", True)
    def test_init_with_local_extra_succeeds(self) -> None:
        """Test successful initialization with local extra."""
        converter = LocalDocumentConverter()
        assert converter is not None

    @patch("docling_mcp.tools.converters.local.LOCAL_CONVERSION_AVAILABLE", True)
    def test_convert_document_from_cache(self) -> None:
        """Test document conversion when document is in cache."""
        import docling_mcp.tools.converters.local as local_mod
        from docling_mcp.shared import _LRUCaches

        cache_key = "test_key"
        isolated_caches = _LRUCaches(max_size=10)
        isolated_caches.put(cache_key, Mock(pages={1: Mock(), 2: Mock()}), [])

        with (
            patch(
                "docling_mcp.tools.converters.local.get_cache_key",
                return_value=cache_key,
            ),
            patch.object(local_mod, "local_document_cache", isolated_caches.documents),
        ):
            converter = LocalDocumentConverter()
            result = converter.convert_document("test.pdf")

        assert isinstance(result, ConversionOutput)
        assert result.from_cache is True
        assert result.document_key == cache_key
        assert result.page_count == 2

    @patch("docling_mcp.tools.converters.local.LOCAL_CONVERSION_AVAILABLE", True)
    @patch("docling_mcp.tools.converters.local.DocumentConverter")
    def test_convert_document_success(self, mock_converter_class: Any) -> None:
        """Test successful document conversion locally."""
        import docling_mcp.tools.converters.local as local_mod
        from docling_mcp.shared import _LRUCaches

        isolated_caches = _LRUCaches(max_size=10)
        mock_converter = Mock()
        mock_converter_class.return_value = mock_converter

        mock_document = Mock(pages={1: Mock(), 2: Mock(), 3: Mock()})
        mock_document.add_text = Mock(return_value=Mock())
        mock_result = Mock()
        mock_result.document = mock_document
        mock_result.status = Mock(is_error=False)
        mock_converter.convert.return_value = mock_result

        cache_key = "test_key"
        with (
            patch(
                "docling_mcp.tools.converters.local.get_cache_key",
                return_value=cache_key,
            ),
            patch.object(local_mod, "put_document", isolated_caches.put),
            patch.object(local_mod, "local_document_cache", isolated_caches.documents),
        ):
            converter = LocalDocumentConverter()
            result = converter.convert_document("test.pdf")

        assert isinstance(result, ConversionOutput)
        assert result.from_cache is False
        assert result.document_key == cache_key
        assert result.page_count == 3

    @pytest.mark.parametrize(
        ("ocr_engine", "ocr_lang", "expected_options", "expected_lang"),
        [
            # docling canonicalizes `iso:` tags to language-script pairs.
            ("auto", "iso:en, iso:de", OcrAutoOptions, ["iso:en-Latn", "iso:de-Latn"]),
            ("tesseract", "eng, deu", TesseractCliOcrOptions, ["eng", "deu"]),
        ],
    )
    @patch("docling_mcp.tools.converters.local.LOCAL_CONVERSION_AVAILABLE", True)
    @patch("docling_mcp.tools.converters.local.DocumentConverter")
    def test_ocr_engine_selects_pipeline_ocr_options(
        self,
        mock_converter_class: Any,
        ocr_engine: str,
        ocr_lang: str,
        expected_options: type[OcrOptions],
        expected_lang: list[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The OCR engine kind maps onto the matching docling OcrOptions class."""
        from docling_mcp.settings.service_client import ServiceClientSettings

        monkeypatch.setenv("DOCLING_MCP_OCR_LANG", ocr_lang)
        real_settings = ServiceClientSettings(ocr_engine=ocr_engine)

        with patch("docling_mcp.tools.converters.local.settings", real_settings):
            LocalDocumentConverter()._get_converter()

        format_options = mock_converter_class.call_args.kwargs["format_options"]
        ocr_options = format_options[InputFormat.PDF].pipeline_options.ocr_options
        assert isinstance(ocr_options, expected_options)
        assert ocr_options.lang == expected_lang

    @patch("docling_mcp.tools.converters.local.LOCAL_CONVERSION_AVAILABLE", True)
    @patch("docling_mcp.tools.converters.local.DocumentConverter")
    def test_empty_ocr_lang_keeps_engine_default(
        self, mock_converter_class: Any
    ) -> None:
        """An unset OCR language list leaves the engine's own default languages."""
        from docling_mcp.settings.service_client import ServiceClientSettings

        real_settings = ServiceClientSettings(ocr_engine="tesseract")

        with patch("docling_mcp.tools.converters.local.settings", real_settings):
            LocalDocumentConverter()._get_converter()

        format_options = mock_converter_class.call_args.kwargs["format_options"]
        ocr_options = format_options[InputFormat.PDF].pipeline_options.ocr_options
        assert ocr_options.lang == TesseractCliOcrOptions().lang

    def test_empty_ocr_engine_falls_back_to_auto(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cleared engine setting is a configuration slip, not a request for ''."""
        from docling_mcp.settings.service_client import ServiceClientSettings

        monkeypatch.setenv("DOCLING_MCP_OCR_ENGINE", "  ")
        assert ServiceClientSettings().ocr_engine == "auto"
        assert ServiceClientSettings(ocr_engine=" tesseract ").ocr_engine == "tesseract"

    @patch("docling_mcp.tools.converters.local.LOCAL_CONVERSION_AVAILABLE", True)
    def test_is_available_when_installed(self) -> None:
        """Test is_available returns True when local extra is installed."""
        converter = LocalDocumentConverter()
        assert converter.is_available() is True

    @patch("docling_mcp.tools.converters.local.LOCAL_CONVERSION_AVAILABLE", True)
    def test_is_available_when_not_installed(self) -> None:
        """Test is_available returns False when the module flag is patched off post-init."""
        converter = LocalDocumentConverter()

        with patch(
            "docling_mcp.tools.converters.local.LOCAL_CONVERSION_AVAILABLE", False
        ):
            assert converter.is_available() is False
