"""Unit tests for remote document converter."""

from typing import Any
from unittest.mock import Mock, patch

import pytest

from docling.datamodel.service.responses import HealthCheckResponse

from docling_mcp.tools.converters.base import ConversionOutput
from docling_mcp.tools.converters.remote import RemoteDocumentConverter


class TestRemoteDocumentConverter:
    """Test suite for RemoteDocumentConverter."""

    @patch("docling_mcp.tools.converters.remote.settings")
    def test_init_without_service_url_raises_error(self, mock_settings: Any) -> None:
        """Test that the error names both the remote and local remedies."""
        mock_settings.service_url = None

        with pytest.raises(
            ValueError, match="DOCLING_MCP_SERVICE_URL is not set"
        ) as exc_info:
            RemoteDocumentConverter()

        message = str(exc_info.value)
        assert "Remote: set DOCLING_MCP_SERVICE_URL" in message
        assert "DOCLING_MCP_CONVERSION_MODE=local" in message
        assert "docling-mcp[local]" in message

    @patch("docling_mcp.tools.converters.remote.DoclingServiceClient")
    @patch("docling_mcp.tools.converters.remote.settings")
    def test_init_with_service_url_succeeds(
        self, mock_settings: Any, mock_client_class: Any
    ) -> None:
        """Test successful initialization with service URL."""
        mock_settings.service_url = "https://test.example.com"
        mock_settings.service_api_key = "test-key"
        mock_settings.service_timeout = 300.0
        mock_settings.service_max_retries = 3

        converter = RemoteDocumentConverter()

        assert converter is not None
        mock_client_class.assert_called_once_with(
            url="https://test.example.com",
            api_key="test-key",
            job_timeout=300.0,
            http_retries=3,
        )

    @patch("docling_mcp.tools.converters.remote.DoclingServiceClient")
    @patch("docling_mcp.tools.converters.remote.settings")
    def test_init_forwards_timeout_and_retry_settings(
        self, mock_settings: Any, mock_client_class: Any
    ) -> None:
        """Non-default timeout and retry settings reach the service client."""
        mock_settings.service_url = "https://test.example.com"
        mock_settings.service_api_key = None
        mock_settings.service_timeout = 1200.0
        mock_settings.service_max_retries = 7

        RemoteDocumentConverter()

        mock_client_class.assert_called_once_with(
            url="https://test.example.com",
            api_key="",
            job_timeout=1200.0,
            http_retries=7,
        )

    @patch("docling_mcp.tools.converters.remote.DoclingServiceClient")
    @patch("docling_mcp.tools.converters.remote.settings")
    def test_convert_document_from_cache(
        self, mock_settings: Any, mock_client_class: Any
    ) -> None:
        """Test document conversion when document is in cache."""
        import docling_mcp.tools.converters.remote as remote_mod
        from docling_mcp.shared import _LRUCaches

        mock_settings.service_url = "https://test.example.com"
        mock_settings.service_api_key = None

        cache_key = "test_key"
        isolated_caches = _LRUCaches(max_size=10)
        isolated_caches.put(cache_key, Mock(), [])

        with (
            patch(
                "docling_mcp.tools.converters.remote.get_cache_key",
                return_value=cache_key,
            ),
            patch.object(remote_mod, "local_document_cache", isolated_caches.documents),
        ):
            converter = RemoteDocumentConverter()
            result = converter.convert_document("test.pdf")

        assert isinstance(result, ConversionOutput)
        assert result.from_cache is True
        assert result.document_key == cache_key

    @patch("docling_mcp.tools.converters.remote.DoclingServiceClient")
    def test_convert_document_success(self, mock_client_class: Any) -> None:
        """Test successful document conversion via remote API."""
        import docling_mcp.tools.converters.remote as remote_mod
        from docling_mcp.settings.service_client import ServiceClientSettings
        from docling_mcp.shared import _LRUCaches

        isolated_caches = _LRUCaches(max_size=10)
        mock_client = Mock()
        mock_client_class.return_value = mock_client
        mock_document = Mock()
        mock_document.add_text = Mock(return_value=Mock())
        mock_result = Mock()
        mock_result.document = mock_document
        mock_result.status = Mock(is_error=False)
        mock_client.convert.return_value = mock_result

        real_settings = ServiceClientSettings(service_url="https://test.example.com")
        cache_key = "test_key"
        with (
            patch("docling_mcp.tools.converters.remote.settings", real_settings),
            patch(
                "docling_mcp.tools.converters.remote.get_cache_key",
                return_value=cache_key,
            ),
            patch.object(remote_mod, "put_document", isolated_caches.put),
            patch.object(remote_mod, "local_document_cache", isolated_caches.documents),
        ):
            converter = RemoteDocumentConverter()
            result = converter.convert_document("test.pdf")

        assert isinstance(result, ConversionOutput)
        assert result.from_cache is False
        assert result.document_key == cache_key
        mock_client.convert.assert_called_once()

    @patch("docling_mcp.tools.converters.remote.DoclingServiceClient")
    def test_picture_description_options_forwarded(
        self, mock_client_class: Any
    ) -> None:
        """Picture description settings are forwarded to ConvertDocumentsOptions."""
        import docling_mcp.tools.converters.remote as remote_mod
        from docling_mcp.settings.service_client import ServiceClientSettings
        from docling_mcp.shared import _LRUCaches

        isolated_caches = _LRUCaches(max_size=10)
        real_settings = ServiceClientSettings(
            service_url="https://test.example.com",
            do_picture_description=True,
            picture_description_preset="smolvlm",
        )

        mock_client = Mock()
        mock_client_class.return_value = mock_client
        mock_document = Mock()
        mock_document.add_text = Mock(return_value=Mock())
        mock_result = Mock()
        mock_result.document = mock_document
        mock_result.status = Mock(is_error=False)
        mock_client.convert.return_value = mock_result

        cache_key = "test_key"
        with (
            patch("docling_mcp.tools.converters.remote.settings", real_settings),
            patch(
                "docling_mcp.tools.converters.remote.get_cache_key",
                return_value=cache_key,
            ),
            patch.object(remote_mod, "put_document", isolated_caches.put),
            patch.object(remote_mod, "local_document_cache", isolated_caches.documents),
        ):
            converter = RemoteDocumentConverter()
            converter.convert_document("test.pdf")

        options = mock_client.convert.call_args.kwargs["options"]
        assert options.do_picture_description is True
        assert options.picture_description_preset == "smolvlm"

    @patch("docling_mcp.tools.converters.remote.DoclingServiceClient")
    def test_ocr_options_forwarded(
        self, mock_client_class: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """OCR engine and languages are forwarded as ocr_preset and ocr_lang."""
        import docling_mcp.tools.converters.remote as remote_mod
        from docling_mcp.settings.service_client import ServiceClientSettings
        from docling_mcp.shared import _LRUCaches

        isolated_caches = _LRUCaches(max_size=10)
        monkeypatch.setenv("DOCLING_MCP_OCR_LANG", "en, de")
        real_settings = ServiceClientSettings(
            service_url="https://test.example.com", ocr_engine="tesseract"
        )

        mock_client = Mock()
        mock_client_class.return_value = mock_client
        mock_document = Mock()
        mock_document.add_text = Mock(return_value=Mock())
        mock_result = Mock()
        mock_result.document = mock_document
        mock_result.status = Mock(is_error=False)
        mock_client.convert.return_value = mock_result

        cache_key = "test_key"
        with (
            patch("docling_mcp.tools.converters.remote.settings", real_settings),
            patch(
                "docling_mcp.tools.converters.remote.get_cache_key",
                return_value=cache_key,
            ),
            patch.object(remote_mod, "put_document", isolated_caches.put),
            patch.object(remote_mod, "local_document_cache", isolated_caches.documents),
        ):
            converter = RemoteDocumentConverter()
            converter.convert_document("test.pdf")

        options = mock_client.convert.call_args.kwargs["options"]
        assert options.ocr_preset == "tesseract"
        assert options.ocr_lang == ["en", "de"]

    @patch("docling_mcp.tools.converters.remote.DoclingServiceClient")
    @patch("docling_mcp.tools.converters.remote.settings")
    def test_is_available_healthy(
        self, mock_settings: Any, mock_client_class: Any
    ) -> None:
        """Test is_available returns True when service is healthy."""
        mock_settings.service_url = "https://test.example.com"
        mock_settings.service_api_key = None

        mock_client = Mock()
        mock_client_class.return_value = mock_client
        # The real response model, so the test tracks what docling-serve sends
        # ({"status": "ok"}) instead of a hand-written status string.
        mock_client.health.return_value = HealthCheckResponse()

        converter = RemoteDocumentConverter()
        assert converter.is_available() is True

    @patch("docling_mcp.tools.converters.remote.DoclingServiceClient")
    @patch("docling_mcp.tools.converters.remote.settings")
    def test_is_available_accepts_healthy_wording(
        self, mock_settings: Any, mock_client_class: Any
    ) -> None:
        """Test is_available also accepts a "healthy" status."""
        mock_settings.service_url = "https://test.example.com"
        mock_settings.service_api_key = None

        mock_client = Mock()
        mock_client_class.return_value = mock_client
        mock_client.health.return_value = HealthCheckResponse(status="healthy")

        converter = RemoteDocumentConverter()
        assert converter.is_available() is True

    @patch("docling_mcp.tools.converters.remote.DoclingServiceClient")
    @patch("docling_mcp.tools.converters.remote.settings")
    def test_is_available_unexpected_status(
        self, mock_settings: Any, mock_client_class: Any
    ) -> None:
        """Test is_available returns False for any other status."""
        mock_settings.service_url = "https://test.example.com"
        mock_settings.service_api_key = None

        mock_client = Mock()
        mock_client_class.return_value = mock_client
        mock_client.health.return_value = HealthCheckResponse(status="degraded")

        converter = RemoteDocumentConverter()
        assert converter.is_available() is False

    @patch("docling_mcp.tools.converters.remote.DoclingServiceClient")
    @patch("docling_mcp.tools.converters.remote.settings")
    def test_is_available_unhealthy(
        self, mock_settings: Any, mock_client_class: Any
    ) -> None:
        """Test is_available returns False when service is unhealthy."""
        mock_settings.service_url = "https://test.example.com"
        mock_settings.service_api_key = None

        mock_client = Mock()
        mock_client_class.return_value = mock_client
        mock_client.health.side_effect = Exception("Service unavailable")

        converter = RemoteDocumentConverter()
        assert converter.is_available() is False
