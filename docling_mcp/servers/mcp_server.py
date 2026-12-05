"""This module initializes and runs the Docling MCP server."""

import enum
from typing import Annotated

import typer

from docling_mcp.logger import setup_logger
from docling_mcp.shared import mcp

app = typer.Typer()


class ToolGroups(str, enum.Enum):
    """List of available toolsgroups."""

    CONVERSION = "conversion"
    GENERATION = "generation"
    MANIPULATION = "manipulation"
    LLAMA_INDEX_RAG = "llama-index-rag"
    LLAMA_STACK_RAG = "llama-stack-rag"
    LLAMA_STACK_IE = "llama-stack-ie"


class TransportType(str, enum.Enum):
    """List of available protocols."""

    STDIO = "stdio"
    SSE = "sse"
    STREAMABLE_HTTP = "streamable-http"


_DEFAULT_TOOLS = [ToolGroups.CONVERSION, ToolGroups.GENERATION, ToolGroups.MANIPULATION]


@app.command()
def main(
    transport: TransportType = TransportType.STREAMABLE_HTTP,
    host: str = "localhost",
    port: int = 8000,
    tools: Annotated[
        list[ToolGroups] | None,
        typer.Argument(
            help=f"Tools to be loaded in the server. The default list is {', '.join(_DEFAULT_TOOLS)}"
        ),
    ] = None,
    preload_models: Annotated[
        bool,
        typer.Option(
            "--preload-models",
            help=(
                "Eagerly initialise the Docling converter at server startup. "
                "Moves the cold-start cost (PyTorch import, OCR engine init, "
                "layout detector, table-structure pipeline) from the first "
                "conversion request to server boot time. "
                "Adds 30–120 s to startup but keeps every subsequent request "
                "inside the MCP client's per-request timeout."
            ),
        ),
    ] = False,
) -> None:
    """Initialize and run the Docling MCP server."""
    # Create a default project logger
    logger = setup_logger()

    if tools is None:
        tools = [*_DEFAULT_TOOLS]

    if ToolGroups.CONVERSION in tools:
        logger.info("loading conversion tools...")
        import docling_mcp.tools.conversion

    if ToolGroups.GENERATION in tools:
        logger.info("loading generation tools...")
        import docling_mcp.tools.generation

    if ToolGroups.MANIPULATION in tools:
        logger.info("loading manipulation tools...")
        import docling_mcp.tools.manipulation

    if ToolGroups.LLAMA_INDEX_RAG in tools:
        logger.info("loading Llama Index RAG tools...")
        import docling_mcp.tools.llama_index.milvus_rag

    if ToolGroups.LLAMA_STACK_RAG in tools:
        logger.info("loading Llama Stack RAG tools...")
        import docling_mcp.tools.llama_stack.rag

    if ToolGroups.LLAMA_STACK_IE in tools:
        logger.info("loading Llama Stack Structured Output tools...")
        import docling_mcp.tools.llama_stack.structured_output

    # Always load prompts regardless of tool group selection
    logger.info("loading prompts...")
    import docling_mcp.prompts.conversion
    import docling_mcp.prompts.generation
    import docling_mcp.prompts.manipulation

    if preload_models and ToolGroups.CONVERSION in tools:
        logger.info(
            "--preload-models: warming up DocumentConverter "
            "(this may take 30-120 s on first run) ..."
        )
        from docling_mcp.tools.converters.factory import get_converter

        get_converter().warm_up()
        logger.info("--preload-models: DocumentConverter ready")

    logger.info("starting up Docling MCP-server ...")
    if transport == TransportType.STDIO:
        mcp.run(transport=transport.value)
    else:
        mcp.run(transport=transport.value, host=host, port=port)


if __name__ == "__main__":
    app()
