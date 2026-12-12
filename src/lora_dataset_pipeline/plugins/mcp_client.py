"""A batch-scoped MCP session with a synchronous interface for the agent loop."""
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager, nullcontext
from datetime import timedelta
import os
import sys

import anyio
import httpx
from anyio.from_thread import start_blocking_portal
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

from ..deployment import setting


@asynccontextmanager
async def transport(config, directory, timeout, *, child_env=None):
    if config["kind"] == "mcp-stdio":
        args = config.get("args", [])
        if not isinstance(args, list) or not all(isinstance(x, str) for x in args):
            raise ValueError("args must be an array of strings")
        params = StdioServerParameters(command=config["command"], args=args, cwd=directory, env=child_env or None)
        # A child may print its environment on errors. Keep private settings out of diagnostics.
        with open(os.devnull, "w") if child_env else nullcontext(sys.stderr) as stderr:
            async with stdio_client(params, errlog=stderr) as streams:
                yield streams
        return
    headers = {header: setting(var) for header, var in config.get("headers_env", {}).items()}
    if not all(headers.values()):
        raise ValueError("Missing MCP header credential")
    async with httpx.AsyncClient(headers=headers, timeout=timeout) as client:
        async with streamable_http_client(config["url"], http_client=client) as streams:
            yield streams


@contextmanager
def connect(config, directory, timeout, *, child_env=None):
    async def serve(*, task_status):
        with anyio.fail_after(timeout) as deadline:
            async with AsyncExitStack() as resources:
                streams = await resources.enter_async_context(
                    transport(config, directory, timeout, child_env=child_env))
                session = await resources.enter_async_context(ClientSession(
                    *streams[:2], read_timeout_seconds=timedelta(seconds=timeout)))
                await session.initialize()
                tools = []
                cursor = None
                seen = set()
                while True:
                    page = await session.list_tools(cursor=cursor)
                    tools.extend({"type": "function", "function": {"name": t.name,
                                  "description": t.description or "", "parameters": t.inputSchema}}
                                 for t in page.tools)
                    cursor = page.nextCursor
                    if not cursor:
                        break
                    if cursor in seen:
                        raise ValueError("MCP repeated a tools/list cursor")
                    seen.add(cursor)
                deadline.deadline = float("inf")
                done = anyio.Event()
                task_status.started((session, tools, done))
                await done.wait()

    with start_blocking_portal() as portal:
        task, (session, tools, done) = portal.start_task(serve)
        def call(name, arguments):
            try:
                response = portal.call(session.call_tool, name, arguments)
                if (child_env or config["kind"] == "mcp-http") and response.isError:
                    raise RuntimeError("MCP tool rejected the request")
                return response.model_dump(mode="json", exclude_none=True)
            except Exception as exc:
                if child_env or config["kind"] == "mcp-http":
                    # Avoid putting server errors or HTTP credentials in model traces.
                    raise RuntimeError(f"MCP request failed ({type(exc).__name__})") from None
                raise
        try:
            yield tools, call
        finally:
            portal.call(done.set)
            task.result()
