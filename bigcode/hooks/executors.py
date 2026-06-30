"""Action executors for hooks."""
from __future__ import annotations

import asyncio
import logging
from urllib.error import URLError
from urllib.request import Request, urlopen

from .models import Action, ActionResult, HookContext

log = logging.getLogger(__name__)


async def execute_command(action: Action, ctx: HookContext) -> ActionResult:
    command = ctx.expand(action.command)
    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=action.timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return ActionResult(output=f"Command timed out after {action.timeout}s: {command}", success=False)
        output = stdout.decode(errors="replace").strip() if stdout else ""
        return ActionResult(output=output, success=proc.returncode == 0)
    except Exception as exc:
        return ActionResult(output=f"Command execution error: {exc}", success=False)


async def execute_prompt(action: Action, ctx: HookContext) -> ActionResult:
    return ActionResult(output=ctx.expand(action.message), success=True)


async def execute_http(action: Action, ctx: HookContext) -> ActionResult:
    url = ctx.expand(action.url)
    body = ctx.expand(action.body) if action.body else None
    method = action.method or "POST"
    headers = {key: ctx.expand(str(value)) for key, value in action.headers.items()}
    if body and "Content-Type" not in headers:
        headers["Content-Type"] = "application/json"

    def do_request() -> ActionResult:
        try:
            data = body.encode() if body else None
            req = Request(url, data=data, headers=headers, method=method)
            with urlopen(req, timeout=action.timeout) as resp:
                resp_body = resp.read().decode(errors="replace")[:500]
                return ActionResult(output=f"HTTP {resp.status}: {resp_body}", success=200 <= resp.status < 300)
        except URLError as exc:
            return ActionResult(output=f"HTTP error: {exc}", success=False)
        except Exception as exc:
            return ActionResult(output=f"HTTP error: {exc}", success=False)

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, do_request)


async def execute_agent(action: Action, ctx: HookContext) -> ActionResult:
    prompt = ctx.expand(action.prompt)
    log.info("Agent hook executor stub called with prompt: %s", prompt[:100])
    return ActionResult(output="agent executor not yet implemented", success=True)


_EXECUTOR_MAP = {
    "command": execute_command,
    "prompt": execute_prompt,
    "http": execute_http,
    "agent": execute_agent,
}


async def execute_action(action: Action, ctx: HookContext) -> ActionResult:
    executor = _EXECUTOR_MAP.get(action.type)
    if executor is None:
        return ActionResult(output=f"Unknown action type: {action.type}", success=False)
    return await executor(action, ctx)
