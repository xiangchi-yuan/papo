# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
"""veRL adapter for the official When2Tool benchmark environments."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from typing import Any
from uuid import uuid4

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import ToolResponse
from verl.tools.when2tool_envs import ENV_REGISTRY

_SAFE_CODE_RUNNER = r"""
import ast
import contextlib
import io
import math
import resource
import sys

resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))

source = sys.stdin.read()
allowed_builtins = {
    "abs": abs,
    "all": all,
    "any": any,
    "bin": bin,
    "bool": bool,
    "chr": chr,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "hex": hex,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "oct": oct,
    "ord": ord,
    "pow": pow,
    "print": print,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "type": type,
    "zip": zip,
}

def restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name != "math":
        raise ImportError("only the math module is allowed")
    return math

allowed_builtins["__import__"] = restricted_import
scope = {"__builtins__": allowed_builtins}
stdout = io.StringIO()
with contextlib.redirect_stdout(stdout):
    exec(compile(ast.parse(source, mode="exec"), "<when2tool>", "exec"), scope, scope)
print(stdout.getvalue().rstrip("\n"), end="")
"""


def _validate_code(source: str) -> None:
    tree = ast.parse(source, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names]
            if names != ["math"] or (isinstance(node, ast.ImportFrom) and node.module != "math"):
                raise ValueError("only importing math is allowed")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError(f"private name is not allowed: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_") and node.attr != "__name__":
            raise ValueError(f"private attribute is not allowed: {node.attr}")


def _run_code_safely(source: str) -> dict[str, Any]:
    try:
        _validate_code(source)
    except (SyntaxError, ValueError) as exc:
        return {"success": False, "message": f"Unsafe or invalid code: {exc}"}

    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-S", "-c", _SAFE_CODE_RUNNER],
            input=source,
            text=True,
            capture_output=True,
            timeout=5,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"success": False, "message": "Code execution timed out."}

    stdout = completed.stdout.rstrip("\n")
    stderr = completed.stderr.strip()
    if completed.returncode != 0:
        return {
            "success": False,
            "stdout": stdout[:500],
            "stderr": stderr[:500],
            "exit_code": completed.returncode,
            "message": stderr.splitlines()[-1][:500] if stderr else "Code execution failed.",
        }
    return {
        "success": True,
        "stdout": stdout[:5000],
        "stderr": "",
        "exit_code": 0,
        "result": stdout[:5000],
    }


class When2Tool(BaseTool):
    """Expose one official When2Tool function through veRL's tool lifecycle."""

    def __init__(self, config: dict, tool_schema):
        super().__init__(config=config, tool_schema=tool_schema)
        self.env_name = str(config["env_name"])
        self.tool_name = str(config["tool_name"])
        if self.env_name not in ENV_REGISTRY:
            raise ValueError(f"Unknown When2Tool environment: {self.env_name}")
        if self.name != self.tool_name:
            raise ValueError(f"Tool schema name {self.name!r} does not match config {self.tool_name!r}")
        self._instances: dict[str, Any] = {}

    async def create(self, instance_id: str | None = None, create_kwargs: dict | None = None, **kwargs):
        del kwargs
        create_kwargs = create_kwargs or {}
        parameters = create_kwargs.get("parameters", {})
        parameters_json = create_kwargs.get("parameters_json")
        if parameters_json:
            parameters = json.loads(parameters_json)
        instance_id = instance_id or str(uuid4())
        env = ENV_REGISTRY[self.env_name](parameters=parameters)
        env.include_metadata = False
        self._instances[instance_id] = env
        return instance_id, ToolResponse()

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs):
        env = self._instances[instance_id]
        agent_data = kwargs.get("agent_data")
        if agent_data is not None:
            sessions = getattr(agent_data, "_when2tool_envs", None)
            if sessions is None:
                sessions = {}
                agent_data._when2tool_envs = sessions
            env = sessions.setdefault(self.env_name, env)
        if not env.has_tool(self.tool_name):
            result = {"success": False, "message": f"Tool {self.tool_name} is unavailable."}
        elif self.tool_name == "run_code":
            result = _run_code_safely(str(parameters.get("code", "")))
        else:
            result = env.call_tool(self.tool_name, parameters)
        return ToolResponse(text=json.dumps(result, ensure_ascii=False)), 0.0, {}

    async def release(self, instance_id: str, **kwargs) -> None:
        del kwargs
        self._instances.pop(instance_id, None)
