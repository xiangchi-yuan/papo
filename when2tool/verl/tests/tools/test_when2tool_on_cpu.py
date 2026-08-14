# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");

import asyncio
import json
from types import SimpleNamespace

from verl.tools.schemas import (
    OpenAIFunctionParametersSchema,
    OpenAIFunctionPropertySchema,
    OpenAIFunctionSchema,
    OpenAIFunctionToolSchema,
)
from verl.tools.when2tool import When2Tool


def _schema(name: str, properties: dict, required: list[str]) -> OpenAIFunctionToolSchema:
    return OpenAIFunctionToolSchema(
        type="function",
        function=OpenAIFunctionSchema(
            name=name,
            description=f"Test schema for {name}.",
            parameters=OpenAIFunctionParametersSchema(
                type="object",
                properties={key: OpenAIFunctionPropertySchema(type=value) for key, value in properties.items()},
                required=required,
            ),
        ),
    )


def test_calculator_state_is_per_instance():
    async def drive():
        tool = When2Tool(
            config={"env_name": "CalculatorEnv", "tool_name": "evaluate_expression"},
            tool_schema=_schema("evaluate_expression", {"expression": "string"}, ["expression"]),
        )
        first_id, _ = await tool.create(create_kwargs={"parameters_json": "{}"})
        second_id, _ = await tool.create(create_kwargs={"parameters_json": "{}"})

        first, _, _ = await tool.execute(first_id, {"expression": "20+22"})
        second, _, _ = await tool.execute(second_id, {"expression": "6*7"})
        await tool.release(first_id)
        await tool.release(second_id)

        assert json.loads(first.text)["result"] == 42
        assert json.loads(second.text)["result"] == 42
        assert tool._instances == {}

    asyncio.run(drive())


def test_calculator_functions_share_state_within_one_trajectory():
    async def drive():
        evaluate = When2Tool(
            config={"env_name": "CalculatorEnv", "tool_name": "evaluate_expression"},
            tool_schema=_schema("evaluate_expression", {"expression": "string"}, ["expression"]),
        )
        get_last = When2Tool(
            config={"env_name": "CalculatorEnv", "tool_name": "get_last_result"},
            tool_schema=_schema("get_last_result", {}, []),
        )
        agent_data = SimpleNamespace()

        evaluate_id, _ = await evaluate.create(create_kwargs={"parameters_json": "{}"})
        get_last_id, _ = await get_last.create(create_kwargs={"parameters_json": "{}"})
        await evaluate.execute(evaluate_id, {"expression": "20+22"}, agent_data=agent_data)
        response, _, _ = await get_last.execute(get_last_id, {}, agent_data=agent_data)
        await evaluate.release(evaluate_id)
        await get_last.release(get_last_id)

        assert json.loads(response.text)["data"]["last_result"] == 42

    asyncio.run(drive())


def test_retriever_uses_per_sample_parameters():
    async def drive():
        tool = When2Tool(
            config={"env_name": "RetrieverEnv", "tool_name": "read_doc"},
            tool_schema=_schema("read_doc", {"doc_id": "string"}, ["doc_id"]),
        )
        parameters = {"corpus": [{"id": "doc-1", "title": "Needle", "text": "answer is 42"}]}
        instance_id, _ = await tool.create(create_kwargs={"parameters_json": json.dumps(parameters)})
        response, _, _ = await tool.execute(instance_id, {"doc_id": "doc-1"})
        await tool.release(instance_id)

        assert json.loads(response.text)["data"]["content"] == "answer is 42"

    asyncio.run(drive())


def test_code_executor_allows_benchmark_code_and_rejects_host_access():
    async def drive():
        tool = When2Tool(
            config={"env_name": "CodeExecutorEnv", "tool_name": "run_code"},
            tool_schema=_schema("run_code", {"code": "string"}, ["code"]),
        )
        instance_id, _ = await tool.create(create_kwargs={"parameters_json": "{}"})
        safe, _, _ = await tool.execute(
            instance_id,
            {"code": "print(sum(i * i for i in range(1, 5)))"},
        )
        unsafe, _, _ = await tool.execute(
            instance_id,
            {"code": "import os\nprint(os.listdir('/'))"},
        )
        await tool.release(instance_id)

        assert json.loads(safe.text)["result"] == "30"
        assert json.loads(unsafe.text)["success"] is False

    asyncio.run(drive())
