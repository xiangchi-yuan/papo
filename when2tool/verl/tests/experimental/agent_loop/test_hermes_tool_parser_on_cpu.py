# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");

import json
import unittest

from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import HermesToolParser


class _FakeTokenizer:
    def __init__(self, text: str):
        self.text = text

    def decode(self, response_ids):
        del response_ids
        return self.text


class TestHermesToolParserOnCpu(unittest.IsolatedAsyncioTestCase):
    async def test_hermes_parser_accepts_double_encoded_arguments(self):
        response = (
            '<tool_call>\n{"name": "lookup_rule", "arguments": '
            '"{\\"query\\": \\"How many letter S tiles are in a standard English Scrabble set?\\"}"}\n'
            "</tool_call>"
        )
        parser = HermesToolParser(_FakeTokenizer(response))

        _, tool_calls = await parser.extract_tool_calls([1, 2, 3])

        assert len(tool_calls) == 1
        assert tool_calls[0].name == "lookup_rule"
        assert json.loads(tool_calls[0].arguments) == {
            "query": "How many letter S tiles are in a standard English Scrabble set?"
        }

        agent_data = type("AgentData", (), {"tool_calls": tool_calls})()
        message = ToolAgentLoop._build_assistant_message(type("Loop", (), {"max_parallel_calls": 1})(), "", agent_data)
        assert message["tool_calls"][0]["function"]["arguments"] == {
            "query": "How many letter S tiles are in a standard English Scrabble set?"
        }
