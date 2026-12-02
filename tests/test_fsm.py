import asyncio

from mcp_acp_agent.config import McpConfig, Settings
from mcp_acp_agent.fsm import AgentRunner
from mcp_acp_agent.llm import Reply, ToolCall
from mcp_acp_agent.mcp import ToolInfo, ToolResult, make_tool_name
from mcp_acp_agent.state import Phase


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    async def chat(self, messages, tools, *, tool_choice="auto"):
        self.seen.append(([dict(m) for m in messages], tool_choice))
        return self.replies.pop(0)

    async def stream(self, messages):
        yield "streamed answer"


class FakeMCP:
    def __init__(self, result=None, tools=True):
        self.result = result or ToolResult(True, "42")
        self.tools = tools
        self.calls = []

    def tools_for_llm(self):
        if not self.tools:
            return []
        return [
            {
                "type": "function",
                "function": {
                    "name": "srv__echo",
                    "description": "echo",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

    def tool_info(self, name):
        return ToolInfo("srv", "echo", name, "echo", {})

    def requires_permission(self, name):
        return False

    @property
    def errors(self):
        return []

    async def call_tool(self, name, arguments, progress_callback=None):
        self.calls.append((name, arguments))
        return self.result


def settings(**kwargs):
    return Settings(_env_file=None, llm_api_key="test", **kwargs)


def test_tool_then_answer():
    llm = FakeLLM(
        [
            Reply(None, [ToolCall("c1", "srv__echo", {"q": "x"}, '{"q":"x"}')]),
            Reply("Ответ: 42", []),
            Reply("GROUNDED", []),
        ]
    )
    mcp = FakeMCP()
    runner = AgentRunner(llm, mcp, settings())
    result = asyncio.run(runner.run("Сколько?"))
    assert result.phase is Phase.DONE
    assert result.answer == "Ответ: 42"
    assert mcp.calls == [("srv__echo", {"q": "x"})]
    assert llm.seen[0][1] == "required"


def test_no_tools_means_no_data():
    llm = FakeLLM([])
    runner = AgentRunner(llm, FakeMCP(tools=False), settings())
    result = asyncio.run(runner.run("Что?"))
    assert result.phase is Phase.NO_DATA
    assert "Нет доступных" in result.answer


def test_no_evidence_means_no_data():
    llm = FakeLLM(
        [
            Reply(None, [ToolCall("c1", "srv__echo", {}, "{}")]),
            Reply("Я знаю из памяти", []),
        ]
    )
    runner = AgentRunner(llm, FakeMCP(ToolResult(True, "")), settings())
    result = asyncio.run(runner.run("Что?"))
    assert result.phase is Phase.NO_DATA


def test_history_is_passed_to_llm():
    history = [
        {"role": "user", "content": "prev question"},
        {"role": "assistant", "content": "prev answer"},
    ]
    llm = FakeLLM(
        [
            Reply(None, [ToolCall("c1", "srv__echo", {}, "{}")]),
            Reply("ok", []),
            Reply("GROUNDED", []),
        ]
    )
    runner = AgentRunner(llm, FakeMCP(), settings())
    asyncio.run(runner.run("new question", history=history))
    messages = llm.seen[0][0]
    contents = [m["content"] for m in messages]
    assert "prev question" in contents
    assert "prev answer" in contents
    assert "new question" in contents


def test_mcp_config_aliases():
    config = McpConfig.model_validate(
        {
            "mcpServers": {
                "x": {
                    "command": "echo",
                    "allowedTools": ["a"],
                    "requiresPermission": True,
                }
            }
        }
    )
    assert config.servers["x"].allowed_tools == {"a"}
    assert config.servers["x"].requires_permission is True


def test_tool_name_is_openai_safe():
    name = make_tool_name("my server", "very/long tool name " + "x" * 100)
    assert len(name) <= 64
    assert all(ch.isalnum() or ch in "_-" for ch in name)


def test_verifier_rejects_ungrounded_and_repairs():
    llm = FakeLLM(
        [
            Reply(None, [ToolCall("c1", "srv__echo", {}, "{}")]),
            Reply("Неподтверждённое утверждение", []),
            Reply("NOT_GROUNDED: утверждение не найдено в данных", []),
            Reply("Исправленный ответ: 42", []),
            Reply("GROUNDED", []),
        ]
    )
    runner = AgentRunner(llm, FakeMCP(), settings(agent_verify_max_retries=1))
    result = asyncio.run(runner.run("Сколько?"))
    assert result.phase is Phase.DONE
    assert result.answer == "Исправленный ответ: 42"


def test_verifier_failure_returns_no_data():
    llm = FakeLLM(
        [
            Reply(None, [ToolCall("c1", "srv__echo", {}, "{}")]),
            Reply("Плохой ответ", []),
            Reply("NOT_GROUNDED: нет данных", []),
            Reply("Ещё плохой ответ", []),
            Reply("NOT_GROUNDED: снова нет данных", []),
        ]
    )
    runner = AgentRunner(llm, FakeMCP(), settings(agent_verify_max_retries=1))
    result = asyncio.run(runner.run("Сколько?"))
    assert result.phase is Phase.NO_DATA
    assert "не подтверждён" in result.answer


def test_prior_evidence_is_added_to_context():
    llm = FakeLLM(
        [
            Reply(None, [ToolCall("c1", "srv__echo", {}, "{}")]),
            Reply("ok", []),
            Reply("GROUNDED", []),
        ]
    )
    runner = AgentRunner(llm, FakeMCP(), settings())
    asyncio.run(
        runner.run(
            "А подробнее?",
            prior_evidence=[{"tool": "srv.echo", "result": "ранее найденное значение"}],
        )
    )
    first_messages, _ = llm.seen[0]
    text = "\n".join(str(m.get("content", "")) for m in first_messages)
    assert "ранее найденное значение" in text
    assert "Ранее подтверждённые данные" in text


def test_prior_evidence_answers_without_tools():
    llm = FakeLLM(
        [
            Reply("Ответ по прошлым данным", []),
            Reply("GROUNDED", []),
        ]
    )
    runner = AgentRunner(llm, FakeMCP(tools=False), settings())
    result = asyncio.run(
        runner.run(
            "Уточни прошлый ответ",
            prior_evidence=[{"tool": "srv.echo", "result": "42"}],
        )
    )
    assert result.phase is Phase.DONE
    assert result.answer == "Ответ по прошлым данным"


def test_prior_evidence_uses_auto_tool_choice():
    llm = FakeLLM(
        [
            Reply("Ответ по прошлым данным", []),
            Reply("GROUNDED", []),
        ]
    )
    runner = AgentRunner(llm, FakeMCP(), settings())
    asyncio.run(
        runner.run(
            "Уточни",
            prior_evidence=[{"tool": "srv.echo", "result": "42"}],
        )
    )
    assert llm.seen[0][1] == "auto"


def test_verifier_requires_exact_grounded_verdict():
    llm = FakeLLM(
        [
            Reply(None, [ToolCall("c1", "srv__echo", {}, "{}")]),
            Reply("Ответ", []),
            Reply("GROUNDED because I think so", []),
            Reply("Исправленный ответ", []),
            Reply("GROUNDED", []),
        ]
    )
    runner = AgentRunner(llm, FakeMCP(), settings(agent_verify_max_retries=1))
    result = asyncio.run(runner.run("Сколько?"))
    assert result.phase is Phase.DONE
    assert result.answer == "Исправленный ответ"
