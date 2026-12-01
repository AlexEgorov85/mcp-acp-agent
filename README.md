# mcp-acp-agent

Минимальный универсальный агент: **OpenAI-совместимый LLM + MCP-инструменты + Agent Client Protocol (ACP)**.

Без LangGraph, без мультиагентности, без БД предметной области. Только то, что нужно:
LLM выбирает MCP-инструменты, FSM контролирует цикл, ответ строится только по результатам инструментов.

## Идея

```
INIT
  ↓
SELECT_TOOLS  ←──────────────────┐
  ↓ (есть tool_calls)            │
EXECUTE_TOOLS                    │
  ↓                              │
OBSERVE ────(нужны ещё тулы)─────┘
  ↓ (лимит шагов)
GROUND
  ├─(нет evidence)──→ NO_DATA
  ↓
ANSWER
  ↓
DONE

любое состояние → ERROR / CANCELLED
```

Почему FSM, а не «чистый» ReAct и не LangGraph:

- явные состояния и переходы → понятно, где агент и почему;
- меньше LLM-вызовов (2–4 вместо 6–10);
- `GROUND` — детерминированная проверка «есть ли данные из инструментов»;
- не нужны чекпоинты, графы и мультиагентные handoff'ы;
- ACP-обновления (`tool_call`, `agent_message_chunk`) естественно ложатся на состояния.

LLM по-прежнему выбирает инструменты через нативный tool calling. FSM лишь ограничивает цикл, лимиты и момент ответа.

## Модули

| Модуль | Ответственность | Своего кода |
|---|---|---|
| `config.py` | env-настройки + `mcp.json` через pydantic | ~80 строк |
| `mcp.py` | обёртка официального `mcp` SDK | ~180 строк |
| `llm.py` | обёртка `openai.AsyncOpenAI` | ~90 строк |
| `fsm.py` | сам FSM: select/execute/observe/ground/answer | ~220 строк |
| `state.py` | состояние, события, `RunResult` | ~90 строк |
| `sessions.py` | SQLite-история диалогов | ~120 строк |
| `acp.py` | адаптер официального `agent-client-protocol` | ~230 строк |
| `cli.py` | CLI и запуск ACP | ~130 строк |

Всё остальное — официальные библиотеки: `mcp`, `agent-client-protocol`, `openai`, `pydantic`, `pydantic-settings`.

## Установка

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -e .
cp .env.example .env
cp mcp.json.example mcp.json
```

Зависимости: `openai`, `mcp`, `agent-client-protocol`, `pydantic`, `pydantic-settings`.

## Настройка

`.env`:

```env
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini
```

Для локального vLLM/Ollama/LM Studio:

```env
LLM_BASE_URL=http://localhost:8000/v1
LLM_API_KEY=not-needed
LLM_MODEL=your-model
```

`mcp.json` — стандартный формат MCP:

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "."],
      "allowedTools": ["read_text_file", "list_directory", "search_files"],
      "timeout": 30
    }
  }
}
```

HTTP-сервер:

```json
{
  "mcpServers": {
    "corp": {
      "url": "https://mcp.example.com/mcp",
      "headers": {"Authorization": "Bearer ..."},
      "requiresPermission": true
    }
  }
}
```

На Windows для stdio-серверов на Node может понадобиться `"command": "npx.cmd"`.

## CLI

```bash
# новый диалог
python -m mcp_acp_agent "Сколько строк в README?"

# продолжить диалог
python -m mcp_acp_agent --session <session_id> "А какие там разделы?"

# передать готовую историю
python -m mcp_acp_agent --history history.example.json "Новый вопрос"

# посмотреть инструменты и сессии
python -m mcp_acp_agent --list-tools
python -m mcp_acp_agent --list-sessions

# ACP-сервер для Zed
python -m mcp_acp_agent --acp
```

`--history` — JSON-массив:

```json
[
  {"role": "user", "content": "Прочитай README"},
  {"role": "assistant", "content": "В README описаны..."}
]
```

## ACP: сценарии

`acp.py` реализует официальный интерфейс `acp.Agent`:

| Сценарий | ACP-метод | Поведение |
|---|---|---|
| Новый диалог | `session/new` | создаёт сессию с пустой историей |
| Продолжение | `session/prompt` | берёт историю сессии + новый вопрос |
| Загрузка старого диалога | `session/load` | читает историю из SQLite и проигрывает её клиенту (`user_message_chunk`, `agent_message_chunk`) |
| Возобновление | `session/resume` | подключает сессию без replay |
| Ветка | `session/fork` | копирует историю в новую сессию |
| Список | `session/list` | список сохранённых сессий |
| Удаление | `session/delete` | удаляет сессию из SQLite |
| Отмена | `session/cancel` | отменяет текущий `prompt` |

История хранится в `sessions.db` (SQLite), по умолчанию — в текущей директории.

### Zed

```json
{
  "agent_servers": {
    "MCP Agent": {
      "type": "custom",
      "command": "python",
      "args": ["-m", "mcp_acp_agent", "--acp"],
      "env": {
        "LLM_BASE_URL": "https://api.openai.com/v1",
        "LLM_API_KEY": "sk-...",
        "LLM_MODEL": "gpt-4o-mini",
        "MCP_CONFIG": "C:\\path\\to\\mcp.json",
        "SESSION_DB": "C:\\path\\to\\sessions.db"
      }
    }
  }
}
```

## Как передаётся диалог в LLM

На каждый `session/prompt`:

```python
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    *session.history,                  # предыдущие user/assistant
    {"role": "user", "content": new_question},
]
```

После ответа в историю добавляются только `user` и финальный `assistant` (без tool-сообщений — они не нужны для следующего хода). История обрезается до `AGENT_HISTORY_MESSAGES`.

## Гарантия «только по инструментам»

1. Первый `SELECT_TOOLS` идёт с `tool_choice="required"` (если есть инструменты и `AGENT_REQUIRE_TOOL_USE=true`).
2. Если модель ответила без вызова инструментов и evidence пуст → `NO_DATA`, ответ из памяти модели не принимается.
3. `GROUND` пропускает к ответу только успешные непустые результаты MCP.
4. `ANSWER` получает только вопрос и evidence; внешние знания запрещены промптом.
5. Результаты инструментов обрезаются (`AGENT_MAX_TOOL_RESULT_CHARS`, `AGENT_MAX_EVIDENCE_CHARS`).

## Безопасность

- `allowedTools` — белый список инструментов на сервер.
- `requiresPermission` — ACP запросит разрешение перед вызовом.
- `AGENT_REQUIRE_PERMISSION=true` — запрашивать разрешение для всех инструментов.
- Ответы инструментов ограничены по размеру.
- Секреты — только в `.env`, не в `mcp.json`.
- ACP пишет протокол в stdout; логи — в stderr.

## Тесты

```bash
pytest
```

Тесты не требуют сети и реальных MCP-серверов: LLM и MCP подменяются фейками.

## Что удалено из corp-search

- LangGraph/LangChain, `graph/`, `agents/`, `operations/`, `model/context/`
- доменные агенты (книги, акты), SQLAlchemy, PostgreSQL, FAISS, Transformers
- самописные реестры, контексты, `AgentResult` с десятками полей
- 121 `.pyc`, мёртвые тесты, «Магические» fallback'и

Осталась одна идея: «инструменты дают данные — агент отвечает только по ним».
