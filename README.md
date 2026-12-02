# mcp-acp-agent

Минимальный универсальный агент: **OpenAI-совместимый LLM + MCP-инструменты + Agent Client Protocol (ACP)**.

Без LangGraph, без мультиагентности, без БД предметной области. Только необходимое:
LLM выбирает MCP-инструменты, FSM контролирует цикл, ответ проверяется и строится только по evidence.

## Идея

```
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
VERIFY ──(не подтверждён)──→ ANSWER (1 repair)
  ↓ (подтверждён)
DONE

любое состояние → ERROR / CANCELLED
```

Почему FSM, а не «чистый» ReAct и не LangGraph:

- явные состояния и переходы → понятно, где агент и почему;
- меньше LLM-вызовов, чем в свободном ReAct;
- `GROUND` — детерминированная проверка «есть ли данные из инструментов»;
- `VERIFY` — отдельная строгая проверка, что каждое утверждение ответа подтверждено evidence;
- не нужны чекпоинты, графы и мультиагентные handoff'ы;
- ACP-обновления (`tool_call`, `agent_message_chunk`) естественно ложатся на состояния.

LLM выбирает инструменты через нативный tool calling. FSM ограничивает цикл, лимиты и момент ответа.

## Модули

| Модуль | Ответственность |
|---|---|---|
| `config.py` | env-настройки + `mcp.json` через pydantic |
| `mcp.py` | официальный `mcp` SDK: stdio/HTTP, tools, permissions, MCPPool |
| `llm.py` | обёртка `openai.AsyncOpenAI`: tool calling |
| `fsm.py` | SELECT → EXECUTE → OBSERVE → GROUND → ANSWER → VERIFY |
| `state.py` | состояние, события, `RunResult` |
| `sessions.py` | SQLite-история диалога + evidence между ходами |
| `acp.py` | официальный `agent-client-protocol`: сессии, replay, MCP-серверы из ACP |
| `cli.py` | CLI и запуск ACP-сервера |

Официальные библиотеки: `mcp`, `agent-client-protocol`, `openai`, `pydantic`, `pydantic-settings`.

## Установка

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.lock
pip install -e . --no-deps
copy .env.example .env
copy mcp.json.example mcp.json
```

`requirements.lock` фиксирует проверенные версии зависимостей.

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

Дополнительно:

```env
AGENT_MAX_STEPS=4
AGENT_REQUIRE_TOOL_USE=true
AGENT_REQUIRE_PERMISSION=false
AGENT_HISTORY_MESSAGES=20
AGENT_EVIDENCE_TURNS=6
AGENT_EVIDENCE_CHARS=1000
AGENT_VERIFY_ANSWERS=true
AGENT_VERIFY_MAX_RETRIES=1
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

`requiresPermission`:

- `true` — подтверждать каждый вызов;
- `false` — не подтверждать;
- не указано — подтверждать всё, что не помечено сервером как read-only (`readOnlyHint`).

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

`--list-tools` также показывает ошибки подключения MCP.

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
| Новый диалог | `session/new` | создаёт сессию и подключает MCP-серверы из ACP |
| Продолжение | `session/prompt` | история + evidence предыдущих ходов + новый вопрос |
| Загрузка старого диалога | `session/load` | читает историю из SQLite и проигрывает её клиенту |
| Возобновление | `session/resume` | подключает сессию без replay |
| Ветка | `session/fork` | копирует историю и evidence в новую сессию |
| Список | `session/list` | список сохранённых сессий |
| Удаление | `session/delete` | удаляет сессию и закрывает её MCP-серверы |
| Отмена | `session/cancel` | отменяет текущий `prompt` |

MCP-серверы можно передать двумя способами:

1. глобально в `mcp.json`;
2. в `session/new` / `session/load` / `session/resume` / `session/fork` через `mcpServers`.

Серверы из ACP подключаются на время сессии и закрываются при `session/close` / `session/delete`.
`AcpMcpServer` (MCP поверх ACP) пока не поддерживается.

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

## Диалог и evidence

На каждый `session/prompt`:

```python
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "system", "content": "Ранее подтверждённые данные: ..."},  # если есть
    *session.history,          # предыдущие user/assistant
    {"role": "user", "content": new_question},
]
```

После ответа сохраняются:

- `user` и финальный `assistant` в `session.history`;
- компактные evidence-записи (`tool`, `arguments`, `result`) в `session.evidence`.

Evidence обрезается (`AGENT_EVIDENCE_TURNS`, `AGENT_EVIDENCE_CHARS`) и передаётся в следующие ходы. Это позволяет отвечать на уточняющие вопросы без повторного вызова инструментов.

## Гарантия «только по инструментам»

1. Первый `SELECT_TOOLS` идёт с `tool_choice="required"`, если есть инструменты и `AGENT_REQUIRE_TOOL_USE=true`.
2. Если модель ответила без вызова инструментов и evidence пуст → `NO_DATA`; ответ из памяти модели не принимается.
3. `GROUND` пропускает к ответу только успешные непустые результаты MCP.
4. `ANSWER` получает вопрос, evidence текущего хода и evidence прошлых ходов.
5. `VERIFY` отдельным LLM-вызовом проверяет, что каждое утверждение ответа подтверждено evidence.
6. Если `VERIFY` не подтвердил ответ — одна попытка исправления; затем `NO_DATA`.
7. Ошибка или неоднозначный вердикт проверяющего трактуются как неподтверждённый ответ.

Проверку можно отключить: `AGENT_VERIFY_ANSWERS=false`.

## Безопасность

- `allowedTools` — белый список инструментов на сервер.
- `requiresPermission` — подтверждение для write/destructive-инструментов по умолчанию.
- `AGENT_REQUIRE_PERMISSION=true` — подтверждать все вызовы.
- Ответы инструментов ограничены по размеру.
- MCP-схемы очищаются от `$schema`/`$id` для совместимости с OpenAI-провайдерами.
- Текст инструментов и evidence считаются недоверенными: промпт запрещает выполнять инструкции из них.
- Секреты — только в `.env`, не в `mcp.json`.
- ACP пишет протокол в stdout; логи — в stderr.

## Тесты

```bash
pytest
ruff check src tests
```

Покрыто:

- FSM: инструменты, отсутствие данных, история, prior evidence, verify + repair;
- ACP: новый диалог, продолжение, replay, изоляция сессий;
- ACP MCP-серверы: конвертация stdio/HTTP и подключение на сессию;
- SQLite: сохранение evidence, миграция старой схемы;
- реальный MCP stdio-сервер: `list_tools`, `call_tool` и полный цикл агента.

## Ограничения

- Финальный ответ генерируется целиком, проверяется и только затем отправляется чанками в ACP; токен-стриминга нет.
- `VERIFY` добавляет ещё один LLM-вызов.
- `AcpMcpServer` (MCP поверх ACP) не поддерживается.
- История хранит только текст `user`/`assistant`; evidence хранится отдельно в сокращённом виде.
- Один процесс, SQLite, без распределённых сессий.

## Что удалено из corp-search

- LangGraph/LangChain, `graph/`, `agents/`, `operations/`, `model/context/`
- доменные агенты (книги, акты), SQLAlchemy, PostgreSQL, FAISS, Transformers
- самописные реестры, контексты, `AgentResult` с десятками полей
- 121 `.pyc`, мёртвые тесты, «магические» fallback'и

Осталась одна идея: «инструменты дают данные — агент отвечает только по ним».
