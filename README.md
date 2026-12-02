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
| `mcp.py` | официальный `mcp` SDK: tools, list_changed, progress, structured content, roots, sampling, transports |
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
AGENT_MAX_TOOL_RESULT_CHARS=8000
AGENT_MAX_EVIDENCE_CHARS=16000
AGENT_INCLUDE_STRUCTURED_CONTENT=true
AGENT_HISTORY_MESSAGES=20
AGENT_EVIDENCE_TURNS=6
AGENT_EVIDENCE_CHARS=1000
AGENT_VERIFY_ANSWERS=true
AGENT_VERIFY_MAX_RETRIES=1
MCP_ROOTS=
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
- `false` — не подтверждать (явное решение оператора доверять серверу);
- не указано — подтверждать **каждый** инструмент. MCP-аннотации (`readOnlyHint`) не считаются доверенными.

`allowedTools`:

- поле не указано — разрешены все инструменты сервера;
- `[]` — запрещены все инструменты;
- список — разрешены только перечисленные.

В `mcp.json.example` стоит `requiresPermission: false` только потому, что `allowedTools` ограничен read-only инструментами. Для неизвестных серверов оставляйте подтверждения включёнными.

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

SSE-сервер:

```json
{
  "mcpServers": {
    "legacy": {
      "url": "https://mcp.example.com/sse",
      "transport": "sse",
      "requiresPermission": true
    }
  }
}
```

На Windows для stdio-серверов на Node может понадобиться `"command": "npx.cmd"`.

## MCP tools-only: что поддержано

- `tools/list` с пагинацией и автообновлением по `notifications/tools/list_changed`;
- `tools/call` с progress notifications и отменой;
- текст, image, audio, resource, resource_link и `structuredContent`;
- валидация `structuredContent` по `outputSchema` (средствами официального SDK);
- tool annotations (`readOnlyHint` и т.д.) сохраняются, но не используются для автоматического разрешения;
- `roots/list` из `MCP_ROOTS` / текущей директории / ACP `cwd`;
- `sampling/createMessage` через LLM API;
- `elicitation/create` — по умолчанию явный `decline`, если не передан свой обработчик;
- logging notifications;
- stdio, Streamable HTTP и SSE;
- при `execution.taskSupport == "required"` вызов отклоняется с понятной ошибкой: task-augmented tools не входят в tools-only scope.

Ресурсы и prompts как отдельные MCP-возможности не используются: сервер должен быть tools-only.
Интерактивный OAuth не реализован; для HTTP/SSE используйте статические `headers` (например, Bearer token).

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
| Новый диалог | `session/new` | создаёт сессию и сохраняет MCP-серверы из ACP |
| Продолжение | `session/prompt` | история + evidence предыдущих ходов + новый вопрос; MCP-серверы из ACP подключаются на этот prompt |
| Загрузка старого диалога | `session/load` | читает историю из SQLite и проигрывает её клиенту |
| Возобновление | `session/resume` | подключает сессию без replay |
| Ветка | `session/fork` | копирует историю и evidence в новую сессию |
| Список | `session/list` | список сохранённых сессий |
| Удаление | `session/delete` | удаляет сессию |
| Отмена | `session/cancel` | отменяет текущий `prompt` |

MCP-серверы можно передать двумя способами:

1. глобально в `mcp.json` — живут весь процесс;
2. в `session/new` / `session/load` / `session/resume` / `session/fork` через `mcpServers` — подключаются на время конкретного `prompt` и закрываются после него.

Корни (`roots/list`) для сессионного сервера формируются из `cwd` и `additional_directories` ACP-сессии.

Такой lifecycle не разделяет anyio-контексты между задачами ACP-обработчиков. Цена — повторный запуск сессионных MCP-серверов на каждый ход; для тяжёлых серверов лучше использовать `mcp.json`.
Поддерживаются stdio, Streamable HTTP и SSE. `AcpMcpServer` (MCP поверх ACP) пока не поддерживается.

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

Evidence обрезается (`AGENT_EVIDENCE_TURNS`, `AGENT_EVIDENCE_CHARS`) и передаётся в следующие ходы. Если для уточнения не нужен новый вызов инструмента, агент может ответить по уже сохранённому evidence; новые MCP-вызовы при этом не обязательны.

## Гарантия «только по инструментам»

1. Первый `SELECT_TOOLS` идёт с `tool_choice="required"`, если нет evidence и `AGENT_REQUIRE_TOOL_USE=true`.
2. Если модель ответила без вызова инструментов и evidence текущего и прошлых ходов пуст → `NO_DATA`; ответ из памяти модели не принимается.
3. `GROUND` пропускает к ответу только успешные непустые результаты MCP или сохранённый evidence прошлых ходов.
4. `ANSWER` получает вопрос, evidence текущего хода и evidence прошлых ходов.
5. `VERIFY` отдельным LLM-вызовом проверяет, что каждое утверждение ответа подтверждено evidence.
6. Вердикт проверяющего должен быть **ровно** `GROUNDED` (или `NOT_GROUNDED: ...`). Любой другой текст считается неоднозначным.
7. Если `VERIFY` не подтвердил ответ — одна попытка исправления; затем `NO_DATA`.
8. Ошибка или неоднозначный вердикт проверяющего трактуются как неподтверждённый ответ.

Проверку можно отключить: `AGENT_VERIFY_ANSWERS=false`. Это снижает стоимость, но и снижает гарантии.

## Безопасность

- `allowedTools` — белый список инструментов; пустой список запрещает всё, отсутствие поля разрешает всё.
- `requiresPermission` по умолчанию требует подтверждения для **каждого** инструмента.
- MCP-аннотации `readOnlyHint`/`destructiveHint` не используются для автоматического разрешения: они приходят от сервера и не считаются доверенными.
- `requiresPermission: false` — явное решение доверять конкретному серверу.
- `AGENT_REQUIRE_PERMISSION=true` — подтверждать все вызовы, включая серверы с `requiresPermission: false`.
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

- FSM: инструменты, отсутствие данных, история, prior evidence без новых вызовов, verify + repair, строгий вердикт;
- ACP: новый диалог, продолжение, replay, изоляция сессий, закрытие MCP при `aclose`;
- ACP MCP-серверы: конвертация stdio/HTTP/SSE и подключение на сессию;
- SQLite: сохранение evidence, миграция старой схемы;
- MCP: реальный stdio-сервер, пустой `allowedTools`, политика подтверждений;
- MCP tools-only: structured output, progress, list_changed, roots, sampling, все content-блоки;
- реальный MCP stdio-сервер: `list_tools`, `call_tool` и полный цикл агента.

## Ограничения

- Финальный ответ генерируется целиком, проверяется и только затем отправляется чанками в ACP; токен-стриминга нет.
- `VERIFY` добавляет ещё один LLM-вызов и остаётся LLM-эвристикой: он снижает риск, но не является формальным доказательством.
- MCP-серверы из ACP поднимаются на каждый `prompt`; для тяжёлых серверов используйте `mcp.json`.
- SSE-транспорт реализован через официальный `sse_client`, но live-тест SSE не автоматизирован.
- `AcpMcpServer` (MCP поверх ACP) не поддерживается.
- Интерактивный OAuth для HTTP/SSE не реализован; используйте статические `headers`.
- `sampling/createMessage` не поддерживает sampling с MCP tools; только текстовые/изображения-сообщения без tools.
- `elicitation/create` по умолчанию отклоняется; кастомный обработчик можно передать в `MCPManager`.
- Tools с `execution.taskSupport == "required"` отклоняются: task-augmented execution вне tools-only scope.
- Ресурсы и prompts MCP не используются.
- История хранит только текст `user`/`assistant`; evidence хранится отдельно в сокращённом виде.
- Один процесс, SQLite, без распределённых сессий.

## Что удалено из corp-search

- LangGraph/LangChain, `graph/`, `agents/`, `operations/`, `model/context/`
- доменные агенты (книги, акты), SQLAlchemy, PostgreSQL, FAISS, Transformers
- самописные реестры, контексты, `AgentResult` с десятками полей
- 121 `.pyc`, мёртвые тесты, «магические» fallback'и

Осталась одна идея: «инструменты дают данные — агент отвечает только по ним».
