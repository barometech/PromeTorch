# OpenCode как эталон в сравнении: установка и запуск без человека

Состояние на 29.12.2026, по отчёту агента-исследователя (документация и код тега v2.7.0). Метки: [Д] —
документация, [К] — код, [?] — догадка. Агент сам OpenCode не запускал; что подтверждено запуском у нас —
помечено «проверено».

## Главное

- OpenCode теперь v2: последний релиз v2.7.0 (29.12.2026). Пакет `opencode-ai` остановился на 1.19.6,
  v2 ставится как `@opencode/cli`. Рецепты для v1 (`permission`, `bash`, `task`, `prune`) к v2 не подходят.
- На этой машине уже стоит OpenCode 1.2.27 (глобальный npm) со своими настройками и базой на 138 МБ. v2 по
  умолчанию берёт те же папки, поэтому прогон изолируется переменными `XDG_*`.

## Установка

- WSL не нужна: есть сборка для Windows x64 [Д].
- Отдельная папка: `npm install --prefix <папка> @opencode/cli@2.7.0` либо zip из релиза. Размер около 277 МБ.

## Запуск без человека

Одна задача [Д, К]:

    opencode run --standalone --auto --format json --model proxy/ds --title t1 "задача"

- `--standalone` поднимает частный сервер; без него `run` подключится к фоновой службе, если она запущена.
- Строки JSON: `step_start`, `step_finish`, `text`, `reasoning`, `tool_use`, `retry`, `error`. При ошибке код выхода 1.
- На вопросы модели `run` не отвечает, а отменяет их. Есть `--session ID` и `--continue` для следующей реплики.

Сервер для диалога из нескольких реплик: `opencode serve --port 4096`, Basic-авторизация (логин `opencode`,
пароль из `OPENCODE_PASSWORD`) [Д, К]:

| Действие | Запрос |
|---|---|
| Создать сессию | `POST /api/session` `{"title","agent":"build","model":{"providerID","id"},"location":{"directory"}}` |
| Сообщение | `POST /api/session/{id}/prompt` `{"text"}` (возврат сразу) |
| Дождаться | `POST /api/experimental/session/{id}/wait` |
| События (SSE) | `GET /api/event` |
| Разрешение | событие `permission.asked` → `POST /api/session/{id}/permission/{reqID}/reply` `{"decision":"once"}` |
| Вопрос модели | событие `form.created` → `POST /api/session/{id}/form/{formID}/reply` |
| Прервать | `POST /api/session/{id}/interrupt` |
| Ответы | `GET /api/session/{id}/message` |

## Свой провайдер (через наш счётчик)

    {
      "$schema": "https://opencode.ai/config.json",
      "model": "proxy/ds",
      "providers": { "proxy": {
        "package": "@opencode/ai/providers/openai-compatible",
        "settings": { "baseURL": "http://127.0.0.1:PORT/u/<источник>/<метка>/v1", "apiKey": "dummy" },
        "models": { "ds": {
          "modelID": "deepseek/deepseek-v4.1-flash-1214",
          "capabilities": { "tools": true, "input": ["text"], "output": ["text"] },
          "limit": { "context": 1048576, "output": 65536 }
        }}
      }},
      "permissions": [ { "action": "*", "resource": "*", "effect": "allow" } ],
      "snapshots": false
    }

- Адрес у встроенного `openrouter` не подменять: заголовок сессии тогда может уйти на другую модель [К].
  У своего провайдера с одной моделью такого нет.
- По умолчанию разрешено всё, кроме чтения `.env`; `--auto` одобряет всё, что не запрещено явно [Д, К].

## Счётчики

- Шаг: `step_finish.part.tokens` = `{input, output, reasoning, cache:{read, write}}` и `cost` [К].
- `run --format json` печатает шаги только главной сессии: субагентов, заголовок и сжатие там не видно.
  Эталон расхода — наш счётчик.

## Устройство агента (для равных условий)

- Агенты: `build` (основной), `plan`, субагенты `general` и `explore`, скрытые `title`, `compaction`.
- Субагенты: инструмент `subagent`, всегда в фоне, вложенность 1, модель родителя.
- Заголовок: один дополнительный запрос на новую сессию без названия. Со своим названием (`--title`) его нет.
- Сжатие: порог — свободно остаётся 15% окна, но не меньше 16 тысяч. При окне 1 048 576 сжатия на обычных
  задачах не будет. Чтобы сравнить сжатие, обеим обвязкам задаётся одинаковый меньший `limit.context`.
- Повторы: до 10 при сбоях, до 3 при таймаутах; в счётчике видны как отдельные запросы.
- Системный промпт для DeepSeek: общий короткий (около 1,1 КБ) плюс подсказки по инструментам и окружение.
- Чужие инструкции: без AGENTS.md он читает `CLAUDE.md`, включая `~/.claude/CLAUDE.md`. Отключается
  переменной `OPENCODE_DISABLE_CLAUDE_CODE=1` — иначе в промпт попадут личные правила пользователя.

## Известные проблемы

- [#71450](https://github.com/anomalyco/opencode/issues/71450): DeepSeek V4.1 Flash, Windows, повторяющийся 400 в длинных сессиях v2.5.1; закрыт.
- [#54861](https://github.com/anomalyco/opencode/issues/54861): V4.1 Flash прячет ответ в reasoning; открыт.
- [#59110](https://github.com/anomalyco/opencode/issues/59110): reasoning съедает бюджет сводки, сжатие падает; открыт.
- [#76955](https://github.com/anomalyco/opencode/issues/76955): на Windows 10 сервер молча завершается при ошибках доступа к папкам; открыт.
- Оболочки на Windows перебираются в порядке pwsh, powershell, Git Bash, cmd; для равенства задаётся ключ `shell`.

## Рецепт

1. `npm install --prefix <папка> @opencode/cli@2.7.0`
2. Изоляция: `XDG_DATA_HOME`, `XDG_CONFIG_HOME`, `XDG_STATE_HOME`, `XDG_CACHE_HOME` — в свои папки.
3. `OPENCODE_DISABLE_CLAUDE_CODE=1`, `OPENCODE_DISABLE_AUTOUPDATE=1`.
4. Конфиг — в `<XDG_CONFIG_HOME>/opencode/opencode.json`.
5. Запустить счётчик.
6. Перейти в чистую копию задачи вне папок с чужими AGENTS.md и CLAUDE.md.
7. `opencode run --standalone --auto --format json --model proxy/ds --title t1 "задача" > out.jsonl`
8. Проверить код выхода и сверить токены со счётчиком.
