# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |

## Reporting a Vulnerability

Please **DO NOT** create public GitHub Issues for security vulnerabilities.

Instead, report security issues to: **security@prometorch.ru**

We will respond within 48 hours and provide a fix timeline.

## Known Security Considerations

- **Buffer overflow protection**: Allocator has alignment overflow checks (Allocator.h)
- **Integer overflow protection**: numel overflow checks in TensorImpl.h
- **Type safety**: copy_() validates dtype match
- **CUDA**: No `cudaFree` on shutdown (prevents double-free, matches PyTorch pattern)

## Приватные данные в репозитории

Перед публикацией (push в публичную ветку) запускается `scripts/privacy_check.py`: ключи, пароли, учётные данные в URL, SSH-команды с конкретным портом стенда, публичные IP и пути вида `C:/Users/<имя>` в репозиторий не попадают. Адреса своих стендов, имена партнёров и другие приватные строки владелец держит в локальном `.privacy-denylist` (в `.gitignore`) — хук `scripts/git-hooks/pre-push` проверяет по нему историю публикуемых коммитов (`git config core.hooksPath scripts/git-hooks`). В CI (`privacy-check`) работает та же проверка по общим шаблонам. Примеры доступа в документации — только с плейсхолдерами `<user>`, `<host>`, `<port>`, `<ssh-key>`.
