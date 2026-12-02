# CF Hub — Cloudflare-секреты для любого репо

Секреты `CLOUDFLARE_API_TOKEN` и `CLOUDFLARE_ACCOUNT_ID` живут только здесь.
Другие репозитории не нужно трогать, чтобы использовать Cloudflare.

## Способ 1 — CF Hub (ничего не добавляем в целевое репо)

Для публичных репозиториев: Actions → **CF Hub (Cloudflare ops for any repo)** → Run workflow.

| Режим | Что делает | Ключевые inputs |
|---|---|---|
| `doctor` | Проверяет токен, аккаунт и список воркеров | — |
| `pages` | Деплоит папку любого публичного репо в CF Pages | `repo`, `ref`, `source_dir`, `project_name` |
| `workers` | Деплоит Worker (EdgeTunnel и любые worker.js) | `project_name`, `source_dir`, `custom_subdomain` |

Пример: панели `pseudo-opt-bot` → mode `pages`, repo `palcikia-crypto/pseudo-opt-bot`,
source_dir `panel`, project_name `pseudo-opt-panel`.

## Способ 2 — Reusable workflows (для репо со своими секретами)

Если репо хочет деплоиться само по push, добавь в него те же 2 секрета и вызови:

```yaml
jobs:
  deploy:
    uses: palcikia-crypto/aegis-lab/.github/workflows/cloudflare-pages.yml@main
    with:
      directory: docs
      project_name: my-project
    secrets: inherit
```

Для Workers — `cloudflare-reusable-deploy.yml@main` (inputs: project_name, source_dir,
custom_subdomain, kv_namespace_name, uuid, proxyip).

## Ограничения

- Способ 1 работает только с **публичными** репо (токен Actions этого репо не читает чужие приватные).
- Секреты никогда не попадают в логи — GitHub маскирует их автоматически.
- Токен общий для всех проектов: права у него широкие, менять/ротировать только согласованным решением.