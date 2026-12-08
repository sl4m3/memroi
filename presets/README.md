# Пресеты единого lifecycle-прогона

Все пресеты описаны для `tools/run_memory_lifecycle.py`. У раннера нет параметров
запуска, кроме `--config`: все пути, модели, сценарии, плечи и бюджеты заданы
внутри файла. **Один прогон всегда содержит три baseline-плеча памяти** в одном
`ExperimentSpec`, под одним и тем же агентом `cli_simulator`:

```
no_memory, sqlite_fts5, raw_history
```

Это локальные адаптеры MemROI; выделенного хоста-агента в раннере нет.

## Пресеты

- `all.json` — полный реальный корпус `data/memory-lifecycle-2026-11-22`
  (12 сценариев, 24 пробы), `concurrency: 4`, `budget_cap_usd: "1.00"`.
- `scenarios/I1.json` … `scenarios/R3.json` — по одному сценарию,
  `concurrency: 1`, `budget_cap_usd: "0.20"`. Для отладки и дешёвых прогонов.
- `calibration.json` — синтетический mini-корпус `examples/mini-15-rounds`
  (сценарий `LF`, 3 пробы), `concurrency: 1`, `budget_cap_usd: "0.10"`.
  Быстрый смоук перед полным прогоном.

Каждый файл содержит все три плеча. `budget_cap_usd` — лимит **на плечо**,
а не на весь прогон: итоговая стоимость All складывается из трёх плеч.

## Раскладка на диске

Пресеты портативные: нет абсолютных путей, `/home/`, env-подстановок и inline-
секретов. Предполагается **sibling-раскладка**:

```
<parent>/
  memroi/       # этот репозиторий
  memroi-runs/  # сюда пишутся out_dir (создаётся при запуске)
```

Подготовка:

- токен должен лежать в
  `ledgermind/ledgermind-platform/deploy/secrets/openrouter.token`
  (путь задаётся полем `openrouter_token_file` пресета);
- core, lab config, inference-токен и локальная embedding-служба раннеру не
  нужны: все три плеча — локальные baseline-адаптеры.

## Запуск

Из корня `memroi`:

```
python tools/run_memory_lifecycle.py --config presets/all.json
python tools/run_memory_lifecycle.py --config presets/scenarios/E2.json
python tools/run_memory_lifecycle.py --config presets/calibration.json
```

Других параметров нет. Чтобы продолжить прерванный прогон, скопируйте пресет
и выставьте в копии `"resume": true`; повторный запуск с теми же прочими полями
допишет тот же `out_dir`. Изменение любого другого поля приведёт к ошибке.

После прогона печатается сравнительная таблица по плечам: `passed/total`,
`actual_usd`, `key_delta_usd`. Exit code 0 только если все три bundle прошли
`verify_bundle`.

## Стоимость

Это **живые платные вызовы** через OpenRouter. baselines ~$0.23 за полный All;
`budget_cap_usd` ограничивает каждое плечо, но не отменяет плату: сначала стоит
прогнать `calibration.json` или один сценарий из `scenarios/`.
