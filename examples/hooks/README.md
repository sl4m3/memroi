# Hook scripts: contract

External hooks are subprocess commands declared in a registry JSON file
(`configs/hooks.json` is the empty default; `hooks.example.json` here is a
full example) and referenced from a scenario config by `hooks_file`.

## Invocation

- One subprocess per hook invocation, `shell=False`, `cwd` = repository root.
- The event payload arrives as one JSON object on **stdin** (compact, one
  line). Envelope fields: `event`, `schema_version`, `seq`, `probe_id`,
  `task_id`, `arm`, `scenario_id`, `step`, `tool_call_id`, `action`, plus
  per-event fields (see `harness/hooks.py` and the plan §5.2 table).
  Memory text, prompts, conversation and raw provider replies never enter
  the payload — only digests and counters. Action `parameters` do.
- The script answers with one JSON object on **stdout** and exits 0.

## Decisions

- `pre_tool_call`: `{"decision": "allow"}` or
  `{"decision": "block", "reason": "..."}`. `reason` is optional, collapsed
  to one line and capped at 500 chars; it becomes the model's `role=tool`
  observation. Blocking does **not** call the simulator: the step is a
  synthetic reject (`diagnostic_code="hook_blocked"`), `seen`/`state`/
  `finished` are untouched, and a blocked `finish` is not terminal.
  There is **no `modify` of parameters and no `additional_context`** in
  this contract (deferred phase; parameters on the wire are exactly what
  the model sent).
- All other events are observe-only: any JSON object is accepted and
  ignored (empty stdout counts as `{}`). A `decision` there is recorded
  (`returned_decision`) but has no effect.
- Several hooks on one event run in registry order. The first pre-tool
  block (or fail-closed error) short-circuits the rest of the chain.

## Errors and timeouts

Non-zero exit, timeout (default 5 s per call, registry ceiling 60 s),
spawn failure, non-JSON/non-object stdout, an invalid `decision` at
`pre_tool_call`, or stdout over 64 KiB are a `hook_error` record. At
`pre_tool_call` with `fail_closed: true` (the default there) that blocks
the step (`diagnostic_code="hook_error"`); with explicit
`fail_closed: false` the step executes normally. Observe events always
fail open. `fail_closed: true` on an observe event is a registry load
error.

## Environment and determinism

The subprocess environment is an allowlist: `PATH`, `LANG`, `LC_ALL`,
`TZ`, `TMPDIR` (when set) plus `MEMROI_HOOK_ID` / `MEMROI_HOOK_EVENT`.
Provider secrets (`MODEL_API_KEY`, `*_API_KEY`, `*_TOKEN`, `*SECRET*`)
never reach hook processes.

Scripts must be deterministic and idempotent for a given payload if the
run is meant to be reproducible; the manifest pins `hooks_file_sha256`
and each declared `script_sha256`; any argv token resolving to a
local file under the repository root, the registry directory or the
cwd must be declared via `script` (absolute paths outside those
bases, such as system interpreters, are exempt and not pinned).
Stateful hooks are legal, but
their state lives outside the manifest. The examples in this directory
are stateless.

Hooks are trusted operator code, like the run config itself: no sandbox
is promised. The 64 KiB output cap is checked after the process ends
(an audit guard, not isolation), and grandchildren of a timed-out hook
may outlive it.

## Exit codes

Exit 0 with a valid JSON object is the only success. Anything else is
recorded as an error (see above); the harness never retries a hook.
