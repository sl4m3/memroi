// Source-clock preload for the pinned codex-honcho PostToolUse hook.
//
// The plugin's `observe` verb stamps each tool summary with
// `new Date().toISOString()` (the wall clock at hook time). In real
// Codex life that is the moment the tool finished; in a replay it
// would be the benchmark run's wall clock instead of the recorded
// session time. memroi passes the recorded tool-result time in
// MEMROI_HOOK_CLOCK_MS and this preload makes the argument-less Date
// constructor and Date.now() return it. It is loaded with
// `node --import <this file>` for `observe` only: that verb makes no
// network call and only appends to the plugin's local queue file.
const raw = process.env.MEMROI_HOOK_CLOCK_MS;
const fixed = raw === undefined || raw === "" ? NaN : Number(raw);
if (Number.isFinite(fixed) && fixed > 0) {
  const RealDate = globalThis.Date;
  class SourceClockDate extends RealDate {
    constructor(...args) {
      if (args.length === 0) {
        super(fixed);
      } else {
        super(...args);
      }
    }
    static now() {
      return fixed;
    }
  }
  globalThis.Date = SourceClockDate;
}
