# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A Korean-language daily study planner — a self-contained single-page web app with no build step, no external dependencies, and no package manager. Everything lives in `index.html`.

## Development

Open `index.html` directly in a browser. There is no build, no server, no install step.

To test during development, use a simple local server if needed to avoid browser restrictions on `file://`:
```bash
python3 -m http.server 8080
```

## Architecture

The entire application is one file (`index.html`) containing inline CSS and a single `<script>` block.

### State Model

A single global `state` object is the source of truth, persisted to `localStorage` under the key `'study-planner-state'`:

```js
{
  date: 'YYYY-MM-DD',       // today's date string; triggers day rollover check
  templates: [
    { id, name, color, note, minutes }
  ],
  todos: [
    { id, name, color, note, minutes, sessions: [{start, end}], runningStart, done }
  ]
}
```

- `sessions` entries are `{start, end}` timestamps in milliseconds (Unix epoch).
- `runningStart` is a timestamp when a timer is active, or `null` when stopped.
- Templates are persistent subject definitions; todos are today's study tasks (spawned from templates via "+ 추가").

### Update Cycle

```
commit() = save() + render()
```

All mutations follow this pattern: mutate `state`, then call `commit()`. `render()` tears down and rebuilds all DOM from scratch on every call.

`render()` orchestrates four sub-renderers:
- `renderTodos(now)` — the main task list with timers and progress bars
- `renderTemplates()` — the persistent subject-template cards
- `renderTimetable(now)` — 24-hour visual grid (144 cells, each = 10 min)
- `renderLegend(now)` — per-subject time totals shown beside the timetable

### Key Behavioral Invariants

- **Only one timer runs at a time**: `startTodo()` stops any currently-running todo before starting the new one.
- **Sessions < 1 second are discarded** in `stopTodo()`.
- **Day rollover** (`rolloverIfNewDay`): when `state.date` differs from today, todos keep their id/name/color/minutes but have `sessions`, `runningStart`, and `done` reset. Templates are never cleared.
- **Timetable coloring**: each 10-minute cell shows the color of whichever session has the most overlap with that cell's time window.

### Live Updates

A 1-second `setInterval` calls `render()` only when at least one todo has `runningStart` set (and the user isn't typing in an input). A 60-second interval also calls `rolloverIfNewDay()` to handle midnight crossovers in long-running sessions.

### Color Palette

New templates cycle through the `PALETTE` array (8 colors) via `state.templates.length % PALETTE.length`.
