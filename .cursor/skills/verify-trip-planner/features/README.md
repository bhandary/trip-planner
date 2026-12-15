# Trip planner verification map

This directory is the maintained source for verifying the traveler-facing chat. Read this index, then drive one feature file at a time.

## Baseline preconditions

- Launch with `.cursor/skills/verify-trip-planner/helpers/control.py launch` unless the feature names the kiwi-403 profile.
- `TRIP_PLANNER_FAKE_LLM=1` and `TRIP_PLANNER_TODAY=2026-12-14`. No real API keys.
- Default UI `http://127.0.0.1:18730`, API `http://127.0.0.1:18724`.
- kiwi-403 UI `http://127.0.0.1:18731`, API `http://127.0.0.1:18725`, stub `http://127.0.0.1:18726/mcp`.
- Run `control.py doctor` for that profile and require `PASS`.
- Never drive an instance this verification run did not start.
- One drive at a time per backend. One profile at a time. `cleanup` before switching profiles.

## Driving conventions

- Start every recipe from a fresh page load. A feature that needs an existing trip says so and sends that opening turn itself.
- Use the heading `Trip planner`, the placeholder `City, dates, and who is going`, and the button `Send`.
- Treat every command as literal.
- Run each recipe with `control.py drive <feature>`.
- Keep proof artifacts. Cleanup does not remove them.

## Proof and skip reporting

- Capture the traveler's message and the resulting plan, not only the final screen.
- UI proof is `page.png` plus `page.txt` (visible text) and `network.har`.
- State proof is `state.json` from `GET /threads/{threadId}/state`, with the page URL in `thread.txt`.
- Record the feature directory with every artifact.
- Report an unreachable path with the command and the unmet precondition.
- Do not report a skipped entry point as verified through a different path.

## Feature entry contract

Each feature file starts with an H1 and one paragraph. Then exactly four H2 sections, in order:

1. `Sub-features`
2. `How to get to it (user POV)`
3. `Driving it with control`
4. `Gotchas`

## Features

- [Landing summary](./landing-summary.md) is the footer under the Trip planner heading before any message is sent.
- [Plan a trip](./plan-trip.md) asks for San Jose to Las Vegas, July 10 to July 20, and checks flights, hotels, cars, the 2027 dates, and the assumed driver age.
- [Follow-up age and dates](./follow-up.md) changes the driver age to 54 and the dates to December 28 through January 3, and checks that the Flights section links were rebuilt for those dates.
- [Kiwi 403 fallback](./kiwi-403.md) shows Google Flights and Kayak links when the local stub answers 403, and still returns hotels and cars.
