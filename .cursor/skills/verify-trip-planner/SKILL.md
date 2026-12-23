---
name: verify-trip-planner
description: "Drive the trip-planner chat UI and its LangGraph backend the way a traveler would, on the fake LLM with today fixed at 2026-12-14. Use to prove a local change to a trip plan, a follow-up, the driver-age footer, or the Kiwi 403 flight fallback."
---

# Verify trip planner

Drive the Next.js chat at the verification UI and read thread state from the LangGraph server. One instance per profile. Do not point this at Railway.

## Launch

From a clean checkout, install once if the binaries are missing:

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cd ui && pnpm install --frozen-lockfile
```

Run Next only as `env -u CURSOR_AGENT`. The helper does that. Do not upgrade Next.

```bash
.cursor/skills/verify-trip-planner/helpers/control.py launch
.cursor/skills/verify-trip-planner/helpers/control.py launch --profile kiwi-403
```

`launch` is ready when it prints `ready` and both `/health` endpoints are 200. Default UI is `http://127.0.0.1:18730` and the API is `http://127.0.0.1:18724`. The kiwi-403 profile uses UI `18731`, API `18725`, and a stub on `18726`. Next.js allows one `next dev` in `ui/`, so launch refuses while another profile is still up. Cleanup that profile first. A failed launch stops only the processes it just started. If a port is taken by something else, launch exits and does not kill it.

The process environment is:

- `TRIP_PLANNER_FAKE_LLM=1`
- `TRIP_PLANNER_TODAY=2026-12-14`
- `OPENAI_API_KEY=sk-verify-placeholder`
- `OPENAI_MODEL=gpt-4.1-mini`
- `CORS_ALLOW_ORIGINS` limited to that profile's UI origin
- kiwi-403 only: `TRIP_PLANNER_KIWI_URL=http://127.0.0.1:18726/mcp`

`TAVILY_API_KEY`, `GOOGLE_MAPS_API_KEY`, `GOOGLE_MAPS_KEY`, and `LANGSMITH_API_KEY` are unset. A repo `.env` that sets any of those, or a different fake-LLM flag, today, Kiwi URL, or OpenAI key, blocks launch. Values are not printed.

A real plan needs `OPENAI_API_KEY` (hosted model), `TAVILY_API_KEY` (`web_search`), and `GOOGLE_MAPS_API_KEY` or `GOOGLE_MAPS_KEY` (restaurants and bars). `LANGSMITH_API_KEY` is tracing only. Kiwi, Skiplagged, OctoTrip, and Upfront Rentals need no key. The fake path never calls the hosted model. With Tavily unset, `web_search` returns an error payload and does not call the network. With Maps unset, the places server is not registered. Specialists do not call supplier tools, so the plan says `supplier tools were not called` and names no live fare, hotel, or car. `list_tools` still contacts Kiwi, Skiplagged, and OctoTrip on the default profile. The kiwi-403 profile sends Kiwi to the local stub instead.

## Doctor

```bash
.cursor/skills/verify-trip-planner/helpers/control.py doctor
.cursor/skills/verify-trip-planner/helpers/control.py doctor --profile kiwi-403
```

Doctor is read-only. It passes only when the recorded pids are alive, those pids' process groups own the ports, `/health` and `/ok` are up, `POST /assistants/search` with `{"graph_id":"trip_planner","limit":1}` returns that graph, the UI `/health` is up, the backend environ matches Launch, and the kiwi-403 stub answers GET with 403. `/info` does not list graphs. It writes `doctor.txt` under that run's evidence directory. Do not drive a failure.

## Drive

Read `features/README.md`, then one feature file. Run one drive at a time against a backend. The capture bag in the server process is global, so overlapping runs mix flight and car records.

```bash
.cursor/skills/verify-trip-planner/helpers/control.py drive landing-summary
.cursor/skills/verify-trip-planner/helpers/control.py drive plan-trip
.cursor/skills/verify-trip-planner/helpers/control.py drive follow-up
.cursor/skills/verify-trip-planner/helpers/control.py drive kiwi-403
```

`landing-summary` and `plan-trip` use the default profile. `kiwi-403` and `follow-up` use the kiwi-403 profile, because a later turn rebuilds the Flights links only after the flight source has failed. Each command opens the UI in Chrome, does the user actions in that feature file, and exits 0 only when the observables in that file hold. Stable handles: heading `Trip planner`, placeholder `City, dates, and who is going`, button `Send` (becomes `Cancel` while a turn runs). Thread state is `GET /threads/{threadId}/state`. `threadId` is the `threadId` query on the page URL.

## Evidence

Each launch creates `.cursor/skills/verify-trip-planner/evidence/<utc>-<profile>/`. A drive adds `<feature>/page.png`, `page.txt`, `console.txt`, and `network.har`. Plan, follow-up, and kiwi-403 also add `state.json` and `thread.txt`. kiwi-403 copies `stub.log`. Doctor writes `doctor.txt`. Backend and UI logs are `backend.log` and `ui.log` in the run directory. Git ignores this tree. Cleanup does not delete it.

## Cleanup

```bash
.cursor/skills/verify-trip-planner/helpers/control.py cleanup
.cursor/skills/verify-trip-planner/helpers/control.py cleanup --profile kiwi-403
```

Cleanup signals the process groups launch started (UI, backend, stub). It does not kill by name and does not remove evidence. Afterward the evidence directory from launch still exists. Scratch pids in `/tmp/trip-planner-verify/run.json` are removed when nothing this run started is left.

## Helpers

- `helpers/control.py` — `launch`, `doctor`, `drive <feature>`, `cleanup`. This is the only command the feature files invoke.
- `helpers/drive.mjs` — Chrome journey used by `drive`. Invoke it only through `control.py drive`.
- `helpers/kiwi_403_stub.py PORT` — HTTP server that returns `403 Forbidden` for every request. `launch --profile kiwi-403` starts it on 18726. Do not run it against any other host.

`control.py launch` starts the UI with:

```bash
env -u CURSOR_AGENT pnpm exec next dev --hostname 127.0.0.1 --port <ui-port>
```

in `ui/`, with `NEXT_PUBLIC_API_URL=/api`, `LANGGRAPH_API_URL` set to that profile's API, and `E2E_TEST_AUTH=1` so the drive can sign in as the local test user. The backend is `sh scripts/start-backend.sh` with `PORT` set.

## Gotchas

- The fake model saves destination `unspecified` for "to Las Vegas". `_infer_destination` only matches `in City`. Origin still matches `from San Jose`. The route in the Kiwi fallback is still SJC to LAS, because that path also reads "to Las Vegas".
- A follow-up does not call the specialists again when their tool calls are already in the thread. The new plan still quotes the July specialist notes, including the original July flight links inside `search_flights`. State dates, the facts note, and the driver-age footer do update. After a flight-source failure, the post-check also appends a `Flights:` section whose Google Flights and Kayak links use the latest dates.
- Guest count is `1` and genre is `city break` when the traveler does not state them.
- The MCP client turns the stub's HTTP 403 into `Server returned an error response` and retries it. The stub log still contains `403`, and the traveler sees the Google Flights and Kayak links.
- Do not drive two turns at once on one backend.
- Next.js 16 keeps a dev lock in `ui/`. A second profile cannot start until `cleanup` stops the first. Evidence from the first run stays.
- `langgraph dev` loads `.env` over the process environment. Launch refuses a `.env` that would change the fake path or inject a real key.
