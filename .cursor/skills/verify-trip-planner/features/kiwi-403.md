# Kiwi 403 fallback

When Kiwi answers HTTP 403, the plan says live flight search is unavailable and offers Google Flights and Kayak links for SJC to LAS on the resolved 2027 dates. Hotels and cars still come back.

## Sub-features

- `kiwi-stub` receives the flight discovery request and returns 403.
- `kiwi-links` shows the Google Flights and Kayak URLs for 10–20 July 2027.
- `kiwi-others` still includes the hotel and car sections.

## How to get to it (user POV)

- Open the kiwi-403 UI and send the same San Jose to Las Vegas request.

## Driving it with control

Preconditions:

- `control.py launch --profile kiwi-403` has printed `ready`.
- `control.py doctor --profile kiwi-403` reports `PASS`, including a stub GET that returns 403.
- `TRIP_PLANNER_KIWI_URL` is `http://127.0.0.1:18726/mcp`. The default profile is the wrong server.

- **Ask for the trip.** Run `.cursor/skills/verify-trip-planner/helpers/control.py drive kiwi-403`. The command fills `Trip from San Jose to Las Vegas, July 10 to July 20.` and chooses `Send` on `http://127.0.0.1:18731`.
- **Read the flight fallback.** The reply contains `Live flight search isn't available right now.`, `https://www.google.com/travel/flights?q=Flights%20from%20SJC%20to%20LAS%20on%202027-07-10%20through%202027-07-20`, and `https://www.kayak.com/flights/SJC-LAS/2027-07-10/2027-07-20`. It does not say the dates are in the past.
- **Read the other sections.** The same reply contains `search_hotels` and `suggest_rental_cars`.
- **Confirm the stub.** `stub.log` in the run directory contains `403`. The command copies it to `kiwi-403/stub.log`.
- **Confirm state.** `start_date` is `2027-07-10`, `end_date` is `2027-07-20`, and `destination` is `unspecified`.
- **Proof.** `evidence/<run>-kiwi-403/kiwi-403/` contains `page.png`, `page.txt`, `state.json`, `stub.log`, and `network.har`.

## Gotchas

- The MCP client logs `Server returned an error response` and may retry. The HTTP status is on the stub log, not always in that exception string. A connection refusal is not this proof. The client then resets the socket. The stub swallows that reset so the log stays the 403 lines.
- The same July links appear twice: inside `search_flights`, and again under a `Flights:` heading the post-check appends. A later turn rebuilds that heading; see the follow-up feature.
- Hotel and car text is still the offline stand-in. This recipe does not require live hotel or car prices.
- Do not set `TRIP_PLANNER_KIWI_URL` on the default profile to force this. Launch the kiwi-403 profile instead.
