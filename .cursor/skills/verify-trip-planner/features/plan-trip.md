# Plan a trip

A traveler asks for San Jose to Las Vegas, July 10 to July 20. The reply is one plan that includes flights, hotels, and cars, and the yearless dates resolve to 2027.

## Sub-features

- `plan-send` submits the trip from the composer.
- `plan-dates` stores 10 July and 20 July 2027.
- `plan-sections` includes the flight, hotel, and car specialist results.
- `plan-age` ends with the assumed driver age of 30.

## How to get to it (user POV)

- Type into `City, dates, and who is going` and choose `Send`.

## Driving it with control

Preconditions:

- Default profile is healthy at `http://127.0.0.1:18730`.
- `control.py doctor` reports `PASS`.
- Kiwi, Skiplagged, and OctoTrip accept `list_tools`. If Kiwi does not, this recipe fails. The fallback is `kiwi-403`, not a pass here.

- **Ask for the trip.** Run `.cursor/skills/verify-trip-planner/helpers/control.py drive plan-trip`. The command fills `Trip from San Jose to Las Vegas, July 10 to July 20.` and chooses `Send`.
- **Wait for the plan.** `Send` returns after `Cancel` clears. The visible reply contains `Trip plan for unspecified`, `search_flights`, `search_hotels`, `suggest_rental_cars`, `Origin: San Jose`, `Destination: unspecified`, `2027-07-10`, `2027-07-20`, and `supplier tools were not called`.
- **Read the age footer.** The same reply contains `assumed driver age 30 — tell me yours if different`.
- **Read the facts note.** The thread shows `Resolved trip facts: dates 2027-07-10 to 2027-07-20.`
- **Confirm state.** `GET /threads/{threadId}/state` has `origin` `San Jose`, `destination` `unspecified`, `guest_count` `1`, `genre` `city break`, `start_date` `2027-07-10`, `end_date` `2027-07-20`, and no `driver_age`.
- **Proof.** `evidence/<run>-default/plan-trip/` contains `page.png`, `page.txt`, `state.json`, `thread.txt`, and `network.har`.

## Gotchas

- Destination is `unspecified`. The fake model only parses `in City`, not `to Las Vegas`.
- There is no live fare, hotel name, or car offer. The fake specialists do not call supplier tools. `supplier tools were not called` is the flight, hotel, and car proof on this path.
- Dates in the reply are 2027 because today is fixed at 2026-12-14. July is already past that day.
- The em dash in the age sentence is part of the sentence. A hyphen is not a match.
- That age sentence is also inside the car tool trace. A locator that requires one match will fail. The plan paragraph is the footer.
