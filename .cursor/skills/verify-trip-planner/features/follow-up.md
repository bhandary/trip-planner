# Follow-up age and dates

On the same thread, the traveler sets driver age 54 and replaces July 10–20 with December 28 through January 3. State, the facts note, and the age footer update.

## Sub-features

- `follow-open` starts from the July San Jose trip.
- `follow-age` replaces the assumed age of 30 with 54.
- `follow-dates` replaces the saved dates with 2026-12-28 and 2027-01-03.
- `follow-footer` shows the new age on the latest plan.

## How to get to it (user POV)

- Send the opening trip, wait until the plan is on screen, then send a second message in the same composer.

## Driving it with control

Preconditions:

- Default profile is healthy at `http://127.0.0.1:18730`.
- `control.py doctor` reports `PASS`.
- This recipe sends its own opening turn. It does not reuse another feature's thread.

- **Open the trip.** Run `.cursor/skills/verify-trip-planner/helpers/control.py drive follow-up`. The command sends `Trip from San Jose to Las Vegas, July 10 to July 20.` and waits until `assumed driver age 30 — tell me yours if different` is visible.
- **Update age and dates.** It then sends `driver age is 54. December 28 to January 3` and waits until `Send` is back.
- **Read the footer.** The latest assistant text contains `Driver age 54 was taken from the request.` and does not contain `assumed driver age 30`.
- **Read the facts note.** The thread shows `Resolved trip facts: dates 2026-12-28 to 2027-01-03; driver age 54.`
- **Confirm state.** `GET /threads/{threadId}/state` keeps `origin` `San Jose` and `destination` `unspecified`, and now has `start_date` `2026-12-28`, `end_date` `2027-01-03`, and `driver_age` `54`.
- **Proof.** `evidence/<run>-default/follow-up/` contains `page.png`, `page.txt`, `state.json`, and `thread.txt`. The screenshot is scrolled to the age sentence.

## Gotchas

- The second plan still quotes the July specialist notes. The fake model does not call the specialists again once their tool calls are in the thread. Pass on the state dates and the new footer, not on the absence of July in the older notes.
- Sending the follow-up as a new thread, instead of a second message, drops `origin` because `update_state` does not run again. This recipe stays on one `threadId`.
- December 28 stays in 2026 and January 3 rolls to 2027 only because today is 2026-12-14.
