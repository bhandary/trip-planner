# Landing summary

Before a trip is requested, the composer footer names the product and the summary of what one request covers.

## Sub-features

- `landing-heading` shows the Trip planner title.
- `landing-footer` shows the one-line summary of a request.
- `landing-composer` shows the city/dates placeholder and the starter prompts.

## How to get to it (user POV)

- Open the verification UI with no `threadId` query. If `/login` is shown, continue as the local test user.

## Driving it with control

Preconditions:

- Default profile is healthy at `http://127.0.0.1:18730`.
- `control.py doctor` reports `PASS` for the default profile.
- No message has been sent on this page load.

- **Open the app.** Run `.cursor/skills/verify-trip-planner/helpers/control.py drive landing-summary`. The heading reads `Trip planner`.
- **Read the footer.** The same command requires the visible text `City, dates, and who is going. One request covers flights, hotels, cars, restaurants, and bars.`
- **See the composer.** The textbox placeholder is `City, dates, and who is going`, and a button named `Plan 3 days in Lisbon in March` is shown. The command does not click it.
- **Proof.** The command writes `evidence/<run>-default/landing-summary/page.png` and `page.txt`. Both show the heading and that footer. Exit code is 0 only when all three checks pass.

## Gotchas

- The footer is the sticky composer area, not a document footer. After the first message it is replaced by the thread and is no longer on the page.
- The starter prompt is a different trip (Lisbon). Do not click it while proving this summary.
- Whitespace in the source is one sentence in the DOM. Match the sentence, not the line breaks in `index.tsx`.
