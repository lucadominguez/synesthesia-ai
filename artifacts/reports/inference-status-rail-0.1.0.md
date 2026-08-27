# Inference status rail verification

Artifact: `inference-status-rail-0.1.0`

## Result

The live bare-bones page now distinguishes slow real TRIBE inference from a lost server connection without fabricating progress.

While a real CPU inference request was pending, the page showed:

- `Inference running`
- elapsed time `00:05`
- an indeterminate progress track
- `Server responsive - real TRIBE CPU inference running.`
- disabled source and Analyze controls

The same request completed after 13 wall-clock seconds. The rail changed to `Inference complete`, filled to 100%, preserved elapsed time, rendered the exact source `Alpha beta.`, and exposed two real styled spans with prediction hash `sha256:30be672919c3bbcb60020c6dbcafb49b3add57285d03d09648e5d1c2de2c291f`.

## Truthful state behavior

- The timer begins immediately and advances once per second.
- `/healthz` is checked every five seconds while `/v1/analyze` remains pending.
- One failed heartbeat is tolerated.
- Two consecutive failed heartbeats show `Server heartbeat lost - the request may be stuck.`
- A later successful heartbeat restores the responsive state.
- At 90 seconds, copy explains that CPU inference can take several minutes.
- Pending progress remains indeterminate. No percentage or ETA is invented.
- Success, failure, reset, and restart clear all timers.

## Live browser verification

Real TRIBE requests, without request interception, were exercised at:

- desktop: 1440 × 1000
- mobile: 390 × 844

Both displayed stage, timer, progress track, heartbeat copy, and unchanged source reader text without overlap or clipping. Mobile document width equaled viewport width at 390 pixels. Visual inspection found zero blocking defects.

Evidence:

- `evidence/inference-status-rail-0.1.0/desktop-running.png`
- `evidence/inference-status-rail-0.1.0/mobile-running.png`
- `artifacts/manifests/inference-status-rail-0.1.0.json`

## Automated gates

Fresh verification after implementation:

- API: 13 passed
- Worker: 141 passed
- Research: 100 passed
- Python contracts: 126 passed
- Browser unit: 51 passed
- Desktop/mobile Playwright E2E: 8 passed
- Python compilation and lock check: passed
- npm lint: passed
- npm typecheck: passed
- production build: passed
- npm audit: 0 vulnerabilities
- credential scan: no credentials found
