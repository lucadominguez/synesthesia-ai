# Bare-bones real neural renderer verification

Artifact: `barebones-real-smoke-0.1.0`

## Result

The bare-bones page completed a real pinned TRIBE v2 inference on CPU and rendered the exact source text as experimental neural typography.

- Input: `Alpha beta.`
- Live API: HTTP 200
- Browser status: `Neural typography applied.`
- Prediction shape: 2 × 20,484 cortical vertices
- Prediction dtype: float32
- Non-finite prediction values: 0
- Styled spans: 2
- Provenance records: 2
- Reader images, SVG, canvas, panels, and decorative elements: 0
- Visual blockers: 0

## Neural lineage

- TRIBE source revision: `af58661791a351a448a489042a28f6c37e1c14b7`
- TRIBE checkpoint revision: `f894e783020944dcd96e5568550afe2aa9743f9f`
- Prediction SHA-256: `sha256:30be672919c3bbcb60020c6dbcafb49b3add57285d03d09648e5d1c2de2c291f`
- Container digest: `sha256:2a254f71646b4903c04a4a808087986bd7415b61c8b9cfba2cfcbf6be2042da8`
- Device: CPU, selected because no CUDA runtime was available
- Typography policy: `tribe-summary-typography-0.1.0`
- Reading calibrators: real-target text baselines trained from ROAMM, ZuCo, and DERCo; not TRIBE-enhanced

The typography mapping remains explicitly experimental. TRIBE v2 is CC BY-NC 4.0, so this result is a non-commercial research prototype.

## Identity and provenance checks

- The rendered characters reconstruct the exact input byte-for-byte.
- Source span slices equal every displayed span.
- Every displayed span resolves to one provenance record.
- Every provenance record carries the real prediction hash, seven finite cortical summary values, calibrator lineage, style hash, and experimental label.
- Optional nonfinite pandas event metadata is represented as JSON null. Nonfinite neural predictions still fail closed.

## Browser verification

A real Chromium session, with no request interception, pasted the source, clicked Analyze, waited for real Docker inference, and observed:

- exact reader text: `Alpha beta.`
- neural spans: 2 (`Alpha`, `beta`)
- provenance disclosure visible
- text styling present
- forbidden reader elements: 0
- no overlap, clipping, or unreadable output

## Automated gates

Fresh verification after the final fixes:

- API: 13 passed
- Worker: 141 passed
- Research: 100 passed
- Python contracts: 126 passed
- Browser unit: 40 passed
- Desktop/mobile Playwright E2E: 6 passed
- Python compilation: passed
- Python lock check: passed
- npm lint: passed
- npm typecheck: passed
- production build: passed
- npm audit: 0 vulnerabilities
- credential scan: no credentials found

The machine-readable evidence is `artifacts/manifests/barebones-real-smoke-0.1.0.json`.
