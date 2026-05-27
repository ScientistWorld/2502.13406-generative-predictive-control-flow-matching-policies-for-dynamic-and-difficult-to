# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-27 00:00] - core_claim
- Existing pendulum GPC run executes the paper's SPC-to-flow-matching loop end to end.
- Reproduced the scaled pendulum core claim: GPC+ is competitive with SPC, and warm-started direct GPC greatly reduces action jitter at 50 Hz.
- Current turn adds a cart-pole implementation for a `core_claim_plus` attempt.

## Stop Justification
- Not stopped. Preparing a follow-up job to test the same GPC procedure on cart-pole.
