# Checklist

- [x] Read paper markdown and identify core claim
- [x] Verify upstream code URL exists
- [x] Fill briefing files
- [x] Implement task dynamics and data-generation utilities
- [x] Implement paper method in `method/`
- [x] Implement method-agnostic evaluator in `eval/`
- [x] Create `scoring/reference.json`
- [x] Update scoring target and constraint docs
- [x] Update environment setup dependencies
- [x] Wire `scripts/run.sh`, `scripts/method.sh`, `scripts/evaluate.sh`, and `scripts/reproduce.sh`
- [x] Run compute job and inspect scores
- [x] Update milestone after job completion
- [x] Iterate if scores do not support the core claim
- [x] Verify evaluator score fields match scoring target metrics
- [x] Ensure run script can regenerate missing method artifacts
- [x] Remove method-specific training-loss target from gym scoring
- [ ] Regenerate scores under realized one-step closed-loop cost metric
- [ ] Package final reproduction state after corrected validation job
