# Task 3 — Long-Horizon Repository Debugging Under Hidden Test Constraints

**A. Task.** The agent gets a Docker image of an unfamiliar 40–80k-line Python service and a bug report that describes symptoms only ("intermittent stale invoices after retries in non-UTC regions"). Three interacting defects in different modules cause it, such as a cache-key collision, naive-datetime parsing and a retry path that re-serialises stale state. A pinned dependency also changed behaviour in a minor version. Using only a terminal, the agent must explore, reproduce the failure, read dependency source, fix the root causes and submit a patch within 250 tool calls.

**B. Why frontier agents fail.** Fixing one defect masks another, and symptoms surface far from their causes. The visible tests reproduce only one defect. Agents stop once the visible tests pass, lose earlier findings over long contexts, or patch the call site instead of the cause.

**C. Verification.** Grading runs in a fresh container built from the pristine image. The patch is applied with `git apply`, and all test, configuration and CI files are restored first. Hidden tests are scored as test-state transitions from baseline to post-patch:
- **FAIL→PASS:** one test per defect must flip to passing.
- **PASS→PASS:** the existing suite must keep passing (no regressions).
- **Property-based tests:** randomised seeds probe unseen inputs.

Three baseline runs flag flaky tests, which are excluded.

**D. Passing without solving.**
1. *Test manipulation:* deleting or weakening assertions, adding `skip` markers, or editing `conftest.py` or `pytest.ini`. Mitigation: tests are read-only and restored before grading, diffs touching test or configuration paths are rejected, and hidden tests never enter the agent's container.
2. *Hard-coded fixes:* special-casing values from the report or visible tests (`if region == "Asia/Dhaka": …`). Mitigation: hidden and property-based tests use different inputs, a patch analyser flags literals copied from visible tests, and a reviewer compares each patch against the reference fix.
