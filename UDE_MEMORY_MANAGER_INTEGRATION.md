# UDE Shared Memory Manager — Integration Guide

## Current implementation

- Module: `ude_memory_manager.py`
- Manager version: `1.0.5`
- Schema version: `1.0.0`
- Branch: `feature/ude-shared-memory-v1`
- Runtime status: manager self-test passed in Kaggle; Python 3.11 compilation of both the manager and integrated Cell 2A passed in GitHub Actions. A full Cell 2A Kaggle run with SDXL/Gemini is still pending.

The manager uses only the Python standard library. It does not call Gemini, download a model, read API secrets, or initialize SDXL/LTX.

## Storage contract

Instantiate one manager per documentary production and pass the same production workspace directory to every phase.

For the current Cell 2A source, `OUTPUT_DIR` is the directory containing the selected `production.json`. That is the candidate shared workspace, but Phase 1 and Phase 3 must be checked before integration is declared complete.

The manager creates only these new paths:

```text
<production_workspace>/
├── memory/
│   ├── memory_state.json
│   ├── memory_index.json
│   └── snapshots/
└── events/
    ├── event_log.jsonl
    └── .event_log.lock
```

It does not overwrite production.json, keyframes, checkpoints, QC reports, approval files, or existing manifests.

## Basic initialization

```python
from ude_memory_manager import UDEMemoryManager

MEMORY = UDEMemoryManager(OUTPUT_DIR)
memory_report = MEMORY.initialize()

if memory_report.get("status") != "PASS":
    raise RuntimeError("UDE memory recovery did not pass.")

print("Memory manager:", memory_report)
```

Initialization validates the append-only event log and rebuilds derived JSON state. A malformed or incomplete event log is preserved and blocks writes; it is never silently truncated.

## Retrieve compact context

```python
shot_memory = MEMORY.get_context(
    phase="phase2a",
    entity_id=shot_id,
    max_failures=12,
    max_repairs=12,
)
```

Pass only the returned relevant context to the next model call. Do not send the entire event log to Gemini.

## Record failures and repairs

Use `failure_recorded` for a confirmed failure. Keep the Error List fields intact in the payload:

```python
MEMORY.record_event(
    "failure_recorded",
    phase="phase2a",
    entity_id=shot_id,
    payload={
        "key": "UDE-P2A-EXAMPLE-001",
        "title": "Short failure title",
        "cause": "Evidence-backed cause",
        "wrong_assumption": "The assumption that caused the failure",
        "correction": "The correction applied",
        "prevention_check": "The check that prevents recurrence",
        "status": "CONFIRMED",
    },
    evidence={
        "report_path": str(qc_report_path),
        "report_sha256": qc_report_sha256,
    },
    actor="system",
)
```

Record each repair attempt separately using `repair_attempt_recorded`. Do not replace or delete the original failure when a later repair succeeds.

## AI suggestions are not facts

When Gemini or another model proposes a diagnosis, summary, or correction, store it as an unverified suggestion:

```python
MEMORY.record_ai_suggestions(
    [
        {
            "type": "repair_recommendation",
            "recommendation": "Describe the proposed correction here.",
            "basis": "Reference the observed QC defect.",
        }
    ],
    phase="phase2a",
    entity_id=shot_id,
)
```

The manager rejects AI-originated approval, verified-artifact, and authoritative-state events. A suggestion becomes a confirmed fact or operational decision only after the relevant code/QC process verifies it and records evidence.

## Record verified artifacts

```python
MEMORY.record_verified_artifact(
    phase="phase2a",
    artifact_id="stable-artifact-id",
    path=str(artifact_path),
    sha256=actual_sha256,
    verification="PNG validation and SHA-256 readback",
    metadata={"shot_id": shot_id, "stage": stage},
)
```

The helper checks that the file exists and independently recomputes its SHA-256 before writing a VERIFIED event.

## Record phase approval

Call this only after the existing independent approval gate has completed and its report has been read back and verified:

```python
MEMORY.record_approval(
    phase="phase2a",
    status="PASS",  # or "BLOCKED"
    evidence={
        "approval_path": str(approval_path),
        "approval_sha256": approval_sha256,
        "qc_report_path": str(qc_report_path),
        "qc_report_sha256": qc_report_sha256,
    },
    details={"run_signature": run_signature},
)
```

The manager records the decision; it does not replace the phase's QC or approval logic.

## Self-test

Run in Kaggle or a compatible Python 3.10+ environment:

```bash
python -m py_compile ude_memory_manager.py cell2a.py
python ude_memory_manager.py
```

Expected output is JSON with `"status": "PASS"`. The self-test uses a temporary directory and does not touch a real production workspace.


## Development Error List

### UDE-MEMORY-001 — Production identity was not replayed from the event log

- **Cause:** The first implementation seeded the rebuilt state with the constructor's `production_id`, so the event log did not have to contain the production identity.
- **Wrong assumption:** A constructor argument could safely act as persistent state during replay.
- **Correction:** Version 1.0.4 rebuilds from an empty state and restores production identity only from the `production_initialized` event.
- **Prevention check:** The self-test closes and reopens the workspace without passing a production ID, then verifies that the ID is recovered from the event log.


## Cell 2A integration — version 2.5.9

The feature branch's `cell2a.py` is now version `2.5.9`. This is an additive memory integration; it does not change SDXL generation settings, Gemini QC thresholds, retry limits, or the existing visual approval rules.

1. Before SDXL initialization, Cell 2A downloads manager v1.0.5 from immutable commit `38f3a730734489833bacc89ce729bee3abfe6d6f`, verifies the declared manager version, initializes memory under the selected production directory, and validates recovery/integrity.
2. The production ID comes from `production_id`, `documentary_id`, or `id` in the selected production JSON, falling back to the production folder name.
3. Earlier failures, repair outcomes and AI observations for the same shot are retrieved as optional context when building a later repair prompt. Historical AI observations are labelled unverified and cannot override the current shot specification or current visual evidence.
4. At the end of Phase 2A, Gemini observations are stored as AI observations; generation/QC failures, repair attempts and final shot states are stored as execution events. These records are submitted through the manager's batch API, which validates the batch and rebuilds the materialized memory state once.
5. Keyframe files, contact sheet and reports are stored as verified artifacts only after the relevant file/hash/readback checks. Keyframe integrity verification is explicitly not treated as visual approval.
6. The final Phase 2A approval now also requires successful memory synchronization and a passing memory integrity check. If the memory write or final approval record fails, the approval file is downgraded to `BLOCKED`.

### Cell 2A validation status

- Python 3.11 compile of manager v1.0.5 and Cell 2A v2.5.9: PASS in GitHub Actions.
- Memory manager v1.0.5 self-test: PASS in GitHub Actions. The earlier v1.0.4 self-test also passed in Kaggle; v1.0.5 Kaggle test is still pending.
- Full Cell 2A Kaggle execution: NOT YET RUN after v2.5.9.
- SDXL inference and visual quality: NOT YET VERIFIED for v2.5.9.
- Gemini QC and repair behavior with historical memory context: NOT YET VERIFIED in a production run.

## Integration boundaries

1. Phase 1, Phase 2A, Phase 2B and Phase 3 must use the same per-production workspace path.
2. Phase 2A must keep its existing generation, visual-QC, repair and approval logic. Memory is an additional persistence/context layer.
3. Phase 2B and Phase 3 integration must wait until their current source files and interfaces are located and audited.
4. The current repository does not contain the Phase 1 or Phase 3 source. This guide therefore does not claim those phases are integrated.
5. Gemini integration is intentionally not automatic yet. First validate the deterministic memory store; then add a structured Gemini adapter that can write suggestions only.
6. No additional AI model is required for this stage. Cell 2A already stores the existing Gemini model's observations as unverified and supplies relevant historical context to later repair prompts. A separate memory summarizer/reasoner should be considered only after the full pipeline demonstrates a need for it.
