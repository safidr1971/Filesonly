"""
UDE Shared Memory Manager
Version: 1.0.5

A dependency-free, restart-safe memory foundation for UDE phases 1, 2A, 2B and 3.

Design:
- Append-only, hash-chained JSONL event log is the source of truth.
- memory_state.json and memory_index.json are rebuildable materialized views.
- AI-originated content is stored as suggestions, never as approvals or verified facts.
- Only verifier/system/operator events can change authoritative execution and approval state.
- Atomic materialized writes and process-level file locking.
- No network calls, model dependencies, secrets, or hardcoded production-specific rules.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


MEMORY_MANAGER_VERSION = "1.0.5"
SCHEMA_VERSION = "1.0.0"

PHASES = {"phase1", "phase2a", "phase2b", "phase3", "system"}
CERTAINTY = {"confirmed", "assumed", "unverified", "rejected", "superseded"}
ACTORS = {"system", "operator", "verifier", "ai"}

AI_SUGGESTION_EVENTS = {
    "ai_observation",
    "ai_summary",
    "ai_recommendation",
    "ai_constraint_proposal",
}

AUTHORITATIVE_EVENTS = {
    "production_initialized",
    "fact_recorded",
    "constraint_recorded",
    "shot_state_recorded",
    "asset_state_recorded",
    "failure_recorded",
    "repair_attempt_recorded",
    "artifact_verified",
    "artifact_invalidated",
    "phase_state_recorded",
    "approval_recorded",
    "decision_recorded",
}

VERIFIER_ONLY_EVENTS = {
    "artifact_verified",
    "approval_recorded",
}

ALLOWED_EVENT_TYPES = AI_SUGGESTION_EVENTS | AUTHORITATIVE_EVENTS

ZERO_HASH = "0" * 64


class MemoryErrorBase(Exception):
    """Base exception for UDE memory errors."""


class MemoryIntegrityError(MemoryErrorBase):
    """Raised when the append-only event log is malformed or tampered with."""


class MemoryValidationError(MemoryErrorBase):
    """Raised when an event violates the memory contract."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _atomic_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )

    with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(encoded)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())

    os.replace(temporary, path)

    # Best-effort directory sync: supported on the Linux Kaggle runtime.
    try:
        descriptor = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except (OSError, AttributeError):
        pass


@contextlib.contextmanager
def _exclusive_file_lock(lock_path: Path):
    """
    Cross-process lock for the event log.
    Uses flock on Kaggle/Linux and msvcrt on Windows.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(lock_path, "a+b")
    locked = False

    try:
        try:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            locked = True
        except ImportError:
            try:
                import msvcrt
                handle.seek(0)
                if handle.read(1) == b"":
                    handle.seek(0)
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                locked = True
            except ImportError:
                # Last-resort in-process protection. Multi-process writes
                # are unsupported on platforms without either lock API.
                _fallback_thread_lock.acquire()
                locked = True

        yield

    finally:
        if locked:
            try:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except ImportError:
                try:
                    import msvcrt
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                except ImportError:
                    _fallback_thread_lock.release()
        handle.close()


_fallback_thread_lock = threading.RLock()


def _empty_state(production_id: Optional[str] = None) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "manager_version": MEMORY_MANAGER_VERSION,
        "project": "UDE",
        "production_id": production_id,
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "production": {
            "summary": None,
            "facts": [],
            "decisions": [],
        },
        "visual": {
            "shots": {},
            "assets": {},
        },
        "continuity": {
            "entities": {},
            "constraints": [],
        },
        "failures": [],
        "repair_attempts": [],
        "artifacts": {},
        "execution": {
            "phases": {},
            "approvals": {},
        },
        "ai_suggestions": [],
        "event_count": 0,
        "last_event_hash": ZERO_HASH,
    }


class UDEMemoryManager:
    """
    Shared persistent memory for a single UDE production workspace.

    The event log is authoritative. State/index JSON files are derived and
    can be rebuilt from the event log after an interruption.
    """

    def __init__(self, workspace_root: str | Path, production_id: Optional[str] = None):
        self.root = Path(workspace_root).expanduser().resolve()
        self.memory_dir = self.root / "memory"
        self.events_dir = self.root / "events"
        self.snapshots_dir = self.memory_dir / "snapshots"

        self.event_log_path = self.events_dir / "event_log.jsonl"
        self.state_path = self.memory_dir / "memory_state.json"
        self.index_path = self.memory_dir / "memory_index.json"
        self.lock_path = self.events_dir / ".event_log.lock"

        self.production_id = (
            str(production_id).strip() if production_id else None
        )
        self._thread_lock = threading.RLock()

    def initialize(self) -> Dict[str, Any]:
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.events_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        if not self.event_log_path.exists():
            with open(self.event_log_path, "x", encoding="utf-8") as handle:
                handle.flush()
                os.fsync(handle.fileno())

        report = self.recover()

        if report["status"] != "PASS":
            raise MemoryIntegrityError(report["error"])

        state = self.load_state()

        if self.production_id and state.get("production_id") not in (None, self.production_id):
            raise MemoryValidationError(
                "Workspace belongs to a different production_id."
            )

        if self.production_id and state.get("production_id") is None:
            self.record_event(
                "production_initialized",
                phase="system",
                entity_id=self.production_id,
                payload={"production_id": self.production_id},
                actor="system",
            )

        return self.verify_integrity()

    def _read_and_verify_events(self) -> List[Dict[str, Any]]:
        if not self.event_log_path.exists():
            return []

        events: List[Dict[str, Any]] = []
        previous_hash = ZERO_HASH
        expected_sequence = 1

        with open(self.event_log_path, "rb") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                if not raw_line.endswith(b"\n"):
                    raise MemoryIntegrityError(
                        f"Event log has an incomplete line at line {line_number}; "
                        "writes are blocked to avoid silently discarding history."
                    )

                try:
                    event = json.loads(raw_line.decode("utf-8"))
                except Exception as exc:
                    raise MemoryIntegrityError(
                        f"Invalid JSON in event log line {line_number}: {exc}"
                    ) from exc

                if not isinstance(event, dict):
                    raise MemoryIntegrityError(
                        f"Event log line {line_number} is not a JSON object."
                    )

                stored_hash = event.get("event_hash")
                unsigned = dict(event)
                unsigned.pop("event_hash", None)

                if event.get("sequence") != expected_sequence:
                    raise MemoryIntegrityError(
                        f"Event sequence mismatch at line {line_number}."
                    )

                if event.get("previous_hash") != previous_hash:
                    raise MemoryIntegrityError(
                        f"Hash-chain predecessor mismatch at line {line_number}."
                    )

                calculated_hash = _sha256_text(_canonical_json(unsigned))
                if stored_hash != calculated_hash:
                    raise MemoryIntegrityError(
                        f"Event hash mismatch at line {line_number}."
                    )

                if event.get("event_type") not in ALLOWED_EVENT_TYPES:
                    raise MemoryIntegrityError(
                        f"Unknown event type at line {line_number}."
                    )

                events.append(event)
                previous_hash = stored_hash
                expected_sequence += 1

        return events

    def _validate_event(
        self,
        event_type: str,
        phase: str,
        payload: Dict[str, Any],
        evidence: Optional[Dict[str, Any]],
        actor: str,
    ) -> None:
        if event_type not in ALLOWED_EVENT_TYPES:
            raise MemoryValidationError(f"Unsupported event_type: {event_type}")

        if phase not in PHASES:
            raise MemoryValidationError(f"Unsupported phase: {phase}")

        if actor not in ACTORS:
            raise MemoryValidationError(f"Unsupported actor: {actor}")

        if not isinstance(payload, dict):
            raise MemoryValidationError("payload must be a JSON object.")

        if evidence is not None and not isinstance(evidence, dict):
            raise MemoryValidationError("evidence must be a JSON object.")

        if actor == "ai" and event_type not in AI_SUGGESTION_EVENTS:
            raise MemoryValidationError(
                "AI-originated events may only be suggestions/observations. "
                "AI cannot write verified facts, failures, phase state or approvals."
            )

        if actor == "verifier" and event_type not in VERIFIER_ONLY_EVENTS | AUTHORITATIVE_EVENTS:
            raise MemoryValidationError("Verifier event type is not permitted.")

        if event_type in VERIFIER_ONLY_EVENTS and actor != "verifier":
            raise MemoryValidationError(
                f"{event_type} must be recorded by the verifier, not {actor}."
            )

        if event_type == "fact_recorded":
            certainty = payload.get("certainty")
            if certainty not in CERTAINTY:
                raise MemoryValidationError(
                    f"fact_recorded certainty must be one of {sorted(CERTAINTY)}."
                )
            if certainty == "confirmed" and not evidence:
                raise MemoryValidationError(
                    "A confirmed fact requires evidence metadata."
                )

        if event_type == "approval_recorded":
            status = payload.get("status")
            if status not in {"PASS", "BLOCKED"}:
                raise MemoryValidationError("Approval status must be PASS or BLOCKED.")
            if not evidence:
                raise MemoryValidationError("Approval requires evidence metadata.")
            if payload.get("approved") is not (status == "PASS"):
                raise MemoryValidationError(
                    "approved must agree with the explicit approval status."
                )

        if event_type == "artifact_verified":
            if not evidence or not evidence.get("path") or not evidence.get("sha256"):
                raise MemoryValidationError(
                    "artifact_verified requires evidence.path and evidence.sha256."
                )
            digest = str(evidence.get("sha256", "")).lower()
            if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                raise MemoryValidationError(
                    "artifact_verified evidence.sha256 must be a 64-character SHA-256 hex digest."
                )

    def record_event(
        self,
        event_type: str,
        *,
        phase: str,
        payload: Dict[str, Any],
        entity_id: Optional[str] = None,
        evidence: Optional[Dict[str, Any]] = None,
        actor: str = "system",
        event_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._validate_event(event_type, phase, payload, evidence, actor)

        event_id = str(event_id or uuid.uuid4())
        if not event_id.strip():
            raise MemoryValidationError("event_id cannot be blank.")

        event_base = {
            "sequence": None,
            "event_id": event_id,
            "timestamp": utc_now(),
            "project": "UDE",
            "production_id": self.production_id,
            "phase": phase,
            "entity_id": str(entity_id) if entity_id is not None else None,
            "event_type": event_type,
            "actor": actor,
            "payload": payload,
            "evidence": evidence or {},
            "previous_hash": None,
        }

        with self._thread_lock:
            with _exclusive_file_lock(self.lock_path):
                events = self._read_and_verify_events()

                # Idempotency: replaying the same event_id does not duplicate it.
                for existing in events:
                    if existing.get("event_id") == event_id:
                        same_request = (
                            existing.get("event_type") == event_type
                            and existing.get("phase") == phase
                            and existing.get("entity_id") == (
                                str(entity_id) if entity_id is not None else None
                            )
                            and existing.get("actor") == actor
                            and existing.get("payload") == payload
                            and existing.get("evidence", {}) == (evidence or {})
                        )
                        if not same_request:
                            raise MemoryValidationError(
                                "event_id already exists with different event content."
                            )
                        self._rebuild_materialized_state()
                        return existing

                previous_hash = (
                    events[-1]["event_hash"] if events else ZERO_HASH
                )
                event_base["sequence"] = len(events) + 1
                event_base["previous_hash"] = previous_hash
                event_base["event_hash"] = _sha256_text(
                    _canonical_json(event_base)
                )

                encoded = (_canonical_json(event_base) + "\n").encode("utf-8")
                with open(self.event_log_path, "ab") as handle:
                    handle.write(encoded)
                    handle.flush()
                    os.fsync(handle.fileno())

                # Keep append + materialization under the same process lock.
                # This prevents two writers from leaving a stale state snapshot.
                self._rebuild_materialized_state()

        return event_base

    def record_events(
        self,
        event_specs: Iterable[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Append a batch of events with one log read, one fsync and one
        materialized-state rebuild. Deterministic event IDs make retries
        idempotent; a conflicting reuse of an ID is rejected.
        """
        specs = list(event_specs)
        if not specs:
            return []

        prepared: List[Dict[str, Any]] = []
        for index, spec in enumerate(specs, start=1):
            if not isinstance(spec, dict):
                raise MemoryValidationError(
                    f"Batch event {index} must be a dictionary."
                )

            event_type = spec.get("event_type")
            phase = spec.get("phase")
            payload = spec.get("payload")
            entity_id = spec.get("entity_id")
            evidence = spec.get("evidence")
            actor = spec.get("actor", "system")
            event_id = str(spec.get("event_id") or uuid.uuid4())

            self._validate_event(
                event_type,
                phase,
                payload,
                evidence,
                actor,
            )

            if not event_id.strip():
                raise MemoryValidationError(
                    f"Batch event {index} has a blank event_id."
                )

            prepared.append({
                "event_type": event_type,
                "phase": phase,
                "payload": payload,
                "entity_id": (
                    str(entity_id) if entity_id is not None else None
                ),
                "evidence": evidence or {},
                "actor": actor,
                "event_id": event_id,
            })

        results: List[Dict[str, Any]] = []

        with self._thread_lock:
            with _exclusive_file_lock(self.lock_path):
                existing_events = self._read_and_verify_events()
                existing_by_id = {
                    event["event_id"]: event
                    for event in existing_events
                }

                previous_hash = (
                    existing_events[-1]["event_hash"]
                    if existing_events else ZERO_HASH
                )
                next_sequence = len(existing_events) + 1
                new_events: List[Dict[str, Any]] = []

                for spec in prepared:
                    event_id = spec["event_id"]
                    existing = existing_by_id.get(event_id)

                    if existing is not None:
                        same_request = (
                            existing.get("event_type") == spec["event_type"]
                            and existing.get("phase") == spec["phase"]
                            and existing.get("entity_id") == spec["entity_id"]
                            and existing.get("actor") == spec["actor"]
                            and existing.get("payload") == spec["payload"]
                            and existing.get("evidence", {}) == spec["evidence"]
                        )
                        if not same_request:
                            raise MemoryValidationError(
                                "event_id already exists with different event content."
                            )
                        results.append(existing)
                        continue

                    event = {
                        "sequence": next_sequence,
                        "event_id": event_id,
                        "timestamp": utc_now(),
                        "project": "UDE",
                        "production_id": self.production_id,
                        "phase": spec["phase"],
                        "entity_id": spec["entity_id"],
                        "event_type": spec["event_type"],
                        "actor": spec["actor"],
                        "payload": spec["payload"],
                        "evidence": spec["evidence"],
                        "previous_hash": previous_hash,
                    }
                    event["event_hash"] = _sha256_text(
                        _canonical_json(event)
                    )

                    new_events.append(event)
                    results.append(event)
                    existing_by_id[event_id] = event
                    previous_hash = event["event_hash"]
                    next_sequence += 1

                if new_events:
                    encoded = "".join(
                        _canonical_json(event) + "\n"
                        for event in new_events
                    ).encode("utf-8")

                    with open(self.event_log_path, "ab") as handle:
                        handle.write(encoded)
                        handle.flush()
                        os.fsync(handle.fileno())

                    self._rebuild_materialized_state()

        return results

    def record_ai_suggestions(
        self,
        suggestions: Iterable[Dict[str, Any]],
        *,
        phase: str,
        entity_id: Optional[str] = None,
        evidence: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        items = list(suggestions)
        if not items:
            raise MemoryValidationError("At least one AI suggestion is required.")
        if any(not isinstance(item, dict) for item in items):
            raise MemoryValidationError("Every AI suggestion must be an object.")

        return self.record_event(
            "ai_recommendation",
            phase=phase,
            entity_id=entity_id,
            payload={"suggestions": items},
            evidence=evidence,
            actor="ai",
        )

    def record_verified_artifact(
        self,
        *,
        phase: str,
        artifact_id: str,
        path: str,
        sha256: str,
        verification: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        artifact_path = Path(path).expanduser().resolve()
        if not artifact_path.is_file():
            raise FileNotFoundError(
                f"Cannot verify missing artifact: {artifact_path}"
            )

        digest = hashlib.sha256()
        with open(artifact_path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        actual_sha256 = digest.hexdigest()
        expected_sha256 = str(sha256).strip().lower()

        if actual_sha256 != expected_sha256:
            raise MemoryValidationError(
                "Artifact SHA-256 does not match the supplied digest; "
                "the artifact was not recorded as verified."
            )

        return self.record_event(
            "artifact_verified",
            phase=phase,
            entity_id=artifact_id,
            payload={
                "artifact_id": artifact_id,
                "status": "VERIFIED",
                "metadata": metadata or {},
            },
            evidence={
                "path": str(artifact_path),
                "sha256": actual_sha256,
                "verification": str(verification),
            },
            actor="verifier",
        )

    def record_approval(
        self,
        *,
        phase: str,
        status: str,
        evidence: Dict[str, Any],
        details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        status = str(status).upper()
        return self.record_event(
            "approval_recorded",
            phase=phase,
            entity_id=phase,
            payload={
                "status": status,
                "approved": status == "PASS",
                "details": details or {},
            },
            evidence=evidence,
            actor="verifier",
        )

    def _apply_event(self, state: Dict[str, Any], event: Dict[str, Any]) -> None:
        event_type = event["event_type"]
        phase = event["phase"]
        entity_id = event.get("entity_id")
        payload = event.get("payload", {})
        evidence = event.get("evidence", {})

        if event_type == "production_initialized":
            state["production_id"] = payload.get("production_id") or entity_id

        elif event_type == "fact_recorded":
            state["production"]["facts"].append({
                "entity_id": entity_id,
                "payload": payload,
                "evidence": evidence,
                "timestamp": event["timestamp"],
                "actor": event["actor"],
            })

        elif event_type == "constraint_recorded":
            state["continuity"]["constraints"].append({
                "entity_id": entity_id,
                "payload": payload,
                "evidence": evidence,
                "timestamp": event["timestamp"],
                "actor": event["actor"],
            })

        elif event_type == "shot_state_recorded":
            if not entity_id:
                raise MemoryIntegrityError("shot_state_recorded is missing entity_id.")
            state["visual"]["shots"][entity_id] = {
                "payload": payload,
                "evidence": evidence,
                "timestamp": event["timestamp"],
            }

        elif event_type == "asset_state_recorded":
            if not entity_id:
                raise MemoryIntegrityError("asset_state_recorded is missing entity_id.")
            state["visual"]["assets"][entity_id] = {
                "payload": payload,
                "evidence": evidence,
                "timestamp": event["timestamp"],
            }

        elif event_type == "failure_recorded":
            state["failures"].append({
                "phase": phase,
                "entity_id": entity_id,
                "payload": payload,
                "evidence": evidence,
                "timestamp": event["timestamp"],
            })

        elif event_type == "repair_attempt_recorded":
            state["repair_attempts"].append({
                "phase": phase,
                "entity_id": entity_id,
                "payload": payload,
                "evidence": evidence,
                "timestamp": event["timestamp"],
            })

        elif event_type == "artifact_verified":
            artifact_id = payload.get("artifact_id") or entity_id
            if not artifact_id:
                raise MemoryIntegrityError("Verified artifact has no artifact_id.")
            state["artifacts"][artifact_id] = {
                "status": "VERIFIED",
                "phase": phase,
                "path": evidence.get("path"),
                "sha256": evidence.get("sha256"),
                "verification": evidence.get("verification"),
                "metadata": payload.get("metadata", {}),
                "timestamp": event["timestamp"],
            }

        elif event_type == "artifact_invalidated":
            artifact_id = payload.get("artifact_id") or entity_id
            if artifact_id:
                previous = state["artifacts"].get(artifact_id, {})
                previous.update({
                    "status": "INVALIDATED",
                    "phase": phase,
                    "reason": payload.get("reason"),
                    "timestamp": event["timestamp"],
                })
                state["artifacts"][artifact_id] = previous

        elif event_type == "phase_state_recorded":
            state["execution"]["phases"][phase] = {
                "payload": payload,
                "evidence": evidence,
                "timestamp": event["timestamp"],
            }

        elif event_type == "approval_recorded":
            state["execution"]["approvals"][phase] = {
                "payload": payload,
                "evidence": evidence,
                "timestamp": event["timestamp"],
            }

        elif event_type == "decision_recorded":
            state["production"]["decisions"].append({
                "entity_id": entity_id,
                "payload": payload,
                "evidence": evidence,
                "timestamp": event["timestamp"],
                "actor": event["actor"],
            })

        elif event_type in AI_SUGGESTION_EVENTS:
            state["ai_suggestions"].append({
                "event_id": event["event_id"],
                "phase": phase,
                "entity_id": entity_id,
                "event_type": event_type,
                "payload": payload,
                "evidence": evidence,
                "timestamp": event["timestamp"],
                "status": "UNVERIFIED_SUGGESTION",
            })

        state["event_count"] = event["sequence"]
        state["last_event_hash"] = event["event_hash"]
        state["updated_at"] = event["timestamp"]

    def _rebuild_materialized_state(self) -> Dict[str, Any]:
        events = self._read_and_verify_events()
        # Production identity must be reconstructed from the event log,
        # never injected from the current caller's constructor arguments.
        state = _empty_state()

        seen_ids = set()
        for event in events:
            event_id = event.get("event_id")
            if event_id in seen_ids:
                raise MemoryIntegrityError(
                    f"Duplicate event_id found: {event_id}"
                )
            seen_ids.add(event_id)
            self._apply_event(state, event)

        _atomic_json(self.state_path, state)
        _atomic_json(self.index_path, self._build_index(state))
        return state

    def _build_index(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "manager_version": MEMORY_MANAGER_VERSION,
            "updated_at": utc_now(),
            "production_id": state.get("production_id"),
            "event_count": state.get("event_count", 0),
            "last_event_hash": state.get("last_event_hash", ZERO_HASH),
            "counts": {
                "facts": len(state["production"]["facts"]),
                "decisions": len(state["production"]["decisions"]),
                "shots": len(state["visual"]["shots"]),
                "assets": len(state["visual"]["assets"]),
                "continuity_constraints": len(state["continuity"]["constraints"]),
                "failures": len(state["failures"]),
                "repair_attempts": len(state["repair_attempts"]),
                "artifacts": len(state["artifacts"]),
                "ai_suggestions": len(state["ai_suggestions"]),
            },
            "phase_states": sorted(state["execution"]["phases"].keys()),
            "approval_states": sorted(state["execution"]["approvals"].keys()),
        }

    def load_state(self, rebuild: bool = False) -> Dict[str, Any]:
        # Serialize reads against appends so callers never receive a stale
        # materialized view while another process is committing an event.
        with self._thread_lock:
            with _exclusive_file_lock(self.lock_path):
                events = self._read_and_verify_events()
                expected_count = len(events)
                expected_hash = events[-1]["event_hash"] if events else ZERO_HASH

                if rebuild or not self.state_path.exists():
                    return self._rebuild_materialized_state()

                try:
                    with open(self.state_path, "r", encoding="utf-8") as handle:
                        state = json.load(handle)
                    if (
                        state.get("schema_version") != SCHEMA_VERSION
                        or state.get("event_count") != expected_count
                        or state.get("last_event_hash") != expected_hash
                    ):
                        return self._rebuild_materialized_state()
                    return state
                except MemoryIntegrityError:
                    raise
                except Exception:
                    # Derived state is disposable; the event log is authoritative.
                    return self._rebuild_materialized_state()

    def get_context(
        self,
        *,
        phase: Optional[str] = None,
        entity_id: Optional[str] = None,
        max_failures: int = 12,
        max_repairs: int = 12,
        include_ai_suggestions: bool = True,
    ) -> Dict[str, Any]:
        state = self.load_state()
        entity = str(entity_id) if entity_id is not None else None

        failures = [
            item for item in state["failures"]
            if (phase is None or item["phase"] == phase)
            and (entity is None or item.get("entity_id") in (None, entity))
        ][-max_failures:]

        repairs = [
            item for item in state["repair_attempts"]
            if (phase is None or item["phase"] == phase)
            and (entity is None or item.get("entity_id") in (None, entity))
        ][-max_repairs:]

        suggestions = []
        if include_ai_suggestions:
            suggestions = [
                item for item in state["ai_suggestions"]
                if (phase is None or item["phase"] == phase)
                and (entity is None or item.get("entity_id") in (None, entity))
            ][-max_failures:]

        context = {
            "schema_version": SCHEMA_VERSION,
            "production_id": state.get("production_id"),
            "production": state["production"],
            "continuity": state["continuity"],
            "failures": failures,
            "repair_attempts": repairs,
            "artifacts": state["artifacts"],
            "execution": state["execution"],
            "ai_suggestions": suggestions,
        }

        if entity:
            context["entity_id"] = entity
            context["shot"] = state["visual"]["shots"].get(entity)
            context["asset"] = state["visual"]["assets"].get(entity)
        else:
            context["visual"] = state["visual"]

        return context

    def verify_integrity(self) -> Dict[str, Any]:
        events = self._read_and_verify_events()
        state = self.load_state()

        expected_hash = events[-1]["event_hash"] if events else ZERO_HASH
        expected_count = len(events)

        state_matches = (
            state.get("event_count") == expected_count
            and state.get("last_event_hash") == expected_hash
        )

        return {
            "status": "PASS" if state_matches else "REBUILD_REQUIRED",
            "manager_version": MEMORY_MANAGER_VERSION,
            "schema_version": SCHEMA_VERSION,
            "event_count": expected_count,
            "last_event_hash": expected_hash,
            "materialized_state_matches_event_log": state_matches,
            "event_log": str(self.event_log_path),
            "state_file": str(self.state_path),
            "index_file": str(self.index_path),
        }

    def recover(self) -> Dict[str, Any]:
        """
        Rebuild derived JSON state from the event log.
        Corrupt/incomplete event logs fail closed and are never silently edited.
        """
        try:
            with self._thread_lock:
                with _exclusive_file_lock(self.lock_path):
                    state = self._rebuild_materialized_state()
            return {
                "status": "PASS",
                "recovered_event_count": state["event_count"],
                "last_event_hash": state["last_event_hash"],
                "state_file": str(self.state_path),
            }
        except Exception as exc:
            return {
                "status": "BLOCKED",
                "error": str(exc),
                "event_log_preserved": True,
                "automatic_log_truncation": False,
            }

    def create_snapshot(self, label: Optional[str] = None) -> Path:
        state = self.load_state(rebuild=True)
        safe_label = "".join(
            ch if ch.isalnum() or ch in "-_" else "_"
            for ch in (label or "snapshot")
        ).strip("_") or "snapshot"
        filename = (
            f"{state['event_count']:08d}_"
            f"{safe_label}.json"
        )
        destination = self.snapshots_dir / filename
        _atomic_json(destination, state)
        return destination


def self_test() -> Dict[str, Any]:
    """
    Dependency-free smoke test. Uses a temporary directory and does not
    touch the caller's production workspace.
    """
    import tempfile

    with tempfile.TemporaryDirectory(prefix="ude_memory_test_") as temp_dir:
        manager = UDEMemoryManager(temp_dir, production_id="self-test")
        manager.initialize()

        fact_event = manager.record_event(
            "fact_recorded",
            phase="phase1",
            entity_id="fact_001",
            payload={
                "statement": "A test fact with a source reference.",
                "certainty": "confirmed",
            },
            evidence={"source_id": "test-source", "locator": "self-test"},
            actor="verifier",
            event_id="self-test-fact-001",
        )
        duplicate_event = manager.record_event(
            "fact_recorded",
            phase="phase1",
            entity_id="fact_001",
            payload={
                "statement": "A test fact with a source reference.",
                "certainty": "confirmed",
            },
            evidence={"source_id": "test-source", "locator": "self-test"},
            actor="verifier",
            event_id="self-test-fact-001",
        )
        assert duplicate_event["sequence"] == fact_event["sequence"]

        try:
            manager.record_event(
                "fact_recorded",
                phase="phase1",
                entity_id="fact_missing_evidence",
                payload={"statement": "Must be rejected.", "certainty": "confirmed"},
                actor="verifier",
            )
        except MemoryValidationError:
            pass
        else:
            raise AssertionError("Confirmed fact without evidence was accepted.")

        try:
            manager.record_event(
                "fact_recorded",
                phase="phase1",
                entity_id="fact_001",
                payload={
                    "statement": "Conflicting replay.",
                    "certainty": "confirmed",
                },
                evidence={"source_id": "test-source", "locator": "self-test"},
                actor="verifier",
                event_id="self-test-fact-001",
            )
        except MemoryValidationError:
            pass
        else:
            raise AssertionError("Conflicting event_id reuse was accepted.")

        batch_specs = [
            {
                "event_type": "failure_recorded",
                "phase": "phase2a",
                "entity_id": "shot_batch",
                "payload": {"failure_kind": "batch_test", "status": "RECORDED"},
                "actor": "system",
                "event_id": "batch-failure-001",
            },
            {
                "event_type": "repair_attempt_recorded",
                "phase": "phase2a",
                "entity_id": "shot_batch",
                "payload": {"stage": "MIDDLE", "status": "REPAIRED"},
                "actor": "system",
                "event_id": "batch-repair-001",
            },
            {
                "event_type": "ai_observation",
                "phase": "phase2a",
                "entity_id": "shot_batch",
                "payload": {"observation": "Unverified test observation."},
                "actor": "ai",
                "event_id": "batch-ai-observation-001",
            },
            {
                "event_type": "shot_state_recorded",
                "phase": "phase2a",
                "entity_id": "shot_batch",
                "payload": {"final_status": "PASS"},
                "actor": "system",
                "event_id": "batch-shot-state-001",
            },
            {
                "event_type": "asset_state_recorded",
                "phase": "phase2a",
                "entity_id": "keyframe:001",
                "payload": {"status": "INTEGRITY_VERIFIED"},
                "actor": "system",
                "event_id": "batch-asset-state-001",
            },
        ]
        batch_result = manager.record_events(batch_specs)
        assert len(batch_result) == len(batch_specs)
        assert [
            event["sequence"] for event in batch_result
        ] == list(range(3, 3 + len(batch_specs)))

        replayed_batch = manager.record_events(batch_specs)
        assert [
            event["sequence"] for event in replayed_batch
        ] == [
            event["sequence"] for event in batch_result
        ]

        try:
            conflicting_batch = [dict(batch_specs[0])]
            conflicting_batch[0]["payload"] = {
                "failure_kind": "different_payload"
            }
            manager.record_events(conflicting_batch)
        except MemoryValidationError:
            pass
        else:
            raise AssertionError("Conflicting batch event replay was accepted.")

        manager.record_event(
            "failure_recorded",
            phase="phase2a",
            entity_id="shot_test",
            payload={
                "defect": "test-only visual defect",
                "cause": "self-test",
                "status": "REJECTED",
            },
            actor="system",
        )

        manager.record_ai_suggestions(
            [{"recommendation": "Test suggestion; not an approval."}],
            phase="phase2a",
            entity_id="shot_test",
        )

        manager.record_approval(
            phase="phase2a",
            status="BLOCKED",
            evidence={"qc_report": "self-test", "verification": "test-only"},
        )

        test_artifact = Path(temp_dir) / "verified_test_artifact.txt"
        test_artifact.write_text("UDE memory self-test artifact", encoding="utf-8")
        artifact_digest = hashlib.sha256(test_artifact.read_bytes()).hexdigest()
        manager.record_verified_artifact(
            phase="phase2a",
            artifact_id="artifact_test_001",
            path=str(test_artifact),
            sha256=artifact_digest,
            verification="self-test SHA-256 readback",
        )

        try:
            manager.record_verified_artifact(
                phase="phase2a",
                artifact_id="artifact_test_bad",
                path=str(test_artifact),
                sha256="0" * 64,
                verification="must fail",
            )
        except MemoryValidationError:
            pass
        else:
            raise AssertionError("Artifact with an incorrect SHA-256 was accepted.")

        manager.create_snapshot("self_test")
        manager.recover()

        # Reopening without a constructor-supplied ID must recover identity
        # from the authoritative production_initialized event.
        reopened_manager = UDEMemoryManager(temp_dir)
        reopened_manager.recover()
        assert reopened_manager.load_state()["production_id"] == "self-test"

        report = manager.verify_integrity()
        context = manager.get_context(phase="phase2a", entity_id="shot_test")

        assert report["status"] == "PASS", report
        assert report["event_count"] == 11, report
        assert len(context["failures"]) == 1, context
        assert len(context["ai_suggestions"]) == 1, context
        assert context["execution"]["approvals"]["phase2a"]["payload"]["status"] == "BLOCKED"
        assert manager.load_state()["artifacts"]["artifact_test_001"]["status"] == "VERIFIED"

        # Confirm ordinary system events cannot bypass the verifier gate.
        try:
            manager.record_event(
                "approval_recorded",
                phase="phase2a",
                payload={"status": "BLOCKED", "approved": False},
                evidence={"qc_report": "unverified"},
                actor="system",
            )
        except MemoryValidationError:
            pass
        else:
            raise AssertionError("Non-verifier actor was allowed to record approval.")

        # Confirm AI cannot write an approval.
        try:
            manager.record_event(
                "approval_recorded",
                phase="phase2a",
                payload={"status": "PASS", "approved": True},
                evidence={"qc_report": "forbidden"},
                actor="ai",
            )
        except MemoryValidationError:
            pass
        else:
            raise AssertionError("AI was incorrectly allowed to record approval.")

        return {
            "status": "PASS",
            "tests": [
                "initialization",
                "production_identity_replay_after_reopen",
                "event_append_and_hash_chain",
                "confirmed_fact_requires_evidence",
                "event_id_idempotency_and_conflict_detection",
                "batch_append_idempotency_and_conflict_detection",
                "failure_persistence",
                "AI_suggestion_is_unverified",
                "approval_requires_verifier",
                "AI_cannot_approve",
                "recovery_replay",
                "snapshot_creation",
                "artifact_file_and_sha256_verification",
                "context_retrieval",
            ],
            "event_count": report["event_count"],
        }


if __name__ == "__main__":
    result = self_test()
    print(json.dumps(result, indent=2))
