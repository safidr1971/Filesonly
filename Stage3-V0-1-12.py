# UDE — STAGE 03: ATOMIC CLAIMS
# Version: 0.1.12
# Input: verified Stage 02 bundle (02_story_plan.json + manifest + test report)
# Output: 03_atomic_claims.json (ude.atomic_claims.v1)
# Scope: extract candidate factual propositions from story beats only.
# No research, source discovery, evidence extraction, truth determination,
# claim approval, script locking, keyframes, or media generation.
# Runtime: Cell 0 local Ollama only; no paid or hosted inference.
# =============================================================================
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests

STAGE_ID = "03_atomic_claims"
STAGE_VERSION = "0.1.12"
PATCH_REVISION = "profile-bound-adaptive-batched-extraction-recovery-1"
STAGE_SCHEMA = "ude.atomic_claims.v1"
PLAN_SCHEMA = "ude.story_plan.v1"
UDE_ROOT = Path("/kaggle/working/UDE_DOCUMENTARIES")
STAGE2_ROOT = UDE_ROOT / "_stage_development" / "stage_02"
STAGE3_ROOT = UDE_ROOT / "_stage_development" / "stage_03"
READINESS_FILE = Path("/kaggle/working/UDE_OLLAMA_READY.json")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").strip().rstrip("/")
if OLLAMA_BASE_URL and "://" not in OLLAMA_BASE_URL:
    OLLAMA_BASE_URL = "http://" + OLLAMA_BASE_URL
REQUEST_TIMEOUT_SECONDS = int(os.environ.get("UDE_STAGE3_TIMEOUT", "420"))
NUM_CTX = int(os.environ.get("UDE_STAGE3_NUM_CTX", "16384"))
NUM_PREDICT = int(os.environ.get("UDE_STAGE3_NUM_PREDICT", "6000"))
OUTPUT_BATCH_BUDGET_RATIO = float(os.environ.get("UDE_STAGE3_OUTPUT_BATCH_BUDGET_RATIO", "0.55"))
KEEP_ALIVE = os.environ.get("UDE_STAGE3_KEEP_ALIVE", "24h")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)
    return path


def atomic_text(path: Path, content: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    with temp.open("w", encoding="utf-8") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)
    return path


def load_json(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value


def log(message: str, started: float, level: str = "INFO") -> None:
    print(f"[UDE Stage 03 | +{time.monotonic()-started:7.1f}s | {level}] {message}", flush=True)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_json(value: Any) -> str:
    return sha256_text(canonical_json(value))


def settings_review_payload(brief: dict[str, Any]) -> dict[str, Any]:
    return {
        "authoritative_settings": brief.get("authoritative_settings"),
        "settings_provenance": brief.get("settings_provenance"),
        "settings_approval_status": brief.get("settings_approval_status"),
    }


def verify_stage2_profile_contract(plan: dict[str, Any], manifest: dict[str, Any],
                                    run_dir: Path) -> dict[str, Any]:
    """Verify Stage01 profile bytes, canonical identity, and Stage02 user approval receipt."""
    stage_input = manifest.get("input")
    require(isinstance(stage_input, dict), "Stage 02 manifest input handoff is missing.")
    required_paths = ("stage_01_brief_path", "stage_01_manifest_path", "domain_profile_path")
    for key in required_paths:
        require(isinstance(stage_input.get(key), str) and stage_input[key].strip(),
                f"Stage 02 manifest input.{key} is missing.")
    brief_path = Path(stage_input["stage_01_brief_path"]).expanduser().resolve()
    stage1_manifest_path = Path(stage_input["stage_01_manifest_path"]).expanduser().resolve()
    profile_path = Path(stage_input["domain_profile_path"]).expanduser().resolve()
    for path, label in ((brief_path, "Stage 01 project brief"),
                        (stage1_manifest_path, "Stage 01 manifest"),
                        (profile_path, "Stage 01 domain profile")):
        require(path.is_file(), f"{label} is missing: {path}")
    brief = load_json(brief_path)
    stage1_manifest = load_json(stage1_manifest_path)
    profile = load_json(profile_path)

    require(sha256_file(brief_path) == stage_input.get("stage_01_brief_sha256"),
            "Stage 01 project brief SHA-256 differs from the Stage 02 handoff.")
    require(sha256_file(stage1_manifest_path) == stage_input.get("stage_01_manifest_sha256"),
            "Stage 01 producer manifest SHA-256 differs from the Stage 02 handoff.")
    require(sha256_file(profile_path) == stage_input.get("domain_profile_sha256"),
            "Stage 01 domain profile artifact SHA-256 differs from the Stage 02 handoff.")
    require(stage1_manifest.get("stage_id") == "01_understand_request"
            and stage1_manifest.get("status") == "passed",
            "Stage 01 producer manifest is not passed.")
    require(stage1_manifest.get("run_id") == brief_path.parent.name,
            "Stage 01 producer run_id does not match its artifact directory.")
    require(brief.get("project_id") == plan.get("project_id")
            and stage_input.get("project_id") == plan.get("project_id"),
            "Stage 01 brief, Stage 02 manifest, and story-plan project IDs differ.")
    stage1_outputs = stage1_manifest.get("outputs")
    require(isinstance(stage1_outputs, dict), "Stage 01 manifest outputs are missing.")
    require(Path(str(stage1_outputs.get("project_brief", ""))).resolve() == brief_path,
            "Stage 01 manifest points to a different project brief.")
    require(Path(str(stage1_outputs.get("domain_profile", ""))).resolve() == profile_path,
            "Stage 01 manifest points to a different domain profile.")
    inventory = stage1_manifest.get("artifact_inventory")
    require(isinstance(inventory, list) and inventory,
            "Stage 01 manifest artifact inventory is missing.")
    for artifact_path in (brief_path, profile_path):
        rows = [row for row in inventory if isinstance(row, dict)
                and Path(str(row.get("path", ""))).resolve() == artifact_path]
        require(len(rows) == 1, f"Stage 01 inventory does not identify exactly one {artifact_path.name}.")
        require(rows[0].get("sha256") == sha256_file(artifact_path)
                and rows[0].get("bytes") == artifact_path.stat().st_size,
                f"Stage 01 inventory integrity check failed for {artifact_path.name}.")
    stage1_report_path = Path(str(stage1_outputs.get("test_report", ""))).expanduser().resolve()
    require(stage1_report_path.is_file(), "Stage 01 test report referenced by its manifest is missing.")
    stage1_report = load_json(stage1_report_path)
    require(stage1_report.get("stage_id") == "01_understand_request"
            and stage1_report.get("status") == "passed"
            and isinstance(stage1_report.get("live_model_call"), dict)
            and stage1_report["live_model_call"].get("passed") is True,
            "Stage 01 test report does not confirm a passed live model call.")
    require(stage1_report.get("project_brief_sha256", stage1_report.get("brief_sha256")) == sha256_file(brief_path)
            and stage1_report.get("domain_profile_sha256") == sha256_file(profile_path),
            "Stage 01 test report does not bind the exact brief and profile artifacts.")
    report_rows = [row for row in inventory if isinstance(row, dict)
                   and Path(str(row.get("path", ""))).resolve() == stage1_report_path]
    require(len(report_rows) == 1 and report_rows[0].get("sha256") == sha256_file(stage1_report_path)
            and report_rows[0].get("bytes") == stage1_report_path.stat().st_size,
            "Stage 01 test-report inventory integrity check failed.")

    expected_profile_hash = stage_input.get("profile_hash")
    expected_profile_id = stage_input.get("profile_id")
    require(isinstance(expected_profile_hash, str) and len(expected_profile_hash) == 64,
            "Stage 02 handoff has no valid profile_hash.")
    require(profile.get("profile_schema_version") == "ude.domain_profile.v1",
            "Unsupported Stage 01 domain profile schema.")
    require(stage1_manifest.get("profile_id") == profile.get("profile_id")
            and stage1_manifest.get("profile_hash") == profile.get("profile_hash")
            and stage1_manifest.get("profile_schema_version") == profile.get("profile_schema_version"),
            "Stage 01 manifest/profile identity mismatch.")
    require(brief.get("profile_id") == profile.get("profile_id")
            and brief.get("profile_hash") == profile.get("profile_hash"),
            "Stage 01 brief/profile identity mismatch.")
    require(profile.get("project_id") == plan.get("project_id"),
            "Domain profile project_id differs from the story plan.")
    required_profile_fields = {
        "profile_schema_version", "profile_id", "profile_hash", "project_id", "topic",
        "domain_labels", "language", "audience", "geographic_jurisdiction", "time_scope",
        "risk_level", "high_stakes_contexts", "evidence_requirements", "source_preferences",
        "claim_dimensions", "terminology", "policy_rationale", "unresolved_profile_questions",
        "approval_status", "approved_by_user",
    }
    missing_profile_fields = sorted(required_profile_fields - set(profile))
    require(not missing_profile_fields,
            "Domain profile is missing required contract fields: " + ", ".join(missing_profile_fields))
    for field in ("topic", "language", "audience", "risk_level", "policy_rationale"):
        require(isinstance(profile.get(field), str) and profile[field].strip(),
                f"Domain profile {field} must be a non-empty string.")
    for field in ("domain_labels", "high_stakes_contexts", "evidence_requirements",
                  "source_preferences", "claim_dimensions", "terminology", "unresolved_profile_questions"):
        require(isinstance(profile.get(field), list),
                f"Domain profile {field} must be a list.")
    for field in ("domain_labels", "evidence_requirements", "source_preferences", "claim_dimensions"):
        require(bool(profile[field]), f"Domain profile {field} cannot be empty.")
    for field in ("geographic_jurisdiction", "time_scope"):
        require(isinstance(profile.get(field), (str, list, dict)) and bool(profile[field]),
                f"Domain profile {field} must contain a non-empty value.")
    calculated_profile_hash = sha256_json({k: v for k, v in profile.items() if k != "profile_hash"})
    require(profile.get("profile_hash") == expected_profile_hash == calculated_profile_hash,
            "Domain profile canonical content hash mismatch.")
    identity_payload = {k: v for k, v in profile.items()
                        if k not in {"profile_hash", "profile_id", "profile_schema_version"}}
    expected_id = "profile-" + sha256_json(identity_payload)[:24]
    require(profile.get("profile_id") == expected_id == expected_profile_id,
            "Domain profile content-derived profile_id mismatch.")
    require(profile.get("approval_status") == "pending_user_review"
            and profile.get("approved_by_user") is False,
            "Embedded profile approval state changed; preserve the immutable Stage 01 profile.")
    require(plan.get("domain_profile") == profile,
            "Stage 02 embedded domain profile differs from the verified Stage 01 artifact.")
    require(plan.get("topic") == brief.get("authoritative_settings", {}).get("topic"),
            "Stage 02 topic differs from the verified Stage 01 authoritative topic.")
    require(plan.get("profile_id") == profile.get("profile_id")
            and plan.get("profile_hash") == profile.get("profile_hash")
            and plan.get("profile_schema_version") == profile.get("profile_schema_version"),
            "Stage 02 plan profile identity differs from the verified profile.")
    require(manifest.get("profile_id") == profile.get("profile_id")
            and manifest.get("profile_hash") == profile.get("profile_hash")
            and stage_input.get("profile_id") == profile.get("profile_id"),
            "Stage 02 manifest/profile identity mismatch.")

    approval = manifest.get("review_approval")
    require(isinstance(approval, dict), "Stage 02 manifest has no explicit review approval receipt.")
    require(stage_input.get("review_approval") == approval
            and plan.get("profile_review_approval") == approval,
            "Stage 02 approval receipt differs across plan and manifest.")
    require(approval.get("approval_status") == "approved_for_stage_02_story_planning"
            and approval.get("approved_by_user") is True
            and approval.get("approval_method") == "explicit_console_confirmation",
            "Stage 02 explicit user approval is absent or invalid.")
    require(approval.get("profile_id") == profile.get("profile_id")
            and approval.get("profile_hash") == profile.get("profile_hash"),
            "Stage 02 approval receipt is not bound to the verified profile.")
    require(approval.get("scope") ==
            "Stage 02 story planning only; no factual claim or evidence approval.",
            "Stage 02 approval receipt has an unexpected or broadened approval scope.")
    brief_hash = sha256_file(brief_path)
    require(approval.get("project_brief_sha256") == brief_hash
            == stage_input.get("stage_01_brief_sha256"),
            "Stage 02 approval receipt is not bound to the exact project brief.")
    settings_hash = sha256_json(settings_review_payload(brief))
    require(approval.get("settings_sha256") == settings_hash,
            "Stage 02 approval receipt is not bound to the exact reviewed settings.")
    require(isinstance(approval.get("approved_at_utc"), str) and approval["approved_at_utc"].strip(),
            "Stage 02 approval timestamp is missing.")
    require(manifest.get("human_approval_status") == "approved_for_stage_02_story_planning"
            and manifest.get("profile_review_status") == "approved_for_stage_02_story_planning"
            and manifest.get("settings_review_status") == "approved_for_stage_02_story_planning",
            "Stage 02 manifest does not confirm explicit profile/settings review.")
    stage2_scope = manifest.get("scope", {})
    factual_policy = plan.get("factual_content_policy", {})
    require(stage2_scope.get("research_performed") is False
            and stage2_scope.get("factual_claims_approved") is False,
            "Stage 02 manifest incorrectly reports research or factual approval.")
    require(factual_policy.get("research_performed") is False
            and factual_policy.get("claims_approved") is False,
            "Stage 02 plan incorrectly reports research or factual approval.")
    return profile


def verify_stage2_bundle(plan_path: Path, require_profile: bool = True) -> tuple[dict[str, Any], dict[str, Any], Path, Path, dict[str, Any] | None]:
    plan_path = Path(plan_path).expanduser().resolve()
    require(plan_path.is_file(), f"Stage 02 story plan missing: {plan_path}")
    run_dir = plan_path.parent
    manifest_path = run_dir / "stage_02_manifest.json"
    report_path = run_dir / "stage_02_test_report.json"
    require(manifest_path.is_file(), "Stage 02 producer manifest is missing.")
    require(report_path.is_file(), "Stage 02 test report is missing.")
    plan, manifest, report = load_json(plan_path), load_json(manifest_path), load_json(report_path)
    require(plan.get("schema_version") == PLAN_SCHEMA, "Unsupported Stage 02 plan schema.")
    require(plan.get("stage_id") == "02_story_planning" and plan.get("status") == "passed",
            "Input is not a passed Stage 02 story plan.")
    require(manifest.get("stage_id") == "02_story_planning" and manifest.get("status") == "passed",
            "Stage 02 producer manifest is not passed.")
    require(manifest.get("run_id") == run_dir.name, "Stage 02 manifest run_id does not match its directory.")
    outputs = manifest.get("outputs", {})
    require(isinstance(outputs, dict), "Stage 02 manifest outputs are malformed.")
    require(Path(str(outputs.get("story_plan", ""))).resolve() == plan_path,
            "Stage 02 manifest points to a different story plan.")
    require(Path(str(outputs.get("test_report", ""))).resolve() == report_path.resolve(),
            "Stage 02 manifest points to a different test report.")
    require(report.get("stage_id") == "02_story_planning" and report.get("status") == "passed",
            "Stage 02 test report is not passed.")
    expected_hash = outputs.get("story_plan_sha256")
    require(isinstance(expected_hash, str) and len(expected_hash) == 64,
            "Stage 02 manifest has no valid story-plan SHA-256.")
    require(sha256_file(plan_path) == expected_hash, "Stage 02 story-plan SHA-256 mismatch.")
    expected_report_hash = outputs.get("test_report_sha256")
    require(isinstance(expected_report_hash, str) and len(expected_report_hash) == 64,
            "Stage 02 manifest has no valid test-report SHA-256.")
    require(sha256_file(report_path) == expected_report_hash, "Stage 02 test-report SHA-256 mismatch.")
    require(report.get("stage_version") == manifest.get("stage_version") == plan.get("stage_version"),
            "Stage 02 plan, manifest, and test-report versions do not agree.")
    require(isinstance(report.get("offline_tests"), list) and report["offline_tests"],
            "Stage 02 test report has no offline test records.")
    require(all(isinstance(row, dict) and row.get("status") == "passed" for row in report["offline_tests"]),
            "Stage 02 test report contains failed or malformed offline test records.")
    require(report.get("failed") == 0 and report.get("passed") == len(report["offline_tests"])
            and report.get("status") == "passed",
            "Stage 02 offline test report is not completely passed.")
    validate_story_plan_minimal(plan)
    profile = verify_stage2_profile_contract(plan, manifest, run_dir) if require_profile else None
    return plan, manifest, manifest_path, report_path, profile


def discover_stage2_plan() -> Path:
    require(STAGE2_ROOT.is_dir(), f"Stage 02 output root not found: {STAGE2_ROOT}")
    accepted, rejected = [], []
    for candidate in STAGE2_ROOT.glob("*/02_story_plan.json"):
        try:
            verify_stage2_bundle(candidate)
            accepted.append((candidate.stat().st_mtime_ns, candidate))
        except Exception as exc:
            rejected.append(f"{candidate.parent.name}: {type(exc).__name__}: {exc}")
    require(bool(accepted), "No valid Stage 02 bundle found. " + " | ".join(rejected[:8]))
    accepted.sort(key=lambda item: item[0], reverse=True)
    return accepted[0][1]


def validate_story_plan_minimal(plan: dict[str, Any]) -> None:
    require(isinstance(plan.get("project_id"), str) and plan["project_id"].strip(),
            "Story plan project_id is missing.")
    beats = plan.get("beats")
    require(isinstance(beats, list) and beats, "Story plan has no beats.")
    seen = set()
    for index, beat in enumerate(beats, 1):
        require(isinstance(beat, dict), f"Beat {index} is not an object.")
        beat_index = beat.get("beat_index")
        require(isinstance(beat_index, int) and beat_index > 0, f"Beat {index} has invalid beat_index.")
        require(beat_index not in seen, f"Duplicate beat_index: {beat_index}")
        seen.add(beat_index)
        for field in ("title", "narrative_role", "narration_intent", "visual_intent"):
            require(isinstance(beat.get(field), str) and beat[field].strip(),
                    f"Beat {beat_index} missing {field}.")


def beat_source_text(beat: dict[str, Any]) -> str:
    # Only factual narration intent and beat title/role are valid extraction inputs.
    # Visual intent is deliberately excluded to prevent visual prompt contamination.
    fields = ("title", "narrative_role", "narration_intent")
    return "\n".join(str(beat.get(field, "")).strip() for field in fields if str(beat.get(field, "")).strip())


def normalize_for_match(value: str) -> str:
    value = value.casefold().replace("’", "'").replace("‘", "'")
    value = re.sub(r"[^\w\s'-]", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip()


def _find_casefold_span(haystack: str, needle: str) -> int:
    return haystack.casefold().find(needle.casefold())


def validate_assertion_structure(source_text: str, subject: str, predicate: str,
                                 claim_label: str) -> None:
    """Check exact source anchoring and order without an English verb list."""
    subject_pos = _find_casefold_span(source_text, subject)
    predicate_pos = _find_casefold_span(source_text, predicate)
    require(subject_pos >= 0 and predicate_pos >= 0,
            f"{claim_label} subject/predicate must be exact phrases in the source span.")
    require(subject_pos < predicate_pos,
            f"{claim_label} is not a subject-before-predicate source construction.")
    require(predicate_pos >= subject_pos + len(subject),
            f"{claim_label} predicate must follow the subject without overlap.")




def demote_rhetorical_claims(payload: dict[str, Any]) -> dict[str, Any]:
    """Use the profile-language model assessment; no language-specific regexes."""
    claims = []
    framing = list(payload.get("non_factual_framing", []))
    questions = list(payload.get("questions", []))
    unclassified = list(payload.get("unclassified_items", []))
    for claim in payload.get("claims", []):
        assessment = claim.get("linguistic_assessment")
        semantic_status = assessment.get("semantic_status") if isinstance(assessment, dict) else None
        text = str(claim.get("source_text") or claim.get("proposition") or "")
        clause_status = assessment.get("clause_status") if isinstance(assessment, dict) else None
        predicate_status = assessment.get("predicate_status") if isinstance(assessment, dict) else None
        if semantic_status == "rhetorical_or_metaphorical":
            framing.append({"beat_index": claim["beat_index"], "text": text,
                            "reason": "Model assessment classified this source span as rhetorical or metaphorical."})
        elif semantic_status == "question_or_hypothesis":
            questions.append({"beat_index": claim["beat_index"], "text": text})
        elif (semantic_status != "factual_assertion"
              or clause_status != "complete_declarative_assertion"
              or predicate_status != "finite_or_language_equivalent_present"):
            reason = (assessment.get("reason") if isinstance(assessment, dict) else None)
            unclassified.append({"beat_index": claim["beat_index"], "text": text,
                                 "reason": reason or "Model assessment was incomplete or uncertain; retained unresolved."})
        else:
            claims.append(claim)
    return {**payload, "claims": claims, "non_factual_framing": framing,
            "questions": questions, "unclassified_items": unclassified}


def select_recovery_beats(payload: dict[str, Any], plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Select unresolved beats without English directive-word detection."""
    if not payload.get("claims"):
        return list(plan.get("beats", []))
    unresolved = {
        item.get("beat_index") for item in payload.get("unclassified_items", [])
        if isinstance(item, dict) and isinstance(item.get("beat_index"), int)
    }
    return [beat for beat in plan.get("beats", []) if beat.get("beat_index") in unresolved]


def build_recovery_prompt(plan: dict[str, Any], target_beats: list[dict[str, Any]],
                          profile: dict[str, Any] | None = None) -> str:
    """Language-aware recovery over unresolved source wording."""
    profile = profile or plan.get("domain_profile") or {}
    compact = [{
        "beat_index": beat["beat_index"], "title": beat["title"],
        "narrative_role": beat["narrative_role"], "narration_intent": beat["narration_intent"],
    } for beat in target_beats]
    return f'''Focused recovery pass for unresolved story-plan wording.

VERIFIED DOMAIN PROFILE:
{json.dumps(profile, ensure_ascii=False, indent=2)}

SOURCE LANGUAGE:
Use the language identified by the profile. Apply that language's grammar. Do not assume English
word order, English morphology, or an English finite-verb vocabulary.

TASK:
- Review each unresolved beat for a complete, independently meaningful factual assertion
  already present verbatim in the source.
- Return only exact contiguous source_span text. Never add, repair, or paraphrase words.
- Identify exact subject and predicate phrases from the same source_span.
- For every candidate provide linguistic_assessment with:
  language (exactly the profile language),
  clause_status (complete_declarative_assertion / not_a_complete_assertion / uncertain),
  predicate_status (finite_or_language_equivalent_present / absent / uncertain),
  semantic_status (factual_assertion / rhetorical_or_metaphorical / question_or_hypothesis /
  non_assertive), and a concise reason.
- Noun phrases, headings, fragments, questions, hypotheses, metaphors, and editorial directions
  are not factual claims. If uncertain, keep the exact text unresolved.
- Use an open-vocabulary claim_type label suited to the profile; do not use a fixed subject taxonomy.
- Do not use visual_intent as factual source material.
- Return only additional candidate claims not already present in the first extraction.
- Do not repeat, recreate, or reclassify existing framing/questions/unclassified records.
  Python retains them when no new claim is found; if a new claim is found, remaining exact
  source text is preserved by the independent token-coverage audit.

Return JSON only:
{{
  "claims": [{{"beat_index":1,"source_span":"exact clause","subject":"exact subject",
    "predicate":"exact predicate","qualifiers":null,"temporal_scope":null,
    "geographic_scope":null,"claim_type":"open-vocabulary label","research_priority":"high|medium|low",
    "linguistic_assessment":{{"language":"profile language",
      "clause_status":"complete_declarative_assertion",
      "predicate_status":"finite_or_language_equivalent_present",
      "semantic_status":"factual_assertion","reason":"brief rationale"}}}}]
}}

UNRESOLVED BEATS:
{json.dumps(compact, ensure_ascii=False, indent=2)}'''.strip()




def merge_recovery_payload(base: dict[str, Any], recovered: dict[str, Any],
                           target_beats: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge exact recovered claims while retaining non-claim traceability safely."""
    target_ids = {beat["beat_index"] for beat in target_beats}
    for field in ("claims", "non_factual_framing", "questions", "unclassified_items"):
        for item in recovered.get(field, []):
            require(item.get("beat_index") in target_ids,
                    f"Recovery pass added {field} for non-target beat {item.get('beat_index')!r}.")
    recovered_claim_beats = {
        item.get("beat_index") for item in recovered.get("claims", [])
        if isinstance(item, dict) and isinstance(item.get("beat_index"), int)
    }
    merged = {
        "claims": list(base.get("claims", [])),
        "non_factual_framing": [
            item for item in base.get("non_factual_framing", [])
            if item.get("beat_index") not in recovered_claim_beats
        ],
        "questions": [
            item for item in base.get("questions", [])
            if item.get("beat_index") not in recovered_claim_beats
        ],
        "unclassified_items": [
            item for item in base.get("unclassified_items", [])
            if item.get("beat_index") not in recovered_claim_beats
        ],
    }
    for field in ("claims", "non_factual_framing", "questions", "unclassified_items"):
        merged[field].extend(recovered.get(field, []))
    return merged


def validate_research_intent_coverage(payload: dict[str, Any], plan: dict[str, Any]) -> None:
    """Require every beat to be represented without English-specific heuristics."""
    by_beat: dict[int, set[str]] = {}
    for field in ("claims", "non_factual_framing", "questions", "unclassified_items"):
        for item in payload.get(field, []):
            if isinstance(item, dict) and isinstance(item.get("beat_index"), int):
                by_beat.setdefault(item["beat_index"], set()).add(field)
    for beat in plan.get("beats", []):
        beat_index = beat.get("beat_index")
        require(bool(by_beat.get(beat_index)),
                f"Beat {beat_index} has no classification; preserve its exact source wording.")




def calculate_source_coverage(payload: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    """Measure occurrence-aware coverage of every allowed source field.

    Each classification record may cover one source occurrence only. When identical
    wording appears more than once, additional occurrences remain uncovered until
    separately represented. Matching is also global across a beat's title, role and
    narration fields, so one record cannot accidentally cover duplicate wording in
    multiple fields.
    """
    total_tokens = 0
    covered_tokens = 0
    uncovered_segments: list[dict[str, Any]] = []
    per_beat: list[dict[str, Any]] = []

    for beat in plan.get("beats", []):
        beat_index = beat.get("beat_index")
        field_rows: list[dict[str, Any]] = []
        beat_total = 0

        for field in ("title", "narrative_role", "narration_intent"):
            source = str(beat.get(field, "")).strip()
            if not source:
                continue
            raw_tokens = list(re.finditer(r"\S+", source))
            tokens = []
            for raw_token in raw_tokens:
                word = re.search(r"[^\W_]+(?:['’][^\W_]+)*", raw_token.group(), flags=re.UNICODE)
                if word:
                    tokens.append((raw_token, raw_token.start() + word.start(), raw_token.start() + word.end()))
            total_tokens += len(tokens)
            beat_total += len(tokens)
            field_rows.append({"field": field, "source": source, "tokens": tokens, "covered": set()})

        spans: list[str] = []
        for claim in payload.get("claims", []):
            if isinstance(claim, dict) and claim.get("beat_index") == beat_index:
                value = claim.get("source_text")
                if isinstance(value, str) and value:
                    spans.append(value)
        for category in ("non_factual_framing", "questions", "unclassified_items"):
            for item in payload.get(category, []):
                if isinstance(item, dict) and item.get("beat_index") == beat_index:
                    value = item.get("text")
                    if isinstance(value, str) and value:
                        spans.append(value)

        # Assign each record to one occurrence only. Prefer the occurrence that
        # accounts for the most still-uncovered source words; ties use source order.
        for span in spans:
            best = None
            for field_index, row in enumerate(field_rows):
                source = row["source"]
                start_at = 0
                while True:
                    position = source.find(span, start_at)
                    if position < 0:
                        break
                    span_end = position + len(span)
                    newly_covered = {
                        token_index for token_index, (_, word_start, word_end) in enumerate(row["tokens"])
                        if position <= word_start and word_end <= span_end
                        and token_index not in row["covered"]
                    }
                    candidate = (len(newly_covered), -field_index, -position, field_index, newly_covered)
                    if best is None or candidate[:3] > best[:3]:
                        best = candidate
                    start_at = position + 1
            if best is not None and best[0] > 0:
                field_rows[best[3]]["covered"].update(best[4])

        beat_covered = 0
        beat_segments: list[str] = []
        for row in field_rows:
            source, tokens, covered = row["source"], row["tokens"], row["covered"]
            beat_covered += len(covered)
            missing_indices = [i for i in range(len(tokens)) if i not in covered]
            groups: list[list[int]] = []
            for token_index in missing_indices:
                if not groups or token_index != groups[-1][-1] + 1:
                    groups.append([token_index])
                else:
                    groups[-1].append(token_index)
            for group in groups:
                exact_text = source[tokens[group[0]][0].start():tokens[group[-1]][0].end()]
                uncovered_segments.append({
                    "beat_index": beat_index,
                    "text": exact_text,
                    "reason": (
                        "Exact source occurrence was not assigned to another category by extraction; "
                        "preserved verbatim for downstream review. No proposition was inferred."
                    ),
                })
                beat_segments.append(exact_text)

        covered_tokens += beat_covered
        per_beat.append({
            "beat_index": beat_index,
            "source_token_count": beat_total,
            "covered_token_count": beat_covered,
            "uncovered_token_count": beat_total - beat_covered,
            "uncovered_segment_count": len(beat_segments),
        })

    return {
        "source_token_count": total_tokens,
        "covered_token_count": covered_tokens,
        "uncovered_token_count": total_tokens - covered_tokens,
        "preserved_unclassified_segment_count": len(uncovered_segments),
        "per_beat": per_beat,
        "uncovered_segments": uncovered_segments,
    }

def ensure_source_coverage(payload: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    """Preserve every omitted allowed-source token as an exact unclassified excerpt."""
    before = calculate_source_coverage(payload, plan)
    payload.setdefault("unclassified_items", []).extend(before["uncovered_segments"])
    after = calculate_source_coverage(payload, plan)
    require(after["uncovered_token_count"] == 0,
            "Source coverage audit failed to account for every allowed source token.")
    return {
        "source_token_count": after["source_token_count"],
        "covered_token_count": after["covered_token_count"],
        "uncovered_token_count": after["uncovered_token_count"],
        "preserved_unclassified_segment_count": before["preserved_unclassified_segment_count"],
        "per_beat": after["per_beat"],
    }


def validate_linguistic_assessment(claim: dict[str, Any], profile: dict[str, Any]) -> None:
    assessment = claim.get("linguistic_assessment")
    require(isinstance(assessment, dict), "Candidate claim is missing its model linguistic assessment.")
    language = profile.get("language")
    require(isinstance(language, str) and language.strip(), "Verified profile language is missing.")
    require(assessment.get("language") == language,
            "Candidate linguistic assessment language differs from the verified domain profile.")
    require(assessment.get("clause_status") == "complete_declarative_assertion",
            "Candidate is not assessed as a complete declarative assertion.")
    require(assessment.get("predicate_status") == "finite_or_language_equivalent_present",
            "Candidate has no assessed finite predicate or language-equivalent construction.")
    require(assessment.get("semantic_status") == "factual_assertion",
            "Candidate is not assessed as a factual assertion.")
    require(isinstance(assessment.get("reason"), str) and assessment["reason"].strip(),
            "Candidate linguistic assessment requires a rationale.")


def validate_pipeline_ready_payload(payload: dict[str, Any], plan: dict[str, Any],
                                    profile: dict[str, Any] | None = None) -> dict[str, Any]:
    coverage = ensure_source_coverage(payload, plan)
    validate_claim_payload(payload, plan, profile)
    validate_research_intent_coverage(payload, plan)
    require(bool(payload.get("claims")),
            "Stage 03 extracted zero candidate claims. A research documentary cannot hand an empty claim set to Stage 04; "
            "revisit the story-plan wording or extraction result. No claims were invented.")
    if profile is not None:
        for claim in payload["claims"]:
            validate_linguistic_assessment(claim, profile)
    return coverage




def validate_claim_payload(payload: dict[str, Any], plan: dict[str, Any], profile: dict[str, Any] | None = None) -> dict[str, Any]:
    require(isinstance(payload, dict), "Model claims payload must be an object.")
    require(set(payload).issubset({"claims", "non_factual_framing", "questions", "unclassified_items"}),
            "Model returned unsupported top-level fields.")
    claims = payload.get("claims")
    framing = payload.get("non_factual_framing", [])
    questions = payload.get("questions", [])
    unknown = payload.get("unclassified_items", [])
    require(isinstance(claims, list), "claims must be an array.")
    for key, value in (("non_factual_framing", framing), ("questions", questions), ("unclassified_items", unknown)):
        require(isinstance(value, list), f"{key} must be an array.")
    beats = {beat["beat_index"]: beat for beat in plan["beats"]}
    seen = set()
    for idx, claim in enumerate(claims, 1):
        require(isinstance(claim, dict), f"Claim {idx} must be an object.")
        beat_index = claim.get("beat_index")
        require(beat_index in beats, f"Claim {idx} references unknown beat_index {beat_index!r}.")
        for field in ("proposition", "subject", "predicate", "claim_type", "research_priority", "source_text"):
            require(isinstance(claim.get(field), str) and claim[field].strip(),
                    f"Claim {idx} missing non-empty {field}.")
        require(len(claim["claim_type"].strip()) <= 128,
                f"Claim {idx} claim_type exceeds the open-vocabulary label limit.")
        require(claim["research_priority"] in {"high", "medium", "low"},
                f"Claim {idx} has unsupported research_priority.")
        for field in ("qualifiers", "temporal_scope", "geographic_scope"):
            require(field in claim and (claim[field] is None or isinstance(claim[field], str)),
                    f"Claim {idx} has invalid {field}.")
        source_text = claim["source_text"].strip()
        beat_text = beat_source_text(beats[beat_index])
        require(source_text in beat_text,
                f"Claim {idx} source_text is not an exact substring of its beat's allowed text; unsupported addition rejected.")
        normalized_source = normalize_for_match(source_text)
        for field in ("subject", "predicate"):
            token = normalize_for_match(claim[field])
            require(token and token in normalized_source,
                    f"Claim {idx} {field} is not anchored in source_text.")
        validate_assertion_structure(source_text, claim["subject"], claim["predicate"], f"Claim {idx}")
        if profile is not None:
            validate_linguistic_assessment(claim, profile)
        norm_prop = normalize_for_match(claim["proposition"])
        require(len(norm_prop.split()) >= 3, f"Claim {idx} proposition is too short to be falsifiable.")
        # Strong traceability: proposition must be the same ordered wording as its
        # exact source span. Token-set inclusion is unsafe because it permits a
        # model to rearrange source words into a materially different assertion.
        require(norm_prop == normalized_source,
                f"Claim {idx} proposition must match source_text exactly (case/punctuation-insensitive); paraphrase or added wording rejected.")
        require(not source_text.rstrip().endswith("?"),
                f"Claim {idx} converts a source question into a factual assertion; classify it under questions instead.")
        # Exact proposition duplicates within the same beat are rejected; cross-beat repeats
        # are preserved as separate traceability instances and later deduplicated in audit.
        dedupe_key = (beat_index, norm_prop)
        require(dedupe_key not in seen, f"Duplicate atomic claim in beat {beat_index}: {claim['proposition']}")
        seen.add(dedupe_key)
    for key, items in (("non_factual_framing", framing), ("questions", questions), ("unclassified_items", unknown)):
        for idx, item in enumerate(items, 1):
            require(isinstance(item, dict), f"{key}[{idx}] must be an object.")
            require(isinstance(item.get("text"), str) and item["text"].strip(), f"{key}[{idx}] missing text.")
            require(item.get("beat_index") in beats, f"{key}[{idx}] references unknown beat.")
            classification_source = item["text"]
            require(classification_source in beat_source_text(beats[item["beat_index"]]),
                    f"{key}[{idx}] text is not an exact contiguous substring of its beat's allowed text.")
    return payload


def normalize_model_payload(model_payload: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    """Convert model-selected exact source spans into the stable downstream schema.

    The model is deliberately NOT asked to generate proposition and source_text twice.
    Python assigns both fields from one validated source_span, eliminating the duplicated
    generation contract that failed in v0.1.3.
    """
    require(isinstance(model_payload, dict), "Model response root must be an object.")
    allowed_top = {"claims", "non_factual_framing", "questions", "unclassified_items"}
    require(set(model_payload).issubset(allowed_top), "Model returned unsupported top-level fields.")
    claims = model_payload.get("claims")
    require(isinstance(claims, list), "Model claims must be an array.")
    beats = {b["beat_index"]: b for b in plan["beats"]}
    normalized_claims = []
    allowed_claim_fields = {"beat_index", "source_span", "subject", "predicate", "qualifiers",
                            "temporal_scope", "geographic_scope", "claim_type", "research_priority",
                            "linguistic_assessment"}
    for index, item in enumerate(claims, 1):
        require(isinstance(item, dict), f"Model claim {index} must be an object.")
        require(set(item).issubset(allowed_claim_fields),
                f"Model claim {index} contains fields outside the source-span contract.")
        for field in ("beat_index", "source_span", "subject", "predicate", "claim_type", "research_priority"):
            require(field in item, f"Model claim {index} missing {field}.")
        beat_index = item["beat_index"]
        require(beat_index in beats, f"Model claim {index} references unknown beat {beat_index!r}.")
        source_span = item["source_span"]
        require(isinstance(source_span, str) and source_span.strip(),
                f"Model claim {index} source_span must be non-empty text.")
        require(source_span == source_span.strip(),
                f"Model claim {index} source_span contains added boundary whitespace.")
        allowed_text = beat_source_text(beats[beat_index])
        require(source_span in allowed_text,
                f"Model claim {index} source_span is not an exact contiguous substring of allowed beat text.")
        # Deterministic assignment: proposition and source_text can no longer disagree.
        normalized_claim = {
            "beat_index": beat_index,
            "proposition": source_span,
            "subject": item["subject"],
            "predicate": item["predicate"],
            "qualifiers": item.get("qualifiers"),
            "temporal_scope": item.get("temporal_scope"),
            "geographic_scope": item.get("geographic_scope"),
            "claim_type": item["claim_type"],
            "research_priority": item["research_priority"],
            "source_text": source_span,
            "linguistic_assessment": item.get("linguistic_assessment"),
        }
        normalized_claims.append(normalized_claim)
    return {
        "claims": normalized_claims,
        "non_factual_framing": model_payload.get("non_factual_framing", []),
        "questions": model_payload.get("questions", []),
        "unclassified_items": model_payload.get("unclassified_items", []),
    }


def normalize_recovery_payload(model_payload: dict[str, Any], plan: dict[str, Any],
                               target_beats: list[dict[str, Any]],
                               profile: dict[str, Any] | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate recovery candidates independently; reject bad candidates without
    discarding other exact candidates or replacing the original unresolved source text.

    A malformed response envelope is a response-level failure. Within a valid envelope,
    each candidate and classification row is isolated and recorded if rejected.
    """
    require(isinstance(model_payload, dict), "Recovery response root must be an object.")
    allowed_top = {"claims", "non_factual_framing", "questions", "unclassified_items"}
    require(set(model_payload).issubset(allowed_top), "Recovery returned unsupported top-level fields.")
    require(isinstance(model_payload.get("claims"), list), "Recovery claims must be an array.")

    target_by_id = {beat["beat_index"]: beat for beat in target_beats}
    rejected: list[dict[str, Any]] = []
    result: dict[str, Any] = {
        "claims": [], "non_factual_framing": [], "questions": [], "unclassified_items": []
    }
    seen_claims: set[tuple[int, str]] = set()

    for index, item in enumerate(model_payload["claims"], 1):
        beat_index = item.get("beat_index") if isinstance(item, dict) else None
        try:
            require(isinstance(item, dict), f"Recovery claim {index} must be an object.")
            require(beat_index in target_by_id,
                    f"Recovery claim {index} references a non-target beat {beat_index!r}.")
            source_span = item.get("source_span")
            require(isinstance(source_span, str) and source_span,
                    f"Recovery claim {index} source_span must be non-empty text.")
            require(source_span == source_span.strip(),
                    f"Recovery claim {index} source_span contains added boundary whitespace.")
            # Keep the original strict exact-substring adapter unchanged.
            one = normalize_model_payload({
                "claims": [item], "non_factual_framing": [], "questions": [], "unclassified_items": []
            }, plan)
            one = demote_rhetorical_claims(one)
            validate_claim_payload(one, plan, profile)
            claim = one["claims"][0] if one["claims"] else None
            if claim is None:
                rejected.append({"category": "claims", "index": index, "beat_index": beat_index,
                                 "reason": "Candidate was demoted as rhetorical framing."})
                continue
            dedupe_key = (beat_index, normalize_for_match(claim["source_text"]))
            require(dedupe_key not in seen_claims, "Duplicate recovery candidate for the same beat.")
            seen_claims.add(dedupe_key)
            result["claims"].append(claim)
        except (ValueError, TypeError, KeyError) as exc:
            rejected.append({"category": "claims", "index": index, "beat_index": beat_index,
                             "reason": f"{type(exc).__name__}: {exc}"})

    for category in ("non_factual_framing", "questions", "unclassified_items"):
        rows = model_payload.get(category, [])
        require(isinstance(rows, list), f"Recovery {category} must be an array.")
        for index, item in enumerate(rows, 1):
            beat_index = item.get("beat_index") if isinstance(item, dict) else None
            try:
                require(isinstance(item, dict), f"Recovery {category}[{index}] must be an object.")
                require(beat_index in target_by_id,
                        f"Recovery {category}[{index}] references a non-target beat {beat_index!r}.")
                text_value = item.get("text")
                require(isinstance(text_value, str) and text_value.strip(),
                        f"Recovery {category}[{index}] has no text.")
                require(text_value == text_value.strip(),
                        f"Recovery {category}[{index}] text contains boundary whitespace.")
                allowed_text = beat_source_text(target_by_id[beat_index])
                require(text_value in allowed_text,
                        f"Recovery {category}[{index}] text is not an exact substring of its source beat.")
                copied = dict(item)
                result[category].append(copied)
            except (ValueError, TypeError, KeyError) as exc:
                rejected.append({"category": category, "index": index, "beat_index": beat_index,
                                 "reason": f"{type(exc).__name__}: {exc}"})

    # A candidate that was rejected is deliberately not rewritten or replaced here.
    # merge_recovery_payload restores the original unresolved marker for any target beat
    # for which the recovery response supplied no valid classification.
    return result, rejected


def normalize_correction_payload(model_payload: dict[str, Any], plan: dict[str, Any],
                                 profile: dict[str, Any] | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Isolate correction entries; reject invalid rows and preserve their source text.

    The correction response is not trusted more than the first response. Each candidate
    is checked independently using the same strict recovery adapter. Rejected or omitted
    source text is restored verbatim by the source-coverage audit; no paraphrase is accepted.
    """
    normalized, rejected = normalize_recovery_payload(model_payload, plan, plan["beats"], profile)
    normalized = demote_rhetorical_claims(normalized)
    coverage = ensure_source_coverage(normalized, plan)
    validate_claim_payload(normalized, plan, profile)
    require(coverage["uncovered_token_count"] == 0,
            "Correction recovery failed to preserve every allowed source token.")
    return normalized, rejected


def build_prompt(plan: dict[str, Any], profile: dict[str, Any] | None = None) -> str:
    profile = profile or plan.get("domain_profile")
    require(isinstance(profile, dict), "A verified domain profile is required to build the Stage 03 prompt.")
    compact_beats = [{
        "beat_index": beat["beat_index"], "title": beat["title"],
        "narrative_role": beat["narrative_role"], "narration_intent": beat["narration_intent"],
        "visual_intent_EXCLUDE_FROM_FACTUAL_EXTRACTION": beat["visual_intent"],
    } for beat in plan["beats"]]
    return f'''Extract candidate factual propositions from this verified story plan.

VERIFIED DOMAIN PROFILE:
{json.dumps(profile, ensure_ascii=False, indent=2)}

LANGUAGE AND GRAMMAR:
- Source language: {profile.get("language", "")}
- Apply the grammar of that language. Do not use an English-only verb list, English morphology,
  or assumed English word order.
- Use profile terminology and claim_dimensions to identify relevant factual dimensions and
  preserve domain-specific distinctions. Use risk_level, high_stakes_contexts, and
  evidence_requirements to guide cautious claim granularity and triage only; do not treat
  them as evidence that any proposition is true.
- Every candidate must include linguistic_assessment with language (exactly the profile language),
  clause_status (complete_declarative_assertion / not_a_complete_assertion / uncertain),
  predicate_status (finite_or_language_equivalent_present / absent / uncertain),
  semantic_status (factual_assertion / rhetorical_or_metaphorical / question_or_hypothesis /
  non_assertive), and a concise reason.
- Only complete declarative factual assertions with a finite predicate or language-equivalent
  construction belong in claims.

SOURCE-SPAN CONTRACT:
- Extraction only: do not research, fact-check, infer, or use outside knowledge.
- Only title, narrative_role, and narration_intent are factual source fields.
  visual_intent is context only and MUST NOT be used as source text.
- Return one exact contiguous source_span copied character-for-character.
  Python assigns proposition = source_span = source_text.
- Subject and predicate must be exact phrases inside the source_span, with subject before predicate.
- Do not add, replace, conjugate, infer, repair, paraphrase, or normalize source wording.
- Topic labels, fragments, questions, hypotheses, metaphors, and editorial directions are not claims.
  Preserve them in non_factual_framing, questions, or unclassified_items.
- Use claim_type as an open-vocabulary descriptive label guided by profile claim_dimensions;
  do not use a fixed subject taxonomy.
- research_priority is only a relative triage level, not a truth judgment.
- Account for every source field using exact source spans. If uncertain, leave text unresolved.
- All candidates remain unapproved. No research, evidence extraction, or truth determination.

JSON ONLY:
{{
  "claims": [{{"beat_index":1,"source_span":"exact clause","subject":"exact subject",
    "predicate":"exact predicate","qualifiers":null,"temporal_scope":null,"geographic_scope":null,
    "claim_type":"open-vocabulary descriptive label","research_priority":"high|medium|low",
    "linguistic_assessment":{{"language":"{profile.get('language', '')}",
      "clause_status":"complete_declarative_assertion",
      "predicate_status":"finite_or_language_equivalent_present",
      "semantic_status":"factual_assertion","reason":"brief rationale"}}}}],
  "non_factual_framing": [{{"beat_index":1,"text":"exact text","reason":"..."}}],
  "questions": [{{"beat_index":1,"text":"exact question"}}],
  "unclassified_items": [{{"beat_index":1,"text":"exact text","reason":"..."}}]
}}

VERIFIED STORY BEATS:
{json.dumps(compact_beats, ensure_ascii=False, indent=2)}'''.strip()




def ollama_preflight(model: str, started: float) -> dict[str, Any]:
    require(READINESS_FILE.is_file(), f"Cell 0 readiness file missing: {READINESS_FILE}")
    ready = load_json(READINESS_FILE)
    require(ready.get("status") == "ready", "Cell 0 readiness status is not ready.")
    require(ready.get("primary_model") == model, "Stage 02 primary model and Cell 0 primary model differ.")
    require(int(ready.get("num_ctx", -1)) == NUM_CTX, "Cell 0 context does not match Stage 03 context.")
    require(str(ready.get("keep_alive")) == KEEP_ALIVE, "Cell 0 keep_alive does not match Stage 03 setting.")
    version = requests.get(f"{OLLAMA_BASE_URL}/api/version", timeout=20)
    version.raise_for_status()
    tags = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=20)
    tags.raise_for_status()
    names = {item.get("name") for item in tags.json().get("models", [])}
    require(model in names or any(str(name).startswith(model + ":") for name in names if name),
            f"Required model is not installed: {model}")
    ps = requests.get(f"{OLLAMA_BASE_URL}/api/ps", timeout=20)
    ps.raise_for_status()
    resident = [item.get("name") for item in ps.json().get("models", [])]
    require(any(name == model or str(name).startswith(model + ":") for name in resident),
            f"Required model is not resident: {model}")
    log(f"Cell 0/Ollama preflight passed; model={model}; resident={resident}.", started)
    return {"ollama_version": version.json().get("version"), "model": model,
            "num_ctx": NUM_CTX, "keep_alive": KEEP_ALIVE, "resident_models": resident}


def call_ollama(model: str, prompt: str, started: float) -> tuple[str, dict[str, Any]]:
    """Stream a response and return truncation metadata without discarding partial text."""
    payload = {"model": model, "messages": [
        {"role": "system", "content": "You extract atomic factual candidate claims and return schema-valid JSON only."},
        {"role": "user", "content": prompt}], "format": "json", "stream": True,
        "keep_alive": KEEP_ALIVE,
        "options": {"temperature": 0.1, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT}}
    log(f"Starting local Ollama extraction; timeout={REQUEST_TIMEOUT_SECONDS}s; num_ctx={NUM_CTX}; num_predict={NUM_PREDICT}.", started)
    response = requests.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload, stream=True,
                             timeout=(20, REQUEST_TIMEOUT_SECONDS))
    response.raise_for_status()
    chunks, done_reason, prompt_tokens, generated_tokens = [], None, None, None
    last_status = time.monotonic()
    try:
        for raw_line in response.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            item = json.loads(raw_line)
            message = item.get("message", {})
            if isinstance(message, dict) and message.get("content"):
                chunks.append(message["content"])
            if item.get("done"):
                done_reason = item.get("done_reason")
                prompt_tokens = item.get("prompt_eval_count")
                generated_tokens = item.get("eval_count")
                break
            if time.monotonic() - last_status >= 15:
                log(f"Model running; received {sum(map(len, chunks))} characters.", started)
                last_status = time.monotonic()
    finally:
        response.close()
    raw = "".join(chunks).strip()
    require(bool(raw), "Ollama returned empty output; no automatic retry is permitted.")
    metrics = {"done_reason": done_reason, "prompt_tokens": prompt_tokens,
               "generated_tokens": generated_tokens, "response_chars": len(raw),
               "response_sha256": sha256_text(raw), "truncated": done_reason == "length"}
    if metrics["truncated"]:
        log(f"Ollama reached num_predict with {len(raw)} partial response characters; response preserved for split/recovery.", started, "WARN")
    return raw, metrics


def estimate_batch_output_tokens(beat: dict[str, Any]) -> int:
    """Conservative generic estimate based on source size plus per-record JSON overhead."""
    source_chars = sum(len(str(beat.get(field, ""))) for field in
                       ("title", "narrative_role", "narration_intent"))
    return 160 + math.ceil(source_chars / 2.0)


def partition_beats_for_output(beats: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Build dynamic batches from estimated response size, never from topic or beat count."""
    require(bool(beats), "Cannot create an extraction batch from an empty beat list.")
    ratio = min(max(OUTPUT_BATCH_BUDGET_RATIO, 0.20), 0.80)
    budget = max(256, int(NUM_PREDICT * ratio))
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_estimate = 0
    for beat in beats:
        estimate = estimate_batch_output_tokens(beat)
        if current and current_estimate + estimate > budget:
            batches.append(current)
            current, current_estimate = [], 0
        current.append(beat)
        current_estimate += estimate
    if current:
        batches.append(current)
    return batches


def plan_for_beats(plan: dict[str, Any], beats: list[dict[str, Any]]) -> dict[str, Any]:
    subset = dict(plan)
    subset["beats"] = list(beats)
    return subset


def extract_initial_batches(model: str, plan: dict[str, Any], profile: dict[str, Any],
                            output_dir: Path, started: float,
                            attempt_records: list[dict[str, Any]], response_paths: list[Path]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract independently validated batches; split only when Ollama truncates."""
    merged = {"claims": [], "non_factual_framing": [], "questions": [], "unclassified_items": []}
    batch_metrics: list[dict[str, Any]] = []
    response_number = 0

    def process(beats: list[dict[str, Any]], lineage: str) -> None:
        nonlocal response_number
        batch_plan = plan_for_beats(plan, beats)
        log(f"Extraction batch {lineage}: {len(beats)} beat(s), indices {beats[0]['beat_index']}–{beats[-1]['beat_index']}.", started)
        prompt = build_prompt(batch_plan, profile)
        raw, metrics = call_ollama(model, prompt, started)
        response_number += 1
        response_path = output_dir / f"stage_03_model_response_{lineage}_{response_number:03d}.txt"
        atomic_text(response_path, raw)
        response_paths.append(response_path)
        record = {"attempt": lineage, "response_path": str(response_path),
                  "response_sha256": sha256_text(raw), "response_chars": len(raw),
                  "metrics": metrics, "beat_indices": [b["beat_index"] for b in beats],
                  "validation_status": "pending"}
        attempt_records.append(record)
        if metrics.get("truncated"):
            record["validation_status"] = "truncated_preserved"
            if len(beats) == 1:
                raise ValueError(
                    f"Ollama truncated a single-beat batch {beats[0]['beat_index']}; partial response saved at {response_path}. "
                    "No incomplete response was accepted. Review source length/model capacity before retrying."
                )
            midpoint = len(beats) // 2
            log(f"Truncated batch ({len(beats)} beats) preserved; splitting into {midpoint} + {len(beats)-midpoint} beats.", started, "WARN")
            process(beats[:midpoint], lineage + "a")
            process(beats[midpoint:], lineage + "b")
            record["validation_status"] = "recovered_by_smaller_batches"
            return
        try:
            model_payload = parse_json(raw)
            normalized = normalize_model_payload(model_payload, batch_plan)
            normalized = demote_rhetorical_claims(normalized)
            ensure_source_coverage(normalized, batch_plan)
            validate_claim_payload(normalized, batch_plan, profile)
            validate_research_intent_coverage(normalized, batch_plan)
            record["validation_status"] = "passed"
        except (json.JSONDecodeError, ValueError) as exc:
            record["validation_status"] = "correction_required"
            record["validation_error"] = f"{type(exc).__name__}: {exc}"
            log(f"Batch {lineage} response failed validation; one constrained batch-local correction is allowed: {exc}", started, "WARN")
            correction_prompt = (prompt + "\n\nCORRECTION REQUIRED. The previous batch JSON failed validation: " + str(exc) +
                "\nReturn only the exact source-span JSON schema. Do NOT include proposition or source_text fields. Return exact source_span, subject and predicate spans, and the required linguistic_assessment in the verified profile language. If wording is not a complete declarative factual assertion, preserve it as framing, a question, or unclassified text. Do not paraphrase or complete it.")
            raw2, metrics2 = call_ollama(model, correction_prompt, started)
            response_number += 1
            response2_path = output_dir / f"stage_03_model_response_{lineage}_correction_{response_number:03d}.txt"
            atomic_text(response2_path, raw2)
            response_paths.append(response2_path)
            correction_record = {"attempt": lineage + "_correction", "response_path": str(response2_path),
                                 "response_sha256": sha256_text(raw2), "response_chars": len(raw2),
                                 "metrics": metrics2, "beat_indices": [b["beat_index"] for b in beats],
                                 "validation_status": "pending"}
            attempt_records.append(correction_record)
            if metrics2.get("truncated"):
                correction_record["validation_status"] = "truncated_preserved"
                if len(beats) == 1:
                    raise ValueError(f"Correction response truncated for single beat {beats[0]['beat_index']}; partial response saved at {response2_path}.")
                midpoint = len(beats) // 2
                log(f"Truncated correction for {len(beats)} beats preserved; splitting the original batch.", started, "WARN")
                process(beats[:midpoint], lineage + "a")
                process(beats[midpoint:], lineage + "b")
                record["validation_status"] = "recovered_by_smaller_batches"
                return
            try:
                correction_payload = parse_json(raw2)
                normalized, correction_rejections = normalize_correction_payload(correction_payload, batch_plan, profile)
                validate_research_intent_coverage(normalized, batch_plan)
                correction_record["rejected_candidates"] = correction_rejections
                correction_record["rejected_candidate_count"] = len(correction_rejections)
                correction_record["validation_status"] = "passed_with_rejections" if correction_rejections else "passed"
            except (json.JSONDecodeError, ValueError) as correction_exc:
                correction_record["validation_status"] = "failed"
                correction_record["validation_error"] = f"{type(correction_exc).__name__}: {correction_exc}"
                raise ValueError(f"Batch {lineage} correction failed ({correction_exc}); raw response saved at {response2_path}.") from correction_exc
        for key in merged:
            merged[key].extend(normalized.get(key, []))
        batch_metrics.append({"lineage": lineage, "beat_indices": [b["beat_index"] for b in beats],
                              "metrics": metrics})

    initial_batches = partition_beats_for_output(plan["beats"])
    log(f"Adaptive extraction: {len(plan['beats'])} beats in {len(initial_batches)} output-budgeted batch(es); estimated output budget={max(256, int(NUM_PREDICT * min(max(OUTPUT_BATCH_BUDGET_RATIO, 0.20), 0.80)))} tokens per batch.", started)
    for index, batch in enumerate(initial_batches, 1):
        process(batch, f"initial_{index:03d}")
    return merged, {"batch_count": len(batch_metrics), "batches": batch_metrics,
                    "output_budget_ratio": OUTPUT_BATCH_BUDGET_RATIO}


def extract_recovery_batches(model: str, plan: dict[str, Any], beats: list[dict[str, Any]],
                             profile: dict[str, Any], output_dir: Path, started: float,
                             attempt_records: list[dict[str, Any]], response_paths: list[Path]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run focused recovery in bounded batches, preserving each raw response."""
    combined = {"claims": [], "non_factual_framing": [], "questions": [], "unclassified_items": []}
    rejected: list[dict[str, Any]] = []
    batch_metrics = []
    response_number = 0

    def process(batch: list[dict[str, Any]], lineage: str) -> None:
        nonlocal response_number
        log(f"Focused-recovery batch {lineage}: {len(batch)} beat(s), indices {batch[0]['beat_index']}–{batch[-1]['beat_index']}.", started)
        prompt = build_recovery_prompt(plan, batch, profile)
        raw, metrics = call_ollama(model, prompt, started)
        response_number += 1
        response_path = output_dir / f"stage_03_model_response_recovery_{lineage}_{response_number:03d}.txt"
        atomic_text(response_path, raw)
        response_paths.append(response_path)
        record = {"attempt": "focused_recovery_" + lineage, "response_path": str(response_path),
                  "response_sha256": sha256_text(raw), "response_chars": len(raw), "metrics": metrics,
                  "beat_indices": [b["beat_index"] for b in batch], "validation_status": "pending"}
        attempt_records.append(record)
        if metrics.get("truncated"):
            record["validation_status"] = "truncated_preserved"
            if len(batch) == 1:
                raise ValueError(f"Focused recovery truncated for single beat {batch[0]['beat_index']}; partial response saved at {response_path}.")
            midpoint = len(batch) // 2
            log(f"Truncated recovery batch ({len(batch)} beats) preserved; splitting into smaller batches.", started, "WARN")
            process(batch[:midpoint], lineage + "a")
            process(batch[midpoint:], lineage + "b")
            record["validation_status"] = "recovered_by_smaller_batches"
            return
        model_payload = parse_json(raw)
        recovered, rows = normalize_recovery_payload(model_payload, plan, batch, profile)
        recovered = demote_rhetorical_claims(recovered)
        validate_claim_payload(recovered, plan_for_beats(plan, batch), profile)
        for key in combined:
            combined[key].extend(recovered.get(key, []))
        rejected.extend(rows)
        record["validation_status"] = "passed_with_rejections" if rows else "passed"
        record["rejected_candidate_count"] = len(rows)
        batch_metrics.append({"lineage": lineage, "beat_indices": [b["beat_index"] for b in batch], "metrics": metrics})

    batches = partition_beats_for_output(beats)
    for index, batch in enumerate(batches, 1):
        process(batch, f"{index:03d}")
    return combined, rejected, {"batch_count": len(batch_metrics), "batches": batch_metrics}


def parse_json(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    result = json.loads(cleaned)
    require(isinstance(result, dict), "Model JSON root must be an object.")
    return result


def assign_stable_ids(payload: dict[str, Any], project_id: str) -> dict[str, Any]:
    # IDs are deterministic for same project + beat + normalized proposition.
    claims = []
    seen_global: dict[str, str] = {}
    for claim in payload["claims"]:
        normalized = normalize_for_match(claim["proposition"])
        identity = f"{project_id}|{claim['beat_index']}|{normalized}"
        claim_id = "clm_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
        duplicate_of = None
        cross_identity = f"{project_id}|{normalized}"
        if cross_identity in seen_global:
            duplicate_of = seen_global[cross_identity]
        else:
            seen_global[cross_identity] = claim_id
        claims.append({
            "claim_id": claim_id,
            "beat_index": claim["beat_index"],
            "proposition": claim["proposition"].strip(),
            "subject": claim["subject"].strip(),
            "predicate": claim["predicate"].strip(),
            "qualifiers": claim.get("qualifiers"),
            "temporal_scope": claim.get("temporal_scope"),
            "geographic_scope": claim.get("geographic_scope"),
            "claim_type": claim["claim_type"],
            "research_priority": claim["research_priority"],
            "source_text": claim["source_text"].strip(),
            "linguistic_assessment": claim.get("linguistic_assessment"),
            "duplicate_of": duplicate_of,
            "approval_status": "not_approved",
        })
    return {**payload, "claims": claims}


def build_output(payload: dict[str, Any], plan: dict[str, Any], plan_path: Path,
                 manifest_path: Path, model: str, runtime: dict[str, Any], metrics: dict[str, Any],
                 profile_path: Path | None = None) -> dict[str, Any]:
    payload = assign_stable_ids(payload, str(plan["project_id"]))
    beat_map = {beat["beat_index"]: beat for beat in plan["beats"]}
    claims_by_beat = {index: [] for index in beat_map}
    for claim in payload["claims"]:
        claims_by_beat[claim["beat_index"]].append(claim["claim_id"])
    beat_traceability = []
    for index, beat in beat_map.items():
        beat_traceability.append({
            "beat_index": index,
            "title": beat["title"],
            "candidate_claim_ids": claims_by_beat[index],
            "framing_item_indexes": [i for i, item in enumerate(payload.get("non_factual_framing", [])) if item.get("beat_index") == index],
            "question_item_indexes": [i for i, item in enumerate(payload.get("questions", [])) if item.get("beat_index") == index],
            "unclassified_item_indexes": [i for i, item in enumerate(payload.get("unclassified_items", [])) if item.get("beat_index") == index],
            "has_factual_candidate": bool(claims_by_beat[index]),
            "no_claim_reason": "No explicit factual proposition identified in allowed narrative text; review framing/questions separately." if not claims_by_beat[index] else None,
        })
    return {
        "schema_version": STAGE_SCHEMA, "stage_id": STAGE_ID,
        "stage_version": STAGE_VERSION, "status": "passed",
        "project_id": plan["project_id"], "topic": plan.get("topic"),
        "claims": payload["claims"],
        "non_factual_framing": payload.get("non_factual_framing", []),
        "questions": payload.get("questions", []),
        "unclassified_items": payload.get("unclassified_items", []),
        "beat_traceability": beat_traceability,
        "policy": {"research_performed": False, "sources_discovered": False,
                   "evidence_extracted": False, "claims_approved": False,
                   "script_locked": False,
                   "note": "These are candidate propositions extracted from story-plan text, not verified facts."},
        "provenance": {"implementation_revision": PATCH_REVISION,
                       "profile_id": plan.get("profile_id"), "profile_hash": plan.get("profile_hash"),
                       "profile_schema_version": plan.get("profile_schema_version"),
                       "domain_profile_path": str(profile_path) if profile_path else None,
                       "domain_profile_artifact_sha256": sha256_file(profile_path) if profile_path and profile_path.is_file() else None,
                       "input_stage_id": "02_story_planning", "input_stage_version": plan.get("stage_version"),
                       "input_story_plan_path": str(plan_path), "input_story_plan_sha256": sha256_file(plan_path),
                       "input_stage_02_manifest_path": str(manifest_path),
                       "input_stage_02_manifest_sha256": sha256_file(manifest_path),
                       "model": model, "ollama_version": runtime.get("ollama_version"),
                       "model_response_sha256": metrics.get("response_sha256")},
        "created_at_utc": utc_now(),
    }


def offline_tests() -> list[dict[str, Any]]:
    results = []
    def test(name: str, fn) -> None:
        try:
            fn(); results.append({"name": name, "status": "passed"})
        except Exception as exc:
            results.append({"name": name, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
    def fixture_plan():
        return {"project_id": "fixture-project", "beats": [
            {"beat_index": 1, "title": "The device formed from components", "narrative_role": "Scientific explanation",
             "narration_intent": "The device formed from components after an assembly event.", "visual_intent": "A glowing cinematic process scene."},
            {"beat_index": 2, "title": "A mystery remains", "narrative_role": "Suspenseful transition",
             "narration_intent": "Could the process explain the device's composition?", "visual_intent": "A dramatic device-related close-up."},
            {"beat_index": 3, "title": "A cosmic dance", "narrative_role": "Poetic framing",
             "narration_intent": "The young worlds danced through a sea of fire.", "visual_intent": "Flames and planets."},
        ]}
    def claim_fixture():
        return {"claims": [{"beat_index": 1, "proposition": "The device formed from components after an assembly event.",
            "subject": "The device", "predicate": "formed", "qualifiers": "after an assembly event",
            "temporal_scope": None, "geographic_scope": None, "claim_type": "scientific",
            "research_priority": "high", "source_text": "The device formed from components after an assembly event."}],
            "non_factual_framing": [{"beat_index": 3, "text": "The young worlds danced through a sea of fire.", "reason": "poetic/metaphorical"}],
            "questions": [{"beat_index": 2, "text": "Could the process explain the device's composition?"}], "unclassified_items": []}
    test("accepts one atomic proposition anchored to exact beat text", lambda: validate_claim_payload(claim_fixture(), fixture_plan()))
    def rejects_reordered_source_vocabulary():
        payload = claim_fixture()
        payload["claims"][0]["proposition"] = "an assembly event formed the device from components."
        try:
            validate_claim_payload(payload, fixture_plan())
        except ValueError as exc:
            require("match source_text exactly" in str(exc), "Unexpected rejection reason.")
            return
        raise AssertionError("Reordered source vocabulary was accepted as an equivalent claim.")
    test("rejects proposition assembled by rearranging source words", rejects_reordered_source_vocabulary)
    def accepts_case_and_punctuation_only_variation():
        payload = claim_fixture()
        payload["claims"][0]["proposition"] = "THE DEVICE FORMED FROM COMPONENTS AFTER AN ASSEMBLY EVENT!"
        validate_claim_payload(payload, fixture_plan())
    test("allows only case and punctuation normalization, not paraphrase", accepts_case_and_punctuation_only_variation)
    def rejects_question_as_claim():
        plan = fixture_plan()
        payload = claim_fixture()
        payload["claims"][0].update({"proposition": "Could the process explain the device's composition?",
            "subject": "the process", "predicate": "explain",
            "source_text": "Could the process explain the device's composition?", "beat_index": 2})
        try:
            validate_claim_payload(payload, plan)
        except ValueError as exc:
            require("source question" in str(exc), "Unexpected question rejection reason.")
            return
        raise AssertionError("A question was accepted as an asserted factual claim.")
    test("keeps questions out of factual claims", rejects_question_as_claim)
    def compound_split():
        payload = claim_fixture(); payload["claims"].append({**payload["claims"][0], "proposition": "The device formed from components and source body retained the components.", "subject": "The device", "predicate": "formed"})
        # The source anchor and subject/predicate are present, but the output remains one compound claim.
        require(" and " in payload["claims"][1]["proposition"], "Fixture is not compound.")
        # The validator intentionally rejects proposition that extends beyond the exact source text.
        try: validate_claim_payload(payload, fixture_plan())
        except ValueError: return
        raise AssertionError("Compound proposition with unsupported second clause was accepted.")
    test("rejects unsupported added proposition instead of silently accepting a compound", compound_split)
    def duplicate_same_beat():
        payload = claim_fixture(); payload["claims"].append(dict(payload["claims"][0]))
        try: validate_claim_payload(payload, fixture_plan())
        except ValueError as exc:
            require("Duplicate atomic claim" in str(exc), "Unexpected duplicate rejection."); return
        raise AssertionError("Duplicate claim was accepted.")
    test("rejects duplicate atomic claims within the same beat", duplicate_same_beat)
    def rejects_non_exact_source():
        payload = claim_fixture(); payload["claims"][0]["source_text"] = "The device formed from components after an assembly event in 1900."
        try: validate_claim_payload(payload, fixture_plan())
        except ValueError: return
        raise AssertionError("Non-source text was accepted.")
    test("rejects source text not present verbatim in the beat", rejects_non_exact_source)

    def rejects_added_boundary_whitespace_in_model_span():
        plan = fixture_plan()
        payload = {"claims": [{"beat_index": 1,
            "source_span": " The device formed from components after an assembly event.",
            "subject": "The device", "predicate": "formed",
            "claim_type": "mechanism", "research_priority": "high"}],
            "non_factual_framing": [], "questions": [], "unclassified_items": []}
        try:
            normalize_model_payload(payload, plan)
        except ValueError as exc:
            require("boundary whitespace" in str(exc), "Unexpected exact-span rejection.")
            return
        raise AssertionError("Model-added boundary whitespace was silently normalized.")
    test("rejects boundary whitespace instead of normalizing an inexact source span",
         rejects_added_boundary_whitespace_in_model_span)
    def visual_only_not_source():
        payload = claim_fixture(); payload["claims"][0]["source_text"] = "A glowing cinematic process scene."
        try: validate_claim_payload(payload, fixture_plan())
        except ValueError: return
        raise AssertionError("Visual intent was accepted as factual source.")
    test("prevents visual-intent contamination", visual_only_not_source)
    def classification_text_must_be_an_exact_source_span():
        plan = fixture_plan()
        payload = claim_fixture()
        payload["non_factual_framing"][0]["text"] = "The worlds moved through fire."
        try:
            validate_claim_payload(payload, plan)
        except ValueError as exc:
            require("exact contiguous substring" in str(exc), "Unexpected classification-span rejection.")
            return
        raise AssertionError("Paraphrased framing text was accepted without source traceability.")
    test("requires framing, question, and unresolved text to remain exact source substrings",
         classification_text_must_be_an_exact_source_span)
    def question_not_assertion():
        payload = claim_fixture(); payload["claims"][0]["beat_index"] = 2
        try: validate_claim_payload(payload, fixture_plan())
        except ValueError: return
        raise AssertionError("Claim with source text not anchored to question beat was accepted.")
    test("question is not silently converted into a factual assertion", question_not_assertion)
    def traceability():
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            plan_file, manifest_file = Path(td) / "plan.json", Path(td) / "manifest.json"
            plan_file.write_text("{}", encoding="utf-8"); manifest_file.write_text("{}", encoding="utf-8")
            output = build_output(claim_fixture(), fixture_plan(), plan_file, manifest_file, "fixture", {}, {})
            require(len(output["beat_traceability"]) == 3, "Not all beats represented.")
            require(output["beat_traceability"][1]["candidate_claim_ids"] == [], "Question-only beat should not have claim IDs.")
            require(output["beat_traceability"][1]["question_item_indexes"] == [0], "Question traceability missing.")
            require(output["beat_traceability"][2]["candidate_claim_ids"] == [], "Framing-only beat should not have claim IDs.")
            require(output["beat_traceability"][2]["framing_item_indexes"] == [0], "Framing traceability missing.")
    test("every beat has explicit claim/framing/question traceability", traceability)
    def split_multiple_propositions():
        plan = fixture_plan()
        plan["beats"][0]["narration_intent"] = "The device formed from components. source body retained its original mass."
        source = plan["beats"][0]["narration_intent"]
        payload = {"claims": [
            {"beat_index": 1, "proposition": "The device formed from components.", "subject": "The device", "predicate": "formed", "qualifiers": None, "temporal_scope": None, "geographic_scope": None, "claim_type": "scientific", "research_priority": "high", "source_text": "The device formed from components."},
            {"beat_index": 1, "proposition": "source body retained its original mass.", "subject": "source body", "predicate": "retained", "qualifiers": "original", "temporal_scope": None, "geographic_scope": None, "claim_type": "scientific", "research_priority": "medium", "source_text": "source body retained its original mass."}],
            "non_factual_framing": [], "questions": [], "unclassified_items": []}
        require(payload["claims"][0]["source_text"] in source and payload["claims"][1]["source_text"] in source, "Fixture propositions are not sourced.")
        validate_claim_payload(payload, plan)
    test("accepts separate atomic claims split from a multi-proposition beat", split_multiple_propositions)
    def deterministic_ids():
        a = assign_stable_ids(claim_fixture(), "fixture-project")
        b = assign_stable_ids(claim_fixture(), "fixture-project")
        require(a["claims"][0]["claim_id"] == b["claims"][0]["claim_id"], "IDs are not deterministic.")
    test("claim IDs are deterministic for the same project, beat, and proposition", deterministic_ids)
    def separate_cross_beat_repeat():
        payload = claim_fixture(); repeated = dict(payload["claims"][0]); repeated["beat_index"] = 2
        repeated["source_text"] = "The device formed from components after an assembly event."
        # A duplicate in another beat is not merged because provenance must remain visible.
        result = assign_stable_ids({**payload, "claims": payload["claims"] + [repeated]}, "fixture-project")
        require(result["claims"][1]["duplicate_of"] == result["claims"][0]["claim_id"], "Cross-beat duplicate relationship was not recorded.")
        require(result["claims"][1]["claim_id"] != result["claims"][0]["claim_id"], "Cross-beat traceability was collapsed.")
    test("repeated proposition in another beat retains separate beat traceability", separate_cross_beat_repeat)
    def device_story_plan_regression():
        # Neutral synthetic passages used only to test source-span validation.
        device_plan = {"project_id": "generic-project-fixture", "beats": [
            {"beat_index": 2, "title": "A Cosmic Mystery", "narrative_role": "Problem Definition",
             "narration_intent": "State the mystery: despite its proximity, the device's formation remains one of science's greatest puzzles.",
             "visual_intent": "Abstract visuals excluded."},
            {"beat_index": 8, "title": "Measurement Match", "narrative_role": "Evidence Climax",
             "narration_intent": "Explain that the shared measured signatures strongly suggest a common origin, validating the process theory.",
             "visual_intent": "Microscopic visuals excluded."},
            {"beat_index": 9, "title": "A Powerful Fit", "narrative_role": "Synthesis/Validation",
             "narration_intent": "Summarize how the theory successfully accounts for both the physical mechanics and the chemical evidence.",
             "visual_intent": "Composite visuals excluded."},
        ]}
        payload = {"claims": [
            {"beat_index": 2, "proposition": "the device's formation remains one of science's greatest puzzles",
             "subject": "the device's formation", "predicate": "remains", "qualifiers": None,
             "temporal_scope": None, "geographic_scope": None, "claim_type": "scientific",
             "research_priority": "high", "source_text": "the device's formation remains one of science's greatest puzzles"},
            {"beat_index": 8, "proposition": "the shared measured signatures strongly suggest a common origin",
             "subject": "the shared measured signatures", "predicate": "strongly suggest", "qualifiers": None,
             "temporal_scope": None, "geographic_scope": None, "claim_type": "scientific",
             "research_priority": "high", "source_text": "the shared measured signatures strongly suggest a common origin"}],
            "non_factual_framing": [], "questions": [], "unclassified_items": []}
        validate_claim_payload(payload, device_plan)
        # A plausible-sounding but unsourced addition must still be rejected.
        bad = json.loads(json.dumps(payload))
        bad["claims"][1]["proposition"] = "the shared measured signatures strongly suggest a common origin on source body"
        try:
            validate_claim_payload(bad, device_plan)
        except ValueError as exc:
            require("match source_text exactly" in str(exc), "Unexpected device regression rejection reason.")
            return
        raise AssertionError("device-plan factual addition was accepted.")
    test("device story-plan regression: exact passages accepted and added factual wording rejected", device_story_plan_regression)
    def instructional_clause_is_extractable_without_rewriting():
        plan = {"project_id": "generic-documentary", "beats": [
            {"beat_index": 1, "title": "Research the process",
             "narrative_role": "Scientific explanation",
             "narration_intent": "Explain how the process vaporized and ejected material into orbit.",
             "visual_intent": "Excluded visual description."}
        ]}
        exact_clause = "the process vaporized and ejected material into orbit"
        payload = {"claims": [{
            "beat_index": 1, "proposition": exact_clause, "subject": "the process",
            "predicate": "vaporized and ejected", "qualifiers": None,
            "temporal_scope": None, "geographic_scope": None,
            "claim_type": "scientific", "research_priority": "high",
            "source_text": exact_clause}],
            "non_factual_framing": [], "questions": [], "unclassified_items": []}
        validate_claim_payload(payload, plan)
        validate_pipeline_ready_payload(payload, plan)
    test("extracts an exact factual clause from an imperative research instruction without paraphrasing",
         instructional_clause_is_extractable_without_rewriting)
    def recovery_selection_is_not_tied_to_english_directive_words():
        plan = {"project_id": "language-neutral-fixture", "beats": [
            {"beat_index": 1, "title": "Titre", "narrative_role": "Présentation",
             "narration_intent": "Le système transforme l'énergie en mouvement.", "visual_intent": "Excluded."},
            {"beat_index": 2, "title": "العنوان", "narrative_role": "شرح",
             "narration_intent": "تحول المنظومة الطاقة إلى حركة.", "visual_intent": "Excluded."}
        ]}
        payload = {"claims": [], "non_factual_framing": [], "questions": [],
                   "unclassified_items": [
                       {"beat_index": 1, "text": "Le système transforme l'énergie en mouvement.", "reason": "review"},
                       {"beat_index": 2, "text": "تحول المنظومة الطاقة إلى حركة.", "reason": "review"}]}
        selected = select_recovery_beats(payload, plan)
        require([x["beat_index"] for x in selected] == [1, 2],
                "Recovery selection must not depend on English directive vocabulary.")
    test("recovery selection is language-neutral and uses unresolved source records",
         recovery_selection_is_not_tied_to_english_directive_words)

    def zero_claim_first_pass_revisits_all_beats():
        plan = {"project_id": "zero-claim-recovery", "beats": [
            {"beat_index": 1, "title": "Intro", "narrative_role": "Opening",
             "narration_intent": "The process changes the system.", "visual_intent": "Excluded."},
            {"beat_index": 2, "title": "Outro", "narrative_role": "Conclusion",
             "narration_intent": "A reflective closing image.", "visual_intent": "Excluded."}
        ]}
        payload = {"claims": [], "non_factual_framing": [
            {"beat_index": 1, "text": "The process changes the system.", "reason": "first-pass classification"}],
            "questions": [], "unclassified_items": []}
        selected = select_recovery_beats(payload, plan)
        require([x["beat_index"] for x in selected] == [1, 2],
                "A zero-claim first pass must trigger review of every beat.")
    test("zero-claim first pass triggers a full recovery review rather than silent failure",
         zero_claim_first_pass_revisits_all_beats)

    def introductory_directive_without_assertion_may_be_framing():
        plan = {"project_id": "generic-documentary", "beats": [
            {"beat_index": 1, "title": "Opening image",
             "narrative_role": "Opening hook",
             "narration_intent": "Introduce the subject as a quiet mystery, setting the stage for the inquiry.",
             "visual_intent": "A dramatic scene."}
        ]}
        payload = {"claims": [], "non_factual_framing": [
            {"beat_index": 1, "text": plan["beats"][0]["narration_intent"],
             "reason": "editorial opening framing"}], "questions": [], "unclassified_items": []}
        validate_research_intent_coverage(payload, plan)
    test("allows exact introductory directive with no embedded assertion to remain framing",
         introductory_directive_without_assertion_may_be_framing)

    def extraction_prompt_distinguishes_editorial_framing_from_embedded_assertions():
        prompt = build_prompt({"project_id": "prompt-fixture", "beats": [{
            "beat_index": 1, "title": "Opening", "narrative_role": "Opening hook",
            "narration_intent": "Introduce the subject as a mystery.",
            "visual_intent": "Excluded."}]},
            {"language": "English", "claim_dimensions": [], "terminology": []})
        require("linguistic_assessment" in prompt,
                "Prompt does not require language-aware linguistic assessment.")
        require("English-only verb list" in prompt,
                "Prompt does not reject English-only grammar assumptions.")
        require("open-vocabulary" in prompt,
                "Prompt does not preserve open-vocabulary claim types.")
    test("extraction prompt distinguishes editorial framing from embedded factual assertions",
         extraction_prompt_distinguishes_editorial_framing_from_embedded_assertions)

    def profile_language_assessment_is_required_for_candidate_claims():
        plan = {"project_id": "generic-documentary", "beats": [
            {"beat_index": 1, "title": "Mechanism", "narrative_role": "Explanation",
             "narration_intent": "Le contrôleur régule la pression pendant le fonctionnement.",
             "visual_intent": "Excluded."}
        ]}
        source = plan["beats"][0]["narration_intent"]
        payload = {"claims": [{"beat_index": 1, "proposition": source,
            "subject": "Le contrôleur", "predicate": "régule la pression",
            "qualifiers": None, "temporal_scope": None, "geographic_scope": None,
            "claim_type": "control-system mechanism", "research_priority": "high",
            "source_text": source}],
            "non_factual_framing": [], "questions": [], "unclassified_items": []}
        try:
            validate_claim_payload(payload, plan, {"language": "French"})
        except ValueError as exc:
            require("linguistic assessment" in str(exc).lower(), "Unexpected missing-assessment rejection.")
            return
        raise AssertionError("A claim without a profile-language grammatical assessment was accepted.")
    test("candidate claims require a profile-language linguistic assessment",
         profile_language_assessment_is_required_for_candidate_claims)

    def topic_only_directive_must_remain_accounted_without_inventing_claim():
        plan = {"project_id": "generic-documentary", "beats": [
            {"beat_index": 1, "title": "Component description",
             "narrative_role": "Mechanism introduction",
             "narration_intent": "Describe the bearing's friction reduction.",
             "visual_intent": "Excluded."}
        ]}
        payload = {"claims": [], "non_factual_framing": [], "questions": [],
                   "unclassified_items": [{"beat_index": 1,
                       "text": plan["beats"][0]["narration_intent"], "reason": "topic phrase has no complete assertion"}]}
        validate_research_intent_coverage(payload, plan)
        validate_claim_payload(payload, plan)
    test("keeps topic-only directive text unresolved instead of fabricating a proposition",
         topic_only_directive_must_remain_accounted_without_inventing_claim)
    def rejects_zero_candidate_pipeline_payload():
        plan = {"project_id": "generic-documentary", "beats": [
            {"beat_index": 1, "title": "The subject", "narrative_role": "Scientific explanation",
             "narration_intent": "The subject changed over time.", "visual_intent": "Excluded."}
        ]}
        payload = {"claims": [], "non_factual_framing": [], "questions": [], "unclassified_items": []}
        try:
            validate_pipeline_ready_payload(payload, plan)
        except ValueError as exc:
            require("zero candidate claims" in str(exc), "Unexpected empty-claim rejection.")
            return
        raise AssertionError("Zero candidate claims were accepted as a research-ready Stage 03 result.")
    test("rejects zero-claim Stage 03 output instead of reporting pipeline success",
         rejects_zero_candidate_pipeline_payload)
    def actual_device_instruction_regression():
        device_plan = {"project_id": "fixture-device-documentary", "beats": [
            {"beat_index": 3, "title": "Introduce the Proposed Formation Model",
             "narrative_role": "Scientific explanation",
             "narration_intent": "Introduce the Proposed Formation Model as the leading scientific explanation for the device's origin.",
             "visual_intent": "Excluded."},
            {"beat_index": 5, "title": "Impact ejecta",
             "narrative_role": "Mechanism",
             "narration_intent": "Explain how the process vaporized and ejected vast amounts of material into orbit.",
             "visual_intent": "Excluded."},
            {"beat_index": 7, "title": "Scientific evidence",
             "narrative_role": "Evidence introduction",
             "narration_intent": "Introduce the concept of scientific evidence, specifically the similarities in measured composition between source body and device.",
             "visual_intent": "Excluded."},
            {"beat_index": 8, "title": "Shared composition",
             "narrative_role": "Evidence explanation",
             "narration_intent": "Explain how the shared composition supports the idea that the device formed from source body-related material.",
             "visual_intent": "Excluded."},
            {"beat_index": 9, "title": "Axial tilt",
             "narrative_role": "Consequences",
             "narration_intent": "Discuss the device's gravitational influence and its role in stabilizing source body's axial tilt.",
             "visual_intent": "Excluded."}
        ]}
        claim_specs = [
            (5, "the process vaporized and ejected vast amounts of material into orbit",
             "the process", "vaporized and ejected"),
            (8, "the shared composition supports the idea that the device formed from source body-related material",
             "the shared composition", "supports")
        ]
        claims = []
        for beat_index, exact_text, subject, predicate in claim_specs:
            claims.append({"beat_index": beat_index, "proposition": exact_text,
                "subject": subject, "predicate": predicate, "qualifiers": None,
                "temporal_scope": None, "geographic_scope": None,
                "claim_type": "scientific", "research_priority": "high",
                "source_text": exact_text})
        payload = {"claims": claims, "non_factual_framing": [], "questions": [],
                   "unclassified_items": [
                       {"beat_index": 3, "text": "Introduce the Proposed Formation Model as the leading scientific explanation for the device's origin.", "reason": "topic requires proposition-level clarification"},
                       {"beat_index": 7, "text": "Introduce the concept of scientific evidence, specifically the similarities in measured composition between source body and device.", "reason": "topic requires proposition-level clarification"},
                       {"beat_index": 9, "text": "Discuss the device's gravitational influence and its role in stabilizing source body's axial tilt.", "reason": "topic requires proposition-level clarification"}
                   ]}
        validate_claim_payload(payload, device_plan)
        validate_pipeline_ready_payload(payload, device_plan)
    test("actual device-plan instructions: extracts exact clauses and preserves topic-only instructions as unresolved",
         actual_device_instruction_regression)

    def stage2_bundle_hash_verification():
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "fixture_run"
            run_dir.mkdir()
            plan = {"schema_version": PLAN_SCHEMA, "stage_id": "02_story_planning", "stage_version": "0.1.5",
                    "status": "passed", "project_id": "fixture-project", "topic": "Fixture",
                    "beats": fixture_plan()["beats"]}
            plan_path = run_dir / "02_story_plan.json"
            plan_path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
            report_path = run_dir / "stage_02_test_report.json"
            report_path.write_text(json.dumps({"stage_id": "02_story_planning", "stage_version": "0.1.5",
                                               "status": "passed", "offline_tests": [{"status": "passed"}],
                                               "passed": 1, "failed": 0}), encoding="utf-8")
            manifest_path = run_dir / "stage_02_manifest.json"
            manifest = {"stage_id": "02_story_planning", "stage_version": "0.1.5",
                        "status": "passed", "run_id": run_dir.name,
                        "outputs": {"story_plan": str(plan_path), "story_plan_sha256": sha256_file(plan_path),
                                    "test_report": str(report_path), "test_report_sha256": sha256_file(report_path)}}
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            verify_stage2_bundle(plan_path, require_profile=False)
            plan["project_id"] = "tampered"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            try:
                verify_stage2_bundle(plan_path)
            except ValueError as exc:
                require("SHA-256 mismatch" in str(exc), "Unexpected tamper rejection reason.")
            else:
                raise AssertionError("Tampered Stage 02 story plan was accepted.")
    test("Stage 02 producer manifest and plan SHA-256 are verified", stage2_bundle_hash_verification)

    def profile_identity_and_hash_are_canonical_and_open_vocabulary():
        profile = {"profile_schema_version": "ude.domain_profile.v1", "project_id": "fixture",
            "topic": "Cross-domain system behavior", "domain_labels": ["Biology", "Engineering"],
            "language": "Arabic", "audience": "General audience", "geographic_jurisdiction": "Global",
            "time_scope": "Contemporary", "risk_level": "Context dependent", "high_stakes_contexts": [],
            "evidence_requirements": [{"class": "primary domain evidence", "rationale": "fixture"}],
            "source_preferences": [{"class": "authoritative sources", "priority_rationale": "fixture"}],
            "claim_dimensions": [{"dimension": "causality", "required": True, "rationale": "fixture"}],
            "terminology": [{"term": "fixture", "meaning_in_context": "fixture", "aliases": []}],
            "policy_rationale": "Fixture.", "unresolved_profile_questions": [],
            "approval_status": "pending_user_review", "approved_by_user": False}
        identity = {k:v for k,v in profile.items()
                    if k not in {"profile_hash", "profile_id", "profile_schema_version"}}
        profile["profile_id"] = "profile-" + sha256_json(identity)[:24]
        profile["profile_hash"] = sha256_json({k:v for k,v in profile.items() if k != "profile_hash"})
        require(profile["profile_id"] == "profile-" + sha256_json(identity)[:24], "Profile ID mismatch.")
        require(profile["profile_hash"] == sha256_json({k:v for k,v in profile.items() if k != "profile_hash"}),
                "Profile hash mismatch.")
    test("profile identity and hash are canonical for open-vocabulary multilingual profiles",
         profile_identity_and_hash_are_canonical_and_open_vocabulary)

    def stage02_profile_approval_chain_is_verified_end_to_end():
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            stage1_dir = base / "stage_01" / "stage1_run"
            stage2_dir = base / "stage_02" / "stage2_run"
            stage1_dir.mkdir(parents=True); stage2_dir.mkdir(parents=True)
            project_id = "profile-chain-fixture"
            brief = {"project_id": project_id,
                "authoritative_settings": {"topic": "A cross-domain process"},
                "settings_provenance": {"topic": "user_explicit"},
                "settings_approval_status": "pending_user_review_for_model_derived_values"}
            profile = {"profile_schema_version": "ude.domain_profile.v1", "project_id": project_id,
                "topic": "Cross-domain process", "domain_labels": ["Biology", "Engineering"],
                "language": "English", "audience": "General audience",
                "geographic_jurisdiction": "Global", "time_scope": "Contemporary",
                "risk_level": "Context dependent", "high_stakes_contexts": [],
                "evidence_requirements": [{"class": "primary evidence", "rationale": "fixture"}],
                "source_preferences": [{"class": "authoritative sources", "priority_rationale": "fixture"}],
                "claim_dimensions": [{"dimension": "mechanism", "required": True, "rationale": "fixture"}],
                "terminology": [{"term": "process", "meaning_in_context": "fixture", "aliases": []}],
                "policy_rationale": "Fixture profile.", "unresolved_profile_questions": [],
                "approval_status": "pending_user_review", "approved_by_user": False}
            identity = {k:v for k,v in profile.items()
                        if k not in {"profile_hash", "profile_id", "profile_schema_version"}}
            profile["profile_id"] = "profile-" + sha256_json(identity)[:24]
            profile["profile_hash"] = sha256_json({k:v for k,v in profile.items() if k != "profile_hash"})
            brief_path = stage1_dir / "01_project_brief.json"
            profile_path = stage1_dir / "domain_profile.json"
            report_path = stage1_dir / "stage_01_test_report.json"
            brief_path.write_text(json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8")
            profile_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
            brief["profile_id"] = profile["profile_id"]
            brief["profile_hash"] = profile["profile_hash"]
            brief_path.write_text(json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8")
            report = {"stage_id": "01_understand_request", "status": "passed",
                      "project_brief_sha256": sha256_file(brief_path),
                      "domain_profile_sha256": sha256_file(profile_path),
                      "live_model_call": {"passed": True}}
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            stage1_manifest_path = stage1_dir / "stage_01_manifest.json"
            stage1_manifest = {"stage_id": "01_understand_request", "status": "passed",
                "run_id": "stage1_run", "profile_id": profile["profile_id"],
                "profile_hash": profile["profile_hash"],
                "profile_schema_version": profile["profile_schema_version"],
                "outputs": {"project_brief": str(brief_path), "domain_profile": str(profile_path),
                            "test_report": str(report_path)},
                "artifact_inventory": [
                    {"path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size}
                    for p in (brief_path, profile_path, report_path)]}
            stage1_manifest_path.write_text(json.dumps(stage1_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            # Inventory excludes the manifest itself; the producer manifest hash is bound by Stage02.
            brief_hash = sha256_file(brief_path)
            settings_hash = sha256_json(settings_review_payload(brief))
            approval = {"approval_status": "approved_for_stage_02_story_planning",
                "approved_by_user": True, "approval_method": "explicit_console_confirmation",
                "approved_at_utc": "2026-12-06T00:00:00+00:00",
                "profile_id": profile["profile_id"], "profile_hash": profile["profile_hash"],
                "settings_sha256": settings_hash, "project_brief_sha256": brief_hash,
                "scope": "Stage 02 story planning only; no factual claim or evidence approval."}
            plan = {"schema_version": PLAN_SCHEMA, "stage_id": "02_story_planning",
                "stage_version": "0.2.3", "status": "passed",
                "project_id": project_id, "topic": brief["authoritative_settings"]["topic"],
                "profile_id": profile["profile_id"],
                "profile_hash": profile["profile_hash"], "profile_schema_version": profile["profile_schema_version"],
                "domain_profile": profile, "profile_review_approval": approval,
                "factual_content_policy": {"research_performed": False, "claims_approved": False},
                "beats": [{"beat_index": 1, "title": "Process", "narrative_role": "Explanation",
                           "narration_intent": "The process changes the system.", "visual_intent": "Excluded."}]}
            plan_path = stage2_dir / "02_story_plan.json"
            plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
            stage2_report_path = stage2_dir / "stage_02_test_report.json"
            stage2_report = {"stage_id": "02_story_planning", "stage_version": "0.2.3",
                "status": "passed", "offline_tests": [{"status": "passed"}],
                "passed": 1, "failed": 0}
            stage2_report_path.write_text(json.dumps(stage2_report, ensure_ascii=False, indent=2), encoding="utf-8")
            stage2_manifest = {"stage_id": "02_story_planning", "stage_version": "0.2.3",
                "run_id": "stage2_run", "status": "passed",
                "human_approval_status": "approved_for_stage_02_story_planning",
                "profile_review_status": "approved_for_stage_02_story_planning",
                "settings_review_status": "approved_for_stage_02_story_planning",
                "profile_id": profile["profile_id"], "profile_hash": profile["profile_hash"],
                "review_approval": approval,
                "scope": {"research_performed": False, "factual_claims_approved": False},
                "outputs": {"story_plan": str(plan_path), "story_plan_sha256": sha256_file(plan_path),
                    "test_report": str(stage2_report_path), "test_report_sha256": sha256_file(stage2_report_path)},
                "input": {"project_id": project_id,
                    "stage_01_brief_path": str(brief_path), "stage_01_brief_sha256": brief_hash,
                    "stage_01_manifest_path": str(stage1_manifest_path),
                    "stage_01_manifest_sha256": sha256_file(stage1_manifest_path),
                    "domain_profile_path": str(profile_path),
                    "domain_profile_sha256": sha256_file(profile_path),
                    "profile_id": profile["profile_id"], "profile_hash": profile["profile_hash"],
                    "review_approval": approval}}
            stage2_manifest_path = stage2_dir / "stage_02_manifest.json"
            stage2_manifest_path.write_text(json.dumps(stage2_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            plan, verified_manifest, _, _, verified = verify_stage2_bundle(plan_path)
            require(verified["profile_hash"] == profile["profile_hash"],
                    "Verified profile was not the exact Stage01 profile.")
            bad_manifest = json.loads(json.dumps(verified_manifest))
            bad_manifest["review_approval"]["settings_sha256"] = "0" * 64
            try:
                verify_stage2_profile_contract(plan, bad_manifest, stage2_dir)
            except ValueError as exc:
                require("approval receipt differs" in str(exc), "Unexpected approval receipt rejection.")
            else:
                raise AssertionError("A forged settings approval receipt was accepted.")
    test("Stage02 profile identity, approval receipt, and Stage01 artifact chain are verified",
         stage02_profile_approval_chain_is_verified_end_to_end)

    def open_vocabulary_claim_type_is_accepted():
        plan = fixture_plan()
        payload = claim_fixture()
        payload["claims"][0]["claim_type"] = "neurophysiological receptor mechanism"
        validate_claim_payload(payload, plan)
    test("claim type is open-vocabulary rather than a fixed subject enum", open_vocabulary_claim_type_is_accepted)

    def language_assessment_is_bound_to_profile_language():
        profile = {"language": "Arabic"}
        claim = {"linguistic_assessment": {"language": "Arabic",
            "clause_status": "complete_declarative_assertion",
            "predicate_status": "finite_or_language_equivalent_present",
            "semantic_status": "factual_assertion", "reason": "Arabic declarative clause."}}
        validate_linguistic_assessment(claim, profile)
        claim["linguistic_assessment"]["language"] = "English"
        try:
            validate_linguistic_assessment(claim, profile)
        except ValueError as exc:
            require("differs from the verified domain profile" in str(exc), "Unexpected language mismatch rejection.")
            return
        raise AssertionError("Assessment in a different language was accepted.")
    test("linguistic assessment must use the verified profile language", language_assessment_is_bound_to_profile_language)

    def notebook_safe_entrypoint():
        original_main = globals()["main"]
        try:
            globals()["main"] = lambda: 0
            run_notebook_safe_entrypoint()
            globals()["main"] = lambda: 1
            try:
                run_notebook_safe_entrypoint()
            except RuntimeError as exc:
                require("exit code 1" in str(exc), "Failure exit code was not surfaced clearly.")
            else:
                raise AssertionError("A failed Stage 03 run did not raise a visible error.")
        finally:
            globals()["main"] = original_main
    test("successful notebook entrypoint returns normally without SystemExit", notebook_safe_entrypoint)
    def source_span_adapter_assigns_proposition_deterministically():
        plan = {"project_id": "adapter-fixture", "beats": [{
            "beat_index": 1, "title": "Impact mechanism", "narrative_role": "Explanation",
            "narration_intent": "Explain how the ejected material coalesces in orbit to form the device.",
            "visual_intent": "Excluded visual text."}] }
        model_payload = {"claims": [{"beat_index": 1,
            "source_span": "the ejected material coalesces in orbit to form the device",
            "subject": "the ejected material", "predicate": "coalesces",
            "qualifiers": None, "temporal_scope": None, "geographic_scope": None,
            "claim_type": "scientific", "research_priority": "high"}],
            "non_factual_framing": [], "questions": [], "unclassified_items": []}
        normalized = normalize_model_payload(model_payload, plan)
        require(normalized["claims"][0]["proposition"] == model_payload["claims"][0]["source_span"],
                "Proposition was not assigned from source_span.")
        require(normalized["claims"][0]["source_text"] == normalized["claims"][0]["proposition"],
                "Deterministic proposition/source_text identity failed.")
        validate_claim_payload(normalized, plan)
    test("model returns one source_span; Python assigns proposition and source_text identically",
         source_span_adapter_assigns_proposition_deterministically)

    def rejects_legacy_duplicate_proposition_contract():
        plan = fixture_plan()
        legacy = {"claims": [{"beat_index": 1, "source_span": "The device formed from components after an assembly event.",
            "proposition": "The device formed from components after an assembly event.",
            "source_text": "The device formed from components after an assembly event.",
            "subject": "The device", "predicate": "formed", "claim_type": "scientific",
            "research_priority": "high"}], "non_factual_framing": [], "questions": [], "unclassified_items": []}
        try: normalize_model_payload(legacy, plan)
        except ValueError as exc:
            require("outside the source-span contract" in str(exc), "Unexpected legacy-schema rejection.")
            return
        raise AssertionError("Legacy duplicate proposition/source_text model contract was accepted.")
    test("rejects the old duplicated proposition/source_text model contract",
         rejects_legacy_duplicate_proposition_contract)

    def rejects_topic_and_participle_fragments_from_actual_attempts():
        plan = {"project_id": "actual-attempt-regression", "beats": [
            {"beat_index": 1, "title": "device role", "narrative_role": "Introduction",
             "narration_intent": "Introduce the device as a fundamental part of our solar system.", "visual_intent": "Excluded."},
            {"beat_index": 2, "title": "Orbital settling", "narrative_role": "Closing image",
             "narration_intent": "Show the newly formed device settling into its orbital path.", "visual_intent": "Excluded."},
            {"beat_index": 3, "title": "Measurement evidence", "narrative_role": "Evidence",
             "narration_intent": "Explain the chemical and measured similarities between source body and device.", "visual_intent": "Excluded."}
        ]}
        bad_spans = [
            (1, "the device as a fundamental part of our solar system", "the device", "as a fundamental part"),
            (2, "the newly formed device settling into its orbital path", "the newly formed device", "settling"),
            (3, "the chemical and measured similarities between source body and device", "the chemical and measured similarities", "between source body and device")
        ]
        for beat_index, span, subject, predicate in bad_spans:
            item = {"beat_index": beat_index, "source_span": span, "subject": subject, "predicate": predicate,
                    "claim_type": "narrative fragment", "research_priority": "high",
                    "linguistic_assessment": {"language": "English",
                        "clause_status": "not_a_complete_assertion",
                        "predicate_status": "absent", "semantic_status": "non_assertive",
                        "reason": "Fragment without a complete predicate."}}
            normalized = normalize_model_payload({"claims": [item], "non_factual_framing": [], "questions": [], "unclassified_items": []}, plan)
            normalized = demote_rhetorical_claims(normalized)
            require(not normalized["claims"] and len(normalized["unclassified_items"]) == 1,
                    f"Model-assessed topic/fragment was not retained as unresolved: {span}")
    test("rejects fragments observed in both failed live model responses",
         rejects_topic_and_participle_fragments_from_actual_attempts)

    def accepts_exact_complete_clauses_observed_in_attempts():
        plan = {"project_id": "actual-attempt-valid-regression", "beats": [
            {"beat_index": 5, "title": "Ejecta", "narrative_role": "Mechanism",
             "narration_intent": "Explain how the ejected material coalesces in orbit to form the device.", "visual_intent": "Excluded."},
            {"beat_index": 9, "title": "Implication", "narrative_role": "Synthesis",
             "narration_intent": "Reinforce that the device was not formed in isolation, but as a product of source body's violent past.", "visual_intent": "Excluded."}
        ]}
        candidates = [
            {"beat_index": 5, "source_span": "the ejected material coalesces in orbit to form the device",
             "subject": "the ejected material", "predicate": "coalesces", "claim_type": "scientific", "research_priority": "high"},
            {"beat_index": 9, "source_span": "the device was not formed in isolation",
             "subject": "the device", "predicate": "was not formed", "claim_type": "scientific", "research_priority": "high"}
        ]
        normalized = normalize_model_payload({"claims": candidates, "non_factual_framing": [], "questions": [], "unclassified_items": []}, plan)
        validate_claim_payload(normalized, plan)
        require(len(normalized["claims"]) == 2, "Expected two exact complete candidate clauses.")
    test("accepts exact complete clauses seen in the failed attempts without paraphrase",
         accepts_exact_complete_clauses_observed_in_attempts)

    def rejects_predicate_before_subject_and_nonfinite_gerund():
        plan = {"project_id": "predicate-order", "beats": [{"beat_index": 1, "title": "A shot",
            "narrative_role": "Transition", "narration_intent": "Show the newly formed device settling into orbit.",
            "visual_intent": "Excluded."}]}
        item = {"beat_index": 1, "source_span": "the newly formed device settling into orbit",
                "subject": "the newly formed device", "predicate": "formed",
                "claim_type": "scientific", "research_priority": "high"}
        try:
            normalized = normalize_model_payload({"claims": [item], "non_factual_framing": [], "questions": [], "unclassified_items": []}, plan)
            validate_claim_payload(normalized, plan)
        except ValueError: return
        raise AssertionError("Adjectival participle before subject was accepted as a finite predicate.")
    test("rejects predicate-before-subject and bare gerund/participle constructions",
         rejects_predicate_before_subject_and_nonfinite_gerund)

    def focused_recovery_selects_unresolved_directive_beats():
        plan = {"project_id": "recovery", "beats": [
            {"beat_index": 5, "title": "Mechanism", "narrative_role": "Explanation",
             "narration_intent": "Explain the mechanism by which the ejected material coalesces in orbit to form the device.", "visual_intent": "Excluded."},
            {"beat_index": 10, "title": "Theory", "narrative_role": "Reflection",
             "narration_intent": "Reflect on how scientific models can accurately explain observed reality.", "visual_intent": "Excluded."},
            {"beat_index": 11, "title": "Closing", "narrative_role": "Rhetoric",
             "narration_intent": "Conclude with a powerful statement about discovery.", "visual_intent": "Excluded."}
        ]}
        base = {"claims": [], "non_factual_framing": [], "questions": [],
                "unclassified_items": [
                    {"beat_index": 5, "text": plan["beats"][0]["narration_intent"], "reason": "unresolved"},
                    {"beat_index": 10, "text": plan["beats"][1]["narration_intent"], "reason": "unresolved"},
                    {"beat_index": 11, "text": plan["beats"][2]["narration_intent"], "reason": "unresolved"}]}
        targets = select_recovery_beats(base, plan)
        require([b["beat_index"] for b in targets] == [5, 10, 11], "Not all unresolved source beats selected.")
        prompt = build_recovery_prompt(plan, targets)
        require("coalesces in orbit" in prompt and "scientific models can accurately explain" in prompt,
                "Recovery prompt omitted the exact unresolved beat text.")
    test("focused recovery pass targets unresolved source beats and includes exact source wording",
         focused_recovery_selects_unresolved_directive_beats)

    def recovery_merge_preserves_unresolved_and_adds_only_exact_candidates():
        plan = {"project_id": "recovery", "beats": [
            {"beat_index": 5, "title": "Mechanism", "narrative_role": "Explanation",
             "narration_intent": "Explain the mechanism by which the ejected material coalesces in orbit to form the device.", "visual_intent": "Excluded."},
            {"beat_index": 10, "title": "Theory", "narrative_role": "Reflection",
             "narration_intent": "Reflect on how scientific models can accurately explain observed reality.", "visual_intent": "Excluded."},
            {"beat_index": 11, "title": "Closing", "narrative_role": "Rhetoric",
             "narration_intent": "Introduce the subject as a mystery.", "visual_intent": "Excluded."}
        ]}
        base = {"claims": [], "non_factual_framing": [], "questions": [],
                "unclassified_items": [
                    {"beat_index": 5, "text": plan["beats"][0]["narration_intent"], "reason": "unresolved"},
                    {"beat_index": 10, "text": plan["beats"][1]["narration_intent"], "reason": "unresolved"},
                    {"beat_index": 11, "text": plan["beats"][2]["narration_intent"], "reason": "unresolved"}]}
        recovered = {"claims": [{"beat_index": 5, "proposition": "the ejected material coalesces in orbit to form the device",
            "subject": "the ejected material", "predicate": "coalesces", "qualifiers": None,
            "temporal_scope": None, "geographic_scope": None, "claim_type": "scientific",
            "research_priority": "high", "source_text": "the ejected material coalesces in orbit to form the device"}],
            "non_factual_framing": [], "questions": [],
            "unclassified_items": [{"beat_index": 10, "text": plan["beats"][1]["narration_intent"], "reason": "no complete clause"}]}
        merged = merge_recovery_payload(base, recovered, [plan["beats"][0], plan["beats"][1], plan["beats"][2]])
        require(len(merged["claims"]) == 1 and merged["claims"][0]["beat_index"] == 5,
                "Recovery claim was not merged.")
        require({x["beat_index"] for x in merged["unclassified_items"]} == {10, 11},
                "Recovery lost unresolved items or retained replaced item.")
        validate_claim_payload(merged, plan)
    test("recovery merges exact clauses while preserving unresolved beats and never inventing claims",
         recovery_merge_preserves_unresolved_and_adds_only_exact_candidates)

    def extracts_the_two_missed_live_embedded_clauses_exactly():
        plan = {"project_id": "live-regression", "beats": [
            {"beat_index": 5, "title": "Accretion and Formation", "narrative_role": "Mechanism",
             "narration_intent": "Explain the mechanism by which the ejected material coalesces in orbit to form the device.",
             "visual_intent": "Excluded."},
            {"beat_index": 10, "title": "The Power of Theory", "narrative_role": "Reflection",
             "narration_intent": "Reflect on how scientific models, even those based on massive violence, can accurately explain the observed reality.",
             "visual_intent": "Excluded."}
        ]}
        spans = [
            {"beat_index": 5, "source_span": "the ejected material coalesces in orbit to form the device",
             "subject": "the ejected material", "predicate": "coalesces", "claim_type": "scientific", "research_priority": "high"},
            {"beat_index": 10, "source_span": "scientific models, even those based on massive violence, can accurately explain the observed reality",
             "subject": "scientific models", "predicate": "can accurately explain", "claim_type": "scientific", "research_priority": "medium"}
        ]
        normalized = normalize_model_payload({"claims": spans, "non_factual_framing": [], "questions": [], "unclassified_items": []}, plan)
        validate_claim_payload(normalized, plan)
        require(len(normalized["claims"]) == 2, "Both embedded clauses should be valid exact candidates.")
        require(normalized["claims"][1]["source_text"] == spans[1]["source_span"], "Beat 10 source span was altered.")
    test("live regression: both missed embedded clauses are accepted only as exact source spans",
         extracts_the_two_missed_live_embedded_clauses_exactly)

    def model_assessed_rhetoric_is_not_a_factual_claim():
        claim = {"beat_index": 11, "proposition": "La existencia del dispositivo es un símbolo de cooperación.",
            "subject": "La existencia del dispositivo", "predicate": "es un símbolo",
            "qualifiers": None, "temporal_scope": None, "geographic_scope": None,
            "claim_type": "metaphorical synthesis", "research_priority": "medium",
            "source_text": "La existencia del dispositivo es un símbolo de cooperación.",
            "linguistic_assessment": {"language": "Spanish", "clause_status": "complete_declarative_assertion",
                "predicate_status": "finite_or_language_equivalent_present",
                "semantic_status": "rhetorical_or_metaphorical", "reason": "Metaphorical formulation."}}
        payload = {"claims": [claim], "non_factual_framing": [], "questions": [], "unclassified_items": []}
        demoted = demote_rhetorical_claims(payload)
        require(not demoted["claims"], "Model-assessed rhetorical wording remained a factual candidate.")
        require(len(demoted["non_factual_framing"]) == 1, "Rhetorical text was not retained as framing.")
    test("model linguistic assessment demotes rhetoric without English regex rules",
         model_assessed_rhetoric_is_not_a_factual_claim)

    def recovery_keeps_valid_candidates_and_rejects_bad_candidates_independently():
        plan = {"project_id": "synthetic-recovery-fixture", "beats": [
            {"beat_index": 1, "title": "Heat conversion", "narrative_role": "Mechanism",
             "narration_intent": "Explain how the rotor creates motion from heat.", "visual_intent": "Excluded."},
            {"beat_index": 2, "title": "Rotating assembly", "narrative_role": "Description",
             "narration_intent": "Describe the rotor's rotating assembly.", "visual_intent": "Excluded."},
            {"beat_index": 3, "title": "Friction reduction", "narrative_role": "Mechanism",
             "narration_intent": "Describe the bearing's friction reduction.", "visual_intent": "Excluded."}
        ]}
        targets = plan["beats"]
        base = {"claims": [], "non_factual_framing": [], "questions": [],
                "unclassified_items": [
                    {"beat_index": beat["beat_index"], "text": beat["narration_intent"], "reason": "unresolved"}
                    for beat in targets]}
        recovered = {"claims": [
            {"beat_index": 1, "source_span": "the rotor creates motion from heat",
             "subject": "the rotor", "predicate": "creates", "claim_type": "mechanical energy conversion", "research_priority": "high",
             "linguistic_assessment": {"language": "English", "clause_status": "complete_declarative_assertion",
                "predicate_status": "finite_or_language_equivalent_present", "semantic_status": "factual_assertion",
                "reason": "Complete declarative factual clause."}},
            {"beat_index": 2, "source_span": "the rotor is a rotating assembly",
             "subject": "the rotor", "predicate": "is", "claim_type": "scientific", "research_priority": "medium"},
            {"beat_index": 3, "source_span": "the bearing reduces friction",
             "subject": "the bearing", "predicate": "reduces", "claim_type": "scientific", "research_priority": "medium"}
        ], "non_factual_framing": [], "questions": [], "unclassified_items": []}
        normalized, rejected = normalize_recovery_payload(recovered, plan, targets)
        require(len(normalized["claims"]) == 1, "A valid candidate was lost or an invalid candidate was retained.")
        require(len(rejected) == 2, "Each invalid recovery candidate must be independently recorded.")
        merged = merge_recovery_payload(base, normalized, targets)
        require([item["beat_index"] for item in merged["unclassified_items"]] == [2, 3],
                "Rejected recovery candidates must retain their original unresolved beat records.")
        validate_claim_payload(merged, plan)
    test("recovery accepts exact candidates independently and preserves invalid beats as unresolved",
         recovery_keeps_valid_candidates_and_rejects_bad_candidates_independently)

    def recovery_rejects_added_verbs_and_nonfinite_fragments():
        plan = {"project_id": "synthetic-verb-fixture", "beats": [
            {"beat_index": 1, "title": "Assembly", "narrative_role": "Mechanism",
             "narration_intent": "Describe the bearing's friction reduction.", "visual_intent": "Excluded."},
            {"beat_index": 2, "title": "Rotor motion", "narrative_role": "Visual transition",
             "narration_intent": "Show the rotor rotating at high speed.", "visual_intent": "Excluded."}
        ]}
        recovered = {"claims": [
            {"beat_index": 1, "source_span": "the bearing reduces friction",
             "subject": "the bearing", "predicate": "reduces", "claim_type": "mechanical process", "research_priority": "low",
             "linguistic_assessment": {"language": "English", "clause_status": "not_a_complete_assertion",
                "predicate_status": "absent", "semantic_status": "non_assertive", "reason": "Source has no such clause."}},
            {"beat_index": 2, "source_span": "the rotor rotating at high speed",
             "subject": "the rotor", "predicate": "rotating", "claim_type": "mechanical process", "research_priority": "low",
             "linguistic_assessment": {"language": "English", "clause_status": "not_a_complete_assertion",
                "predicate_status": "absent", "semantic_status": "non_assertive", "reason": "Participle fragment."}}
        ], "non_factual_framing": [], "questions": [], "unclassified_items": []}
        normalized, rejected = normalize_recovery_payload(recovered, plan, plan["beats"], {"language": "English"})
        require(not normalized["claims"], "Model-assessed non-assertions were accepted.")
        require(len(rejected) == 2, "Both non-assertion candidates must be rejected.")
    test("recovery rejects added verbs and exact but nonfinite fragments",
         recovery_rejects_added_verbs_and_nonfinite_fragments)

    def recovery_rejects_non_source_classification_text():
        plan = {"project_id": "synthetic-classification-fixture", "beats": [
            {"beat_index": 1, "title": "System behavior", "narrative_role": "Explanation",
             "narration_intent": "Explain how the controller regulates pressure.", "visual_intent": "Excluded."}
        ]}
        recovered = {"claims": [], "non_factual_framing": [], "questions": [],
                     "unclassified_items": [{"beat_index": 1, "text": "the controller regulates pressure safely",
                                              "reason": "expanded wording"}]}
        normalized, rejected = normalize_recovery_payload(recovered, plan, plan["beats"])
        require(not normalized["unclassified_items"], "Non-source recovery text was retained.")
        require(len(rejected) == 1, "Non-source classification text was not recorded as rejected.")
    test("recovery classification text must remain grounded in the exact source beat",
         recovery_rejects_non_source_classification_text)

    def source_coverage_restores_omitted_narration_when_title_is_framing():
        plan = {"project_id": "coverage-fixture", "beats": [
            {"beat_index": 1, "title": "Quiet Opening", "narrative_role": "Introduction",
             "narration_intent": "Introduce the device as a useful object.",
             "visual_intent": "This visual-only phrase must never enter coverage."},
            {"beat_index": 2, "title": "Mechanism", "narrative_role": "Explanation",
             "narration_intent": "Explain how the device changes its orbit.",
             "visual_intent": "Excluded."}
        ]}
        clause = "the device changes its orbit"
        payload = {
            "claims": [{
                "beat_index": 2, "proposition": clause, "subject": "the device",
                "predicate": "changes", "qualifiers": None, "temporal_scope": None,
                "geographic_scope": None, "claim_type": "scientific",
                "research_priority": "high", "source_text": clause
            }],
            "non_factual_framing": [
                {"beat_index": 1, "text": "Quiet Opening", "reason": "editorial title"}
            ],
            "questions": [], "unclassified_items": []
        }
        coverage = validate_pipeline_ready_payload(payload, plan)
        beat1_unclassified = [item["text"] for item in payload["unclassified_items"]
                              if item["beat_index"] == 1]
        require("Introduce the device as a useful object." in beat1_unclassified,
                "The omitted narration intent was not preserved after title-only framing.")
        require(coverage["uncovered_token_count"] == 0,
                "Source coverage did not close all omitted tokens.")
        require(all("visual-only phrase" not in item["text"] for item in payload["unclassified_items"]),
                "Visual intent leaked into source coverage.")
        require(len(payload["claims"]) == 1 and payload["claims"][0]["source_text"] == clause,
                "Coverage repair altered or fabricated a factual candidate.")
    test("source coverage restores omitted narration intent when title alone was framed",
         source_coverage_restores_omitted_narration_when_title_is_framing)

    def source_coverage_is_idempotent_and_exact():
        plan = {"project_id": "coverage-idempotence", "beats": [{
            "beat_index": 1, "title": "System", "narrative_role": "Overview",
            "narration_intent": "Describe the system's rotating components.",
            "visual_intent": "Excluded."
        }]}
        payload = {"claims": [], "non_factual_framing": [], "questions": [],
                   "unclassified_items": []}
        first = ensure_source_coverage(payload, plan)
        first_items = json.loads(json.dumps(payload["unclassified_items"]))
        second = ensure_source_coverage(payload, plan)
        require(payload["unclassified_items"] == first_items,
                "A second coverage pass duplicated preserved source text.")
        require(first["uncovered_token_count"] == 0 and second["uncovered_token_count"] == 0,
                "Coverage did not reach a complete state.")
        source = beat_source_text(plan["beats"][0])
        require(all(item["text"] in source for item in payload["unclassified_items"]),
                "Coverage repair generated text that was not an exact source substring.")
    test("source coverage repair is idempotent and preserves exact source substrings",
         source_coverage_is_idempotent_and_exact)

    def source_coverage_preserves_directive_context_around_claims():
        plan = {"project_id": "coverage-mixed", "beats": [{
            "beat_index": 1, "title": "A System", "narrative_role": "Mechanism",
            "narration_intent": "Explain how the system transfers energy between components.",
            "visual_intent": "Excluded."
        }]}
        clause = "the system transfers energy between components"
        payload = {"claims": [{
            "beat_index": 1, "proposition": clause, "subject": "the system",
            "predicate": "transfers", "qualifiers": None, "temporal_scope": None,
            "geographic_scope": None, "claim_type": "scientific",
            "research_priority": "high", "source_text": clause
        }], "non_factual_framing": [], "questions": [], "unclassified_items": []}
        summary = ensure_source_coverage(payload, plan)
        require(summary["uncovered_token_count"] == 0,
                "Contextual source text surrounding a claim was not preserved.")
        require(any("Explain how" in item["text"] for item in payload["unclassified_items"]),
                "The directive/context prefix was silently dropped.")
    test("source coverage preserves directive context surrounding exact candidate clauses",
         source_coverage_preserves_directive_context_around_claims)

    def repeated_source_occurrence_is_not_covered_by_one_classification_record():
        plan = {"project_id": "coverage-repeat", "beats": [{
            "beat_index": 1, "title": "Repeated event", "narrative_role": "Explanation",
            "narration_intent": "The device formed. The device formed.", "visual_intent": "Excluded."}]}
        clause = "The device formed."
        payload = {"claims": [{"beat_index": 1, "proposition": clause,
            "subject": "The device", "predicate": "formed", "qualifiers": None,
            "temporal_scope": None, "geographic_scope": None, "claim_type": "scientific",
            "research_priority": "high", "source_text": clause}],
            "non_factual_framing": [], "questions": [], "unclassified_items": []}
        before = calculate_source_coverage(payload, plan)
        require(before["uncovered_token_count"] == 6,
                "One classification record incorrectly covered repeated source occurrences.")
        ensure_source_coverage(payload, plan)
        repeated = [item["text"] for item in payload["unclassified_items"] if item["beat_index"] == 1]
        require(any("The device formed." in item for item in repeated),
                "The second identical source occurrence was not preserved.")
        after = calculate_source_coverage(payload, plan)
        require(after["uncovered_token_count"] == 0,
                "Occurrence-aware preservation did not close source coverage.")
    test("one classification record cannot cover repeated identical source occurrences",
         repeated_source_occurrence_is_not_covered_by_one_classification_record)

    def repeated_text_across_fields_requires_separate_coverage_records():
        plan = {"project_id": "coverage-cross-field", "beats": [{
            "beat_index": 1, "title": "The device formed", "narrative_role": "The device formed",
            "narration_intent": "The device formed.", "visual_intent": "Excluded."}]}
        payload = {"claims": [{"beat_index": 1, "proposition": "The device formed.",
            "subject": "The device", "predicate": "formed", "qualifiers": None,
            "temporal_scope": None, "geographic_scope": None, "claim_type": "scientific",
            "research_priority": "high", "source_text": "The device formed."}],
            "non_factual_framing": [], "questions": [], "unclassified_items": []}
        before = calculate_source_coverage(payload, plan)
        require(before["uncovered_token_count"] == 6,
                "One claim record incorrectly covered duplicate text in separate source fields.")
        ensure_source_coverage(payload, plan)
        after = calculate_source_coverage(payload, plan)
        require(after["uncovered_token_count"] == 0,
                "Duplicate source fields were not independently preserved.")
    test("identical wording in separate source fields is covered occurrence by occurrence",
         repeated_text_across_fields_requires_separate_coverage_records)

    def correction_rejects_combined_multifield_framing_and_preserves_sources():
        plan = {"project_id": "correction-multifield-fixture", "beats": [
            {"beat_index": 1, "title": "The Silent Companion",
             "narrative_role": "Opening Hook/Establishment",
             "narration_intent": "Introduce the Moon as a constant, mysterious feature in our sky, setting the stage for its origin story.",
             "visual_intent": "Excluded visual text."},
            {"beat_index": 2, "title": "A factual beat",
             "narrative_role": "Explanation",
             "narration_intent": "The Moon formed from material orbiting Earth.",
             "visual_intent": "Excluded visual text."}
        ]}
        # Reproduces the observed failure shape: model concatenates title, role and
        # narration intent into a single non-contiguous classification entry.
        response = {
            "claims": [
                {"beat_index": 1, "source_span": "The Silent Companion",
                 "subject": "The Silent", "predicate": "Companion",
                 "claim_type": "other_factual", "research_priority": "low"},
                {"beat_index": 2, "source_span": "The Moon formed from material orbiting Earth.",
                 "subject": "The Moon", "predicate": "formed",
                 "claim_type": "planetary formation mechanism", "research_priority": "high",
                 "linguistic_assessment": {"language": "English",
                    "clause_status": "complete_declarative_assertion",
                    "predicate_status": "finite_or_language_equivalent_present",
                    "semantic_status": "factual_assertion", "reason": "Declarative clause."}}
            ],
            "non_factual_framing": [{"beat_index": 1,
                "text": "The Silent Companion Opening Hook/Establishment Introduce the Moon as a constant, mysterious feature in our sky, setting the stage for its origin story."}],
            "questions": [], "unclassified_items": []
        }
        normalized, rejected = normalize_correction_payload(response, plan, {"language": "English"})
        require(len(normalized["claims"]) == 1,
                "A valid factual candidate was discarded with an invalid framing entry.")
        require(len(rejected) == 2 and
                {item["category"] for item in rejected} == {"claims", "non_factual_framing"},
                "Invalid finite-verb claim and combined multi-field framing were not independently rejected.")
        require(any(item["beat_index"] == 1 for item in normalized["unclassified_items"]),
                "The source text from the rejected classification was not preserved as unclassified.")
        validate_claim_payload(normalized, plan)
        coverage = calculate_source_coverage(normalized, plan)
        require(coverage["uncovered_token_count"] == 0,
                "The correction payload does not account for all allowed source text.")
    test("correction rejects combined multi-field framing independently and preserves exact source text",
         correction_rejects_combined_multifield_framing_and_preserves_sources)

    def adaptive_batches_cover_each_beat_once_and_respect_estimated_budget():
        beats = [{"beat_index": i, "title": "T" * 20, "narrative_role": "R" * 40,
                  "narration_intent": "N" * 120, "visual_intent": "excluded"}
                 for i in range(1, 51)]
        batches = partition_beats_for_output(beats)
        flattened = [beat["beat_index"] for batch in batches for beat in batch]
        require(flattened == list(range(1, 51)), "Adaptive batches lost, duplicated, or reordered beats.")
        require(all(batch for batch in batches), "Adaptive partition emitted an empty batch.")
        require(len(batches) > 1, "Large synthetic workload was not divided into bounded batches.")
        require(all(len(batch) == 1 or sum(estimate_batch_output_tokens(b) for b in batch)
                    <= max(256, int(NUM_PREDICT * min(max(OUTPUT_BATCH_BUDGET_RATIO, 0.20), 0.80)))
                    for batch in batches), "A multi-beat batch exceeded its estimated output budget.")
    test("adaptive output-budget partition preserves every beat exactly once", adaptive_batches_cover_each_beat_once_and_respect_estimated_budget)

    def single_oversized_beat_remains_atomic_for_safe_failure():
        beat = {"beat_index": 91, "title": "T" * 10000, "narrative_role": "R",
                "narration_intent": "N", "visual_intent": "excluded"}
        batches = partition_beats_for_output([beat])
        require(len(batches) == 1 and batches[0] == [beat],
                "Partition must not split source fields or invent sub-beats.")
    test("an individually oversized beat remains intact for explicit safe failure", single_oversized_beat_remains_atomic_for_safe_failure)

    def truncated_ollama_response_is_returned_with_partial_text_and_metrics():
        class FakeResponse:
            def __init__(self): self.closed = False
            def raise_for_status(self): pass
            def iter_lines(self, decode_unicode=True):
                yield json.dumps({"message": {"content": "{\"claims\":["}}, ensure_ascii=False)
                yield json.dumps({"done": True, "done_reason": "length", "prompt_eval_count": 100,
                                  "eval_count": NUM_PREDICT}, ensure_ascii=False)
            def close(self): self.closed = True
        fake = FakeResponse()
        original_post = requests.post
        try:
            requests.post = lambda *args, **kwargs: fake
            raw_value, metrics_value = call_ollama("fixture-model", "fixture prompt", time.monotonic())
        finally:
            requests.post = original_post
        require(raw_value == "{\"claims\":[", "Partial streamed response was not preserved.")
        require(metrics_value.get("truncated") is True and metrics_value.get("done_reason") == "length",
                "Truncation metadata was not returned to the caller.")
        require(fake.closed, "Streaming response was not closed.")
    test("Ollama truncation preserves partial response and exposes done_reason", truncated_ollama_response_is_returned_with_partial_text_and_metrics)

    def truncated_multi_beat_batch_is_split_and_all_beats_are_retained():
        import tempfile
        plan = {"project_id": "batch-fixture", "beats": [
            {"beat_index": i, "title": f"Rotation {i}", "narrative_role": "Assertion",
             "narration_intent": "The device rotates around the axis.", "visual_intent": "excluded"}
            for i in range(1, 5)]}
        profile = {"language": "English"}
        original_call = call_ollama
        calls = {"count": 0}
        def fake_call(model, prompt, started):
            calls["count"] += 1
            if calls["count"] == 1:
                return "{\"claims\":[", {"done_reason": "length", "truncated": True,
                                                   "response_chars": 11, "response_sha256": sha256_text("{\"claims\":[")}
            first_index = 1 if calls["count"] == 2 else 3
            rows = []
            for beat_index in (first_index, first_index + 1):
                rows.append({"beat_index": beat_index,
                    "source_span": "The device rotates around the axis.",
                    "subject": "The device", "predicate": "rotates",
                    "qualifiers": None, "temporal_scope": None, "geographic_scope": None,
                    "claim_type": "mechanical behavior", "research_priority": "medium",
                    "linguistic_assessment": {"language": "English",
                        "clause_status": "complete_declarative_assertion",
                        "predicate_status": "finite_or_language_equivalent_present",
                        "semantic_status": "factual_assertion", "reason": "Complete declarative clause."}})
            return json.dumps({"claims": rows, "non_factual_framing": [], "questions": [],
                               "unclassified_items": []}), {"done_reason": "stop", "truncated": False,
                               "response_chars": 1000, "response_sha256": sha256_text("fixture"),
                               "prompt_tokens": 100, "generated_tokens": 200}
        try:
            globals()["call_ollama"] = fake_call
            with tempfile.TemporaryDirectory() as td:
                attempts, paths = [], []
                payload, metrics = extract_initial_batches("fixture-model", plan, profile,
                    Path(td), time.monotonic(), attempts, paths)
                require(len(payload["claims"]) == 4, "Split extraction lost candidate claims.")
                require(sorted(row["beat_index"] for row in payload["claims"]) == [1, 2, 3, 4],
                        "Split extraction duplicated or omitted beat claims.")
                require(len(paths) == 3 and len(attempts) == 3,
                        "Initial truncated response and both split responses were not recorded.")
                require(any(row["validation_status"] == "recovered_by_smaller_batches" for row in attempts),
                        "Parent truncation was not marked as recovered by smaller batches.")
                require(metrics["batch_count"] == 2, "Successful child batches were not counted.")
        finally:
            globals()["call_ollama"] = original_call
    test("truncated multi-beat extraction is split, saved, and fully reassembled", truncated_multi_beat_batch_is_split_and_all_beats_are_retained)

    def truncated_recovery_batch_is_split_and_reassembled():
        import tempfile
        plan = {"project_id": "recovery-batch-fixture", "beats": [
            {"beat_index": i, "title": f"Rotation {i}", "narrative_role": "Assertion",
             "narration_intent": "The device rotates around the axis.", "visual_intent": "excluded"}
            for i in range(1, 5)]}
        profile = {"language": "English"}
        original_call = call_ollama
        calls = {"count": 0}
        def fake_call(model, prompt, started):
            calls["count"] += 1
            if calls["count"] == 1:
                return "{\"claims\":[", {"done_reason": "length", "truncated": True,
                                                   "response_chars": 11, "response_sha256": sha256_text("{\"claims\":[")}
            first_index = 1 if calls["count"] == 2 else 3
            rows = []
            for beat_index in (first_index, first_index + 1):
                rows.append({"beat_index": beat_index,
                    "source_span": "The device rotates around the axis.",
                    "subject": "The device", "predicate": "rotates",
                    "qualifiers": None, "temporal_scope": None, "geographic_scope": None,
                    "claim_type": "mechanical behavior", "research_priority": "medium",
                    "linguistic_assessment": {"language": "English",
                        "clause_status": "complete_declarative_assertion",
                        "predicate_status": "finite_or_language_equivalent_present",
                        "semantic_status": "factual_assertion", "reason": "Complete declarative clause."}})
            return json.dumps({"claims": rows, "non_factual_framing": [], "questions": [],
                               "unclassified_items": []}), {"done_reason": "stop", "truncated": False,
                               "response_chars": 1000, "response_sha256": sha256_text("fixture"),
                               "prompt_tokens": 100, "generated_tokens": 200}
        try:
            globals()["call_ollama"] = fake_call
            with tempfile.TemporaryDirectory() as td:
                attempts, paths = [], []
                recovered, rejected, metrics = extract_recovery_batches(
                    "fixture-model", plan, plan["beats"], profile, Path(td), time.monotonic(), attempts, paths
                )
                require(len(recovered["claims"]) == 4, "Split recovery lost candidate claims.")
                require(not rejected, "Valid recovery candidates were unexpectedly rejected.")
                require(sorted(row["beat_index"] for row in recovered["claims"]) == [1, 2, 3, 4],
                        "Split recovery duplicated or omitted beat claims.")
                require(len(paths) == 3 and len(attempts) == 3,
                        "Initial truncated recovery and both split responses were not recorded.")
                require(metrics["batch_count"] == 2, "Successful recovery child batches were not counted.")
        finally:
            globals()["call_ollama"] = original_call
    test("truncated focused-recovery batch is split, saved, and fully reassembled", truncated_recovery_batch_is_split_and_reassembled)

    return results


def main() -> int:
    started = time.monotonic()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid.uuid4().hex[:8]
    output_dir = STAGE3_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_path = output_dir / "stage_03_checkpoint.json"
    manifest = {"stage_id": STAGE_ID, "stage_version": STAGE_VERSION,
                "implementation_revision": PATCH_REVISION, "schema_version": STAGE_SCHEMA,
                "run_id": run_id, "started_at_utc": utc_now(), "status": "running",
                "execution_status": "running", "structural_validation_status": "pending",
                "evidence_sufficiency_status": "not_applicable", "human_approval_status": "pending_stage_02_receipt_verification",
                "current_operation": "initialize", "last_completed_operation": None,
                "scope": {"research_performed": False, "evidence_extracted": False, "claims_approved": False}}
    attempt_records: list[dict[str, Any]] = []
    response_paths: list[Path] = []
    def checkpoint(operation: str, completed: str | None = None) -> None:
        manifest["current_operation"] = operation
        if completed is not None: manifest["last_completed_operation"] = completed
        atomic_json(checkpoint_path, {"run_id": run_id, "updated_at_utc": utc_now(),
                                      "current_operation": operation,
                                      "last_completed_operation": manifest["last_completed_operation"]})
    try:
        log(f"Starting {STAGE_ID} v{STAGE_VERSION}.", started)
        checkpoint("offline_tests")
        tests = offline_tests()
        failed = [item for item in tests if item["status"] != "passed"]
        report_path = output_dir / "stage_03_test_report.json"
        atomic_json(report_path, {"stage_id": STAGE_ID, "stage_version": STAGE_VERSION,
                                  "implementation_revision": PATCH_REVISION,
                                  "created_at_utc": utc_now(), "offline_tests": tests,
                                  "passed": len(tests)-len(failed), "failed": len(failed),
                                  "status": "passed" if not failed else "failed"})
        require(not failed, f"Offline tests failed: {[x['name'] for x in failed]}")
        log(f"Offline tests passed: {len(tests)}/{len(tests)}.", started)
        checkpoint("discover_and_verify_stage_02")
        configured = os.environ.get("UDE_STAGE2_PLAN", "").strip()
        plan_path = Path(configured).expanduser() if configured else discover_stage2_plan()
        plan, stage2_manifest, stage2_manifest_path, _, profile = verify_stage2_bundle(plan_path, require_profile=True)
        require(isinstance(profile, dict), "Verified domain profile is required for Stage 03.")
        manifest["human_approval_status"] = "stage_02_profile_settings_approval_verified"
        manifest["profile_id"] = profile["profile_id"]
        manifest["profile_hash"] = profile["profile_hash"]
        plan_hash = sha256_file(plan_path)
        checkpoint("stage_02_bundle_verified", "discover_and_verify_stage_02")
        # Stage 02 records the selected local model in both runtime and plan provenance.
        # Require agreement; do not guess a model.
        handoff = stage2_manifest.get("runtime", {})
        runtime_model = handoff.get("model") or handoff.get("primary_model")
        provenance_model = plan.get("provenance", {}).get("model")
        require(isinstance(runtime_model, str) and runtime_model.strip(),
                "Verified Stage 02 manifest runtime.model is missing.")
        require(isinstance(provenance_model, str) and provenance_model.strip(),
                "Verified Stage 02 story-plan provenance.model is missing.")
        require(runtime_model == provenance_model,
                "Stage 02 runtime model and story-plan provenance model do not match.")
        model = runtime_model
        require(isinstance(model, str) and model.strip(), "Verified Stage 02 handoff has no local Ollama model identity.")
        checkpoint("ollama_preflight")
        runtime = ollama_preflight(model, started)
        checkpoint("model_extraction")
        payload, metrics = extract_initial_batches(
            model, plan, profile, output_dir, started, attempt_records, response_paths
        )
        checkpoint("initial_extraction_batches_completed", "model_extraction")
        # A focused second pass revisits unresolved source text, regardless of language
        # or directive wording. This is not a blind retry; it uses a separate recovery contract.
        recovery_beats = select_recovery_beats(payload, plan)
        recovery_metrics = None
        if recovery_beats:
            checkpoint("focused_unresolved_source_recovery")
            log(f"Focused recovery: reviewing {len(recovery_beats)} unresolved beat(s).", started)
            recovery_payload, recovery_rejections, recovery_metrics = extract_recovery_batches(
                model, plan, recovery_beats, profile, output_dir, started, attempt_records, response_paths
            )
            recovery_payload = demote_rhetorical_claims(recovery_payload)
            payload = merge_recovery_payload(payload, recovery_payload, recovery_beats)
            payload = demote_rhetorical_claims(payload)
            validate_claim_payload(payload, plan, profile)
            metrics = {"initial_extraction": metrics, "focused_recovery": recovery_metrics,
                       "attempt_count": len(attempt_records),
                       "rejected_recovery_candidates": recovery_rejections}
        source_coverage = validate_pipeline_ready_payload(payload, plan, profile)
        checkpoint("model_output_validated", "model_extraction")
        profile_path = Path(stage2_manifest["input"]["domain_profile_path"]).expanduser().resolve()
        output = build_output(payload, plan, Path(plan_path).resolve(), stage2_manifest_path,
                              model, runtime, metrics, profile_path)
        output_path = output_dir / "03_atomic_claims.json"
        atomic_json(output_path, output)
        # Re-read and validate the artifact written to disk.
        saved = load_json(output_path)
        require(saved.get("schema_version") == STAGE_SCHEMA and saved.get("project_id") == plan.get("project_id"),
                "Written Stage 03 artifact failed read-back validation.")
        require(len(saved.get("beat_traceability", [])) == len(plan["beats"]),
                "Written Stage 03 artifact lost beat traceability.")
        checkpoint("output_verified", "model_output_validated")
        manifest.update({"status": "passed", "execution_status": "passed",
                         "structural_validation_status": "passed", "completed_at_utc": utc_now(),
                         "current_operation": "completed", "last_completed_operation": "output_verified",
                         "input": {"stage_02_plan_path": str(Path(plan_path).resolve()),
                                   "stage_02_plan_sha256": plan_hash,
                                   "stage_02_manifest_path": str(stage2_manifest_path),
                                   "stage_02_manifest_sha256": sha256_file(stage2_manifest_path),
                                   "project_id": plan["project_id"],
                                   "profile_id": profile["profile_id"],
                                   "profile_hash": profile["profile_hash"],
                                   "profile_schema_version": profile["profile_schema_version"],
                                   "domain_profile_path": stage2_manifest["input"]["domain_profile_path"],
                                   "domain_profile_artifact_sha256": stage2_manifest["input"]["domain_profile_sha256"]},
                         "runtime": runtime, "model_metrics": metrics, "model_attempts": attempt_records,
                         "outputs": {"atomic_claims": str(output_path), "atomic_claims_sha256": sha256_file(output_path),
                                     "test_report": str(report_path), "test_report_sha256": sha256_file(report_path)},
                         "artifact_inventory": [{"path": str(output_path), "sha256": sha256_file(output_path), "bytes": output_path.stat().st_size},
                                                {"path": str(report_path), "sha256": sha256_file(report_path), "bytes": report_path.stat().st_size}] +
                                               [{"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size} for path in response_paths],
                         "validation": {"claim_count": len(output["claims"]),
                                        "beat_count": len(output["beat_traceability"]),
                                        "non_factual_framing_count": len(output["non_factual_framing"]),
                                        "question_count": len(output["questions"]),
                                        "unclassified_count": len(output["unclassified_items"]),
                                        "focused_recovery_beats": [b["beat_index"] for b in recovery_beats],
                                        "focused_recovery_performed": bool(recovery_beats),
                                        "all_claims_unapproved": True,
                                        "research_performed": False,
                                        "profile_id": profile["profile_id"],
                                        "profile_hash": profile["profile_hash"],
                                        "linguistic_assessment_method": "profile_language_model_assessment_plus_python_exact_span_checks",
                                        "source_coverage": source_coverage}})
        atomic_json(output_dir / "stage_03_manifest.json", manifest)
        log("STAGE 03 PASSED — candidate atomic claims extracted; none approved.", started)
        log(f"Claims artifact: {output_path}", started)
        return 0
    except Exception as exc:
        manifest.update({"status": "failed", "execution_status": "failed",
                         "completed_at_utc": utc_now(), "error": f"{type(exc).__name__}: {exc}",
                         "traceback": traceback.format_exc(), "model_attempts": attempt_records,
                         "diagnostic_response_files": [{"path": str(path), "sha256": sha256_file(path),
                             "bytes": path.stat().st_size} for path in response_paths if path.is_file()],
                         "elapsed_seconds": round(time.monotonic()-started, 3)})
        try:
            atomic_json(output_dir / "stage_03_failure.json", manifest)
            atomic_json(output_dir / "stage_03_manifest.json", manifest)
        except Exception as write_exc:
            log(f"Failure artifact write also failed: {type(write_exc).__name__}: {write_exc}", started, "ERROR")
        log(f"STAGE 03 FAILED: {type(exc).__name__}: {exc}", started, "ERROR")
        return 1


def run_notebook_safe_entrypoint() -> None:
    """Finish normally on success; raise a visible error only when the stage fails."""
    exit_code = main()
    if exit_code != 0:
        raise RuntimeError(
            f"Stage 03 failed with exit code {exit_code}; see the failure manifest above."
        )


if __name__ == "__main__":
    run_notebook_safe_entrypoint()
