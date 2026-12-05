# UDE — STAGE 03: ATOMIC CLAIMS
# Version: 0.1.5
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
STAGE_VERSION = "0.1.5"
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


def verify_stage2_bundle(plan_path: Path) -> tuple[dict[str, Any], dict[str, Any], Path, Path]:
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
    if expected_report_hash:
        require(sha256_file(report_path) == expected_report_hash, "Stage 02 test-report SHA-256 mismatch.")
    validate_story_plan_minimal(plan)
    return plan, manifest, manifest_path, report_path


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


# Conservative English finite-verb vocabulary used only as a structural guard.
# It prevents topic fragments and bare participles/gerunds from being promoted to claims.
FINITE_VERB_FORMS = {
    "am", "is", "are", "was", "were", "be", "been", "being", "has", "have", "had",
    "do", "does", "did", "can", "could", "may", "might", "must", "shall", "should", "will", "would",
    "forms", "form", "formed", "originates", "originated", "began", "begins",
    "remains", "remain", "suggests", "suggest", "supports", "support", "shows", "show",
    "indicates", "indicate", "demonstrates", "demonstrate", "reveals", "reveal",
    "coalesces", "coalesce", "collides", "collide", "impacts", "impact", "vaporizes",
    "vaporized", "ejects", "ejected", "produces", "produced", "creates", "created",
    "contains", "contain", "includes", "include", "consists", "consist", "causes", "cause",
    "drives", "drive", "explains", "explain", "accounts", "account", "predicts", "predict",
    "stabilizes", "stabilize", "affects", "affect", "influences", "influence",
    "orbits", "orbit", "rotates", "rotate", "moves", "move", "forms", "formed",
    "isotopes", "differs", "differ", "matches", "match", "shares", "share",
    "settles", "settle", "increases", "increase", "decreases", "decrease",
    "occurred", "occurs", "occur", "exists", "exist", "became", "becomes", "become", "retains", "retained", "retain",
    "accounts", "fits", "fit", "provides", "provide", "requires", "require",
    "shows", "showed", "proposes", "proposed", "states", "state", "argues", "argue",
}


def _find_casefold_span(haystack: str, needle: str) -> int:
    return haystack.casefold().find(needle.casefold())


def has_finite_predicate(predicate: str) -> bool:
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", predicate.casefold())
    return any(word in FINITE_VERB_FORMS for word in words)


def validate_assertion_structure(source_text: str, subject: str, predicate: str, claim_label: str) -> None:
    subject_pos = _find_casefold_span(source_text, subject)
    predicate_pos = _find_casefold_span(source_text, predicate)
    require(subject_pos >= 0 and predicate_pos >= 0,
            f"{claim_label} subject/predicate must be exact phrases in the source span.")
    require(subject_pos < predicate_pos,
            f"{claim_label} is not a subject-before-predicate declarative clause; topic fragments rejected.")
    require(predicate_pos >= subject_pos + len(subject),
            f"{claim_label} predicate must follow the subject without overlap.")
    require(has_finite_predicate(predicate),
            f"{claim_label} predicate has no recognized finite verb; noun phrases and bare participles are not claims.")


RESEARCH_INSTRUCTION_RE = re.compile(
    r"\b(?:explain|discuss|describe|detail|examine|compare|investigate|introduce|"
    r"analyze|analyse|explore|assess|evaluate|identify|outline)\b",
    flags=re.IGNORECASE,
)

# Clear metaphor/rhetoric patterns must not be promoted to factual candidates.
RHETORICAL_ASSERTION_RE = re.compile(
    r"\b(?:is|are|was|were)\s+(?:a|an)\s+(?:testament|tribute|symbol|metaphor|reminder|reflection|embodiment)\s+to\b|"
    r"\b(?:serves?|stands?)\s+as\s+(?:a\s+)?(?:testament|symbol|reminder|metaphor)\b|"
    r"\b(?:symbolizes|symbolises|embodies|personifies)\b",
    flags=re.IGNORECASE,
)

DIRECTIVE_RE = re.compile(
    r"\b(?:explain|discuss|describe|detail|examine|compare|investigate|introduce|"
    r"analyze|analyse|explore|assess|evaluate|identify|outline|reflect|show|"
    r"summarize|summarise|reinforce|state|present|demonstrate|conclude)\b",
    flags=re.IGNORECASE,
)

def demote_rhetorical_claims(payload: dict[str, Any]) -> dict[str, Any]:
    """Move unmistakably metaphorical assertions out of factual candidate claims."""
    claims = []
    framing = list(payload.get("non_factual_framing", []))
    for claim in payload.get("claims", []):
        text = str(claim.get("source_text") or claim.get("proposition") or "")
        if RHETORICAL_ASSERTION_RE.search(text):
            framing.append({
                "beat_index": claim["beat_index"],
                "text": text,
                "reason": "Metaphorical or rhetorical formulation; not a directly falsifiable factual proposition."
            })
        else:
            claims.append(claim)
    return {**payload, "claims": claims, "non_factual_framing": framing}

def select_recovery_beats(payload: dict[str, Any], plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Select unresolved directive beats for a focused embedded-clause extraction pass."""
    unresolved = {
        item.get("beat_index") for item in payload.get("unclassified_items", [])
        if isinstance(item, dict) and isinstance(item.get("beat_index"), int)
    }
    return [beat for beat in plan.get("beats", [])
            if beat.get("beat_index") in unresolved and DIRECTIVE_RE.search(beat_source_text(beat))]

def build_recovery_prompt(plan: dict[str, Any], target_beats: list[dict[str, Any]]) -> str:
    """Build a narrow second-pass prompt for clauses embedded inside directive wording."""
    compact = [{
        "beat_index": beat["beat_index"],
        "title": beat["title"],
        "narrative_role": beat["narrative_role"],
        "narration_intent": beat["narration_intent"],
    } for beat in target_beats]
    return f'''Focused recovery pass: inspect unresolved directive beats for factual clauses embedded
inside the instruction. This is NOT a general rewrite and NOT outside research.

For each beat, distinguish the directive's main verb from any subordinate assertion.
- In patterns such as "Explain how [subject] [finite verb] ..." or
  "Reflect on how [subject] can [finite verb] ...", remove only the directive and
  complementizer, then return the exact subordinate clause as source_span.
- A colon does not itself create a factual assertion. A list of nouns is not a claim.
- An infinitive, gerund, participle, topic label, or noun phrase without a finite
  predicate is not a claim.
- Do not supply a missing subject, verb, cause, object, or connecting words.
- The source_span must be an exact contiguous substring of that beat's allowed text.
- Return the smallest complete, independently meaningful assertion. Do not combine
  separate propositions. Subject and predicate must each be exact phrases in the span.
- Metaphors such as "X is a testament to Y" are rhetorical framing, not factual claims.
- If no complete factual assertion is literally present, retain the item as unclassified.
- Every supplied beat must appear in exactly one or more output categories: claims,
  non_factual_framing, questions, or unclassified_items.

Examples of the distinction (illustrative only):
- "Explain how the engine converts heat into motion." -> the exact clause
  "the engine converts heat into motion" is a candidate.
- "Reflect on how models can explain observations." -> the exact clause
  "models can explain observations" is a candidate.
- "Introduce the engine as a compact machine." -> no factual clause; keep unresolved.
- "Describe the engine's rotating parts." -> no finite assertion; keep unresolved.

Return JSON only, using this exact shape:
{{
  "claims": [{{"beat_index": 1, "source_span": "exact clause",
    "subject": "exact subject", "predicate": "exact finite predicate",
    "qualifiers": null, "temporal_scope": null, "geographic_scope": null,
    "claim_type": "scientific|historical|geographical|quantitative|causal|other_factual",
    "research_priority": "high|medium|low"}}],
  "non_factual_framing": [{{"beat_index":1,"text":"exact text","reason":"..."}}],
  "questions": [{{"beat_index":1,"text":"exact question"}}],
  "unclassified_items": [{{"beat_index":1,"text":"exact text","reason":"..."}}]
}}

UNRESOLVED BEATS:
{json.dumps(compact, ensure_ascii=False, indent=2)}'''

def merge_recovery_payload(base: dict[str, Any], recovered: dict[str, Any],
                           target_beats: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge a validated recovery response without losing unresolved source traceability."""
    target_ids = {beat["beat_index"] for beat in target_beats}
    for field in ("claims", "non_factual_framing", "questions", "unclassified_items"):
        for item in recovered.get(field, []):
            require(item.get("beat_index") in target_ids,
                    f"Recovery pass added {field} for non-target beat {item.get('beat_index')!r}.")
    merged = {field: list(base.get(field, [])) for field in
              ("claims", "non_factual_framing", "questions", "unclassified_items")}
    # Replace only the original unclassified marker for each targeted beat.
    merged["unclassified_items"] = [item for item in merged["unclassified_items"]
                                    if item.get("beat_index") not in target_ids]
    for field in ("claims", "non_factual_framing", "questions", "unclassified_items"):
        merged[field].extend(recovered.get(field, []))
    represented = {item.get("beat_index") for field in
                   ("claims", "non_factual_framing", "questions", "unclassified_items")
                   for item in recovered.get(field, [])}
    # If the recovery model omitted a target beat, restore its original unresolved record.
    for item in base.get("unclassified_items", []):
        if item.get("beat_index") in target_ids and item.get("beat_index") not in represented:
            merged["unclassified_items"].append(item)
    return merged


def validate_research_intent_coverage(payload: dict[str, Any], plan: dict[str, Any]) -> None:
    """Do not let research instructions disappear into cinematic framing."""
    represented = set()
    for field in ("claims", "questions", "unclassified_items"):
        for item in payload.get(field, []):
            if isinstance(item, dict) and isinstance(item.get("beat_index"), int):
                represented.add(item["beat_index"])
    for beat in plan.get("beats", []):
        beat_index = beat.get("beat_index")
        allowed_text = beat_source_text(beat)
        if RESEARCH_INSTRUCTION_RE.search(allowed_text):
            require(
                beat_index in represented,
                f"Research-instruction beat {beat_index} was omitted or classified only as non-factual framing; "
                "retain its factual clause as an exact candidate, or classify its unresolved content as a question/unclassified item."
            )


def validate_pipeline_ready_payload(payload: dict[str, Any], plan: dict[str, Any]) -> None:
    validate_research_intent_coverage(payload, plan)
    require(
        bool(payload.get("claims")),
        "Stage 03 extracted zero candidate claims. A research documentary cannot hand an empty claim set to Stage 04; "
        "revisit the story-plan wording or extraction result. No claims were invented."
    )


def validate_claim_payload(payload: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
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
        require(claim["claim_type"] in {"scientific", "historical", "geographical", "quantitative", "causal", "other_factual"},
                f"Claim {idx} has unsupported claim_type.")
        require(claim["research_priority"] in {"high", "medium", "low"},
                f"Claim {idx} has unsupported research_priority.")
        for field in ("qualifiers", "temporal_scope", "geographic_scope"):
            require(field in claim and (claim[field] is None or isinstance(claim[field], str)),
                    f"Claim {idx} has invalid {field}.")
        source_text = claim["source_text"].strip()
        require(not RHETORICAL_ASSERTION_RE.search(source_text),
                f"Claim {idx} is metaphorical/rhetorical wording, not a factual candidate.")
        beat_text = beat_source_text(beats[beat_index])
        require(source_text in beat_text,
                f"Claim {idx} source_text is not an exact substring of its beat's allowed text; unsupported addition rejected.")
        normalized_source = normalize_for_match(source_text)
        for field in ("subject", "predicate"):
            token = normalize_for_match(claim[field])
            require(token and token in normalized_source,
                    f"Claim {idx} {field} is not anchored in source_text.")
        validate_assertion_structure(source_text, claim["subject"], claim["predicate"], f"Claim {idx}")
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
                            "temporal_scope", "geographic_scope", "claim_type", "research_priority"}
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
        source_span = source_span.strip()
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
        }
        normalized_claims.append(normalized_claim)
    return {
        "claims": normalized_claims,
        "non_factual_framing": model_payload.get("non_factual_framing", []),
        "questions": model_payload.get("questions", []),
        "unclassified_items": model_payload.get("unclassified_items", []),
    }


def build_prompt(plan: dict[str, Any]) -> str:
    compact_beats = []
    for beat in plan["beats"]:
        compact_beats.append({
            "beat_index": beat["beat_index"],
            "title": beat["title"],
            "narrative_role": beat["narrative_role"],
            "narration_intent": beat["narration_intent"],
            "visual_intent_EXCLUDE_FROM_FACTUAL_EXTRACTION": beat["visual_intent"],
        })
    return f'''Extract candidate factual propositions from this verified story plan.

CORE CONTRACT — RETURN SOURCE SPANS, NOT REWRITTEN PROPOSITIONS
- This is extraction only. Do not research, fact-check, infer, or use outside knowledge.
- Factual source material is limited to title, narrative_role, and narration_intent.
  visual_intent is shown for context but MUST NOT be used as factual source text.
- For each candidate, return ONE exact contiguous source_span copied character-for-character
  from the allowed text. Do not generate a separate proposition or source_text field.
  Python will deterministically assign proposition = source_span = source_text.
- Return subject and predicate as exact phrases copied from within source_span.
- A claim must be a complete declarative assertion: a subject followed by a finite predicate.
  A topic, noun phrase, heading, gerund fragment, participle fragment, or editorial instruction
  is NOT a claim. Examples that are NOT claims: “the Moon as a fundamental part...”,
  “the newly formed Moon settling...”, “the chemical and isotopic similarities...”.
- The subject must occur before the predicate. The predicate must contain a finite verb.
- Never convert a directive word into the predicate. For “Introduce the Giant Impact Theory as
  the leading explanation”, do NOT output “the Giant Impact Theory as...” as a claim.
  Preserve the full research topic in unclassified_items or questions.
- For “Explain how the impact vaporized material into orbit”, the exact subordinate clause
  “the impact vaporized material into orbit” may be a candidate because it is a complete
  subject + finite-predicate assertion already present verbatim.
- For “Explain the Moon’s gravitational influence”, there is no complete assertion; keep it
  unresolved in unclassified_items or questions. Never invent “the Moon influences...”.
- Do not split or combine unless each resulting source_span is independently a complete
  declarative proposition copied verbatim. If uncertain, use unclassified_items.
- Research instructions must not disappear into non_factual_framing. Every such beat must be
  represented by a claim, question, or unclassified item.
- Use non_factual_framing only for genuinely poetic, emotional, rhetorical, or metaphorical text.
- Do not add dates, numbers, causes, names, locations, or mechanisms absent from the source.
- All candidates remain unapproved. No research, evidence extraction, or truth determination.
- Preserve beat_index exactly.

JSON ONLY, exact shape:
{{
  "claims": [{{
    "beat_index": 1,
    "source_span": "exact complete declarative clause copied verbatim",
    "subject": "exact subject phrase copied from source_span",
    "predicate": "exact predicate phrase copied from source_span",
    "qualifiers": null, "temporal_scope": null, "geographic_scope": null,
    "claim_type": "scientific|historical|geographical|quantitative|causal|other_factual",
    "research_priority": "high|medium|low"
  }}],
  "non_factual_framing": [{{"beat_index":1,"text":"...","reason":"..."}}],
  "questions": [{{"beat_index":1,"text":"..."}}],
  "unclassified_items": [{{"beat_index":1,"text":"...","reason":"..."}}]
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
    require(bool(raw), "Ollama returned empty output; no blind retry is permitted.")
    require(done_reason != "length", "Ollama output was truncated (done_reason=length); refusing blind retry.")
    return raw, {"done_reason": done_reason, "prompt_tokens": prompt_tokens,
                 "generated_tokens": generated_tokens, "response_chars": len(raw),
                 "response_sha256": sha256_text(raw)}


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
            "duplicate_of": duplicate_of,
            "approval_status": "not_approved",
        })
    return {**payload, "claims": claims}


def build_output(payload: dict[str, Any], plan: dict[str, Any], plan_path: Path,
                 manifest_path: Path, model: str, runtime: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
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
        "provenance": {"input_stage_id": "02_story_planning", "input_stage_version": plan.get("stage_version"),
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
            {"beat_index": 1, "title": "The Moon formed from debris", "narrative_role": "Scientific explanation",
             "narration_intent": "The Moon formed from debris after a giant impact.", "visual_intent": "A glowing cinematic impact scene."},
            {"beat_index": 2, "title": "A mystery remains", "narrative_role": "Suspenseful transition",
             "narration_intent": "Could the impact explain the Moon's composition?", "visual_intent": "A dramatic lunar close-up."},
            {"beat_index": 3, "title": "A cosmic dance", "narrative_role": "Poetic framing",
             "narration_intent": "The young worlds danced through a sea of fire.", "visual_intent": "Flames and planets."},
        ]}
    def claim_fixture():
        return {"claims": [{"beat_index": 1, "proposition": "The Moon formed from debris after a giant impact.",
            "subject": "The Moon", "predicate": "formed", "qualifiers": "after a giant impact",
            "temporal_scope": None, "geographic_scope": None, "claim_type": "scientific",
            "research_priority": "high", "source_text": "The Moon formed from debris after a giant impact."}],
            "non_factual_framing": [{"beat_index": 3, "text": "The young worlds danced through a sea of fire.", "reason": "poetic/metaphorical"}],
            "questions": [{"beat_index": 2, "text": "Could the impact explain the Moon's composition?"}], "unclassified_items": []}
    test("accepts one atomic proposition anchored to exact beat text", lambda: validate_claim_payload(claim_fixture(), fixture_plan()))
    def rejects_reordered_source_vocabulary():
        payload = claim_fixture()
        payload["claims"][0]["proposition"] = "A giant impact formed the Moon from debris."
        try:
            validate_claim_payload(payload, fixture_plan())
        except ValueError as exc:
            require("match source_text exactly" in str(exc), "Unexpected rejection reason.")
            return
        raise AssertionError("Reordered source vocabulary was accepted as an equivalent claim.")
    test("rejects proposition assembled by rearranging source words", rejects_reordered_source_vocabulary)
    def accepts_case_and_punctuation_only_variation():
        payload = claim_fixture()
        payload["claims"][0]["proposition"] = "THE MOON FORMED FROM DEBRIS AFTER A GIANT IMPACT!"
        validate_claim_payload(payload, fixture_plan())
    test("allows only case and punctuation normalization, not paraphrase", accepts_case_and_punctuation_only_variation)
    def rejects_question_as_claim():
        plan = fixture_plan()
        payload = claim_fixture()
        payload["claims"][0].update({"proposition": "Could the impact explain the Moon's composition?",
            "subject": "the impact", "predicate": "explain",
            "source_text": "Could the impact explain the Moon's composition?", "beat_index": 2})
        try:
            validate_claim_payload(payload, plan)
        except ValueError as exc:
            require("source question" in str(exc), "Unexpected question rejection reason.")
            return
        raise AssertionError("A question was accepted as an asserted factual claim.")
    test("keeps questions out of factual claims", rejects_question_as_claim)
    def compound_split():
        payload = claim_fixture(); payload["claims"].append({**payload["claims"][0], "proposition": "The Moon formed from debris and Earth retained the debris.", "subject": "The Moon", "predicate": "formed"})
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
        payload = claim_fixture(); payload["claims"][0]["source_text"] = "The Moon formed from debris after a giant impact in 1900."
        try: validate_claim_payload(payload, fixture_plan())
        except ValueError: return
        raise AssertionError("Non-source text was accepted.")
    test("rejects source text not present verbatim in the beat", rejects_non_exact_source)
    def visual_only_not_source():
        payload = claim_fixture(); payload["claims"][0]["source_text"] = "A glowing cinematic impact scene."
        try: validate_claim_payload(payload, fixture_plan())
        except ValueError: return
        raise AssertionError("Visual intent was accepted as factual source.")
    test("prevents visual-intent contamination", visual_only_not_source)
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
        plan["beats"][0]["narration_intent"] = "The Moon formed from debris. Earth retained its original mass."
        source = plan["beats"][0]["narration_intent"]
        payload = {"claims": [
            {"beat_index": 1, "proposition": "The Moon formed from debris.", "subject": "The Moon", "predicate": "formed", "qualifiers": None, "temporal_scope": None, "geographic_scope": None, "claim_type": "scientific", "research_priority": "high", "source_text": "The Moon formed from debris."},
            {"beat_index": 1, "proposition": "Earth retained its original mass.", "subject": "Earth", "predicate": "retained", "qualifiers": "original", "temporal_scope": None, "geographic_scope": None, "claim_type": "scientific", "research_priority": "medium", "source_text": "Earth retained its original mass."}],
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
        repeated["source_text"] = "The Moon formed from debris after a giant impact."
        # A duplicate in another beat is not merged because provenance must remain visible.
        result = assign_stable_ids({**payload, "claims": payload["claims"] + [repeated]}, "fixture-project")
        require(result["claims"][1]["duplicate_of"] == result["claims"][0]["claim_id"], "Cross-beat duplicate relationship was not recorded.")
        require(result["claims"][1]["claim_id"] != result["claims"][0]["claim_id"], "Cross-beat traceability was collapsed.")
    test("repeated proposition in another beat retains separate beat traceability", separate_cross_beat_repeat)
    def moon_story_plan_regression():
        # Exact passages copied from the user's actual Stage 02 Moon story plan.
        moon_plan = {"project_id": "how-the-moon-formed-the-giant-impact-theory", "beats": [
            {"beat_index": 2, "title": "A Cosmic Mystery", "narrative_role": "Problem Definition",
             "narration_intent": "State the mystery: despite its proximity, the Moon's formation remains one of science's greatest puzzles.",
             "visual_intent": "Abstract visuals excluded."},
            {"beat_index": 8, "title": "Isotopic Match", "narrative_role": "Evidence Climax",
             "narration_intent": "Explain that the shared isotopic signatures strongly suggest a common origin, validating the impact theory.",
             "visual_intent": "Microscopic visuals excluded."},
            {"beat_index": 9, "title": "A Powerful Fit", "narrative_role": "Synthesis/Validation",
             "narration_intent": "Summarize how the theory successfully accounts for both the physical mechanics and the chemical evidence.",
             "visual_intent": "Composite visuals excluded."},
        ]}
        payload = {"claims": [
            {"beat_index": 2, "proposition": "the Moon's formation remains one of science's greatest puzzles",
             "subject": "the Moon's formation", "predicate": "remains", "qualifiers": None,
             "temporal_scope": None, "geographic_scope": None, "claim_type": "scientific",
             "research_priority": "high", "source_text": "the Moon's formation remains one of science's greatest puzzles"},
            {"beat_index": 8, "proposition": "the shared isotopic signatures strongly suggest a common origin",
             "subject": "the shared isotopic signatures", "predicate": "strongly suggest", "qualifiers": None,
             "temporal_scope": None, "geographic_scope": None, "claim_type": "scientific",
             "research_priority": "high", "source_text": "the shared isotopic signatures strongly suggest a common origin"}],
            "non_factual_framing": [], "questions": [], "unclassified_items": []}
        validate_claim_payload(payload, moon_plan)
        # A plausible-sounding but unsourced addition must still be rejected.
        bad = json.loads(json.dumps(payload))
        bad["claims"][1]["proposition"] = "the shared isotopic signatures strongly suggest a common origin on Earth"
        try:
            validate_claim_payload(bad, moon_plan)
        except ValueError as exc:
            require("match source_text exactly" in str(exc), "Unexpected Moon regression rejection reason.")
            return
        raise AssertionError("Moon-plan factual addition was accepted.")
    test("Moon story-plan regression: exact passages accepted and added factual wording rejected", moon_story_plan_regression)
    def instructional_clause_is_extractable_without_rewriting():
        plan = {"project_id": "generic-documentary", "beats": [
            {"beat_index": 1, "title": "Research the process",
             "narrative_role": "Scientific explanation",
             "narration_intent": "Explain how the impact vaporized and ejected material into orbit.",
             "visual_intent": "Excluded visual description."}
        ]}
        exact_clause = "the impact vaporized and ejected material into orbit"
        payload = {"claims": [{
            "beat_index": 1, "proposition": exact_clause, "subject": "the impact",
            "predicate": "vaporized and ejected", "qualifiers": None,
            "temporal_scope": None, "geographic_scope": None,
            "claim_type": "scientific", "research_priority": "high",
            "source_text": exact_clause}],
            "non_factual_framing": [], "questions": [], "unclassified_items": []}
        validate_claim_payload(payload, plan)
        validate_pipeline_ready_payload(payload, plan)
    test("extracts an exact factual clause from an imperative research instruction without paraphrasing",
         instructional_clause_is_extractable_without_rewriting)
    def research_instruction_cannot_be_framing_only():
        plan = {"project_id": "generic-documentary", "beats": [
            {"beat_index": 1, "title": "Research the process",
             "narrative_role": "Scientific explanation",
             "narration_intent": "Explain how the impact vaporized material into orbit.",
             "visual_intent": "A dramatic scene."}
        ]}
        payload = {"claims": [], "non_factual_framing": [
            {"beat_index": 1, "text": "Explain how the impact vaporized material into orbit.",
             "reason": "cinematic"}], "questions": [], "unclassified_items": []}
        try:
            validate_pipeline_ready_payload(payload, plan)
        except ValueError as exc:
            require("Research-instruction beat" in str(exc),
                    "Unexpected research-instruction coverage error.")
            return
        raise AssertionError("A research instruction was silently accepted as framing only.")
    test("rejects research-instruction beats classified only as non-factual framing",
         research_instruction_cannot_be_framing_only)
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
    def actual_moon_instruction_regression():
        moon_plan = {"project_id": "fixture-moon-documentary", "beats": [
            {"beat_index": 3, "title": "Introduce the Giant Impact Theory",
             "narrative_role": "Scientific explanation",
             "narration_intent": "Introduce the Giant Impact Theory as the leading scientific explanation for the Moon's origin.",
             "visual_intent": "Excluded."},
            {"beat_index": 5, "title": "Impact ejecta",
             "narrative_role": "Mechanism",
             "narration_intent": "Explain how the impact vaporized and ejected vast amounts of material into orbit.",
             "visual_intent": "Excluded."},
            {"beat_index": 7, "title": "Scientific evidence",
             "narrative_role": "Evidence introduction",
             "narration_intent": "Introduce the concept of scientific evidence, specifically the similarities in isotopic composition between Earth and Moon.",
             "visual_intent": "Excluded."},
            {"beat_index": 8, "title": "Shared composition",
             "narrative_role": "Evidence explanation",
             "narration_intent": "Explain how the shared composition supports the idea that the Moon formed from Earth-related material.",
             "visual_intent": "Excluded."},
            {"beat_index": 9, "title": "Axial tilt",
             "narrative_role": "Consequences",
             "narration_intent": "Discuss the Moon's gravitational influence and its role in stabilizing Earth's axial tilt.",
             "visual_intent": "Excluded."}
        ]}
        claim_specs = [
            (5, "the impact vaporized and ejected vast amounts of material into orbit",
             "the impact", "vaporized and ejected"),
            (8, "the shared composition supports the idea that the Moon formed from Earth-related material",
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
                       {"beat_index": 3, "text": "Introduce the Giant Impact Theory as the leading scientific explanation for the Moon's origin.", "reason": "topic requires proposition-level clarification"},
                       {"beat_index": 7, "text": "Introduce the concept of scientific evidence, specifically the similarities in isotopic composition between Earth and Moon.", "reason": "topic requires proposition-level clarification"},
                       {"beat_index": 9, "text": "Discuss the Moon's gravitational influence and its role in stabilizing Earth's axial tilt.", "reason": "topic requires proposition-level clarification"}
                   ]}
        validate_claim_payload(payload, moon_plan)
        validate_pipeline_ready_payload(payload, moon_plan)
    test("actual Moon-plan instructions: extracts exact clauses and preserves topic-only instructions as unresolved",
         actual_moon_instruction_regression)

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
            report_path.write_text(json.dumps({"stage_id": "02_story_planning", "status": "passed"}), encoding="utf-8")
            manifest_path = run_dir / "stage_02_manifest.json"
            manifest = {"stage_id": "02_story_planning", "status": "passed", "run_id": run_dir.name,
                        "outputs": {"story_plan": str(plan_path), "story_plan_sha256": sha256_file(plan_path),
                                    "test_report": str(report_path), "test_report_sha256": sha256_file(report_path)}}
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            verify_stage2_bundle(plan_path)
            plan["project_id"] = "tampered"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            try:
                verify_stage2_bundle(plan_path)
            except ValueError as exc:
                require("SHA-256 mismatch" in str(exc), "Unexpected tamper rejection reason.")
            else:
                raise AssertionError("Tampered Stage 02 story plan was accepted.")
    test("Stage 02 producer manifest and plan SHA-256 are verified", stage2_bundle_hash_verification)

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
            "narration_intent": "Explain how the ejected material coalesces in orbit to form the Moon.",
            "visual_intent": "Excluded visual text."}] }
        model_payload = {"claims": [{"beat_index": 1,
            "source_span": "the ejected material coalesces in orbit to form the Moon",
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
        legacy = {"claims": [{"beat_index": 1, "source_span": "The Moon formed from debris after a giant impact.",
            "proposition": "The Moon formed from debris after a giant impact.",
            "source_text": "The Moon formed from debris after a giant impact.",
            "subject": "The Moon", "predicate": "formed", "claim_type": "scientific",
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
            {"beat_index": 1, "title": "Moon role", "narrative_role": "Introduction",
             "narration_intent": "Introduce the Moon as a fundamental part of our solar system.", "visual_intent": "Excluded."},
            {"beat_index": 2, "title": "Orbital settling", "narrative_role": "Closing image",
             "narration_intent": "Show the newly formed Moon settling into its orbital path.", "visual_intent": "Excluded."},
            {"beat_index": 3, "title": "Isotopic evidence", "narrative_role": "Evidence",
             "narration_intent": "Explain the chemical and isotopic similarities between Earth and Moon.", "visual_intent": "Excluded."}
        ]}
        bad_spans = [
            (1, "The Moon as a fundamental part of our solar system", "The Moon", "as a fundamental part"),
            (2, "the newly formed Moon settling into its orbital path", "the newly formed Moon", "settling"),
            (3, "the chemical and isotopic similarities between Earth and Moon", "the chemical and isotopic similarities", "between Earth and Moon")
        ]
        for beat_index, span, subject, predicate in bad_spans:
            item = {"beat_index": beat_index, "source_span": span, "subject": subject, "predicate": predicate,
                    "claim_type": "scientific", "research_priority": "high"}
            try:
                normalized = normalize_model_payload({"claims": [item], "non_factual_framing": [], "questions": [], "unclassified_items": []}, plan)
                validate_claim_payload(normalized, plan)
            except ValueError: continue
            raise AssertionError(f"Topic/fragment source span was accepted: {span}")
    test("rejects fragments observed in both failed live model responses",
         rejects_topic_and_participle_fragments_from_actual_attempts)

    def accepts_exact_complete_clauses_observed_in_attempts():
        plan = {"project_id": "actual-attempt-valid-regression", "beats": [
            {"beat_index": 5, "title": "Ejecta", "narrative_role": "Mechanism",
             "narration_intent": "Explain how the ejected material coalesces in orbit to form the Moon.", "visual_intent": "Excluded."},
            {"beat_index": 9, "title": "Implication", "narrative_role": "Synthesis",
             "narration_intent": "Reinforce that the Moon was not formed in isolation, but as a product of Earth's violent past.", "visual_intent": "Excluded."}
        ]}
        candidates = [
            {"beat_index": 5, "source_span": "the ejected material coalesces in orbit to form the Moon",
             "subject": "the ejected material", "predicate": "coalesces", "claim_type": "scientific", "research_priority": "high"},
            {"beat_index": 9, "source_span": "the Moon was not formed in isolation",
             "subject": "the Moon", "predicate": "was not formed", "claim_type": "scientific", "research_priority": "high"}
        ]
        normalized = normalize_model_payload({"claims": candidates, "non_factual_framing": [], "questions": [], "unclassified_items": []}, plan)
        validate_claim_payload(normalized, plan)
        require(len(normalized["claims"]) == 2, "Expected two exact complete candidate clauses.")
    test("accepts exact complete clauses seen in the failed attempts without paraphrase",
         accepts_exact_complete_clauses_observed_in_attempts)

    def rejects_predicate_before_subject_and_nonfinite_gerund():
        plan = {"project_id": "predicate-order", "beats": [{"beat_index": 1, "title": "A shot",
            "narrative_role": "Transition", "narration_intent": "Show the newly formed Moon settling into orbit.",
            "visual_intent": "Excluded."}]}
        item = {"beat_index": 1, "source_span": "the newly formed Moon settling into orbit",
                "subject": "the newly formed Moon", "predicate": "formed",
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
             "narration_intent": "Explain the mechanism by which the ejected material coalesces in orbit to form the Moon.", "visual_intent": "Excluded."},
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
        require([b["beat_index"] for b in targets] == [5, 10, 11], "Not all unresolved directive beats selected.")
        prompt = build_recovery_prompt(plan, targets)
        require("coalesces in orbit" in prompt and "scientific models can accurately explain" in prompt,
                "Recovery prompt omitted the exact unresolved beat text.")
    test("focused recovery pass targets unresolved directive beats and includes exact source wording",
         focused_recovery_selects_unresolved_directive_beats)

    def recovery_merge_preserves_unresolved_and_adds_only_exact_candidates():
        plan = {"project_id": "recovery", "beats": [
            {"beat_index": 5, "title": "Mechanism", "narrative_role": "Explanation",
             "narration_intent": "Explain the mechanism by which the ejected material coalesces in orbit to form the Moon.", "visual_intent": "Excluded."},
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
        recovered = {"claims": [{"beat_index": 5, "proposition": "the ejected material coalesces in orbit to form the Moon",
            "subject": "the ejected material", "predicate": "coalesces", "qualifiers": None,
            "temporal_scope": None, "geographic_scope": None, "claim_type": "scientific",
            "research_priority": "high", "source_text": "the ejected material coalesces in orbit to form the Moon"}],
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
             "narration_intent": "Explain the mechanism by which the ejected material coalesces in orbit to form the Moon.",
             "visual_intent": "Excluded."},
            {"beat_index": 10, "title": "The Power of Theory", "narrative_role": "Reflection",
             "narration_intent": "Reflect on how scientific models, even those based on massive violence, can accurately explain the observed reality.",
             "visual_intent": "Excluded."}
        ]}
        spans = [
            {"beat_index": 5, "source_span": "the ejected material coalesces in orbit to form the Moon",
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

    def rhetorical_testament_is_not_a_factual_claim():
        plan = {"project_id": "rhetoric", "beats": [{"beat_index": 11, "title": "Closing",
            "narrative_role": "Synthesis",
            "narration_intent": "The Moon's existence is a testament to the dramatic forces at play.",
            "visual_intent": "Excluded."}]}
        claim = {"beat_index": 11, "proposition": "The Moon's existence is a testament to the dramatic forces at play.",
            "subject": "The Moon's existence", "predicate": "is a testament",
            "qualifiers": None, "temporal_scope": None, "geographic_scope": None,
            "claim_type": "other_factual", "research_priority": "medium",
            "source_text": "The Moon's existence is a testament to the dramatic forces at play."}
        payload = {"claims": [claim], "non_factual_framing": [], "questions": [], "unclassified_items": []}
        demoted = demote_rhetorical_claims(payload)
        require(not demoted["claims"], "Rhetorical metaphor remained a factual candidate.")
        require(len(demoted["non_factual_framing"]) == 1, "Rhetorical text was not retained as framing.")
        try:
            validate_claim_payload(payload, plan)
        except ValueError as exc:
            require("rhetorical" in str(exc).lower(), "Unexpected rhetorical-claim rejection.")
            return
        raise AssertionError("Metaphorical testament wording passed factual validation.")
    test("demotes 'testament to' metaphorical wording from claims into framing",
         rhetorical_testament_is_not_a_factual_claim)

    return results


def main() -> int:
    started = time.monotonic()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid.uuid4().hex[:8]
    output_dir = STAGE3_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_path = output_dir / "stage_03_checkpoint.json"
    manifest = {"stage_id": STAGE_ID, "stage_version": STAGE_VERSION, "schema_version": STAGE_SCHEMA,
                "run_id": run_id, "started_at_utc": utc_now(), "status": "running",
                "execution_status": "running", "structural_validation_status": "pending",
                "evidence_sufficiency_status": "not_applicable", "human_approval_status": "not_requested",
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
                                  "created_at_utc": utc_now(), "offline_tests": tests,
                                  "passed": len(tests)-len(failed), "failed": len(failed),
                                  "status": "passed" if not failed else "failed"})
        require(not failed, f"Offline tests failed: {[x['name'] for x in failed]}")
        log(f"Offline tests passed: {len(tests)}/{len(tests)}.", started)
        checkpoint("discover_and_verify_stage_02")
        configured = os.environ.get("UDE_STAGE2_PLAN", "").strip()
        plan_path = Path(configured).expanduser() if configured else discover_stage2_plan()
        plan, stage2_manifest, stage2_manifest_path, _ = verify_stage2_bundle(plan_path)
        plan_hash = sha256_file(plan_path)
        checkpoint("stage_02_bundle_verified", "discover_and_verify_stage_02")
        # Stage 02 v0.1.5 records the selected local model in both runtime.model
        # and plan.provenance.model. Require agreement; do not guess a model.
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
        extraction_prompt = build_prompt(plan)
        raw, metrics = call_ollama(model, extraction_prompt, started)
        raw_path = output_dir / "stage_03_model_response_attempt_1.txt"
        atomic_text(raw_path, raw)
        response_paths.append(raw_path)
        attempt1 = {"attempt": 1, "response_path": str(raw_path), "response_sha256": sha256_text(raw),
                    "response_chars": len(raw), "metrics": metrics, "validation_status": "pending"}
        attempt_records.append(attempt1)
        # Deliberately no retry for timeout, transport, empty, or truncated responses.
        try:
            model_payload = parse_json(raw)
            payload = normalize_model_payload(model_payload, plan)
            payload = demote_rhetorical_claims(payload)
            validate_claim_payload(payload, plan)
            attempt1["validation_status"] = "passed"
        except (json.JSONDecodeError, ValueError) as exc:
            attempt1["validation_status"] = "failed"
            attempt1["validation_error"] = f"{type(exc).__name__}: {exc}"
            log(f"Non-empty model response failed validation; one constrained correction allowed: {exc}", started, "WARN")
            correction_prompt = (extraction_prompt + "\n\nCORRECTION REQUIRED. The previous JSON failed validation: " + str(exc) +
                "\nReturn the exact source-span JSON schema shown above. Do NOT include proposition or source_text fields. Return only source_span plus exact subject and predicate spans. A candidate must have a subject followed by a finite verb. If the source contains only a topic, noun phrase, directive, or participle fragment, move it to unclassified_items or questions. Do not paraphrase or complete it.")
            raw2, metrics2 = call_ollama(model, correction_prompt, started)
            raw2_path = output_dir / "stage_03_model_response_attempt_2.txt"
            atomic_text(raw2_path, raw2)
            response_paths.append(raw2_path)
            attempt2 = {"attempt": 2, "response_path": str(raw2_path), "response_sha256": sha256_text(raw2),
                        "response_chars": len(raw2), "metrics": metrics2, "validation_status": "pending"}
            attempt_records.append(attempt2)
            try:
                model_payload = parse_json(raw2)
                payload = normalize_model_payload(model_payload, plan)
                payload = demote_rhetorical_claims(payload)
                validate_claim_payload(payload, plan)
                attempt2["validation_status"] = "passed"
            except (json.JSONDecodeError, ValueError) as exc2:
                attempt2["validation_status"] = "failed"
                attempt2["validation_error"] = f"{type(exc2).__name__}: {exc2}"
                raise
            metrics = {"initial": metrics, "correction": metrics2, "attempt_count": 2,
                       "response_sha256": sha256_text(metrics["response_sha256"] + metrics2["response_sha256"])}
        else:
            metrics["attempt_count"] = 1
        # A focused second pass revisits unresolved directive beats. This is not a blind
        # retry: it receives only unresolved source text and has a distinct extraction contract.
        recovery_beats = select_recovery_beats(payload, plan)
        recovery_metrics = None
        if recovery_beats:
            checkpoint("focused_embedded_clause_recovery")
            log(f"Focused recovery: reviewing {len(recovery_beats)} unresolved directive beat(s).", started)
            recovery_prompt = build_recovery_prompt(plan, recovery_beats)
            recovery_raw, recovery_metrics = call_ollama(model, recovery_prompt, started)
            recovery_path = output_dir / "stage_03_model_response_recovery.txt"
            atomic_text(recovery_path, recovery_raw)
            response_paths.append(recovery_path)
            recovery_attempt = {"attempt": "focused_recovery", "response_path": str(recovery_path),
                                "response_sha256": sha256_text(recovery_raw),
                                "response_chars": len(recovery_raw), "metrics": recovery_metrics,
                                "validation_status": "pending"}
            attempt_records.append(recovery_attempt)
            try:
                recovery_model_payload = parse_json(recovery_raw)
                recovery_payload = normalize_model_payload(recovery_model_payload, plan)
                recovery_payload = demote_rhetorical_claims(recovery_payload)
                validate_claim_payload(recovery_payload, plan)
                payload = merge_recovery_payload(payload, recovery_payload, recovery_beats)
                payload = demote_rhetorical_claims(payload)
                validate_claim_payload(payload, plan)
                recovery_attempt["validation_status"] = "passed"
            except (json.JSONDecodeError, ValueError) as recovery_exc:
                recovery_attempt["validation_status"] = "failed"
                recovery_attempt["validation_error"] = f"{type(recovery_exc).__name__}: {recovery_exc}"
                raise
            metrics = {"initial_extraction": metrics, "focused_recovery": recovery_metrics,
                       "attempt_count": len(attempt_records),
                       "response_sha256": sha256_text(str(metrics.get("response_sha256", "")) + recovery_metrics["response_sha256"])}
        validate_pipeline_ready_payload(payload, plan)
        checkpoint("model_output_validated", "model_extraction")
        output = build_output(payload, plan, Path(plan_path).resolve(), stage2_manifest_path, model, runtime, metrics)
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
                                   "project_id": plan["project_id"]},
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
                                        "research_performed": False}})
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
