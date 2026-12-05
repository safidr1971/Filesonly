# UDE — STAGE 03: ATOMIC CLAIMS
# Version: 0.1.2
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
STAGE_VERSION = "0.1.2"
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
        beat_text = beat_source_text(beats[beat_index])
        require(source_text in beat_text,
                f"Claim {idx} source_text is not an exact substring of its beat's allowed text; unsupported addition rejected.")
        normalized_source = normalize_for_match(source_text)
        for field in ("subject", "predicate"):
            token = normalize_for_match(claim[field])
            require(token and token in normalized_source,
                    f"Claim {idx} {field} is not anchored in source_text.")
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


def build_prompt(plan: dict[str, Any]) -> str:
    compact_beats = []
    for beat in plan["beats"]:
        compact_beats.append({
            "beat_index": beat["beat_index"],
            "title": beat["title"],
            "narrative_role": beat["narrative_role"],
            "narration_intent": beat["narration_intent"],
            # Explicitly visible but prohibited as a factual source.
            "visual_intent_EXCLUDE_FROM_FACTUAL_EXTRACTION": beat["visual_intent"],
        })
    return f'''Extract candidate factual propositions from this verified story plan.

CRITICAL RULES
- This is extraction, NOT research or fact-checking. Do not use outside knowledge.
- Extract only factual assertions actually present in title, narrative_role, or narration_intent.
  Do not convert planning instructions (for example, "Explain how...") into facts unless
  the instruction contains an explicit factual clause that can be quoted exactly.
  Do not infer facts from visual intent.
- Split independently testable propositions into separate claims, using exact contiguous
  source spans for each proposition. If safe exact splitting is not possible, use unclassified_items.
- Each claim must express ONE falsifiable proposition, not a topic or vague theme.
- proposition MUST be identical to source_text in wording and word order (case and punctuation
  differences are ignored by validation). Do not paraphrase, summarize, reorder, or add words.
- source_text MUST be copied verbatim as the smallest complete contiguous factual proposition
  from that beat's title, narrative_role, or narration_intent. Never fabricate it.
- subject and predicate must each be exact phrases appearing in that same source_text.
- Do not turn questions into factual assertions. Put them in questions.
- Cinematic metaphors, suspense, emotional framing, and visual descriptions are not facts;
  put them in non_factual_framing.
- If a phrase might be factual but cannot be classified safely, put it in unclassified_items.
- Do not add dates, numbers, causes, names, locations, or mechanisms absent from the beat text.
- Do not approve, verify, or rate truth. All extracted claims remain unapproved candidates.
- Preserve beat_index exactly.

JSON ONLY, exact shape:
{{
 "claims": [{{"beat_index":1,"proposition":"one testable proposition",
   "subject":"exact subject phrase copied from source_text",
   "predicate":"exact predicate phrase copied from source_text",
   "qualifiers":null,"temporal_scope":null,"geographic_scope":null,
   "claim_type":"scientific|historical|geographical|quantitative|causal|other_factual",
   "research_priority":"high|medium|low","source_text":"exact same text as proposition"}}],
 "non_factual_framing":[{{"beat_index":1,"text":"exact or concise framing text","reason":"cinematic/metaphorical/emotional/visual"}}],
 "questions":[{{"beat_index":1,"text":"question text"}}],
 "unclassified_items":[{{"beat_index":1,"text":"ambiguous text","reason":"why uncertain"}}]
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
            payload = parse_json(raw)
            validate_claim_payload(payload, plan)
            attempt1["validation_status"] = "passed"
        except (json.JSONDecodeError, ValueError) as exc:
            attempt1["validation_status"] = "failed"
            attempt1["validation_error"] = f"{type(exc).__name__}: {exc}"
            log(f"Non-empty model response failed validation; one constrained correction allowed: {exc}", started, "WARN")
            correction_prompt = (extraction_prompt + "\n\nCORRECTION REQUIRED. The previous JSON failed validation: " + str(exc) +
                "\nReturn corrected JSON only. For every factual claim, copy the exact smallest complete source passage into BOTH proposition and source_text. They must have identical wording and word order. Do not paraphrase, rearrange words, infer, or add facts. Copy subject and predicate as exact phrases from that passage. If a safe exact passage cannot be identified, put the item in unclassified_items or questions, not claims.")
            raw2, metrics2 = call_ollama(model, correction_prompt, started)
            raw2_path = output_dir / "stage_03_model_response_attempt_2.txt"
            atomic_text(raw2_path, raw2)
            response_paths.append(raw2_path)
            attempt2 = {"attempt": 2, "response_path": str(raw2_path), "response_sha256": sha256_text(raw2),
                        "response_chars": len(raw2), "metrics": metrics2, "validation_status": "pending"}
            attempt_records.append(attempt2)
            try:
                payload = parse_json(raw2)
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
