
# ================================================================
# UDE — CELL 2A / PHASE 2A
# CELL VERSION: 2.5.9
# DYNAMIC KEYFRAME GENERATION + GEMINI VISUAL QC + DYNAMIC REPAIR
# ================================================================
# COMPLETE REPLACEMENT — NO CELL 2B
#
# DYNAMIC PRODUCTION STRUCTURE:
# - Chapter count is read from production.json.
# - Scene count is read from production.json.
# - Shot count is read from production.json.
# - Exactly 3 keyframes per actual shot: START / MIDDLE / END.
# - No fixed 4-chapter / 8-scene / 16-shot / 48-keyframe requirement.
#
# SDXL-Turbo generation + Gemini Vision inspection
# Selective per-keyframe repair + bounded retries
# Hash-verified resume + incremental checkpoints
# Preliminary and final contact sheets
# One flat production directory; dynamic sequential artifact numbering
#
# IMPORTANT RECOVERY RULES:
# - Gemini API failures NEVER count as visual rejection.
# - HTTP 429 stops further Gemini requests for this run.
# - QC_PENDING preserves all existing image files and hashes.
# - Failed sequence localization NEVER triggers blind regeneration.
# - Only explicitly rejected stages are repaired.
# - Existing valid images are preserved during failed replacement.
#
# NO generate_clip()
# NO LTX initialization
# NO video generation
# ================================================================

import os
import gc
import re
import json
import time
import math
import shutil
import hashlib
import base64
import inspect
import importlib.util
import warnings
import logging
import sys

from pathlib import Path
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import requests
import torch

from PIL import Image, ImageDraw, ImageFont
from tqdm.auto import tqdm


# ------------------------- CONFIGURATION -------------------------

PROJECT_ROOT = Path("/kaggle/working/UDE_DOCUMENTARIES")

IMAGE_MODEL = "stabilityai/sdxl-turbo"
WIDTH, HEIGHT = 512, 512
STEPS = 4
GUIDANCE = 0.0
DEVICE = "cuda:0"
DTYPE = torch.float16
BASE_SEED = 20361123

GENERATION_PROFILE = "sdxl_turbo_independent_stage_t2i_sequence_qc_v5"
PROMPT_SCHEMA_VERSION = "content_adaptive_independent_stage_v5"
SEQUENCE_QC_SCHEMA_VERSION = "explicit_stage_progression_q7"
PROMPT_OPTIONAL_MARKER = "\n[OPTIONAL_CONTEXT]\n"

# IMPORTANT:
# No fixed chapter, scene, shot, or keyframe counts here.
# These values are derived from production.json below.

STAGES = ("START", "MIDDLE", "END")
KEYFRAMES_PER_SHOT = len(STAGES)

MAX_GENERATION_ATTEMPTS = 3
MAX_REPAIR_ATTEMPTS = 3
MAX_REPAIR_ROUNDS = 2
MAX_GEMINI_ATTEMPTS = 4

GEMINI_TIMEOUT = 120
MIN_ACCEPTABLE_SCORE = 60

CHECKPOINT_PATH_NAME = "phase2a_checkpoint_seqv8.json"

CELL_VERSION = "2.5.9"
CELL_STARTED = time.time()


# ------------------------- WARNING POLICY -------------------------

# Diffusers 0.40.x has a confirmed false-positive in ModelMixin.to():
# it emits the AutoencoderKL float32 warning even when the protected
# module list is EMPTY (the message literally contains ": []"). This
# is not a precision warning for this VAE: there are no modules to keep
# in float32. Filter only that exact empty-list diagnostic at its source
# logger. Any non-empty list or any other Diffusers warning stays visible.
#
# Upstream source: diffusers.models.modeling_utils.ModelMixin.to()
# The logger name below is the module's __name__.

class _UDEEmptyVAEFloat32WarningFilter(logging.Filter):
    _EXACT_DIAGNOSTIC = (
        "There are modules in AutoencoderKL that should be kept in "
        "float32: []. Casting directly with `to()` can lead to "
        "inconsistent results; set `torch_dtype` in `from_pretrained()` "
        "instead to keep these modules in float32."
    )

    def filter(self, record):
        try:
            message = record.getMessage()
        except Exception:
            return True

        return not (
            record.name == "diffusers.models.modeling_utils"
            and record.levelno >= logging.WARNING
            and message == self._EXACT_DIAGNOSTIC
        )


_ude_vae_warning_filter = _UDEEmptyVAEFloat32WarningFilter()
logging.getLogger(
    "diffusers.models.modeling_utils"
).addFilter(_ude_vae_warning_filter)

# HF unauthenticated access is permitted because HF_TOKEN is optional.
# No other warning categories or messages are suppressed.


# ------------------------- UTILITIES -----------------------------

def utc_now():
    return datetime.now(timezone.utc).isoformat()


def elapsed_text(seconds):
    seconds = max(0, int(seconds))

    return (
        f"{seconds // 3600:02d}:"
        f"{(seconds // 60) % 60:02d}:"
        f"{seconds % 60:02d}"
    )


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def sha256_text(value):
    return hashlib.sha256(
        str(value).encode("utf-8")
    ).hexdigest()


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")

    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp, path)


def safe_filename(filename):
    filename = str(filename)

    if (
        not filename
        or Path(filename).name != filename
        or "/" in filename
        or "\\" in filename
        or filename in (".", "..")
    ):
        raise ValueError(
            f"Unsafe filename: {filename!r}"
        )

    return filename


def image_path_for_job(directory, item):
    filename = safe_filename(item["filename"])

    directory = Path(directory).resolve()
    path = (directory / filename).resolve()

    if path.parent != directory:
        raise RuntimeError(
            f"Image path escapes production directory: {path}"
        )

    return path


def image_is_valid(path):
    try:
        with Image.open(path) as im:
            im.verify()

        with Image.open(path) as im:
            return (
                im.format == "PNG"
                and im.size == (WIDTH, HEIGHT)
            )

    except Exception:
        return False


def atomic_image_save(image, path):
    """
    Atomic replacement with rollback.
    A failed replacement must not destroy an existing valid image.
    """

    path = Path(path)

    tmp = path.with_name(
        path.stem + ".tmp.png"
    )

    backup = path.with_name(
        path.stem + ".rollback.png"
    )

    image.convert("RGB").save(
        tmp,
        format="PNG",
    )

    if not image_is_valid(tmp):
        tmp.unlink(missing_ok=True)

        raise RuntimeError(
            f"Temporary keyframe failed validation: {tmp}"
        )

    new_hash = sha256_file(tmp)
    had_old = path.exists()

    try:
        if had_old:
            shutil.copy2(path, backup)

        os.replace(tmp, path)

        if (
            not image_is_valid(path)
            or sha256_file(path) != new_hash
        ):
            raise RuntimeError(
                f"Replacement verification failed: {path}"
            )

        backup.unlink(missing_ok=True)

        return new_hash

    except Exception:
        if backup.exists():
            os.replace(backup, path)

        tmp.unlink(missing_ok=True)

        raise


def validate_contact_sheet(path):
    """
    Validate the contact sheet without assuming a fixed number
    of rows or keyframes.

    The sheet uses six columns. Its height is allowed to vary
    according to the actual number of keyframes.
    """

    try:
        with Image.open(path) as im:
            im.verify()

        with Image.open(path) as im:
            return (
                im.format == "PNG"
                and im.width == WIDTH * 6
                and im.height > 44
            )

    except Exception:
        return False


def atomic_contact_sheet_save(image, path):
    path = Path(path)

    tmp = path.with_name(
        path.stem + ".tmp.png"
    )

    backup = path.with_name(
        path.stem + ".rollback.png"
    )

    image.save(tmp, format="PNG")

    if not validate_contact_sheet(tmp):
        tmp.unlink(missing_ok=True)

        raise RuntimeError(
            "Temporary contact sheet failed validation."
        )

    new_hash = sha256_file(tmp)

    try:
        if path.exists():
            shutil.copy2(path, backup)

        os.replace(tmp, path)

        if (
            not validate_contact_sheet(path)
            or sha256_file(path) != new_hash
        ):
            raise RuntimeError(
                "Final contact sheet failed validation."
            )

        backup.unlink(missing_ok=True)

        return new_hash

    except Exception:
        if backup.exists():
            os.replace(backup, path)

        tmp.unlink(missing_ok=True)

        raise


def normalize_text(value):
    if isinstance(value, list):
        return " ".join(
            str(x).strip()
            for x in value
            if str(x).strip()
        )

    return str(value or "").strip()


def finite_score(value):
    if isinstance(value, bool):
        raise ValueError(
            "Boolean is not a valid visual score."
        )

    score = float(value)

    if not math.isfinite(score) or not 0 <= score <= 100:
        raise ValueError(
            f"Invalid score: {value!r}"
        )

    return score


def normalize_decision(value):
    raw = str(value or "").strip().upper()

    aliases = {
        "PASS": "PASS",
        "ACCEPT": "PASS",
        "ACCEPTED": "PASS",
        "APPROVE": "PASS",
        "APPROVED": "PASS",
        "GOOD": "PASS",
        "OK": "PASS",
        "REGENERATE": "REGENERATE",
        "REJECT": "REGENERATE",
        "REJECTED": "REGENERATE",
        "FAIL": "REGENERATE",
        "FAILED": "REGENERATE",
        "RETRY": "REGENERATE",
        "REPAIR": "REGENERATE",
        "REDO": "REGENERATE",
    }

    tokens = re.findall(r"[A-Z]+", raw)

    for token in reversed(tokens):
        if token in aliases:
            return aliases[token]

    compact = re.sub(r"[^A-Z]", "", raw)

    if compact in aliases:
        return aliases[compact]

    raise ValueError(
        f"Unrecognized Gemini decision: {value!r}"
    )


def normalize_stage(value):
    raw = str(value or "").strip().upper()

    aliases = {
        "START": "START",
        "STARTING": "START",
        "INITIAL": "START",
        "BEGINNING": "START",
        "MIDDLE": "MIDDLE",
        "MID": "MIDDLE",
        "INTERMEDIATE": "MIDDLE",
        "END": "END",
        "ENDING": "END",
        "FINAL": "END",
        "LAST": "END",
    }

    tokens = re.findall(r"[A-Z]+", raw)

    for token in tokens:
        if token in aliases:
            return aliases[token]

    compact = re.sub(r"[^A-Z]", "", raw)

    if compact in aliases:
        return aliases[compact]

    raise ValueError(
        f"Invalid stage label: {value!r}"
    )


def safe_json_response(response_text):
    text = str(response_text or "").strip()

    text = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
        flags=re.I,
    )

    text = re.sub(
        r"\s*```$",
        "",
        text,
    )

    try:
        result = json.loads(text)

        if isinstance(result, dict):
            return result

    except Exception:
        pass

    decoder = json.JSONDecoder()

    for index, character in enumerate(text):
        if character != "{":
            continue

        try:
            result, _ = decoder.raw_decode(
                text[index:]
            )

            if isinstance(result, dict):
                return result

        except Exception:
            continue

    raise ValueError(
        "Gemini response did not contain a valid JSON object."
    )


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_matching_json(path, signature):
    if not Path(path).exists():
        return None

    try:
        data = load_json(path)

        if data.get("run_signature") == signature:
            return data

    except Exception:
        pass

    return None


# ------------------------- FIND ACTIVE PRODUCTION -----------------

if not PROJECT_ROOT.exists():
    raise FileNotFoundError(
        f"UDE production root not found: {PROJECT_ROOT}"
    )

production_candidates = list(
    PROJECT_ROOT.glob("*/production.json")
)

if not production_candidates:
    raise FileNotFoundError(
        "No production.json found. Run Cell 1 and UDE Live first."
    )


def _source_record_map(node, output, source_id_hint=None):
    if isinstance(node, list):
        for value in node:
            _source_record_map(value, output)
        return
    if not isinstance(node, dict):
        return
    source_id = (
        node.get("source_id") or node.get("id")
        or node.get("ref_id") or node.get("citation_id")
        or source_id_hint
    )
    has_metadata = any(node.get(key) for key in (
        "title", "name", "headline", "url", "source_url",
        "abstract", "summary", "snippet", "description",
    ))
    if source_id and has_metadata:
        output[str(source_id).strip()] = node
    for key, value in node.items():
        if isinstance(value, (dict, list)):
            hint = str(key) if re.fullmatch(r"[A-Za-z]*\d+", str(key)) else None
            _source_record_map(value, output, hint)


def validate_research_provenance(candidate_production, candidate_validation, candidate_dir):
    factual_shots = [
        shot for shot in candidate_production.get("shots", [])
        if isinstance(shot, dict) and shot.get("factual_claims")
    ]
    if not factual_shots:
        return []

    errors = []
    research_validation = (
        candidate_validation.get("research_validation")
        or candidate_production.get("research_validation")
    )
    if not isinstance(research_validation, dict) or research_validation.get("valid") is not True:
        errors.append("Phase 1 lacks research_validation.valid=True.")

    source_records = {}
    for key in ("sources", "research_sources", "source_registry", "references", "citations"):
        _source_record_map(candidate_production.get(key), source_records)
        _source_record_map(candidate_validation.get(key), source_records)
    if isinstance(research_validation, dict):
        _source_record_map(research_validation, source_records)

    for source_path in candidate_dir.glob("*.json"):
        if source_path.name == "production.json":
            continue
        name = source_path.stem.lower()
        if not any(x in name for x in ("research", "source", "dossier", "citation", "reference")):
            continue
        try:
            _source_record_map(load_json(source_path), source_records)
        except Exception as exc:
            errors.append(f"Could not parse research artifact {source_path.name}: {exc}")

    if not source_records:
        errors.append("No source registry with source IDs and metadata was found.")

    base_target_text = " ".join(
        str(candidate_production.get(k, "") or "")
        for k in ("documentary_title", "logline", "central_question", "thesis_or_core_message")
    )

    stopwords = {
        "the", "and", "for", "with", "from", "that", "this", "were", "was",
        "are", "has", "have", "had", "into", "over", "under", "about",
        "their", "there", "which", "while", "during", "been", "being",
        "can", "could", "would", "should", "roughly", "approximately",
        "show", "shows", "shown", "model", "claim", "claims", "fact", "facts",
    }
    for shot in factual_shots:
        shot_id = str(shot.get("shot_id", "<unknown>"))
        shot_target_text = base_target_text + " " + " ".join(
            str(x) for x in shot.get("factual_claims", []) if x
        )
        target_terms = {
            x for x in re.findall(r"[a-z0-9]{3,}", shot_target_text.lower())
            if x not in stopwords
        }
        ids = shot.get("source_ids", [])
        if isinstance(ids, str):
            ids = [ids]
        if not isinstance(ids, list) or not ids:
            errors.append(f"{shot_id}: factual_claims exist but source_ids is empty.")
            continue
        for source_id in ids:
            source_id = str(source_id).strip()
            source = source_records.get(source_id)
            if not source:
                errors.append(f"{shot_id}: source_id {source_id!r} is absent from the source registry.")
                continue
            source_text = " ".join(
                str(source.get(k, "") or "")
                for k in ("title", "name", "headline", "abstract", "summary",
                          "snippet", "description", "url", "source_url")
            )
            source_terms = {
                x for x in re.findall(r"[a-z0-9]{3,}", source_text.lower())
                if x not in stopwords
            }
            if not (target_terms & source_terms):
                errors.append(
                    f"{shot_id}: source {source_id!r} has no meaningful topic-term overlap "
                    "with the documentary title, question, thesis, or factual claims."
                )
    return list(dict.fromkeys(errors))



research_rejections = []
eligible = []

for candidate_path in production_candidates:

    candidate_dir = candidate_path.parent

    run_path = candidate_dir / "run_manifest.json"
    validation_path = candidate_dir / "phase1_validation.json"

    if not run_path.exists() or not validation_path.exists():
        continue

    try:
        candidate_run = load_json(run_path)
        candidate_validation = load_json(validation_path)
        candidate_production = load_json(candidate_path)

        research_errors = validate_research_provenance(
            candidate_production,
            candidate_validation,
            candidate_dir,
        )
        if research_errors:
            research_rejections.append({
                "production": candidate_path.name,
                "directory": str(candidate_dir),
                "errors": research_errors,
            })
            continue

        if (
            candidate_run.get("status") == "phase1_complete"
            and candidate_validation.get("valid") is True
            and candidate_validation.get("errors", []) in ([], None)
            and isinstance(candidate_production, dict)
        ):
            eligible.append({
                "production_path": candidate_path.resolve(),
                "run_manifest": candidate_run,
                "validation": candidate_validation,
                "production": candidate_production,
            })

    except Exception:
        continue


if not eligible:
    if research_rejections:
        print("\\nPHASE 1 RESEARCH PROVENANCE: BLOCKED")
        for rejection in research_rejections:
            print("Production:", rejection["production"])
            for issue in rejection["errors"]:
                print(" -", issue)

            blocked_payload = {
                "project": "UDE",
                "phase": "2A",
                "cell_version": CELL_VERSION,
                "created_at": utc_now(),
                "status": "BLOCKED",
                "approved": False,
                "video_generation_permitted": False,
                "blocking_stage": "phase1_research_provenance",
                "production_file": rejection["production"],
                "errors": rejection["errors"],
                "sdxl_initialized": False,
                "keyframes_generated": False,
            }
            blocked_dir = Path(rejection["directory"])
            atomic_json(
                blocked_dir / "phase2a_preflight.json",
                blocked_payload,
            )
            atomic_json(
                blocked_dir / "phase2a_approval.json",
                blocked_payload,
            )
            print(
                "Persisted BLOCKED preflight and approval artifacts:",
                blocked_dir / "phase2a_approval.json",
            )

        raise RuntimeError(
            "No production passed independent research-provenance validation. "
            "No SDXL model was loaded and no keyframes were generated."
        )
    raise RuntimeError(
        "No production has both a valid Phase 1 run manifest "
        "and a passing phase1_validation.json."
    )


pointer_candidates = [
    PROJECT_ROOT / "active_production.json",
    PROJECT_ROOT / "ACTIVE_PRODUCTION.json",
    PROJECT_ROOT / "current_production.json",
]

active_pointer = None

for pointer_path in pointer_candidates:

    if pointer_path.exists():

        try:
            pointer_data = load_json(pointer_path)

            pointer_value = (
                pointer_data.get("production_path")
                or pointer_data.get("production_dir")
                or pointer_data.get("production")
                or pointer_data.get("active_production")
            )

            if pointer_value:
                active_pointer = str(pointer_value)
                break

        except Exception:
            pass


if len(eligible) == 1:
    selected = eligible[0]

else:
    if not active_pointer:
        raise RuntimeError(
            f"Found {len(eligible)} valid Phase 1 productions. "
            "No active-production pointer identifies which one to use. "
            "Refusing to select by modification time."
        )

    pointer_path = Path(active_pointer)

    if not pointer_path.is_absolute():
        pointer_path = (
            PROJECT_ROOT / pointer_path
        ).resolve()

    if pointer_path.is_dir():
        pointer_path = pointer_path / "production.json"

    pointer_path = pointer_path.resolve()

    matches = [
        x for x in eligible
        if x["production_path"] == pointer_path
    ]

    if len(matches) != 1:
        raise RuntimeError(
            "Active-production pointer does not uniquely match "
            "an eligible Phase 1 production."
        )

    selected = matches[0]


PRODUCTION_PATH = selected["production_path"]
OUTPUT_DIR = PRODUCTION_PATH.parent

# ------------------------- SHARED UDE MEMORY ------------------------
# The memory manager is fetched from an immutable, tested Git commit.
# It uses only the Python standard library; no extra model or GPU is used.
MEMORY_MANAGER_VERSION_EXPECTED = "1.0.5"
MEMORY_MANAGER_COMMIT = "38f3a730734489833bacc89ce729bee3abfe6d6f"
MEMORY_MANAGER_URL = (
    "https://raw.githubusercontent.com/safidr1971/Filesonly/"
    + MEMORY_MANAGER_COMMIT
    + "/ude_memory_manager.py"
)
MEMORY_RUNTIME_DIR = Path("/kaggle/working/ude_runtime")
MEMORY_MODULE_PATH = MEMORY_RUNTIME_DIR / "ude_memory_manager.py"
MEMORY_RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

_memory_download_started = time.time()
_memory_response = requests.get(MEMORY_MANAGER_URL, timeout=60)
_memory_response.raise_for_status()
_memory_source_bytes = _memory_response.content
_memory_source_text = _memory_source_bytes.decode("utf-8")

if (
    f'MEMORY_MANAGER_VERSION = "{MEMORY_MANAGER_VERSION_EXPECTED}"'
    not in _memory_source_text
):
    raise RuntimeError(
        "Pinned UDE memory manager source does not match expected version "
        f"{MEMORY_MANAGER_VERSION_EXPECTED}."
    )

_memory_temp_path = MEMORY_MODULE_PATH.with_name(
    MEMORY_MODULE_PATH.name + ".tmp"
)
_memory_temp_path.write_bytes(_memory_source_bytes)
os.replace(_memory_temp_path, MEMORY_MODULE_PATH)
MEMORY_MANAGER_SOURCE_SHA256 = hashlib.sha256(
    _memory_source_bytes
).hexdigest()

_memory_spec = importlib.util.spec_from_file_location(
    "ude_memory_manager_v104",
    MEMORY_MODULE_PATH,
)
if _memory_spec is None or _memory_spec.loader is None:
    raise RuntimeError("Could not create the UDE memory manager import spec.")

_memory_module = importlib.util.module_from_spec(_memory_spec)
sys.modules[_memory_spec.name] = _memory_module
_memory_spec.loader.exec_module(_memory_module)

if (
    getattr(_memory_module, "MEMORY_MANAGER_VERSION", None)
    != MEMORY_MANAGER_VERSION_EXPECTED
):
    raise RuntimeError("Imported UDE memory manager version mismatch.")

UDEMemoryManager = _memory_module.UDEMemoryManager

# Directory name is the stable fallback identity for a production folder.
# Explicit IDs from production.json take priority when available.
MEMORY_PRODUCTION_ID = str(
    selected["production"].get("production_id")
    or selected["production"].get("documentary_id")
    or selected["production"].get("id")
    or OUTPUT_DIR.name
).strip()

if not MEMORY_PRODUCTION_ID:
    raise RuntimeError("Could not determine a stable UDE production ID.")

MEMORY = UDEMemoryManager(
    OUTPUT_DIR,
    production_id=MEMORY_PRODUCTION_ID,
)
MEMORY_INIT_REPORT = MEMORY.initialize()

if MEMORY_INIT_REPORT.get("status") != "PASS":
    raise RuntimeError(
        "UDE shared memory initialization did not pass: "
        + json.dumps(MEMORY_INIT_REPORT, ensure_ascii=False)
    )

MEMORY_CONTEXT_AT_START = MEMORY.get_context(
    phase="phase2a",
    max_failures=8,
    max_repairs=8,
    include_ai_suggestions=True,
)

print("\nUDE SHARED MEMORY")
print("Manager version:", MEMORY_MANAGER_VERSION_EXPECTED)
print("Manager source commit:", MEMORY_MANAGER_COMMIT)
print("Manager source SHA-256:", MEMORY_MANAGER_SOURCE_SHA256)
print("Production memory ID:", MEMORY_PRODUCTION_ID)
print("Event count:", MEMORY_INIT_REPORT.get("event_count"))
print("Prior Phase 2A failures:", len(MEMORY_CONTEXT_AT_START.get("failures", [])))
print("Prior Phase 2A repair attempts:", len(MEMORY_CONTEXT_AT_START.get("repair_attempts", [])))
print("Memory bootstrap elapsed:", round(time.time() - _memory_download_started, 2), "seconds")
print("Memory event log:", MEMORY.event_log_path)

run_manifest = selected["run_manifest"]
phase1_validation = selected["validation"]
production = selected["production"]

RUN_MANIFEST_PATH = OUTPUT_DIR / "run_manifest.json"
PHASE1_VALIDATION_PATH = OUTPUT_DIR / "phase1_validation.json"

CHECKPOINT_PATH = (
    OUTPUT_DIR / CHECKPOINT_PATH_NAME
)


print("=" * 76)
print("UDE — CELL 2A / PHASE 2A")
print("=" * 76)

print("Production:", PRODUCTION_PATH)
print("Output:", OUTPUT_DIR)
print("Eligible Phase 1 productions:", len(eligible))
print("Image model:", IMAGE_MODEL)

print(
    "GPU:",
    torch.cuda.get_device_name(0)
    if torch.cuda.is_available()
    else "NONE",
)

print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("Started:", utc_now())


if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA GPU is required for this Cell 2A configuration."
    )

if run_manifest.get("status") != "phase1_complete":
    raise RuntimeError(
        "Phase 1 run manifest is not phase1_complete."
    )

if phase1_validation.get("valid") is not True:
    raise RuntimeError(
        "Phase 1 validation did not report valid=True."
    )

if phase1_validation.get("errors", []) not in ([], None):
    raise RuntimeError(
        "Phase 1 validation contains errors: "
        + json.dumps(
            phase1_validation.get("errors")
        )[:1500]
    )


# ------------------------- DYNAMIC PRODUCTION VALIDATION -----------

chapters = production.get("chapters", [])
scenes = production.get("scenes", [])
shots = production.get("shots", [])

if not isinstance(chapters, list) or not chapters:
    raise RuntimeError(
        "Production must contain a non-empty chapters list."
    )

if not isinstance(scenes, list) or not scenes:
    raise RuntimeError(
        "Production must contain a non-empty scenes list."
    )

if not isinstance(shots, list) or not shots:
    raise RuntimeError(
        "Production must contain a non-empty shots list."
    )

if not all(isinstance(x, dict) for x in chapters):
    raise RuntimeError(
        "Every chapter record must be a JSON object."
    )

if not all(isinstance(x, dict) for x in scenes):
    raise RuntimeError(
        "Every scene record must be a JSON object."
    )

if not all(isinstance(x, dict) for x in shots):
    raise RuntimeError(
        "Every shot record must be a JSON object."
    )


def unique_ids(items, field, label):
    ids = [
        str(x.get(field, "")).strip()
        for x in items
        if isinstance(x, dict)
    ]

    if any(not x for x in ids):
        raise RuntimeError(
            f"One or more {label} have empty IDs."
        )

    if len(ids) != len(set(ids)):
        raise RuntimeError(
            f"Duplicate {label} IDs."
        )

    return set(ids)


chapter_ids = unique_ids(
    chapters,
    "chapter_id",
    "chapter",
)

scene_ids = unique_ids(
    scenes,
    "scene_id",
    "scene",
)

shot_id_set = unique_ids(
    shots,
    "shot_id",
    "shot",
)


# Validate scene -> chapter relationships.
scenes_by_chapter = {
    chapter_id: []
    for chapter_id in chapter_ids
}

scene_records = {}

for scene in scenes:

    scene_id = str(
        scene["scene_id"]
    ).strip()

    chapter_id = str(
        scene.get("chapter_id", "")
    ).strip()

    if chapter_id not in chapter_ids:
        raise RuntimeError(
            f"Scene {scene_id} references unknown chapter "
            f"{chapter_id!r}."
        )

    scenes_by_chapter[chapter_id].append(scene_id)
    scene_records[scene_id] = scene


# Validate shot -> scene -> chapter relationships.
shots_by_scene = {
    scene_id: []
    for scene_id in scene_ids
}

for shot in shots:

    shot_id = str(
        shot["shot_id"]
    ).strip()

    scene_id = str(
        shot.get("scene_id", "")
    ).strip()

    chapter_id = str(
        shot.get("chapter_id", "")
    ).strip()

    if scene_id not in scene_ids:
        raise RuntimeError(
            f"Shot {shot_id} references unknown scene "
            f"{scene_id!r}."
        )

    parent_scene = scene_records[scene_id]

    parent_chapter_id = str(
        parent_scene.get("chapter_id", "")
    ).strip()

    if chapter_id not in chapter_ids:
        raise RuntimeError(
            f"Shot {shot_id} references unknown chapter "
            f"{chapter_id!r}."
        )

    if chapter_id != parent_chapter_id:
        raise RuntimeError(
            f"Shot {shot_id} has chapter_id {chapter_id!r}, "
            f"but its parent scene {scene_id!r} belongs to "
            f"chapter {parent_chapter_id!r}."
        )

    shots_by_scene[scene_id].append(shot_id)


# Every declared scene must actually contain at least one shot.
empty_scenes = [
    scene_id
    for scene_id, scene_shots in shots_by_scene.items()
    if not scene_shots
]

if empty_scenes:
    raise RuntimeError(
        "The following scenes have no assigned shots: "
        + ", ".join(empty_scenes)
    )


# Every chapter must actually contain at least one scene.
empty_chapters = [
    chapter_id
    for chapter_id, chapter_scenes in scenes_by_chapter.items()
    if not chapter_scenes
]

if empty_chapters:
    raise RuntimeError(
        "The following chapters have no assigned scenes: "
        + ", ".join(empty_chapters)
    )


# Dynamic counts: these are derived from the actual production.
EXPECTED_CHAPTERS = len(chapters)
EXPECTED_SCENES = len(scenes)
EXPECTED_SHOTS = len(shots)
EXPECTED_KEYFRAMES = EXPECTED_SHOTS * KEYFRAMES_PER_SHOT


# Preserve the original ordering behavior, while validating it.
for shot in shots:
    try:
        shot["_ude_order"] = int(shot.get("order", 0))
    except Exception as e:
        raise RuntimeError(
            f"Shot {shot.get('shot_id')} has an invalid order value."
        ) from e


shots = sorted(
    shots,
    key=lambda x: x["_ude_order"],
)

shot_ids = [
    str(x["shot_id"]).strip()
    for x in shots
]

shot_orders = [
    x["_ude_order"]
    for x in shots
]

if len(set(shot_orders)) != len(shot_orders):
    raise RuntimeError(
        "Shot order values are duplicated."
    )


def normalize_rule_list(value):
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    return []


continuity_registry = production.get("continuity_registry", {})
if not isinstance(continuity_registry, dict):
    continuity_registry = {}
production_style_rules = (
    normalize_rule_list(production.get("visual_style_rules", []))
    + normalize_rule_list(continuity_registry.get("visual_style_rules", []))
)

shot_records = {}

for shot in shots:

    shot_id = str(
        shot["shot_id"]
    ).strip()

    start_description = normalize_text(
        shot.get("starting_keyframe_description")
    )

    middle_sources = shot.get(
        "intermediate_keyframe_descriptions",
        [],
    )

    end_description = normalize_text(
        shot.get("ending_keyframe_description")
    )

    if not isinstance(middle_sources, list):
        raise RuntimeError(
            f"{shot_id}: intermediate descriptions must be a list."
        )

    middle_sources = [
        str(x).strip()
        for x in middle_sources
        if str(x).strip()
    ]

    # UDE-P2A-KEYFRAME-001:
    # Combine every non-empty intermediate description.
    middle_description = " ".join(
        middle_sources
    )

    if (
        not start_description
        or not middle_description
        or not end_description
    ):
        raise RuntimeError(
            f"{shot_id}: missing START, MIDDLE or END description."
        )

    shot_records[shot_id] = {
        "shot_id": shot_id,
        "order": int(shot["_ude_order"]),
        "scene_id": shot.get("scene_id"),
        "chapter_id": shot.get("chapter_id"),
        "visual_description": normalize_text(shot.get("visual_description")),
        "subject_and_action": normalize_text(shot.get("subject_and_action")),
        "composition_and_lens": normalize_text(shot.get("composition_and_lens")),
        "camera_plan": normalize_text(shot.get("camera_plan")),
        "lighting_and_atmosphere": normalize_text(shot.get("lighting_and_atmosphere")),
        "animation_instructions": normalize_text(shot.get("animation_instructions")),
        "continuity_references": shot.get("continuity_references", []),
        "visual_style_rules": list(dict.fromkeys(
            production_style_rules + normalize_rule_list(shot.get("visual_style_rules", []))
        )),
        "descriptions": {
            "START": start_description,
            "MIDDLE": middle_description,
            "END": end_description,
        },
        "intermediate_source_descriptions": middle_sources,
    }

    print(
        f"{shot_id} | scene: {shot.get('scene_id')} | "
        f"intermediate source descriptions: {len(middle_sources)}"
    )


print("\nPHASE 1 STRUCTURE VALIDATION: PASS")
print("Dynamic chapters:", EXPECTED_CHAPTERS)
print("Dynamic scenes:", EXPECTED_SCENES)
print("Dynamic shots:", EXPECTED_SHOTS)
print("Keyframes per shot:", KEYFRAMES_PER_SHOT)
print("Dynamic keyframe total:", EXPECTED_KEYFRAMES)


# ------------------------- LOAD KAGGLE SECRETS ---------------------

try:
    from kaggle_secrets import UserSecretsClient

    secret_client = UserSecretsClient()

    GEMINI_API = secret_client.get_secret("GEMINI_API")
    GEMINI_MODEL = secret_client.get_secret("GEMINI_MODEL")

except Exception as e:
    raise RuntimeError(
        "Could not load GEMINI_API and GEMINI_MODEL from Kaggle Secrets. "
        "Secret values were not printed."
    ) from e


if not GEMINI_API or not GEMINI_MODEL:
    raise RuntimeError(
        "GEMINI_API or GEMINI_MODEL is empty."
    )


HF_TOKEN = None

try:
    HF_TOKEN = secret_client.get_secret("HF_TOKEN")
except Exception:
    HF_TOKEN = None


print("\nGemini model:", GEMINI_MODEL)
print("Gemini API key: loaded (hidden)")

print(
    "Hugging Face token:",
    "loaded (hidden)" if HF_TOKEN
    else "not configured; anonymous access",
)


# ------------------------- JOBS + RUN SIGNATURE --------------------

PROGRESSION_CUES = (
    "moving", "moves", "move", "approach", "approaches", "recede",
    "rotate", "rotating", "rotation", "drift", "drifting", "pan",
    "panning", "dolly", "tracking", "crane", "zoom", "pull back",
    "push in", "orbit", "expand", "expands", "spread", "spreads",
    "merge", "merges", "collide", "cool", "cooling", "solidify",
    "solidifies", "forming", "forms", "reveal", "reveals",
    "transition", "transforms", "transform", "change", "changes",
    "shift", "shifts", "eject", "ejects", "spray", "sprays",
    "flow", "flows", "stream", "streams", "grow", "grows",
    "shrink", "shrinks", "enter", "enters", "exit", "exits",
    "cross", "crosses", "strike", "strikes", "fade", "fades",
    "rise", "rises", "descend", "descends", "break apart",
    "spew", "spews", "spewing", "fuse", "fuses", "fusing",
    "melt", "melts", "melting", "crack", "cracks", "dissolve",
    "dissolves", "scatter", "scatters", "unfold", "unfolds",
    "open", "opens", "close", "closes", "increase", "increases",
    "decrease", "decreases", "bumping", "bump", "bumps",
    "merging", "tumbling", "tumbles", "orbits", "rotates",
    "turn", "turns", "turning", "spin", "spins", "spinning",
    "pulls back", "approaching", "receding", "fall", "falls",
    "falling", "float", "floats", "floating", "roll", "rolls",
    "rolling", "pulses", "pulsing", "flares", "flickers",
    "burns", "burning", "peels", "peeling", "crumbling",
)


def progression_expected_for_record(record):
    stage_descriptions = record.get("descriptions", {})
    if isinstance(stage_descriptions, dict):
        stage_text = " ".join(str(x or "") for x in stage_descriptions.values())
    elif isinstance(stage_descriptions, list):
        stage_text = " ".join(str(x or "") for x in stage_descriptions)
    else:
        stage_text = str(stage_descriptions or "")

    value = " ".join((
        " ".join(str(record.get(k, "") or "") for k in (
            "visual_description", "subject_and_action", "camera_plan",
            "animation_instructions",
        )),
        stage_text,
    )).lower()

    # Remove explicitly negated or static-only phrases before looking for
    # positive motion/action cues. Static cameras can still accompany
    # subject movement, so other positive cues remain detectable.
    for pattern in (
        r"\bno (?:visible )?(?:camera )?movement\b",
        r"\bno (?:visible )?motion\b",
        r"\bwithout (?:camera )?movement\b",
        r"\bwithout motion\b",
        r"\blocked[- ]off camera\b",
        r"\bstatic (?:camera|framing|shot)\b",
        r"\bremains? stationary\b",
        r"\bremains? still\b",
        r"\bno subject movement\b",
        r"\bdoes not move\b",
        r"\bdoesn't move\b",
        r"\bdo not move\b",
        r"\bnot moving\b",
        r"\bnot in motion\b",
        r"\bno movement at all\b",
    ):
        value = re.sub(pattern, " ", value)

    cue_pattern = r"\b(?:" + "|".join(
        re.escape(cue) for cue in PROGRESSION_CUES
    ) + r")\b"
    return re.search(cue_pattern, value) is not None


def literal_prompt_text(value):
    """
    Remove explanatory analogy/metaphor phrases from visual prompts without
    naming or special-casing any subject. Production records remain unchanged.
    """
    text_value = normalize_text(value)
    text_value = re.sub(
        r"\b(?:[\w'-]+\s+){1,8}(?:analogy|metaphor)\b",
        "",
        text_value,
        flags=re.I,
    )
    text_value = re.sub(r"\s+([,;])", r"\1", text_value)
    text_value = re.sub(r"([,;])\s*[,;]+", r"\1", text_value)
    text_value = re.sub(r"\s{2,}", " ", text_value)
    return text_value.strip(" ,;")


def semantic_composition_guidance(text):
    """
    Derive composition constraints from the actual production language.
    This function contains no shot IDs, named subjects, or document-specific
    recipes. It adds only constraints implied by the supplied description.
    """
    value = str(text or "").lower()
    guidance = []

    multi_subject_cues = (
        "two ", "both ", "between ", "collid", "impact", "approach",
        "merge", "interact", "binary", "pair", "multiple", "each other",
        "one object", "another object", "two bodies",
    )
    if any(term in value for term in multi_subject_cues):
        guidance.append(
            "Show every distinct subject required by the description "
            "simultaneously, separately recognizable, with their relative "
            "positions and interaction unmistakable."
        )

    fragmentation_cues = (
        "fragment", "shatter", "break apart", "debris", "ejecta",
        "scatter", "splinter", "disintegrat",
    )
    if any(term in value for term in fragmentation_cues):
        guidance.append(
            "Depict the source object and resulting individual fragments "
            "within one coherent full-frame scene; use naturally irregular "
            "fragment shapes and spatial distribution, never a tiled grid, "
            "repeated panels, collage, or contact-sheet layout."
        )

    debris_cues = (
        "debris field", "debris ring", "ring of debris", "orbital debris",
        "ejecta", "orbiting fragments", "rocky debris",
    )
    if any(term in value for term in debris_cues):
        guidance.append(
            "Show individually distinguishable rocks and irregular clumps "
            "distributed in three-dimensional space; avoid a flat target, "
            "concentric graphic, tunnel, portal, or perfect glowing bands."
        )

    cutaway_cues = (
        "cutaway", "cross-section", "cross section", "internal layer",
        "interior", "core", "mantle", "crust",
    )
    if any(term in value for term in cutaway_cues):
        guidance.append(
            "When internal structure is requested, make it an unmistakable "
            "three-dimensional cutaway of one body: clearly separated "
            "central and surrounding layers with their relative thicknesses "
            "visible in the same continuous object, not a flat map or "
            "unrelated circular graphic."
        )

    space_cues = (
        "space", "orbit", "orbital", "vacuum", "celestial",
        "astronomical", "interplanetary", "planetary",
    )
    if any(term in value for term in space_cues):
        guidance.append(
            "Use a deep-space background when the described viewpoint is "
            "outside an atmosphere; do not substitute a terrestrial sky."
        )

    return guidance


def build_prompt(description, record, stage):
    visual = literal_prompt_text(record.get("visual_description", ""))
    subject = literal_prompt_text(record.get("subject_and_action", ""))
    camera = literal_prompt_text(record.get("composition_and_lens", ""))
    camera_plan = literal_prompt_text(record.get("camera_plan", ""))
    animation = literal_prompt_text(record.get("animation_instructions", ""))
    lighting = literal_prompt_text(record.get("lighting_and_atmosphere", ""))
    continuity = record.get("continuity_references", [])
    continuity_text = literal_prompt_text(continuity)
    style_text = literal_prompt_text(record.get("visual_style_rules", []))
    description = literal_prompt_text(description)

    combined = " ".join((
        visual, normalize_text(description), subject,
        camera, camera_plan, animation, lighting, continuity_text,
    ))
    required = [
        normalize_text(description),
        "One full-frame continuous image with the described action visible; "
        "no split screen, collage, repeated panels, or tiled grid.",
    ]
    optional = semantic_composition_guidance(combined) + [
        "Maintain recognizable recurring-subject identity across this shot's stages, "
        "but follow this stage's own action, state, scale, and composition; do not copy "
        "another stage's framing merely to imitate continuity.",
        ("Shot visual context: " + visual) if visual else "",
        ("Subject and action: " + subject) if subject else "",
        ("Camera framing: " + camera) if camera else "",
        ("Camera movement intent: " + camera_plan) if camera_plan else "",
        ("Animation intent: " + animation) if animation else "",
        ("Continuity anchors: " + continuity_text) if continuity_text else "",
        ("Production visual style: " + style_text) if style_text else "",
        ("Lighting: " + lighting) if lighting else "",
    ]
    required_text = ". ".join(x.strip().rstrip(".") for x in required if x.strip())
    optional_text = ". ".join(x.strip().rstrip(".") for x in optional if x.strip())
    return required_text + PROMPT_OPTIONAL_MARKER + optional_text



all_jobs = []
serial = 0

for shot_id in shot_ids:
    record = shot_records[shot_id]
    for stage in STAGES:
        serial += 1
        description = record["descriptions"][stage]
        prompt = build_prompt(description, record, stage)
        all_jobs.append({
            "serial": serial,
            "shot_id": shot_id,
            "shot_index": record["order"],
            "scene_id": record["scene_id"],
            "chapter_id": record["chapter_id"],
            "stage": stage,
            "original_description": description,
            "shot_visual_description": record["visual_description"],
            "shot_subject_and_action": record["subject_and_action"],
            "shot_composition_and_lens": record["composition_and_lens"],
            "shot_camera_plan": record["camera_plan"],
            "shot_lighting_and_atmosphere": record["lighting_and_atmosphere"],
            "shot_animation_instructions": record["animation_instructions"],
            "visual_style_rules": record["visual_style_rules"],
            "progression_expected": progression_expected_for_record(record),
            "continuity_references": record["continuity_references"],
            "original_intermediate_descriptions": record["intermediate_source_descriptions"],
            "original_prompt": prompt,
            "prompt": prompt,
            "seed": BASE_SEED + serial,
            "filename": f"keyframe_seqv8_{serial:03d}.png",
            "status": "PENDING",
            "visual_repair_history": [],
            "generation_attempts": 0,
            "repair_attempts_total": 0,
            "conditioning_source_sha256": None,
        })


if len(all_jobs) != EXPECTED_KEYFRAMES:
    raise RuntimeError(
        f"Dynamic keyframe job-count mismatch: "
        f"expected {EXPECTED_KEYFRAMES}; got {len(all_jobs)}."
    )


# New independent-stage artifacts remain separate from all earlier sequential runs.
ARTIFACT_START = len(all_jobs) + 1

CONTACT_SHEET_PATH = OUTPUT_DIR / f"contact_sheet_seqv8_{ARTIFACT_START:03d}.png"
MANIFEST_PATH = OUTPUT_DIR / f"manifest_seqv8_{ARTIFACT_START + 1:03d}.json"
QC_REPORT_PATH = OUTPUT_DIR / f"qc_report_seqv8_{ARTIFACT_START + 2:03d}.json"
VISUAL_QC_PATH = OUTPUT_DIR / f"visual_qc_seqv8_{ARTIFACT_START + 3:03d}.json"
REPAIR_LOG_PATH = OUTPUT_DIR / f"repair_log_seqv8_{ARTIFACT_START + 4:03d}.json"


production_hash = sha256_file(
    PRODUCTION_PATH
)

run_signature_payload = {
    "production_sha256": production_hash,
    "image_model": IMAGE_MODEL,
    "gemini_model": GEMINI_MODEL,
    "generation_profile": GENERATION_PROFILE,
    "prompt_schema_version": PROMPT_SCHEMA_VERSION,
    "conditioning": {
        "method": "independent_text_to_image_per_stage",
        "predecessor_image_conditioning": False,
    },
    "sequence_qc_schema_version": SEQUENCE_QC_SCHEMA_VERSION,
    "width": WIDTH,
    "height": HEIGHT,
    "steps": STEPS,
    "guidance": GUIDANCE,
    "dtype": str(DTYPE),
    "base_seed": BASE_SEED,
    "minimum_score": MIN_ACCEPTABLE_SCORE,
    "dynamic_counts": {
        "chapters": EXPECTED_CHAPTERS,
        "scenes": EXPECTED_SCENES,
        "shots": EXPECTED_SHOTS,
        "keyframes": EXPECTED_KEYFRAMES,
    },
    "jobs": [
        {
            "serial": x["serial"],
            "shot_id": x["shot_id"],
            "scene_id": x["scene_id"],
            "chapter_id": x["chapter_id"],
            "stage": x["stage"],
            "progression_expected": x["progression_expected"],
            "prompt": x["original_prompt"],
        }
        for x in all_jobs
    ],
}

RUN_SIGNATURE = sha256_text(
    json.dumps(
        run_signature_payload,
        sort_keys=True,
        ensure_ascii=False,
    )
)


def _ude_memory_event_id(event_type, entity_id, payload, evidence=None):
    identity = {
        "production_id": MEMORY_PRODUCTION_ID,
        "phase": "phase2a",
        "run_signature": RUN_SIGNATURE,
        "event_type": event_type,
        "entity_id": entity_id,
        "payload": payload,
        "evidence": evidence or {},
    }
    digest = sha256_text(json.dumps(
        identity,
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    ))
    return f"phase2a:{RUN_SIGNATURE[:16]}:{event_type}:{digest[:24]}"


def _ude_memory_event_spec(
    event_type,
    payload,
    *,
    entity_id=None,
    evidence=None,
    actor="system",
):
    return {
        "event_type": event_type,
        "phase": "phase2a",
        "entity_id": entity_id,
        "payload": payload,
        "evidence": evidence or {},
        "actor": actor,
        "event_id": _ude_memory_event_id(
            event_type,
            entity_id,
            payload,
            evidence,
        ),
    }


def record_phase2a_memory_event(
    event_type,
    payload,
    *,
    entity_id=None,
    evidence=None,
    actor="system",
):
    return MEMORY.record_event(
        event_type,
        phase="phase2a",
        entity_id=entity_id,
        payload=payload,
        evidence=evidence or {},
        actor=actor,
        event_id=_ude_memory_event_id(
            event_type,
            entity_id,
            payload,
            evidence,
        ),
    )


record_phase2a_memory_event(
    "phase_state_recorded",
    {
        "status": "RUNNING",
        "cell_version": CELL_VERSION,
        "run_signature": RUN_SIGNATURE,
        "production_sha256": production_hash,
        "generation_profile": GENERATION_PROFILE,
        "memory_manager_version": MEMORY_MANAGER_VERSION_EXPECTED,
    },
)


print("\nPRODUCTION STRUCTURE: PASS")
print("Ordered shots:", len(shot_ids))
print("First:", shot_ids[0])
print("Last:", shot_ids[-1])
print("Dynamic keyframe jobs:", len(all_jobs))
print("Contact sheet:", CONTACT_SHEET_PATH.name)
print("Manifest:", MANIFEST_PATH.name)
print("Gemini model included in run signature: YES")
print("Generation profile:", GENERATION_PROFILE)
print("Keyframe conditioning: independent text-to-image for START / MIDDLE / END")
print("Sequence progression QC: explicit and required when motion is described")
print("Previous baseline images preserved: YES (versioned filenames)")


# ------------------------- GEMINI CLIENT ---------------------------

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)

gemini_session = requests.Session()

gemini_session.headers.update({
    "Content-Type": "application/json",
    "x-goog-api-key": GEMINI_API,
})

GEMINI_QUOTA_EXHAUSTED = False
GEMINI_STOP_REASON = None


class GeminiInspectionError(RuntimeError):
    pass


class GeminiQuotaError(GeminiInspectionError):
    pass


def retry_after_seconds(response):
    value = response.headers.get("Retry-After")

    if not value:
        return None

    try:
        return max(0, float(value))
    except Exception:
        pass

    try:
        parsed = parsedate_to_datetime(value)

        return max(
            0,
            (
                parsed
                - datetime.now(parsed.tzinfo)
            ).total_seconds(),
        )

    except Exception:
        return None


def inspect_gemini_result(result, progression_expected=False):

    if not isinstance(result, dict):
        raise ValueError(
            "Gemini JSON root must be an object."
        )

    reviews = result.get("stage_reviews")

    if isinstance(reviews, dict):

        normalized_reviews = []

        for stage_name, review in reviews.items():

            if not isinstance(review, dict):
                raise ValueError(
                    "Invalid stage review object."
                )

            normalized_reviews.append({
                **review,
                "stage": review.get(
                    "stage",
                    stage_name,
                ),
            })

        reviews = normalized_reviews

    if not isinstance(reviews, list):
        raise ValueError(
            "Gemini stage_reviews must be a list or object."
        )

    review_map = {}

    for review in reviews:

        if not isinstance(review, dict):
            raise ValueError(
                "Invalid stage review object."
            )

        stage = normalize_stage(
            review.get("stage")
        )

        if stage in review_map:
            raise ValueError(
                f"Duplicate stage review: {stage}"
            )

        decision = normalize_decision(
            review.get("decision")
        )

        score = finite_score(
            review.get("score", -1)
        )

        issues = review.get("issues", [])

        if isinstance(issues, str):
            issues = [issues]

        if not isinstance(issues, list):
            raise ValueError(
                f"Invalid issues list for {stage}."
            )

        repair_prompt = str(
            review.get("repair_prompt", "") or ""
        ).strip()

        review_map[stage] = {
            **review,
            "stage": stage,
            "decision": decision,
            "score": score,
            "issues": [
                str(x) for x in issues
            ],
            "repair_prompt": repair_prompt,
        }

    if set(review_map) != set(STAGES):
        raise ValueError(
            "Gemini did not review all three stages."
        )

    sequence_value = (
        result.get("sequence_decision")
        or result.get("overall_decision")
        or result.get("decision")
    )
    if not sequence_value:
        raise ValueError(
            "Gemini omitted explicit sequence_decision; missing decisions never default to PASS."
        )
    sequence_decision = normalize_decision(sequence_value)

    progression_check = str(result.get("progression_check", "")).strip().upper()
    if progression_check not in ("PASS", "FAIL", "NOT_REQUIRED"):
        raise ValueError("Gemini omitted or invalidated progression_check.")
    progression_notes = str(result.get("progression_notes", "") or "").strip()
    if progression_expected and progression_check != "PASS":
        sequence_decision = "REGENERATE"
    elif not progression_expected and progression_check == "FAIL":
        sequence_decision = "REGENERATE"

    sequence_issues = result.get(
        "sequence_issues",
        [],
    )

    if isinstance(sequence_issues, str):
        sequence_issues = [sequence_issues]

    if not isinstance(sequence_issues, list):
        raise ValueError(
            "sequence_issues must be a list."
        )

    affected_stages = result.get(
        "sequence_affected_stages",
        [],
    )

    if isinstance(affected_stages, str):
        affected_stages = [
            x.strip()
            for x in re.split(
                r"[,;]",
                affected_stages,
            )
            if x.strip()
        ]

    if not isinstance(affected_stages, list):
        raise ValueError(
            "sequence_affected_stages must be a list."
        )

    normalized_affected = []

    for value in affected_stages:

        stage = normalize_stage(value)

        if stage not in normalized_affected:
            normalized_affected.append(stage)

    if progression_expected and progression_check != "PASS":
        progression_issue = (
            "Required visual progression is not confirmed: "
            + (progression_notes or progression_check)
        )
        if progression_issue not in sequence_issues:
            sequence_issues.append(progression_issue)
    return {
        "stage_reviews": [review_map[stage] for stage in STAGES],
        "sequence_decision": sequence_decision,
        "sequence_issues": [str(x) for x in sequence_issues],
        "sequence_affected_stages": normalized_affected,
        "progression_check": progression_check,
        "progression_notes": progression_notes,
    }


def gemini_response_text(payload):

    candidates = payload.get("candidates", [])

    if not candidates:
        raise GeminiInspectionError(
            "Gemini returned no candidates."
        )

    candidate = candidates[0]

    finish_reason = str(
        candidate.get("finishReason", "")
    ).upper()

    bad_finish_reasons = {
        "MAX_TOKENS",
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "MALFORMED_FUNCTION_CALL",
    }

    if finish_reason in bad_finish_reasons:
        raise GeminiInspectionError(
            "Gemini response incomplete or blocked; "
            f"finishReason={finish_reason}"
        )

    parts = (
        candidate.get("content", {}).get("parts", [])
    )

    text_parts = [
        p.get("text", "")
        for p in parts
        if isinstance(p, dict) and p.get("text")
    ]

    text = "\n".join(text_parts).strip()

    if not text:
        raise GeminiInspectionError(
            "Gemini returned no text; "
            f"finishReason={finish_reason!r}"
        )

    return text


def gemini_vision_review(
    shot_id,
    frames,
    request_sequence_localization=False,
):

    global GEMINI_QUOTA_EXHAUSTED
    global GEMINI_STOP_REASON

    if GEMINI_QUOTA_EXHAUSTED:
        raise GeminiQuotaError(
            GEMINI_STOP_REASON
            or "Gemini quota was exhausted earlier in this run."
        )

    parts = [{
        "text": (
            "You are the visual QC director for this production. Inspect "
            "three supplied original PNG frames as a chronological START, "
            "MIDDLE, END sequence.\n\n"
            "Judge every image against its own intended keyframe description "
            "and complete shot specification. Check required subjects, "
            "subject identity, camera angle, framing, spatial positions, "
            "environment, scale, lighting, domain plausibility, and artifacts. "
            "Reject a frame depicting a different scene, subject, viewpoint, "
            "or state. Follow the supplied production style rules; do not "
            "impose visual conventions from an unrelated subject or genre.\n\n"
            "PROGRESSION RULE: when PROGRESSION EXPECTED is YES, compare all "
            "three stages against their own descriptions and animation plan. "
            "Required movement, camera change, reveal, interaction, or "
            "transformation must be visible in the original frame files. "
            "Tiny pixel/noise differences or cosmetic texture changes do NOT "
            "count. If the frames retain essentially the same composition "
            "and state despite a described progression, reject the sequence "
            "and identify the smallest affected stage set. When NO, do not "
            "invent movement; similar frames may pass if the shot is genuinely "
            "static.\n\n"
            "For every rejected stage, provide a corrected detailed prompt "
            "that preserves the intended subject and required action. Do not "
            "add unrelated subjects or objects.\n\n"
            "If the sequence is inconsistent, identify exactly which "
            "stages need regeneration in sequence_affected_stages.\n"
            + (
                "\nIMPORTANT: Re-examine the images and identify the "
                "smallest set of stages that must be regenerated. "
                "Do not return an empty list unless localization is "
                "genuinely impossible.\n"
                if request_sequence_localization
                else ""
            )
            + "\nReturn ONLY valid JSON with this structure:\n"
            "{"
            '"stage_reviews":['
            '{"stage":"START","decision":"PASS","score":90,'
            '"issues":[],"repair_prompt":""},'
            '{"stage":"MIDDLE","decision":"PASS","score":90,'
            '"issues":[],"repair_prompt":""},'
            '{"stage":"END","decision":"PASS","score":90,'
            '"issues":[],"repair_prompt":""}],'
            '"sequence_decision":"PASS",'
            '"sequence_issues":[],'
            '"sequence_affected_stages":[],'
            '"progression_check":"PASS",'
            '"progression_notes":""'
            "}\n"
            "Scores are 0-100. Be strict about description mismatch, "
            "unrelated content, severe defects, and missing required "
            "progression. If PROGRESSION EXPECTED is YES, set progression_check "
            "to PASS only when meaningful progression is visible; otherwise "
            "set FAIL and identify affected stages. If NO, use NOT_REQUIRED "
            "unless the descriptions still require visible change."
        )
    }]

    for stage in STAGES:

        item = frames[stage]

        path = image_path_for_job(
            OUTPUT_DIR,
            item,
        )

        if not image_is_valid(path):
            raise GeminiInspectionError(
                f"Cannot send invalid image to Gemini: {path}"
            )

        if sha256_file(path) != item.get("sha256"):
            raise GeminiInspectionError(
                "Image hash changed before Gemini inspection: "
                f"{item['filename']}"
            )

        parts.append({
            "text": (
                f"\nIMAGE LABEL: {stage}\n"
                f"SHOT ID: {shot_id}\n"
                f"SHOT VISUAL DESCRIPTION: "
                f"{item.get('shot_visual_description', '')}\n"
                f"SUBJECT AND ACTION: "
                f"{item.get('shot_subject_and_action', '')}\n"
                f"CAMERA AND COMPOSITION: "
                f"{item.get('shot_composition_and_lens', '')}\n"
                f"LIGHTING AND ATMOSPHERE: "
                f"{item.get('shot_lighting_and_atmosphere', '')}\n"
                f"ANIMATION INSTRUCTIONS: "
                f"{item.get('shot_animation_instructions', '')}\n"
                f"PROGRESSION EXPECTED: "
                f"{'YES' if item.get('progression_expected') else 'NO'}\n"
                f"PRODUCTION VISUAL STYLE RULES: "
                f"{normalize_text(item.get('visual_style_rules', []))}\n"
                f"INTENDED KEYFRAME DESCRIPTION: "
                f"{item['original_description']}\n"
                f"INTERMEDIATE SOURCE DESCRIPTIONS: "
                f"{json.dumps(item['original_intermediate_descriptions'], ensure_ascii=False)}\n"
                f"CURRENT PROMPT: {item['prompt']}"
            )
        })

        with open(path, "rb") as f:
            image_bytes = f.read()

        parts.append({
            "inline_data": {
                "mime_type": "image/png",
                "data": base64.b64encode(
                    image_bytes
                ).decode("ascii"),
            }
        })

    request_payload = {
        "contents": [{
            "role": "user",
            "parts": parts,
        }],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }

    last_error = None

    for attempt in range(
        1,
        MAX_GEMINI_ATTEMPTS + 1,
    ):

        try:
            response = gemini_session.post(
                GEMINI_URL,
                json=request_payload,
                timeout=GEMINI_TIMEOUT,
            )

            if response.status_code in (429, 403):

                response_text = response.text[:1000]
                quota_text = response_text.lower()

                is_quota = (
                    response.status_code == 429
                    or "quota" in quota_text
                    or "resource_exhausted" in quota_text
                    or "rate limit" in quota_text
                )

                if is_quota:

                    GEMINI_QUOTA_EXHAUSTED = True

                    wait_seconds = retry_after_seconds(
                        response
                    )

                    GEMINI_STOP_REASON = (
                        f"Gemini HTTP {response.status_code}; "
                        f"quota/rate limit reached. "
                        f"Retry-After={wait_seconds}"
                    )

                    raise GeminiQuotaError(
                        GEMINI_STOP_REASON
                    )

                raise GeminiInspectionError(
                    f"Gemini HTTP {response.status_code}: "
                    f"{response_text}"
                )

            if response.status_code >= 500:
                raise GeminiInspectionError(
                    f"Gemini server HTTP {response.status_code}: "
                    f"{response.text[:700]}"
                )

            if response.status_code >= 400:
                raise GeminiInspectionError(
                    f"Gemini HTTP {response.status_code}: "
                    f"{response.text[:700]}"
                )

            response_data = response.json()

            response_text = gemini_response_text(
                response_data
            )

            parsed = safe_json_response(
                response_text
            )

            return inspect_gemini_result(
                parsed,
                progression_expected=any(
                    bool(frames[stage].get("progression_expected"))
                    for stage in STAGES
                ),
            )

        except GeminiQuotaError:
            raise

        except Exception as e:

            last_error = e

            print(
                f"    Gemini attempt "
                f"{attempt}/{MAX_GEMINI_ATTEMPTS} failed: "
                f"{str(e)[:220]}"
            )

            if attempt < MAX_GEMINI_ATTEMPTS:
                time.sleep(
                    min(2 ** attempt, 20)
                )

    raise GeminiInspectionError(
        f"Gemini visual inspection failed for {shot_id}: "
        f"{last_error}"
    )


# ------------------------- SDXL PIPELINE ---------------------------

pipeline = None


def load_sdxl_pipeline():

    from diffusers import AutoPipelineForText2Image

    print("\n" + "=" * 72)
    print("LOADING SDXL TURBO")
    print("=" * 72)

    started = time.time()

    loader = AutoPipelineForText2Image.from_pretrained

    # Diffusers exposes **kwargs in several releases; that still accepts
    # dtype. Prefer the current argument and fall back only when the
    # exception explicitly identifies dtype as an unsupported keyword.
    try:
        signature = inspect.signature(loader)
        parameters = signature.parameters
        supports_dtype = (
            "dtype" in parameters
            or any(
                parameter.kind == inspect.Parameter.VAR_KEYWORD
                for parameter in parameters.values()
            )
        )
    except (TypeError, ValueError):
        # Current Diffusers releases use dtype. If an older release
        # rejects it, the narrowly-scoped fallback below handles that.
        supports_dtype = True

    kwargs = {
        "variant": "fp16",
        "use_safetensors": True,
    }
    kwargs["dtype" if supports_dtype else "torch_dtype"] = DTYPE

    if HF_TOKEN:
        kwargs["token"] = HF_TOKEN

    try:
        loaded = loader(
            IMAGE_MODEL,
            **kwargs,
        )
    except TypeError as exc:
        message = str(exc).lower()
        unsupported_dtype = (
            "dtype" in message
            and (
                "unexpected keyword" in message
                or "unexpected argument" in message
                or "not expected" in message
                or "got an unexpected" in message
            )
        )
        if not unsupported_dtype:
            raise

        kwargs.pop("dtype", None)
        kwargs["torch_dtype"] = DTYPE
        loaded = loader(
            IMAGE_MODEL,
            **kwargs,
        )

    loaded = loaded.to(DEVICE)

    loaded.set_progress_bar_config(
        disable=False
    )

    try:
        loaded.enable_attention_slicing()
    except Exception:
        pass

    if loaded.vae is None:
        raise RuntimeError(
            "SDXL pipeline loaded without a VAE."
        )

    print(
        "Model load elapsed:",
        round(time.time() - started, 2),
        "seconds",
    )

    print("Model loaded.")

    return loaded


def get_pipeline():

    global pipeline

    if pipeline is None:
        pipeline = load_sdxl_pipeline()

    return pipeline



# ------------------------- PROMPT TOKEN VALIDATION# ------------------------- PROMPT TOKEN VALIDATION -----------------

def tokenizer_limit(tokenizer):

    value = getattr(
        tokenizer,
        "model_max_length",
        77,
    )

    try:
        value = int(value)
    except Exception:
        value = 77

    if value <= 0 or value > 10000:
        value = 77

    return value


def prompt_token_lengths(pipe, prompt):

    lengths = {}

    for name in (
        "tokenizer",
        "tokenizer_2",
    ):

        tokenizer = getattr(
            pipe,
            name,
            None,
        )

        if tokenizer is None:
            raise RuntimeError(
                f"SDXL missing {name}."
            )

        try:
            encoded = tokenizer(
                prompt,
                truncation=False,
                add_special_tokens=True,
                verbose=False,
            )
        except TypeError:
            encoded = tokenizer(
                prompt,
                truncation=False,
                add_special_tokens=True,
            )

        lengths[name] = len(
            encoded["input_ids"]
        )

    return lengths


def shorten_prompt(pipe, prompt):
    """
    Token-budget prompts without tokenizer-side truncation.

    Text before PROMPT_OPTIONAL_MARKER is mandatory. Optional clauses are
    admitted in order only when they fit BOTH SDXL CLIP tokenizers. If the
    mandatory text cannot fit, fail explicitly instead of silently deleting
    the stage description or repair correction.
    """
    candidate = str(prompt).strip()
    if PROMPT_OPTIONAL_MARKER in candidate:
        required_text, optional_text = candidate.split(
            PROMPT_OPTIONAL_MARKER, 1
        )
    else:
        required_text, optional_text = candidate, ""

    tokenizers = [pipe.tokenizer, pipe.tokenizer_2]
    limits = [
        tokenizer_limit(tokenizer)
        for tokenizer in tokenizers
    ]

    def fits(value):
        lengths = prompt_token_lengths(pipe, value)
        return (
            all(
                lengths[name] <= limits[index]
                for index, name in enumerate(("tokenizer", "tokenizer_2"))
            ),
            lengths,
        )

    required_text = required_text.strip()
    valid, required_lengths = fits(required_text)
    if not valid:
        raise RuntimeError(
            "Mandatory prompt content exceeds an SDXL CLIP token limit; "
            "refusing silent truncation. "
            + json.dumps({
                "lengths": required_lengths,
                "limits": {
                    "tokenizer": limits[0],
                    "tokenizer_2": limits[1],
                },
            })
        )

    selected = required_text
    shortened = False
    optional_clauses = [
        clause.strip()
        for clause in re.split(r"(?<=[.!?])\s+", optional_text.strip())
        if clause.strip()
    ]

    for clause in optional_clauses:
        proposal = selected + (". " if selected else "") + clause
        ok, _ = fits(proposal)
        if ok:
            selected = proposal
        else:
            shortened = True

    final_valid, final_lengths = fits(selected)
    if not final_valid:
        raise RuntimeError(
            "Prompt budget validation failed after optional-clause selection."
        )

    return selected, final_lengths, shortened



# ------------------------- CHECKPOINT + RESUME ---------------------

shot_results = []
repair_events = []
generation_failures = []
qc_failures = []


def serializable_job(item):
    return {
        k: v
        for k, v in item.items()
        if not k.startswith("_")
    }


def current_image_hash(item):

    path = image_path_for_job(
        OUTPUT_DIR,
        item,
    )

    if not image_is_valid(path):
        return None

    return sha256_file(path)


def checkpoint_payload():

    trusted_images = []

    trusted_statuses = {
        "GENERATED_AND_VERIFIED",
        "REUSED_VERIFIED",
        "REPAIRED_PENDING_REINSPECTION",
        "VISUAL_QC_PASS",
        "VISUAL_QC_UNRESOLVED",
        "QC_PENDING",
        "REPAIR_FAILED",
    }

    for item in all_jobs:

        expected_hash = item.get("sha256")
        actual_hash = current_image_hash(item)

        if (
            expected_hash
            and actual_hash == expected_hash
            and item.get("status") in trusted_statuses
        ):

            trusted_images.append({
                "serial": item["serial"],
                "filename": item["filename"],
                "shot_id": item["shot_id"],
                "stage": item["stage"],
                "sha256": actual_hash,
                "status": item["status"],
            })

    return {
        "project": "UDE",
        "phase": "2A",
        "updated_at": utc_now(),
        "run_signature": RUN_SIGNATURE,
        "production_sha256": production_hash,
        "image_model": IMAGE_MODEL,
        "gemini_model": GEMINI_MODEL,
        "dynamic_counts": {
            "chapters": EXPECTED_CHAPTERS,
            "scenes": EXPECTED_SCENES,
            "shots": EXPECTED_SHOTS,
            "keyframes": EXPECTED_KEYFRAMES,
        },
        "trusted_images": trusted_images,
        "jobs": [
            serializable_job(x)
            for x in all_jobs
        ],
        "shot_results": shot_results,
        "repair_events": repair_events,
        "generation_failures": generation_failures,
        "qc_failures": qc_failures,
    }


def save_checkpoint(reason):

    data = checkpoint_payload()

    data["last_checkpoint_reason"] = reason

    atomic_json(
        CHECKPOINT_PATH,
        data,
    )


previous_manifest = load_matching_json(
    MANIFEST_PATH,
    RUN_SIGNATURE,
)

checkpoint = load_matching_json(
    CHECKPOINT_PATH,
    RUN_SIGNATURE,
)

previous_manifest_by_serial = {}

if previous_manifest:

    previous_manifest_by_serial = {
        int(x["serial"]): x
        for x in previous_manifest.get(
            "keyframes",
            [],
        )
        if isinstance(x, dict) and "serial" in x
    }


checkpoint_jobs_by_serial = {}
checkpoint_trusted_by_serial = {}

if checkpoint:

    checkpoint_jobs_by_serial = {
        int(x["serial"]): x
        for x in checkpoint.get(
            "jobs",
            [],
        )
        if isinstance(x, dict) and "serial" in x
    }

    checkpoint_trusted_by_serial = {
        int(x["serial"]): x
        for x in checkpoint.get(
            "trusted_images",
            [],
        )
        if isinstance(x, dict) and "serial" in x
    }


# Restore only images whose current bytes match a trusted recorded hash.
for item in all_jobs:

    item["_path"] = str(
        image_path_for_job(
            OUTPUT_DIR,
            item,
        )
    )

    saved_job = checkpoint_jobs_by_serial.get(
        item["serial"]
    )

    trusted = checkpoint_trusted_by_serial.get(
        item["serial"]
    )

    previous = previous_manifest_by_serial.get(
        item["serial"]
    )

    candidates = []

    if saved_job and trusted:
        candidates.append(
            (saved_job, trusted)
        )

    if previous:

        candidates.append((
            previous,
            {
                "sha256": previous.get("sha256"),
                "filename": previous.get("filename"),
                "shot_id": previous.get("shot_id"),
                "stage": previous.get("stage"),
            },
        ))

    restored = False

    for saved, trust_record in candidates:

        identity_matches = (
            saved.get("filename") == item["filename"]
            and trust_record.get("filename") == item["filename"]
            and saved.get("shot_id") == item["shot_id"]
            and trust_record.get("shot_id") == item["shot_id"]
            and saved.get("stage") == item["stage"]
            and trust_record.get("stage") == item["stage"]
        )

        if not identity_matches:
            continue

        expected_hash = trust_record.get("sha256")
        actual_hash = current_image_hash(item)

        if expected_hash and actual_hash == expected_hash:

            item["prompt"] = saved.get(
                "prompt",
                item["original_prompt"],
            )

            item["seed"] = saved.get(
                "seed",
                item["seed"],
            )

            item["sha256"] = expected_hash

            item["file_size_bytes"] = Path(
                item["_path"]
            ).stat().st_size

            item["visual_repair_history"] = saved.get(
                "visual_repair_history",
                [],
            )

            item["prompt_token_lengths"] = saved.get(
                "prompt_token_lengths"
            )

            item["conditioning_mode"] = saved.get("conditioning_mode")
            item["conditioning_source_sha256"] = saved.get(
                "conditioning_source_sha256"
            )
            item["conditioning_strength"] = saved.get("conditioning_strength")

            item["prompt_shortened"] = saved.get(
                "prompt_shortened",
                False,
            )

            item["generation_attempts"] = saved.get(
                "generation_attempts",
                0,
            )

            item["repair_attempts_total"] = saved.get(
                "repair_attempts_total",
                0,
            )

            item["status"] = "REUSED_VERIFIED"
            item["reused_from_previous_run"] = True

            restored = True
            break

    if not restored:

        item["status"] = "PENDING"
        item.pop("sha256", None)


if checkpoint:

    repair_events = checkpoint.get(
        "repair_events",
        [],
    )

    generation_failures = checkpoint.get(
        "generation_failures",
        [],
    )

    qc_failures = checkpoint.get(
        "qc_failures",
        [],
    )

    saved_shots = checkpoint.get(
        "shot_results",
        [],
    )

else:
    saved_shots = []


# Restore PASS only if all three current hashes match the saved
# successful inspection.
completed_shot_ids = set()

for saved_result in saved_shots:

    if (
        not isinstance(saved_result, dict)
        or saved_result.get("final_status") != "PASS"
    ):
        continue

    shot_id = saved_result.get("shot_id")

    if shot_id not in shot_ids:
        continue

    shot_jobs = [
        x for x in all_jobs
        if x["shot_id"] == shot_id
    ]

    saved_hashes = saved_result.get(
        "final_image_hashes",
        {},
    )

    if (
        len(shot_jobs) != KEYFRAMES_PER_SHOT
        or set(saved_hashes) != set(STAGES)
    ):
        continue

    hashes_match = all(
        current_image_hash(item)
        == saved_hashes.get(item["stage"])
        for item in shot_jobs
    )

    if hashes_match:

        restored_result = dict(saved_result)

        restored_result["resumed_from_checkpoint"] = True

        shot_results.append(restored_result)
        completed_shot_ids.add(shot_id)

        for item in shot_jobs:
            item["status"] = "VISUAL_QC_PASS"
            item["reused_from_previous_run"] = True


print("\nRESUME VALIDATION")
print("Matching previous manifest:", bool(previous_manifest))
print("Matching checkpoint:", bool(checkpoint))

print(
    "Verified reusable keyframes:",
    sum(
        x["status"] == "REUSED_VERIFIED"
        for x in all_jobs
    ),
)

print("Completed shots restored:", len(completed_shot_ids))

print(
    "Shots requiring visual QC:",
    EXPECTED_SHOTS - len(completed_shot_ids),
)


# ------------------------- IMAGE GENERATION ------------------------

def generate_one(
    item,
    prompt,
    seed,
    attempts,
    operation,
):
    last_error = None
    path = image_path_for_job(OUTPUT_DIR, item)
    for attempt in range(1, attempts + 1):
        started = time.time()
        try:
            base_pipe = get_pipeline()
            safe_prompt, lengths, shortened = shorten_prompt(base_pipe, prompt)
            actual_lengths = prompt_token_lengths(base_pipe, safe_prompt)
            limits = {
                "tokenizer": tokenizer_limit(base_pipe.tokenizer),
                "tokenizer_2": tokenizer_limit(base_pipe.tokenizer_2),
            }
            for name, length in actual_lengths.items():
                if length > limits[name]:
                    raise RuntimeError(
                        f"{name} prompt length {length} exceeds limit {limits[name]}."
                    )
            generator = torch.Generator(device=DEVICE).manual_seed(int(seed))
            with torch.inference_mode():
                result = base_pipe(
                    prompt=safe_prompt,
                    prompt_2=safe_prompt,
                    width=WIDTH,
                    height=HEIGHT,
                    num_inference_steps=STEPS,
                    guidance_scale=GUIDANCE,
                    generator=generator,
                )
            if not hasattr(result, "images") or not result.images or result.images[0] is None:
                raise RuntimeError("SDXL returned no image.")
            image = result.images[0].convert("RGB")
            image_hash = atomic_image_save(image, path)
            return {
                "success": True,
                "prompt": safe_prompt,
                "prompt_token_lengths": actual_lengths,
                "prompt_shortened": shortened,
                "seed": int(seed),
                "sha256": image_hash,
                "conditioning_mode": "independent_text_to_image",
                "conditioning_source_sha256": None,
                "conditioning_strength": None,
                "file_size_bytes": path.stat().st_size,
                "elapsed_seconds": round(time.time() - started, 3),
                "attempt": attempt,
            }
        except Exception as e:
            last_error = e
            print(
                f"    {operation} attempt {attempt}/{attempts} failed for "
                f"{item['filename']}: {str(e)[:220]}"
            )
            if isinstance(e, PromptBudgetError):
                break
            if attempt < attempts:
                time.sleep(min(2 ** attempt, 12))
    return {
        "success": False,
        "error": str(last_error),
        "attempts": attempts,
    }


# Each stage is generated independently; no predecessor image is supplied.

generation_started = time.time()

generation_jobs = [
    x for x in all_jobs
    if x["status"] != "REUSED_VERIFIED"
]

print("\nINITIAL KEYFRAME GENERATION")
print("Generation target:", len(generation_jobs))

print(
    "Previously verified:",
    len(all_jobs) - len(generation_jobs),
)

# Prepare the single SDXL text-to-image pipeline BEFORE creating the
# keyframe progress bar. This prevents model download/load time from appearing
# as a stationary or misleading 0/N generation bar.
if generation_jobs:
    print("\nSDXL MODEL PREPARATION — BEFORE KEYFRAME GENERATION", flush=True)
    get_pipeline()
    print(
        "SDXL READY — starting keyframe generation progress now.",
        flush=True,
    )

for item in tqdm(
    generation_jobs,
    desc="UDE independent-stage keyframe generation",
    unit="image",
    file=sys.stdout,
):

    result = generate_one(
        item=item,
        prompt=item["prompt"],
        seed=item["seed"],
        attempts=MAX_GENERATION_ATTEMPTS,
        operation="INITIAL",
    )

    if result["success"]:

        item.update({
            "prompt": result["prompt"],
            "prompt_token_lengths":
                result["prompt_token_lengths"],
            "prompt_shortened":
                result["prompt_shortened"],
            "conditioning_mode": result["conditioning_mode"],
            "conditioning_source_sha256":
                result["conditioning_source_sha256"],
            "conditioning_strength": result["conditioning_strength"],
            "seed": result["seed"],
            "sha256": result["sha256"],
            "file_size_bytes":
                result["file_size_bytes"],
            "generation_seconds":
                result["elapsed_seconds"],
            "generation_attempts":
                result["attempt"],
            "status": "GENERATED_AND_VERIFIED",
        })

    else:

        item["status"] = "GENERATION_FAILED"
        item["generation_error"] = result["error"]

        generation_failures.append({
            "serial": item["serial"],
            "shot_id": item["shot_id"],
            "stage": item["stage"],
            "attempts": result["attempts"],
            "error": result["error"],
            "timestamp": utc_now(),
        })

    save_checkpoint(
        f"initial_generation_{item['status'].lower()}_"
        f"{item['serial']:03d}"
    )


generation_elapsed = (
    time.time() - generation_started
)

print(
    "Initial generation elapsed:",
    round(generation_elapsed, 2),
    "seconds",
)


# ------------------------- RELEASE SDXL BEFORE GEMINI QC ------------

if pipeline is not None:
    del pipeline
    pipeline = None

gc.collect()
torch.cuda.empty_cache()


# ------------------------- CONTACT SHEET ---------------------------

def create_contact_sheet(preliminary=True):

    columns = 6

    rows = math.ceil(
        len(all_jobs) / columns
    )

    cell_w = WIDTH
    cell_h = HEIGHT + 48
    header_h = 44

    sheet = Image.new(
        "RGB",
        (
            columns * cell_w,
            header_h + rows * cell_h,
        ),
        (24, 24, 24),
    )

    draw = ImageDraw.Draw(sheet)
    source_frame_hashes = []

    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            16,
        )
    except Exception:
        font = ImageFont.load_default()

    status_label = (
        "PRELIMINARY — VISUAL QC PENDING"
        if preliminary
        else "FINAL — VISUAL QC COMPLETED"
    )

    draw.rectangle(
        (0, 0, columns * cell_w, header_h),
        fill=(45, 45, 45),
    )

    draw.text(
        (12, 10),
        status_label,
        fill=(255, 220, 80),
        font=font,
    )

    for index, item in enumerate(all_jobs):

        x = (index % columns) * cell_w

        y = (
            header_h
            + (index // columns) * cell_h
        )

        path = image_path_for_job(
            OUTPUT_DIR,
            item,
        )

        trusted = (
            image_is_valid(path)
            and item.get("sha256")
            and sha256_file(path) == item.get("sha256")
        )

        if trusted:

            with Image.open(path) as im:
                original_pixels = im.convert("RGB")
                source_frame_hashes.append({
                    "filename": item["filename"],
                    "sha256": item["sha256"],
                })
                sheet.paste(original_pixels, (x, y))
                pasted_pixels = sheet.crop((x, y, x + WIDTH, y + HEIGHT))
                if pasted_pixels.tobytes() != original_pixels.tobytes():
                    raise RuntimeError(
                        f"Contact-sheet cell changed source pixels: {item['filename']}"
                    )

        else:

            draw.rectangle(
                (
                    x,
                    y,
                    x + WIDTH,
                    y + HEIGHT,
                ),
                fill=(70, 25, 25),
            )

            draw.text(
                (x + 20, y + HEIGHT // 2),
                "MISSING / UNTRUSTED",
                fill=(255, 255, 255),
                font=font,
            )

        label = (
            f"{item['serial']:03d} | "
            f"{item['shot_id']} | {item['stage']}"
        )

        draw.text(
            (x + 8, y + HEIGHT + 7),
            label,
            fill=(255, 255, 255),
            font=font,
        )

    sheet_hash = atomic_contact_sheet_save(
        sheet,
        CONTACT_SHEET_PATH,
    )

    with Image.open(CONTACT_SHEET_PATH) as im:
        dimensions = list(im.size)

    return {
        "filename": CONTACT_SHEET_PATH.name,
        "sha256": sheet_hash,
        "size": dimensions,
        "verified": True,
        "label": status_label,
        "preliminary": preliminary,
        "keyframe_count": len(all_jobs),
        "source_frame_hashes": source_frame_hashes,
        "source_pixels_preserved": (
            len(source_frame_hashes) == len(all_jobs)
        ),
        "columns": columns,
        "rows": rows,
    }


try:

    contact_info = create_contact_sheet(
        preliminary=True
    )

    print(
        "\nPreliminary contact sheet created:",
        CONTACT_SHEET_PATH,
    )

except Exception as e:

    contact_info = {
        "filename": CONTACT_SHEET_PATH.name,
        "verified": False,
        "preliminary": True,
        "error": str(e),
    }

    print(
        "\nPreliminary contact sheet failed:",
        str(e),
    )


# ------------------------- TARGETED REPAIR --------------------------

def classify_visual_defect(item, review):
    """
    Broad, content-agnostic defect classification used only to select
    repair intensity. It never selects a subject, shot, or fixed prompt.
    """
    issues = review.get("issues", [])
    if isinstance(issues, str):
        issues = [issues]
    text_value = " ".join(
        str(x) for x in (
            issues,
            review.get("repair_prompt", ""),
            item.get("original_description", ""),
        )
    ).lower()

    composition_terms = (
        "composition", "framing", "layout", "position", "spatial",
        "missing", "absent", "not visible", "wrong number", "incorrect number",
        "grid", "collage", "split screen", "flat map", "wrong viewpoint",
        "camera angle", "scale", "relationship",
    )
    identity_terms = (
        "wrong subject", "incorrect subject", "wrong object",
        "incorrect object", "identity mismatch", "not the described",
        "different subject",
    )
    continuity_terms = (
        "continuity", "inconsistent", "sequence", "drift",
        "does not match preceding", "doesn't match preceding",
    )

    if any(term in text_value for term in composition_terms):
        return "composition"
    if any(term in text_value for term in identity_terms):
        return "subject_identity"
    if any(term in text_value for term in continuity_terms):
        return "continuity"
    return "appearance"



PROMPT_COMPRESSION_STOPWORDS = frozenset("""
a an the and or but if then than of to in on at by for with from as is are
was were be been being this that these those it its they them their there
which who whom whose while during where when into onto upon about across
around through very highly clearly visibly
""".split())


class PromptBudgetError(RuntimeError):
    pass


def compact_repair_component(value):
    """
    Content-agnostic compression: remove grammatical filler while retaining
    subject/action terms, scientific terms, negation, numbers, and names.
    No subject names, shot IDs, or topic-specific rules are used.
    """
    value = literal_prompt_text(value)
    value = re.sub(
        r"^(?:required visual correction|visual correction|repair prompt)\s*:\s*",
        "",
        value,
        flags=re.I,
    )
    tokens = re.findall(r"[A-Za-z0-9]+(?:['’_-][A-Za-z0-9]+)*|[^\w\s]", value)
    kept = []
    for token in tokens:
        if token.isalnum() or re.match(r"^[A-Za-z0-9][A-Za-z0-9'’_-]*$", token):
            if token.lower() in PROMPT_COMPRESSION_STOPWORDS:
                continue
        kept.append(token)

    text_value = " ".join(kept)
    text_value = re.sub(r"\s+([,.;:!?])", r"\1", text_value)
    text_value = re.sub(r"([,;])\s*[,;]+", r"\1", text_value)
    text_value = re.sub(r"\s{2,}", " ", text_value)
    return text_value.strip(" ,;.")


def repair_prompt_lengths(pipe, text_value):
    return prompt_token_lengths(pipe, text_value)


def make_repair_prompt(item, review, pipe):
    issues = review.get("issues", [])
    if isinstance(issues, str):
        issues = [issues]

    issue_text = "; ".join(
        str(x).strip()
        for x in issues
        if str(x).strip()
    )
    suggested = normalize_text(review.get("repair_prompt", ""))
    description = compact_repair_component(
        item.get("original_description", "")
    )
    correction = compact_repair_component(suggested or issue_text)

    # Preserve both the intended stage and Gemini's primary correction.
    # Compress by measured CLIP-token usage, not by character count.
    description_words = description.split()
    correction_words = correction.split()

    def assemble():
        pieces = []
        if description_words:
            pieces.append(" ".join(description_words))
        if correction_words:
            pieces.append("Correction: " + " ".join(correction_words))
        return ". ".join(pieces).strip(" .") 

    candidate = assemble()
    candidate_lengths = repair_prompt_lengths(pipe, candidate)
    limits = {
        "tokenizer": tokenizer_limit(pipe.tokenizer),
        "tokenizer_2": tokenizer_limit(pipe.tokenizer_2),
    }

    # Keep a small safety margin for tokenizer/version differences.
    target_limit = min(limits.values()) - 2
    while any(
        candidate_lengths[name] > target_limit
        for name in ("tokenizer", "tokenizer_2")
    ):
        choices = []
        if len(description_words) > 8:
            choices.append(("description", description_words))
        if len(correction_words) > 8:
            choices.append(("correction", correction_words))
        if not choices:
            raise PromptBudgetError(
                "Repair intent and correction cannot fit SDXL's measured "
                "CLIP budget after content-agnostic compression. "
                + json.dumps({
                    "lengths": candidate_lengths,
                    "limits": limits,
                    "description_terms": len(description_words),
                    "correction_terms": len(correction_words),
                })
            )

        # Remove trailing low-priority detail from the longer component;
        # the opening subject/action and correction core remain intact.
        if len(choices) == 2:
            chosen = max(choices, key=lambda pair: len(pair[1]))[1]
        else:
            chosen = choices[0][1]
        chosen.pop()
        candidate = assemble()
        candidate_lengths = repair_prompt_lengths(pipe, candidate)

    context = []
    if suggested and issue_text and issue_text != suggested:
        context.append("Additional observed issues: " + issue_text)

    context.extend(
        semantic_composition_guidance(" ".join((
            literal_prompt_text(item.get("original_description", "")),
            literal_prompt_text(issue_text),
            literal_prompt_text(suggested),
            literal_prompt_text(item.get("shot_visual_description", "")),
        )))
    )
    context.extend([
        ("Shot context: " + literal_prompt_text(item.get("shot_visual_description", "")))
        if item.get("shot_visual_description") else "",
        ("Subject and action: " + literal_prompt_text(item.get("shot_subject_and_action", "")))
        if item.get("shot_subject_and_action") else "",
        ("Camera framing: " + literal_prompt_text(item.get("shot_composition_and_lens", "")))
        if item.get("shot_composition_and_lens") else "",
        ("Viewpoint intent: " + literal_prompt_text(item.get("shot_camera_plan", "")))
        if item.get("shot_camera_plan") else "",
        ("Animation intent: " + literal_prompt_text(item.get("shot_animation_instructions", "")))
        if item.get("shot_animation_instructions") else "",
        ("Continuity anchors: " + literal_prompt_text(item.get("continuity_references", [])))
        if item.get("continuity_references") else "",
        ("Production visual style: " + literal_prompt_text(item.get("visual_style_rules", [])))
        if item.get("visual_style_rules") else "",
        ("Lighting: " + literal_prompt_text(item.get("shot_lighting_and_atmosphere", "")))
        if item.get("shot_lighting_and_atmosphere") else "",
    ])

    # Add compact history from earlier Phase 2A runs. Prior AI observations
    # remain explicitly unverified; current visual evidence always takes priority.
    prior_memory = MEMORY.get_context(
        phase="phase2a",
        entity_id=item["shot_id"],
        max_failures=5,
        max_repairs=5,
        include_ai_suggestions=True,
    )
    memory_notes = []

    for failure in prior_memory.get("failures", [])[-5:]:
        if failure.get("entity_id") != item["shot_id"]:
            continue
        details = failure.get("payload", {})
        summary = " | ".join(
            str(details.get(key, "")).strip()
            for key in (
                "key", "title", "cause", "wrong_assumption",
                "correction", "prevention_check", "reason",
            )
            if details.get(key)
        )
        if summary:
            memory_notes.append("Prior recorded failure: " + summary[:700])

    for repair in prior_memory.get("repair_attempts", [])[-5:]:
        if repair.get("entity_id") != item["shot_id"]:
            continue
        details = repair.get("payload", {})
        summary = " | ".join(
            str(details.get(key, "")).strip()
            for key in (
                "stage", "defect_class", "status", "issues", "error",
            )
            if details.get(key)
        )
        if summary:
            memory_notes.append("Prior repair outcome: " + summary[:500])

    for suggestion in prior_memory.get("ai_suggestions", [])[-3:]:
        if suggestion.get("entity_id") != item["shot_id"]:
            continue
        details = suggestion.get("payload", {})
        memory_notes.append(
            "Prior UNVERIFIED AI observation (not an established fact): "
            + json.dumps(details, ensure_ascii=False, default=str)[:500]
        )

    if memory_notes:
        context.append(
            "Relevant production memory from earlier runs. "
            "Use only as historical context; follow the current shot "
            "specification and current visual evidence if they differ: "
            + " ".join(memory_notes[-8:])
        )

    item["_repair_prompt_compaction"] = {
        "method": "tokenizer_measured_grammatical_filler_removal_and_priority_pruning",
        "original_description_words": len(normalize_text(item.get("original_description", "")).split()),
        "original_correction_words": len(normalize_text(suggested or issue_text).split()),
        "retained_description_words": len(description_words),
        "retained_correction_words": len(correction_words),
        "final_token_lengths": candidate_lengths,
        "token_limits": limits,
    }

    optional_text = ". ".join(
        x.strip().rstrip(".") for x in context if x.strip()
    )
    return candidate + PROMPT_OPTIONAL_MARKER + optional_text


def regenerate_one(
    item,
    review,
    repair_round,
):
    old_hash = item.get("sha256")
    old_prompt = item.get("prompt")

    if pipeline is None:
        print(
            "\nSDXL MODEL RELOAD — preparing selective visual repair",
            flush=True,
        )
    repair_pipe = get_pipeline()
    print("SDXL ready for repair prompt validation.", flush=True)

    try:
        repair_prompt = make_repair_prompt(item, review, repair_pipe)
    except PromptBudgetError as exc:
        event = {
            "serial": item["serial"],
            "shot_id": item["shot_id"],
            "stage": item["stage"],
            "repair_round": repair_round,
            "timestamp": utc_now(),
            "old_sha256": old_hash,
            "old_prompt": old_prompt,
            "issues": review.get("issues", []),
            "status": "REPAIR_BLOCKED_PROMPT_BUDGET",
            "attempts": 0,
            "error": str(exc),
            "prompt_compaction": item.get("_repair_prompt_compaction"),
        }
        repair_events.append(event)
        item["status"] = "REPAIR_FAILED"
        item["repair_error"] = str(exc)
        save_checkpoint(
            f"repair_prompt_budget_blocked_{item['serial']:03d}_round_{repair_round}"
        )
        print(
            f"    REPAIR NOT STARTED — prompt cannot fit measured CLIP budget: "
            f"{item['filename']}"
        )
        return False

    defect_class = classify_visual_defect(item, review)

    seed = (
        BASE_SEED
        + 100000
        + int(item["serial"]) * 100
        + int(repair_round)
    )

    result = generate_one(
        item=item,
        prompt=repair_prompt,
        seed=seed,
        attempts=MAX_REPAIR_ATTEMPTS,
        operation="REPAIR",
    )

    attempts_used = (
        result.get("attempts")
        if not result["success"]
        else result.get("attempt", 0)
    )
    item["repair_attempts_total"] = (
        item.get("repair_attempts_total", 0) + attempts_used
    )

    if not result["success"]:
        event = {
            "serial": item["serial"],
            "shot_id": item["shot_id"],
            "stage": item["stage"],
            "repair_round": repair_round,
            "timestamp": utc_now(),
            "old_sha256": old_hash,
            "old_prompt": old_prompt,
            "issues": review.get("issues", []),
            "defect_class": defect_class,
            "generation_mode": "independent_text_to_image",
            "attempts": result["attempts"],
            "status": "REPAIR_FAILED",
            "error": result["error"],
            "prompt_compaction": item.get("_repair_prompt_compaction"),
        }
        repair_events.append(event)
        item["status"] = "REPAIR_FAILED"
        item["repair_error"] = result["error"]
        save_checkpoint(
            f"repair_failed_{item['serial']:03d}_round_{repair_round}"
        )
        return False

    repair_record = {
        "serial": item["serial"],
        "shot_id": item["shot_id"],
        "stage": item["stage"],
        "repair_round": repair_round,
        "timestamp": utc_now(),
        "old_sha256": old_hash,
        "new_sha256": result["sha256"],
        "old_prompt": old_prompt,
        "new_prompt": result["prompt"],
        "seed": seed,
        "score_before_repair": review.get("score"),
        "issues": review.get("issues", []),
        "defect_class": defect_class,
        "generation_mode": result["conditioning_mode"],
        "elapsed_seconds": result["elapsed_seconds"],
        "attempts": result["attempt"],
        "status": "GENERATED_AND_HASH_VERIFIED_PENDING_REINSPECTION",
        "prompt_compaction": item.get("_repair_prompt_compaction"),
    }

    item.setdefault("visual_repair_history", []).append(repair_record)
    item.update({
        "prompt": result["prompt"],
        "seed": seed,
        "sha256": result["sha256"],
        "file_size_bytes": result["file_size_bytes"],
        "prompt_token_lengths": result["prompt_token_lengths"],
        "prompt_shortened": result["prompt_shortened"],
        "conditioning_mode": result["conditioning_mode"],
        "conditioning_source_sha256": result["conditioning_source_sha256"],
        "conditioning_strength": result["conditioning_strength"],
        "status": "REPAIRED_PENDING_REINSPECTION",
    })
    repair_events.append(repair_record)

    print(
        f"    REPAIRED {item['serial']:03d} | "
        f"{item['shot_id']} | {item['stage']} | "
        f"class={defect_class} | "
        f"mode=independent_text_to_image | "
        f"{result['elapsed_seconds']:.1f}s"
    )

    save_checkpoint(
        f"repair_verified_{item['serial']:03d}_round_{repair_round}"
    )
    return True



# ------------------------- GEMINI QC + DYNAMIC REPAIR ---------------

visual_started = time.time()
total_inspections = 0

frames_by_shot = {}

for item in all_jobs:

    frames_by_shot.setdefault(
        item["shot_id"],
        {},
    )[item["stage"]] = item


def mark_shot_qc_pending(
    shot_result,
    shot_id,
    reason,
    error=None,
):

    """
    API/inspection failure is an unresolved inspection state.
    It is NOT a visual rejection and must not trigger regeneration.
    """

    shot_result["final_status"] = "QC_PENDING"
    shot_result["qc_pending_reason"] = reason

    if error is not None:
        shot_result["error"] = str(error)

    shot_result["completed_at"] = utc_now()

    for stage in STAGES:

        item = frames_by_shot[shot_id][stage]

        if (
            item.get("sha256")
            and current_image_hash(item) == item["sha256"]
        ):
            item["status"] = "QC_PENDING"

    qc_failures.append({
        "shot_id": shot_id,
        "reason": reason,
        "error": (
            str(error)
            if error is not None
            else None
        ),
        "timestamp": utc_now(),
        "images_preserved": True,
        "visual_rejection_confirmed": False,
    })


for shot_number, shot_id in enumerate(
    shot_ids,
    1,
):

    if shot_id in completed_shot_ids:

        print(
            f"\n[{shot_number:02d}/{EXPECTED_SHOTS}] "
            f"{shot_id}: restored verified QC PASS; skipping."
        )

        continue

    frames = frames_by_shot[shot_id]

    print(
        f"\n[{shot_number:02d}/{EXPECTED_SHOTS}] "
        f"AI visual inspection: {shot_id}"
    )

    shot_result = {
        "shot_id": shot_id,
        "inspection_rounds": [],
        "final_status": "PENDING",
        "started_at": utc_now(),
    }

    # Verify all three images before submitting to Gemini.
    invalid_stages = []

    for stage in STAGES:

        item = frames[stage]

        path = image_path_for_job(
            OUTPUT_DIR,
            item,
        )

        if (
            not image_is_valid(path)
            or not item.get("sha256")
            or sha256_file(path) != item.get("sha256")
        ):
            invalid_stages.append(stage)

    # Recover only images with a real integrity failure.
    if invalid_stages:

        for stage in invalid_stages:

            item = frames[stage]

            recovery_review = {
                "issues": [
                    "Image missing, invalid, or hash-mismatched "
                    "after initial generation."
                ],
                "repair_prompt": item["original_prompt"],
            }

            recovered = regenerate_one(
                item,
                recovery_review,
                repair_round=0,
            )

            if not recovered:
                item["status"] = "INTEGRITY_FAIL"

        invalid_stages = []

        for stage in STAGES:

            item = frames[stage]

            path = image_path_for_job(
                OUTPUT_DIR,
                item,
            )

            if (
                not image_is_valid(path)
                or not item.get("sha256")
                or sha256_file(path) != item.get("sha256")
            ):
                invalid_stages.append(stage)

    if invalid_stages:

        shot_result.update({
            "final_status": "BLOCKED_IMAGE_INTEGRITY",
            "unresolved_stages": invalid_stages,
            "error": (
                "Individual image recovery failed integrity verification."
            ),
            "completed_at": utc_now(),
        })

        qc_failures.append({
            "shot_id": shot_id,
            "reason": "IMAGE_INTEGRITY",
            "stages": invalid_stages,
            "images_preserved": True,
        })

        shot_results.append(shot_result)

        save_checkpoint(
            f"shot_blocked_integrity_{shot_id}"
        )

        continue

    shot_passed = False
    shot_blocked = False
    inspection_pending = False

    for round_number in range(
        MAX_REPAIR_ROUNDS + 1
    ):

        print(
            f"  Inspection round "
            f"{round_number + 1}/"
            f"{MAX_REPAIR_ROUNDS + 1}"
        )

        if GEMINI_QUOTA_EXHAUSTED:

            mark_shot_qc_pending(
                shot_result,
                shot_id,
                "GEMINI_QUOTA_EXHAUSTED",
                GEMINI_STOP_REASON,
            )

            inspection_pending = True
            break

        try:

            total_inspections += 1

            review = gemini_vision_review(
                shot_id,
                frames,
            )

        except GeminiQuotaError as e:

            mark_shot_qc_pending(
                shot_result,
                shot_id,
                "GEMINI_QUOTA_EXHAUSTED",
                e,
            )

            inspection_pending = True

            print(
                "  QC PENDING — Gemini quota exhausted. "
                "Images preserved; no repair performed."
            )

            break

        except Exception as e:

            mark_shot_qc_pending(
                shot_result,
                shot_id,
                "GEMINI_INSPECTION_UNAVAILABLE",
                e,
            )

            inspection_pending = True

            print(
                "  QC PENDING — inspection unavailable. "
                "Images preserved; no repair performed."
            )

            break

        review_map = {
            x["stage"]: x
            for x in review["stage_reviews"]
        }

        rejected = []

        for stage in STAGES:

            stage_review = review_map[stage]

            if (
                stage_review["decision"] == "REGENERATE"
                or stage_review["score"] < MIN_ACCEPTABLE_SCORE
            ):

                stage_review["decision"] = "REGENERATE"

                rejected.append(stage)

        sequence_localization_retried = False
        localization_failed = False

        if review["sequence_decision"] == "REGENERATE":

            affected = list(dict.fromkeys(
                stage
                for stage in review["sequence_affected_stages"]
                if stage in STAGES
            ))

            # Ask Gemini once more to localize the sequence defect.
            if not affected:

                sequence_localization_retried = True

                try:

                    if GEMINI_QUOTA_EXHAUSTED:
                        raise GeminiQuotaError(
                            GEMINI_STOP_REASON
                        )

                    total_inspections += 1

                    localized_review = gemini_vision_review(
                        shot_id,
                        frames,
                        request_sequence_localization=True,
                    )

                    if (
                        localized_review["sequence_decision"]
                        == "REGENERATE"
                    ):

                        affected = list(
                            localized_review[
                                "sequence_affected_stages"
                            ]
                        )

                        review["sequence_issues"].extend(
                            localized_review["sequence_issues"]
                        )

                    localized_map = {
                        x["stage"]: x
                        for x in localized_review["stage_reviews"]
                        if x.get("stage") in STAGES
                    }

                    # Merge conservatively: localization may add a
                    # rejection, but it must never erase a rejection
                    # already found by the full-sequence inspection.
                    for stage in STAGES:
                        extra = localized_map.get(stage)
                        if not extra:
                            continue

                        extra_rejected = (
                            extra.get("decision") == "REGENERATE"
                            or float(extra.get("score") or 0)
                            < MIN_ACCEPTABLE_SCORE
                        )
                        current = review_map[stage]
                        current_rejected = (
                            current.get("decision") == "REGENERATE"
                            or float(current.get("score") or 0)
                            < MIN_ACCEPTABLE_SCORE
                        )

                        merged_issues = list(current.get("issues", []))
                        for issue in extra.get("issues", []):
                            if issue not in merged_issues:
                                merged_issues.append(issue)
                        current["issues"] = merged_issues

                        if extra_rejected:
                            if stage not in rejected:
                                rejected.append(stage)
                            if not current_rejected:
                                review_map[stage] = dict(extra)
                                review_map[stage]["issues"] = merged_issues
                            else:
                                review_map[stage]["decision"] = "REGENERATE"

                except Exception as e:

                    # A failed localization request cannot justify
                    # regenerating all three images.
                    localization_failed = True

                    mark_shot_qc_pending(
                        shot_result,
                        shot_id,
                        "SEQUENCE_LOCALIZATION_UNAVAILABLE",
                        e,
                    )

                    inspection_pending = True

                    print(
                        "  QC PENDING — sequence localization failed. "
                        "No sequence repair performed."
                    )

                    break

            if localization_failed:
                break

            if not affected:

                mark_shot_qc_pending(
                    shot_result,
                    shot_id,
                    "SEQUENCE_DEFECT_NOT_LOCALIZED",
                    "Gemini reported sequence REGENERATE but "
                    "did not identify affected stages.",
                )

                inspection_pending = True

                print(
                    "  QC PENDING — sequence defect was not localized. "
                    "No images regenerated."
                )

                break

            for stage in affected:

                if stage not in rejected:
                    rejected.append(stage)

                review_map[stage]["decision"] = "REGENERATE"

                review_map[stage]["issues"].extend(
                    review["sequence_issues"]
                )

        if inspection_pending:
            break

        rejected = [
            stage
            for stage in STAGES
            if stage in rejected
        ]

        shot_result["inspection_rounds"].append({
            "round": round_number + 1,
            "timestamp": utc_now(),
            "stage_reviews": [
                review_map[stage]
                for stage in STAGES
            ],
            "sequence_decision":
                review["sequence_decision"],
            "sequence_issues":
                review["sequence_issues"],
            "sequence_affected_stages":
                review["sequence_affected_stages"],
            "progression_check": review.get("progression_check"),
            "progression_notes": review.get("progression_notes"),
            "sequence_localization_retried":
                sequence_localization_retried,
        })

        if not rejected:

            shot_passed = True

            shot_result["final_status"] = "PASS"

            shot_result["final_stage_reviews"] = [
                review_map[stage]
                for stage in STAGES
            ]

            shot_result["final_sequence_decision"] = "PASS"

            for stage in STAGES:

                frames[stage]["status"] = "VISUAL_QC_PASS"

                frames[stage]["last_visual_review"] = (
                    review_map[stage]
                )

            print(
                "  PASS — all three frames accepted."
            )

            break

        print(
            "  Defective stages:",
            ", ".join(rejected),
        )

        if round_number >= MAX_REPAIR_ROUNDS:

            shot_result["final_status"] = "UNRESOLVED"

            shot_result["unresolved_stages"] = rejected

            for stage in rejected:

                frames[stage]["status"] = (
                    "VISUAL_QC_UNRESOLVED"
                )

            print(
                "  UNRESOLVED — repair-round limit reached."
            )

            break

        # Independent stage generation has no predecessor dependency.
        # Preserve valid frames and repair only stages explicitly rejected
        # by per-frame or sequence-level visual QC.
        rejected = [stage for stage in STAGES if stage in rejected]
        repair_failures_this_round = []

        # Rebuild only the explicitly rejected stages. Every repaired stage
        # is independently generated from its own description and anchors.
        for stage in rejected:

            success = regenerate_one(
                frames[stage],
                review_map[stage],
                repair_round=round_number + 1,
            )

            if not success:
                repair_failures_this_round.append(stage)

        if repair_failures_this_round:

            shot_result["final_status"] = "REPAIR_FAILED"

            shot_result["unresolved_stages"] = (
                repair_failures_this_round
            )

            shot_result["error"] = (
                "One or more individual keyframe repairs exhausted "
                "their bounded generation attempts."
            )

            shot_blocked = True

            for stage in repair_failures_this_round:
                frames[stage]["status"] = "REPAIR_FAILED"

            break

        # Reinspect the complete three-image sequence next round.

    if shot_passed:

        shot_result["final_image_hashes"] = {
            stage: frames[stage]["sha256"]
            for stage in STAGES
        }

    elif inspection_pending:
        pass

    elif not shot_result.get("final_status"):

        shot_result["final_status"] = (
            "QC_BLOCKED"
            if shot_blocked
            else "UNRESOLVED"
        )

    shot_result["completed_at"] = utc_now()

    shot_results.append(shot_result)

    save_checkpoint(
        f"shot_completed_{shot_id}"
    )

    if GEMINI_QUOTA_EXHAUSTED:

        print(
            "\nGemini quota stop activated. "
            "Remaining shots will be preserved as QC_PENDING."
        )


# Any remaining shots after quota exhaustion are explicitly recorded.
recorded_shots = {
    x.get("shot_id")
    for x in shot_results
    if isinstance(x, dict)
}

for shot_id in shot_ids:

    if shot_id in recorded_shots:
        continue

    frames = frames_by_shot[shot_id]

    pending_result = {
        "shot_id": shot_id,
        "inspection_rounds": [],
        "final_status": "QC_PENDING",
        "qc_pending_reason": (
            "GEMINI_QUOTA_EXHAUSTED"
            if GEMINI_QUOTA_EXHAUSTED
            else "NOT_INSPECTED"
        ),
        "started_at": utc_now(),
        "completed_at": utc_now(),
        "images_preserved": True,
    }

    for stage in STAGES:

        item = frames[stage]

        if (
            item.get("sha256")
            and current_image_hash(item) == item["sha256"]
        ):
            item["status"] = "QC_PENDING"

    shot_results.append(pending_result)

    qc_failures.append({
        "shot_id": shot_id,
        "reason": pending_result["qc_pending_reason"],
        "images_preserved": True,
        "visual_rejection_confirmed": False,
        "timestamp": utc_now(),
    })

    save_checkpoint(
        f"shot_pending_{shot_id}"
    )


visual_elapsed = (
    time.time() - visual_started
)


# ------------------------- FINAL IMAGE + HASH VERIFICATION ----------

print("\nFINAL IMAGE + HASH VERIFICATION")

final_image_checks = []

for item in all_jobs:

    path = image_path_for_job(
        OUTPUT_DIR,
        item,
    )

    valid = image_is_valid(path)

    actual_hash = (
        sha256_file(path)
        if valid
        else None
    )

    hash_match = bool(
        valid
        and actual_hash
        and actual_hash == item.get("sha256")
    )

    final_image_checks.append({
        "serial": item["serial"],
        "shot_id": item["shot_id"],
        "scene_id": item["scene_id"],
        "chapter_id": item["chapter_id"],
        "stage": item["stage"],
        "filename": item["filename"],
        "valid_png": valid,
        "sha256_match": hash_match,
        "sha256": actual_hash,
    })

    if not hash_match:
        item["status"] = "INTEGRITY_FAIL"


all_images_pass = (
    len(final_image_checks) == EXPECTED_KEYFRAMES
    and all(
        x["valid_png"] and x["sha256_match"]
        for x in final_image_checks
    )
)


# ------------------------- FINAL CONTACT SHEET ---------------------

try:

    contact_info = create_contact_sheet(
        preliminary=False
    )

except Exception as e:

    contact_info = {
        "filename": CONTACT_SHEET_PATH.name,
        "verified": False,
        "preliminary": False,
        "error": str(e),
    }


# ------------------------- FINAL QC + REPORTS -----------------------

shot_results_by_id = {
    x["shot_id"]: x
    for x in shot_results
    if isinstance(x, dict) and x.get("shot_id")
}

for shot_id in shot_ids:

    if shot_id not in shot_results_by_id:

        missing_result = {
            "shot_id": shot_id,
            "final_status": "NOT_COMPLETED",
            "error": "No completed QC result was recorded.",
        }

        shot_results.append(missing_result)

        shot_results_by_id[shot_id] = missing_result


unresolved_shots = [
    shot_id
    for shot_id in shot_ids
    if shot_results_by_id[shot_id].get(
        "final_status"
    ) != "PASS"
]

pending_shots = [
    shot_id
    for shot_id in shot_ids
    if shot_results_by_id[shot_id].get(
        "final_status"
    ) == "QC_PENDING"
]

all_shots_pass = (
    len(shot_results_by_id) == EXPECTED_SHOTS
    and not unresolved_shots
)


contact_pass = bool(
    contact_info
    and contact_info.get("verified") is True
    and CONTACT_SHEET_PATH.exists()
    and validate_contact_sheet(CONTACT_SHEET_PATH)
    and sha256_file(CONTACT_SHEET_PATH)
        == contact_info.get("sha256")
)


qc_pass = (
    all_images_pass
    and all_shots_pass
    and contact_pass
)


total_elapsed = (
    time.time() - CELL_STARTED
)

verified_count = sum(
    1
    for x in final_image_checks
    if x["valid_png"] and x["sha256_match"]
)

passed_shots = sum(
    1
    for shot_id in shot_ids
    if shot_results_by_id[shot_id].get(
        "final_status"
    ) == "PASS"
)


reused_count = sum(
    1
    for x in all_jobs
    if x.get("reused_from_previous_run") is True
)


persisted_jobs = [
    serializable_job(item)
    for item in all_jobs
]


manifest = {
    "project": "UDE",
    "phase": "2A",
    "cell_version": CELL_VERSION,
    "status": (
        "visual_qc_passed"
        if qc_pass
        else "visual_qc_repair_required"
    ),
    "created_at": utc_now(),
    "run_signature": RUN_SIGNATURE,
    "production_file": PRODUCTION_PATH.name,
    "production_sha256": production_hash,
    "image_model": IMAGE_MODEL,
    "gemini_model": GEMINI_MODEL,
    "generation_profile": GENERATION_PROFILE,
    "prompt_schema_version": PROMPT_SCHEMA_VERSION,

    "dynamic_structure": {
        "chapters": EXPECTED_CHAPTERS,
        "scenes": EXPECTED_SCENES,
        "shots": EXPECTED_SHOTS,
        "keyframes_per_shot": KEYFRAMES_PER_SHOT,
        "total_keyframes": EXPECTED_KEYFRAMES,
    },

    "configuration": {
        "width": WIDTH,
        "height": HEIGHT,
        "steps": STEPS,
        "guidance_scale": GUIDANCE,
        "generation_profile": GENERATION_PROFILE,
        "prompt_schema_version": PROMPT_SCHEMA_VERSION,
        "conditioning_method": "independent_text_to_image_per_stage",
        "predecessor_image_conditioning": False,
        "sequence_qc_schema_version": SEQUENCE_QC_SCHEMA_VERSION,
        "prompt_budget_policy": (
            "mandatory stage intent and repair correction are preserved; "
            "optional context is greedily admitted only when both CLIP "
            "tokenizers fit; no tokenizer truncation"
        ),
        "dtype": str(DTYPE),
        "base_seed": BASE_SEED,
        "max_generation_attempts":
            MAX_GENERATION_ATTEMPTS,
        "max_repair_attempts":
            MAX_REPAIR_ATTEMPTS,
        "max_repair_rounds":
            MAX_REPAIR_ROUNDS,
        "max_gemini_attempts":
            MAX_GEMINI_ATTEMPTS,
        "minimum_acceptable_score":
            MIN_ACCEPTABLE_SCORE,
    },

    "counts": {
        "expected_keyframes": EXPECTED_KEYFRAMES,
        "initial_generation_jobs": len(generation_jobs),
        "initial_generation_failures":
            len(generation_failures),
        "reused_verified_keyframes": reused_count,
        "repair_events": len(repair_events),
        "final_verified_keyframes": verified_count,
        "shots_passed": passed_shots,
        "shots_pending": len(pending_shots),
        "shots_unresolved": len(unresolved_shots),
    },

    "generation_failures": generation_failures,
    "keyframes": persisted_jobs,
    "contact_sheet": contact_info,
    "visual_qc_report": VISUAL_QC_PATH.name,
    "repair_log": REPAIR_LOG_PATH.name,
    "checkpoint": CHECKPOINT_PATH.name,

    "video_generation_called": False,
    "generate_clip_called": False,
    "ltx_initialized": False,
}


visual_report = {
    "project": "UDE",
    "phase": "2A",
    "cell_version": CELL_VERSION,
    "status": "PASS" if qc_pass else "REPAIR_REQUIRED",
    "created_at": utc_now(),
    "run_signature": RUN_SIGNATURE,
    "gemini_model": GEMINI_MODEL,
    "image_model": IMAGE_MODEL,
    "generation_profile": GENERATION_PROFILE,
    "prompt_schema_version": PROMPT_SCHEMA_VERSION,

    "dynamic_structure": {
        "chapters": EXPECTED_CHAPTERS,
        "scenes": EXPECTED_SCENES,
        "shots": EXPECTED_SHOTS,
        "keyframes_per_shot": KEYFRAMES_PER_SHOT,
        "total_keyframes": EXPECTED_KEYFRAMES,
    },

    "counts": {
        "shots_inspected_or_restored": len(shot_results),
        "expected_shots": EXPECTED_SHOTS,
        "keyframes_in_scope": EXPECTED_KEYFRAMES,
        "inspection_calls": total_inspections,
        "repair_events": len(repair_events),
        "final_images_verified": verified_count,
        "passed_shots": passed_shots,
        "pending_shots": len(pending_shots),
        "unresolved_shots": len(unresolved_shots),
    },

    "unresolved_shot_ids": unresolved_shots,
    "pending_shot_ids": pending_shots,
    "gemini_quota_exhausted": GEMINI_QUOTA_EXHAUSTED,
    "gemini_stop_reason": GEMINI_STOP_REASON,
    "qc_failures": qc_failures,
    "generation_failures": generation_failures,
    "image_integrity": final_image_checks,
    "shot_reviews": shot_results,
    "contact_sheet": contact_info,
    "elapsed_seconds": round(visual_elapsed, 2),

    "video_generation_called": False,
    "generate_clip_called": False,
    "ltx_initialized": False,
}


repair_report = {
    "project": "UDE",
    "phase": "2A",
    "cell_version": CELL_VERSION,
    "created_at": utc_now(),
    "run_signature": RUN_SIGNATURE,
    "total_repair_events": len(repair_events),
    "error_list": [
        {
            "key": "UDE-P2A-REPAIR-002",
            "title": "Repair prompt duplication and correction truncation",
            "cause": "Repair prompts repeated the original full prompt and relied on tokenizer truncation, which could remove required correction text.",
            "wrong_assumption": "Keeping the beginning of a long prompt was assumed to preserve every critical repair instruction.",
            "correction": "Separate mandatory stage intent and correction from optional context; fit optional clauses against both CLIP tokenizers without truncating mandatory text.",
            "prevention_check": "Reject any prompt whose mandatory portion exceeds either tokenizer limit; record final token lengths.",
            "status": "IMPLEMENTED_NOT_RUNTIME_VERIFIED",
        },
        {
            "key": "UDE-P2A-REPAIR-003",
            "title": "Visual repair retained excessive predecessor composition",
            "cause": "The earlier repair path used sequential image-to-image conditioning, which could preserve an incorrect composition even after the prompt correction.",
            "wrong_assumption": "Increasing img2img denoising strength was assumed to be a reliable general repair strategy.",
            "correction": "Superseded by independent text-to-image repair for each rejected stage, with its own stage description and production-provided continuity/style anchors.",
            "prevention_check": "Verify repair calls never pass a predecessor image and only explicitly rejected stages are regenerated.",
            "status": "SUPERSEDED_BY_INDEPENDENT_T2I_NOT_RUNTIME_VERIFIED",
        },
        {
            "key": "UDE-P2A-PROMPT-004",
            "title": "Repair prompts exceeded the SDXL CLIP token budget",
            "cause": "The full stage description and Gemini correction were both marked mandatory, so long repair instructions exceeded the 77-token encoder limit and identical retries repeated the same deterministic failure.",
            "wrong_assumption": "The full uncompressed source description and correction could always fit together in both SDXL encoders.",
            "correction": "Apply content-agnostic grammatical-filler compression, measure both CLIP tokenizers, preserve the opening stage intent and correction core, and prune lower-priority trailing detail only as needed to stay within a safety margin.",
            "prevention_check": "Measure and record both encoder lengths before generation; never retry an unchanged deterministic prompt-budget failure.",
            "status": "IMPLEMENTED_NOT_RUNTIME_VERIFIED",
        },
        {
            "key": "UDE-P2A-PROGRESS-001",
            "title": "Keyframe progress appeared before SDXL preparation completed",
            "cause": "The tqdm bar was constructed before lazy model loading inside the first generation job, and notebook stdout/stderr rendering made the sequence appear reversed.",
            "wrong_assumption": "Creating the keyframe bar before loading the model was an accurate representation of generation progress.",
            "correction": "Prepare the SDXL text-to-image pipeline first, then create the keyframe bar on the same output stream.",
            "prevention_check": "The keyframe progress bar must not exist until the text-to-image pipeline reports READY.",
            "status": "IMPLEMENTED_NOT_RUNTIME_VERIFIED",
        },
        {
            "key": "UDE-P2A-EXIT-001",
            "title": "Blocked Phase 2A ended with an intentional RuntimeError traceback",
            "cause": "The final approval gate raised an exception solely to display a BLOCKED result after reports and artifacts had already been saved.",
            "wrong_assumption": "A deliberate exception was necessary to prevent an unapproved phase from being treated as successful.",
            "correction": "Finish normally with an explicit BLOCKED terminal status and persist phase2a_approval.json with approved=false and video_generation_permitted=false; do not report a completed QC block as a Python crash.",
            "prevention_check": "Verify BLOCKED is visibly distinct from PASS and require downstream stages to read phase2a_approval.json and proceed only when status is PASS.",
            "status": "IMPLEMENTED_NOT_RUNTIME_VERIFIED",
        },
        {
            "key": "UDE-P2A-SEQUENCE-002",
            "title": "Sequential image conditioning suppressed required frame progression",
            "cause": "MIDDLE and END were generated from the preceding image, carrying its composition forward and limiting effective denoising in a four-step SDXL-Turbo run.",
            "wrong_assumption": "Sequential conditioning was assumed to preserve identity without restricting stage-specific composition, action, and state changes.",
            "correction": "Generate all three stages independently from their own descriptions, with shared production-provided identity/style anchors; repair only rejected stages.",
            "prevention_check": "Record independent text-to-image mode for each stage and require explicit progression QC whenever animation or camera instructions describe change.",
            "status": "IMPLEMENTED_NOT_RUNTIME_VERIFIED",
        },
        {
            "key": "UDE-P2A-SEQUENCE-003",
            "title": "Missing sequence decision could silently become PASS",
            "cause": "The Gemini parser defaulted an omitted sequence_decision to PASS.",
            "wrong_assumption": "A missing overall decision was treated as implicit acceptance.",
            "correction": "Require explicit sequence_decision and progression_check values; malformed responses remain QC_PENDING.",
            "prevention_check": "Test missing, malformed, FAIL, and NOT_REQUIRED progression responses before accepting a shot.",
            "status": "IMPLEMENTED_NOT_RUNTIME_VERIFIED",
        },
        {
            "key": "UDE-P2A-STYLE-001",
            "title": "Global astronomy style suffix contaminated unrelated documentary subjects",
            "cause": "A fixed astronomy/space-documentary style suffix was appended to every keyframe prompt.",
            "wrong_assumption": "A style preset suitable for one test documentary was assumed to suit all subjects.",
            "correction": "Use only style rules supplied by the current production and shot; inject no subject-specific global style.",
            "prevention_check": "Inspect prompts for unrelated production topics and ensure no topic-specific style appears unless the production supplies it.",
            "status": "IMPLEMENTED_NOT_RUNTIME_VERIFIED",
        },
        {
            "key": "UDE-P1-PROVENANCE-002",
            "title": "Phase 1 research status passed despite irrelevant sources and missing claim provenance",
            "cause": "The production reported external research retrieved although no source registry existed and every factual shot had empty source_ids.",
            "wrong_assumption": "A generic phase1_validation.valid flag and research_status string were treated as sufficient evidence of relevant research.",
            "correction": "Cell 2A now blocks factual productions unless Phase 1 provides a passing research_validation object, a source registry, and topic-relevant source IDs for each factual shot. It writes phase2a_preflight.json and phase2a_approval.json with BLOCKED/approved=false before stopping. The Phase 1 source itself was not in the audited repository and was not edited.",
            "prevention_check": "Verify every factual claim maps to a source record and source metadata overlaps the documentary title, question, thesis, or claim content before keyframe generation.",
            "status": "GUARD_IMPLEMENTED_PHASE1_SOURCE_NOT_UPDATED",
        },
    ],
    "events": repair_events,
}


qc_report = {
    "project": "UDE",
    "phase": "2A",
    "cell_version": CELL_VERSION,
    "status": "PASS" if qc_pass else "REPAIR_REQUIRED",
    "created_at": utc_now(),
    "run_signature": RUN_SIGNATURE,

    "expected_chapters": EXPECTED_CHAPTERS,
    "expected_scenes": EXPECTED_SCENES,
    "expected_keyframes": EXPECTED_KEYFRAMES,
    "verified_keyframes": verified_count,
    "expected_shots": EXPECTED_SHOTS,
    "passed_shots": passed_shots,

    "pending_shots": pending_shots,
    "unresolved_shots": unresolved_shots,
    "contact_sheet_verified": contact_pass,
    "visual_qc_report": VISUAL_QC_PATH.name,
    "repair_log": REPAIR_LOG_PATH.name,
    "checkpoint": CHECKPOINT_PATH.name,
}


# Save all reports even when unresolved or QC_PENDING.
atomic_json(
    MANIFEST_PATH,
    manifest,
)

atomic_json(
    QC_REPORT_PATH,
    qc_report,
)

atomic_json(
    VISUAL_QC_PATH,
    visual_report,
)

atomic_json(
    REPAIR_LOG_PATH,
    repair_report,
)

save_checkpoint(
    "phase2a_final_reports_written"
)


# ------------------------- INDEPENDENT REPORT READBACK --------------

report_readback_pass = False
report_readback_errors = []

try:

    # Read every report back from disk. This validates persistence and
    # internal consistency independently of whether visual QC passed.
    saved_manifest = load_json(MANIFEST_PATH)
    saved_qc_report = load_json(QC_REPORT_PATH)
    saved_visual_report = load_json(VISUAL_QC_PATH)
    saved_repair_report = load_json(REPAIR_LOG_PATH)

    for report_name, saved_report in (
        ("Manifest", saved_manifest),
        ("QC report", saved_qc_report),
        ("Visual QC report", saved_visual_report),
        ("Repair log", saved_repair_report),
    ):
        if saved_report.get("run_signature") != RUN_SIGNATURE:
            report_readback_errors.append(
                f"{report_name} run_signature mismatch."
            )

    expected_manifest_status = (
        "visual_qc_passed"
        if qc_pass
        else "visual_qc_repair_required"
    )
    expected_report_status = "PASS" if qc_pass else "REPAIR_REQUIRED"

    if saved_manifest.get("status") != expected_manifest_status:
        report_readback_errors.append("Manifest status readback mismatch.")
    if saved_qc_report.get("status") != expected_report_status:
        report_readback_errors.append("QC report status readback mismatch.")
    if saved_visual_report.get("status") != expected_report_status:
        report_readback_errors.append("Visual QC status readback mismatch.")

    expected_structure = {
        "chapters": EXPECTED_CHAPTERS,
        "scenes": EXPECTED_SCENES,
        "shots": EXPECTED_SHOTS,
        "keyframes_per_shot": KEYFRAMES_PER_SHOT,
        "total_keyframes": EXPECTED_KEYFRAMES,
    }
    if saved_manifest.get("dynamic_structure") != expected_structure:
        report_readback_errors.append("Manifest dynamic-structure mismatch.")
    if saved_visual_report.get("dynamic_structure") != expected_structure:
        report_readback_errors.append("Visual QC dynamic-structure mismatch.")

    if saved_manifest.get("counts", {}).get(
        "final_verified_keyframes"
    ) != verified_count:
        report_readback_errors.append(
            "Manifest verified-keyframe count mismatch."
        )
    if saved_qc_report.get("verified_keyframes") != verified_count:
        report_readback_errors.append(
            "QC report verified-keyframe count mismatch."
        )
    if saved_visual_report.get("counts", {}).get(
        "final_images_verified"
    ) != verified_count:
        report_readback_errors.append(
            "Visual QC verified-image count mismatch."
        )
    if saved_qc_report.get("expected_shots") != EXPECTED_SHOTS:
        report_readback_errors.append("QC report expected-shot count mismatch.")
    if saved_qc_report.get("expected_scenes") != EXPECTED_SCENES:
        report_readback_errors.append("QC report expected-scene count mismatch.")
    if saved_qc_report.get("expected_keyframes") != EXPECTED_KEYFRAMES:
        report_readback_errors.append("QC report expected-keyframe count mismatch.")
    if saved_qc_report.get("passed_shots") != passed_shots:
        report_readback_errors.append("QC report passed-shot count mismatch.")
    if saved_repair_report.get("total_repair_events") != len(repair_events):
        report_readback_errors.append("Repair-log event count mismatch.")
    if len(saved_manifest.get("keyframes", [])) != EXPECTED_KEYFRAMES:
        report_readback_errors.append("Manifest keyframe record count mismatch.")

    # Validate persisted identity and hashes against the live verified
    # jobs; a syntactically valid JSON file alone is not sufficient.
    saved_jobs_by_serial = {
        int(job["serial"]): job
        for job in saved_manifest.get("keyframes", [])
        if isinstance(job, dict) and "serial" in job
    }
    if len(saved_jobs_by_serial) != EXPECTED_KEYFRAMES:
        report_readback_errors.append(
            "Manifest keyframe serials are missing or duplicated."
        )
    for item in all_jobs:
        saved_job = saved_jobs_by_serial.get(int(item["serial"]))
        if not saved_job:
            report_readback_errors.append(
                f"Manifest missing keyframe serial {item['serial']}."
            )
            continue
        for field in ("filename", "shot_id", "stage", "sha256"):
            if saved_job.get(field) != item.get(field):
                report_readback_errors.append(
                    f"Manifest keyframe {item['serial']} {field} mismatch."
                )
                break
        current_hash = current_image_hash(item)
        if not current_hash or current_hash != saved_job.get("sha256"):
            report_readback_errors.append(
                f"Persisted keyframe hash mismatch for serial {item['serial']}."
            )

    # This is deliberately only a persistence/readback result. A correctly
    # persisted REPAIR_REQUIRED report can pass readback while QC blocks
    # final approval separately.
    report_readback_pass = not report_readback_errors

except Exception as e:

    report_readback_errors.append(
        f"Report readback failed: {e}"
    )


# ------------------------- SHARED MEMORY PERSISTENCE ----------------
MEMORY_SYNC_ERRORS = []
MEMORY_SYNC_REPORT = None


def _queue_memory_verified_artifact(
    event_specs,
    artifact_id,
    artifact_path,
    expected_sha256=None,
    metadata=None,
):
    artifact_path = Path(artifact_path).resolve()
    if not artifact_path.is_file():
        raise FileNotFoundError(
            f"Memory artifact verification target is missing: {artifact_path}"
        )

    actual_sha256 = sha256_file(artifact_path)
    if expected_sha256 and actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"Memory artifact hash mismatch for {artifact_id}."
        )

    event_specs.append(
        _ude_memory_event_spec(
            "artifact_verified",
            {
                "artifact_id": str(artifact_id),
                "status": "VERIFIED",
                "metadata": metadata or {},
            },
            entity_id=str(artifact_id),
            evidence={
                "path": str(artifact_path),
                "sha256": actual_sha256,
                "verification": "Cell 2A independent SHA-256 readback",
            },
            actor="verifier",
        )
    )


def sync_phase2a_memory():
    """
    Mirror the completed Phase 2A audit trail into shared production memory.
    Existing checkpoint/manifests remain the detailed recovery artifacts.
    Events are validated and appended in one batch to avoid repeated full-log rebuilds.
    """
    event_specs = []
    # Model-originated reviews are stored as unverified observations.
    for shot_result in shot_results:
        shot_id = str(shot_result.get("shot_id", ""))
        for round_index, inspection in enumerate(
            shot_result.get("inspection_rounds", []),
            start=1,
        ):
            observation = {
                "shot_id": shot_id,
                "inspection_round": round_index,
                "stage_reviews": inspection.get("stage_reviews", []),
                "sequence_decision": inspection.get("sequence_decision"),
                "sequence_issues": inspection.get("sequence_issues", []),
                "sequence_affected_stages": inspection.get(
                    "sequence_affected_stages", []
                ),
                "progression_check": inspection.get("progression_check"),
                "progression_notes": inspection.get("progression_notes"),
                "source": "Gemini visual QC",
                "certainty": "unverified_ai_observation",
            }
            event_specs.append(
                _ude_memory_event_spec(
                    "ai_observation",
                    observation,
                    entity_id=shot_id or None,
                    actor="ai",
                )
            )

    # Confirmed execution failures are separate from AI suggestions.
    for index, failure in enumerate(generation_failures, start=1):
        payload = {
            "failure_kind": "keyframe_generation",
            "run_signature": RUN_SIGNATURE,
            "record": failure,
        }
        event_specs.append(
            _ude_memory_event_spec(
                "failure_recorded",
                payload,
                entity_id=str(failure.get("shot_id") or "") or None,
            )
        )

    for index, failure in enumerate(qc_failures, start=1):
        payload = {
            "failure_kind": "visual_qc_or_inspection",
            "run_signature": RUN_SIGNATURE,
            "record": failure,
            "visual_rejection_confirmed": failure.get(
                "visual_rejection_confirmed"
            ),
        }
        event_specs.append(
            _ude_memory_event_spec(
                "failure_recorded",
                payload,
                entity_id=str(failure.get("shot_id") or "") or None,
            )
        )

    # Preserve every repair attempt, including failed and blocked attempts.
    for repair in repair_events:
        payload = {
            "run_signature": RUN_SIGNATURE,
            "record": repair,
        }
        event_specs.append(
            _ude_memory_event_spec(
                "repair_attempt_recorded",
                payload,
                entity_id=str(repair.get("shot_id") or "") or None,
            )
        )

    # The program's final per-shot state is distinct from the model's review.
    for shot_result in shot_results:
        shot_id = str(shot_result.get("shot_id", ""))
        shot_state = {
            "run_signature": RUN_SIGNATURE,
            "final_status": shot_result.get("final_status"),
            "unresolved_stages": shot_result.get("unresolved_stages", []),
            "final_image_hashes": shot_result.get("final_image_hashes", {}),
            "inspection_round_count": len(
                shot_result.get("inspection_rounds", [])
            ),
            "qc_pending_reason": shot_result.get("qc_pending_reason"),
            "completed_at": shot_result.get("completed_at"),
        }
        event_specs.append(
            _ude_memory_event_spec(
                "shot_state_recorded",
                shot_state,
                entity_id=shot_id or None,
            )
        )

    # Store image status for every planned keyframe; verify only actual PASS
    # images. A valid PNG/hash is not itself a visual-QC approval.
    for check in final_image_checks:
        image_path = OUTPUT_DIR / check["filename"]
        asset_payload = {
            "run_signature": RUN_SIGNATURE,
            "serial": check["serial"],
            "shot_id": check["shot_id"],
            "stage": check["stage"],
            "status": (
                "INTEGRITY_VERIFIED"
                if check["valid_png"] and check["sha256_match"]
                else "INTEGRITY_FAIL"
            ),
            "visual_qc_status": next(
                (
                    result.get("final_status")
                    for result in shot_results
                    if result.get("shot_id") == check["shot_id"]
                ),
                "NOT_REVIEWED",
            ),
        }
        event_specs.append(
            _ude_memory_event_spec(
                "asset_state_recorded",
                asset_payload,
                entity_id=f"keyframe:{check['serial']:03d}",
                evidence={
                    "path": str(image_path),
                    "sha256": check.get("sha256"),
                } if check.get("sha256") else {},
            )
        )

        if check["valid_png"] and check["sha256_match"]:
            _queue_memory_verified_artifact(
                event_specs,
                f"keyframe:{check['serial']:03d}",
                image_path,
                expected_sha256=check["sha256"],
                metadata={
                    "shot_id": check["shot_id"],
                    "stage": check["stage"],
                    "serial": check["serial"],
                    "run_signature": RUN_SIGNATURE,
                    "integrity_verified_not_visual_approval": True,
                },
            )

    if contact_pass:
        _queue_memory_verified_artifact(
            event_specs,
            f"contact_sheet:{RUN_SIGNATURE[:16]}",
            CONTACT_SHEET_PATH,
            expected_sha256=contact_info.get("sha256"),
            metadata={"run_signature": RUN_SIGNATURE},
        )

    # Reports are verified as a group only after their independent readback
    # and internal consistency checks have passed.
    if report_readback_pass:
        for artifact_id, artifact_path in (
            (f"manifest:{RUN_SIGNATURE[:16]}", MANIFEST_PATH),
            (f"qc_report:{RUN_SIGNATURE[:16]}", QC_REPORT_PATH),
            (f"visual_qc:{RUN_SIGNATURE[:16]}", VISUAL_QC_PATH),
            (f"repair_log:{RUN_SIGNATURE[:16]}", REPAIR_LOG_PATH),
            (f"checkpoint:{RUN_SIGNATURE[:16]}", CHECKPOINT_PATH),
        ):
            _queue_memory_verified_artifact(
                event_specs,
                artifact_id,
                artifact_path,
                metadata={"run_signature": RUN_SIGNATURE},
            )

    event_specs.append(
        _ude_memory_event_spec(
            "phase_state_recorded",
            {
                "status": "QC_PASSED_AWAITING_APPROVAL" if qc_pass else "BLOCKED",
                "run_signature": RUN_SIGNATURE,
                "cell_version": CELL_VERSION,
                "qc_pass": bool(qc_pass),
                "report_readback_pass": bool(report_readback_pass),
                "verified_keyframes": verified_count,
                "expected_keyframes": EXPECTED_KEYFRAMES,
                "passed_shots": passed_shots,
                "expected_shots": EXPECTED_SHOTS,
                "pending_shots": pending_shots,
                "unresolved_shots": unresolved_shots,
            },
        )
    )

    batch_results = MEMORY.record_events(event_specs)
    integrity = MEMORY.verify_integrity()
    if integrity.get("status") != "PASS":
        raise RuntimeError(
            "Shared memory integrity did not pass after Phase 2A sync: "
            + json.dumps(integrity, ensure_ascii=False)
        )

    return {
        "status": "PASS",
        "manager_version": MEMORY_MANAGER_VERSION_EXPECTED,
        "event_count": integrity.get("event_count"),
        "batch_events_submitted": len(event_specs),
        "batch_results_returned": len(batch_results),
        "last_event_hash": integrity.get("last_event_hash"),
        "integrity": integrity,
    }


try:
    MEMORY_SYNC_REPORT = sync_phase2a_memory()
    MEMORY_SYNC_PASS = True
except Exception as memory_error:
    MEMORY_SYNC_PASS = False
    MEMORY_SYNC_ERRORS.append(str(memory_error))
    print(
        "\nSHARED MEMORY SYNC FAILED — Phase 2A approval will be BLOCKED:",
        str(memory_error),
        flush=True,
    )




# ------------------------- FINAL APPROVAL GATE ----------------------

final_approval = bool(
    qc_pass
    and all_images_pass
    and all_shots_pass
    and contact_pass
    and not pending_shots
    and report_readback_pass
    and len(final_image_checks) == EXPECTED_KEYFRAMES
    and verified_count == EXPECTED_KEYFRAMES
    and passed_shots == EXPECTED_SHOTS
    and MEMORY_SYNC_PASS
)

# Persist the approval decision independently of notebook exception state.
# Downstream stages must require status == PASS and video_generation_permitted.
APPROVAL_PATH = OUTPUT_DIR / "phase2a_approval.json"
approval_payload = {
    "project": "UDE",
    "phase": "2A",
    "cell_version": CELL_VERSION,
    "created_at": utc_now(),
    "run_signature": RUN_SIGNATURE,
    "status": "PASS" if final_approval else "BLOCKED",
    "approved": bool(final_approval),
    "video_generation_permitted": bool(final_approval),
    "pending_shots": pending_shots,
    "unresolved_shots": unresolved_shots,
    "verified_keyframes": verified_count,
    "expected_keyframes": EXPECTED_KEYFRAMES,
    "passed_shots": passed_shots,
    "expected_shots": EXPECTED_SHOTS,
    "memory_manager_version": MEMORY_MANAGER_VERSION_EXPECTED,
    "memory_sync_status": "PASS" if MEMORY_SYNC_PASS else "FAIL",
    "memory_event_count": (
        MEMORY_SYNC_REPORT.get("event_count")
        if MEMORY_SYNC_REPORT else None
    ),
    "memory_sync_errors": MEMORY_SYNC_ERRORS,
}
atomic_json(APPROVAL_PATH, approval_payload)

# The approval event is recorded only after the approval JSON exists and its
# bytes have been independently hashed. A failed memory approval write
# downgrades the file to BLOCKED; it can never leave a stale PASS behind.
try:
    approval_sha256 = sha256_file(APPROVAL_PATH)
    record_phase2a_memory_event(
        "approval_recorded",
        {
            "status": "PASS" if final_approval else "BLOCKED",
            "approved": bool(final_approval),
            "details": {
                "run_signature": RUN_SIGNATURE,
                "cell_version": CELL_VERSION,
                "memory_sync_status": (
                    "PASS" if MEMORY_SYNC_PASS else "FAIL"
                ),
            },
        },
        entity_id="phase2a",
        evidence={
            "approval_path": str(APPROVAL_PATH),
            "approval_sha256": approval_sha256,
            "qc_report_path": str(QC_REPORT_PATH),
            "qc_report_sha256": sha256_file(QC_REPORT_PATH),
            "manifest_path": str(MANIFEST_PATH),
            "manifest_sha256": sha256_file(MANIFEST_PATH),
        },
        actor="verifier",
    )
    MEMORY_FINAL_INTEGRITY = MEMORY.verify_integrity()
    if MEMORY_FINAL_INTEGRITY.get("status") != "PASS":
        raise RuntimeError(
            "Final memory integrity verification did not pass: "
            + json.dumps(MEMORY_FINAL_INTEGRITY, ensure_ascii=False)
        )
except Exception as memory_approval_error:
    MEMORY_SYNC_PASS = False
    final_approval = False
    MEMORY_SYNC_ERRORS.append(str(memory_approval_error))
    approval_payload.update({
        "status": "BLOCKED",
        "approved": False,
        "video_generation_permitted": False,
        "memory_sync_status": "FAIL",
        "memory_sync_errors": MEMORY_SYNC_ERRORS,
        "memory_approval_error": str(memory_approval_error),
    })
    atomic_json(APPROVAL_PATH, approval_payload)

    # Best-effort append-only reconciliation: if a PASS event was appended
    # before a later integrity check failed, record a newer BLOCKED decision.
    try:
        blocked_sha256 = sha256_file(APPROVAL_PATH)
        record_phase2a_memory_event(
            "approval_recorded",
            {
                "status": "BLOCKED",
                "approved": False,
                "details": {
                    "run_signature": RUN_SIGNATURE,
                    "cell_version": CELL_VERSION,
                    "memory_sync_status": "FAIL",
                    "reason": "Final memory approval recording/integrity failed.",
                },
            },
            entity_id="phase2a",
            evidence={
                "approval_path": str(APPROVAL_PATH),
                "approval_sha256": blocked_sha256,
            },
            actor="verifier",
        )
        MEMORY_FINAL_INTEGRITY = MEMORY.verify_integrity()
    except Exception as blocked_event_error:
        MEMORY_SYNC_ERRORS.append(
            "Could not append the final BLOCKED reconciliation event: "
            + str(blocked_event_error)
        )

    approval_payload["memory_sync_errors"] = MEMORY_SYNC_ERRORS
    atomic_json(APPROVAL_PATH, approval_payload)
    print(
        "MEMORY APPROVAL RECORD FAILED — approval downgraded to BLOCKED:",
        str(memory_approval_error),
        flush=True,
    )


# ------------------------- CLEANUP ---------------------------------

if pipeline is not None:

    del pipeline
    pipeline = None

gc.collect()
torch.cuda.empty_cache()


# ------------------------- FINAL SUMMARY ---------------------------

print("\n" + "=" * 76)
print("UDE — CELL 2A FINAL RESULTS")
print("=" * 76)

print("\nDYNAMIC PRODUCTION STRUCTURE")
print("Chapters:", EXPECTED_CHAPTERS)
print("Scenes:", EXPECTED_SCENES)
print("Shots:", EXPECTED_SHOTS)
print("Keyframes per shot:", KEYFRAMES_PER_SHOT)
print("Total keyframes:", EXPECTED_KEYFRAMES)

print(
    "\nKEYFRAME GENERATION:",
    "PASS" if all_images_pass else "FAIL",
)

print(
    "AI VISUAL QC:",
    "PASS" if all_shots_pass else "REPAIR REQUIRED",
)

print(
    "CONTACT SHEET:",
    "PASS" if contact_pass else "FAIL",
)

print(
    "REPORT READBACK:",
    "PASS" if report_readback_pass else "FAIL",
)

print(
    "FINAL PHASE 2A APPROVAL:",
    "PASS" if final_approval else "BLOCKED",
)

print(
    "Shots:",
    passed_shots,
    "/",
    EXPECTED_SHOTS,
)

print(
    "Keyframes:",
    verified_count,
    "/",
    EXPECTED_KEYFRAMES,
)

print("Initial generation jobs:", len(generation_jobs))
print("Generation failures:", len(generation_failures))
print("Repair events:", len(repair_events))
print("Pending shots:", pending_shots)
print("Unresolved shots:", unresolved_shots)
print("Gemini quota exhausted:", GEMINI_QUOTA_EXHAUSTED)

if GEMINI_STOP_REASON:
    print(
        "Gemini stop reason:",
        GEMINI_STOP_REASON,
    )

if report_readback_errors:
    print(
        "Report readback errors:",
        report_readback_errors,
    )

print(
    "Generation elapsed:",
    round(generation_elapsed, 2),
    "seconds",
)

print(
    "Visual QC elapsed:",
    round(visual_elapsed, 2),
    "seconds",
)

print(
    "Total elapsed:",
    round(total_elapsed, 2),
    "seconds",
)

print(
    "Total elapsed clock:",
    elapsed_text(total_elapsed),
)


print("\nOUTPUT FILES")
print("Contact sheet:", CONTACT_SHEET_PATH)
print("Manifest:", MANIFEST_PATH)
print("QC report:", QC_REPORT_PATH)
print("Visual QC:", VISUAL_QC_PATH)
print("Repair log:", REPAIR_LOG_PATH)
print("Checkpoint:", CHECKPOINT_PATH)
print("Phase 2A approval:", APPROVAL_PATH)
print("Shared memory sync:", "PASS" if MEMORY_SYNC_PASS else "FAIL")
print("Shared memory event log:", MEMORY.event_log_path)
print(
    "Shared memory final integrity:",
    MEMORY_FINAL_INTEGRITY.get("status", "NOT_VERIFIED")
    if "MEMORY_FINAL_INTEGRITY" in globals()
    else "NOT_VERIFIED",
)

print("\nVIDEO GENERATION: NOT CALLED")
print("LTX INITIALIZATION: NOT PERFORMED")
print("=" * 76)


if not final_approval:
    CELL2A_STATUS = "BLOCKED"
    print("\nCELL 2A STATUS: BLOCKED — QC/approval requirements remain unmet.")
    print("This is a completed Phase 2A decision, not a Python execution failure.")
    print("Existing verified images and reports are preserved.")
    print("LTX initialization and video generation remain prohibited.")
    if pending_shots:
        print("Pending shots:", ", ".join(pending_shots))
    if unresolved_shots:
        print("Unresolved shots:", ", ".join(unresolved_shots))
else:
    CELL2A_STATUS = "PASS"
    print(
        "CELL 2A COMPLETED — GENERATION, VISUAL QC, REPAIR, "
        "HASH VERIFICATION AND REPORT READBACK PASSED."
    )
    print(
        "Phase 2A approval: PASS. No video has been generated."
    )
