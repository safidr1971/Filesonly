# UDE Cell 2A — sequential image-conditioning revision audit

## Artifact
- Corrected source: `cell2a_corrected.py`
- Repository: `safidr1971/Filesonly`
- Original source: `cell2a.txt` — left untouched.
- Generation profile: `sdxl_turbo_sequential_img2img_v2`
- Prompt schema: `shot-first-composition-v2`
- Latest corrected source Git blob SHA: `643a8e1fd972cefaf1214b881013dba83ef86c05`

## Why this revision exists
The 24-frame contact sheet showed major production-specification mismatches: incorrect subjects, incorrect camera/framing, loss of required Earth/Theia/Moon elements, orbital debris rings rendered as tunnel graphics, a split-screen artifact, and inconsistent lunar surface/cutaway imagery. The prior source generated all three frames independently with text-to-image, used a generic suffix, and did not pass negative-prompt conditioning or predecessor images.

## Changes made
1. **Baseline protection:** new images use `keyframe_seqv2_###.png`; contact sheet, manifest, QC report, visual-QC report, repair log and checkpoint use `seqv2` filenames. Existing keyframes and reports from the prior run are not overwritten.
2. **Production-aware prompts:** Cell 2A now carries each shot's visual description, subject/action, composition/lens, camera plan, lighting/atmosphere and continuity anchors into the keyframe job records.
3. **Front-loaded prompts:** the shot-level visual subject and exact START/MIDDLE/END description lead each prompt. Camera/framing and action follow. Both SDXL CLIP encoders are checked before inference; truncation preserves the front of the prompt, rather than blindly shortening from the end.
4. **Semantic composition rules:** production text triggers explicit orbital-ring constraints when it describes debris encircling Earth, 3D cutaway constraints when it describes cross-sections/core/mantle/crust, and black-vacuum constraints for space/lunar/planetary scenes. These are semantic rules, not shot-ID-specific patches.
5. **Sequential conditioning:** START uses SDXL Turbo text-to-image. MIDDLE is generated with image-to-image using the current hash-verified START image. END is generated with image-to-image using the current hash-verified MIDDLE image. Initial settings are strength 0.48 and four image-to-image inference steps.
6. **Fail-closed reference handling:** no MIDDLE/END frame silently falls back to independent text-to-image if its predecessor is missing, hash-invalid, or has failed generation/repair.
7. **Conditioning provenance and resume:** every generated frame records its conditioning mode, predecessor SHA-256 and strength. A resumed downstream frame is reusable only when its recorded predecessor hash matches the current predecessor. A changed or missing predecessor invalidates only the dependent suffix.
8. **Dependency-aware repair:** if START is rejected, regenerate START, MIDDLE and END in chronological order. If MIDDLE is rejected, regenerate MIDDLE and END. If END is rejected, regenerate END only. Every regenerated dependent frame conditions on the latest hash-verified predecessor, and the whole shot is reinspected.
9. **Repair prompt priority:** the exact shot subject and stage description are retained first, followed by Gemini's concise defect-specific correction, before lower-priority style detail.
10. **Stricter Gemini visual QC:** Gemini receives the full shot specification and each keyframe's intended description. The review instruction explicitly checks subject identity, camera/framing, spatial positions, required bodies, orbital-ring geometry, vacuum backgrounds, artifacts and chronological progression.
11. **Prompt overflow diagnostics:** prompt-length measurement requests `verbose=False` where supported and validates both encoders after shortening. This should avoid the known 268-token warning from the measurement path; runtime confirmation is still required.
12. **Reports:** manifest and visual-QC report identify the generation profile, prompt schema and conditioning settings.

## Preserved requirements
- Dynamic chapter, scene, shot and keyframe counts; exactly START/MIDDLE/END per production shot.
- Gemini key/model are read from Kaggle Secrets `GEMINI_API` and `GEMINI_MODEL`; optional `HF_TOKEN` is read if present. Secret values are never printed or hardcoded.
- Bounded generation/repair attempts, incremental checkpoints, SHA-256 verification, atomic replacement and rollback.
- Gemini API failures remain QC_PENDING and are never treated as visual rejection.
- No threshold weakening, no forced PASS, no manual shot-specific output overrides.
- Cell 2A still does not initialize LTX or call `generate_clip()`; video generation remains outside this cell.

## Important conditioning / negative-prompt qualification
- SDXL Turbo remains at `guidance_scale=0.0`. The avoidance terms are included as prompt text and stored as `prompt_avoidance_terms`; they are **not** classifier-free negative-prompt embeddings. At this guidance setting, passing a conventional negative prompt would not provide reliable negative conditioning. A separate controlled test of guidance settings is required before enabling CFG-based negative prompts.
- Image-to-image strength 0.48 and four steps are initial experimental settings, not empirically optimized values. The strength/steps trade-off must be judged from the new contact sheet and QC.

## Validation status — do not treat as runtime PASS
This is a source-level implementation update only. The revised cell has **not** been executed in the target Kaggle runtime in this editing session. No claim is made that:
- the installed Diffusers version supports `AutoPipelineForImage2Image.from_pipe()` for the loaded SDXL Turbo pipeline;
- the two pipeline wrappers share GPU memory as expected on the target runtime;
- CUDA generation succeeds for all shots;
- generated frames are visually correct or consistent;
- Gemini visual QC passes;
- Phase 2A is approved.

### Required Kaggle verification
1. Run the revised `cell2a_corrected.py` source as Cell 2A.
2. Confirm the first frame per shot reports `text_to_image`, and MIDDLE/END report `image_to_image` with predecessor hashes.
3. Confirm no MIDDLE/END falls back to text-to-image when a predecessor is unavailable.
4. Inspect the new `contact_sheet_seqv2_*.png` against the production JSON shot-by-shot.
5. Check Gemini stage reviews and repair events; unresolved frames must remain unresolved.
6. Confirm versioned baseline files still exist and compare old/new contact sheets.
7. Record installed Diffusers, Transformers, Hugging Face Hub and Torch versions, complete warnings, elapsed time, and final approval result.

No Python compile, Kaggle runtime, SDXL inference, Gemini QC, or image-quality test has been performed in this session.
