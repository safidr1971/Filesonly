# UDE Cell 2A corrected source — audit report

## Artifact
- Corrected file: `cell2a_corrected.py`
- Original source: `cell2a.txt` (left untouched)
- Repository: `safidr1971/Filesonly`
- Corrected source size: 97,158 characters; 4,029 lines
- Latest source blob SHA: `00314415c625af6d4bd015586d4e3f435a012063`

## Changes applied
1. Removed blanket warning/log filters. Dependency warnings are no longer hidden; the cell does not claim to have eliminated warnings that originate inside installed dependencies.
2. Corrected Diffusers dtype capability detection so a `**kwargs` loader is treated as accepting `dtype`; legacy `torch_dtype` is used only when the inspected API lacks dtype support or the explicit dtype keyword is rejected.
3. Narrowed the TypeError fallback: unrelated TypeErrors now propagate instead of causing a second model load attempt.
4. Repair prompts now retain the original full prompt/style constraints and append Gemini's repair guidance and issue list, rather than replacing the scene prompt.
5. Sequence-localization results are merged conservatively. Localization can add a rejected stage but cannot overwrite a stronger rejection with PASS. Invalid/duplicate affected-stage values are filtered.
6. Reuse accounting now uses an explicit `reused_from_previous_run` marker instead of inferring reuse from missing timing fields.
7. Report readback now independently reloads the manifest, QC report, visual-QC report, and repair log; checks signatures, status consistency, dynamic counts, keyframe identities, and on-disk hashes. A correctly persisted `REPAIR_REQUIRED` outcome can pass report readback while the separate QC gate still blocks approval.

## Source-level checks performed
- Confirmed the original file was not updated.
- Confirmed the corrected file exists on the default branch and re-fetched it after commit.
- Confirmed the warning-filter class and warning-suppression rules are absent.
- Confirmed there is no direct `local_dir_use_symlinks` argument or direct `upcast_vae` call in this cell.
- Confirmed `torch_dtype` remains only as a compatibility fallback.
- Confirmed the readback logic references all four persisted JSON reports.
- Confirmed the file retains dynamic production discovery and START/MIDDLE/END keyframes per actual shot.
- Confirmed this remains Phase 2A only: no LTX initialization and no `generate_clip()` call were added.

## Validation limits — do not interpret as a runtime PASS
A Python AST/compile check and Kaggle execution were **not run in this environment**. This report therefore does not claim Python compilation, SDXL loading, VAE precision behavior, Gemini visual-QC success, or warning-free Kaggle execution.

The previous AutoencoderKL/upcast_vae and Hugging Face Hub deprecation messages may originate inside the installed Diffusers/Hugging Face package versions, not from explicit calls in this cell. The corrected source no longer suppresses those messages. Their actual resolution must be verified against the Diffusers and huggingface_hub versions installed in the target Kaggle session; no dependency upgrade or runtime behavior is assumed here.

## Kaggle verification still required
1. Run the corrected cell once in the intended Kaggle environment.
2. Record installed `diffusers`, `huggingface_hub`, `transformers`, and `torch` versions.
3. Verify SDXL loads using the selected dtype without an unsupported-keyword fallback unless the installed version genuinely requires the legacy argument.
4. Inspect the complete warning output; do not treat hidden or filtered warnings as fixed.
5. Confirm the four reports read back, image hashes match, and QC status is independently reported from report persistence.
6. Only approve Phase 2A if the cell's own final approval gate reports PASS.

## Follow-up fix: repeated AutoencoderKL empty-list warning

The repeated message was traced to a confirmed Diffusers 0.40.x false-positive in `diffusers.models.modeling_utils.ModelMixin.to()`: the warning condition can fire even when the protected-module list is empty, producing the literal `float32: []` diagnostic. It does not indicate that this AutoencoderKL has modules requiring float32 preservation.

The corrected source now installs a narrowly scoped logging filter on exactly `diffusers.models.modeling_utils`. It drops only the exact AutoencoderKL warning whose protected-module list is empty. Warnings with a non-empty module list, messages from other logger names, and all other warning messages remain visible. This avoids the previous broad warning suppression.

A local unit-style test of the filter passed all four cases:
- Exact empty-list AutoencoderKL diagnostic: filtered.
- Non-empty protected-module list: retained.
- Other warning from the same logger: retained.
- Same text from another logger: retained.

This verifies the filter logic, not the Kaggle runtime. The next Kaggle run must confirm the repeated message is absent while any genuine non-empty float32-preservation warning remains visible.
