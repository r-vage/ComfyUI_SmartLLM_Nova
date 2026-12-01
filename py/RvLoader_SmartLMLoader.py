# RvLoader_SmartLMLoader - Smart LM Loader
#
# Registry-based model loader — no templates, no model_source, no manual path resolution.
# The model registry (core/model_registry.py) provides the unified model list with backend
# suffixes, and this node dispatches to the correct loader and generator based on registry data.
#
# Replaces: Smart Language Model Loader v3 (template-based workflow)
# Node ID: "Smart LM Loader [SmartLLM Nova]"

import gc
import os
import re
import time
import uuid
from functools import partial

import torch  # type: ignore
from comfy_api.latest import io  # type: ignore

from ..core import CATEGORY
from ..core.image_helpers import unwrap_value as _unwrap_scalar
from ..core.logger import log
from ..core.sml.config_templates import TemplateContext
from ..core.sml.creative_inputs import (
    STORY_ACTION,
    VISUAL_NOTES,
    observing,
    requests_story,
    supported_prompt,
    uses_visual_support,
    visual_support_request,
)
from ..core.sml.generation_control import (
    cancellable,
    check_cancelled,
    set_generation_backend,
    with_generation_control,
)
from ..core.sml.h3_story import (
    StoryClipPrompt,
    story_visual,
    video_chain_prompt,
    write_story,
    write_video_paragraph,
)
from ..core.sml.image_inputs import (
    group_images,
    materialize_source,
    passthrough_images,
    prepare_images,
    sampled_positions,
    sequence_context,
    sequence_frame_count,
    sequence_request,
    validate_source,
)
from ..core.sml.lifecycle import (
    register_execution_cleanup,
    with_execution_cleanup,
)
from ..core.sml.loader_base import load_model_with_backend
from ..core.sml.media_inputs import (
    grid_capacity,
    image_frames,
    video_frames,
    video_inputs,
)
from ..core.sml.model_acquisition import (
    BACKEND_TO_METHOD as _BACKEND_TO_METHOD,
)
from ..core.sml.model_acquisition import (
    FAMILY_TO_EXEC as _FAMILY_TO_EXEC,
)
from ..core.sml.model_acquisition import (
    GGUF_BACKENDS as _GGUF_BACKENDS,
)
from ..core.sml.model_acquisition import (
    acquire_registered_model as _ensure_downloaded,
)
from ..core.sml.model_acquisition import (
    download_registered_model,
)
from ..core.sml.model_acquisition import (
    resolve_registered_mmproj_path as _resolve_mmproj_path,
)
from ..core.sml.model_acquisition import (
    resolve_registered_model_path as _resolve_model_path,
)
from ..core.sml.model_registry import (
    get_model_entry,
    get_model_list,
    load_defaults,
    save_defaults,
)
from ..core.sml.music3 import resolve_source as resolve_music3_source
from ..core.sml.panel_configuration import SmartLLMPanel
from ..core.sml.scene_camera import reconcile_camera_response
from ..core.sml.scene_motion import (
    SCENE_TASK_MODES,
    attach_input_evidence,
    black_scene_observation,
    filter_scene_images,
    recover_scene_paragraph,
    scene_caption_response,
    scene_context_ids,
    scene_contract_issue,
    scene_request_prompt,
    tag_scene_description,
)
from ..core.sml.sequence_analysis import (
    analyze_sequence,
    attach_sequence_evidence,
    direct_scene_camera,
)
from ..core.sml.settings_controls import settings_fields
from ..core.sml.song import active_source, generate_song, normalize_lyric_sheet
from ..core.sml.tag_output import clean_tag_output
from ..core.sml.tasks import (
    TASK_BY_NAME,
    canonicalize_task_name,
    get_h3_mode,
    get_h3_sequence_system_prompt,
    get_h3_story_system_prompt,
    get_system_prompt,
    get_task_names,
    is_h3_scene_task,
    push_system_prompt_override,
    reset_system_prompt_override,
    resolve_h3_input_mode,
)
from ..core.sml.yue2 import resolve_source as resolve_yue2_source

_LOG_PREFIX = "SmartLLM Loader"

# Transformers family → generate_transformers model_family param
_FAMILY_TF_MAP = {
    "Qwen": "QwenVL",
    "Mistral": "Mistral3",
    "LLM (Text-Only)": "LLM",
    "LLaVA": "LLaVA",
    "VLM": "LLaVA",
}

# Docker backends (need temp image files for vision)
_DOCKER_BACKENDS = {"vllm", "sglang", "ollama", "llamacpp"}

from ..core.sml.prompt_flow import user_message, with_prompt_flow
from ..core.sml.task_library import (
    get_task,
    handler,
    task_references,
    task_scope,
    validate_plan,
)

_H3_REQUIRED_FIELDS = (
    "integrated_multimodal_description",
    "overall_soundscape",
    "non_diegetic_music",
)
_H3_FIELD_PATTERN = re.compile(
    r"(?im)^[ \t]*(integrated_multimodal_description|overall_soundscape|"
    r"non_diegetic_music):[ \t]*"
)


def _should_use_h3_story_mode(task_name, user_prompt, system_prompt):
    return (
        is_h3_scene_task(task_name)
        and not str(user_prompt or "").strip()
        and not str(system_prompt or "").strip()
    )


# ============================================================================
# Image Utilities
# ============================================================================


def _flatten_image_frames(input_image):
    # Preserve the encounter order of individual ComfyUI IMAGE frames.
    frames = []

    def _collect(item):
        if isinstance(item, (list, tuple)):
            for child in item:
                _collect(child)
        elif isinstance(item, torch.Tensor):
            if item.dim() == 3:
                frames.append(item)
            elif item.dim() == 4:
                frames.extend(item[index] for index in range(item.shape[0]))
            else:
                raise ValueError(
                    "MiniMax H3 reference images must be 3D images or 4D batches."
                )
        elif item is not None:
            raise ValueError("MiniMax H3 reference images must be ComfyUI IMAGE tensors.")

    _collect(input_image)
    return frames


def _prepare_h3_reference_group(task_name, images):
    # Treat all H3 image inputs as one ordered keyframe group, not mapped runs.
    mode = get_h3_mode(task_name)
    if mode is None:
        return None, 0, None

    frames = _flatten_image_frames(images)
    image_count = len(frames)
    resolved_mode = resolve_h3_input_mode(task_name, image_count)
    if not frames:
        return None, image_count, resolved_mode

    try:
        grouped = torch.stack(frames, dim=0)
    except RuntimeError as error:
        raise ValueError(
            "MiniMax H3 reference images must have matching dimensions so their "
            "first-to-last order can be preserved."
        ) from error
    return grouped, image_count, resolved_mode


def _image_frame_count(input_image) -> int:
    if input_image is None:
        return 0
    if isinstance(input_image, (list, tuple)):
        return sum(_image_frame_count(item) for item in input_image)
    if isinstance(input_image, torch.Tensor):
        if input_image.dim() == 3:
            return 1
        if input_image.dim() == 4:
            return int(input_image.shape[0])
    return 1


def _generation_frame_count(task_name: str, requested: int, image_count: int) -> int:
    # frame_count is a video sampling control, never permission to drop an H3
    # endpoint. Non-H3 behavior remains unchanged.
    if get_h3_mode(task_name) is not None:
        return max(requested, image_count)
    return requested


def _align_execution_inputs(user_prompts, flat_images):
    num_runs = max(len(user_prompts), len(flat_images))
    prompts_aligned = [
        user_prompts[index if index < len(user_prompts) else -1]
        for index in range(num_runs)
    ]
    if not flat_images:
        images_aligned = [None] * num_runs
    elif len(flat_images) == 1:
        images_aligned = [flat_images[0]] * num_runs
    else:
        images_aligned = [
            flat_images[index if index < len(flat_images) else -1]
            for index in range(num_runs)
        ]
    return prompts_aligned, images_aligned


def _get_temp_image_path(suffix: str = ".jpg") -> str:
    # Temp file in ComfyUI/temp (cleaned on restart).
    import folder_paths  # type: ignore

    temp_dir = folder_paths.get_temp_directory()
    return os.path.join(temp_dir, f"smartllm_temp_{uuid.uuid4().hex}{suffix}")


def _tensor_to_temp_jpegs(input_image, max_pixels: int = 0, frame_count: int = 0):
    # Convert ComfyUI image tensor [B,H,W,C] or list of tensors to temp JPEG files.
    # When frame_count > 0 and the batch exceeds it, keep the LAST frame_count
    # frames (preserves the most recent context for chained / video workflows).
    # Returns (image_paths, original_size, resized_size).
    from ..core.sml.vlm_detection import smart_resize_for_vlm, tensor_to_pil

    image_paths = []
    original_size = None
    resized_size = None

    def _process(frame):
        nonlocal original_size, resized_size
        img = tensor_to_pil(frame)
        if img is None:
            raise ValueError("Failed to convert image tensor to PIL Image")
        if original_size is None:
            original_size = (img.width, img.height)
        if max_pixels > 0:
            img, _ = smart_resize_for_vlm(img, max_pixels=max_pixels)
        if resized_size is None:
            resized_size = (img.width, img.height)
        path = _get_temp_image_path()
        img.save(path, "JPEG", quality=95)
        image_paths.append(path)

    # Flatten any combination of list, tuple, or batched tensors to a list of individual 3D tensors
    flat_frames = []
    if isinstance(input_image, (list, tuple)):
        for item in input_image:
            if isinstance(item, torch.Tensor):
                if item.dim() == 3:
                    flat_frames.append(item)
                elif item.dim() == 4:
                    for j in range(item.shape[0]):
                        flat_frames.append(item[j])
    elif isinstance(input_image, torch.Tensor):
        if input_image.dim() == 3:
            flat_frames.append(input_image)
        elif input_image.dim() == 4:
            for j in range(input_image.shape[0]):
                flat_frames.append(input_image[j])

    if flat_frames:
        total = len(flat_frames)
        start = max(0, total - frame_count) if frame_count and frame_count > 0 else 0
        for i in range(start, total):
            _process(flat_frames[i])

    return (
        image_paths,
        original_size or (0, 0),
        resized_size or original_size or (0, 0),
    )


def _cleanup_temp_files(paths):
    if paths:
        for p in paths:
            try:
                os.remove(p)
            except Exception:
                pass


# ============================================================================
# Prompt Building
# ============================================================================


def _build_vlm_prompt(task_name, user_prompt, input_image, *, family="Qwen"):
    task = get_task(task_name)
    if task is None:
        raise ValueError(f"Task is missing: {task_name}")
    logical_count = sequence_frame_count.get()
    if get_h3_mode(task_name) is not None:
        resolve_h3_input_mode(task_name, logical_count or _image_frame_count(input_image), frame_sequence=sequence_request.get())
    is_text_only = input_image is None
    if task.needs_image and is_text_only and logical_count is None:
        raise ValueError(f"{task.name} requires images or disk frames.")
    return get_system_prompt(task_name), user_prompt or "", is_text_only


def _h3_has_opening_text(visual):
    opening = visual.removeprefix("[Shot 1]")
    return bool(re.split(r"\[\s*shot\s+\d+\s*\]", opening, maxsplit=1, flags=re.IGNORECASE)[0].strip())


def _h3_output_contract_issue(task_name, output, image_count, *, story_mode=False):
    # Return a content-safe diagnostic when an H3 response is incomplete.
    if get_h3_mode(task_name) is None and handler(task_name) != "h3_story":
        return None

    text = str(output or "").strip()
    if not text:
        return "empty response"

    matches = list(_H3_FIELD_PATTERN.finditer(text))
    labels = tuple(match.group(1).lower() for match in matches)
    missing = [label for label in _H3_REQUIRED_FIELDS if label not in labels]
    if missing:
        return f"missing required field(s): {', '.join(missing)}"
    if labels != _H3_REQUIRED_FIELDS:
        return "required fields are duplicated or out of order"

    bodies = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        bodies.append(text[match.end() : end].strip())
    empty = [
        label
        for label, body in zip(_H3_REQUIRED_FIELDS, bodies, strict=True)
        if not body
    ]
    if empty:
        return f"empty required field(s): {', '.join(empty)}"
    if not bodies[0].startswith("[Shot 1]"):
        return "integrated_multimodal_description must begin with [Shot 1]"
    if not _h3_has_opening_text(bodies[0]):
        return "the opening [Shot 1] needs a visual description"

    resolve_h3_input_mode(task_name, image_count, frame_sequence=sequence_request.get())
    first_line = text.splitlines()[0].strip()
    if not first_line.lower().startswith("integrated_multimodal_description:"):
        return "H3 output must begin with integrated_multimodal_description"
    if story_mode:
        music = bodies[2].strip().casefold().rstrip(".! ")
        if music in {
            "n/a",
            "na",
            "none",
            "no music",
            "no background music",
            "silence",
        }:
            return "non_diegetic_music must describe background music in story mode"
    return None


def _h3_recovery_system_prompt(task_name, image_count):
    resolve_h3_input_mode(task_name, image_count, frame_sequence=sequence_request.get())
    opening = "Begin immediately with integrated_multimodal_description: [Shot 1]"

    base = get_system_prompt(task_name).rstrip()
    recovery = (
        "FORMAT RECOVERY (highest priority): Generate the complete response again "
        "from the beginning. "
        f"{opening}. Finish the full visible action or shot timeline before writing "
        "overall_soundscape, then finish non_diegetic_music. Return all three fields "
        "exactly once and in that order. Never begin with overall_soundscape or "
        "non_diegetic_music, and never return audio fields without the complete "
        "integrated_multimodal_description."
    )
    return f"{base}\n\n{recovery}" if base else recovery


def _h3_field_bodies(output):
    text = str(output or "").strip()
    matches = list(_H3_FIELD_PATTERN.finditer(text))
    bodies = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        label = match.group(1).lower()
        body = text[match.end() : end].strip()
        if body and label not in bodies:
            bodies[label] = body
    return bodies


def _normalize_h3_output(task_name, output, image_count):
    # Reference-image placement is transport metadata, not part of the motion
    # prompt. Drop any leading preamble from older/custom prompts or model output.
    text = str(output or "").strip()
    is_story = handler(task_name) == "h3_story"
    if not is_story and get_h3_mode(task_name) is None:
        return text
    resolve_h3_input_mode(task_name, image_count, frame_sequence=sequence_request.get())
    visual_label = _H3_REQUIRED_FIELDS[0]
    first_field = _H3_FIELD_PATTERN.search(text)
    if first_field and first_field.group(1).lower() == visual_label:
        text = text[first_field.start():].lstrip()
    elif text.startswith("[Shot 1]"):
        text = f"{visual_label}: {text}"
    elif not is_story:
        return text
    if is_story:
        fields = _h3_field_bodies(text)
        if len(_H3_FIELD_PATTERN.findall(text)) == len(_H3_REQUIRED_FIELDS) and len(fields) == len(_H3_REQUIRED_FIELDS):
            fields[visual_label] = story_visual(fields[visual_label])
            return "\n\n".join(f"{label}: {fields[label]}" for label in _H3_REQUIRED_FIELDS)
        return text
    return _H3_FIELD_PATTERN.sub(lambda match: match[0].lower(), text)


def _h3_fallback_output(
    task_name,
    user_prompt,
    image_count,
    *model_outputs,
    story_mode=False,
):
    # Build a valid, conservative prompt when the model omits required fields
    # twice. Prefer any usable generated field, but always retain the requested
    # action instead of failing the whole ComfyUI execution.
    resolve_h3_input_mode(task_name, image_count, frame_sequence=sequence_request.get())
    candidates = [_h3_field_bodies(output) for output in model_outputs]

    def _first_body(label):
        return next(
            (fields[label] for fields in candidates if fields.get(label)),
            None,
        )

    integrated = ""
    for fields in candidates:
        visual = fields.get(_H3_REQUIRED_FIELDS[0], "")
        if handler(task_name) == "h3_story" or not _h3_has_opening_text(visual):
            visual = story_visual(visual)
        if visual:
            integrated = visual
            break
    if integrated:
        if not integrated.startswith("[Shot 1]"):
            integrated = f"[Shot 1] {integrated}"
    else:
        action = re.sub(r"\s+", " ", str(user_prompt or "")).strip()
        if not action:
            if sequence_request.get() and image_count:
                action = "The scene follows the visible poses and changes in the supplied ordered frames."
            elif story_mode and image_count == 0:
                action = (
                    "An original traveler enters a rain-swept station, discovers a "
                    "forgotten letter beneath a bench, and looks toward the departing "
                    "train as its final carriage disappears into the night."
                )
            elif story_mode and image_count == 2:
                action = (
                    "The depicted subjects and environment move through a natural "
                    "story progression from the first composition into the final "
                    "composition."
                )
            elif image_count:
                action = (
                    "The visible subject maintains the depicted scene while breathing, "
                    "blinking, and making a subtle natural posture shift."
                )
            else:
                action = "The requested scene unfolds as one continuous visible action."
        integrated = f"[Shot 1] {action}"

    soundscape = _first_body("overall_soundscape")
    if story_mode and (
        not soundscape or soundscape.strip().casefold() in {"n/a", "na"}
    ):
        soundscape = "Scene-appropriate ambience and synchronized action sounds."
    music = _first_body("non_diegetic_music")
    if story_mode and (
        not music
        or music.strip().casefold().rstrip(".! ")
        in {"n/a", "na", "none", "no music", "no background music", "silence"}
    ):
        music = "An original cinematic score shaped to the scene's mood and pacing."

    fields = [
        f"integrated_multimodal_description: {integrated}",
        f"overall_soundscape: {soundscape or 'N/A'}",
        f"non_diegetic_music: {music or 'N/A'}",
    ]
    return "\n\n".join(fields)


# ============================================================================
# Backend Generation Dispatch
# ============================================================================


@with_prompt_flow
@cancellable
def _dispatch_generate(
    instance,
    *,
    prompt,
    input_image=None,
    is_text_only_task=False,
    max_tokens,
    temperature,
    top_p,
    top_k,
    seed,
    repetition_penalty=1.0,
    num_beams=1,
    do_sample=True,
    model_family="",
    task_name="",
    context_size=8192,
    frame_count=1,
    llm_mode=None,
    use_few_shot=True,
    min_p=0.0,
    mirostat=0,
    mirostat_eta=0.1,
    mirostat_tau=5.0,
    repeat_last_n=64,
    stop_sequences=None,
    system_prompt=None,
    enable_thinking=False,
):
    # Route generation to the correct backend.
    # Returns (result, raw_output, data, original_size, resized_size).
    music_source = active_source.get()
    if handler(task_name) in {'music3', 'yue2'} and music_source is not None and music_source.mode == 'convert':
        llm_mode = music_source.training_key
    is_vision = input_image is not None and not is_text_only_task
    vision_task = task_name if is_vision and not llm_mode else None
    image_paths = None
    original_size = resized_size = None
    raw_output = None
    data = {}

    try:
        if getattr(instance, "is_comfyui", False):
            from ..core.sml.backend_comfyui import generate_comfyui

            effective_image = input_image if is_vision else None
            if effective_image is not None and effective_image.ndim == 4 and frame_count > 0:
                effective_image = effective_image[-frame_count:]
            result, raw_output = generate_comfyui(
                instance, prompt=prompt, image=effective_image, task_name=task_name,
                llm_mode=llm_mode, system_prompt=system_prompt, use_few_shot=use_few_shot,
                max_tokens=max_tokens, do_sample=do_sample, temperature=temperature,
                top_k=top_k, top_p=top_p, min_p=min_p,
                repetition_penalty=repetition_penalty, seed=seed,
                stop_sequences=stop_sequences,
                enable_thinking=enable_thinking,
            )
        # ── Docker / OpenAI-compatible backends ──
        elif hasattr(instance, "is_vllm") and instance.is_vllm:
            native = hasattr(instance, "is_vllm_native") and instance.is_vllm_native
            if native:
                from ..core.sml.backend_vllm_native import generate_vllm
            else:
                from ..core.sml.backend_vllm_docker import generate_vllm
            if is_vision:
                from ..core.sml.vlm_detection import get_max_pixels_for_model_type

                image_paths, original_size, resized_size = _tensor_to_temp_jpegs(
                    input_image,
                    max_pixels=get_max_pixels_for_model_type(
                        getattr(instance, "model_type", None)
                    ),
                    frame_count=frame_count,
                )
            kw = dict(
                smart_lm_instance=instance,
                prompt=prompt,
                image_paths=image_paths,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                repetition_penalty=repetition_penalty,
                use_few_shot=use_few_shot,
                min_p=min_p,
                stop_sequences=stop_sequences,
                system_prompt=system_prompt,
                enable_thinking=enable_thinking,
            )
            if vision_task:
                kw["vision_task"] = vision_task
            if llm_mode:
                kw["llm_mode"] = llm_mode
            gen = generate_vllm(**kw)
            result, raw_output = gen if isinstance(gen, tuple) else (gen, None)

        elif hasattr(instance, "is_sglang") and instance.is_sglang:
            from ..core.sml.backend_sglang_docker import generate_sglang

            if is_vision:
                from ..core.sml.vlm_detection import get_max_pixels_for_model_type

                image_paths, original_size, resized_size = _tensor_to_temp_jpegs(
                    input_image,
                    max_pixels=get_max_pixels_for_model_type(
                        getattr(instance, "model_type", None)
                    ),
                    frame_count=frame_count,
                )
            kw = dict(
                smart_lm_instance=instance,
                prompt=prompt,
                image_paths=image_paths,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                repetition_penalty=repetition_penalty,
                use_few_shot=use_few_shot,
                min_p=min_p,
                stop_sequences=stop_sequences,
                system_prompt=system_prompt,
                enable_thinking=enable_thinking,
            )
            if vision_task:
                kw["vision_task"] = vision_task
            if llm_mode:
                kw["llm_mode"] = llm_mode
            gen = generate_sglang(**kw)
            result, raw_output = gen if isinstance(gen, tuple) else (gen, None)

        elif hasattr(instance, "is_ollama") and instance.is_ollama:
            from ..core.sml.backend_ollama_docker import generate_ollama

            if is_vision:
                from ..core.sml.vlm_detection import get_max_pixels_for_model_type

                image_paths, original_size, resized_size = _tensor_to_temp_jpegs(
                    input_image,
                    max_pixels=get_max_pixels_for_model_type(
                        getattr(instance, "model_type", None)
                    ),
                    frame_count=frame_count,
                )
            kw = dict(
                smart_lm_instance=instance,
                prompt=prompt,
                image_paths=image_paths,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                repetition_penalty=repetition_penalty,
                use_few_shot=use_few_shot,
                min_p=min_p,
                mirostat=mirostat,
                mirostat_eta=mirostat_eta,
                mirostat_tau=mirostat_tau,
                repeat_last_n=repeat_last_n,
                stop_sequences=stop_sequences,
                system_prompt=system_prompt,
                enable_thinking=enable_thinking,
            )
            if vision_task:
                kw["vision_task"] = vision_task
            if llm_mode:
                kw["llm_mode"] = llm_mode
            result, raw_output = generate_ollama(**kw)

        elif hasattr(instance, "is_llamacpp_docker") and instance.is_llamacpp_docker:
            from ..core.sml.backend_llamacpp_docker import generate_llamacpp

            if is_vision:
                from ..core.sml.vlm_detection import get_max_pixels_for_model_type

                image_paths, original_size, resized_size = _tensor_to_temp_jpegs(
                    input_image,
                    max_pixels=get_max_pixels_for_model_type(
                        getattr(instance, "model_type", None)
                    ),
                    frame_count=frame_count,
                )
            kw = dict(
                smart_lm_instance=instance,
                prompt=prompt,
                image_paths=image_paths,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                repetition_penalty=repetition_penalty,
                use_few_shot=use_few_shot,
                min_p=min_p,
                mirostat=mirostat,
                mirostat_eta=mirostat_eta,
                mirostat_tau=mirostat_tau,
                repeat_last_n=repeat_last_n,
                stop_sequences=stop_sequences,
                system_prompt=system_prompt,
                enable_thinking=enable_thinking,
            )
            if vision_task:
                kw["vision_task"] = vision_task
            if llm_mode:
                kw["llm_mode"] = llm_mode
            result, raw_output = generate_llamacpp(**kw)

        # ── Local backends ──
        elif instance.is_gguf:
            from ..core.sml.backend_gguf import generate_gguf

            effective_image = input_image if is_vision else None
            is_text_family = model_family in ("LLM (Text-Only)",)
            kw = dict(
                smart_lm_instance=instance,
                model_type="text" if is_text_family else "vision",
                image=effective_image,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                repetition_penalty=repetition_penalty,
                use_few_shot=use_few_shot,
                min_p=min_p,
                mirostat=mirostat,
                mirostat_eta=mirostat_eta,
                mirostat_tau=mirostat_tau,
                repeat_last_n=repeat_last_n,
                stop_sequences=stop_sequences,
                system_prompt=system_prompt,
            )
            if not is_text_family:
                kw["frame_count"] = frame_count
            if vision_task:
                kw["vision_task"] = vision_task
            if llm_mode:
                kw["llm_mode"] = llm_mode
            result = generate_gguf(**kw)

        else:
            # Transformers
            from ..core.sml.backend_transformers import generate_transformers

            effective_image = input_image if is_vision else None
            tf_family = _FAMILY_TF_MAP.get(model_family, "LLM")
            kw = dict(
                smart_lm_instance=instance,
                model_family=tf_family,
                image=effective_image,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                repetition_penalty=repetition_penalty,
                context_size=context_size,
                use_few_shot=use_few_shot,
                system_prompt=system_prompt,
                enable_thinking=enable_thinking,
            )
            if is_vision:
                kw["num_beams"] = num_beams
                kw["do_sample"] = do_sample
                kw["frame_count"] = frame_count
            if vision_task:
                kw["vision_task"] = vision_task
            if llm_mode:
                kw["llm_mode"] = llm_mode
                kw["instruction_template"] = ""
            result, data = generate_transformers(**kw)
            raw_output = data.get("raw_output", result) if data else result
    finally:
        _cleanup_temp_files(image_paths)

    return result, raw_output, data, original_size, resized_size


# ============================================================================
# Per-Family Generation Router
# ============================================================================


def _generate_for_family(
    *,
    model_family,
    instance,
    task_name,
    user_prompt,
    input_image,
    max_tokens,
    temperature,
    top_p,
    top_k,
    num_beams,
    do_sample,
    seed,
    repetition_penalty,
    context_size,
    frame_count,
    use_few_shot=True,
    min_p=0.0,
    mirostat=0,
    mirostat_eta=0.1,
    mirostat_tau=5.0,
    repeat_last_n=64,
    stop_sequences=None,
    enable_thinking=False,
):
    # Dispatch to correct generation path based on model family.
    # Returns (result, data).
    result = ""
    data = {}

    if model_family == "Florence":
        from ..core.sml.backend_transformers import generate_transformers

        # Florence uses florence_id as prompt token
        task_obj = TASK_BY_NAME.get(task_name)
        if not task_obj or not task_obj.florence_id:
            raise ValueError(
                f"Task '{task_name}' is not supported by Florence-2 (no florence_id mapping)"
            )
        florence_prompt = task_obj.florence_id

        # Florence text input: use user_prompt for detection-like tasks
        florence_text = user_message(task_obj, user_prompt) if task_obj.definition["input"]["text"] != "none" else ""

        if (
            input_image is not None
            and input_image.dim() == 4
            and input_image.shape[0] > 1
        ):
            log.warning(
                "Florence-2",
                f"Video not supported ({input_image.shape[0]} frames), using first frame only",
                notify=True,
            )

        result, data = generate_transformers(
            smart_lm_instance=instance,
            model_family="Florence2",
            image=input_image,
            prompt=florence_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            num_beams=num_beams,
            do_sample=do_sample,
            seed=seed,
            repetition_penalty=repetition_penalty,
            text_input=florence_text,
            context_size=context_size,
            convert_to_bboxes=False,
        )

    elif model_family in ("Qwen", "Mistral", "LLaVA", "VLM"):
        sys_prompt, user_msg, is_text_only = _build_vlm_prompt(
            task_name, user_prompt, input_image, family=model_family
        )

        # For text-only tasks, pass llm_mode for proper few-shot + system prompt handling
        result, raw, data, _, _ = _dispatch_generate(
            instance,
            prompt=user_msg,
            input_image=input_image,
            is_text_only_task=is_text_only,
            system_prompt=sys_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            repetition_penalty=repetition_penalty,
            num_beams=num_beams,
            do_sample=do_sample,
            model_family=model_family,
            task_name=task_name,
            context_size=context_size,
            frame_count=frame_count,
            llm_mode=task_name.lower().replace(" ", "_") if is_text_only else None,
            enable_thinking=enable_thinking,
            use_few_shot=use_few_shot,
            min_p=min_p,
            mirostat=mirostat,
            mirostat_eta=mirostat_eta,
            mirostat_tau=mirostat_tau,
            repeat_last_n=repeat_last_n,
            stop_sequences=stop_sequences,
        )

    elif model_family == "LLM (Text-Only)":
        text_content = user_prompt or ""
        # Allow empty user_prompt when a system prompt is available (wired override
        # via ContextVar OR JSON-defined task system prompt) — the model will
        # respond to the system instruction alone. Required for Direct Chat with
        # connected system_prompt and no user input.
        if not text_content.strip() and not get_system_prompt(task_name):
            raise ValueError(
                "LLM requires a prompt. Use Smart LM Prompt Pipe or type in the loader's Prompt field."
            )

        # Replace underscores for tag conversion tasks
        if handler(task_name) in {'tags_to_text', 'text_to_tags'}:
            text_content = text_content.replace("_", " ")

        llm_mode = task_name.lower().replace(" ", "_")
        # Don't prepend system — backend handles it via llm_mode
        prompt = text_content

        result, raw, data, _, _ = _dispatch_generate(
            instance,
            prompt=prompt,
            input_image=None,
            is_text_only_task=True,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            repetition_penalty=repetition_penalty,
            model_family="LLM (Text-Only)",
            do_sample=do_sample,
            task_name=task_name,
            context_size=context_size,
            llm_mode=llm_mode,
            enable_thinking=enable_thinking,
            use_few_shot=use_few_shot,
            min_p=min_p,
            mirostat=mirostat,
            mirostat_eta=mirostat_eta,
            mirostat_tau=mirostat_tau,
            repeat_last_n=repeat_last_n,
            stop_sequences=stop_sequences,
        )
        if raw is not None and raw != result:
            data = {"raw_output": raw}

    else:
        raise ValueError(f"Unknown model family: {model_family}")

    return result, data


def _generate_with_task_contract(task_name, generate, user_prompt="", previous_task=None, source_prompt=None, *, story_clips=1):
    """Apply output contracts and cleanup to first and chained generations."""
    task_name = canonicalize_task_name(task_name)
    behavior = handler(task_name)
    if behavior == "h3_story":
        def render_clip(request, fallback):
            text, _ = _complete_h3_prompt(task_name, lambda: generate(request), fallback, 0)
            return text

        return write_story(user_prompt, story_clips, generate, render_clip), {}
    if behavior == 'song_lyrics':
        result, data = generate()
        return normalize_lyric_sheet(result), data
    resolver = {'music3': resolve_music3_source, 'yue2': resolve_yue2_source}.get(behavior)
    if task_name in SCENE_TASK_MODES:
        expected = scene_context_ids(user_prompt)
        base = get_system_prompt(task_name)
        contract = (f"\nFor this request the required IDs are scene_id={expected[0]}, window_id={expected[1]}. "
                    "Use complete sentences and state each distinct movement once. When the observed movement "
                    "is described, close the paragraph string, finish the audit fields and close the JSON object.")
        partial = None
        for attempt in range(2):
            token = push_system_prompt_override(base + contract)
            try:
                result, data = generate()
            finally:
                reset_system_prompt_override(token)
            issue = scene_contract_issue(result, expected, task_name, check_content=False)
            if issue is None:
                review_issue = scene_contract_issue(result, expected, task_name)
                return tag_scene_description(result, task_name, review_issue=review_issue), data
            recovered = recover_scene_paragraph(result, expected, task_name, keep_fragment=partial is None)
            if recovered is not None:
                paragraph, looping = recovered
                if looping:
                    return paragraph, data
                partial = paragraph, data
            contract += "\nCorrect this response issue on the next attempt: " + issue + "."
        if partial is not None:
            return partial
        # The downstream collector preserves the final raw response and reports
        # its exact scene/window; never silently drop or relabel a response.
        return tag_scene_description(result, task_name, issue), data
    if resolver is None:
        result, data = generate()
        return clean_tag_output(task_name, result), data
    source = resolver((user_prompt if source_prompt is None else source_prompt) or "", previous_task)
    return generate_song(task_name, source, generate, log)


def _generate_with_h3_recovery(**generation_kwargs):
    # H3 prompts have a machine-readable field contract. Retry one malformed
    # response with a stronger system instruction instead of silently returning
    # an audio-only or otherwise incomplete prompt to the downstream video model.
    story_mode = bool(generation_kwargs.pop("h3_story_mode", False))
    source_prompt = generation_kwargs.pop("source_prompt", None)
    story_clips = generation_kwargs.pop("story_clips", 1)
    task_name = canonicalize_task_name(generation_kwargs["task_name"])
    generation_kwargs["task_name"] = task_name
    if observing.get():
        return _generate_for_family(**generation_kwargs)
    user_prompt = generation_kwargs.get("user_prompt")

    def generate(prompt=user_prompt):
        return _generate_for_family(**{**generation_kwargs, "user_prompt": prompt})

    if get_h3_mode(task_name) is None:
        return _generate_with_task_contract(
            task_name, generate, user_prompt=user_prompt, source_prompt=source_prompt, story_clips=story_clips,
        )

    image_count = sequence_frame_count.get() or _image_frame_count(generation_kwargs.get("input_image"))
    prompt_token = None
    if sequence_request.get() and image_count:
        story_mode = False
        prompt_token = push_system_prompt_override(get_h3_sequence_system_prompt(
            task_name, image_count, synthesis=generation_kwargs.get("input_image") is None,
        ))
    elif story_mode:
        prompt_token = push_system_prompt_override(get_h3_story_system_prompt(task_name))
    try:
        return _complete_h3_prompt(task_name, generate, user_prompt, image_count, story_mode=story_mode)
    finally:
        if prompt_token is not None:
            reset_system_prompt_override(prompt_token)


def _complete_h3_prompt(task_name, generate, fallback_prompt, image_count, *, story_mode=False):
    initial_result, data = generate()
    initial_result = _normalize_h3_output(task_name, initial_result, image_count)
    issue = _h3_output_contract_issue(task_name, initial_result, image_count, story_mode=story_mode)
    if issue is None:
        return initial_result, data

    log.warning(_LOG_PREFIX, f"Incomplete MiniMax H3 output ({issue}); retrying once")
    recovery_token = push_system_prompt_override(_h3_recovery_system_prompt(task_name, image_count))
    try:
        result, data = generate()
        result = _normalize_h3_output(task_name, result, image_count)
    finally:
        reset_system_prompt_override(recovery_token)

    issue = _h3_output_contract_issue(task_name, result, image_count, story_mode=story_mode)
    if issue is None:
        return result, data

    log.warning(_LOG_PREFIX, f"MiniMax H3 corrective retry remained incomplete ({issue}); "
                "returning a structured fallback", notify=True)
    result = _h3_fallback_output(task_name, fallback_prompt, image_count, result, initial_result, story_mode=story_mode)
    return result, {**(data if isinstance(data, dict) else {}), "h3_format_fallback": True}


def _write_video_clips(task, count, guidance, source_result, image_count, frame_sequence, generation):
    """Compose the final clip list once, using the selected task's source-grounded result."""
    brief = (
        (f"User direction:\n{guidance}\n\n" if guidance else "")
        + f"Source scene:\n{source_result}\n\n"
        "Use the user's requested events as the arc. When asked to invent a story, give the subject "
        "a cause, a visible action and an outcome grounded in the source. Carry distinctive source details "
        "into the action, honoring any requested changes or exclusions. For an observational request, "
        "distribute the observed actions in order. Preserve source cuts and explicit reference endpoints."
    )

    def generate(request, *, apply_task_template=True):
        result, _, data, _, _ = _dispatch_generate(
            **generation, task_name=task.id, llm_mode=task.id, prompt=request, is_text_only_task=True,
            apply_task_template=apply_task_template,
        )
        return result, data

    def render(request, fallback):
        if task.output == "h3":
            text, _ = _complete_h3_prompt(task.id, partial(generate, request), fallback, image_count)
            return text
        return write_video_paragraph(task, request, generate)

    # Original images were read and validated by the source task. The writer works
    # from that result, including endpoint order, even after a multi-window analysis.
    instruction = (
        "\n\nCLIP WRITING: Use the source scene as the visual reference for the whole series. "
        "No new images are attached. Use the opening reference at the start of the series and reach any "
        "specified final reference in its last clip. Write only the assigned beat in this task's "
        "usual output format and language. Open at the preceding ending position and show the new action "
        "completing on screen. The previous action is over. Avoid replaying it or copying its opening sentence. "
        "An internal shot is part of the current clip. Omit clip numbers, planning notes and meta-commentary."
    )
    token = push_system_prompt_override(get_system_prompt(task.id) + instruction)
    try:
        with sequence_context(frame_sequence, image_count):
            return write_story(brief, count, partial(generate, apply_task_template=False), render, task_name=task.name)
    finally:
        reset_system_prompt_override(token)


# ============================================================================
# Multi-Task Chaining
# ============================================================================


def _run_multi_task_chain(
    *,
    tasks_to_run,
    first_result,
    first_data,
    instance,
    model_family,
    max_tokens,
    temperature,
    top_p,
    top_k,
    num_beams,
    do_sample,
    seed,
    repetition_penalty,
    context_size,
    frame_count,
    use_few_shot=True,
    min_p=0.0,
    mirostat=0,
    mirostat_eta=0.1,
    mirostat_tau=5.0,
    repeat_last_n=64,
    stop_sequences=None,
    enable_thinking=False,
    direct_system_prompt="",
    story_clips=1,
    original_prompt="",
):
    # Run tasks 2..N sequentially, chaining output → input.
    # Returns (final_result, final_data).

    # Clear GGUF state after first task
    if hasattr(instance, "is_gguf") and instance.is_gguf:
        from ..core.sml.backend_gguf import clear_gguf_state_between_tasks

        clear_gguf_state_between_tasks(instance)

    all_results = [
        {
            "step": 1,
            "task": tasks_to_run[0],
            "result": first_result,
            "data": first_data or None,
        }
    ]
    current_text = first_result

    for idx in range(1, len(tasks_to_run)):
        task_name = canonicalize_task_name(tasks_to_run[idx])
        log.info(
            _LOG_PREFIX, f"Multi-task step {idx + 1}/{len(tasks_to_run)}: {task_name}"
        )

        if hasattr(instance, "is_gguf") and instance.is_gguf:
            from ..core.sml.backend_gguf import clear_gguf_state_between_tasks

            clear_gguf_state_between_tasks(instance)

        # Let tasks with a required source explain an empty result from the previous step.
        requires_source = handler(task_name) == "h3_story" or (
            handler(task_name) in {'music3', 'yue2'}
            and handler(tasks_to_run[idx - 1]) == 'song_lyrics'
        )
        if (not current_text or not current_text.strip()) and not requires_source:
            log.warning(_LOG_PREFIX, f"Task {idx} returned empty, stopping chain", notify=True)
            break

        chained_llm_mode = task_name.lower().replace(" ", "_")

        # Don't prepend system — backend handles system + few-shot via llm_mode
        prompt = video_chain_prompt(original_prompt, current_text) if get_task(task_name).story_clip_format else current_text

        dispatch_kwargs = {
            "prompt": prompt,
            "system_prompt": direct_system_prompt if handler(task_name) == "direct_chat" and direct_system_prompt.strip() else None,
            "input_image": None,
            "is_text_only_task": True,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "seed": seed,
            "repetition_penalty": repetition_penalty,
            "num_beams": num_beams,
            "do_sample": do_sample,
            "model_family": model_family,
            "task_name": task_name,
            "context_size": context_size,
            "frame_count": frame_count,
            "llm_mode": chained_llm_mode,
            "enable_thinking": enable_thinking,
            "use_few_shot": use_few_shot,
            "min_p": min_p,
            "mirostat": mirostat,
            "mirostat_eta": mirostat_eta,
            "mirostat_tau": mirostat_tau,
            "repeat_last_n": repeat_last_n,
            "stop_sequences": stop_sequences,
        }

        def generate_stage(prompt=prompt, dispatch_kwargs=dispatch_kwargs):
            result, _, data, _, _ = _dispatch_generate(instance, **{**dispatch_kwargs, "prompt": prompt})
            return result, data

        task_result, task_data = _generate_with_task_contract(
            task_name, generate_stage, user_prompt=prompt,
            previous_task=canonicalize_task_name(tasks_to_run[idx - 1]), story_clips=story_clips,
        )

        all_results.append(
            {
                "step": idx + 1,
                "task": task_name,
                "result": task_result,
                "data": task_data or None,
            }
        )
        current_text = task_result

    data = {
        "multi_task": True,
        "task_count": len(all_results),
        "tasks": all_results,
        "final_result": current_text,
    }
    log.info(_LOG_PREFIX, f"Multi-task complete: {len(all_results)} tasks")
    return current_text, data


# ============================================================================
# WD14 Tagger Fast-Path
# ============================================================================


def _execute_wd14(
    *,
    repo_id,
    revision,
    expected_sha256,
    device,
    images,
    threshold,
    char_threshold,
    replace_underscore,
    keep_model_loaded,
    node_id=None,
    initial_title=None,
    max_image_side=0,
    frame_source=None,
):
    # WD14 tagger — completely separate from LLM pipeline.
    import comfy.utils  # type: ignore
    import numpy as np  # type: ignore
    from PIL import Image

    from ..core.sml.backend_wd14 import load_wd14_model, tag_image, unload_wd14_model

    if images is None and frame_source is None:
        raise ValueError("WD14 Tagger requires images or frame_source")

    # Model name = last part of repo_id (e.g. "SmilingWolf/wd-swinv2-tagger-v3" → "wd-swinv2-tagger-v3")
    wd14_model_name = repo_id.split("/")[-1] if "/" in repo_id else repo_id

    wd14_entry = {
        "backend": "wd14",
        "name": wd14_model_name,
        "repo_id": repo_id,
        "family": "WD14",
        "has_vision": True,
    }
    if revision is not None:
        wd14_entry["revision"] = revision
    if expected_sha256 is not None:
        wd14_entry["expected_sha256"] = expected_sha256
    download_registered_model(wd14_entry, log_prefix=_LOG_PREFIX)

    if not keep_model_loaded:
        register_execution_cleanup(unload_wd14_model)

    session, tags_data = load_wd14_model(wd14_model_name, device=device)

    if max_image_side:
        required_side = session.get_inputs()[0].shape[1]
        if isinstance(required_side, int) and max_image_side < required_side:
            raise ValueError(f"WD14 requires {required_side}px input; increase Longest side or use 0")
    if frame_source is not None:
        images = materialize_source(frame_source, None, max_image_side)

    # Flatten/normalize images list for processing
    flat_list = []

    def _process(item):
        if isinstance(item, (list, tuple)):
            for sub in item:
                _process(sub)
        elif isinstance(item, torch.Tensor):
            if item.dim() == 4:
                for i in range(item.shape[0]):
                    flat_list.append(item[i : i + 1, ...])
            elif item.dim() == 3:
                flat_list.append(item.unsqueeze(0))
        elif item is not None:
            flat_list.append(item)

    _process(images)

    def update_title(sub_status: str):
        if node_id is not None:
            try:
                from server import PromptServer

                PromptServer.instance.send_sync(
                    "smartllm-nova/update_node_title",
                    {"node_id": node_id, "title": sub_status},
                )
            except Exception:
                pass

    def restore_title():
        if node_id is not None:
            try:
                from server import PromptServer

                PromptServer.instance.send_sync(
                    "smartllm-nova/update_node_title",
                    {"node_id": node_id, "title": initial_title},
                )
            except Exception:
                pass

    results = []
    pbar = comfy.utils.ProgressBar(len(flat_list))

    try:
        for batch_number, image in enumerate(flat_list):
            log.msg(
                _LOG_PREFIX,
                f"Tagging image {batch_number + 1}/{len(flat_list)}",
            )
            if node_id is not None:
                update_title(f"Tagging {batch_number + 1}/{len(flat_list)}")

            if hasattr(image, "shape") and image.ndim == 4 and image.shape[0] == 1:
                image = image.squeeze(0)
            img_np = (image.cpu().numpy() * 255).astype(np.uint8)
            with Image.fromarray(img_np) as pil_img:
                if max_image_side:
                    pil_img.thumbnail((max_image_side, max_image_side), Image.Resampling.LANCZOS)
                tags = tag_image(
                    pil_img,
                    session,
                    tags_data,
                    threshold=threshold,
                    char_threshold=char_threshold,
                    replace_underscore=replace_underscore,
                    trailing_comma=False,
                )
            results.append(tags)
            pbar.update(1)
    finally:
        if initial_title and node_id is not None:
            restore_title()

    return io.NodeOutput(flat_list if frame_source is None else [], results)


# ============================================================================
# Model Cleanup
# ============================================================================


def _cleanup_model(*, loading_method, keep_model_loaded, model_path, instance):
    # Handle Docker auto-stop and model VRAM cleanup.

    if loading_method == "ComfyUI":
        if not keep_model_loaded:
            from ..core.sml.backend_comfyui import release_text_encoder

            release_text_encoder(instance)
        return

    # Docker auto-stop: stop the backing container when Keep Loaded is OFF.
    if not keep_model_loaded:
        if loading_method == "vLLM (Docker)":
            from ..core.sml import backend_vllm_docker

            backend_vllm_docker.stop_vllm_container()
        elif loading_method == "SGLang (Docker)" or (
            hasattr(instance, "is_sglang") and instance.is_sglang
        ):
            from ..core.sml import backend_sglang_docker

            backend_sglang_docker.stop_sglang_container()
        elif loading_method == "Ollama (Docker)":
            from ..core.sml import backend_ollama_docker

            backend_ollama_docker.stop_ollama_container()
        elif loading_method == "llama.cpp (Docker)":
            from ..core.sml import backend_llamacpp_docker

            backend_llamacpp_docker.stop_llamacpp_container(
                getattr(instance, "llamacpp_container_name", None)
            )

    if keep_model_loaded:
        return

    is_gguf = loading_method == "GGUF (llama-cpp-python)"
    is_transformers = loading_method.lower() == "transformers"
    is_vllm_native = loading_method == "vLLM (Native)"

    if is_vllm_native:
        from ..core.sml import backend_vllm_native

        backend_vllm_native.unload_vllm(instance, model_path)

    if is_gguf:
        from ..core.sml.backend_gguf import cleanup_chat_handler_vision
        from ..core.sml.model_cache import clear_gguf_cache, is_gguf_cache_empty

        if not is_gguf_cache_empty():
            clear_gguf_cache()
        else:
            actual = instance.model if hasattr(instance, "model") else instance
            if actual is not None:
                for attr in (
                    "_smartllm_chat_handler",
                    "_sml_chat_handler",
                    "_eclipse_chat_handler",
                    "chat_handler",
                ):
                    handler = getattr(actual, attr, None)
                    if handler is not None:
                        cleanup_chat_handler_vision(handler)
                        setattr(actual, attr, None)
                if hasattr(actual, "close") and callable(actual.close):
                    actual.close()
        if hasattr(instance, "model"):
            instance.model = None
        if hasattr(instance, "chat_handler_ref"):
            instance.chat_handler_ref = None

    if is_transformers:
        from ..core.sml.model_cache import (
            clear_transformers_cache,
            is_transformers_cache_empty,
        )

        if not is_transformers_cache_empty():
            clear_transformers_cache()
        else:
            actual = instance.model if hasattr(instance, "model") else instance
            if actual is not None:
                if hasattr(actual, "eval"):
                    actual.eval()
                if hasattr(actual, "zero_grad"):
                    try:
                        actual.zero_grad(set_to_none=True)
                    except Exception:
                        pass
        if hasattr(instance, "model"):
            instance.model = None
        if hasattr(instance, "processor"):
            instance.processor = None

    for _ in range(3):
        gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


# ============================================================================
# Node Class
# ============================================================================


class RvLoader_SmartModelLoader_LM(SmartLLMPanel, io.ComfyNode):
    PANEL_KIND = "loader"

    @classmethod
    def _engine_schema(cls):
        models = get_model_list()
        defaults = load_defaults()

        # Task list — full superset for schema validation (JS filters at runtime)
        task_names = get_task_names(has_vision=True, include_all_families=True)
        task_names_none = ["None"] + task_names

        main_fields = settings_fields("loader", models=models, task_names=task_names, defaults=defaults)

        return io.Schema(
            node_id="Smart LM Loader [SmartLLM Nova]",
            display_name="Smart LM Loader",
            search_aliases=["Smart Model Loader", "SmartLML", "LLM", "VLM"],
            category=CATEGORY.MAIN.value + CATEGORY.LOADER.value,
            description="Registry and native ComfyUI text encoder loader with unified model dropdown, "
            "multi-task chaining, and WD14 tagger support.",
            inputs=[
                # ── Model selection ───────────────────────────────────
                main_fields["model"],
                main_fields["quantization"],
                # ── Tasks ─────────────────────────────────────────────
                main_fields["task"],
                io.Combo.Input(
                    "task_2",
                    options=task_names_none,
                    default="None",
                    tooltip="Optional second task in a multi-task chain. Runs in sequence using the output of the first task as context.",
                ),
                io.Combo.Input(
                    "task_3",
                    options=task_names_none,
                    default="None",
                    tooltip="Optional third task in a multi-task chain. Runs in sequence using the output of the second task as context.",
                ),
                io.Combo.Input(
                    "task_4",
                    options=task_names_none,
                    default="None",
                    tooltip="Optional fourth task in a multi-task chain. Runs in sequence using the output of the third task as context.",
                ),
                # ── Prompt / context ──────────────────────────────────
                main_fields["user_prompt"],
                io.Boolean.Input(
                    "merge_user_prompt", default=False, optional=True,
                    tooltip="Append this node's Prompt text as additional guidance after the connected user prompt. Off keeps the connected prompt's normal override. With no connected prompt, use the local text once.",
                ),
                main_fields["context_size"],
                main_fields["max_tokens"],
                io.Combo.Input(
                    "attention_mode",
                    options=["auto", "flash_attention_2", "sdpa", "eager"],
                    default="auto",
                    tooltip="Attention mechanism for Hugging Face Transformers:\n"
                    "• auto: Automatically selects the best available engine\n"
                    "• flash_attention_2: Fastest, uses the least VRAM (requires Ampere/Ada GPU & flash-attn installed)\n"
                    "• sdpa: PyTorch Scaled Dot-Product Attention (good default)\n"
                    "• eager: Traditional PyTorch attention (fallback, uses most VRAM)",
                ),
                # ── Sampling and hardware ─────────────
                io.Combo.Input(
                    "device",
                    options=["auto", "cuda", "cpu", "mps"],
                    default=str(defaults.get("device", "cuda")),
                    tooltip="Hardware device to load the model onto. "
                    "Use 'auto' to prefer CUDA/ROCm and let Florence-2 fall back "
                    "to CPU when native GPU precision cannot safely fit; explicit "
                    "'cuda', 'mps', and 'cpu' selections remain strict.",
                ),
                io.Float.Input(
                    "temperature",
                    default=float(defaults.get("temperature", 0.7)),
                    min=0.1,
                    max=2.0,
                    step=0.1,
                    tooltip="Controls randomness: higher values (e.g. 0.8+) make output more creative/diverse; "
                    "lower values (e.g. 0.2) make it more deterministic and focused.",
                ),
                io.Float.Input(
                    "top_p",
                    default=float(defaults.get("top_p", 0.9)),
                    min=0.1,
                    max=1.0,
                    step=0.05,
                    tooltip="Nucleus sampling: limits generation to the cumulative probability tokens (e.g. 0.9 keeps top 90% likely words). "
                    "Filters out low-probability gibberish.",
                ),
                io.Int.Input(
                    "top_k",
                    default=int(defaults.get("top_k", 50)),
                    min=0,
                    max=1000,
                    step=1,
                    tooltip="Limits generation to the top K most likely next words. "
                    "Lower values (e.g. 40) make output more focused; 0 disables it.",
                ),
                io.Int.Input(
                    "num_beams",
                    default=int(defaults.get("num_beams", 1)),
                    min=1,
                    max=10,
                    step=1,
                    tooltip="Number of parallel paths explored during beam search. "
                    "Values > 1 produce higher quality text but are significantly slower. Set to 1 for standard sampling.",
                ),
                io.Boolean.Input(
                    "do_sample",
                    default=bool(defaults.get("do_sample", True)),
                    tooltip="When enabled, uses probabilistic sampling (temperature, top_p, top_k). "
                    "When disabled, uses greedy decoding (always picking the most likely next word, ignoring temperature).",
                ),
                io.Float.Input(
                    "repetition_penalty",
                    default=float(defaults.get("repetition_penalty", 1.0)),
                    min=1.0,
                    max=2.0,
                    step=0.1,
                    tooltip="Penalizes repeating the same phrases or words. "
                    "Values > 1.0 (e.g. 1.1 or 1.2) help reduce loops and repetitive output.",
                ),
                io.Int.Input(
                    "frame_count",
                    default=int(defaults.get("frame_count", 8)),
                    min=1,
                    max=100,
                    step=1,
                    tooltip="QwenVL only — number of frames to extract and feed to QwenVL when processing video inputs. "
                    "More frames provide more temporal detail but require significantly more VRAM.",
                ),
                io.Boolean.Input(
                    "use_torch_compile",
                    default=bool(defaults.get("use_torch_compile", False)),
                    tooltip="JIT compiles the model using PyTorch 2.x compile. "
                    "Increases initial startup/load time (~1-3 minutes first run) but speeds up subsequent inference runs.",
                ),
                io.Float.Input(
                    "min_p",
                    default=float(defaults.get("min_p", 0.0)),
                    min=0.0,
                    max=1.0,
                    step=0.1,
                    tooltip="Minimum probability threshold relative to the top token. "
                    "For example, min_p=0.05 filters out any token with less than 5% probability of the most likely token. "
                    "Supported: GGUF, Ollama, vLLM, SGLang, llama.cpp.",
                ),
                io.Combo.Input(
                    "mirostat",
                    options=["0 (off)", "1 (Mirostat)", "2 (Mirostat 2.0)"],
                    default=str(defaults.get("mirostat", "0 (off)")),
                    tooltip="Mirostat sampling dynamically adjusts temperature to maintain target text quality/entropy. "
                    "Supported: GGUF, Ollama, llama.cpp.",
                ),
                io.Float.Input(
                    "mirostat_eta",
                    default=float(defaults.get("mirostat_eta", 0.1)),
                    min=0.0,
                    max=1.0,
                    step=0.1,
                    tooltip="Mirostat learning rate (eta). Controls how rapidly the temperature adjusts. Default is 0.1.",
                ),
                io.Float.Input(
                    "mirostat_tau",
                    default=float(defaults.get("mirostat_tau", 5.0)),
                    min=0.0,
                    max=10.0,
                    step=0.1,
                    tooltip="Mirostat target entropy (tau). Controls target complexity/perplexity of generated text. Default is 5.0.",
                ),
                io.Int.Input(
                    "repeat_last_n",
                    default=int(defaults.get("repeat_last_n", 64)),
                    min=-1,
                    max=8192,
                    step=1,
                    tooltip="Lookback window size (number of recent tokens) to evaluate for the repetition penalty. "
                    "Set to -1 to use full context, 0 to disable. Supported: GGUF, Ollama, llama.cpp.",
                ),
                io.String.Input(
                    "stop_sequences",
                    default=str(defaults.get("stop_sequences", "")),
                    tooltip="Custom strings (separated by commas or newlines) that act as stopping triggers. "
                    "The model stops generating immediately when any of these strings are output.",
                ),
                # ── WD14 tagging ──────────
                io.Float.Input(
                    "threshold",
                    default=0.35,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="WD14 Tagger only — minimum confidence threshold (0.0 to 1.0) for general tags (e.g. clothing, background) to be included in the output.",
                ),
                io.Float.Input(
                    "char_threshold",
                    default=0.85,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="WD14 Tagger only — minimum confidence threshold (0.0 to 1.0) for character/IP tags to be included.",
                ),

                io.Boolean.Input(
                    "replace_underscore",
                    default=True,
                    tooltip="WD14 Tagger only — replaces underscores in tags with spaces (e.g. 'blue_eyes' becomes 'blue eyes').",
                ),
                # ── Seed policy is resolved by the panel ──
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=2**64 - 1,
                    step=1,
                    tooltip="Controls generation reproducibility. Use specific values for deterministic output:\n"
                    "• -1: Randomize the seed on every execution\n"
                    "• -2: Increment the seed by 1 after each run\n"
                    "• -3: Decrement the seed by 1 after each run",
                ),
                # ── Mode options ──
                io.Boolean.Input(
                    "memory_cleanup", default=True, label_on="ON", label_off="OFF"
                ),
                io.Boolean.Input(
                    "keep_model_loaded", default=False, label_on="ON", label_off="OFF"
                ),
                io.String.Input("task_sequence", default="", optional=True, tooltip="Ordered task IDs selected in Tasks."),
                io.Int.Input("story_clips", default=1, min=0, step=1, optional=True,
                             tooltip="Number of connected prompts in the selected video task’s format. "
                                     "0 keeps the usual output, or chooses the count automatically for MiniMax H3 Story."),
                io.String.Input("direct_system_prompt", default="", optional=True, multiline=True,
                                tooltip="Local Direct Chat system instructions. Empty uses the task file."),
                io.Boolean.Input(
                    "multi_task_mode", default=False, label_on="ON", label_off="OFF"
                ),
                io.Boolean.Input(
                    "use_advanced",
                    default=True,
                    label_on="ON",
                    label_off="OFF",
                    tooltip="Apply advanced sampling parameters (temperature, top_p, top_k, etc.) to the model request. "
                    "When disabled, safe/conservative defaults are used regardless of widget settings.",
                ),
                io.Boolean.Input(
                    "enable_thinking",
                    default=False,
                    optional=True,
                    tooltip="Request thinking on supported ComfyUI, Ollama, Transformers, vLLM, SGLang and llama.cpp server models. "
                    "The model/template must support switching; this does not add reasoning to other models. Off by default. "
                    "Reasoning shares Max tokens with the final answer, so longer reasoning can need a higher limit. "
                    "Native Qwen description tasks use a short thinking budget. Local llama-cpp-python GGUF has no supported switch. "
                    "Stored in this node without changing global defaults.",
                ),
                io.Boolean.Input(
                    "scene_json", default=False, optional=True,
                    tooltip="Package image-task text as scene JSON in code for Scene Description Collector. "
                    "Off preserves normal output. No additional inference or model JSON instruction. "
                    "H3 uses its visual description and retains the full response for review. "
                    "Use Together for one scene description per frame window and include source appearance on export. "
                    "Existing Scene Motion Analysis / Scene Description tasks keep their structured output. "
                    "Text-only requests are unchanged. Stored only in this node.",
                ),
                io.Boolean.Input("image_grid", default=False, optional=True,
                                 tooltip="Frames: send separate images. Grid: pack chronological frames into labelled contact sheets inside the loader. "
                                 "Grid implies Together without changing its saved setting. Long inputs use independent overlapping windows, then text synthesis. "
                                 "Disk sources and IMAGE batches must represent one scene. VIDEO inputs are sampled and can detect cuts. Frames remains the default."),
                io.Combo.Input("image_handling", options=["individual_images", "frame_sequence", "legacy"],
                               default="individual_images", optional=True,
                               tooltip="One by one: one description per image. Together: all supplied frames in one request, in order. Independent of task and Direct Chat. Legacy preserves older saved workflows."),
                io.Int.Input("image_stride", default=1, min=1, max=10000, optional=True,
                             tooltip="Together or Grid: inspect every Nth supplied IMAGE/disk frame; always keep the first and last. Native VIDEO uses Sample FPS instead. One by one processes each image. Keep 1 if sampling was already done upstream."),
                io.Int.Input("max_image_side", default=0, min=0, max=16384, optional=True,
                             tooltip="Longest image side before model processing. 0 uses automatic model limits (native VIDEO in Frames mode is bounded to 1024px). Positive values shrink inputs, also clamped to model limits; never enlarge the source. Patch alignment/minimums still apply."),
                io.Int.Input("grid_frames", default=8, min=2, max=16, optional=True,
                             tooltip="Maximum frames per contact sheet. The loader may use fewer to keep tiles readable within model/image limits. Longer scenes use overlapping windows and one final synthesis."),
                io.Int.Input("grid_side", default=2048, min=512, max=8192, step=128, optional=True,
                             tooltip="Maximum contact-sheet side, independent of Longest side for individual frames. Model limits still apply. Larger grids do not override a backend's visual-token budget."),
                io.Int.Input("grid_tile_side", default=512, min=256, max=2048, step=64, optional=True,
                             tooltip="Maximum source tile side before packing, preserving aspect ratio. Tiles are never enlarged. Increase for finer visible detail if the model supports a larger contact sheet."),
                io.Float.Input("video_sample_fps", default=2.0, min=0.1, max=30.0, step=0.5, optional=True,
                               tooltip="Native VIDEO sampling rate. Shot endpoints are retained. Frames mode uses bounded 16-frame windows; Grid uses its frame capacity. Audio is not analyzed."),
                io.Float.Input("video_cut_threshold", default=27.0, min=0.0, max=100.0, step=1.0, optional=True,
                               tooltip="Native VIDEO cut detection sensitivity. Lower values detect more cuts; camera movement can cause false cuts. Set 0 for a continuous shot. Concatenated VIDEO part boundaries are always retained."),
                io.Custom("SMARTLLM_FRAME_SOURCE").Input("frame_source", optional=True,
                             tooltip="Lazy disk frames (protocol v1). Materialized only during this request. Mutually exclusive with images. This input returns no IMAGE passthrough, keeping loops bounded."),
                # ── Connection slots ──────────────────────────────────
                io.MultiType.Input(
                    "images", [io.Image, io.Video], display_name="image / video",
                    optional=True,
                    tooltip="IMAGE tensors or native VIDEO, without a conversion node. Native VIDEO is sampled in bounded shot windows and returns text only, like disk frames. IMAGE passthrough is unchanged. Video requires a supported VLM; audio is not analyzed.",
                ),
                io.String.Input(
                    "system_prompt",
                    optional=True,
                    force_input=True,
                    tooltip="Override system instructions. Connecting this slot automatically switches the task to 'Direct Chat' and bypasses default task prompt templates.",
                ),
            ],
            is_input_list=True,
            outputs=[
                io.Image.Output(
                    "image", is_output_list=True, tooltip="Passthrough of input images."
                ),
                io.String.Output(
                    "text", is_output_list=True, tooltip="Generated text or tags."
                ),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo, io.Hidden.unique_id, io.Hidden.dynprompt],
        )


    @classmethod
    @with_generation_control
    @with_execution_cleanup(_LOG_PREFIX)
    @task_scope()
    def _execute_engine(
        cls,
        model,
        quantization,
        task,
        task_2,
        task_3,
        task_4,
        user_prompt,
        max_tokens,
        context_size,
        attention_mode,
        seed,
        # Advanced
        device,
        temperature,
        top_p,
        top_k,
        num_beams,
        do_sample,
        repetition_penalty,
        frame_count,
        use_torch_compile,
        # WD14
        threshold,
        char_threshold,
        replace_underscore,
        # Mode options
        multi_task_mode,
        memory_cleanup,
        keep_model_loaded,
        use_advanced,
        # Advanced sampling extras
        min_p,
        mirostat,
        mirostat_eta,
        mirostat_tau,
        repeat_last_n,
        stop_sequences,
        # Optional connections
        images=None,
        system_prompt=None,
        enable_thinking=False,
        scene_json=False,
        image_handling="legacy",
        max_image_side=0,
        image_stride=1,
        frame_source=None,
        image_grid=False,
        grid_frames=8,
        grid_side=2048,
        grid_tile_side=512,
        video_sample_fps=2.0,
        video_cut_threshold=27.0,
        task_sequence="",
        direct_system_prompt="",
        story_clips=1,
    ):
        start_time = time.time()

        # Extract unique_id (node ID) from hidden inputs
        uid = getattr(cls.hidden, "unique_id", None)
        node_id = None
        if uid is not None:
            if isinstance(uid, list):
                if len(uid) > 0:
                    try:
                        node_id = int(uid[0])
                    except Exception:
                        node_id = uid[0]
            else:
                try:
                    node_id = int(uid)
                except Exception:
                    node_id = uid

        initial_title = cls.define_schema().display_name
        extra_pnginfo = getattr(cls.hidden, "extra_pnginfo", None)
        if node_id is not None and extra_pnginfo is not None:
            pnginfo = (
                extra_pnginfo[0] if isinstance(extra_pnginfo, list) else extra_pnginfo
            )
            if isinstance(pnginfo, dict) and "workflow" in pnginfo:
                nodes = pnginfo["workflow"].get("nodes", [])
                node_info = next(
                    (n for n in nodes if str(n.get("id")) == str(node_id)), None
                )
                if node_info:
                    initial_title = node_info.get("title") or initial_title

        # Safeguard: if the canvas title was left stuck as a progress state (e.g. from an interrupted or errored previous run),
        # discard it and fallback to the default clean name derived from the node schema.
        if initial_title:
            temp_statuses = ["%", "Scanning", "Probing", "Loading", "Resizing", "Tagging"]
            is_temp = any(status in initial_title for status in temp_statuses) or initial_title.endswith("...")
            if is_temp:
                initial_title = cls.define_schema().display_name

        def update_title(sub_status: str):
            if node_id is not None:
                try:
                    from server import PromptServer

                    PromptServer.instance.send_sync(
                        "smartllm-nova/update_node_title",
                        {"node_id": node_id, "title": sub_status},
                    )
                except Exception:
                    pass

        def restore_title():
            if node_id is not None:
                try:
                    from server import PromptServer

                    PromptServer.instance.send_sync(
                        "smartllm-nova/update_node_title",
                        {"node_id": node_id, "title": initial_title},
                    )
                except Exception:
                    pass


        model = _unwrap_scalar(model, "")
        quantization = _unwrap_scalar(quantization, "")
        task = canonicalize_task_name(_unwrap_scalar(task, ""))
        task_2 = canonicalize_task_name(_unwrap_scalar(task_2, "None"))
        task_3 = canonicalize_task_name(_unwrap_scalar(task_3, "None"))
        task_4 = canonicalize_task_name(_unwrap_scalar(task_4, "None"))
        selected_references = task_references({'task': task, 'task_2': task_2, 'task_3': task_3, 'task_4': task_4,
                                              'multi_task_mode': multi_task_mode, 'task_sequence': task_sequence})
        task = selected_references[0]
        story_clips = _unwrap_scalar(story_clips, 1)
        direct_system_prompt = _unwrap_scalar(direct_system_prompt, "")
        max_tokens = _unwrap_scalar(max_tokens, 2048)
        context_size = _unwrap_scalar(context_size, 8192)
        attention_mode = _unwrap_scalar(attention_mode, "auto")
        seed = _unwrap_scalar(seed, 0)
        device = _unwrap_scalar(device, "cuda")
        temperature = _unwrap_scalar(temperature, 0.7)
        top_p = _unwrap_scalar(top_p, 0.9)
        top_k = _unwrap_scalar(top_k, 50)
        num_beams = _unwrap_scalar(num_beams, 1)
        do_sample = _unwrap_scalar(do_sample, True)
        repetition_penalty = _unwrap_scalar(repetition_penalty, 1.0)
        frame_count = _unwrap_scalar(frame_count, 8)
        use_torch_compile = _unwrap_scalar(use_torch_compile, False)
        threshold = _unwrap_scalar(threshold, 0.35)
        char_threshold = _unwrap_scalar(char_threshold, 0.85)
        replace_underscore = _unwrap_scalar(replace_underscore, True)
        multi_task_mode = len(selected_references) > 1
        memory_cleanup = _unwrap_scalar(memory_cleanup, True)
        keep_model_loaded = _unwrap_scalar(keep_model_loaded, False)
        use_advanced = _unwrap_scalar(use_advanced, True)
        enable_thinking = _unwrap_scalar(enable_thinking, False)
        scene_json = _unwrap_scalar(scene_json, False)
        min_p = _unwrap_scalar(min_p, 0.0)
        mirostat = _unwrap_scalar(mirostat, "0 (off)")
        mirostat_eta = _unwrap_scalar(mirostat_eta, 0.1)
        mirostat_tau = _unwrap_scalar(mirostat_tau, 5.0)
        repeat_last_n = _unwrap_scalar(repeat_last_n, 64)
        stop_sequences = _unwrap_scalar(stop_sequences, "")
        system_prompt = _unwrap_scalar(system_prompt, None)
        if not system_prompt and handler(task) == 'direct_chat' and direct_system_prompt.strip():
            system_prompt = direct_system_prompt
        has_custom_system_prompt = bool(system_prompt and str(system_prompt).strip())
        image_handling = _unwrap_scalar(image_handling, "legacy")
        image_grid = _unwrap_scalar(image_grid, False)
        grid_frames = _unwrap_scalar(grid_frames, 8)
        grid_side = _unwrap_scalar(grid_side, 2048)
        grid_tile_side = _unwrap_scalar(grid_tile_side, 512)
        video_sample_fps = _unwrap_scalar(video_sample_fps, 2.0)
        video_cut_threshold = _unwrap_scalar(video_cut_threshold, 27.0)
        frame_source = _unwrap_scalar(frame_source, None)

        # Resolve capability and task policy before touching connected media.
        entry = get_model_entry(model)
        if entry is None:
            raise ValueError(f"Model '{model}' not found in registry")
        selected_tasks = validate_plan(selected_references, entry, scene_json=scene_json)
        if selected_tasks:
            task = selected_tasks[0].id
            selected_references = [selected.id for selected in selected_tasks]
        backend = entry["backend"]
        set_generation_backend(backend)
        repo_id = entry.get("repo_id", "")
        family_str = entry.get("family", "")
        model_has_vision = entry.get("has_vision", False)
        loading_method = _BACKEND_TO_METHOD.get(backend, "Transformers")
        model_family = _FAMILY_TO_EXEC.get(
            family_str, "VLM" if model_has_vision else "LLM (Text-Only)"
        )
        ignored_images = None
        if backend != "wd14" and (not model_has_vision or selected_tasks and selected_tasks[0].definition['input']['images'] == 'none'):
            if images is not None or frame_source is not None:
                ignored_images = passthrough_images(images)
            images, frame_source = None, None
        videos = video_inputs(images)
        if image_grid or videos:
            image_handling = "frame_sequence"
        max_image_side = _unwrap_scalar(max_image_side, 0)
        image_stride = _unwrap_scalar(image_stride, 1) if image_handling == "frame_sequence" else 1
        if frame_source is not None and images is not None:
            raise ValueError("Connect images OR frame_source, not both")
        source_count = validate_source(frame_source) if frame_source is not None else 0

        # Normalize user_prompt to a list of strings
        if user_prompt is None:
            user_prompts = [""]
        elif isinstance(user_prompt, list):
            user_prompts = [str(p) if p is not None else "" for p in user_prompt]
        else:
            user_prompts = [str(user_prompt)]

        # Flatten/normalize input images to a list of tensors. H3 references are
        # one ordered group (first frame, then last frame), even when ComfyUI
        # supplies a batch/list that ordinary tasks would map across.
        h3_mode = get_h3_mode(task)
        h3_image_count = 0
        h3_resolved_mode = None
        if videos:
            flat_images = videos
            if h3_mode is not None:
                h3_image_count = 2  # Actual sampled counts are validated per request.
                h3_resolved_mode = resolve_h3_input_mode(task, h3_image_count, frame_sequence=True)
        elif h3_mode is not None and image_handling == "legacy" and frame_source is None:
            grouped, h3_image_count, h3_resolved_mode = _prepare_h3_reference_group(
                task, images
            )
            flat_images = [grouped] if grouped is not None else []
        else:
            flat_images = group_images(images, image_handling, task)
            if h3_mode is not None:
                h3_image_count = source_count if frame_source is not None else _image_frame_count(images)
                if image_handling == "individual_images" and h3_image_count:
                    h3_image_count = 1
                h3_resolved_mode = resolve_h3_input_mode(
                    task, h3_image_count, frame_sequence=image_handling == "frame_sequence",
                )

        # ── Use Advanced gate ──────────────────────────────────
        # When OFF, override sampling params with conservative defaults (matches
        # panel defaults & backend function defaults). Stored sampling values
        # are applied only while the Sampling option is enabled.
        # Not gated: seed, max_tokens, context_size, device, frame_count,
        # use_torch_compile, attention_mode, WD14 params.
        if not use_advanced:
            temperature = 0.7
            top_p = 0.9
            top_k = 50
            num_beams = 1
            do_sample = True
            repetition_penalty = 1.0
            min_p = 0.0
            mirostat = "0 (off)"
            mirostat_eta = 0.1
            mirostat_tau = 5.0
            repeat_last_n = 64
            stop_sequences = ""

        # Parse mirostat combo "N (label)" → int
        try:
            mirostat_int = int(str(mirostat).split(" ")[0]) if mirostat else 0
        except (ValueError, AttributeError):
            mirostat_int = 0

        # Parse stop_sequences multiline → list[str] (None when empty so backends omit the option)
        stop_list = [
            s.strip()
            for s in (stop_sequences or "").replace("\n", ",").split(",")
            if s.strip()
        ] or None

        h3_story = handler(task) == "h3_story"
        if selected_tasks:
            policy = selected_tasks[0].definition['input']
            if policy['text'] == 'required' and any(not prompt.strip() for prompt in user_prompts):
                raise ValueError(f"{selected_tasks[0].name} requires user guidance.")
            if h3_story and not flat_images and frame_source is None and any(not prompt.strip() for prompt in user_prompts):
                raise ValueError(f"{selected_tasks[0].name} requires user guidance or a reference image with a vision-capable model.")
            if policy['text'] == 'none' and any(prompt.strip() for prompt in user_prompts):
                raise ValueError(f"{selected_tasks[0].name} does not accept user text. Clear the Prompt field.")
            if policy['images'] == 'required' and not flat_images and frame_source is None:
                raise ValueError(f"{selected_tasks[0].name} requires images or disk frames.")
            if (not policy['sequence'] and (flat_images or frame_source is not None)
                    and (videos or image_grid or image_handling == 'frame_sequence')):
                raise ValueError(f"{selected_tasks[0].name} processes individual images. Turn Together and Grid off.")
        use_sequence_media = bool((image_grid and (flat_images or frame_source is not None)) or videos)
        if use_sequence_media and (not model_has_vision or model_family == "Florence" or backend == "wd14"):
            raise ValueError("Grid and VIDEO analysis require a supported vision-language model; Florence and WD14 process individual images")
        if task in SCENE_TASK_MODES and (not model_has_vision or (not flat_images and frame_source is None)):
            raise ValueError(f"{task} requires a vision-language model and images or frame_source")
        if h3_image_count and not model_has_vision:
            raise ValueError(
                f"{task} {h3_resolved_mode} mode requires a vision-language model "
                "to inspect its reference image(s)."
            )
        if frame_source is not None and not model_has_vision:
            raise ValueError("Frame analysis requires a vision-language model")

        log.msg(
            _LOG_PREFIX, f"Model: {model} | backend={backend} | family={model_family}"
        )

        # ── 2. WD14 fast-path ───────────────────────────────────
        if backend == "wd14":
            if image_handling == "frame_sequence" and (source_count or _image_frame_count(images)) > 1:
                raise ValueError("WD14 tags images individually; turn Together off to process each frame")
            return _execute_wd14(
                repo_id=repo_id,
                revision=entry.get("revision"),
                expected_sha256=entry.get("expected_sha256"),
                device=device,
                images=images,
                threshold=threshold,
                char_threshold=char_threshold,
                replace_underscore=replace_underscore,
                keep_model_loaded=keep_model_loaded,
                node_id=node_id,
                initial_title=initial_title,
                max_image_side=max_image_side,
                frame_source=frame_source,
            )

        # ── 3. Resolve model path ──────────────────────────────
        model_path, needs_download = _resolve_model_path(entry, quantization)

        enforce_registry_provenance = bool(
            backend
            in (
                "transformers",
                "gguf",
                "llamacpp",
                "vllm",
                "vllm_native",
                "sglang",
            )
            and (
                entry.get("revision") is not None
                or entry.get("expected_sha256") is not None
            )
        )
        if needs_download or enforce_registry_provenance:
            if needs_download:
                log.msg(
                    _LOG_PREFIX,
                    f"Model not found locally, downloading: {repo_id}",
                )
            else:
                log.debug(
                    _LOG_PREFIX,
                    "Validating local model against registry provenance",
                )
            model_path = _ensure_downloaded(
                entry,
                quantization,
                local_model_path=None if needs_download else model_path,
            )
            # Reset progress bar after download so generation progress starts fresh
            import comfy.utils  # type: ignore

            comfy.utils.ProgressBar(1).update_absolute(0, 1)

        log.debug(_LOG_PREFIX, f"Model path: {model_path}")

        # ── 4. Build TemplateContext (adapter for load_model_with_backend) ──
        backend_quantization = (
            quantization
            if backend in _GGUF_BACKENDS
            else entry.get("quantization", "auto")
        )
        ctx = TemplateContext.from_widgets(
            model_family=model_family,
            model_type="",
            loading_method=loading_method,
            quantization=backend_quantization,
            attention_mode=attention_mode,
            repo_id=repo_id,
            local_path=model_path,
            quantized=False,
            default_task="",
            has_vision=model_has_vision,
            max_tokens=max_tokens,
            context_size=context_size,
        )

        # GGUF: set mmproj from registry
        if backend in _GGUF_BACKENDS and entry.get("mmproj"):
            mmproj_path = _resolve_mmproj_path(entry, model_path)
            if mmproj_path:
                ctx.mmproj_path = mmproj_path

        # Ollama: set model name
        if backend == "ollama":
            ctx.update(model_source="Ollama", ollama_model=repo_id)

        if loading_method in (
            "GGUF (llama-cpp-python)",
            "vLLM (Docker)",
            "SGLang (Docker)",
            "Ollama (Docker)",
            "llama.cpp (Docker)",
        ):
            ctx.context_size = context_size

        # ── 5. Load model ──────────────────────────────────────
        # Read n_batch from defaults (GGUF only, no widget)
        n_batch = int(load_defaults().get("n_batch", 512)) if backend == "gguf" else 512

        cleanup_state = {"instance": None}
        if not keep_model_loaded:
            register_execution_cleanup(
                lambda: _cleanup_model(
                    loading_method=loading_method,
                    keep_model_loaded=keep_model_loaded,
                    model_path=model_path,
                    instance=cleanup_state["instance"],
                )
            )

        model_obj, processor, model_type = load_model_with_backend(
            loading_method=loading_method,
            model_family=model_family,
            model_path=model_path,
            ctx=ctx,
            quantization=backend_quantization,
            attention_mode=attention_mode,
            device=device,
            context_size=context_size,
            n_batch=n_batch,
            memory_cleanup=memory_cleanup,
            keep_model_loaded=keep_model_loaded,
            use_torch_compile=use_torch_compile,
            repo_id=repo_id,
            revision=entry.get("revision"),
            expected_sha256=entry.get("expected_sha256"),
            tensor_parallel_size=entry.get("tensor_parallel"),
            data_parallel_size=entry.get("data_parallel"),
            text_encoder_entry=entry if backend == "comfyui" else None,
            repeat_last_n=repeat_last_n,
        )
        cleanup_state["instance"] = model_obj

        log.debug(_LOG_PREFIX, f"Model loaded: type={model_type}")

        # Build wrapper instance (same pattern as v3)
        if getattr(model_obj, "is_comfyui", False):
            instance = model_obj
        elif hasattr(model_obj, "is_vllm") and model_obj.is_vllm:
            instance = model_obj
            instance.model_type = model_type
        elif hasattr(model_obj, "is_sglang") and model_obj.is_sglang:
            instance = model_obj
            instance.model_type = model_type
        elif hasattr(model_obj, "is_ollama") and model_obj.is_ollama:
            instance = model_obj
            instance.model_type = model_type
        elif hasattr(model_obj, "is_llamacpp_docker") and model_obj.is_llamacpp_docker:
            instance = model_obj
            instance.model_type = model_type
        else:

            class _Wrapper:
                def __init__(self, m, p, mt, is_gguf, ctx, keep):
                    self.model = m
                    self.processor = p
                    self.model_type = mt
                    self.is_gguf = is_gguf
                    self.is_vllm = False
                    effective_quantization = getattr(
                        m, "_smartllm_effective_quantization", ctx.quantization
                    )
                    self.is_quantized = effective_quantization not in (
                        None,
                        "auto",
                        "fp16",
                        "bf16",
                        "fp32",
                        "none",
                    )
                    self.effective_device = getattr(
                        m, "_smartllm_effective_device", None
                    )
                    self.effective_dtype = getattr(m, "_smartllm_effective_dtype", None)
                    self.keep_model_loaded = keep
                    self.tokenizer = getattr(p, "tokenizer", None) or p
                    self.chat_handler_ref = getattr(
                        m,
                        "_smartllm_chat_handler",
                        getattr(
                            m,
                            "_sml_chat_handler",
                            getattr(m, "_eclipse_chat_handler", None),
                        ),
                    )

            instance = _Wrapper(
                model_obj,
                processor,
                model_type,
                is_gguf=(backend == "gguf"),
                ctx=ctx,
                keep=keep_model_loaded,
            )
        cleanup_state["instance"] = instance

        # ── 6. Resolve execution family ────────────────────────
        # Normalize unknown families to generic VLM or LLM path
        _KNOWN_FAMILIES = {
            "Qwen",
            "Florence",
            "Mistral",
            "LLaVA",
            "VLM",
            "LLM (Text-Only)",
        }
        if model_family not in _KNOWN_FAMILIES:
            model_family = "VLM" if model_has_vision else "LLM (Text-Only)"
            log.warning(
                _LOG_PREFIX,
                f"Unknown family '{family_str}' → routing via {model_family}",
                notify=True,
            )

        if frame_source is not None and not use_sequence_media:
            source_images = materialize_source(frame_source, instance, max_image_side, image_stride)
            if h3_mode is not None and image_handling == "legacy":
                grouped, h3_image_count, h3_resolved_mode = _prepare_h3_reference_group(task, source_images)
                flat_images = [grouped]
            else:
                flat_images = group_images(source_images, image_handling, task)
        if (not use_sequence_media and image_handling == "frame_sequence" and any(len(item) > 1 for item in flat_images)
                and (not model_has_vision or model_family == "Florence")):
            raise ValueError("This model cannot describe multiple frames together; choose a supported VLM")

        # Together and Legacy H3 groups occupy one list item, retaining all
        # references in one generation; individual mode maps one run per image.
        prompts_aligned, images_aligned = _align_execution_inputs(
            user_prompts, flat_images
        )
        num_runs = len(prompts_aligned)
        generation_frame_count = _generation_frame_count(
            task, frame_count, h3_image_count
        )
        task_definition = TASK_BY_NAME.get(task)

        results = []
        output_images = ignored_images if ignored_images is not None else []
        generation = {
            "instance": instance, "model_family": model_family, "max_tokens": max_tokens,
            "temperature": temperature, "top_p": top_p, "top_k": top_k, "num_beams": num_beams,
            "do_sample": do_sample, "seed": seed, "repetition_penalty": repetition_penalty,
            "context_size": context_size, "use_few_shot": False, "enable_thinking": enable_thinking,
            "min_p": min_p, "mirostat": mirostat_int, "mirostat_eta": mirostat_eta,
            "mirostat_tau": mirostat_tau, "repeat_last_n": repeat_last_n, "stop_sequences": stop_list,
        }

        import comfy.utils  # type: ignore
        pbar = comfy.utils.ProgressBar(num_runs)

        try:
            for run_idx in range(num_runs):
                percent = (run_idx * 100) // num_runs
                update_title(f"{initial_title} ({percent}%)")

                single_prompt = prompts_aligned[run_idx]
                original_prompt = single_prompt
                single_img = images_aligned[run_idx]
                media_evidence = None

                # Prepare input image for generation
                input_image = None
                scene_positions = ()
                omitted_positions = ()
                camera_scale = None
                if single_img is not None and model_has_vision and not use_sequence_media:
                    selected = sampled_positions(len(single_img), image_stride) if frame_source is None else tuple(range(len(single_img)))
                    selected_image = single_img[list(selected)] if len(selected) != len(single_img) else single_img
                    input_image = prepare_images(selected_image, instance, max_image_side)
                    if image_stride > 1 and task not in SCENE_TASK_MODES:
                        positions = sampled_positions(len(frame_source), image_stride) if frame_source is not None else selected
                        single_prompt += "\nOnly these zero-based positions from the supplied frame list are shown, in this order: " + str(list(positions))
                elif (
                    not use_sequence_media and model_has_vision
                    and task_definition is not None
                    and task_definition.needs_image
                ):
                    log.warning(
                        _LOG_PREFIX,
                        f"No image provided for vision task '{task}'",
                        notify=True,
                    )

                if (task in SCENE_TASK_MODES or scene_json) and input_image is not None:
                    if frame_source is not None:
                        source_positions = sampled_positions(len(frame_source), image_stride)
                        scene_positions = (source_positions if image_handling == "frame_sequence"
                                           else (source_positions[min(run_idx, len(source_positions) - 1)],))
                    else:
                        scene_positions = selected if image_handling == "frame_sequence" else (min(run_idx, len(flat_images) - 1),)
                if task in SCENE_TASK_MODES and input_image is not None:
                    input_image, scene_positions, omitted_positions = filter_scene_images(input_image, scene_positions)
                    single_prompt = scene_request_prompt(single_prompt, input_image, scene_positions)
                    if image_handling == "frame_sequence" and not multi_task_mode:
                        single_prompt, camera_scale = direct_scene_camera(single_prompt, input_image, scene_positions,
                                                                         task, omitted_positions)
                skip_scene_inference = task in SCENE_TASK_MODES and input_image is not None and not len(input_image)
                # Explicit grouping never truncates to the legacy tail-frame cap.
                request_frame_count = (len(input_image) if input_image is not None and image_handling != "legacy"
                                       else generation_frame_count)

                def generate_visual(prompt, image, logical_count=None, synthesis=False, frame_limit=request_frame_count,
                                    *, support=None, source_prompt=original_prompt):
                    _override_token = push_system_prompt_override(system_prompt)
                    try:
                        with (sequence_context(image_handling == "frame_sequence" and (image is not None or synthesis), logical_count),
                              visual_support_request(support is not None, instruction=support)):
                            return _generate_with_h3_recovery(
                                **generation,
                                task_name=task,
                                user_prompt=prompt,
                                source_prompt=source_prompt,
                                input_image=image,
                                frame_count=len(image) if logical_count is not None and image is not None else frame_limit,
                                story_clips=story_clips,
                                h3_story_mode=_should_use_h3_story_mode(
                                    task,
                                    prompt,
                                    system_prompt if has_custom_system_prompt else None,
                                ),
                            )
                    finally:
                        reset_system_prompt_override(_override_token)

                # ── Generate (with system-prompt override if connected) ───
                support = None
                if use_sequence_media:
                    support = VISUAL_NOTES if uses_visual_support(task) else None
                    tile_side = grid_tile_side if image_grid else (max_image_side or 1024)
                    if videos:
                        frames = video_frames(single_img, instance, tile_side, video_sample_fps, video_cut_threshold)
                    else:
                        frames = image_frames(frame_source if frame_source is not None else single_img,
                                              instance, tile_side, image_stride, disk=frame_source is not None)
                    capacity = grid_capacity(instance, tile_side, grid_side, grid_frames) if image_grid else 16
                    run_res, run_data, media_evidence = analyze_sequence(
                        frames, prompt=single_prompt, task=task,
                        generate=partial(generate_visual, support=support),
                        instance=instance, grid=image_grid, capacity=capacity,
                        grid_side=grid_side, context_size=context_size, max_tokens=max_tokens,
                    )
                    skip_scene_inference = media_evidence.get("skipped_reason") == "all_black"
                elif skip_scene_inference:
                    run_res, run_data = black_scene_observation(single_prompt, task), {}
                else:
                    if h3_story and input_image is not None:
                        support = STORY_ACTION
                    elif (input_image is not None and task_definition.story_clip_format
                            and image_handling != "frame_sequence" and not scene_json and not system_prompt
                            and requests_story(original_prompt)):
                        action, _ = generate_visual(single_prompt, input_image, support=STORY_ACTION)
                        if (action or "").strip():
                            single_prompt += f"\n\nStory action to film within the reference constraints:\n{action}"
                    run_res, run_data = generate_visual(single_prompt, input_image, support=support)
                if support:
                    reference_count = media_evidence['image_count'] if media_evidence else len(input_image)
                    if (h3_story and use_sequence_media and story_clips == 1
                            and (not original_prompt.strip() or requests_story(original_prompt))):
                        draft, _ = generate_visual(supported_prompt(original_prompt, run_res, h3_story=True), None,
                                                   reference_count, synthesis=True, support=STORY_ACTION)
                        if (draft or "").strip():
                            run_res += f"\n\nProposed story action:\n{draft}"
                    run_res, run_data = generate_visual(
                        supported_prompt(original_prompt, run_res, h3_story=h3_story), None, reference_count, synthesis=True,
                    )

                # ── Multi-task chaining ─────────────────────────────
                final_task = task
                if multi_task_mode and model_family != "Florence" and not skip_scene_inference:
                    tasks_to_run = selected_references

                    if len(tasks_to_run) > 1:
                        run_res, run_data = _run_multi_task_chain(
                            **generation,
                            tasks_to_run=tasks_to_run,
                            direct_system_prompt=direct_system_prompt, story_clips=story_clips, original_prompt=original_prompt,
                            first_result=run_res,
                            first_data=run_data,
                            frame_count=frame_count,
                        )
                        final_task = run_data["tasks"][-1]["task"]

                final_definition = selected_tasks[-1] if selected_tasks else None
                if (story_clips > 1 and final_definition and final_definition.id == final_task
                        and final_definition.story_clip_format and final_definition.handler != "h3_story"):
                    chained = final_task != task
                    guidance = video_chain_prompt(original_prompt, run_data["tasks"][-2]["result"]) if chained else original_prompt
                    image_count = 0 if chained else (media_evidence["image_count"] if media_evidence else _image_frame_count(input_image))
                    run_res = _write_video_clips(final_definition, story_clips, guidance, run_res, image_count,
                                                 bool(image_count and image_handling == "frame_sequence"), generation)
                story_list = isinstance(run_res, list)
                caption_json = scene_json and not story_list and final_task not in SCENE_TASK_MODES and (input_image is not None or media_evidence is not None)
                if caption_json:
                    visual_text = (_h3_field_bodies(run_res).get("integrated_multimodal_description")
                                   if get_h3_mode(final_task) is not None else None)
                    run_res = scene_caption_response(run_res, single_prompt, final_task, visual_text)
                if input_image is not None and (
                    task in SCENE_TASK_MODES and (not multi_task_mode or skip_scene_inference)
                    # Legacy video transports may apply their own tail-frame cap.
                    # Only publish measured positions when the sent set is known.
                    or caption_json and (image_handling != "legacy" or len(input_image) == 1)
                ):
                    run_res, original_camera = reconcile_camera_response(run_res, camera_scale)
                    camera_window = ({"positions": list(scene_positions), "frame_scale_evidence": camera_scale,
                                      **original_camera} if camera_scale else None)
                    run_res = attach_input_evidence(run_res, positions=scene_positions, image=input_image,
                        handling=image_handling, longest_side=max_image_side, every_nth=image_stride,
                        omitted_positions=omitted_positions, camera_window=camera_window)
                if media_evidence is not None and (caption_json or final_task in SCENE_TASK_MODES):
                    run_res = attach_sequence_evidence(run_res, media_evidence,
                        longest_side=grid_side if image_grid else max_image_side,
                        every_nth=1 if videos else image_stride)
                if story_list:
                    if image_handling == "individual_images" and input_image is not None and frame_source is None:
                        image_source = (min(run_idx, len(flat_images) - 1), len(flat_images))
                        run_res = [StoryClipPrompt(text, image_source) for text in run_res]
                    results.extend(run_res)
                else:
                    results.append(run_res)
                # Keep output_image passthrough matching input image layout
                img_out = (
                    single_img if single_img is not None else torch.zeros((1, 64, 64, 3))
                )
                if ignored_images is None and frame_source is None and not videos:
                    output_images.append(img_out)
                pbar.update(1)
        finally:
            restore_title()

        elapsed = time.time() - start_time
        log.msg(
            _LOG_PREFIX, f"Done ({elapsed:.1f}s) — {sum(len(r) for r in results)} chars"
        )

        check_cancelled()
        # ── 11. Persist-on-execute: save changed defaults ──────
        # Only persist sampling params when Use Advanced is ON — otherwise the
        # gated defaults would overwrite the user's saved tuning.
        if use_advanced:
            _persist_defaults(
                context_size=context_size,
                device=device,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                num_beams=num_beams,
                do_sample=do_sample,
                repetition_penalty=repetition_penalty,
                frame_count=frame_count,
                use_torch_compile=use_torch_compile,
                min_p=min_p,
                mirostat=mirostat,
                mirostat_eta=mirostat_eta,
                mirostat_tau=mirostat_tau,
                repeat_last_n=repeat_last_n,
                stop_sequences=stop_sequences,
            )
        else:
            _persist_defaults(
                context_size=context_size,
                device=device,
                frame_count=frame_count,
                use_torch_compile=use_torch_compile,
            )

        return io.NodeOutput(output_images, results)


# ============================================================================
# Persist-on-Execute
# ============================================================================


def _persist_defaults(**kwargs):
    # Compare current values against stored defaults and save changes.
    defaults = load_defaults()
    updates = {}
    for key, value in kwargs.items():
        if defaults.get(key) != value:
            updates[key] = value
    if updates:
        save_defaults(updates)
