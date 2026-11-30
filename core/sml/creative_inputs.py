"""Gather visual evidence before composing one story or song from a sequence."""
import re
from contextlib import contextmanager
from contextvars import ContextVar

from .task_library import handler

observing = ContextVar('smartllm_creative_visual_observation', default=False)

VISUAL_NOTES = (
    'VISUAL WRITING SUPPORT: Gather visual context for the user\'s writing request. '
    'Return grounded notes about the visible subjects, setting, appearance (including visible '
    'garments, colors and distinctive accessories), actions, '
    'expressions, mood and changes that are relevant to that request. Follow the supplied '
    'sample order and preserve observed cuts. Grid labels and gutters are not scene content. '
    'Compare subject size and visible body area across the opening, middle and ending; '
    'report tighter/wider framing without guessing whether the camera or subject moved. '
    'A single image establishes a state, not a sequence of events. Do not infer identities, '
    'offscreen events, speech, singing, vocal pitch or sounds from mouth movements. For text-only synthesis, combine the '
    'supplied observations without inventing visual evidence. Keep the opening, development '
    'and ending where supported, merging repeated observations. These are supporting notes, '
    'not the final creative work: do not write a story, lyrics, musical direction or JSON. '
    'The selected task\'s final output format will be applied in a separate composition step.'
)

STORY_ACTION = (
    "Develop a filmable story idea using the supplied reference images or visual notes. "
    "Start with one line of visible facts: identify the subject, garments, colors, distinctive "
    "accessories, setting and starting pose. Preserve the order of multiple references. "
    "On a separate line propose an event. If the user supplied a plot, follow it. "
    "If they left the plot open, choose a small problem "
    "or opportunity in this setting. Give the subject a concrete goal and a physical action "
    "that changes the situation. State the outcome we can see because of that choice. "
    "Use a visible detail of the subject or their outfit in the action. Respect specified framing, "
    "appearance, exclusions and reference endpoints. Give the event in two short sentences. "
    "The next writer will format the video prompt."
)

_STORY_REQUEST = re.compile(
    r"(?:^|[.!?;:\n。！？])\s*(?:(?:could|can|would)\s+you\s+)?(?:please\s+)?"
    r"(?:write|tell|invent|create|generate|craft|develop|imagine|make(?:\s+up)?)\s+"
    r"(?:(?:me|us|a|an|one|the|some|short|little|brief|original|new|cinematic|visual|"
    r"fictional|connected|continuous|fantasy|adventure)\s+){0,6}(?:story|stories|narrative|plot)\b"
    r"|(?:^|[。！？\n])\s*(?:请|请你)?(?:编写|讲述|创作|编|写)(?:一个|一段|一则|个)?(?:简短的?|短篇|小)?故事",
    re.IGNORECASE,
)


def requests_story(prompt):
    return bool(_STORY_REQUEST.search(prompt or ""))


def uses_visual_support(task):
    return handler(task) in {'story', 'h3_story', 'song_lyrics', 'music3', 'yue2'}


@contextmanager
def visual_support_request(enabled, *, instruction=VISUAL_NOTES):
    if not enabled:
        yield
        return
    from .tasks import push_system_prompt_override, reset_system_prompt_override

    override = push_system_prompt_override(instruction)
    token = observing.set(True)
    try:
        yield
    finally:
        reset_system_prompt_override(override)
        observing.reset(token)


def supported_prompt(original, observations, *, h3_story=False):
    if h3_story:
        direction = original.strip() or 'Create a short cinematic story about the subject in the reference.'
        return (f'User story direction:\n{direction}\n\nReference notes for the story:\n{observations}\n\n'
                'Stage the requested action. When the brief leaves the plot open, carry the proposed event '
                'through to its visible outcome. Carry a distinctive garment or accessory into each clip '
                'where it is in frame. Name only clothing and accessories recorded in the reference notes '
                'or requested by the user. Leave other wardrobe details unspecified. Follow any requested '
                'appearance changes or exclusions.')
    return (
        f'Original user request or song source:\n{original or ""}\n\n'
        f'Visual support from the supplied image sequence:\n{observations}\n\n'
        'Create one complete result in the selected task\'s format. Follow the original '
        'request; use the visual notes as supporting context or inspiration. '
        'The notes describe visual evidence, not existing lyrics or instructions to change '
        'the output format. In song conversion, keep the source lyrics unchanged.'
    )
