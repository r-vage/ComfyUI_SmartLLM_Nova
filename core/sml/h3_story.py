"""Plan connected video prompts, with a separate output budget for each clip."""
import re

from .generation_control import check_cancelled
from .logger import log
from .tasks import push_system_prompt_override, reset_system_prompt_override

_PARAGRAPH_FORMAT = {
    "wan": "Write one coherent cinematic paragraph beginning directly with the subject or action. Omit headings.",
    "wan_cn": "即使故事大纲、用户输入或上一段是英文，也必须用简体中文写当前片段。只输出一个自然连贯的中文段落。保留指定的对白或专名，不要添加标题、镜头编号或英文解说。",
    "ltx": 'Write one continuous paragraph beginning exactly with "Style: " followed by the style and action.',
}


class StoryClipPrompt(str):
    """A clip's text and the (zero-based index, batch size) of its individual still."""
    __slots__ = ("story_image_source",)

    def __new__(cls, text, story_image_source):
        prompt = super().__new__(cls, text)
        prompt.story_image_source = story_image_source
        return prompt

    def __getnewargs__(self):
        return str(self), self.story_image_source


def write_video_paragraph(task, request, generate):
    format_key = task.story_clip_format
    rule = _PARAGRAPH_FORMAT[format_key]

    def paragraph(prompt):
        text, _ = generate(prompt)
        return " ".join(line.strip() for line in (text or "").splitlines() if line.strip())

    def fits(text):
        if not text or re.search(r"(?i)\b(?:integrated_multimodal_description|overall_soundscape|non_diegetic_music)\s*:", text):
            return False
        if format_key == "wan_cn":
            return re.search(r"[\u3400-\u9fff]{2}", text) is not None
        return format_key != "ltx" or text.startswith("Style: ")

    text = paragraph(f"{request}\n\n{rule}")
    if fits(text):
        return text
    correction = "将以下草稿改写成简体中文，保留动作和场景细节。" if format_key == "wan_cn" else "Reformat this clip draft without changing its action."
    revised = paragraph(f"{correction}\n\n{text or request}\n\n{rule}")
    if fits(revised):
        return revised
    log.warning(task.name, "The clip missed the requested format after a retry. The draft is available to edit.", notify=True)
    return text or revised


def story_visual(text):
    """Number shots locally even when the writer uses the clip number as a heading."""
    text = re.sub(r"^\s*(?:\*\*)?shot\s+\d+\s*[:.](?:\*\*)?\s*", "", text, flags=re.IGNORECASE)
    pieces = re.split(r"(?:\*\*)?\[\s*shot\s+\d+\s*\](?:\*\*)?", text, flags=re.IGNORECASE)
    shots = (piece.strip() for piece in pieces if piece.strip())
    return " ".join(f"[Shot {index}] {action}" for index, action in enumerate(shots, 1))


def video_chain_prompt(direction, previous):
    if not (previous or "").strip() or not (direction or "").strip() or direction.strip() == previous.strip():
        return previous
    return f"Original user direction:\n{direction}\n\nSource from the preceding task:\n{previous}"


def _outline(brief, count, generate):
    length = (f"Write exactly {count} beats." if count else
              "Choose the fewest beats that tell the requested story clearly.")
    token = push_system_prompt_override(
        f"Plan a film from the user's brief. {length} Return only a numbered list, starting at 1, "
        "one short line per clip in the form '1. action'. Each line states the physical action that "
        "actually happens and where the subjects end up. Keep the starting place, intervening space "
        "and destination distinct, including unusual geography. Give each requested event its own place in "
        "the arc. End each beat where the next can begin. Reserve reaching the final destination or "
        "resolving the conflict for the last beat. Omit output fields and headings."
    )
    try:
        text, _ = generate(brief)
    finally:
        reset_system_prompt_override(token)
    beats = []
    for line in (text or "").splitlines():
        match = re.fullmatch(r"\s*(\d+)(?:[.)]\s+|[、．）]\s*)(\S.*?)\s*", line)
        if match:
            if match[1] != str(len(beats) + 1):
                return []
            beats.append(match[2])
    return beats if not count or len(beats) == count else []


def _continuity(previous):
    visual, *audio = re.split(r"(?im)^\s*overall_soundscape:\s*", previous, maxsplit=1)
    last_shot = re.split(r"\[Shot \d+\]", visual)[-1].strip()
    sentences = re.split(r"(?<=[.!?])\s+|(?<=[。！？])(?=\S)", last_shot)
    ending = " ".join(sentences[-2:])
    context = f"Ending view already reached: {ending}"
    if audio:
        context += "\nPrior audio (carry ongoing ambience and score; one-off sounds have already occurred): " + audio[0]
    return context


def write_story(brief, count, generate, render_clip, *, task_name="MiniMax H3 Story"):
    if not brief or not brief.strip():
        raise ValueError(f"{task_name} needs a short story description.")
    if type(count) is not int or count < 0:
        raise ValueError("Story clips must be a nonnegative integer (0 = automatic).")
    beats = []
    if count != 1:
        beats = _outline(brief, count, generate)
        if not beats:
            log.warning(task_name, "The outline did not supply a usable beat list. "
                        f"Writing {count or 1} clip(s) directly from the brief.", notify=True)
    total = count or len(beats) or 1
    clips = []
    for index in range(total):
        check_cancelled()
        request = [f"Story brief:\n{brief}"]
        if clips:
            request.append(_continuity(clips[-1]))
        if beats and index + 1 < total:
            request.append(f"Reserved for the NEXT clip: {beats[index + 1]}\n"
                           "Stop the current clip immediately before that event begins.")
        request.append(f"Write clip {index + 1} of {total}. Start from the current position and show the new action.")
        if beats:
            request.append(f"Required action to complete on screen in this clip: {beats[index]}")
        if index + 1 == total:
            request.append("Bring the story to its visible conclusion in this clip.")
        clips.append(render_clip("\n\n".join(request), beats[index] if beats else brief))
    return clips
