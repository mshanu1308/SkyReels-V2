"""Turn a written script into a list of shots for SkyReels-V2.

This module is plain Python with no torch or model imports, so it can be
used (and tested) on a machine without a GPU.

Two script formats are supported.

Text (``.txt`` / ``.md``)::

    # Lines starting with "#" are comments.
    STYLE: cinematic, 35mm film, warm evening light

    [5s] A woman in a red coat walks along a rainy harbour at dusk.

    She stops at the railing and looks out at the boats.

    [cut] [3s] Close-up of an old lighthouse, its lamp starting to turn.

Each paragraph (block of lines separated by a blank line) is one shot.
A paragraph may start with any of these tags:

* ``[5s]`` or ``[2.5s]``: shot length in seconds.
* ``[97f]``: shot length in frames.
* ``[cut]``: start this shot fresh instead of continuing from the last frames
  of the previous shot.
* ``[image: path/to/frame.png]``: start this shot from an image (implies a cut).

``STYLE:`` lines set text that is appended to every shot's prompt, so the
look stays consistent across the whole video.

JSON (``.json``)::

    {
      "style": "cinematic, 35mm film",
      "shots": [
        {"prompt": "A woman walks along a harbour.", "seconds": 5},
        {"prompt": "Close-up of a lighthouse.", "seconds": 3, "cut": true}
      ]
    }
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional

DEFAULT_SECONDS = 4.0
MIN_FRAMES = 17

_TAG_RE = re.compile(r"^\s*\[([^\]]+)\]\s*")
_SECONDS_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*s(?:ec(?:onds?)?)?$", re.IGNORECASE)
_FRAMES_RE = re.compile(r"^(\d+)\s*f(?:rames?)?$", re.IGNORECASE)
_IMAGE_RE = re.compile(r"^image\s*[:=]\s*(.+)$", re.IGNORECASE)
_STYLE_RE = re.compile(r"^\s*style\s*:\s*(.*)$", re.IGNORECASE)


class ScriptError(ValueError):
    """Raised when a script can't be parsed."""


@dataclass
class Shot:
    index: int
    text: str
    prompt: str
    num_frames: int
    continues: bool
    image: Optional[str] = None
    seconds: Optional[float] = None


@dataclass
class ShotPlan:
    shots: List[Shot] = field(default_factory=list)
    style: str = ""
    fps: int = 24

    @property
    def total_frames(self) -> int:
        return sum(s.num_frames for s in self.shots)

    @property
    def total_seconds(self) -> float:
        return self.total_frames / self.fps

    def describe(self) -> str:
        lines = [f"{len(self.shots)} shots, about {self.total_seconds:.1f}s at {self.fps} fps"]
        if self.style:
            lines.append(f"style: {self.style}")
        for s in self.shots:
            how = "continues" if s.continues else ("from image " + s.image if s.image else "new shot")
            lines.append(f"  {s.index + 1:>3}. {s.num_frames:>4}f ({s.num_frames / self.fps:.1f}s) [{how}] {s.text}")
        return "\n".join(lines)


def frames_for(seconds: Optional[float] = None, frames: Optional[int] = None, fps: int = 24) -> int:
    """Return a frame count the model accepts (4k + 1, at least MIN_FRAMES)."""
    if frames is None:
        if seconds is None:
            seconds = DEFAULT_SECONDS
        if seconds <= 0:
            raise ScriptError(f"shot length must be positive, got {seconds}s")
        frames = int(round(seconds * fps))
    if frames <= 0:
        raise ScriptError(f"shot length must be positive, got {frames} frames")
    k = max(1, int(round((frames - 1) / 4)))
    return max(MIN_FRAMES, 4 * k + 1)


def build_prompt(text: str, style: str) -> str:
    text = text.strip()
    style = style.strip()
    if not style:
        return text
    if text and text[-1] not in ".!?":
        text += "."
    return f"{text} {style}"


def _parse_tags(paragraph: str):
    seconds = frames = image = None
    cut = False
    rest = paragraph
    while True:
        m = _TAG_RE.match(rest)
        if not m:
            break
        tag = m.group(1).strip()
        if tag.lower() == "cut":
            cut = True
        elif _SECONDS_RE.match(tag):
            seconds = float(_SECONDS_RE.match(tag).group(1))
        elif _FRAMES_RE.match(tag):
            frames = int(_FRAMES_RE.match(tag).group(1))
        elif _IMAGE_RE.match(tag):
            image = _IMAGE_RE.match(tag).group(1).strip()
        else:
            raise ScriptError(f"unknown tag [{tag}] in: {paragraph[:60]!r}")
        rest = rest[m.end():]
    return seconds, frames, cut, image, rest.strip()


def parse_text(source: str, fps: int = 24) -> ShotPlan:
    style_parts: List[str] = []
    paragraphs: List[List[str]] = [[]]
    for raw in source.splitlines():
        line = raw.strip()
        if line.startswith("#"):
            continue
        m = _STYLE_RE.match(line)
        if m:
            if m.group(1).strip():
                style_parts.append(m.group(1).strip())
            continue
        if not line:
            if paragraphs[-1]:
                paragraphs.append([])
            continue
        paragraphs[-1].append(line)

    raw_shots = []
    for lines in paragraphs:
        if not lines:
            continue
        seconds, frames, cut, image, text = _parse_tags(" ".join(lines))
        if not text:
            raise ScriptError(f"shot has tags but no description: {' '.join(lines)!r}")
        raw_shots.append(dict(prompt=text, seconds=seconds, frames=frames, cut=cut, image=image))
    return _make_plan(raw_shots, ", ".join(style_parts), fps)


def parse_json(source: str, fps: int = 24) -> ShotPlan:
    try:
        data = json.loads(source)
    except json.JSONDecodeError as e:
        raise ScriptError(f"invalid JSON: {e}") from e
    if isinstance(data, list):
        data = {"shots": data}
    if not isinstance(data, dict) or not isinstance(data.get("shots"), list):
        raise ScriptError('JSON script needs a "shots" list')
    raw_shots = []
    for i, s in enumerate(data["shots"]):
        if isinstance(s, str):
            s = {"prompt": s}
        if not isinstance(s, dict) or not str(s.get("prompt", "")).strip():
            raise ScriptError(f'shot {i + 1} needs a "prompt"')
        raw_shots.append(
            dict(
                prompt=str(s["prompt"]).strip(),
                seconds=s.get("seconds"),
                frames=s.get("frames"),
                cut=bool(s.get("cut", False)),
                image=s.get("image"),
            )
        )
    return _make_plan(raw_shots, str(data.get("style", "")), fps)


def _make_plan(raw_shots, style: str, fps: int) -> ShotPlan:
    if not raw_shots:
        raise ScriptError("script has no shots")
    plan = ShotPlan(style=style.strip(), fps=fps)
    for i, s in enumerate(raw_shots):
        image = s["image"]
        continues = i > 0 and not s["cut"] and not image
        plan.shots.append(
            Shot(
                index=i,
                text=s["prompt"],
                prompt=build_prompt(s["prompt"], style),
                num_frames=frames_for(s["seconds"], s["frames"], fps),
                continues=continues,
                image=image,
                seconds=s["seconds"],
            )
        )
    return plan


def load_script(path: str, fps: int = 24) -> ShotPlan:
    with open(path, encoding="utf-8") as f:
        source = f.read()
    if os.path.splitext(path)[1].lower() == ".json":
        plan = parse_json(source, fps)
    else:
        plan = parse_text(source, fps)
    base = os.path.dirname(os.path.abspath(path))
    for s in plan.shots:
        if s.image and not os.path.isabs(s.image):
            s.image = os.path.join(base, s.image)
    return plan


def extension_request_frames(new_frames: int, overlap_history: int) -> int:
    """Frames to ask ``extend_video`` for so that about ``new_frames`` are added.

    ``extend_video`` re-uses the last ``overlap_history`` frames of the clip it
    extends, so each request yields roughly ``num_frames - overlap_history``
    new frames.
    """
    return frames_for(frames=new_frames + overlap_history)
