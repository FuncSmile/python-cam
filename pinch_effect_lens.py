"""
Pinch Effect Lens
=================
A creative camera app: pinch your thumb + index finger to summon a rectangular
"effect lens" that follows your hand. Inside the box a real-time filter is
applied — switch between Comic, Thermal, Cyberpunk, Sketch and Pixelate looks.

Controls
--------
- Pinch (thumb + index)      : summon / drag the lens box
- 'n' / 'p'                  : next / previous effect
- '1'..'5'                   : jump straight to an effect
- 'h'                        : hide the lens
- 'q'                        : quit

Architecture
------------
- Effect (+ subclasses) : a single image filter, applied to a small ROI.
- EffectLens            : the movable box — geometry, current effect, rendering.
- GestureCameraApp      : camera/MediaPipe lifecycle, pinch detection, input, FPS.

Run:
    ./creative_cam/bin/python pinch_effect_lens.py

Dependencies:
    pip install opencv-python mediapipe numpy   (mediapipe==0.10.21 for solutions API)
"""

from __future__ import annotations

import abc
import math
import os
import time
from typing import List, Tuple

# OpenCV's bundled Qt often can't find the Wayland plugin on Linux and the
# window silently fails to show. Force the widely-available xcb backend.
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import mediapipe as mp
import numpy as np

# Type aliases for readability.
BGRColor = Tuple[int, int, int]
Frame = np.ndarray


def _at_reduced_scale(roi: Frame, fn, max_side: int = 360) -> Frame:
    """Run a slow filter `fn` on a downscaled ROI, then upscale back.

    Keeps expensive effects (bilateral, stylization) at a bounded cost so FPS
    stays stable no matter how big the lens box is.
    """
    h, w = roi.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return fn(roi)
    scale = max_side / longest
    small = cv2.resize(roi, (max(1, int(w * scale)), max(1, int(h * scale))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(fn(small), (w, h), interpolation=cv2.INTER_LINEAR)


# --------------------------------------------------------------------------- #
# Effects
# --------------------------------------------------------------------------- #
class Effect(abc.ABC):
    """Base class for a filter applied to a region of interest (ROI)."""

    name: str = "effect"
    accent: BGRColor = (255, 255, 255)  # border/label color for this effect
    # Internal processing is capped to this longest-side (px) for stable FPS;
    # heavier filters override it lower. Rendering handles the down/up scaling.
    max_side: int = 384

    @abc.abstractmethod
    def apply(self, roi: Frame) -> Frame:
        """Return a processed copy/version of `roi` (same H x W x 3, uint8)."""
        raise NotImplementedError


class BloomEffect(Effect):
    """Dreamy ethereal glow: highlights bloom into a soft haze."""

    name = "BLOOM"
    accent = (240, 220, 200)

    def apply(self, roi: Frame) -> Frame:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        mask = cv2.threshold(gray, 170, 255, cv2.THRESH_BINARY)[1]
        bright = cv2.bitwise_and(roi, roi, mask=mask)
        bloom = cv2.GaussianBlur(bright, (0, 0), 15).astype(np.float32)
        out = roi.astype(np.float32) * 0.55 + bloom * 0.45
        return np.clip(out, 0, 255).astype(np.uint8)


class NoirEffect(Effect):
    """High-contrast monochrome with film grain and dramatic vignette."""

    name = "NOIR"
    accent = (160, 160, 160)

    def __init__(self) -> None:
        super().__init__()
        self._clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    def apply(self, roi: Frame) -> Frame:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = self._clahe.apply(gray)
        gray = cv2.addWeighted(gray, 1.2, np.zeros_like(gray), 0, -15)
        gray = np.clip(gray, 0, 255).astype(np.uint8)
        h, w = gray.shape
        ky = cv2.getGaussianKernel(h, h * 0.5)
        kx = cv2.getGaussianKernel(w, w * 0.5)
        vignette = (ky @ kx.T)
        vignette = (vignette / vignette.max()).astype(np.float32)
        gray = (gray.astype(np.float32) * (0.45 + 0.55 * vignette)).astype(np.uint8)
        noise = np.random.randint(0, 10, gray.shape, dtype=np.uint8)
        gray = cv2.add(gray, noise)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


class RetroEffect(Effect):
    """Warm analog film: amber tones, soft grain, and vintage vignette."""

    name = "RETRO"
    accent = (100, 170, 220)

    def apply(self, roi: Frame) -> Frame:
        img = roi.astype(np.float32)
        b, g, r = img[..., 0], img[..., 1], img[..., 2]
        r = np.clip(r * 1.08, 0, 255)
        g = np.clip(g * 0.95, 0, 255)
        b = np.clip(b * 0.82, 0, 255)
        out = np.stack([b, g, r], axis=-1).astype(np.uint8)
        h, w = roi.shape[:2]
        ky = cv2.getGaussianKernel(h, h * 0.55)
        kx = cv2.getGaussianKernel(w, w * 0.55)
        vignette = (ky @ kx.T)
        vignette = (vignette / vignette.max())[..., None]
        out = (out.astype(np.float32) * (0.4 + 0.6 * vignette)).astype(np.uint8)
        noise = np.random.randint(0, 6, out.shape, dtype=np.uint8)
        out = cv2.add(out, noise)
        return out


class AuroraEffect(Effect):
    """Iridescent prismatic shift with chromatic glow."""

    name = "AURORA"
    accent = (200, 150, 255)

    def apply(self, roi: Frame) -> Frame:
        h, w = roi.shape[:2]
        b, g, r = cv2.split(roi)
        shift = max(2, w // 50)
        r = np.roll(r, shift, axis=1)
        b = np.roll(b, -shift, axis=1)
        out = cv2.merge((b, g, r))
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        mask = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)[1]
        bloom = cv2.GaussianBlur(cv2.bitwise_and(out, out, mask=mask), (0, 0), 12)
        out = cv2.addWeighted(out, 0.8, bloom, 0.5, 0.0)
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + 8) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] * 1.2, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


class InkEffect(Effect):
    """Dark ink-wash: desaturated, deep shadows, soft bleeding edges."""

    name = "INK"
    accent = (80, 80, 80)
    max_side = 256

    def apply(self, roi: Frame) -> Frame:
        smooth = cv2.pyrMeanShiftFiltering(roi, sp=8, sr=25, maxLevel=2)
        gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        gray = cv2.addWeighted(gray, 1.0, np.zeros_like(gray), 0, -35)
        gray = np.clip(gray, 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] = hsv[..., 1] * 0.35
        hsv[..., 2] = gray.astype(np.float32)
        return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)


class AnimeEffect(Effect):
    """Cel-shaded anime: flat color fields, clean thin outlines, vibrant hues."""

    name = "ANIME"
    accent = (255, 200, 100)

    def apply(self, roi: Frame) -> Frame:
        smooth = cv2.bilateralFilter(roi, d=5, sigmaColor=50, sigmaSpace=50)
        hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV).astype(np.float32)
        bucket = 64
        hsv[..., 2] = hsv[..., 2] // bucket * bucket + bucket // 2
        hsv[..., 2] = np.clip(hsv[..., 2], 0, 255)
        hsv[..., 1] = np.clip(hsv[..., 1] * 1.15, 0, 255)
        flat = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        gray = cv2.medianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 5)
        edges = cv2.Canny(gray, 30, 90)
        flat[edges > 0] = (30, 30, 30)
        return flat


class NeonEffect(Effect):
    """Neon glow: bright edge cores with colored bloom on a dark canvas."""

    name = "NEON"
    accent = (255, 255, 0)

    _CORE: BGRColor = (255, 255, 0)
    _GLOW: BGRColor = (200, 0, 255)

    def apply(self, roi: Frame) -> Frame:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)
        edges = cv2.Canny(gray, 40, 100)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=2)

        core = np.zeros_like(roi)
        core[edges > 0] = self._CORE
        halo = np.zeros_like(roi)
        halo[edges > 0] = self._GLOW
        halo = cv2.GaussianBlur(halo, (0, 0), 12)

        bg = (roi * 0.06).astype(np.uint8)
        out = cv2.add(bg, halo)
        return cv2.add(out, core)


class DitoneEffect(Effect):
    """Modern duotone: luminance mapped onto a custom two-color gradient."""

    name = "DITONE"
    accent = (200, 150, 255)

    _SHADOW = np.array([30, 20, 90], dtype=np.float32)
    _HIGHLIGHT = np.array([210, 190, 255], dtype=np.float32)

    def apply(self, roi: Frame) -> Frame:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)[..., None] / 255.0
        return (self._SHADOW * (1.0 - gray) + self._HIGHLIGHT * gray).astype(np.uint8)


class PrismEffect(Effect):
    """RGB split with artistic chromatic aberration and subtle glow."""

    name = "PRISM"
    accent = (255, 120, 200)

    def apply(self, roi: Frame) -> Frame:
        h, w = roi.shape[:2]
        b, g, r = cv2.split(roi)
        shift = max(2, w // 35)
        r = np.roll(r, shift, axis=1)
        b = np.roll(b, -shift, axis=1)
        out = cv2.merge((b, g, r))
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        mask = cv2.threshold(gray, 165, 255, cv2.THRESH_BINARY)[1]
        bloom = cv2.GaussianBlur(cv2.bitwise_and(roi, roi, mask=mask), (0, 0), 14)
        out = cv2.addWeighted(out, 0.75, bloom, 0.45, 0.0)
        return out


# --------------------------------------------------------------------------- #
# EffectLens
# --------------------------------------------------------------------------- #
def _clamp_rect(rect, frame: Frame) -> Tuple[int, int, int, int]:
    """Clamp (x1, y1, x2, y2) to the frame as ordered ints."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in rect)
    x1, x2 = sorted((max(0, min(x1, w)), max(0, min(x2, w))))
    y1, y2 = sorted((max(0, min(y1, h)), max(0, min(y2, h))))
    return x1, y1, x2, y2


def _draw_border(frame: Frame, x1: int, y1: int, x2: int, y2: int, selected: bool) -> None:
    """Minimal 1px gray outline (a touch lighter when the lens is selected)."""
    color = (200, 200, 200) if selected else (140, 140, 140)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)


class Lens:
    """A single committed rectangle that filters whatever is inside it."""

    def __init__(self, rect: Tuple[float, float, float, float], effect_index: int = 0) -> None:
        self.rect: List[float] = list(rect)  # (x1, y1, x2, y2)
        self.effect_index = effect_index

    def contains(self, x: float, y: float) -> bool:
        """True if (x, y) lies inside this lens (for grab hit-testing)."""
        return self.rect[0] <= x <= self.rect[2] and self.rect[1] <= y <= self.rect[3]

    def center(self) -> Tuple[float, float]:
        return (self.rect[0] + self.rect[2]) / 2.0, (self.rect[1] + self.rect[3]) / 2.0

    def translate(self, dx: float, dy: float) -> None:
        """Move the whole rectangle by (dx, dy), keeping its size."""
        self.rect[0] += dx
        self.rect[1] += dy
        self.rect[2] += dx
        self.rect[3] += dy

    def render(self, frame: Frame, effects: List[Effect], selected: bool) -> None:
        x1, y1, x2, y2 = _clamp_rect(self.rect, frame)
        if x2 - x1 < 4 or y2 - y1 < 4:  # too small to be useful
            return
        effect = effects[self.effect_index]
        # Process at a bounded resolution (per-effect cap) -> stable FPS on big boxes.
        frame[y1:y2, x1:x2] = _at_reduced_scale(
            frame[y1:y2, x1:x2], effect.apply, effect.max_side)
        _draw_border(frame, x1, y1, x2, y2, selected)


class LensManager:
    """Owns many lenses: drafting new ones, selection, and per-lens effects."""

    def __init__(self) -> None:
        self._effects: List[Effect] = [
            BloomEffect(),
            NoirEffect(),
            RetroEffect(),
            AuroraEffect(),
            InkEffect(),
            AnimeEffect(),
            NeonEffect(),
            DitoneEffect(),
            PrismEffect(),
        ]
        self._lenses: List[Lens] = []
        self._selected = -1                       # index into _lenses, -1 = none
        self._default_effect = 0                  # effect a brand-new lens starts with
        self._draft: List[float] | None = None    # rect being drawn this gesture

        # One-hand drag state.
        self._dragging = -1                       # index of grabbed lens, -1 = none
        self._last_drag: Tuple[float, float] | None = None  # previous pinch point

    # --- Drafting (two-hand drawing) --------------------------------------- #
    def update_draft(self, p1: Tuple[float, float], p2: Tuple[float, float]) -> None:
        """Live-update the rectangle currently being drawn from two pinch points."""
        target = [min(p1[0], p2[0]), min(p1[1], p2[1]),
                  max(p1[0], p2[0]), max(p1[1], p2[1])]
        if self._draft is None:
            self._draft = target            # snap on first frame of the gesture
        else:
            for i in range(4):              # then smooth to damp jitter
                self._draft[i] += (target[i] - self._draft[i]) * 0.5

    def commit_draft(self) -> None:
        """Finish the current gesture: turn the draft into a permanent lens."""
        if self._draft is None:
            return
        x1, y1, x2, y2 = self._draft
        if x2 - x1 >= 20 and y2 - y1 >= 20:     # ignore accidental tiny boxes
            self._lenses.append(Lens(tuple(self._draft), self._default_effect))
            self._selected = len(self._lenses) - 1
        self._draft = None

    @property
    def is_drafting(self) -> bool:
        return self._draft is not None

    # --- Selection & effects ----------------------------------------------- #
    def cycle_selection(self, step: int) -> None:
        if self._lenses:
            self._selected = (self._selected + step) % len(self._lenses)

    def set_effect(self, idx: int) -> None:
        """Apply an effect to the selected lens and remember it for new ones."""
        if 0 <= idx < len(self._effects):
            self._default_effect = idx
            if 0 <= self._selected < len(self._lenses):
                self._lenses[self._selected].effect_index = idx

    def step_effect(self, step: int) -> None:
        self.set_effect((self._default_effect + step) % len(self._effects))

    def delete_selected(self) -> None:
        if 0 <= self._selected < len(self._lenses):
            self._lenses.pop(self._selected)
            self._selected = len(self._lenses) - 1

    def clear(self) -> None:
        self._lenses.clear()
        self._selected = -1

    # --- One-hand drag & drop ---------------------------------------------- #
    def _hit_test(self, x: float, y: float, margin: float = 30.0) -> int:
        """Topmost lens near the point (search last-drawn first), or -1.

        A grab margin makes it forgiving: you can pinch slightly outside a frame
        and still grab it.
        """
        for i in range(len(self._lenses) - 1, -1, -1):
            r = self._lenses[i].rect
            if (r[0] - margin <= x <= r[2] + margin
                    and r[1] - margin <= y <= r[3] + margin):
                return i
        return -1

    def grab_or_move(self, point: Tuple[float, float]) -> None:
        """Grab the lens under the pinch, or move the already-grabbed one."""
        if self._dragging < 0:
            idx = self._hit_test(*point)
            if idx >= 0:                       # only grabs when over a frame
                self._dragging = idx
                self._selected = idx
                self._last_drag = point
        elif self._last_drag is not None:
            dx = point[0] - self._last_drag[0]
            dy = point[1] - self._last_drag[1]
            self._lenses[self._dragging].translate(dx, dy)
            self._last_drag = point

    @property
    def is_dragging(self) -> bool:
        return self._dragging >= 0

    def dragged_center(self) -> Tuple[float, float] | None:
        if self._dragging >= 0:
            return self._lenses[self._dragging].center()
        return None

    def drop(self, delete: bool) -> None:
        """Release the grabbed lens; delete it if dropped over the trash zone."""
        if self._dragging >= 0 and delete:
            self._lenses.pop(self._dragging)
            self._selected = len(self._lenses) - 1
        self._dragging = -1
        self._last_drag = None

    def cancel_drag(self) -> None:
        self._dragging = -1
        self._last_drag = None

    # --- Status & rendering ------------------------------------------------ #
    @property
    def count(self) -> int:
        return len(self._lenses)

    @property
    def selected_name(self) -> str:
        if 0 <= self._selected < len(self._lenses):
            return self._effects[self._lenses[self._selected].effect_index].name
        return self._effects[self._default_effect].name

    @property
    def effect_count(self) -> int:
        return len(self._effects)

    @property
    def effect_names(self) -> List[str]:
        return [e.name for e in self._effects]

    @property
    def current_effect_index(self) -> int:
        """Effect index of the selected lens (or the default for new lenses)."""
        if 0 <= self._selected < len(self._lenses):
            return self._lenses[self._selected].effect_index
        return self._default_effect

    def render(self, frame: Frame) -> None:
        # Committed lenses first (selected one drawn highlighted).
        for i, lens in enumerate(self._lenses):
            lens.render(frame, self._effects, selected=(i == self._selected))
        # The in-progress draft preview on top, with its prospective effect.
        if self._draft is not None:
            x1, y1, x2, y2 = _clamp_rect(self._draft, frame)
            if x2 - x1 >= 4 and y2 - y1 >= 4:
                effect = self._effects[self._default_effect]
                frame[y1:y2, x1:x2] = _at_reduced_scale(
                    frame[y1:y2, x1:x2], effect.apply, effect.max_side)
                _draw_border(frame, x1, y1, x2, y2, selected=True)


# --------------------------------------------------------------------------- #
# EffectMenu
# --------------------------------------------------------------------------- #
class EffectMenu:
    """A point-and-dwell menu: hover your fingertip over a chip to pick an effect.

    Lives in a fixed strip on the right edge, so it only reacts when you point
    there — it never interferes with pinch/drag anywhere else on screen. Selection
    needs a short dwell (hover hold), which rules out accidental brushes.
    """

    DWELL = 11            # frames the fingertip must hover a chip to select it
    CHIP_W = 168
    CHIP_H = 38
    GAP = 7

    def __init__(self) -> None:
        self._rects: List[Tuple[int, int, int, int]] = []
        self._hover = -1
        self._progress = 0

    def reset(self) -> None:
        self._hover = -1
        self._progress = 0

    def layout(self, frame: Frame, count: int) -> None:
        """Recompute chip rectangles for the current frame size and effect count."""
        h, w = frame.shape[:2]
        x2 = w - 12
        x1 = x2 - self.CHIP_W
        total = count * self.CHIP_H + (count - 1) * self.GAP
        y0 = max(78, (h - total) // 2)
        self._rects = [
            (x1, y0 + i * (self.CHIP_H + self.GAP),
             x2, y0 + i * (self.CHIP_H + self.GAP) + self.CHIP_H)
            for i in range(count)
        ]

    def update(self, point: Tuple[float, float] | None) -> int:
        """Feed the pointing fingertip; return a selected index once dwell completes."""
        idx = -1
        if point is not None:
            for i, (x1, y1, x2, y2) in enumerate(self._rects):
                if x1 <= point[0] <= x2 and y1 <= point[1] <= y2:
                    idx = i
                    break
        if idx >= 0 and idx == self._hover:
            self._progress += 1
            if self._progress >= self.DWELL:
                self._progress = 0
                return idx
        else:                       # moved to a new chip / off the menu -> restart
            self._hover = idx
            self._progress = 0
        return -1

    def draw(self, frame: Frame, names: List[str], current: int) -> None:
        for i, (x1, y1, x2, y2) in enumerate(self._rects):
            selected = (i == current)
            hovered = (i == self._hover)
            bg = (60, 60, 60) if not selected else (40, 110, 40)
            cv2.rectangle(frame, (x1, y1), (x2, y2), bg, -1)
            # Dwell progress fills the chip left-to-right while hovering.
            if hovered and self._progress > 0:
                fill = int((x2 - x1) * self._progress / self.DWELL)
                cv2.rectangle(frame, (x1, y1), (x1 + fill, y2), (0, 180, 255), -1)
            border = (255, 255, 255) if (selected or hovered) else (130, 130, 130)
            cv2.rectangle(frame, (x1, y1), (x2, y2), border, 1, cv2.LINE_AA)
            cv2.putText(frame, f"{i + 1} {names[i]}", (x1 + 8, y2 - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# GestureCameraApp
# --------------------------------------------------------------------------- #
class GestureCameraApp:
    """Camera + MediaPipe Hands lifecycle, pinch detection, input, display."""

    THUMB_TIP = 4
    INDEX_TIP = 8
    WRIST = 0
    MIDDLE_MCP = 9      # base of the middle finger; hand-size reference
    DRAG_GRACE = 6      # frames a drag survives without a detected pinch
    DETECT_WIDTH = 640  # downscaled width fed to MediaPipe (landmarks are normalized)

    def __init__(
        self,
        camera_index: int = 0,
        pinch_ratio: float = 0.45,
        window_name: str = "Pinch Effect Lens",
        detect_every: int = 1,
    ) -> None:
        self._camera_index = camera_index
        self._pinch_ratio = pinch_ratio
        self._window_name = window_name
        # Run hand detection every Nth frame; reuse landmarks between detections.
        # 1 = detect every frame (best tracking). On a 60fps camera, 2 lets the
        # display run 60fps while tracking updates at 30Hz.
        self._detect_every = max(1, detect_every)
        self._frame_count = 0
        self._last_result = None

        self._cap: cv2.VideoCapture | None = None
        self._lenses = LensManager()  # holds every frame created this session

        self._mp_hands = mp.solutions.hands
        self._hands = None

        # True while a two-hand draw is in progress; blocks drag until full release.
        self._drawing = False
        self._trash: Tuple[int, int, int, int] = (0, 0, 0, 0)  # set per frame
        # Drag stays alive through brief pinch dropouts (MediaPipe flicker).
        self._drag_lost = 0
        self._last_pinch: Tuple[float, float] | None = None

        # Point-and-dwell effect menu (region-bound, no interference elsewhere).
        self._menu = EffectMenu()
        self._fx_flash = 0           # frames left to flash the new effect name

        self._prev_time = time.perf_counter()
        self._fps = 0.0

    # --- Lifecycle --------------------------------------------------------- #
    def __enter__(self) -> "GestureCameraApp":
        self._cap = cv2.VideoCapture(self._camera_index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open camera index {self._camera_index}")
        # MJPG lets most webcams actually deliver 30 fps at 720p (YUYV caps low).
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self._cap.set(cv2.CAP_PROP_FPS, 60)  # used if the camera supports it; caps at 30 otherwise
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always grab the freshest frame

        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,        # need both hands: one pinch per corner
            model_complexity=0,     # lite model: big speed-up, plenty for fingertips
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        return self

    def __exit__(self, *exc: object) -> None:
        if self._hands is not None:
            self._hands.close()
        if self._cap is not None:
            self._cap.release()
        cv2.destroyAllWindows()

    # --- Helpers ----------------------------------------------------------- #
    @staticmethod
    def _to_pixels(landmark, width: int, height: int) -> Tuple[int, int]:
        return int(landmark.x * width), int(landmark.y * height)

    def _update_fps(self) -> None:
        now = time.perf_counter()
        dt = now - self._prev_time
        self._prev_time = now
        if dt > 0:
            inst = 1.0 / dt
            self._fps = 0.9 * self._fps + 0.1 * inst if self._fps else inst

    def _pinch_point(self, lm, width: int, height: int) -> Tuple[float, float] | None:
        """Return the pinch midpoint for one hand, or None if it isn't pinching."""
        tx, ty = self._to_pixels(lm[self.THUMB_TIP], width, height)
        ix, iy = self._to_pixels(lm[self.INDEX_TIP], width, height)
        wx, wy = self._to_pixels(lm[self.WRIST], width, height)
        mx, my = self._to_pixels(lm[self.MIDDLE_MCP], width, height)

        # Adaptive threshold: scales with hand size, so near/far both work.
        distance = math.hypot(ix - tx, iy - ty)
        threshold = max(20.0, self._pinch_ratio * math.hypot(mx - wx, my - wy))
        if distance >= threshold:
            return None
        return (tx + ix) * 0.5, (ty + iy) * 0.5

    @staticmethod
    def _fingers_up(lm) -> Tuple[bool, bool, bool, bool]:
        """Index/middle/ring/pinky extended? (tip above its PIP joint, mirror-safe)."""
        return (
            lm[8].y < lm[6].y,    # index
            lm[12].y < lm[10].y,  # middle
            lm[16].y < lm[14].y,  # ring
            lm[20].y < lm[18].y,  # pinky
        )

    def _pointer(self, result, width: int, height: int) -> Tuple[float, float] | None:
        """Index-fingertip of the first non-pinching, pointing hand, else None."""
        if result.multi_hand_landmarks:
            for hand in result.multi_hand_landmarks:
                lm = hand.landmark
                if self._pinch_point(lm, width, height) is not None:
                    continue  # pinching hand is reserved for drag/draw
                index, _middle, _ring, _pinky = self._fingers_up(lm)
                if index:     # finger raised = "pointing"
                    return lm[self.INDEX_TIP].x * width, lm[self.INDEX_TIP].y * height
        return None

    def _point_in_trash(self, point: Tuple[float, float] | None) -> bool:
        if point is None:
            return False
        x1, y1, x2, y2 = self._trash
        return x1 <= point[0] <= x2 and y1 <= point[1] <= y2

    def _detect_pinch(self, frame: Frame) -> None:
        """Gesture router: 2 hands = draw new frame, 1 hand = drag/drop a frame."""
        height, width = frame.shape[:2]

        # Detect every Nth frame; reuse the last result in between (cheap frames
        # let the display outrun the detector on high-fps cameras).
        self._frame_count += 1
        if self._last_result is None or self._frame_count % self._detect_every == 0:
            # Run detection on a downscaled copy -> much faster. Landmarks are
            # normalized [0,1], so they still map onto the full-res frame unchanged.
            if width > self.DETECT_WIDTH:
                small = cv2.resize(frame, (self.DETECT_WIDTH,
                                           int(height * self.DETECT_WIDTH / width)),
                                   interpolation=cv2.INTER_AREA)
            else:
                small = frame
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            self._last_result = self._hands.process(rgb)
        result = self._last_result

        corners: List[Tuple[float, float]] = []
        if result.multi_hand_landmarks:
            corners = [
                p for hand in result.multi_hand_landmarks
                if (p := self._pinch_point(hand.landmark, width, height)) is not None
            ]

        n = len(corners)
        if n >= 1:
            self._last_pinch = corners[0]  # remember for trash test during dropouts

        if n >= 2:
            # DRAW mode: both hands pinching define the new frame's corners.
            self._lenses.cancel_drag()
            self._lenses.update_draft(corners[0], corners[1])
            self._drawing = True
            self._drag_lost = 0
        elif n == 1 and not self._drawing:
            # DRAG mode: one hand grabs the frame it's inside and moves it.
            self._lenses.grab_or_move(corners[0])
            self._drag_lost = 0
        else:
            # No usable single pinch this frame (released, or finishing a draw).
            if self._lenses.is_drafting:
                self._lenses.commit_draft()
            if self._lenses.is_dragging:
                # Keep holding through brief flicker; only drop after the grace.
                self._drag_lost += 1
                if self._drag_lost > self.DRAG_GRACE:
                    over_trash = self._point_in_trash(self._last_pinch)
                    self._lenses.drop(delete=over_trash)
                    self._drag_lost = 0
            if n == 0:
                self._drawing = False  # only fully reset once both hands open

        # Point-and-dwell effect menu (skipped while drawing a new frame).
        self._menu.layout(frame, self._lenses.effect_count)
        if self._drawing:
            self._menu.reset()
        else:
            pointer = self._pointer(result, width, height)
            chosen = self._menu.update(pointer)
            if chosen >= 0:
                self._lenses.set_effect(chosen)
                self._fx_flash = 18  # briefly show the new effect name
            # Draw a cursor dot so the user sees where they're pointing.
            if pointer is not None:
                cv2.circle(frame, (int(pointer[0]), int(pointer[1])), 7,
                           (0, 180, 255), -1, cv2.LINE_AA)

        # Show a dot on each active pinch so the user sees the grab/corner points.
        for (px, py) in corners:
            in_trash = self._lenses.is_dragging and self._point_in_trash((px, py))
            cv2.circle(frame, (int(px), int(py)), 11,
                       (0, 0, 255) if in_trash else (0, 255, 0), 2, cv2.LINE_AA)

    def _draw_trash(self, frame: Frame) -> None:
        """Draw the drop-to-delete zone; lights up when the pinch hovers it."""
        h, w = frame.shape[:2]
        # Wide, tall band along the bottom -> easy to steer a pinch into.
        half_w = int(w * 0.22)
        self._trash = (w // 2 - half_w, h - 150, w // 2 + half_w, h - 40)
        x1, y1, x2, y2 = self._trash

        # Hover is decided by the HAND (pinch point), not the frame centre.
        hovering = self._lenses.is_dragging and self._point_in_trash(self._last_pinch)
        color = (0, 0, 255) if hovering else (90, 90, 200)

        # Blend only inside the trash rectangle (no full-frame copy -> faster).
        alpha = 0.5 if hovering else 0.22
        roi = frame[y1:y2, x1:x2]
        roi[:] = cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, color), alpha, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        label = "RELEASE TO DELETE" if hovering else "DRAG FRAME HERE = DELETE"
        size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        cv2.putText(frame, label, ((x1 + x2 - size[0]) // 2, (y1 + y2) // 2 + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    def _handle_key(self, key: int) -> bool:
        """Process a keypress. Returns False when the app should quit."""
        if key == ord("q"):
            return False
        if key == ord("n"):
            self._lenses.step_effect(+1)        # next effect on selected frame
        elif key == ord("p"):
            self._lenses.step_effect(-1)        # previous effect
        elif key == ord("\t"):
            self._lenses.cycle_selection(+1)     # Tab: select next frame
        elif key in (8, 127, ord("x")):          # Backspace/Del/x: remove frame
            self._lenses.delete_selected()
        elif key == ord("c"):
            self._lenses.clear()                 # clear all frames
        elif ord("1") <= key <= ord("9"):
            self._lenses.set_effect(key - ord("1"))
        return True

    def _draw_hud(self, frame: Frame) -> None:
        cv2.putText(frame, f"FPS: {self._fps:5.1f}   Frames: {self._lenses.count}",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Effect: {self._lenses.selected_name}", (12, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame,
                    "2 hands=new  1 hand=drag  trash=delete  point at menu (right) to pick effect  q=quit",
                    (12, frame.shape[0] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1, cv2.LINE_AA)

        # Big transient flash of the effect name when it changes.
        if self._fx_flash > 0:
            self._fx_flash -= 1
            name = self._lenses.selected_name
            size = cv2.getTextSize(name, cv2.FONT_HERSHEY_DUPLEX, 1.6, 3)[0]
            org = ((frame.shape[1] - size[0]) // 2, 110)
            cv2.putText(frame, name, org, cv2.FONT_HERSHEY_DUPLEX, 1.6,
                        (255, 255, 255), 3, cv2.LINE_AA)

    # --- Main loop --------------------------------------------------------- #
    def run(self) -> None:
        assert self._cap is not None, "Use within a `with` block."

        while True:
            ok, frame = self._cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror before processing

            self._draw_trash(frame)     # set trash zone, draw it (under the frames)
            self._detect_pinch(frame)   # route gestures: draw / drag / drop / point
            self._lenses.render(frame)  # apply each frame's effect
            self._menu.draw(frame, self._lenses.effect_names,
                            self._lenses.current_effect_index)  # effect palette

            self._update_fps()
            self._draw_hud(frame)

            cv2.imshow(self._window_name, frame)
            if not self._handle_key(cv2.waitKey(1) & 0xFF):
                break


def main() -> None:
    with GestureCameraApp(camera_index=0, pinch_ratio=0.45) as app:
        app.run()


if __name__ == "__main__":
    main()
