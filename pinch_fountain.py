"""
Pinch Particle Fountain
========================
A creative camera app that detects a thumb–index "pinch" gesture via MediaPipe
Hands and shoots a real-time particle fountain out of the pinch point.

Architecture
------------
- Particle       : state of a single particle (position, velocity, color, life, size).
- EffectManager  : owns the particle pool — spawning, physics update, rendering.
- GestureCameraApp : camera/MediaPipe lifecycle, gesture detection, FPS, display.

Run:
    python pinch_fountain.py

Dependencies:
    pip install opencv-python mediapipe numpy
"""

from __future__ import annotations

import math
import os
import random
import time

# On Linux/Wayland OpenCV's bundled Qt often can't find the "wayland" plugin and
# the window silently fails to show. Force the widely-available xcb backend.
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
from dataclasses import dataclass, field
from typing import List, Tuple

import cv2
import mediapipe as mp
import numpy as np

# Type aliases for readability.
BGRColor = Tuple[int, int, int]
Frame = np.ndarray


# --------------------------------------------------------------------------- #
# Particle
# --------------------------------------------------------------------------- #
@dataclass
class Particle:
    """A single physics-driven particle in the fountain."""

    x: float
    y: float
    vx: float            # horizontal velocity (px/frame)
    vy: float            # vertical velocity (px/frame); negative == upward
    color: BGRColor
    size: float          # current radius in pixels
    life: float = 1.0    # normalized lifetime in [0, 1]; doubles as alpha

    # Per-particle decay so the fountain doesn't die in a single uniform pop.
    decay: float = field(default=0.0)

    def update(self, gravity: float, drag: float, shrink: float) -> None:
        """Advance physics by one frame, mutating this particle's state."""
        # Integrate velocity into position.
        self.x += self.vx
        self.y += self.vy

        # Gravity pulls vy toward positive (downward); drag bleeds horizontal speed.
        self.vy += gravity
        self.vx *= drag

        # Age the particle: shrink its body and fade its alpha together.
        self.size = max(0.0, self.size - shrink)
        self.life -= self.decay

    @property
    def is_alive(self) -> bool:
        """Dead once it has faded out or collapsed to a point."""
        return self.life > 0.0 and self.size > 0.5


# --------------------------------------------------------------------------- #
# EffectManager
# --------------------------------------------------------------------------- #
class EffectManager:
    """Owns the active particle pool: spawning, updating, and rendering."""

    def __init__(
        self,
        max_particles: int = 1200,
        gravity: float = 0.35,
        drag: float = 0.97,
        shrink: float = 0.18,
    ) -> None:
        self._particles: List[Particle] = []
        self._max_particles = max_particles
        self._gravity = gravity
        self._drag = drag
        self._shrink = shrink

        # Warm palette (BGR) sampled randomly per particle for a "fire/spark" look.
        self._palette: Tuple[BGRColor, ...] = (
            (0, 215, 255),    # gold
            (0, 140, 255),    # orange
            (80, 80, 255),    # red-pink
            (255, 200, 100),  # icy blue
            (180, 105, 255),  # magenta
        )

    @property
    def particle_count(self) -> int:
        return len(self._particles)

    def spawn(self, x: float, y: float, count: int = 18) -> None:
        """Emit `count` particles from (x, y) with an upward, fanned burst."""
        # Respect the cap so a long pinch can't grow the pool without bound.
        budget = self._max_particles - len(self._particles)
        if budget <= 0:
            return
        count = min(count, budget)

        for _ in range(count):
            # Spread mostly upward: angle near vertical with horizontal jitter.
            angle = random.uniform(-math.pi / 2 - 0.6, -math.pi / 2 + 0.6)
            speed = random.uniform(6.0, 13.0)
            self._particles.append(
                Particle(
                    x=x,
                    y=y,
                    vx=math.cos(angle) * speed,
                    vy=math.sin(angle) * speed,  # sin is negative -> upward
                    color=random.choice(self._palette),
                    size=random.uniform(3.0, 7.0),
                    life=1.0,
                    decay=random.uniform(0.012, 0.03),
                )
            )

    def update(self) -> None:
        """Step physics for every particle, dropping dead ones to free memory."""
        for p in self._particles:
            p.update(self._gravity, self._drag, self._shrink)
        # Rebuild the list with survivors only — prevents the memory leak.
        self._particles = [p for p in self._particles if p.is_alive]

    def render(self, frame: Frame) -> None:
        """Draw all particles with additive-style alpha blending onto `frame`."""
        if not self._particles:
            return

        # Draw onto a transparent overlay, then blend once — cheaper and softer
        # than per-particle addWeighted calls.
        overlay = frame.copy()
        for p in self._particles:
            cv2.circle(
                overlay,
                (int(p.x), int(p.y)),
                max(1, int(p.size)),
                p.color,
                thickness=-1,
                lineType=cv2.LINE_AA,
            )

        # Global alpha keeps blending fast; per-particle life modulates brightness
        # implicitly because faded particles are drawn smaller.
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0.0, dst=frame)


# --------------------------------------------------------------------------- #
# GestureCameraApp
# --------------------------------------------------------------------------- #
class GestureCameraApp:
    """Camera + MediaPipe Hands lifecycle, gesture detection, and display loop."""

    THUMB_TIP = 4
    INDEX_TIP = 8
    WRIST = 0
    MIDDLE_MCP = 9  # base of the middle finger; used as a hand-size reference

    def __init__(
        self,
        camera_index: int = 0,
        pinch_ratio: float = 0.45,
        window_name: str = "Pinch Particle Fountain",
        debug: bool = True,
    ) -> None:
        self._camera_index = camera_index
        # Pinch is detected RELATIVE to hand size: tip-distance < ratio * hand_span.
        # This stays correct whether the hand is near or far from the camera.
        self._pinch_ratio = pinch_ratio
        self._window_name = window_name
        self._debug = debug

        self._cap: cv2.VideoCapture | None = None
        self._effects = EffectManager()

        # MediaPipe Hands handles (initialized in `__enter__`).
        self._mp_hands = mp.solutions.hands
        self._hands = None

        # FPS tracking via exponential moving average for a stable readout.
        self._prev_time = time.perf_counter()
        self._fps = 0.0

    # --- Context-manager lifecycle so resources are always released. -------- #
    def __enter__(self) -> "GestureCameraApp":
        self._cap = cv2.VideoCapture(self._camera_index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open camera index {self._camera_index}")

        # Request a modest resolution; lower res == higher, smoother FPS.
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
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

    # --- Helpers ------------------------------------------------------------ #
    @staticmethod
    def _to_pixels(landmark, width: int, height: int) -> Tuple[int, int]:
        """Convert a normalized MediaPipe landmark to integer pixel coords."""
        return int(landmark.x * width), int(landmark.y * height)

    def _update_fps(self) -> None:
        """Refresh the smoothed FPS counter once per frame."""
        now = time.perf_counter()
        dt = now - self._prev_time
        self._prev_time = now
        if dt > 0:
            instantaneous = 1.0 / dt
            # EMA smoothing avoids a jittery on-screen number.
            self._fps = 0.9 * self._fps + 0.1 * instantaneous if self._fps else instantaneous

    def _process_hands(self, frame: Frame) -> None:
        """Detect pinches and spawn particles at each pinch midpoint."""
        height, width = frame.shape[:2]

        # MediaPipe expects RGB; mark non-writeable to avoid an internal copy.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._hands.process(rgb)

        if not result.multi_hand_landmarks:
            return

        for hand_landmarks in result.multi_hand_landmarks:
            lm = hand_landmarks.landmark
            tx, ty = self._to_pixels(lm[self.THUMB_TIP], width, height)
            ix, iy = self._to_pixels(lm[self.INDEX_TIP], width, height)
            wx, wy = self._to_pixels(lm[self.WRIST], width, height)
            mx, my = self._to_pixels(lm[self.MIDDLE_MCP], width, height)

            # Pinch distance vs. an adaptive threshold scaled to hand size.
            distance = math.hypot(ix - tx, iy - ty)
            hand_span = math.hypot(mx - wx, my - wy)  # wrist -> middle-finger base
            threshold = max(20.0, self._pinch_ratio * hand_span)
            is_pinching = distance < threshold

            mid_x = (tx + ix) * 0.5
            mid_y = (ty + iy) * 0.5

            if is_pinching:
                self._effects.spawn(mid_x, mid_y)  # emit a burst this frame

            # Debug overlay: fingertips, connecting line, live distance/threshold.
            if self._debug:
                color = (0, 255, 0) if is_pinching else (0, 0, 255)
                cv2.circle(frame, (tx, ty), 8, color, 2, cv2.LINE_AA)   # thumb
                cv2.circle(frame, (ix, iy), 8, color, 2, cv2.LINE_AA)   # index
                cv2.line(frame, (tx, ty), (ix, iy), color, 2, cv2.LINE_AA)
                cv2.putText(
                    frame,
                    f"d={distance:4.0f} thr={threshold:4.0f}",
                    (int(mid_x) + 12, int(mid_y)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                    cv2.LINE_AA,
                )

    def _draw_hud(self, frame: Frame) -> None:
        """Overlay FPS and particle count."""
        cv2.putText(
            frame,
            f"FPS: {self._fps:5.1f}",
            (12, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Particles: {self._effects.particle_count}",
            (12, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Pinch thumb + index  |  'q' to quit",
            (12, frame.shape[0] - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

    # --- Main loop ---------------------------------------------------------- #
    def run(self) -> None:
        """Blocking capture/process/render loop until 'q' is pressed."""
        assert self._cap is not None, "Use within a `with` block."

        while True:
            ok, frame = self._cap.read()
            if not ok:
                break

            # Mirror the frame BEFORE processing so coords match the display.
            frame = cv2.flip(frame, 1)

            self._process_hands(frame)   # detect pinch -> spawn particles
            self._effects.update()       # advance physics, cull dead particles
            self._effects.render(frame)  # blend particles onto the frame

            self._update_fps()
            self._draw_hud(frame)

            cv2.imshow(self._window_name, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break


def main() -> None:
    with GestureCameraApp(camera_index=0, pinch_ratio=0.45) as app:
        app.run()


if __name__ == "__main__":
    main()
