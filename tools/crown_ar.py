from __future__ import annotations

import math
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

try:
    import winsound
except ImportError:  # pragma: no cover - Windows-only nicety
    winsound = None


PointF = Tuple[float, float]


@dataclass
class HeadTrack:
    detected: bool = False
    confidence: float = 0.0
    face_center: Optional[PointF] = None
    head_top_anchor: Optional[PointF] = None
    head_width: float = 0.0


@dataclass
class HandTrack:
    left_detected: bool = False
    right_detected: bool = False
    left_center: Optional[PointF] = None
    right_center: Optional[PointF] = None


@dataclass
class GestureState:
    mode: str
    crown_visible: bool
    crown_triggered_this_frame: bool
    easter_egg_triggered_this_frame: bool
    show_goat_text: bool
    hold_progress: float
    goat_progress: float
    holding_active: bool
    status_text: str


@dataclass
class CrownTheme:
    name: str
    crown_image: np.ndarray
    progress_rgb: Tuple[int, int, int]
    glow_bgr: Tuple[int, int, int]


class CrownAR:
    FACE_TOP = 10
    FACE_CHIN = 152
    FACE_LEFT = 234
    FACE_RIGHT = 454

    FACE_MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    )
    HAND_MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    )

    def __init__(self) -> None:
        self.window_title = "Gesture Crown AR"
        self.capture = cv2.VideoCapture(0)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.capture.isOpened():
            raise RuntimeError("Unable to open the default camera.")

        face_model = self._ensure_model("face_landmarker.task", self.FACE_MODEL_URL)
        hand_model = self._ensure_model("hand_landmarker.task", self.HAND_MODEL_URL)

        self.face_landmarker = FaceLandmarker.create_from_options(
            FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(face_model)),
                running_mode=RunningMode.VIDEO,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                num_faces=1,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
        )
        self.hand_landmarker = HandLandmarker.create_from_options(
            HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(hand_model)),
                running_mode=RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.45,
                min_hand_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
        )

        self.current_frame_shape: Optional[Tuple[int, int, int]] = None
        self.last_time = time.perf_counter()

        self.ui_font = self._load_ui_font(24, bold=False)
        self.hero_font = self._load_ui_font(92, bold=True)
        self.small_font = self._load_ui_font(18, bold=False)

        self.base_crown_image = self._load_rgba_asset(
            [
                Path(__file__).resolve().parent / "crown.png",
                Path.cwd() / "tools" / "crown.png",
                Path.cwd() / "crown.png",
                Path.cwd() / "public" / "crown.png",
            ],
            fallback=self._generate_fallback_crown(),
        )
        assert self.base_crown_image is not None
        self.goat_overlay = self._load_rgba_asset(
            [
                Path(__file__).resolve().parent / "goat_overlay.png",
                Path.cwd() / "tools" / "goat_overlay.png",
            ],
            fallback=None,
        )
        self.crown_themes = self._build_crown_themes(self.base_crown_image)
        self.active_theme_index = 0
        self.capture_dir = Path.cwd() / "captures"
        self.capture_dir.mkdir(exist_ok=True)
        self.toast_message = ""
        self.toast_until_ms = 0
        self.pending_auto_capture_due_ms: Optional[int] = None
        self.pending_auto_capture_prefix: Optional[str] = None
        self.capture_flash_started_ms = -1
        self.capture_flash_duration_ms = 220
        self.capture_flash_peak_alpha = 0.42

        self.head_history: list[Tuple[float, float, float, float, float]] = []

        self.crown_hold_ms = 450
        self.easter_egg_ms = 10000
        self.release_ms = 3000
        self.cooldown_ms = 1000
        self.hold_grace_ms = 250
        self.crown_spawn_ms = 220
        self.crown_flash_ms = 420
        self.goat_fade_in_ms = 220
        self.goat_hold_ms = 1600
        self.goat_fade_out_ms = 420

        self.hold_started_ms: Optional[int] = None
        self.last_hold_seen_ms: Optional[int] = None
        self.crown_session_active = False
        self.goat_triggered_in_session = False
        self.crown_spawn_started_ms = 0
        self.crown_flash_started_ms = 0
        self.crown_release_until_ms = 0
        self.goat_started_ms = 0
        self.goat_visible_until_ms = 0
        self.cooldown_until_ms = 0

    def _theme_slug(self) -> str:
        theme_name = self.crown_themes[self.active_theme_index].name.lower()
        return theme_name.replace(" ", "_")

    def _ensure_model(self, filename: str, url: str) -> Path:
        model_path = Path(__file__).resolve().parent / filename
        if model_path.exists():
            return model_path
        urllib.request.urlretrieve(url, model_path)
        return model_path

    def _load_ui_font(
        self, size: int, bold: bool
    ) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        font_candidates = [
            Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
            Path("C:/Windows/Fonts/simhei.ttf"),
            Path("C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf"),
            Path("C:/Windows/Fonts/seguiemj.ttf"),
        ]
        for font_path in font_candidates:
            if font_path.exists():
                try:
                    return ImageFont.truetype(str(font_path), size)
                except OSError:
                    continue
        return ImageFont.load_default()

    def _load_rgba_asset(
        self, paths: list[Path], fallback: Optional[np.ndarray]
    ) -> Optional[np.ndarray]:
        for asset_path in paths:
            if asset_path.exists():
                image = cv2.imread(str(asset_path), cv2.IMREAD_UNCHANGED)
                if image is None:
                    continue
                if image.ndim == 3 and image.shape[2] == 4:
                    return image
        return fallback

    def _generate_fallback_crown(self) -> np.ndarray:
        image = Image.new("RGBA", (360, 220), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        gold = (233, 189, 63, 255)
        shadow = (149, 102, 17, 255)
        ruby = (195, 39, 55, 255)

        draw.rounded_rectangle((44, 150, 316, 198), radius=20, fill=gold, outline=shadow, width=8)
        spikes = [
            [(48, 154), (100, 66), (150, 154)],
            [(118, 154), (180, 18), (242, 154)],
            [(210, 154), (260, 72), (312, 154)],
        ]
        for spike in spikes:
            draw.polygon(spike, fill=gold, outline=shadow)
        draw.ellipse((165, 72, 195, 102), fill=ruby)
        return cv2.cvtColor(np.array(image), cv2.COLOR_RGBA2BGRA)

    def _stylize_crown(self, base: np.ndarray, mode: str) -> np.ndarray:
        bgr = base[:, :, :3].astype(np.float32)
        alpha = base[:, :, 3:4].copy()
        gray = cv2.cvtColor(base[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        gray3 = gray[:, :, None]
        highlights = np.clip((gray3 - 0.70) / 0.30, 0.0, 1.0)

        if mode == "gold":
            out = np.clip(bgr * 1.06 + np.array([0.0, 10.0, 18.0], dtype=np.float32), 0, 255)
        elif mode == "ice":
            tint = np.dstack(
                [
                    255.0 * (0.46 + 0.54 * gray),
                    228.0 * (0.38 + 0.62 * gray),
                    178.0 * (0.34 + 0.66 * gray),
                ]
            )
            out = np.clip(bgr * 0.24 + tint * 0.90 + highlights * 22.0, 0, 255)
        elif mode == "inferno":
            tint = np.dstack(
                [
                    48.0 * (0.32 + 0.68 * gray),
                    150.0 * (0.34 + 0.66 * gray),
                    255.0 * (0.42 + 0.58 * gray),
                ]
            )
            out = np.clip(bgr * 0.26 + tint * 0.88 + highlights * 18.0, 0, 255)
        else:
            out = bgr

        return np.concatenate([out.astype(np.uint8), alpha.astype(np.uint8)], axis=2)

    def _build_crown_themes(self, base: np.ndarray) -> list[CrownTheme]:
        return [
            CrownTheme(
                name="Regal Gold",
                crown_image=self._stylize_crown(base, "gold"),
                progress_rgb=(255, 217, 120),
                glow_bgr=(110, 210, 255),
            ),
            CrownTheme(
                name="Aurora Ice",
                crown_image=self._stylize_crown(base, "ice"),
                progress_rgb=(194, 234, 255),
                glow_bgr=(255, 232, 165),
            ),
            CrownTheme(
                name="Inferno Ember",
                crown_image=self._stylize_crown(base, "inferno"),
                progress_rgb=(255, 182, 116),
                glow_bgr=(60, 190, 255),
            ),
        ]

    def _set_toast(self, message: str, timestamp_ms: int, duration_ms: int = 1800) -> None:
        self.toast_message = message
        self.toast_until_ms = timestamp_ms + duration_ms

    def _save_snapshot(self, frame: np.ndarray, prefix: str, timestamp_ms: int) -> Path:
        ts = time.strftime("%Y%m%d-%H%M%S", time.localtime(timestamp_ms / 1000))
        filename = f"{prefix}_{ts}.png"
        path = self.capture_dir / filename
        cv2.imwrite(str(path), frame)
        return path

    def _play_capture_sound(self) -> None:
        if winsound is None:
            return
        try:
            winsound.PlaySound("SystemAsterisk", winsound.SND_ALIAS | winsound.SND_ASYNC)
        except RuntimeError:
            try:
                winsound.MessageBeep()
            except RuntimeError:
                pass

    def _trigger_capture_feedback(self, timestamp_ms: int) -> None:
        self.capture_flash_started_ms = timestamp_ms
        self._play_capture_sound()

    def _select_theme(self, index: int, timestamp_ms: int) -> None:
        if 0 <= index < len(self.crown_themes) and index != self.active_theme_index:
            self.active_theme_index = index
            self._set_toast(f"王冠主题: {self.crown_themes[index].name}", timestamp_ms)

    def _cycle_theme(self, timestamp_ms: int) -> None:
        self.active_theme_index = (self.active_theme_index + 1) % len(self.crown_themes)
        self._set_toast(f"王冠主题: {self.crown_themes[self.active_theme_index].name}", timestamp_ms)

    def _normalized_to_pixel(self, landmark) -> Optional[PointF]:
        if self.current_frame_shape is None:
            return None
        frame_h, frame_w = self.current_frame_shape[:2]
        x = float(np.clip(landmark.x * frame_w, 0, frame_w - 1))
        y = float(np.clip(landmark.y * frame_h, 0, frame_h - 1))
        return (x, y)

    def _detect_head(self, mp_image: mp.Image, timestamp_ms: int) -> HeadTrack:
        results = self.face_landmarker.detect_for_video(mp_image, timestamp_ms)
        if not results.face_landmarks:
            self.head_history.clear()
            return HeadTrack()

        landmarks = results.face_landmarks[0]
        left = self._normalized_to_pixel(landmarks[self.FACE_LEFT])
        right = self._normalized_to_pixel(landmarks[self.FACE_RIGHT])
        top = self._normalized_to_pixel(landmarks[self.FACE_TOP])
        chin = self._normalized_to_pixel(landmarks[self.FACE_CHIN])
        if None in (left, right, top, chin):
            self.head_history.clear()
            return HeadTrack()

        assert left is not None and right is not None and top is not None and chin is not None
        raw_width = max(abs(right[0] - left[0]), 1.0)
        face_height = max(abs(chin[1] - top[1]), 1.0)
        face_center = ((left[0] + right[0]) * 0.5, (top[1] + chin[1]) * 0.5)
        crown_anchor = (
            top[0],
            top[1] - max(face_height * 0.10, raw_width * 0.05),
        )

        self.head_history.append(
            (face_center[0], face_center[1], crown_anchor[0], crown_anchor[1], raw_width * 1.15)
        )
        self.head_history = self.head_history[-6:]
        avg = np.mean(np.array(self.head_history), axis=0)

        return HeadTrack(
            detected=True,
            confidence=1.0,
            face_center=(float(avg[0]), float(avg[1])),
            head_top_anchor=(float(avg[2]), float(avg[3])),
            head_width=float(avg[4]),
        )

    def _detect_hands(self, mp_image: mp.Image, timestamp_ms: int) -> HandTrack:
        results = self.hand_landmarker.detect_for_video(mp_image, timestamp_ms)
        if not results.hand_landmarks:
            return HandTrack()

        centers: list[PointF] = []
        for hand_landmarks in results.hand_landmarks:
            points = [self._normalized_to_pixel(landmark) for landmark in hand_landmarks]
            valid_points = [point for point in points if point is not None]
            if not valid_points:
                continue
            subset = valid_points[:]
            center_x = float(np.mean([point[0] for point in subset]))
            center_y = float(np.mean([point[1] for point in subset]))
            centers.append((center_x, center_y))

        if not centers:
            return HandTrack()

        centers.sort(key=lambda point: point[0])
        left = centers[0]
        right = centers[1] if len(centers) > 1 else None
        return HandTrack(
            left_detected=left is not None,
            right_detected=right is not None,
            left_center=left,
            right_center=right,
        )

    def _hands_above_head(self, head_track: HeadTrack, hand_track: HandTrack) -> bool:
        if not head_track.detected or head_track.face_center is None or head_track.head_top_anchor is None:
            return False
        if not hand_track.left_detected or not hand_track.right_detected:
            return False
        if hand_track.left_center is None or hand_track.right_center is None:
            return False

        face_x, _ = head_track.face_center
        anchor_x, anchor_y = head_track.head_top_anchor
        width = head_track.head_width

        zone_left = face_x - width * 1.35
        zone_right = face_x + width * 1.35
        zone_top = anchor_y - width * 1.05
        zone_bottom = anchor_y + width * 0.95

        for hand_center in (hand_track.left_center, hand_track.right_center):
            if hand_center is None:
                return False
            in_zone = (
                zone_left <= hand_center[0] <= zone_right
                and zone_top <= hand_center[1] <= zone_bottom
            )
            if not in_zone:
                return False

        head_mid_gap = abs(hand_track.left_center[0] - anchor_x) + abs(hand_track.right_center[0] - anchor_x)
        return head_mid_gap >= width * 0.22

    def _update_gesture_state(
        self, head_track: HeadTrack, hand_track: HandTrack, timestamp_ms: int
    ) -> GestureState:
        crown_triggered = False
        easter_triggered = False

        raw_holding = self._hands_above_head(head_track, hand_track)
        if raw_holding:
            self.last_hold_seen_ms = timestamp_ms
            if (
                self.hold_started_ms is None
                and not self.crown_session_active
                and timestamp_ms >= self.cooldown_until_ms
            ):
                self.hold_started_ms = timestamp_ms
            elif (
                self.hold_started_ms is None
                and self.crown_session_active
                and self.crown_release_until_ms == 0
            ):
                self.hold_started_ms = timestamp_ms

        holding_active = (
            self.hold_started_ms is not None
            and self.last_hold_seen_ms is not None
            and timestamp_ms - self.last_hold_seen_ms <= self.hold_grace_ms
        )
        hold_duration = (
            timestamp_ms - self.hold_started_ms if holding_active and self.hold_started_ms is not None else 0
        )

        if holding_active and not self.crown_session_active and hold_duration >= self.crown_hold_ms:
            self.crown_session_active = True
            self.crown_spawn_started_ms = timestamp_ms
            self.crown_release_until_ms = 0
            self.goat_triggered_in_session = False
            crown_triggered = True

        if (
            holding_active
            and self.crown_session_active
            and not self.goat_triggered_in_session
            and hold_duration >= self.easter_egg_ms
        ):
            self.goat_triggered_in_session = True
            self.goat_started_ms = timestamp_ms
            self.goat_visible_until_ms = (
                timestamp_ms + self.goat_fade_in_ms + self.goat_hold_ms + self.goat_fade_out_ms
            )
            self.crown_flash_started_ms = timestamp_ms
            easter_triggered = True

        if not holding_active and self.hold_started_ms is not None:
            self.hold_started_ms = None
            self.last_hold_seen_ms = None
            if self.crown_session_active and self.crown_release_until_ms == 0:
                self.crown_release_until_ms = timestamp_ms + self.release_ms

        if (
            self.crown_session_active
            and self.crown_release_until_ms > 0
            and timestamp_ms > self.crown_release_until_ms
        ):
            self.crown_session_active = False
            self.crown_release_until_ms = 0
            self.goat_triggered_in_session = False
            self.cooldown_until_ms = timestamp_ms + self.cooldown_ms

        show_goat = timestamp_ms <= self.goat_visible_until_ms
        crown_visible = self.crown_session_active
        hold_progress = min(hold_duration / self.crown_hold_ms, 1.0) if not crown_visible else 1.0
        goat_progress = (
            min(hold_duration / self.easter_egg_ms, 1.0)
            if crown_visible and holding_active and not self.goat_triggered_in_session
            else 0.0
        )

        if show_goat:
            mode = "EASTER_EGG_ACTIVE"
            status_text = "\u4f60\u624d\u662fGOAT"
        elif crown_visible and holding_active:
            mode = "CROWN_ACTIVE"
            status_text = (
                f"\u4fdd\u6301 10 \u79d2\u89e6\u53d1 GOAT {int(goat_progress * 100):02d}%"
                if not self.goat_triggered_in_session
                else "\U0001f451 \u738b\u51a0\u6fc0\u6d3b\u4e2d"
            )
        elif crown_visible:
            mode = "CROWN_ACTIVE"
            status_text = "\U0001f451 \u738b\u51a0\u5c55\u793a\u4e2d"
        elif holding_active:
            mode = "HOLDING"
            status_text = f"\u51c6\u5907\u89e6\u53d1 {int(hold_progress * 100):02d}%"
        elif timestamp_ms < self.cooldown_until_ms:
            mode = "COOLDOWN"
            status_text = "\u51b7\u5374\u4e2d..."
        else:
            mode = "IDLE"
            status_text = "\u53cc\u624b\u4e3e\u8fc7\u5934\u9876\u89e6\u53d1"

        return GestureState(
            mode=mode,
            crown_visible=crown_visible,
            crown_triggered_this_frame=crown_triggered,
            easter_egg_triggered_this_frame=easter_triggered,
            show_goat_text=show_goat,
            hold_progress=hold_progress,
            goat_progress=goat_progress,
            holding_active=holding_active,
            status_text=status_text,
        )

    def _ease_out(self, value: float) -> float:
        value = float(np.clip(value, 0.0, 1.0))
        return 1.0 - (1.0 - value) * (1.0 - value)

    def _blend_rgba(
        self,
        frame: np.ndarray,
        overlay: np.ndarray,
        left_x: int,
        top_y: int,
        alpha_scale: float = 1.0,
    ) -> np.ndarray:
        if overlay is None:
            return frame

        frame_h, frame_w = frame.shape[:2]
        overlay_h, overlay_w = overlay.shape[:2]
        x1 = max(left_x, 0)
        y1 = max(top_y, 0)
        x2 = min(left_x + overlay_w, frame_w)
        y2 = min(top_y + overlay_h, frame_h)
        if x1 >= x2 or y1 >= y2:
            return frame

        ox1 = x1 - left_x
        oy1 = y1 - top_y
        ox2 = ox1 + (x2 - x1)
        oy2 = oy1 + (y2 - y1)

        patch = overlay[oy1:oy2, ox1:ox2].astype(np.float32)
        alpha = (patch[:, :, 3:4] / 255.0) * alpha_scale
        patch_rgb = patch[:, :, :3]
        frame_roi = frame[y1:y2, x1:x2].astype(np.float32)
        blended = patch_rgb * alpha + frame_roi * (1.0 - alpha)
        frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
        return frame

    def _build_glow_overlay(
        self, crown: np.ndarray, flash_intensity: float, glow_bgr: Tuple[int, int, int]
    ) -> np.ndarray:
        glow_alpha = cv2.GaussianBlur(crown[:, :, 3], (0, 0), 14)
        glow_alpha = np.clip(glow_alpha.astype(np.float32) * flash_intensity * 0.85, 0, 255).astype(np.uint8)
        glow_rgb = np.zeros_like(crown[:, :, :3])
        glow_rgb[:, :] = np.array(glow_bgr, dtype=np.uint8)
        return np.dstack([glow_rgb, glow_alpha])

    def _render_crown(
        self,
        frame: np.ndarray,
        head_track: HeadTrack,
        gesture_state: GestureState,
        timestamp_ms: int,
    ) -> np.ndarray:
        if not gesture_state.crown_visible or not head_track.detected or head_track.head_top_anchor is None:
            return frame

        theme = self.crown_themes[self.active_theme_index]
        crown_ratio = theme.crown_image.shape[1] / max(theme.crown_image.shape[0], 1)
        spawn_t = self._ease_out(
            min((timestamp_ms - self.crown_spawn_started_ms) / max(self.crown_spawn_ms, 1), 1.0)
        )
        flash_t = 0.0
        if timestamp_ms - self.crown_flash_started_ms < self.crown_flash_ms:
            phase = (timestamp_ms - self.crown_flash_started_ms) / max(self.crown_flash_ms, 1)
            flash_t = math.sin(math.pi * np.clip(phase, 0.0, 1.0))

        crown_width = max(int(head_track.head_width * (1.48 + 0.05 * spawn_t)), 120)
        crown_height = max(int(crown_width / crown_ratio), 40)
        crown = cv2.resize(theme.crown_image, (crown_width, crown_height), interpolation=cv2.INTER_AREA)

        brightened = crown.copy().astype(np.float32)
        if flash_t > 0.0:
            brightened[:, :, :3] = np.clip(
                brightened[:, :, :3] * (1.0 + flash_t * 0.42) + flash_t * 28.0,
                0,
                255,
            )
        brightened = brightened.astype(np.uint8)

        center_x = int(head_track.head_top_anchor[0])
        crown_bottom_y = int(head_track.head_top_anchor[1])
        crown_left_x = center_x - crown_width // 2
        crown_top_y = crown_bottom_y - crown_height

        if flash_t > 0.0:
            glow = self._build_glow_overlay(brightened, flash_t, theme.glow_bgr)
            frame = self._blend_rgba(frame, glow, crown_left_x, crown_top_y - 6, alpha_scale=0.55)

        alpha_scale = 0.65 + 0.35 * spawn_t
        frame = self._blend_rgba(frame, brightened, crown_left_x, crown_top_y, alpha_scale=alpha_scale)
        return frame

    def _goat_effect_alpha(self, timestamp_ms: int) -> Tuple[float, float]:
        if timestamp_ms > self.goat_visible_until_ms:
            return 0.0, 1.0

        elapsed = timestamp_ms - self.goat_started_ms
        if elapsed < self.goat_fade_in_ms:
            alpha = elapsed / max(self.goat_fade_in_ms, 1)
            scale = 0.96 + 0.04 * self._ease_out(alpha)
            return alpha, scale

        plateau_end = self.goat_fade_in_ms + self.goat_hold_ms
        if elapsed < plateau_end:
            return 1.0, 1.0

        fade_out_t = (elapsed - plateau_end) / max(self.goat_fade_out_ms, 1)
        fade_out_t = float(np.clip(fade_out_t, 0.0, 1.0))
        alpha = 1.0 - fade_out_t
        scale = 1.0 + 0.02 * fade_out_t
        return alpha, scale

    def _draw_goat_text(
        self, frame: np.ndarray, center: PointF, alpha: float, scale: float
    ) -> np.ndarray:
        if alpha <= 0.0:
            return frame

        rgba_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA))
        draw = ImageDraw.Draw(rgba_frame)

        font_size = max(int(self.current_frame_shape[1] * 0.082 * scale), 54)
        font = self._load_ui_font(font_size, bold=True)
        text = "\u4f60\u624d\u662fGOAT"
        bbox = draw.textbbox((0, 0), text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        x = int(center[0] - text_w / 2)
        y = int(center[1] - text_h / 2)

        glow_color = (255, 209, 86, int(185 * alpha))
        shadow_color = (35, 18, 2, int(170 * alpha))
        main_color = (255, 238, 202, int(255 * alpha))
        inner_gold = (245, 200, 104, int(205 * alpha))

        for dx, dy in [(-5, 0), (5, 0), (0, -4), (0, 4), (-4, -3), (4, -3), (-4, 3), (4, 3)]:
            draw.text((x + dx, y + dy), text, font=font, fill=shadow_color)
        for dx, dy in [(-2, 0), (2, 0), (0, -2), (0, 2)]:
            draw.text((x + dx, y + dy), text, font=font, fill=glow_color)
        draw.text((x, y + 3), text, font=font, fill=inner_gold)
        draw.text((x, y), text, font=font, fill=main_color)

        return cv2.cvtColor(np.array(rgba_frame), cv2.COLOR_RGBA2BGR)

    def _render_goat_effect(
        self,
        frame: np.ndarray,
        head_track: HeadTrack,
        gesture_state: GestureState,
        timestamp_ms: int,
    ) -> np.ndarray:
        if not gesture_state.show_goat_text:
            return frame

        alpha, scale = self._goat_effect_alpha(timestamp_ms)
        if alpha <= 0.0:
            return frame

        frame_h, frame_w = frame.shape[:2]
        center_x = frame_w * 0.5
        if head_track.detected and head_track.face_center is not None:
            center_x = head_track.face_center[0]
        center_y = frame_h * 0.22
        if head_track.detected and head_track.face_center is not None:
            center_y = max(frame_h * 0.17, head_track.face_center[1] - head_track.head_width * 1.55)

        if self.goat_overlay is not None:
            overlay_max_w = int(min(frame_w * 0.78, max(head_track.head_width * 4.9, frame_w * 0.58)))
            overlay_w = max(int(overlay_max_w * scale), 320)
            overlay_h = max(int(overlay_w * self.goat_overlay.shape[0] / self.goat_overlay.shape[1]), 120)
            overlay = cv2.resize(self.goat_overlay, (overlay_w, overlay_h), interpolation=cv2.INTER_AREA)
            left_x = int(center_x - overlay_w / 2)
            top_y = int(center_y - overlay_h * 0.56)
            frame = self._blend_rgba(frame, overlay, left_x, top_y, alpha_scale=0.42 * alpha)

        frame = self._draw_goat_text(frame, (center_x, center_y), alpha, scale)
        return frame

    def _draw_ui(
        self, frame: np.ndarray, fps: float, gesture_state: GestureState, timestamp_ms: int
    ) -> np.ndarray:
        rgba_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA))
        draw = ImageDraw.Draw(rgba_frame)
        theme = self.crown_themes[self.active_theme_index]

        draw.rounded_rectangle((12, 12, 190, 78), radius=12, fill=(0, 0, 0, 148))
        draw.text((24, 21), f"FPS: {fps:05.1f}", font=self.small_font, fill=(255, 255, 255, 255))
        draw.text((24, 48), theme.name, font=self.small_font, fill=(220, 220, 220, 255))

        progress_label = ""
        progress_value = 0.0
        if gesture_state.mode == "HOLDING":
            progress_label = "CROWN"
            progress_value = gesture_state.hold_progress
        elif (
            gesture_state.mode == "CROWN_ACTIVE"
            and gesture_state.holding_active
            and gesture_state.goat_progress > 0.0
        ):
            progress_label = "GOAT"
            progress_value = gesture_state.goat_progress

        if progress_label:
            bar_w = 250
            bar_h = 16
            x = (rgba_frame.width - bar_w) // 2
            y = 30
            fill_w = max(int(bar_w * progress_value), 10 if progress_value > 0 else 0)
            draw.rounded_rectangle((x - 16, y - 16, x + bar_w + 16, y + 34), radius=18, fill=(0, 0, 0, 120))
            draw.text((x, y - 12), progress_label, font=self.small_font, fill=(255, 255, 255, 235))
            draw.rounded_rectangle((x, y + 12, x + bar_w, y + 12 + bar_h), radius=9, fill=(58, 58, 58, 210))
            draw.rounded_rectangle(
                (x, y + 12, x + fill_w, y + 12 + bar_h),
                radius=9,
                fill=theme.progress_rgb + (235,),
            )

        status_text = gesture_state.status_text
        bbox = draw.textbbox((0, 0), status_text, font=self.ui_font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        margin = 18
        x1 = rgba_frame.width - text_w - margin * 2 - 14
        y1 = rgba_frame.height - text_h - margin * 2 - 14
        draw.rounded_rectangle(
            (x1, y1, rgba_frame.width - 14, rgba_frame.height - 14),
            radius=14,
            fill=(20, 20, 20, 154),
        )
        status_color = (
            (255, 221, 132, 255)
            if gesture_state.mode in {"CROWN_ACTIVE", "EASTER_EGG_ACTIVE"}
            else (245, 245, 245, 255)
        )
        draw.text((x1 + margin, y1 + margin - 1), status_text, font=self.ui_font, fill=status_color)

        footer_text = "Q 退出   S 截图   T 切换王冠   1/2/3 直选主题"
        footer_bbox = draw.textbbox((0, 0), footer_text, font=self.small_font)
        footer_w = footer_bbox[2] - footer_bbox[0]
        footer_h = footer_bbox[3] - footer_bbox[1]
        footer_x = 16
        footer_y = rgba_frame.height - footer_h - 24
        draw.rounded_rectangle(
            (footer_x - 8, footer_y - 6, footer_x + footer_w + 8, footer_y + footer_h + 8),
            radius=10,
            fill=(0, 0, 0, 110),
        )
        draw.text((footer_x, footer_y), footer_text, font=self.small_font, fill=(228, 228, 228, 255))

        if timestamp_ms < self.toast_until_ms and self.toast_message:
            toast_bbox = draw.textbbox((0, 0), self.toast_message, font=self.small_font)
            toast_w = toast_bbox[2] - toast_bbox[0]
            toast_h = toast_bbox[3] - toast_bbox[1]
            toast_x = (rgba_frame.width - toast_w) // 2
            toast_y = rgba_frame.height - 110
            draw.rounded_rectangle(
                (toast_x - 16, toast_y - 8, toast_x + toast_w + 16, toast_y + toast_h + 10),
                radius=14,
                fill=(18, 18, 18, 168),
            )
            draw.text((toast_x, toast_y), self.toast_message, font=self.small_font, fill=(255, 235, 190, 255))

        return cv2.cvtColor(np.array(rgba_frame), cv2.COLOR_RGBA2BGR)

    def _render_capture_feedback(self, frame: np.ndarray, timestamp_ms: int) -> np.ndarray:
        if self.capture_flash_started_ms < 0:
            return frame

        elapsed = timestamp_ms - self.capture_flash_started_ms
        if elapsed >= self.capture_flash_duration_ms:
            self.capture_flash_started_ms = -1
            return frame

        progress = elapsed / max(self.capture_flash_duration_ms, 1)
        alpha = self.capture_flash_peak_alpha * ((1.0 - progress) ** 1.8)
        overlay = np.full_like(frame, 255, dtype=np.uint8)
        flashed = cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0.0)

        border_alpha = max(alpha * 1.6, 0.08)
        border_color = np.array([240, 248, 255], dtype=np.float32)
        result = flashed.astype(np.float32)
        thickness = 12
        result[:thickness, :, :] = result[:thickness, :, :] * (1.0 - border_alpha) + border_color * border_alpha
        result[-thickness:, :, :] = result[-thickness:, :, :] * (1.0 - border_alpha) + border_color * border_alpha
        result[:, :thickness, :] = result[:, :thickness, :] * (1.0 - border_alpha) + border_color * border_alpha
        result[:, -thickness:, :] = result[:, -thickness:, :] * (1.0 - border_alpha) + border_color * border_alpha
        return np.clip(result, 0, 255).astype(np.uint8)

    def run(self) -> None:
        cv2.namedWindow(self.window_title, cv2.WINDOW_NORMAL)

        while True:
            ok, frame = self.capture.read()
            if not ok:
                print("Failed to read a frame from the camera.")
                break

            frame = cv2.flip(frame, 1)
            self.current_frame_shape = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int(time.perf_counter() * 1000)

            head_track = self._detect_head(mp_image, timestamp_ms)
            hand_track = self._detect_hands(mp_image, timestamp_ms)
            gesture_state = self._update_gesture_state(head_track, hand_track, timestamp_ms)

            if gesture_state.easter_egg_triggered_this_frame:
                self.pending_auto_capture_due_ms = timestamp_ms + self.goat_fade_in_ms + 90
                self.pending_auto_capture_prefix = f"goat_{self._theme_slug()}"

            frame = self._render_crown(frame, head_track, gesture_state, timestamp_ms)
            frame = self._render_goat_effect(frame, head_track, gesture_state, timestamp_ms)
            capture_frame = frame.copy()

            if (
                self.pending_auto_capture_due_ms is not None
                and self.pending_auto_capture_prefix is not None
                and timestamp_ms >= self.pending_auto_capture_due_ms
            ):
                saved_path = self._save_snapshot(capture_frame, self.pending_auto_capture_prefix, timestamp_ms)
                self._trigger_capture_feedback(timestamp_ms)
                self._set_toast(f"已自动保存 {saved_path.name}", timestamp_ms, duration_ms=2600)
                self.pending_auto_capture_due_ms = None
                self.pending_auto_capture_prefix = None

            now = time.perf_counter()
            fps = 1.0 / max(now - self.last_time, 1e-6)
            self.last_time = now
            display_frame = self._draw_ui(frame, fps, gesture_state, timestamp_ms)
            display_frame = self._render_capture_feedback(display_frame, timestamp_ms)

            cv2.imshow(self.window_title, display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                saved_path = self._save_snapshot(capture_frame, f"capture_{self._theme_slug()}", timestamp_ms)
                self._trigger_capture_feedback(timestamp_ms)
                self._set_toast(f"已保存 {saved_path.name}", timestamp_ms)
            elif key == ord("t"):
                self._cycle_theme(timestamp_ms)
            elif key in (ord("1"), ord("2"), ord("3")):
                self._select_theme(int(chr(key)) - 1, timestamp_ms)

        self.capture.release()
        self.face_landmarker.close()
        self.hand_landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    CrownAR().run()
