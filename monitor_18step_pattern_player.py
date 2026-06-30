"""
monitor_18step_pattern_player.py

Generate and display 18-step Hybrid Gray-code / Phase-shift patterns
for monitor-based camera calibration.

Pattern sequence:
    000~005 : X-direction 6-bit Gray-code patterns (vertical bands)
    006~008 : X-direction 3-step phase-shift sinusoidal patterns
    009~014 : Y-direction 6-bit Gray-code patterns (horizontal bands)
    015~017 : Y-direction 3-step phase-shift sinusoidal patterns

Usage:
    pip install numpy opencv-python pygame

    # Generate 18 patterns using current monitor resolution
    python monitor_18step_pattern_player.py --generate

    # Display generated patterns fullscreen
    python monitor_18step_pattern_player.py --play

    # Generate and play immediately
    python monitor_18step_pattern_player.py --generate --play

    # Optional: manually specify resolution
    python monitor_18step_pattern_player.py --generate --width 1920 --height 1080

Important experiment settings:
    - Windows display scaling: 100%
    - Use monitor native resolution
    - Camera exposure/gain/white balance/focus: manual fixed
    - Do not let the pattern be rescaled during display
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import pygame


DEFAULT_PATTERN_DIR = "patterns_18step"


def get_monitor_resolution() -> Tuple[int, int]:
    """Return current primary monitor resolution using pygame."""
    pygame.init()
    info = pygame.display.Info()
    width, height = int(info.current_w), int(info.current_h)
    pygame.quit()
    return width, height


def gray_code(n: np.ndarray) -> np.ndarray:
    """Convert integer array to Gray-code integer array."""
    return n ^ (n >> 1)


def save_gray_png(path: Path, image: np.ndarray) -> None:
    """Save grayscale uint8 image."""
    image = np.clip(image, 0, 255).astype(np.uint8)
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise IOError(f"Failed to save image: {path}")


def generate_18step_patterns(
    out_dir: str = DEFAULT_PATTERN_DIR,
    width: Optional[int] = None,
    height: Optional[int] = None,
    active_width: Optional[int] = None,
    active_height: Optional[int] = None,
    gray_bits_x: int = 6,
    gray_bits_y: int = 6,
    phase_steps: int = 3,
    gamma_encode: bool = False,
    gamma: float = 2.2,
) -> None:
    """
    Generate 18-step Hybrid Gray-code / Phase-shift patterns.

    Default 18-step composition:
        X Gray 6 + X Phase 3 + Y Gray 6 + Y Phase 3.

    If active_width/active_height are smaller than full monitor resolution,
    the active pattern area is centered and the outside area is black.
    For calibration, using the full native monitor resolution is recommended.
    """
    if width is None or height is None:
        width, height = get_monitor_resolution()

    if active_width is None:
        active_width = width
    if active_height is None:
        active_height = height

    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if active_width <= 0 or active_height <= 0:
        raise ValueError("active_width and active_height must be positive")
    if active_width > width or active_height > height:
        raise ValueError("active_width/active_height must be <= width/height")
    if phase_steps != 3:
        raise ValueError("This script is designed for 3-step phase shift. Use phase_steps=3.")
    if gray_bits_x <= 0 or gray_bits_y <= 0:
        raise ValueError("gray_bits_x and gray_bits_y must be positive")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    offset_x = (width - active_width) // 2
    offset_y = (height - active_height) // 2

    periods_x = 2 ** gray_bits_x
    periods_y = 2 ** gray_bits_y

    print("==== 18-step pattern generation ====")
    print(f"Monitor resolution : {width} x {height}")
    print(f"Active area        : {active_width} x {active_height}")
    print(f"Active offset      : ({offset_x}, {offset_y})")
    print(f"X Gray bits        : {gray_bits_x} -> periods={periods_x}")
    print(f"Y Gray bits        : {gray_bits_y} -> periods={periods_y}")
    print(f"Output directory   : {out.resolve()}")
    print("====================================")

    yy, xx = np.indices((active_height, active_width), dtype=np.float64)

    idx_x = np.floor(xx / active_width * periods_x).astype(np.int32)
    idx_y = np.floor(yy / active_height * periods_y).astype(np.int32)
    idx_x = np.clip(idx_x, 0, periods_x - 1)
    idx_y = np.clip(idx_y, 0, periods_y - 1)

    gray_x = gray_code(idx_x)
    gray_y = gray_code(idx_y)

    def embed_active(active_img: np.ndarray) -> np.ndarray:
        canvas = np.zeros((height, width), dtype=np.uint8)
        canvas[offset_y : offset_y + active_height, offset_x : offset_x + active_width] = active_img
        return canvas

    def maybe_gamma_encode(img_float_0_255: np.ndarray) -> np.ndarray:
        # Keep gamma_encode=False for the first experiment.
        img = np.clip(img_float_0_255 / 255.0, 0.0, 1.0)
        if gamma_encode:
            img = np.power(img, 1.0 / gamma)
        return np.clip(img * 255.0, 0, 255).astype(np.uint8)

    count = 0

    # 1) X Gray-code patterns: vertical binary bands.
    for bit in range(gray_bits_x):
        bit_index = gray_bits_x - 1 - bit
        active = (((gray_x >> bit_index) & 1) * 255).astype(np.uint8)
        filename = f"{count:03d}_x_gray_bit{bit:02d}.png"
        save_gray_png(out / filename, embed_active(active))
        print(f"saved {filename}")
        count += 1

    # 2) X 3-step phase-shift sinusoidal patterns: vertical sinusoidal fringes.
    phase_x = 2.0 * np.pi * periods_x * xx / active_width
    for k in range(phase_steps):
        shift = 2.0 * np.pi * k / phase_steps
        active = 127.5 + 127.5 * np.cos(phase_x + shift)
        active = maybe_gamma_encode(active)
        filename = f"{count:03d}_x_phase_{k:02d}.png"
        save_gray_png(out / filename, embed_active(active))
        print(f"saved {filename}")
        count += 1

    # 3) Y Gray-code patterns: horizontal binary bands.
    for bit in range(gray_bits_y):
        bit_index = gray_bits_y - 1 - bit
        active = (((gray_y >> bit_index) & 1) * 255).astype(np.uint8)
        filename = f"{count:03d}_y_gray_bit{bit:02d}.png"
        save_gray_png(out / filename, embed_active(active))
        print(f"saved {filename}")
        count += 1

    # 4) Y 3-step phase-shift sinusoidal patterns: horizontal sinusoidal fringes.
    phase_y = 2.0 * np.pi * periods_y * yy / active_height
    for k in range(phase_steps):
        shift = 2.0 * np.pi * k / phase_steps
        active = 127.5 + 127.5 * np.cos(phase_y + shift)
        active = maybe_gamma_encode(active)
        filename = f"{count:03d}_y_phase_{k:02d}.png"
        save_gray_png(out / filename, embed_active(active))
        print(f"saved {filename}")
        count += 1

    meta_path = out / "pattern_meta.txt"
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(f"width={width}\n")
        f.write(f"height={height}\n")
        f.write(f"active_width={active_width}\n")
        f.write(f"active_height={active_height}\n")
        f.write(f"offset_x={offset_x}\n")
        f.write(f"offset_y={offset_y}\n")
        f.write(f"gray_bits_x={gray_bits_x}\n")
        f.write(f"gray_bits_y={gray_bits_y}\n")
        f.write(f"periods_x={periods_x}\n")
        f.write(f"periods_y={periods_y}\n")
        f.write(f"phase_steps={phase_steps}\n")
        f.write(f"gamma_encode={gamma_encode}\n")
        f.write(f"gamma={gamma}\n")

    print(f"\nGenerated {count} PNG patterns.")
    print(f"Meta saved: {meta_path.resolve()}")


def play_patterns_fullscreen(
    pattern_dir: str = DEFAULT_PATTERN_DIR,
    display_seconds: float = 0.8,
    settle_seconds: float = 0.3,
    loop: bool = False,
    scale_if_needed: bool = False,
) -> None:
    """
    Display generated patterns fullscreen in filename order.

    ESC or Q: quit.
    SPACE: skip to next pattern.

    For calibration, do NOT rescale patterns. Generate patterns at the exact
    same resolution as the fullscreen monitor resolution.
    """
    pattern_path = Path(pattern_dir)
    pattern_files = sorted(p for p in pattern_path.glob("*.png") if p.name[:3].isdigit())

    if not pattern_files:
        raise FileNotFoundError(f"No pattern PNG files found in: {pattern_path.resolve()}")

    pygame.init()
    screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    pygame.mouse.set_visible(False)
    screen_size = screen.get_size()

    print("==== Fullscreen pattern player ====")
    print(f"Fullscreen resolution : {screen_size[0]} x {screen_size[1]}")
    print(f"Pattern directory     : {pattern_path.resolve()}")
    print(f"Pattern count         : {len(pattern_files)}")
    print("Keys: ESC/Q = quit, SPACE = next")
    print("===================================")

    clock = pygame.time.Clock()
    running = True

    while running:
        for idx, path in enumerate(pattern_files):
            if not running:
                break

            img = pygame.image.load(str(path)).convert()
            if img.get_size() != screen_size:
                message = (
                    f"Pattern size {img.get_size()} != fullscreen size {screen_size}. "
                    "Rescaling is not recommended for calibration."
                )
                if not scale_if_needed:
                    pygame.quit()
                    raise RuntimeError(message + " Regenerate patterns with the correct resolution.")
                print("[WARNING]", message, "Scaling now because --scale-if-needed was set.")
                img = pygame.transform.scale(img, screen_size)

            screen.blit(img, (0, 0))
            pygame.display.flip()
            print(f"[{idx + 1:02d}/{len(pattern_files)}] {path.name}")

            # Settle time after display update.
            start = time.time()
            while time.time() - start < settle_seconds:
                for event in pygame.event.get():
                    if event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                        break
                if not running:
                    break
                clock.tick(60)

            # Pattern display time. Insert camera trigger here later if needed.
            start = time.time()
            skip = False
            while running and not skip and time.time() - start < display_seconds:
                for event in pygame.event.get():
                    if event.type == pygame.KEYDOWN:
                        if event.key in (pygame.K_ESCAPE, pygame.K_q):
                            running = False
                            break
                        if event.key == pygame.K_SPACE:
                            skip = True
                            break
                clock.tick(60)

        if not loop:
            break

    pygame.quit()
    print("Finished.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and display 18-step monitor calibration patterns."
    )
    parser.add_argument("--generate", action="store_true", help="Generate 18-step patterns")
    parser.add_argument("--play", action="store_true", help="Display patterns fullscreen")
    parser.add_argument("--out-dir", default=DEFAULT_PATTERN_DIR, help="Output/pattern directory")

    parser.add_argument("--width", type=int, default=None, help="Monitor width in pixels")
    parser.add_argument("--height", type=int, default=None, help="Monitor height in pixels")
    parser.add_argument("--active-width", type=int, default=None, help="Active pattern width in pixels")
    parser.add_argument("--active-height", type=int, default=None, help="Active pattern height in pixels")

    parser.add_argument("--gray-bits-x", type=int, default=6, help="Gray-code bits for X direction")
    parser.add_argument("--gray-bits-y", type=int, default=6, help="Gray-code bits for Y direction")
    parser.add_argument("--gamma-encode", action="store_true", help="Apply simple gamma encoding to sinusoidal patterns")
    parser.add_argument("--gamma", type=float, default=2.2, help="Gamma value if --gamma-encode is set")

    parser.add_argument("--display-seconds", type=float, default=0.8, help="Display duration per pattern")
    parser.add_argument("--settle-seconds", type=float, default=0.3, help="Settle time after pattern switch")
    parser.add_argument("--loop", action="store_true", help="Loop playback")
    parser.add_argument("--scale-if-needed", action="store_true", help="Allow scaling during playback. Not recommended for calibration")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.generate and not args.play:
        print("No action selected. Use --generate, --play, or both.")
        print("Example: python monitor_18step_pattern_player.py --generate --play")
        return

    if args.generate:
        generate_18step_patterns(
            out_dir=args.out_dir,
            width=args.width,
            height=args.height,
            active_width=args.active_width,
            active_height=args.active_height,
            gray_bits_x=args.gray_bits_x,
            gray_bits_y=args.gray_bits_y,
            phase_steps=3,
            gamma_encode=args.gamma_encode,
            gamma=args.gamma,
        )

    if args.play:
        play_patterns_fullscreen(
            pattern_dir=args.out_dir,
            display_seconds=args.display_seconds,
            settle_seconds=args.settle_seconds,
            loop=args.loop,
            scale_if_needed=args.scale_if_needed,
        )


if __name__ == "__main__":
    main()
