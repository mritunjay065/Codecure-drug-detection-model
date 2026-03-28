from __future__ import annotations

import argparse
from pathlib import Path


def _center_crop_to_aspect(img, target_aspect: float):
    width, height = img.size
    current_aspect = width / height if height else 1.0

    if abs(current_aspect - target_aspect) < 1e-6:
        return img

    if current_aspect > target_aspect:
        # Too wide -> crop width
        new_width = int(height * target_aspect)
        left = max(0, (width - new_width) // 2)
        right = left + new_width
        return img.crop((left, 0, right, height))

    # Too tall -> crop height
    new_height = int(width / target_aspect)
    top = max(0, (height - new_height) // 2)
    bottom = top + new_height
    return img.crop((0, top, width, bottom))


def prepare_background(
    input_path: Path,
    output_path: Path,
    *,
    size: tuple[int, int] = (1920, 1080),
    blur_radius: float = 2.0,
    grabcut_iters: int = 5,
    inpaint_radius: int = 3,
    rect: tuple[int, int, int, int] | None = None,
) -> None:
    """Create a background image by removing the main foreground object.

    Best-effort approach:
    - If OpenCV is available: GrabCut to estimate foreground mask, then inpaint to fill it.
    - If OpenCV isn't available: fall back to crop/resize + blur (no object removal).
    """

    # Try OpenCV path first (best results for "remove the object").
    try:
        import cv2  # type: ignore
        import numpy as np
    except Exception:
        cv2 = None  # type: ignore
        np = None  # type: ignore

    if cv2 is not None:
        img_bgr = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError(f"Could not read image: {input_path}")

        h, w = img_bgr.shape[:2]
        # Default rectangle: central region where the object usually sits.
        if rect is None:
            rx = int(w * 0.20)
            ry = int(h * 0.12)
            rw = int(w * 0.60)
            rh = int(h * 0.76)
            rect = (rx, ry, rw, rh)

        mask = np.zeros((h, w), np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)

        iters = max(1, int(grabcut_iters))
        cv2.grabCut(img_bgr, mask, rect, bgd_model, fgd_model, iters, cv2.GC_INIT_WITH_RECT)

        # Foreground = sure/probable foreground.
        fg = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
        inpaint_mask = (fg.astype(np.uint8) * 255)

        radius = max(1, int(inpaint_radius))
        out_bgr = cv2.inpaint(img_bgr, inpaint_mask, radius, cv2.INPAINT_TELEA)

        # Resize/crop to requested aspect and size.
        target_aspect = size[0] / size[1]
        out_h, out_w = out_bgr.shape[:2]
        current_aspect = out_w / out_h if out_h else target_aspect
        if abs(current_aspect - target_aspect) > 1e-6:
            if current_aspect > target_aspect:
                new_w = int(out_h * target_aspect)
                left = max(0, (out_w - new_w) // 2)
                out_bgr = out_bgr[:, left : left + new_w]
            else:
                new_h = int(out_w / target_aspect)
                top = max(0, (out_h - new_h) // 2)
                out_bgr = out_bgr[top : top + new_h, :]

        out_bgr = cv2.resize(out_bgr, size, interpolation=cv2.INTER_LANCZOS4)

        if blur_radius and float(blur_radius) > 0:
            k = int(max(1, round(float(blur_radius) * 2 + 1)))
            if k % 2 == 0:
                k += 1
            out_bgr = cv2.GaussianBlur(out_bgr, (k, k), 0)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        ok = cv2.imwrite(str(output_path), out_bgr)
        if not ok:
            raise ValueError(f"Could not write output image: {output_path}")
        return

    # Fallback: Pillow crop/resize + blur (no object removal).
    try:
        from PIL import Image, ImageFilter
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "To remove the object, install OpenCV: pip install opencv-python. "
            "If you only want blur/crop, install Pillow: pip install pillow"
        ) from e

    img = Image.open(input_path).convert("RGB")
    target_aspect = size[0] / size[1]

    img = _center_crop_to_aspect(img, target_aspect)
    img = img.resize(size, Image.Resampling.LANCZOS)
    if blur_radius and float(blur_radius) > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=float(blur_radius)))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Extract a clean background image by removing the main foreground object (best effort). "
            "Uses OpenCV GrabCut + inpainting when available; otherwise falls back to crop/resize + blur."
        )
    )
    parser.add_argument("input", type=str, help="Path to the source image")
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path("frontend") / "assets" / "background.png"),
        help="Output path (default: frontend/assets/background.png)",
    )
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument(
        "--blur",
        type=float,
        default=2.0,
        help="Optional blur after inpainting (helps hide artifacts).",
    )
    parser.add_argument(
        "--rect",
        nargs=4,
        type=int,
        default=None,
        metavar=("X", "Y", "W", "H"),
        help="Foreground bounding rectangle in pixels for GrabCut. If omitted, uses a central default.",
    )
    parser.add_argument("--grabcut-iters", type=int, default=5)
    parser.add_argument("--inpaint-radius", type=int, default=3)

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input image not found: {input_path}")

    prepare_background(
        input_path,
        output_path,
        size=(int(args.width), int(args.height)),
        blur_radius=float(args.blur),
        grabcut_iters=int(args.grabcut_iters),
        inpaint_radius=int(args.inpaint_radius),
        rect=tuple(args.rect) if args.rect else None,
    )

    print(f"✓ Wrote background image to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
