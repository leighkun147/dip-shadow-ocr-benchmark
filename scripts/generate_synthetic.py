#!/usr/bin/env python3
"""Render multilingual A4-like pages with reproducible lighting shadows."""

import argparse
import csv
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
RAW_TEXT_DIR = ROOT / "data" / "raw_texts"
SEVERITIES = tuple(round(index / 10, 1) for index in range(1, 10))
TEXT_FILES = {
    "eng": "en_sample.txt",
    "tur": "tr_sample.txt",
    "amh": "am_sample.txt",
}
ETHIOPIC_FONT_FALLBACKS = (
    Path("/usr/share/fonts/truetype/noto/NotoSansEthiopic-Regular.ttf"),
    Path("/usr/share/fonts/truetype/abyssinica/AbyssinicaSIL-Regular.ttf"),
    Path("/usr/share/fonts/opentype/noto/NotoSansEthiopic-Regular.otf"),
)
CAMERA_PSF_SIGMA = 0.45
CAMERA_JPEG_QUALITY = 92
LATIN_FONT_FALLBACKS = (
    Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
)


def discover_ethiopic_font() -> Path:
    """Find an Ethiopic-capable font and fail rather than render missing glyphs."""
    try:
        result = subprocess.run(
            ["fc-match", "-f", "%{family}\n%{file}\n", "Noto Sans Ethiopic"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        lines = result.stdout.splitlines()
        family = lines[0].lower() if lines else ""
        font_path = Path(lines[1]) if len(lines) > 1 else None
        if (
            font_path is not None
            and font_path.is_file()
            and ("ethiopic" in family or "abyssinica" in family)
        ):
            return font_path
    except (FileNotFoundError, subprocess.SubprocessError):
        pass

    for candidate in ETHIOPIC_FONT_FALLBACKS:
        if candidate.is_file():
            return candidate
    raise RuntimeError(
        "No Ethiopic font was found. Install Noto Sans Ethiopic or "
        "Abyssinica SIL; refusing to render Amharic as tofu boxes."
    )


def _discover_latin_font() -> Path:
    try:
        result = subprocess.run(
            ["fc-match", "-f", "%{file}\n", "Noto Sans"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        candidate = Path(result.stdout.strip())
        if candidate.is_file():
            return candidate
    except (FileNotFoundError, subprocess.SubprocessError):
        pass
    for candidate in LATIN_FONT_FALLBACKS:
        if candidate.is_file():
            return candidate
    raise RuntimeError("No usable Latin font was found for synthetic rendering.")


def render_clean_page(
    text: str,
    lang: str,
    width: int = 900,
    height: int = 1273,
    font_path: Path | None = None,
) -> np.ndarray:
    if lang not in TEXT_FILES:
        raise ValueError(f"Unsupported synthetic language '{lang}'.")
    if width < 200 or height < 200 or abs(width / height - 210 / 297) > 0.02:
        raise ValueError("Synthetic page dimensions must be A4-proportioned.")
    selected_font = font_path or (
        discover_ethiopic_font() if lang == "amh" else _discover_latin_font()
    )
    font_size = max(18, round(width * 0.032))
    font = ImageFont.truetype(str(selected_font), font_size)
    page = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(page)
    margin = max(30, round(width * 0.08))
    line_height = font_size + max(8, round(font_size * 0.45))
    y = margin
    max_width = width - 2 * margin

    for paragraph in text.splitlines():
        if not paragraph.strip():
            y += line_height
            continue
        line = ""
        for word in paragraph.split():
            candidate = f"{line} {word}".strip()
            if line and draw.textlength(candidate, font=font) > max_width:
                draw.text((margin, y), line, font=font, fill="black")
                y += line_height
                line = word
            else:
                line = candidate
        if line:
            draw.text((margin, y), line, font=font, fill="black")
            y += line_height
        y += line_height // 2
    if y > height - margin:
        raise ValueError("Seed text does not fit on the configured A4 page.")
    return cv2.cvtColor(np.asarray(page), cv2.COLOR_RGB2BGR)


def apply_soft_ramp(image: np.ndarray, severity: float) -> np.ndarray:
    height, width = image.shape[:2]
    ramp = np.tile(np.linspace(0.0, 1.0, width, dtype=np.float32), (height, 1))
    smooth_ramp = ramp * ramp * (3.0 - 2.0 * ramp)
    attenuation = 1.0 - 0.65 * severity * (0.2 + 0.8 * smooth_ramp)
    return np.clip(
        image.astype(np.float32) * attenuation[:, :, None], 0, 255
    ).astype(np.uint8)


def apply_hard_cast(image: np.ndarray, severity: float) -> np.ndarray:
    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    polygon = np.asarray(
        [
            [round(width * 0.38), round(height * 0.0)],
            [round(width * 0.75), round(height * 0.0)],
            [round(width * 0.98), round(height * 0.72)],
            [round(width * 0.57), round(height * 0.86)],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [polygon], 255)
    feathered = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(1.0, width * 0.008))
    darkness = feathered.astype(np.float32) / 255.0
    attenuation = 1.0 - 0.65 * severity * darkness
    return np.clip(
        image.astype(np.float32) * attenuation[:, :, None], 0, 255
    ).astype(np.uint8)


def simulate_camera_capture(
    image: np.ndarray,
    blur_sigma: float = CAMERA_PSF_SIGMA,
    jpeg_quality: int = CAMERA_JPEG_QUALITY,
) -> np.ndarray:
    """Apply a mild optical blur and deterministic JPEG capture/re-encode cycle."""
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or image.size == 0
    ):
        raise ValueError("Camera simulation expects a non-empty uint8 BGR image.")
    if blur_sigma < 0:
        raise ValueError("blur_sigma must be non-negative.")
    if not 1 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be between 1 and 100.")
    blurred = (
        cv2.GaussianBlur(image, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
        if blur_sigma
        else image
    )
    encoded, buffer = cv2.imencode(
        ".jpg", blurred, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    )
    if not encoded:
        raise OSError("Could not encode synthetic camera JPEG.")
    captured = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if captured is None:
        raise OSError("Could not decode synthetic camera JPEG.")
    return captured


def generate_dataset(
    output_dir: Path,
    text_dir: Path = RAW_TEXT_DIR,
    width: int = 900,
    height: int = 1273,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = output_dir / "images"
    ground_truth_dir = output_dir / "gt"
    image_dir.mkdir(parents=True, exist_ok=True)
    ground_truth_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, str]] = []

    for lang, filename in TEXT_FILES.items():
        text = (text_dir / filename).read_text(encoding="utf-8")
        rendered_page = render_clean_page(text, lang, width=width, height=height)
        page = simulate_camera_capture(rendered_page)
        clean_name = f"{lang}_clean"
        clean_path = image_dir / f"{clean_name}.png"
        if not cv2.imwrite(str(clean_path), page):
            raise OSError(f"Could not write synthetic image: {clean_path}")
        gt_path = ground_truth_dir / f"{clean_name}.txt"
        gt_path.write_text(text, encoding="utf-8")
        manifest_rows.append(
            {
                "image_path": str(clean_path.relative_to(output_dir)),
                "gt_path": str(gt_path.relative_to(output_dir)),
                "lang": lang,
                "shadow_type": "none",
                "severity": "0.0",
                "condition": "clean",
            }
        )

        for shadow_type, degradation in (
            ("soft_ramp", apply_soft_ramp),
            ("hard_cast", apply_hard_cast),
        ):
            for severity in SEVERITIES:
                sample_name = f"{lang}_{shadow_type}_{severity:.1f}"
                image_path = image_dir / f"{sample_name}.png"
                captured = simulate_camera_capture(
                    degradation(rendered_page, severity)
                )
                if not cv2.imwrite(str(image_path), captured):
                    raise OSError(f"Could not write synthetic image: {image_path}")
                sample_gt = ground_truth_dir / f"{sample_name}.txt"
                sample_gt.write_text(text, encoding="utf-8")
                manifest_rows.append(
                    {
                        "image_path": str(image_path.relative_to(output_dir)),
                        "gt_path": str(sample_gt.relative_to(output_dir)),
                        "lang": lang,
                        "shadow_type": shadow_type,
                        "severity": f"{severity:.1f}",
                        "condition": (
                            "soft" if shadow_type == "soft_ramp" else "hard"
                        ),
                    }
                )

    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "image_path",
                "gt_path",
                "lang",
                "shadow_type",
                "severity",
                "condition",
            ),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(manifest_rows)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "synthetic")
    parser.add_argument("--text-dir", type=Path, default=RAW_TEXT_DIR)
    parser.add_argument("--width", type=int, default=900)
    parser.add_argument("--height", type=int, default=1273)
    args = parser.parse_args()
    manifest = generate_dataset(
        args.output_dir, text_dir=args.text_dir, width=args.width, height=args.height
    )
    print(f"Generated 57 multilingual images and manifest: {manifest}")


if __name__ == "__main__":
    main()
