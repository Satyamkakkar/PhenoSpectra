from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def load_font(size: int, bold: bool = False):
    if bold:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/Library/Fonts/Arial Bold.ttf",
            "/System/Library/Fonts/Supplemental/Helvetica Bold.ttf",
        ]
    else:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
            "/System/Library/Fonts/Supplemental/Helvetica.ttf",
        ]

    for font_path in candidates:
        try:
            return ImageFont.truetype(font_path, size=size)
        except Exception:
            pass

    return ImageFont.load_default()


def make_icon(size: int = 1024) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    gradient = Image.new("RGBA", (size, size), (0, 0, 0, 0))

    pixels = gradient.load()

    colors = [
        (109, 40, 217),
        (37, 99, 235),
        (14, 165, 164),
        (34, 197, 94),
        (163, 230, 53),
    ]

    for y in range(size):
        for x in range(size):
            t = (x + y) / (2 * size)
            scaled = t * (len(colors) - 1)
            i = min(int(scaled), len(colors) - 2)
            f = scaled - i

            c1 = colors[i]
            c2 = colors[i + 1]

            r = int(c1[0] * (1 - f) + c2[0] * f)
            g = int(c1[1] * (1 - f) + c2[1] * f)
            b = int(c1[2] * (1 - f) + c2[2] * f)

            pixels[x, y] = (r, g, b, 255)

    mask = Image.new("L", (size, size), 0)
    mask_draw = ImageDraw.Draw(mask)
    radius = int(size * 0.22)
    margin = int(size * 0.05)

    mask_draw.rounded_rectangle(
        [margin, margin, size - margin, size - margin],
        radius=radius,
        fill=255,
    )

    img.paste(gradient, (0, 0), mask)

    draw = ImageDraw.Draw(img)

    # subtle inner shine
    draw.rounded_rectangle(
        [margin + 10, margin + 10, size - margin - 10, size - margin - 10],
        radius=radius,
        outline=(255, 255, 255, 55),
        width=max(4, size // 90),
    )

    # spectral reflectance lines
    line_width = max(18, size // 32)

    line_specs = [
        (
            [(int(size * 0.28), int(size * 0.58)), (int(size * 0.47), int(size * 0.49)), (int(size * 0.72), int(size * 0.36))],
            (226, 255, 245, 235),
        ),
        (
            [(int(size * 0.27), int(size * 0.70)), (int(size * 0.48), int(size * 0.61)), (int(size * 0.74), int(size * 0.48))],
            (180, 255, 220, 230),
        ),
        (
            [(int(size * 0.30), int(size * 0.42)), (int(size * 0.49), int(size * 0.34)), (int(size * 0.68), int(size * 0.25))],
            (175, 220, 255, 210),
        ),
    ]

    for points, color in line_specs:
        draw.line(
            points,
            fill=color,
            width=line_width,
            joint="curve",
        )

    return img


def make_wordmark(icon: Image.Image) -> Image.Image:
    width, height = 1800, 520
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))

    icon_size = 300
    icon_resized = icon.resize((icon_size, icon_size), Image.LANCZOS)
    canvas.alpha_composite(icon_resized, (70, 110))

    draw = ImageDraw.Draw(canvas)
    font = load_font(140, bold=True)
    sub_font = load_font(38, bold=False)

    draw.text(
        (420, 125),
        "PhenoSpectra",
        font=font,
        fill=(235, 245, 255, 255),
    )

    draw.text(
        (430, 300),
        "Reflectance to Results",
        font=sub_font,
        fill=(172, 210, 230, 230),
    )

    return canvas


def make_dark_lockup(icon: Image.Image, wordmark: Image.Image) -> Image.Image:
    width, height = 1900, 620
    canvas = Image.new("RGBA", (width, height), (13, 27, 48, 255))

    draw = ImageDraw.Draw(canvas)

    # background glow
    for r, alpha in [(420, 30), (300, 35), (180, 45)]:
        draw.ellipse(
            [200 - r, 300 - r, 200 + r, 300 + r],
            fill=(14, 165, 164, alpha),
        )

    wordmark_resized = wordmark.resize((1600, 462), Image.LANCZOS)
    canvas.alpha_composite(wordmark_resized, (120, 80))

    return canvas


def main() -> None:
    icon = make_icon()
    wordmark = make_wordmark(icon)
    lockup = make_dark_lockup(icon, wordmark)

    icon.save(ASSETS_DIR / "PhenoSpectra_icon_transparent.png")
    wordmark.save(ASSETS_DIR / "PhenoSpectra_wordmark.png")
    lockup.save(ASSETS_DIR / "PhenoSpectra_logo_lockup_dark.png")

    print("Created:")
    print(ASSETS_DIR / "PhenoSpectra_icon_transparent.png")
    print(ASSETS_DIR / "PhenoSpectra_wordmark.png")
    print(ASSETS_DIR / "PhenoSpectra_logo_lockup_dark.png")


if __name__ == "__main__":
    main()