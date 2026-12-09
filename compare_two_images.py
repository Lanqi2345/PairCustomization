"""Join two images edge to edge, with no gap, titles or borders by default.

python compare_two_images.py path/to/first.png path/to/second.png
python compare_two_images.py first.png second.png --output comparison.png
python compare_two_images.py first.png second.png --labels "Original" "Styled"

Relative paths are resolved from the current working directory.
"""

import argparse
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def get_font(size):
    for name in ["/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "C:/Windows/Fonts/msyh.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if Path(name).is_file():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default()


def combine_images(first, second, height=512, gap=0, labels=None):
    images = []
    for path in [first, second]:
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGBA")
            background = Image.new("RGBA", image.size, "white")
            image = Image.alpha_composite(background, image).convert("RGB")
        width = max(1, round(image.width * height / image.height))
        images.append(image.resize((width, height), Image.Resampling.LANCZOS))
    selected_font = get_font(24)
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    # Wrap long captions, including Chinese captions, to each image's width.
    wrapped = []
    for image, label in zip(images, labels or ["", ""]):
        lines, current = [], ""
        for character in label:
            if character == "\n":
                lines.append(current)
                current = ""
            elif current and measure.textlength(current + character, font=selected_font) > image.width:
                lines.append(current)
                current = character
            else:
                current += character
        wrapped.append(lines + [current] if label else [])
    line_height = selected_font.getbbox("Ag")[3] - selected_font.getbbox("Ag")[1] + 12
    header = max(map(len, wrapped)) * line_height + 16 if labels else 0
    canvas = Image.new("RGB", (sum(image.width for image in images) + gap, height + header), "white")
    draw = ImageDraw.Draw(canvas)
    left = 0
    for image, lines in zip(images, wrapped):
        for index, text in enumerate(lines):
            draw.text((left, 6 + index * line_height), text, fill="black", font=selected_font)
        canvas.paste(image, (left, header))
        left += image.width + gap
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path, help="Left image path")
    parser.add_argument("second", type=Path, help="Right image path")
    parser.add_argument("--output", "-o", type=Path, help="New output PNG path")
    parser.add_argument("--height", type=int, default=512, help="Displayed image height (default 512)")
    parser.add_argument("--gap", type=int, default=0, help="Gap between images (default 0)")
    parser.add_argument("--labels", nargs=2, metavar=("LEFT", "RIGHT"), help="Optional labels")
    args = parser.parse_args()
    if args.height < 1 or args.gap < 0:
        parser.error("Height must be positive; gap must be nonnegative")
    paths = [path.expanduser().resolve() for path in [args.first, args.second]]
    for path in paths:
        if not path.is_file():
            parser.error(f"Image not found: {path}")
    output = (args.output.expanduser().resolve() if args.output else
              Path.cwd() / "test_outputs/image_pairs" / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".png"))
    if output.suffix.lower() != ".png":
        parser.error("Use a .png output filename")
    if output.exists():
        parser.error(f"Refusing to overwrite an existing file: {output}")
    result = combine_images(*paths, height=args.height, gap=args.gap, labels=args.labels)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
