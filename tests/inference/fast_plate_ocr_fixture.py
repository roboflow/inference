"""Synthetic plate crops for HTTP and hosted workflow tests."""

from PIL import Image, ImageDraw, ImageFont


def render_plate(text: str) -> Image.Image:
    """Render a cropped license plate without a detector or external test data.

    Args:
        text: Plate characters to draw.

    Returns:
        An RGB image with a single line of plate text.
    """
    image = Image.new("RGB", (250, 70), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((2, 2, 247, 67), outline="black", width=2)
    draw.text(
        (125, 35), text, fill="black", font=ImageFont.load_default(size=46), anchor="mm"
    )
    return image
