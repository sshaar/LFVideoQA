"""Image-encoding helpers for vision prompting (backend-agnostic)."""

import base64


def encode_data_url(image_bytes: bytes, mime: str = "image/png") -> str:
    """Encode raw image bytes as a base64 data URL for vision model input."""
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def png_to_data_url(png_bytes: bytes) -> str:
    """Encode PNG bytes as a base64 data URL suitable for OpenAI vision input."""
    return encode_data_url(png_bytes, "image/png")
