"""Font shared by the practice screen and its camera labels."""
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont


FONT_PATH = Path(__file__).with_name("fonts") / "jf-openhuninn-2.1.ttf"


@lru_cache(maxsize=64)
def font(size):
    if not FONT_PATH.is_file():
        raise SystemExit(f"Missing the bundled jf open 粉圓 font: {FONT_PATH}")
    return ImageFont.truetype(str(FONT_PATH), size)
