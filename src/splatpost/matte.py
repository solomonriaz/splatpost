"""Optional on-device foreground extraction. The weights are never executed as Python."""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

DIGEST = "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a"
WEIGHTS = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx"


class Segmenter:
    def __init__(self, path: Path):
        import onnxruntime as ort

        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != DIGEST:
            raise ValueError(f"Expected isnet-general-use.onnx from {WEIGHTS}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def mask(self, image):
        pixels = np.asarray(
            image.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32
        )
        inputs = (pixels / 255 - 0.5).transpose(2, 0, 1)[None]
        m = self.session.run(["output_image"], {"input_image": inputs})[0][0, 0]
        return np.rint(255 * m.clip(0, 1)).astype("uint8")


def remove_islands(alpha):
    """Keep the main connected component with a small antialiased fringe."""
    import cv2

    n, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 125).astype("uint8"))
    if n < 2:
        raise ValueError("A foreground mask was empty. Supply a mask or improve subject contrast.")
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    mask = cv2.dilate((labels == largest).astype("uint8"), np.ones((7, 7), np.uint8))
    return mask * alpha
