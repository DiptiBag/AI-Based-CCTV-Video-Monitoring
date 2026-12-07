"""ONNX Runtime wrapper for image-to-image models (DehazeFormer, Real-ESRGAN, ...). Tiled, memory-bounded."""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


def providers() -> list[str]:
    import onnxruntime as ort
    avail = ort.get_available_providers()
    return [p for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider") if p in avail]


class OnnxImageModel:
    """NCHW float32 in / out. `input_range`: '0_1' or '-1_1' (DehazeFormer uses -1..1).
    `scale`: output/input size ratio (4 for Real-ESRGAN x4). Large inputs are processed in overlapping tiles."""

    def __init__(self, path: Path, input_range: str = "0_1", scale: int = 1, tile: int = 512, threads: int = 2):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), sess_options=so, providers=providers())
        inp = self.sess.get_inputs()[0]
        self.in_name = inp.name
        self.out_name = self.sess.get_outputs()[0].name
        shp = inp.shape
        self.fixed = (shp[2], shp[3]) if isinstance(shp[2], int) and isinstance(shp[3], int) else None
        self.range, self.scale, self.tile = input_range, scale, tile
        log.info("loaded ONNX model %s fixed=%s providers=%s", Path(path).name, self.fixed, self.sess.get_providers())

    def _run(self, rgb: np.ndarray) -> np.ndarray:
        x = rgb.astype(np.float32) / 255.0
        if self.range == "-1_1":
            x = x * 2.0 - 1.0
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        y = self.sess.run([self.out_name], {self.in_name: x})[0][0]
        y = y.transpose(1, 2, 0)
        if self.range == "-1_1":
            y = (y + 1.0) / 2.0
        return np.clip(y * 255.0, 0, 255).astype(np.uint8)

    def _tile_run(self, rgb: np.ndarray, t: int, overlap: int = 16) -> np.ndarray:
        h, w = rgb.shape[:2]
        s = self.scale
        out = np.zeros((h * s, w * s, 3), np.uint8)
        step = max(1, t - 2 * overlap)
        for y0 in range(0, h, step):
            for x0 in range(0, w, step):
                y1, x1 = min(h, y0 + t), min(w, x0 + t)
                ys, xs = max(0, y1 - t), max(0, x1 - t)
                patch = rgb[ys:y1, xs:x1]
                ph, pw = patch.shape[:2]
                if self.fixed and (ph, pw) != self.fixed:
                    patch = cv2.copyMakeBorder(patch, 0, self.fixed[0] - ph, 0, self.fixed[1] - pw, cv2.BORDER_REFLECT)
                else:   # pad to a multiple of 16 (transformer window sizes)
                    pad_h, pad_w = (-ph) % 16, (-pw) % 16
                    if pad_h or pad_w:
                        patch = cv2.copyMakeBorder(patch, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
                res = self._run(patch)[: ph * s, : pw * s]
                # write only the central region of each tile to avoid seams
                cy0 = 0 if ys == 0 else overlap
                cx0 = 0 if xs == 0 else overlap
                cy1 = ph if y1 == h else ph - overlap
                cx1 = pw if x1 == w else pw - overlap
                out[(ys + cy0) * s:(ys + cy1) * s, (xs + cx0) * s:(xs + cx1) * s] = res[cy0 * s:cy1 * s, cx0 * s:cx1 * s]
        return out

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t = self.fixed[0] if self.fixed else self.tile
        h, w = rgb.shape[:2]
        if t and (h > t or w > t or self.fixed):
            out = self._tile_run(rgb, t)
        else:
            pad_h, pad_w = (-h) % 16, (-w) % 16
            p = cv2.copyMakeBorder(rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT) if (pad_h or pad_w) else rgb
            out = self._run(p)[: h * self.scale, : w * self.scale]
        return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
