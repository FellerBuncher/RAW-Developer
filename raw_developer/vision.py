"""What is in the picture: CLIP (from Hugging Face) for the scene and a visual fingerprint, YuNet for faces,
two small networks for the subject and the sky, and MI-GAN to paint what is behind a removed object.

All run on this PC through onnxruntime / OpenCV. The installer contains them; when running from source, CLIP is
downloaded once and checked against a fixed hash.
"""
from __future__ import annotations

import hashlib
import os
import threading
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache, lru_cache
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).parent / "models"
CLIP_NAME = "clip-vit-b32-vision-int8.onnx"
CLIP_URL = ("https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/"
            "6b7c523703ae26e39be4b03774966f8571c7f523/onnx/vision_model_quantized.onnx")
CLIP_SHA256 = "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

SCENE_LABELS = {
    "aviation": "Aviation", "birds": "Birds", "wildlife": "Animals", "portrait": "Portrait", "people": "People & events",
    "landscape": "Landscape", "sunset": "Sunset & golden hour", "night": "Night", "architecture": "Architecture & street",
    "macro": "Macro", "flowers": "Flowers & plants", "sport": "Sport", "vehicles": "Vehicles", "stage": "Concert & stage",
    "food": "Food & drink", "general": "General",
}
_lock = threading.Lock()


@dataclass
class Seen:
    scene: str = "general"
    confidence: float = 0.0
    embedding: np.ndarray | None = None                  # what the learning compares photos by
    faces: list[tuple[float, float, float, float]] = field(default_factory=list)      # x0, y0, x1, y1 (0..1)


def clip_path() -> Path:
    bundled = MODELS / CLIP_NAME
    if bundled.exists():
        return bundled
    from .store import data_dir
    return data_dir() / "models" / CLIP_NAME


def ready() -> bool:
    return clip_path().exists()


def download(target: Path | None = None, progress: Callable[[int, int], None] | None = None, url: str = CLIP_URL,
             sha256: str = CLIP_SHA256) -> Path:
    """Fetch CLIP (or another model) from Hugging Face; a file that does not match the expected hash is never used."""
    target = target or clip_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    part, digest = target.with_suffix(".part"), hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": "RAW-Developer"})
    with urllib.request.urlopen(request, timeout=30) as r, open(part, "wb") as f:
        total, done = int(r.headers.get("Content-Length") or 0), 0
        while chunk := r.read(1 << 18):
            f.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            if progress:
                progress(done, total)
    if digest.hexdigest() != sha256:
        part.unlink()
        raise OSError("the AI model did not arrive intact")
    os.replace(part, target)
    return target


@lru_cache(maxsize=1)
def _clip():
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, (os.cpu_count() or 4) // 2)
    return ort.InferenceSession(str(clip_path()), options, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=1)
def _scenes() -> tuple[np.ndarray, np.ndarray]:
    data = np.load(MODELS / "scenes.npz")
    return data["names"], data["vectors"]


def embed(rgb: np.ndarray) -> np.ndarray:
    """CLIP fingerprint of an 8-bit picture. The whole frame is squeezed in: subjects are often off-centre."""
    small = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    x = ((small - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    v = _clip().run(None, {"pixel_values": x})[0][0]
    return (v / np.linalg.norm(v)).astype(np.float32)


def scene_of(embedding: np.ndarray) -> tuple[str, float]:
    names, vectors = _scenes()
    score = np.exp(100 * (vectors @ embedding - (vectors @ embedding).max()))
    total = {n: float(score[names == n].max()) for n in dict.fromkeys(names)}
    best = max(total, key=total.get)
    return str(best), total[best] / sum(total.values())


def find_faces(rgb: np.ndarray) -> list[tuple[float, float, float, float]]:
    h, w = rgb.shape[:2]
    k = min(1.0, 640 / max(h, w))
    small = cv2.cvtColor(cv2.resize(rgb, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
    size = (small.shape[1], small.shape[0])
    net = cv2.FaceDetectorYN.create(str(MODELS / "face_detection_yunet_2023mar.onnx"), "", size, 0.8)
    _, found = net.detect(small)
    boxes = [] if found is None else [f[:4] / np.array([*size, *size]) for f in found]
    return [(float(x), float(y), float(x + bw), float(y + bh)) for x, y, bw, bh in boxes if bh > 0.04]


@cache
def _network(name: str):
    import onnxruntime as ort
    return ort.InferenceSession(str(MODELS / name), providers=["CPUExecutionProvider"])


def _find(network: str, rgb: np.ndarray, mean=0.0, std=1.0) -> np.ndarray:
    """What one of the two finders makes of a picture: a map of 320 x 320."""
    small = cv2.resize(rgb, (320, 320), interpolation=cv2.INTER_AREA).astype(np.float32) / max(1, rgb.max())
    x = ((small - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
    with _lock:
        return _network(network).run(None, {"input.1": x})[0][0, 0]


def _follow_edges(found: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """A rough map with edges that follow the picture (guided filter)."""
    k = min(1.0, 800 / max(rgb.shape[:2]))
    guide = cv2.cvtColor(cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    mask = cv2.resize(found, guide.shape[::-1], interpolation=cv2.INTER_CUBIC)
    mean = lambda v: cv2.blur(v, (13, 13))
    a = (mean(guide * mask) - mean(guide) * mean(mask)) / (mean(guide * guide) - mean(guide) ** 2 + 1e-4)
    return np.clip((mean(a) * guide + mean(mean(mask) - a * mean(guide)) - 0.15) / 0.7, 0, 1)


def _subject(rgb: np.ndarray) -> np.ndarray:
    found = _find("u2netp.onnx", rgb, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    return (found - found.min()) / max(1e-6, float(np.ptp(found)))


def outline(rgb: np.ndarray) -> np.ndarray:
    """Where the subject of an 8-bit picture is, 0..1."""
    return _follow_edges(_subject(rgb), rgb)


def around(rgb: np.ndarray) -> np.ndarray:
    """The air close to the subject, and a little of the subject itself, 0..1: where an aircraft makes condensation."""
    seen = outline(rgb)
    subject = (seen > 0.4).astype(np.float32)
    h, w = subject.shape
    reach = 0.02 * w + 0.12 * float(np.sqrt(subject.sum()))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(reach) + 1,) * 2)
    return np.clip(cv2.GaussianBlur(cv2.dilate(subject, disc), (0, 0), reach / 2), 0, 1) * (1 - 0.6 * seen)       # gently on the skin


def sky(rgb: np.ndarray) -> np.ndarray | None:
    """Where the sky is, 0..1, or None when there is none."""
    found, subject = _find("sky.onnx", rgb), _subject(rgb)
    found = found * (1 - subject * np.clip((1 - found) / 0.1, 0, 1))         # faint aircraft and birds are not sky
    small = cv2.resize(rgb, (320, 320), interpolation=cv2.INTER_AREA).astype(np.float32)
    rough = np.abs(small - cv2.GaussianBlur(small, (0, 0), 4)).max(axis=2)
    rest = subject < 0.2
    known, doubt = found > 0.8, found > 0.02
    if known.mean() < 0.1 and rest[:20].mean() > 0.6 and np.percentile(rough[rest], 80) < 4:
        known, doubt = rest, True                                            # a plain grey sky can go unnoticed
    # Where the network hesitates: smooth parts with the colour of the sky beside them are sky as well.
    near = cv2.GaussianBlur(np.dstack([small * known[..., None], known]).astype(np.float32), (0, 0), 40)
    away = np.abs(small - near[..., :3] / np.maximum(near[..., 3:], 1e-3)).max(axis=2) + rough
    alike = np.clip((22 - away) / 10, 0, 1) * (1 - subject) * doubt
    found = np.maximum(found, alike.astype(np.float32))
    return _follow_edges(found, rgb) if found.mean() > 0.02 else None


def fill(rgb: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """An 8-bit picture with the hole painted in from its surroundings (MI-GAN)."""
    x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
    with _lock:
        out = _network("migan.onnx").run(None, {"image": x, "mask": np.where(hole, 0, 255).astype(np.uint8)[None, None]})[0]
    return out[0].transpose(1, 2, 0)


def look(rgb: np.ndarray) -> Seen:
    """Everything the AI wants to know about a picture. Works without CLIP too, just less specific."""
    with _lock:
        seen = Seen(faces=find_faces(rgb))
        if ready():
            seen.embedding = embed(rgb)
            seen.scene, seen.confidence = scene_of(seen.embedding)
    if seen.scene in ("general", "people") and any((y1 - y0) > 0.18 for _, y0, _, y1 in seen.faces):
        seen.scene = "portrait"
    return seen
