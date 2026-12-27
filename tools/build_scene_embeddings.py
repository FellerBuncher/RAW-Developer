"""Precompute the CLIP text embeddings of the scene prompts (developer tool, not part of the app).

    python -m pip install "tokenizers<1"
    python tools/build_scene_embeddings.py text_model_quantized.onnx tokenizer.json

Both files come from https://huggingface.co/Xenova/clip-vit-base-patch32. The app ships only the result,
raw_developer/models/scenes.npz, so it needs neither the text model nor a tokenizer.
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

SCENES = {
    "aviation": ["an aircraft flying in the sky", "a fighter jet at an airshow", "a helicopter", "an airplane on a runway"],
    "birds": ["a bird", "a bird in flight", "a bird sitting on a branch"],
    "wildlife": ["a wild animal in nature", "a dog or a cat", "an animal"],
    "portrait": ["a portrait of a person", "a close-up of a face", "a posed photo of a person"],
    "people": ["a group of people at an event", "people at a party", "a crowd of people"],
    "landscape": ["a landscape", "mountains and a valley", "a forest", "a beach and the sea"],
    "sunset": ["a sunset", "a sunrise with an orange sky", "golden hour light"],
    "night": ["a night scene", "a city at night", "stars in the night sky", "fireworks"],
    "architecture": ["a building", "a city street", "the interior of a building"],
    "macro": ["a macro photo of an insect", "an extreme close-up"],
    "flowers": ["a flower", "plants in a garden"],
    "sport": ["an athlete in action", "a sports match"],
    "vehicles": ["a car", "a motorcycle", "a truck", "a train"],
    "stage": ["a concert on stage", "a band playing under stage lights"],
    "food": ["a plate of food", "a drink on a table"],
    "general": ["an object", "a random snapshot"],
}
TEMPLATES = ["a photo of {}.", "{}", "a photograph showing {}."]


def main(model: str, tokenizer: str) -> None:
    tok, net = Tokenizer.from_file(tokenizer), ort.InferenceSession(model, providers=["CPUExecutionProvider"])

    def embed(text: str) -> np.ndarray:
        ids = np.array([tok.encode(text).ids], dtype=np.int64)
        feed = {i.name: ids if i.name == "input_ids" else np.ones_like(ids) for i in net.get_inputs()}
        v = net.run(["text_embeds"], feed)[0][0]
        return v / np.linalg.norm(v)

    names, vectors = [], []
    for scene, prompts in SCENES.items():
        for prompt in prompts:
            v = np.mean([embed(t.format(prompt)) for t in TEMPLATES], axis=0)
            names.append(scene)
            vectors.append(v / np.linalg.norm(v))
    out = Path(__file__).parents[1] / "raw_developer" / "models" / "scenes.npz"
    np.savez_compressed(out, names=np.array(names), vectors=np.array(vectors, dtype=np.float32))
    print(f"{len(names)} prompts, {len(SCENES)} scenes -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
