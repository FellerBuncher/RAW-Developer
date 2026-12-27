# Models

| File | What it does | Source | Licence |
|---|---|---|---|
| `clip-vit-b32-vision-int8.onnx` | recognises the kind of scene; fingerprint for "photos like this one" | OpenAI CLIP ViT-B/32, ONNX export [Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32) on Hugging Face | MIT |
| `face_detection_yunet_2023mar.onnx` | finds faces | [YuNet, OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT |
| `scenes.npz` | CLIP text embeddings of the scene descriptions, made by `tools/build_scene_embeddings.py` | this project | MIT |

The CLIP file (89 MB) is not in git. The installer contains it; when you run from source, the app offers to download
it once. Its SHA-256 is fixed in `raw_developer/vision.py`, and a file that differs is never used.
