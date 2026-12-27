# Models

| File | What it does | Source | Licence |
|---|---|---|---|
| `clip-vit-b32-vision-int8.onnx` | recognises the kind of scene; fingerprint for "photos like this one" | OpenAI CLIP ViT-B/32, ONNX export [Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32) on Hugging Face | MIT |
| `face_detection_yunet_2023mar.onnx` | finds faces | [YuNet, OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT |
| `scenes.npz` | CLIP text embeddings of the scene descriptions, made by `tools/build_scene_embeddings.py` | this project | MIT |
| `u2netp.onnx` | finds the subject | [U²-Net](https://github.com/xuebinqin/U-2-Net), small version; ONNX export [BritishWerewolf/U-2-Netp](https://huggingface.co/BritishWerewolf/U-2-Netp) | Apache-2.0 |
| `sky.onnx` | finds the sky | [Sky-Segmentation-and-Post-processing](https://github.com/xiongzhu666/Sky-Segmentation-and-Post-processing), © 2021 xiongzhu666 | MIT |
| `migan.onnx` | paints what is behind a removed object | [MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN), © 2024 Picsart AI Research, trained on Places2; [andraniksargsyan/migan](https://huggingface.co/andraniksargsyan/migan) | MIT |
| `lenses.xml.gz` | measurements of cameras and lenses | [Lensfun database](https://github.com/lensfun/lensfun) | CC BY-SA 3.0 |
| `films.xz` | film looks | [RawTherapee Film Simulation Collection](https://rawpedia.rawtherapee.com/Film_Simulation) by Pat David, Pavlov Dmitry and Michael Ezra; PictureFX by Marc Roovers | CC BY-SA 4.0 |

Changes: the three networks above are stored in half precision and the sky finder was converted from ncnn
(`tools/build_small_models.py`); the lens database was put into one file in an older format (`tools/build_lens_profiles.py`);
the film looks were resampled to 21 steps per colour (`tools/build_film_looks.py`).

The CLIP file (89 MB) is not in git. The installer contains it; when you run from source, the app offers to download
it once. Its SHA-256 is fixed in `raw_developer/vision.py`, and a file that differs is never used.
