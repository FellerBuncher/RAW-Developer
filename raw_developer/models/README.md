# Models

| File | What it does | Source | Licence |
|---|---|---|---|
| `clip-vit-b32-vision-int8.onnx` | recognises the kind of scene; fingerprint for "photos like this one" | OpenAI CLIP ViT-B/32, ONNX export [Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32) on Hugging Face | MIT |
| `face_detection_yunet_2023mar.onnx` | finds faces | [YuNet, OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT |
| `scenes.npz` | CLIP text embeddings of the scene descriptions, made by `tools/build_scene_embeddings.py` | this project | [as this project](../../LICENSE) |
| `u2netp.onnx` | finds the subject | [U²-Net](https://github.com/xuebinqin/U-2-Net), small version; ONNX export [BritishWerewolf/U-2-Netp](https://huggingface.co/BritishWerewolf/U-2-Netp) | Apache-2.0 |
| `sky.onnx` | finds the sky | [Sky-Segmentation-and-Post-processing](https://github.com/xiongzhu666/Sky-Segmentation-and-Post-processing), © 2021 xiongzhu666 | MIT |
| `migan.onnx` | paints what is behind a removed object | [MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN), © 2024 Picsart AI Research, trained on Places2; [andraniksargsyan/migan](https://huggingface.co/andraniksargsyan/migan) | MIT |
| `realesr-general-x4v3.onnx` | makes an export twice as large | [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), © 2021 Xintao Wang; ONNX export [CoderViking/realesr-general-x4v3-onnx](https://huggingface.co/CoderViking/realesr-general-x4v3-onnx) | BSD-3-Clause, below |
| `lenses.xml.gz` | measurements of cameras and lenses | [Lensfun database](https://github.com/lensfun/lensfun) | CC BY-SA 3.0 |
| `nikon.json.gz` | which lens a Nikon SLR means | [ExifTool](https://exiftool.org) by Phil Harvey; list of lenses by Robert Rottmerhusen and others | same terms as Perl: Artistic License or GPL |
| `films.xz` | film looks | [RawTherapee Film Simulation Collection](https://rawpedia.rawtherapee.com/Film_Simulation) by Pat David, Pavlov Dmitry and Michael Ezra; PictureFX by Marc Roovers | CC BY-SA 4.0 |

Changes: four networks (subject, sky, removing, enlarging) are stored in half precision and the sky finder was converted from ncnn
(`tools/build_small_models.py`); the lens database was put into one file in an older format (`tools/build_lens_profiles.py`);
the lens list was taken out of ExifTool's Nikon module (`tools/build_nikon_lenses.py`);
the film looks were resampled to 21 steps per colour (`tools/build_film_looks.py`).

The CLIP file (89 MB) is not in git. The installer contains it; when you run from source, the app offers to download
it once. Its SHA-256 is fixed in `raw_developer/vision.py`, and a file that differs is never used.

AI noise reduction is not in the installer either. The app asks before it downloads
[NAFNet](https://github.com/megvii-research/NAFNet) (54 MB, MIT, © 2022 megvii-model; parts from BasicSR, Apache-2.0) as packed by
[strangelab/NAFNet-Compact-Darktable](https://huggingface.co/strangelab/NAFNet-Compact-Darktable), with a fixed SHA-256 in
`raw_developer/restore.py`.

## Licence of Real-ESRGAN

BSD 3-Clause License

Copyright (c) 2021, Xintao Wang. All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following
conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer
   in the documentation and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT
NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL
THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
