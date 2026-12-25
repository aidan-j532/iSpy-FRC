# Third-Party Licenses

iSpy is licensed under PolyForm Noncommercial 1.0.0 (see LICENSE). The
following third-party components are distributed under their own terms:

## How third-party licenses interact with iSpy-FRC

The PolyForm Noncommercial License 1.0.0 applies to original iSpy-FRC material owned or controlled by the Project's relevant rights holders.

It does not replace, override, or modify the licenses governing third-party software, pretrained models, datasets, hardware SDKs, or other independently licensed materials.

Third-party components remain subject to their original copyright, license, attribution, redistribution, and other applicable requirements.

Some components are bundled with the repository, while others are installed or downloaded on demand. Their distribution status is described in the relevant sections below.

Users and redistributors must review the applicable third-party licenses before distributing these components or building products that include them.

### Optional dependencies and conversion environments

Some iSpy functionality installs additional software into separate Python environments.

These environments may contain independently licensed packages, including packages that use licenses different from the main iSpy-FRC license.

Installing a package into a separate environment does not, by itself, establish that the package is legally independent of iSpy-FRC or resolve any licensing obligations.

The presence of an optional dependency does not automatically change the license of the entire repository. However, the applicable licensing requirements must be evaluated for each component and its manner of use and distribution.

### Model files and pretrained checkpoints

Model weights and checkpoints are not automatically covered by the license of the code that downloads or uses them.

Each model must be evaluated according to its own source, copyright ownership, model card, license, and applicable terms.

Do not assume that a model is covered by PolyForm Noncommercial merely because iSpy downloads or uses it.

### Contributor-owned material

Contributions from independent developers remain subject to the permissions granted by their respective rights holders.

The Project Maintainer cannot grant rights in third-party material or contributor-owned material beyond the permissions actually obtained.

Ultralytics-related components are optional and are not intended to
be part of the ordinary runtime inference installation.

Their separate licensing requirements must be evaluated independently.
The use of a separate conversion process does not, by itself, establish
that all licensing obligations are resolved.

## RKNN-Toolkit2 wheels
Mirrored from https://github.com/airockchip/rknn-toolkit2 for install
convenience (see iSpy/boot/converter_envs.py, RKNN_FULL_WHEELS). These wheels
are distributed under Rockchip's RKNN SDK License, not BSD-3-Clause. That
license grants redistribution of modifications or derivative works solely for
design, development, and testing of applications compatible with Rockchip
products, and it contains separate third-party notices, export-control, and
termination conditions. Review the complete terms before redistributing the
wheels or using them outside that scope.
© Rockchip Electronics Co., Ltd.
Full text: https://github.com/airockchip/rknn-toolkit2/blob/master/LICENSE

## TFLite converter environment (optional, downloaded on demand)
iSpy's `tflite` conversion environment installs build-time packages into a
cache directory; none are bundled in this repository. The principal packages
and their licenses are:

- **TensorFlow 2.19**, **Keras**, **tf-keras**, **ai-edge-litert** -
  Apache-2.0. TensorFlow: https://github.com/tensorflow/tensorflow/blob/master/LICENSE
- **onnx2tf** - MIT. https://github.com/PINTO0309/onnx2tf
- **onnx**, **onnx_graphsurgeon** - Apache-2.0.
  https://github.com/onnx/onnx
- **onnxslim** - MIT. https://github.com/inisis/onnxslim
- **sng4onnx** - MIT. https://github.com/PINTO0309/sng4onnx
- **Ultralytics** - AGPL-3.0, installed only inside the build environment (and
  the optional `[optimizer]` extra) and never imported by the runtime inference
  process. See https://github.com/ultralytics/ultralytics/blob/main/LICENSE.

TensorFlow and its transitive dependencies may carry their own notices; review
the installed distributions' license files before redistributing the
environment or building a product image around it.

## TensorRT (NVIDIA, optional download)
The TensorRT pip wheels used to build and run `.engine` artifacts (FP32 or
INT8) on NVIDIA hardware - the `tensorrt` package plus the
`tensorrt-cuXX` / `tensorrt-cuXX-bindings` / `tensorrt-cuXX-libs` wheels -
are proprietary NVIDIA software ("Proprietary" on PyPI). They are governed
by the LICENSE AGREEMENT FOR NVIDIA SOFTWARE DEVELOPMENT KITS with its
TensorRT supplement
(https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/sla.html),
which licenses the SDK for developing applications only for use in systems
with NVIDIA GPUs and permits redistribution of only the runtime .so/.dll
files under its distribution requirements. The wheels are installed on
demand into the Python environment (see the `[dev]` extra's
`tensorrt>=10.0.0` entry) and are never bundled with, or redistributed by,
iSpy. Review NVIDIA's terms before redistributing an environment that
contains them, or a product image built around them.

## Ultralytics YOLO pretrained weights (optional download)
_default_detect.pt and _default_pose.pt, when downloaded, are stock
Ultralytics pretrained checkpoints obtained from
https://github.com/ultralytics/assets/releases. They are NOT bundled in
this repository and are licensed separately under AGPL-3.0 by Ultralytics,
independent of iSpy's own PolyForm Noncommercial license. See
https://github.com/ultralytics/ultralytics/blob/main/LICENSE.
iSpy never imports Ultralytics code at runtime (see the subprocess
isolation architecture in iSpy/boot/_convert_worker.py);
Ultralytics-related components are optional and are not intended to be
part of the ordinary runtime inference installation, and neither the
weights nor the optional `[optimizer]` build-time dependency ships inside
the PolyForm-licensed codebase. At boot, a per-model license notice is
written to YoloModels/LICENSE.txt (see iSpy/boot/default_models.py).

## iSpy fuel-detect default model (optional download)
_default_v26_detect_for_fuel.pt is a checkpoint trained by the iSpy project
owner using Ultralytics code and training. It is therefore an
Ultralytics-derived AGPL-3.0 model, not an independently relicensable
PolyForm asset. The project's own training contribution is released under
AGPL-3.0 with the checkpoint. It is downloaded on demand from the project's
own GitHub release
(https://github.com/aidan-j532/iSpy-FRC/releases/download/Fuel_Detect_Model/fuel_detection_v26.pt)
and, like the Ultralytics checkpoints, is not bundled inside the
PolyForm-licensed codebase.

## Depth Anything V2 Small (optional download)
The `depth-anything/Depth-Anything-V2-Small-hf` checkpoint (24.8M params,
DPT/DINOv2 architecture, Lihe Yang et al.) is downloaded on demand via the
transformers `from_pretrained` API into YoloModels/huggingface/ (see
iSpy/vision/pipelines/depth_anything.py). It is NOT bundled in this
repository. The model card declares this checkpoint under the Apache-2.0
license, unlike Depth Anything V2 Base/Large which are CC-BY-NC-4.0, so V2
Small carries no noncommercial restriction. See
https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf.

## Bundled frontend libraries
Vendored under iSpy/web/static/vendor/ and served to the web dashboard.
The text below reflects only what is discoverable in the file headers
(version strings / license banners); entries without a visible license
header are flagged for manual verification.

- **three.module.js** - Three.js REVISION r164
  - LICENSE CONFIRMED: MIT - the file header carries
    `SPDX-License-Identifier: MIT` and it is byte-identical to the
    official `three@0.164.0/build/three.module.js` npm artifact
    (modulo CRLF line endings).
- **OrbitControls.js** - three.js r164 orbit controls example addon
  - LICENSE CONFIRMED: MIT - byte-identical to the official
    `three@0.164.0/examples/jsm/controls/OrbitControls.js` npm
    artifact (modulo CRLF line endings).
- **chart.umd.min.js** - Chart.js 4.4.0, no license banner in the minified
  file, source of origin previously unknown
  - LICENSE CONFIRMED: MIT - replaced with the official
    `chart.js@4.4.0/dist/chart.umd.min.js` npm artifact (sha256
    0e2326c686...aac6abff0) on 2026-09-06. Chart.js is MIT licensed
    (https://github.com/chartjs/Chart.js/blob/v4.4.0/LICENSE.md).
- **lines/** (LineSegments2.js, LineMaterial.js, LineSegmentsGeometry.js) -
  three.js r164 line-segment addon used for OBB track overlays in viewer3d
  - LICENSE CONFIRMED: MIT - body text byte-identical to the official
    `three@0.164.0/examples/jsm/lines/*` npm artifacts (modulo CRLF line
    endings); each file is annotated with the same SPDX MIT banner as
    three.module.js (sha256 of the annotated vendored copies:
    LineSegments2.js 95e71f7ca10c959a, LineMaterial.js 09a3697b4bba6f50,
    LineSegmentsGeometry.js f1bbc6deb767bff2).