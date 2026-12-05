# Third-party licences

Regenerate the table with `python scripts/check_licenses.py --markdown`. The test suite
runs the same script and fails if any installed package is GPL, AGPL or LGPL.

## Python packages (everything installed by `requirements.lock`, Windows, 2026-12-05)

| Package | Version | Licence (from metadata) | Status |
|---|---|---|---|
| colorama | 0.4.6 | BSD License | permissive |
| coloredlogs | 15.0.1 | MIT | permissive |
| filelock | 4.3.3 | MIT | permissive |
| flatbuffers | 25.12.19 | Apache 2.0 | permissive |
| fsspec | 2026.9.0 | BSD-3-Clause | permissive |
| humanfriendly | 10.1 | MIT | permissive |
| iniconfig | 2.3.1 | MIT | permissive |
| Jinja2 | 3.1.6 | BSD License | permissive |
| MarkupSafe | 3.0.4 | BSD-3-Clause | permissive |
| mpmath | 1.3.0 | BSD | permissive |
| networkx | 3.6.1 | BSD-3-Clause | permissive |
| numpy | 2.1.3 | BSD License | permissive |
| onnx | 1.17.0 | Apache License v2.0 | permissive |
| onnxruntime | 1.20.1 | MIT License | permissive |
| opencv-python-headless | 4.10.0.84 | Apache 2.0 (see the FFmpeg note below) | permissive* |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause | permissive |
| pillow | 11.0.0 | MIT-CMU (HPND) | permissive** |
| pluggy | 1.7.0 | MIT | permissive |
| protobuf | 7.36.2 | BSD-3-Clause | permissive |
| pyreadline3 | 3.5.6 (Windows only) | BSD | permissive |
| pytest | 8.3.4 | MIT | permissive |
| PyYAML | 6.0.2 | MIT | permissive |
| sympy | 1.13.1 | BSD | permissive |
| torch | 2.6.0 | BSD-3-Clause | permissive |
| torchvision | 0.21.0 | BSD-3-Clause | permissive |
| typing_extensions | 4.16.0 | PSF-2.0 | permissive** |

**Needs your decision.** \* The `opencv-python-headless` wheel bundles an FFmpeg build licensed
**LGPL-2.1**. The wheel uses it to read and write video files. It is dynamically linked
inside the wheel, which is the usual way to comply with the LGPL, and the
Python package and OpenCV itself are Apache-2.0. LGPL is not GPL or AGPL, but it is
not on your Apache/MIT/BSD list. Every pip-installable video reader bundles FFmpeg the
same way: PyAV bundles LGPL FFmpeg, and imageio-ffmpeg bundles a GPL build. The
alternative is to make a system FFmpeg install a requirement.

\*\* Pillow (MIT-CMU/HPND) and typing_extensions (PSF-2.0) are OSI-approved
permissive licences with no copyleft. They are listed separately only because they are not literally
named Apache, MIT or BSD.

## Tools used by setup (not imported at runtime)

- uv 0.9.5 (MIT or Apache-2.0): creates the environment and downloads Python 3.11.
- Python 3.11 (PSF-2.0).

## Model weights

The torchvision code is BSD-3-Clause. The COCO-pretrained weights that it downloads
from download.pytorch.org on first use were trained on COCO. The COCO annotations are
CC BY 4.0, and the images carry mixed Flickr licences. Fine-tuning such weights for
commercial use is common practice, but get legal advice before relying on it for a
major contract.

## Demo data

`sitetune demo` downloads photos from the Open Images V7 validation set (Google). It
keeps only images whose licence field is CC BY 2.0. The annotations are CC BY 4.0.
Author, licence and source URL for every image are written to
`<demo>/raw/ATTRIBUTION.csv`. Keep that file with any copy of the demo output you share.

## Labelling tool

Label Studio Community Edition (Apache-2.0) is installed and run separately, never
imported by sitetune.
