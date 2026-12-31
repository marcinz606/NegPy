The IR dust reconstruction in negpy/features/retouch/logic.py ports algorithm
concepts (continuous defect score, score-weighted multiscale reconstruction,
original-floor writer rule, interior-radius routing with feathered compositing)
from digital-fauxice, Copyright (c) 2026 Rohan Pandula, MIT License.
https://github.com/rohanpandula/digital-fauxice

Grain Reduction (negpy_core/src/grain.rs) follows the block transform and the
magnitude gain of Digital GEM as documented and reimplemented in GEM-RE, Copyright (c) 2026
ozbargain10, MIT License. Modified by NegPy: it measures the grain in log density per
frame and uses one gain for all channels.
https://github.com/ozbargain10/GEM-RE

The crossover table of Fade Restoration (`measure_crossover`, `crossover_offsets`,
`_shape_cubic` and `tone_band_refs` in negpy/features/process/fade.py, `neutral_bands`
in negpy_core/src/fade.rs) ports the per-band neutral lean, the mean-shift cluster,
the cast/crossover split and the Fritsch-Carlson table from NegativeConverter's
expired-film rescue (negative2positive/src/pipeline/expiredRescue.js), Copyright (c)
2025 lex, MIT License. Modified by NegPy: it measures and applies the table in log
density after the fade matrix, not on the display-encoded positive.
https://github.com/lexluthor0304/NegativeConverter

The chart shapes in negpy_core/src/chart.rs follow Qt's QStroker and QDashStroker for
outlines and dashes, Copyright (C) The Qt Company Ltd., used under the GPL v3, and the
gray rasterizer of the FreeType Project (which Qt paints with) for coverage, under the
FreeType License. Modified by NegPy: coverage adds up on a grid of cells.
Portions of this software are copyright (C) The FreeType Project (https://freetype.org).
All rights reserved.
https://code.qt.io/cgit/qt/qtbase.git

The Plustek USB driver lives in the separate [pyopticfilm](https://github.com/jboneng/pyopticfilm) package. NegPy integrates it via `negpy/infrastructure/scanners/plustek_backend.py`. That driver includes
material derived from or informed by the SANE Project genesys backend
(Scanner Access Now Easy), GNU GPL:

  https://gitlab.com/sane-project/backends

Relevant upstream areas include (non-exhaustive): backend/genesys USB protocol,
register tables, motor/sensor/frontend tables, and image pipeline helpers.
Plustek, OpticFilm, and related names are trademarks of their respective owners;
NegPy is not affiliated with or endorsed by Plustek Inc.

The spectral dye density curves in scripts/print_dyes/kodak_ra4_e4021.csv (Kodak
E-4021, 2009) and scripts/print_dyes/kodak_2393_h1_2393.csv (Kodak H-1-2393t,
1998), and the 2393 characteristic curves that the Kodak Vision Premier 2393
profile in negpy/features/exposure/papers.py is fitted to, are derived from
spektrafilm by Andrea Volpato, licensed CC BY-SA 4.0:

  https://github.com/andreavolpato/spektrafilm
  https://github.com/andreavolpato/spektrafilm/blob/main/SPEKTRAFILM_LICENSE.txt

The Status A characteristic curves in scripts/print_curves/ (Kodak E-4021 for
Portra Endura and Supra Endura, E-4070 for Endura Premier) and the Status A
responsivities in scripts/print_dyes/status_a.csv are derived from spektrafilm's
traces under the same license, resampled to a shared grid; d_max_drop in papers.py
is solved from them (scripts/fit_d_max_drop.py). The curves for Ultra Endura and
Ektacolor Edge are read by NegPy from Kodak's own sheets (E-4020, 2008, and
E-7020, 2019; scripts/digitize_datasheet_curves.py).
The Multigrade FB Classic curves are read by NegPy from Ilford's own sheet (October 2013).

Modified by NegPy: the CSVs keep each profile's channel_density on its 5 nm grid
where all three dyes are defined; print_luts/kodak_e4021.npz and kodak_2393.npz
are baked from them, and papers.py holds the tone constants fitted to that data. NegPy distributes them under the GPL v3, which
Creative Commons lists as a BY-SA compatible license.

The print LUTs negpy/features/exposure/print_luts/fuji_ca_dpii.npz and
fuji_ca_hd.npz, and the paper white, base tint and Dmax of the Fujicolor
Crystal Archive stocks in papers.py, are derived from Fujifilm's Frontier-PD
printer profiles for Crystal Archive DPII and HD paper (FUJIFILM, made with Argyll CMS). The profiles are not distributed with
NegPy.

The print LUT negpy/features/exposure/print_luts/frontier.npz is derived from the
color reproduction tables (ColorData.dat) of the Fujifilm Frontier
350/370 A1 system software v7.6. The tables are not distributed with NegPy.

The print LUT negpy/features/exposure/print_luts/nikon_scan.npz and the curve of
the Digital (Nikon Scan) stock in papers.py are derived from the color
management tables (CML4) and the LS-5000 tone curve of Nikon Scan 4, as
documented by the cool-colors project (Rohan Pandula,
https://github.com/rohanpandula/cool-colors). The tables are not distributed
with NegPy.

scripts/crosstalk_dyes/kodak_vision3_dyes.csv is the mean of spektrafilm's
traces of the Kodak VISION3 50D, 200T, 250D and 500T dye curves (H-1-5203,
H-1-5207, H-1-5213, H-1-5219), resampled to 5 nm, under the same license. The
Kodak consumer and VERITA 200D crosstalk estimates in crosstalk/ are fitted with
it.

The DX numbers, the Kodak Ultra Max edge code and two respool sources in the
`edge` entries of gear/film_stocks.json come from The Big Film Database
(dxdatabase) © 2018 by Dxdatabase, licensed CC BY-SA 4.0 and provided as is,
without warranties:

  http://industrieplus.alwaysdata.net/dxdatabase/
  https://github.com/dxdatabase/Open-source-film-database
  https://thebigfilmdatabase.merinorus.com/
  https://creativecommons.org/licenses/by-sa/4.0/

Modified by NegPy: each four-digit DX number is split into the part 1 and part 2
of the film edge barcode. NegPy distributes them under the GPL v3, which
Creative Commons lists as a BY-SA compatible license.

The negpy_core extension module links these Rust crates: PyO3 and rust-numpy
(MIT OR Apache-2.0; rust-numpy BSD-2-Clause), rayon and crossbeam (MIT OR
Apache-2.0), ndarray, num-traits, num-complex, num-integer, matrixmultiply and
rawpointer (MIT OR Apache-2.0), libc, once_cell, either, portable-atomic and
rustc-hash (MIT OR Apache-2.0), multiversion and target-features (MIT OR Apache-2.0), libm (MIT, a port of
musl's math library), rustfft, realfft, primal-check, strength_reduce and transpose (MIT OR
Apache-2.0), miniz_oxide (MIT OR Zlib OR Apache-2.0), adler2 (0BSD OR MIT OR Apache-2.0),
crc32fast and cfg-if (MIT OR Apache-2.0).
negpy_core/Cargo.lock lists the exact versions.

negpy_core/src/ahd.rs and negpy_core/src/ahd/ port the AHD demosaic of LibRaw 0.22.1
(https://www.libraw.org/), Copyright (C) 2008-2025 LibRaw LLC, used under the GNU
LGPL version 2.1, with code from dcraw.c, Copyright 1997-2018 Dave Coffin.
negpy_core/src/markesteijn.rs ports its X-Trans demosaic, by Frank Markesteijn, under
the same terms.

negpy_core/src/resize.rs and negpy_core/src/filter.rs port OpenCV's float32 area
resize, separable filter engine and bit-exact Gaussian kernel (including its
softfloat exp table) so their results match cv2 bit for bit. negpy_core/src/lsd.rs
ports OpenCV's line segment detector (`modules/imgproc/src/lsd.cpp`),
negpy_core/src/inpaint.rs its Navier-Stokes inpaint, and
negpy_core/src/seam.rs its dynamic-programming seam finder. OpenCV, Apache
License 2.0. https://github.com/opencv/opencv

negpy_core/src/sift.rs and negpy_core/src/register.rs port OpenCV 4.13's SIFT
detector and descriptor (sift.dispatch.cpp, sift.simd.hpp), its RANSAC
similarity estimate and Levenberg-Marquardt refinement (ptsetreg.cpp,
levmarq.cpp). OpenCV, Apache License 2.0. SIFT is by David G. Lowe; its patent
expired in March 2020.

ML AWB (auto white balance) downloads, only after the user accepts its license, an ONNX conversion of
CACM (https://github.com/NothingIknow/CACM), Copyright (c) 2027 CACM Authors, MIT License.
CACM contains weights derived from Meta's DINOv3, under the DINOv3 License
(media/licenses/DINOV3.md). NegPy ships neither model. negpy/services/assets/white_model.py
follows CACM's pass schedule. Model inference runs on ONNX Runtime (onnxruntime, and
onnxruntime-ep-webgpu on Apple Silicon macOS), Copyright (c) Microsoft Corporation, MIT License
(https://github.com/microsoft/onnxruntime). onnxruntime-ep-webgpu includes Google Dawn, Copyright
2017-2026 The Dawn & Tint Authors, BSD-3-Clause License (https://dawn.googlesource.com/dawn).

The capture time zone lookup uses [tzfpy](https://github.com/ringsaturn/tzfpy), Copyright (c)
ringsaturn, MIT License. Its time zone boundaries come from timezone-boundary-builder via
tzf-dist, © OpenStreetMap contributors, licensed under the Open Database License (ODbL) 1.0.
NegPy ships that data unmodified inside the tzfpy package:

  https://github.com/evansiroky/timezone-boundary-builder
  https://www.openstreetmap.org/copyright

The tzdata package (Apache License 2.0) provides the IANA time zone database, which is in
the public domain, for platforms without a system copy.

Auto Orient runs in the photo-upright package (Apache License 2.0,
https://github.com/woodychow/photo-upright). NegPy downloads its models on first use.
The full model, from
https://github.com/woodychow/photo-upright/releases/tag/model-full-v0.1.0-alpha,
fine-tunes DINOv2-small (Copyright (c) Meta Platforms, Inc., Apache License 2.0,
https://github.com/facebookresearch/dinov2). The lite model, from
https://github.com/woodychow/photo-upright/releases/tag/model-v0.1.0-alpha,
fine-tunes timm's EfficientViT-B1 architecture and ImageNet-1K weights
(Copyright (c) MIT Han Lab / Ross Wightman / Hugging Face, Apache License 2.0,
https://github.com/mit-han-lab/efficientvit and
https://github.com/huggingface/pytorch-image-models). DINOv2 and
deep-image-orientation-detection (Copyright (c) Duarte Barbosa, MIT License,
https://github.com/DuarteBarbosa/deep-image-orientation-detection) were its
teachers in training, and the latter also helped pick the photos for the full
model. The models were trained on photos
from Open Images (CC BY 2.0,
https://storage.googleapis.com/openimages/web/index.html), some of them picked
with TextOCR (https://textvqa.org/textocr/), Wikimedia Commons (CC BY, CC0 or
public domain, https://commons.wikimedia.org), CORD v2 receipts (CC BY 4.0,
https://huggingface.co/datasets/naver-clova-ix/cord-v2) and Poly Haven textures
(CC0, https://polyhaven.com/textures). The release that holds a model lists
the author and licence of each photo. No training images or teacher weights are
distributed with NegPy.

The icons are Phosphor Icons, Copyright (c) 2023 Phosphor Icons, MIT License. Most come with
qtawesome. media/icons/negpy-icons.ttf holds the rest, drawn from Phosphor 2.1.1 and from NegPy's own
files (scripts/icons, scripts/build_icon_font.py). Its film roll, solid film strip
and click pointer are "film", "filmstrip" and "cursor-default-click" from Material Design Icons,
Copyright (c) Pictogrammers, Apache License 2.0, resized. Its solid pen nib is "pen-nib" from Font
Awesome Free 5, Copyright (c) Fonticons, Inc., CC BY 4.0, resized.
https://github.com/phosphor-icons/core
https://github.com/Templarian/MaterialDesign
https://github.com/FortAwesome/Font-Awesome
