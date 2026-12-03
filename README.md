# GPU-Accelerated 360° ERP Reconstruction from 24 Images

A GPU-accelerated panoramic image reconstruction framework that generates a 360° Equirectangular Projection (ERP) image from 24 unordered perspective images.

The framework estimates camera orientations, capture slots, and horizontal field of view (HFOV) using image features and geometric constraints, followed by photometric refinement and spherical image rendering.

The reconstruction pipeline is implemented using Python, JAX, CudaSift, and custom CUDA kernels, with computational efficiency and memory usage considered for resource-constrained GPU platforms such as NVIDIA Jetson Orin Nano.

## 1. Overview

The objective of this project is to reconstruct a high-quality 360° panorama from 24 perspective images without ground-truth camera poses or capture-order information.

### Input

- 24 unordered RGB images
- Image resolution: 864 × 648
- Unknown camera orientations
- Unknown horizontal field of view (HFOV)
- Unknown exposure and white balance
- Camera rotation perturbations
- Lens vignetting and image noise

### Output

- 360° Equirectangular Projection (ERP)
- Output resolution: 2048 × 1024
- Gravity-aligned panorama
- Photometrically corrected and blended images
- PNG image format

## 2. Capture Configuration

The reconstruction utilizes a nominal spherical capture configuration consisting of 24 camera views.

| Capture region | Pitch | Number of images |
|---|---:|---:|
| Horizon | 0° | 8 |
| Upper hemisphere | +45° | 7 |
| Lower hemisphere | -45° | 7 |
| Zenith | +90° | 1 |
| Nadir | -90° | 1 |
| Total | - | 24 |

The correspondence between input images and nominal capture slots is inferred during reconstruction.

## 3. Reconstruction Pipeline

```mermaid
flowchart TD
    A["24 Unordered RGB Images"] --> B["Image Loading and GPU Upload"]
    B --> C["CudaSift Feature Extraction"]
    C --> D["GPU Descriptor Matching"]
    D --> E["RANSAC and Relative Rotation Estimation"]
    E --> F["Capture Slot Assignment"]
    F --> G["Vignetting Correction"]
    G --> H["Rotation Graph Construction"]
    H --> I["Feature-based Bundle Adjustment"]
    I --> J["Weak View Completion"]
    J --> K["Photometric Refinement"]
    K --> L["Exposure Compensation"]
    L --> M["Global Orientation Alignment"]
    M --> N["CUDA-based ERP Rendering"]
    N --> O["2048 × 1024 ERP Image"]
```

### Main Components

| Stage | Method | Purpose |
|---|---|---|
| Feature extraction | CudaSift | Detect local keypoints and descriptors |
| Feature matching | GPU-based descriptor matching | Establish image correspondences |
| Geometric verification | RANSAC | Reject outliers and estimate relative rotations |
| Slot assignment | Capture configuration constraints | Infer the nominal position of each image |
| Lens correction | Vignetting compensation | Reduce lens-induced intensity variations |
| Pose initialization | Rotation graph | Estimate globally consistent camera orientations |
| Pose optimization | Gauss-Newton bundle adjustment | Refine camera rotations and HFOV |
| Weak view completion | Image overlap alignment | Recover weakly connected camera views |
| Photometric refinement | Multi-scale optimization | Improve alignment between overlapping images |
| Exposure compensation | Color gain estimation | Reduce photometric differences |
| Orientation alignment | Anchor-based rotation | Establish a consistent panorama orientation |
| ERP rendering | Custom CUDA kernels | Project and blend images into an ERP |

## 4. Key Features

### Geometry-based Reconstruction

- Image-only reconstruction
- Automatic capture slot assignment
- Relative and global camera rotation estimation
- Horizontal field-of-view estimation
- Feature-based bundle adjustment
- Multi-scale photometric refinement
- Weakly connected view recovery
- Exposure and vignetting compensation

### GPU Acceleration

- CUDA-accelerated SIFT feature extraction
- JAX-based batched numerical operations
- GPU-accelerated descriptor matching
- JIT compilation using JAX and XLA
- Custom CUDA rendering kernels
- JAX Foreign Function Interface (FFI)
- GPU memory-aware batch processing
- Persistent compilation cache

### Edge GPU Optimization

The implementation considers the computational and memory constraints of embedded GPU platforms.

- Controlled GPU memory allocation
- Fixed-capacity batch processing
- Reduced intermediate memory usage
- Parallel numerical computation
- Stage-wise execution time profiling
- CPU and GPU memory monitoring

## 5. Repository Structure

```text
recon_ERP_from_24_images/
├── main.py          # Main entry point and performance profiling
├── make_erp.py      # ERP reconstruction and optimization
├── erp_render.cu    # Custom CUDA rendering kernels
├── common.py        # Shared spherical geometry functions
├── make_set.py      # Synthetic evaluation dataset generation
├── run_eval.py      # Batch reconstruction and evaluation
├── score.py         # Reconstruction quality assessment
└── README.md
```

## 6. Requirements

### Hardware and Runtime

- NVIDIA CUDA-capable GPU
- Linux
- CUDA Toolkit with nvcc
- CUDA-compatible JAX and jaxlib
- C++17-compatible compiler

### Python Dependencies

- NumPy
- SciPy
- OpenCV
- JAX
- jaxlib
- Matplotlib
- CudaSift Python bindings

Additional dependencies for evaluation:

- PyTorch
- LPIPS
- scikit-image

## 7. Installation

Clone the repository.

```bash
git clone https://github.com/owenosaurus/recon_ERP_from_24_images.git
cd recon_ERP_from_24_images
```

Install the general Python dependencies.

```bash
pip install numpy scipy opencv-python matplotlib
pip install scikit-image torch lpips
```

Install CUDA-compatible JAX and jaxlib according to the target GPU environment.

- JAX installation: https://docs.jax.dev/en/latest/installation.html

The CudaSift Python binding must expose the following module:

```python
from sift_native._sift_cuda import CudaSift
```

A compatible CudaSift binding must be installed separately.

Verify GPU availability.

```bash
python -c "import jax; print(jax.devices())"
nvcc --version
```

The custom CUDA rendering library is compiled automatically when required.

## 8. Usage

### Single Panorama Reconstruction

Prepare a directory containing 24 input images.

```text
panos/
├── image_01.jpg
├── image_02.jpg
├── ...
└── image_24.jpg
```

Run the reconstruction.

```bash
python main.py --images panos --out results/erp.png
```

The reconstruction generates an ERP image and performance profiling figures.

```text
results/
├── erp.png
├── erp_memory.png
└── erp_timing.png
```

### Default Execution

```bash
python main.py
```

The default input and output directories are `panos/` and `results/`, respectively.

## 9. Dataset Generation

Synthetic perspective images can be generated from a ground-truth ERP panorama.

```bash
python make_set.py \
    --erp panorama.jpg \
    --out sets/t01 \
    --seed 1
```

The dataset generator simulates:

- Random horizontal field of view between 72° and 77°
- Camera orientation perturbations
- Random capture order and filenames
- Lens vignetting
- Exposure variations
- White balance variations
- Image noise
- JPEG compression

The generated dataset has the following structure.

```text
sets/
└── t01/
    ├── public/
    │   └── images/
    │       └── 24 input images
    └── hidden/
        ├── gt.png
        ├── mask.png
        └── true_poses.json
```

Only the images in `public/images/` are used for reconstruction.

The hidden data are reserved for evaluation.

## 10. Evaluation

### Single Panorama Evaluation

```bash
python score.py \
    --set sets/t01 \
    --pred results/erp.png \
    --json results/score.json
```

### Batch Evaluation

```bash
python run_eval.py \
    --sets sets \
    --out runs/reconstruction \
    --cmd "python main.py --images {images} --out {out}" \
    --limit 300 \
    --score
```

The batch evaluation measures end-to-end execution time, including process initialization.

> Warning: `run_eval.py` terminates newly created processes belonging to the current user after each evaluation case. Run it under a dedicated user account to avoid terminating unrelated processes.

### Evaluation Metrics

| Metric | Description | Objective |
|---|---|---|
| PSNR | Pixel-level reconstruction fidelity | Higher |
| LPIPS | Perceptual reconstruction difference | Lower |
| SSIM | Structural similarity | Higher |
| Tilt error | Gravity alignment error | Lower |
| Seam ratio | Horizontal boundary discontinuity | Lower |
| Execution time | End-to-end reconstruction latency | Lower |
| Memory usage | Runtime memory consumption | Lower |

PSNR and LPIPS are evaluated on cube-face projections after geometric alignment and photometric compensation.

### Quality Score

The final reconstruction quality score ranges from 0 to 100.

$$
S = S_{\mathrm{PSNR}} + S_{\mathrm{LPIPS}}
$$

$$
S_{\mathrm{PSNR}} = \mathrm{clip}\left(50\frac{\mathrm{PSNR}-15}{20},0,50\right)
$$

$$
S_{\mathrm{LPIPS}} = \mathrm{clip}\left(50\left(1-\frac{\mathrm{LPIPS}}{0.5}\right),0,50\right)
$$

The final score is set to zero if the output resolution is incorrect or the tilt error is greater than or equal to 5°.

SSIM and seam continuity are reported as additional quality indicators.

## 11. Performance Profiling

The framework provides stage-wise execution time and memory usage analysis.

### Execution Time

- Runtime initialization
- Image loading
- Feature extraction
- Descriptor matching
- Geometric verification
- Capture slot assignment
- Pose optimization
- Photometric refinement
- ERP rendering
- PNG encoding

### Memory Usage

- System memory usage
- Process resident memory usage
- GPU memory usage when NVML is available

Profiling results are automatically saved as PNG figures.

## 12. Implementation

The framework combines classical computer vision, geometric optimization, and GPU-accelerated numerical computation.

| Component | Implementation |
|---|---|
| Image processing | OpenCV |
| Feature extraction | CudaSift |
| Numerical computation | NumPy and SciPy |
| GPU computation | JAX / XLA |
| Pose optimization | Analytical Gauss-Newton and JAX |
| Spherical rendering | CUDA / JAX FFI |
| Performance visualization | Matplotlib |
| Perceptual evaluation | PyTorch / LPIPS |

## 13. Design Objectives

- High-quality 360° panorama reconstruction
- Robustness to unordered input images
- Robustness to camera orientation perturbations
- Accurate geometric and photometric alignment
- Reduced reconstruction latency
- Efficient GPU memory utilization
- Deployment on resource-constrained GPU platforms

## 14. Experimental results
<img width="491" height="175" alt="image" src="https://github.com/user-attachments/assets/83e2bcd2-d14f-47e3-9314-998526d5761c" />
<img width="336" height="244" alt="image" src="https://github.com/user-attachments/assets/8d0495ff-6018-4311-a13e-560cbd33d12e" />
<img width="370" height="172" alt="image" src="https://github.com/user-attachments/assets/e7872489-6e70-4a2d-8b3a-c2d69cca78f7" />
