# GAN-Based Defect Synthesis on Real Vehicle Surfaces Using 3D Renderings for Industrial Inspection

Code for the paper of the same title.

A conditional GAN synthesizes bumps, dents and scratches inside given masks on real defect-free surface images. It learns the appearance of each defect type from renderings of 3D defect models, which only the discriminator sees. Every generated image comes with an exact pixel-level mask, and no real defect images are needed for training.

![Examples](samples/demo_grid.png)

*Columns: real defect-free image, procedural mask, synthesized defect. Rows: bump, dent, scratch.*

## Installation

```bash
git clone https://github.com/Yernar01/defect-synthesis-gan.git
cd defect-synthesis-gan
pip install -r requirements.txt
```

Tested with Python 3.14, PyTorch 2.12 and CUDA 13.2 on a single NVIDIA RTX 5070 Ti (16 GB).

## Data and checkpoint

- **Rendered defects (SpecuRend):** 15,000 rendered 256 × 256 patches with pixel-level masks (5,000 each with bumps, dents and scratches): https://doi.org/10.5281/zenodo.25555161
- **Trained generator:** ZENODO_LINK. Put it at `checkpoints/defect_gan_G_step030000.pt`.
- **Generated dataset:** ZENODO_LINK

## Pretrained weights
Download [defect_gan_G_step030000.pt](https://github.com/Yeranr01/defect-synthesis-gan/releases/download/v1.0/defect_gan_G_step030000.pt)
and place it in `checkpoints/`.

The real vehicle surface images used in the paper cannot be shared because of a confidentiality agreement with the manufacturer. To train the GAN or to generate data, use your own defect-free surface images as backgrounds.

To train the GAN, arrange the data as follows:

```
data/
    bump/x/*.png        rendered defect images
    bump/y/*.png        their binary masks (same file names)
    dent/x, dent/y
    scratch/x, scratch/y
    non-defective_img/  your defect-free surface images (backgrounds)
```

## Usage

```bash
# Generate examples from the images in samples/backgrounds (needs only the checkpoint)
python defect_gan.py --mode demo

# Generate examples on your own defect-free images
python defect_gan.py --mode demo --bg path/to/images --n 10

# Train the GAN (30,000 steps, settings of the paper)
python defect_gan.py --mode train --data data

# Generate the synthetic dataset: 5,000 images per class with procedural masks
python defect_gan.py --mode generate --data data

# Show example procedural masks and their size distribution
python defect_gan.py --mode mask_preview
```

The generated dataset has the layout `synthetic_dataset/<class>/x` (images) and `synthetic_dataset/<class>/y` (masks).

`--mode generate` takes the backgrounds from `data/non-defective_img`. With the default procedural masks, every mask is a random blob (bumps, dents) or curve (scratches); the rendered masks are only used when `mask_source` is set to `render` or `mix`. All other settings are in the `Config` class at the top of `defect_gan.py`; the defaults are the values used in the paper.

The segmentation networks (SegFormer-B5 and U-Net) were trained with the settings given in Appendix A of the paper.

## Citation

```bibtex
@article{seiitkamal2026defectgan,
  title   = {GAN-Based Defect Synthesis on Real Vehicle Surfaces Using 3D Renderings for Industrial Inspection},
  author  = {Seiitkamal, Yernar and Oz, Muhammed Ali and Ilyas, Sinan and Oz, Cemil},
  journal = {Informatica},
  year    = {2026},
  note    = {Under review}
}
```

## License

The code is released under the MIT License (see `LICENSE`). The datasets on Zenodo are released under CC BY 4.0.
