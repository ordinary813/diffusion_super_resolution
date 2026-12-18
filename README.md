# Image Super-Resolution with Conditional Diffusion Models

A conditional DDPM for 2x image super-resolution, implemented from scratch in PyTorch and trained on DIV2K. The model learns to generate a high-resolution image from noise, guided by the low-resolution input.

The full write-up (theory, architecture, experiments and results) is in the [project report](report/Image%20Super-Resolution%20using%20Conditional%20Diffusion%20Models%20-%20Report.pdf).

## Results

Each comparison shows the low-resolution input (bicubic-upscaled 2x), the model's output and the high-resolution ground truth, on DIV2K validation images. The bottom row zooms into the red box.

![Low-res input, model output and ground truth: car](images/sr_comparison_car.png)

![Low-res input, model output and ground truth: food](images/sr_comparison_food.png)

![Low-res input, model output and ground truth: penguin](images/sr_comparison_penguin.png)

![Low-res input, model output and ground truth: palm leaf](images/sr_comparison_palm.png)

## What's implemented

- **Conditional DDPM** with 1000 timesteps and epsilon (noise) prediction, trained with an MSE objective.
- **U-Net** built from scratch: residual blocks with GroupNorm and SiLU, sinusoidal time embeddings, three down/up levels with skip connections.
- **Self-attention bottleneck** (multi-head, 4 heads), optional so it can be ablated.
- **Conditioning by concatenation**: the low-resolution image, bicubic-upscaled back to full size, is stacked with the noisy image as a 6-channel input.
- **Classifier-free guidance**: on each training step, the condition for the whole batch is replaced with zeros with probability 0.1, and sampling uses a guidance scale of 4.
- **Noise schedules**: linear or cosine for training; `sample.py` samples with the cosine schedule.
- **Optional VGG16 perceptual loss** on the predicted clean image for noisy timesteps (t > 500), weighted at 0.01.
- **Evaluation** with PSNR and SSIM, tracked across training checkpoints.

## Experiments

Each run trains for 3000 epochs on random 256x256 crops (batch size 8, AdamW, learning rate 1e-4). The low-resolution input is a 2x Lanczos downscale of the crop.

The training runs vary:

- attention vs. no attention
- linear vs. cosine noise schedule
- U-Net width (48, 64 and 128 base channels)
- with and without the VGG perceptual loss

For the 128-channel attention model with a linear schedule, PSNR rose from about 15 dB to about 25 dB and SSIM from about 0.62 to about 0.85 over training. These numbers are measured on a single DIV2K validation image; the report has the plots and more examples.

Output quality across training, from the first checkpoint to the last:

![Training timeline, attention U-Net with linear schedule](images/comparison_attention_128ch_linear.png)

![Training timeline, no attention with cosine schedule](images/comparison_no_attention_128ch_cosine.png)

## Project structure

```
.
├── images/             result figures used in this README
├── report/             project report (PDF)
├── requirements.txt
└── src/
    ├── prepare_data.py   downloads DIV2K (and CelebA-HQ) via kagglehub
    ├── data.py           dataset: random HR crops and matching LR inputs
    ├── model.py          U-Net with time embeddings and optional self-attention
    ├── diffusion.py      noise schedules, forward process, sampling step with CFG
    ├── train.py          training loop, VGG perceptual loss, checkpointing
    ├── sample.py         runs each experiment's checkpoints on a random validation image
    └── compare.py        PSNR and SSIM plots across checkpoints
```

## Running it

Training requires an NVIDIA GPU with CUDA (the device is hard-coded in `train.py`). Sampling falls back to CPU, but it is slow: 1000 steps with two forward passes each. `requirements.txt` pins PyTorch together with NVIDIA CUDA 12 packages that are only available on Linux, so on other platforms install PyTorch for your setup first.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cd src
```

All commands below run from `src/`. Data, checkpoints and results are written under `src/data/` and `src/experiments/`.

1. **Download the data.** `python3 prepare_data.py` downloads DIV2K and CelebA-HQ into `data/`.
2. **Train.** Set the configuration in the `train(...)` call at the bottom of `train.py`, then run `python3 train.py`:
   - `experiment_name`: output folder under `experiments/`
   - `channels`: base channel count of the U-Net
   - `use_attention`: add self-attention at the bottleneck
   - `schedule`: `"linear"` or `"cosine"`
   - `use_VGG`: add the VGG perceptual loss

   Training resumes from `experiments/<name>/latest.pth` if it exists. A snapshot is saved every 500 epochs.
3. **Sample.** `python3 sample.py` goes through every experiment, picks a random DIV2K validation image for it and runs each of its checkpoints on that image, so different experiments are usually shown on different images. It reads each checkpoint's channel count and whether it uses attention from the weights, and samples with the cosine noise schedule and a guidance scale of 4. Results go to `experiments/<name>/images/`.
4. **Evaluate.** `python3 compare.py` computes PSNR and SSIM for the output of each 500-epoch snapshot and saves a plot per experiment.
