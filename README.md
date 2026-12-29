# FSN-Recognition

Official implementation of *Fine-grained recognition of Fu’s subcutaneous needling operations using local spatial relations and cross-clip context*.

![Figure 2. FSN-VideoMAEv2 classifies each clip. ASFormer-C refines predictions using the ordered class scores. The lower panels show the LRM, encoder and decoder.](assets/framework.png)

**FSN-VideoMAEv2** uses a [Local Relation Module](assets/lrm.png) to classify each 16-frame clip into one of seven operations.

**ASFormer-C** stacks the seven scores from each clip in chronological order to form an *N* × 7 matrix for a recording with *N* clips. In panel (b), orange marks the target clip and green marks the [neighboring clips](assets/context.png) used to refine its prediction.

## 📁 Project structure

```text
FSN-Recognition/
├── assets/                    # Figures
├── data/
│   ├── annotations.csv        # Clip labels and recording order
│   ├── web_sources.csv        # Online video sources
│   ├── preprocess.py          # Sample 16 frames per clip
│   └── extract.py             # Extract seven class scores per clip
├── model/
│   ├── local.py               # Local Relation Module (LRM)
│   ├── adapters.py            # Insert LRM after blocks 9 and 11
│   ├── temporal.py            # ASFormer-C
│   ├── train_visual.py        # Train the visual encoder
│   └── train_temporal.py      # Train ASFormer-C on clip scores
├── eval/
│   ├── predict.py             # Predict operations in one recording
│   ├── evaluate.py            # Evaluate either recognition stage
│   └── order.py               # Compare accuracy by reference action order
├── weights_and_features/
│   ├── fit.npz                # FSN-VideoMAEv2 development scores
│   ├── hospital.npz           # FSN-VideoMAEv2 hospital test scores
│   ├── plain_*.npz            # Standard VideoMAEv2 scores for both sets
│   ├── visual_hospital.npz    # Single-clip test scores for both encoders
│   └── *.safetensors          # Model weights downloaded separately
└── requirements.txt           # Python dependencies
```

## 🚀 Quick start

Use a CUDA build of PyTorch for training.

```bash
git clone https://github.com/siyicheng0212-arch/FSN-Recognition.git
cd FSN-Recognition
python -m pip install numpy==1.26.4 'torch>=2.2,<2.9' 'safetensors>=0.4.3,<1'
```

### 1. Training

Train ASFormer-C on the 7,197 development clips using the supplied FSN-VideoMAEv2 scores.

```bash
python -m model.train_temporal --bank weights_and_features/fit.npz \
  --context 9 --output runs/lrm9
```

Both stages keep the earliest checkpoint with the lowest full-epoch training loss and stop after five epochs without improvement (maximum 100 epochs).

Choose `1`, `3`, `5`, `9` or `full`. Context-9 includes the target and up to four clips on each side. Use a fresh output directory for each run.

<details>
<summary>Train both stages from annotated videos</summary>

Use Linux, Python 3.12 and CUDA 12.8. Set up the VideoMAEv2 backbone and Kinetics-710 weights.

```bash
python -m pip install -r requirements.txt
git clone https://github.com/OpenGVLab/VideoMAEv2.git external/VideoMAEv2
git -C external/VideoMAEv2 checkout 29eab1e8a588d1b3ec0cdec7b03a86cca491b74b
mkdir -p external/weights
curl -fL https://huggingface.co/OpenGVLab/VideoMAE2/resolve/main/distill/vit_b_k710_dl_from_giant.pth \
  -o external/weights/vit_b_k710_dl_from_giant.pth
```

Put recordings in `videos/` and list their clips in `fit.json`. Use one `source_group` per recording. The training set must cover all seven classes.

```json
{
  "role": "fit",
  "samples": [
    {"sample_id":"v1_c1","source_group":"v1","video_path":"v1.mp4","start_sec":0,"end_sec":3,"label_id":0}
  ]
}
```

```bash
python -m data.preprocess --source-manifest fit.json --data-root videos --output cache/fit
python -m model.train_visual --fit-manifest cache/fit/manifest.json --output runs/visual
python -m data.extract --manifest cache/fit/manifest.json --device cuda \
  --config runs/visual/config.json --weights runs/visual/best.safetensors --output scores/fit.npz
python -m model.train_temporal --bank scores/fit.npz --context 9 --output runs/temporal
```

For standard VideoMAEv2, add `--config model/videomaev2.json` to the visual training command.

</details>

### 2. Inference

Save the checkpoints in `weights_and_features/`. Both examples use `asformer_9.safetensors` from the model weights table below.

```bash
python -m eval.predict --example
python -m eval.evaluate --bank weights_and_features/hospital.npz \
  --context 9 --output runs/hospital_lrm9
```

<details>
<summary>Evaluate your own checkpoint, single clips or action order</summary>

Evaluate the checkpoint trained in step 1.

```bash
python -m eval.evaluate --bank weights_and_features/hospital.npz \
  --config runs/lrm9/config.json --weights runs/lrm9/best.safetensors --output runs/lrm9_test
```

Evaluate the single-clip classifiers using the archived visual scores (Table 2 and Table S2D).

```bash
python -m eval.evaluate --saved-visual plain --output runs/visual_plain
python -m eval.evaluate --saved-visual lrm --output runs/visual_lrm
```

To reproduce the FSN-8K rows of Table 7, download all ten ASFormer-C checkpoints. The script groups clips by reference action order after inference.

```bash
python -m eval.order
```

</details>

## 📚 FSN-8K

[FSN-8K annotations](data/annotations.csv) link 8,085 clips to 1,575 recordings. Each row in a score file contains seven logits. Use `role` and `row_index` to find the corresponding annotation.

The code uses `plain` for standard VideoMAEv2 (without LRM) and `lrm` for FSN-VideoMAEv2. ASFormer-C uses the FP32 logits below.

| Split | Videos | Clips | FSN-VideoMAEv2 (LRM) | VideoMAEv2 (standard) |
| --- | ---: | ---: | --- | --- |
| Development | 1,427 | 7,197 | [fit.npz](weights_and_features/fit.npz) | [plain_fit.npz](weights_and_features/plain_fit.npz) |
| Hospital test | 148 | 888 | [hospital.npz](weights_and_features/hospital.npz) | [plain_hospital.npz](weights_and_features/plain_hospital.npz) |

[visual_hospital.npz](weights_and_features/visual_hospital.npz) stores both models’ scores from the original BF16 single-clip evaluation.

[Online video sources](data/web_sources.csv) include links where available. Clinical clips use coded identifiers. Access to clinical recordings may be requested from the corresponding author, subject to consent and institutional approval.

## 💾 Model weights

Pair each ASFormer-C checkpoint with scores from the same encoder.

| Encoder | Single clip | Target-only | Context-3 | Context-5 | Context-9 | Full |
| --- | --- | --- | --- | --- | --- | --- |
| FSN-VideoMAEv2 | [Visual](https://github.com/siyicheng0212-arch/FSN-Recognition/releases/download/v1.0.0/fsn_videomaev2.safetensors) | [1](https://github.com/siyicheng0212-arch/FSN-Recognition/releases/download/v1.0.0/asformer_1.safetensors) | [3](https://github.com/siyicheng0212-arch/FSN-Recognition/releases/download/v1.0.0/asformer_3.safetensors) | [5](https://github.com/siyicheng0212-arch/FSN-Recognition/releases/download/v1.0.0/asformer_5.safetensors) | [9](https://github.com/siyicheng0212-arch/FSN-Recognition/releases/download/v1.0.0/asformer_9.safetensors) | [Full](https://github.com/siyicheng0212-arch/FSN-Recognition/releases/download/v1.0.0/asformer_full.safetensors) |
| VideoMAEv2 | [Visual](https://github.com/siyicheng0212-arch/FSN-Recognition/releases/download/v1.0.0/videomaev2.safetensors) | [1](https://github.com/siyicheng0212-arch/FSN-Recognition/releases/download/v1.0.0/plain_asformer_1.safetensors) | [3](https://github.com/siyicheng0212-arch/FSN-Recognition/releases/download/v1.0.0/plain_asformer_3.safetensors) | [5](https://github.com/siyicheng0212-arch/FSN-Recognition/releases/download/v1.0.0/plain_asformer_5.safetensors) | [9](https://github.com/siyicheng0212-arch/FSN-Recognition/releases/download/v1.0.0/plain_asformer_9.safetensors) | [Full](https://github.com/siyicheng0212-arch/FSN-Recognition/releases/download/v1.0.0/plain_asformer_full.safetensors) |

## Acknowledgments

This work builds on [VideoMAEv2](https://github.com/OpenGVLab/VideoMAEv2) and [ASFormer](https://github.com/ChinaYi/ASFormer). See [LICENSE](LICENSE) and [NOTICE](NOTICE) for terms covering code, weights and data.
