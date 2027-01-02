# Qwen3-VL-4B QLoRA for Road-Damage Grounding

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Transformers%20%C2%B7%20PEFT-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![QLoRA](https://img.shields.io/badge/QLoRA-NF4%204--bit-8A2BE2?style=flat-square)
![Colab](https://img.shields.io/badge/Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)
![F1](https://img.shields.io/badge/test%20F1-0.09%20%E2%86%92%200.43-B4582F?style=flat-square)
[![Portfolio](https://img.shields.io/badge/Portfolio-5cuong.github.io-2A1F19?style=flat-square)](https://5cuong.github.io)

Fine-tuning a vision-language model to find potholes, cracks and manholes in dash-cam images and return them as JSON bounding boxes. Zero-shot Qwen3-VL-4B reaches only **F1 0.09** on this task; after QLoRA fine-tuning it reaches **F1 0.43** on the same 311 test images.

![Ground truth vs prediction](report/figures/prediction_example_01_vlcsnap-00204.png)

> Personal practice project, 10/2026. I wrote the training, inference and analysis code in [`road_damage_vlm.py`](road_damage_vlm.py), ran every experiment, and wrote the report ([`docs/report_vi.md`](docs/report_vi.md), in Vietnamese). Parts I did not write are listed under [Credits](#credits).

## Task and data

- **Input:** a road image and a prompt. **Output:** JSON objects `{label, box}` with boxes as integers on a 0–1000 scale.
- **Data:** [Road Damage Dataset: potholes, cracks and manholes](https://www.kaggle.com/datasets/lorenzoarcioni/road-damage-dataset-potholes-cracks-and-manholes), 2,009 images.
- **Split by recording session, not by image:** 18 sessions → 1,422 train / 276 validation / 311 test images. Frames from the same drive look almost identical, so a random split would leak test scenes into training and inflate F1.
- **Metric:** micro F1 at IoU matching, with 95% confidence intervals, false positives per image and per-class F1.

## How I approached it

### 1. Measure the baseline first

Zero-shot Qwen3-VL-4B (E0) produced valid JSON only 83% of the time and found few objects: 40 true positives against 543 missed boxes. Cracks were the hardest (F1 0.03). This told me the model needed to learn both the **output format** and **where to look**.

### 2. Change one part of the model at a time

Qwen3-VL has three blocks: a vision encoder (ViT, 306M parameters), a projector that maps image features into the language model (109M), and the language model (4.0B). I unfroze them step by step to see which part matters:

| Run | What is trained | Trainable params | F1 (95% CI) | Valid JSON |
|---|---|---:|---|---:|
| E0 | nothing (zero-shot) | 0 | 0.089 (0.063–0.116) | 83% |
| E1 | LoRA on the language model | 33.0M | 0.263 (0.229–0.303) | 99% |
| E2 | E1 + full projector in FP32 | 142.1M | 0.348 (0.308–0.389) | 100% |
| **E3** | **E2 + LoRA on the ViT** | **148.4M** | **0.425 (0.383–0.468)** | **100%** |

![Micro F1 with 95% confidence interval for E0 to E4](report/figures/vlm_f1_by_experiment.png)

Every step helped. E1 already fixed the output format; opening the projector and then the ViT improved localization, especially for manholes (F1 0.53 → 0.70).

### 3. Ablation: does a bigger LoRA rank help?

Keeping E3 fixed and changing only the LoRA rank:

| Rank | Trainable params | F1 (95% CI) |
|---|---:|---|
| 4 | 118.9M | 0.408 (0.369–0.450) |
| 16 (E3) | 148.4M | 0.425 (0.383–0.468) |
| 64 | 266.4M | 0.428 (0.388–0.469) |

Rank 64 adds 0.002 F1 for 1.8× the trainable parameters, and all three confidence intervals overlap. Conclusion: rank 16 is enough here.

### What the predictions look like

Green boxes are ground truth, red boxes are E3's predictions on held-out test sessions. Manholes are found reliably; long thin cracks are often split or boxed too short, which matches the per-class F1.

![Six test images with ground-truth and predicted boxes](report/figures/best_validation_setup_test_examples.png)

### Things that broke and how I fixed them

- **A 4-bit vision encoder cannot be fully trained.** The projector and ViT must not be quantized if they are trained, so I loaded the vision modules un-quantized and kept trainable projector weights in FP32.
- **FP16 gradients crashed the gradient scaler.** All trainable adapter and projector weights are cast to FP32; autocast still runs the forward pass in half precision.
- **Loss on the whole sequence** would make the model learn to copy the prompt and image tokens. The loss is computed only on the assistant's answer.
- **Coordinate scale:** scoring E3's predictions as if they were pixels instead of 0–1000 values drops F1 from 0.425 to 0.000. I kept this check as a guard against silent scale bugs.

## Limitations

- 311 test images give wide confidence intervals; E2 and E3 overlap, so the ranking is a strong signal but not proof.
- Potholes stay the weakest class (F1 0.28), with many missed boxes. More independent sessions would help more than tuning.
- The raw zero-shot outputs were not kept, so E0 can be re-scored but its text errors cannot be re-inspected.

## Stack

Hugging Face Transformers, PEFT (LoRA), bitsandbytes (NF4 4-bit), PyTorch, TRL. Trained on an NVIDIA A100 40 GB; the code also runs on a Colab T4 with a smaller batch.

## Run

```bash
pip install -r requirements-colab.txt
python scripts/prepare_data.py --kaggle  # downloads the Kaggle dataset and makes the fixed split
jupyter notebook road_damage_vlm.ipynb  # runs E0–E4 through road_damage_vlm.py
python scripts/score.py --help
python scripts/plot_f1.py              # redraws report/figures/vlm_f1_by_experiment.png
pytest -q
```

## Credits

The dataset split, scorer, checker, experiment configs, tests and report outline are adapted from existing reference material; their logic is unchanged so results stay comparable. The training, inference and analysis code, the experiments and the findings are mine. Images and labels come from the Kaggle dataset linked under [Task and data](#task-and-data).
