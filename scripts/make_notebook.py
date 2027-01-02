"""Sinh road_damage_vlm.ipynb (chưa có output). Chạy: python scripts/make_notebook.py"""
import json
from pathlib import Path


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


CELLS = [
    md('''# Finetune Qwen3-VL-4B (QLoRA) để định vị hư hại mặt đường
Notebook chạy lần lượt E0–E4. Logic chia dữ liệu và chấm điểm trong `scripts/` được giữ nguyên; chỉ dùng số liệu sinh từ lần chạy thật.

**Colab setup:** clone or upload the complete repository into the runtime and run this notebook from the repository root; the notebook imports `road_damage_vlm.py` and calls the `scripts/` tools.
'''),
    md('''## 0. Môi trường (Colab T4)
'''),
    code('''# Runtime → Change runtime type → T4 GPU (16 GB)
from pathlib import Path
required = [Path("scripts/prepare_data.py"), Path("scripts/score.py"), Path("road_damage_vlm.py")]
missing = [str(path) for path in required if not path.is_file()]
if missing:
    raise RuntimeError("Colab cần toàn bộ repository tại thư mục hiện tại; thiếu: " + ", ".join(missing))
!nvidia-smi -L
!pip -q install -r requirements-colab.txt

# Drive is used only for adapter/projector backups.
from google.colab import drive
drive.mount('/content/drive')
'''),
    code('''# Kaggle: dùng Colab Secrets (KAGGLE_USERNAME, KAGGLE_KEY). KHÔNG viết khoá vào notebook.
import os
from google.colab import userdata
kaggle_username = userdata.get('KAGGLE_USERNAME')
kaggle_key = userdata.get('KAGGLE_KEY')
if not kaggle_username or not kaggle_key:
    raise RuntimeError('Hãy thêm KAGGLE_USERNAME và KAGGLE_KEY trong Colab Secrets.')
os.environ['KAGGLE_USERNAME'] = kaggle_username
os.environ['KAGGLE_KEY'] = kaggle_key
'''),
    md('''## 1. Dữ liệu: tải và chia split
'''),
    code('''!python scripts/prepare_data.py --kaggle
'''),
    code('''from road_damage_vlm import verify_dataset, visualize_ground_truth

checked = verify_dataset()  # version, exact split/class counts, and session isolation
visualize_ground_truth(checked['splits']['train'], count=6)
'''),
    md('''## 2. Nhãn: YOLO → JSON thang 0–1000
'''),
    code('''from road_damage_vlm import yolo_to_box, objects_to_answer
from scripts.common import read_jsonl

example = read_jsonl('data/splits/train.jsonl')[0]
print('Grounding target:', objects_to_answer(example['objects']))
print('One converted box:', yolo_to_box(example['objects'][0]['label'], example['objects'][0]['yolo']) if example['objects'] else '[]')
'''),
    md('''## 3. E0: zero-shot
'''),
    code('''from road_damage_vlm import run_zero_shot

# Generates work/e0.jsonl from all 311 official test images.
run_zero_shot()
'''),
    code('''!python scripts/score.py --pred work/e0.jsonl --split test --name E0 --out report/evidence/e0.json
'''),
    md('''## 4. Dựng dữ liệu huấn luyện: chat template và mask loss
'''),
    code('''from road_damage_vlm import inspect_masking_and_collation

# Verifies assistant-only labels, JSON + <|im_end|>, image tensor concatenation,
# and reports the visual token count produced by this installed processor.
processor = inspect_masking_and_collation()
'''),
    md('''## 5. Setup LoRA / đóng băng cho E1, E2, E3
'''),
    code('''from road_damage_vlm import apply_setup

# The concrete setup is applied by the training loop, then the injected module
# count is checked against 252 LLM targets (E1/E2) or 348 total (E3).
SETUP_DESCRIPTIONS = {
    'E1': 'LLM LoRA; ViT and Projector frozen',
    'E2': 'E1 + full float32 visual.merger and deepstack mergers',
    'E3': 'E2 + ViT LoRA on qkv / linear_fc1 / linear_fc2',
}
for name, description in SETUP_DESCRIPTIONS.items():
    print(name, '—', description)
'''),
    md('''## 6. Vòng huấn luyện
'''),
    code('''from road_damage_vlm import train_supervised_sweep

# Trains E1, E2, E3 for 300 optimizer steps each; batch=2, accumulation=4.
# Selects the best setup using validation F1 only and backs up every 100 steps.
sft_runs = train_supervised_sweep()
'''),
    md('''## 7. Suy luận và chấm E1–E3
'''),
    code('''from road_damage_vlm import evaluate_supervised

# Reloads each adapter (including separately saved projector weights), evaluates
# the official 311-image test split, writes e1/e2/e3 evidence, and draws 6 examples.
test_scores = evaluate_supervised()
for name, score in test_scores.items():
    print(name, score['micro']['f1'], score['f1_ci95'], score['parse_valid_rate'])
'''),
    md('''## 8. E4 (ablation rank LoRA) và E5 (tuỳ chọn, GRPO)
'''),
    code('''from road_damage_vlm import check_iou_reward_cases, run_rank_ablation, run_grpo

# E4 changes only LoRA rank from the best validation setup; alpha remains 2*rank.
e4_scores = run_rank_ablation()

# E5 is optional. The five deterministic reward cases can be checked without GPU training.
reward_cases = check_iou_reward_cases()
RUN_E5 = False  # Set True only to attempt the optional 60-step TRL GRPO run on T4.
if RUN_E5:
    e5_score = run_grpo(steps=60)

# Check that the evidence files are complete and consistent:
# python scripts/check_results.py
'''),
]


def main():
    nb = {"cells": CELLS,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 5}
    path = Path(__file__).resolve().parents[1] / "road_damage_vlm.ipynb"
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
