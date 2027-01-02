import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def _cfg(n):
    return yaml.safe_load((ROOT / "configs" / f"e{n}.yaml").read_text(encoding="utf-8"))


def test_all_configs_parse_and_have_name():
    for n in range(6):
        d = _cfg(n)
        assert d["name"] == f"E{n}" and d["description"]


def test_trained_configs_differ_only_in_the_variable():
    cfgs = {n: _cfg(n) for n in (1, 2, 3)}
    for k in ("lr", "batch_size", "grad_accum", "max_steps", "seed"):
        assert len({c[k] for c in cfgs.values()}) == 1, k
    assert [cfgs[n]["train_projector"] for n in (1, 2, 3)] == [False, True, True]
    assert [cfgs[n]["lora"]["targets"] for n in (1, 2, 3)] == ["llm", "llm", "llm+vit"]


def test_notebook_sections_and_no_secrets():
    nb = json.loads((ROOT / "road_damage_vlm.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    heads = [c["source"][0] for c in nb["cells"] if c["cell_type"] == "markdown" and c["source"]]
    for i in range(9):
        assert any(h.startswith(f"## {i}.") for h in heads), i
    text = json.dumps(nb)
    assert not re.search(r"KAGGLE_KEY'?\]?\s*=\s*['\"][0-9a-f]{20,}", text)


def test_readme_has_no_placeholders():
    assert not re.search(r"\bTBD\b|<điền|<your-username>", README)


def test_readme_split_table_matches_real_split_sizes():
    # số liệu đã đo bằng prepare_data.py trên dữ liệu thật (dataset_version d10-21e4070301)
    for n in ("1,422", "276", "311", "2,009"):
        assert n in README, n


def test_readme_results_match_evidence_files():
    # mỗi dòng F1 trong bảng README phải khớp file chấm điểm trong report/evidence
    for n in range(4):
        ev = json.loads((ROOT / "report" / "evidence" / f"e{n}.json").read_text(encoding="utf-8"))
        lo, hi = ev["f1_ci95"]
        row = f"{ev['micro']['f1']:.3f} ({lo:.3f}–{hi:.3f})"
        assert row in README, (n, row)
