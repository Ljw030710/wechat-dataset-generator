import datetime
import json
import random
from pathlib import Path

import pytest
from PIL import Image

import dataset_generation
import export_group_llamafactory_dataset as group_export
import export_llamafactory_dataset as private_export
import organize_all_datasets


def test_reference_dates_span_years() -> None:
    rng = random.Random(42)
    samples = [
        dataset_generation.sample_reference_date(rng) for _ in range(1000)
    ]
    years = {item.year for item in samples}
    assert years == {2024, 2025, 2026, 2027, 2028}
    year_end = [item for item in samples if item.month == 12 and item.day >= 24]
    assert len(year_end) >= 50


def test_sample_reference_date_rejects_invalid_bounds() -> None:
    with pytest.raises(ValueError, match="start"):
        dataset_generation.sample_reference_date(
            start=datetime.date(2028, 1, 1), end=datetime.date(2027, 12, 31)
        )
    with pytest.raises(ValueError, match="year_end_ratio"):
        dataset_generation.sample_reference_date(year_end_ratio=1.5)


@pytest.mark.parametrize(
    ("module", "demo"),
    [
        (private_export, "private_demo.json"),
        (group_export, "group_demo.json"),
    ],
)
def test_reference_date_in_prompt(tmp_path: Path, module, demo: str) -> None:
    examples = Path(__file__).resolve().parents[1] / "examples"
    rows = json.loads((examples / demo).read_text(encoding="utf-8"))
    rows[0]["messages"][-1]["time"] = "2028-12-30 23:55"
    source = tmp_path / "source.json"
    source.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (8, 8)).save(images / f"{rows[0]['conversation_id']}.png")
    output = tmp_path / "export"

    module.export_dataset(source, images, output, eval_ratio=0)
    records = json.loads(
        (output / f"{module.DEFAULT_DATASET_NAME}_train.json").read_text(
            encoding="utf-8"
        )
    )
    prompt = records[0]["messages"][0]["content"]
    assert prompt.startswith("<image>截图对应的当前日期是 2028-12-30。\n")
    assert prompt.count("<image>") == 1


def test_organize_all_datasets_validates_dated_and_legacy_prompts(
    tmp_path: Path,
) -> None:
    examples = Path(__file__).resolve().parents[1] / "examples"
    private_rows = json.loads(
        (examples / "private_demo.json").read_text(encoding="utf-8")
    )
    group_rows = json.loads(
        (examples / "group_demo.json").read_text(encoding="utf-8")
    )
    output = tmp_path / "organized"
    (output / "images").mkdir(parents=True)
    for row in [*private_rows, *group_rows]:
        Image.new("RGB", (8, 8)).save(
            output / "images" / f"{row['conversation_id']}.png"
        )
    organize_all_datasets.build_dataset(
        private_rows, group_rows, {}, {}, output, seed=42, eval_ratio=0.1
    )
    organize_all_datasets.validate_output(output, expected=2)
    assert organize_all_datasets._is_valid_user_prompt(
        private_export.DEFAULT_USER_PROMPT
    )
    assert organize_all_datasets._is_valid_user_prompt(
        private_export.render_user_prompt("2025-03-14")
    )
    assert not organize_all_datasets._is_valid_user_prompt(
        "<image>截图对应的当前日期是 2025-02-30。\n无效"
    )
