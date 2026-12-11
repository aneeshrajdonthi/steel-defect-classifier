from pathlib import Path

from defectcls import CLASSES
from defectcls.data import label_for, scan, stratified_split
from tests.conftest import make_fake_neu


def test_labels_from_folder_filename_and_short_codes():
    assert label_for(Path("x/images/pitted_surface/a.jpg")) == "pitted_surface"
    assert label_for(Path("x/flat/rolled-in_scale_17.jpg")) == "rolled-in_scale"
    assert label_for(Path("NEU-CLS/PS_4.bmp")) == "pitted_surface"
    assert label_for(Path("NEU-CLS/Cr_120.bmp")) == "crazing"
    assert label_for(Path("annotations/README.jpg")) is None


def test_scan_finds_every_class_in_both_layouts(tmp_path):
    for layout in ("folders", "flat"):
        items = scan(make_fake_neu(tmp_path / layout, per_class=5, layout=layout))
        assert len(items) == 5 * len(CLASSES)
        assert {l for _, l in items} == set(CLASSES)


def test_split_is_stratified_disjoint_and_reproducible(fake_neu):
    items = scan(fake_neu)
    a = stratified_split(items, seed=42)
    b = stratified_split(items, seed=42)
    assert a == b
    for c in CLASSES:
        splits = [s for p, l, s in a if l == c]
        assert splits.count("test") == 2 and splits.count("val") == 2 and splits.count("train") == 8
    paths = [p for p, _, _ in a]
    assert len(paths) == len(set(paths))
