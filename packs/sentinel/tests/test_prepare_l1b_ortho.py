# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""prepare_l1b_ortho.py replaces a granule's band inputs only as a whole."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_l1b_ortho.py"
spec = importlib.util.spec_from_file_location("prepare_l1b_ortho", SCRIPT)
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def test_replace_directory_swaps_in_the_complete_new_set(tmp_path: Path) -> None:
    target = tmp_path / "inputs/G"
    (target / "B02").mkdir(parents=True)
    (target / "B02/input.json").write_text("old")
    (target / "B03").mkdir()
    (target / "B03/input.json").write_text("old")
    new = tmp_path / "inputs/.G.staging"
    (new / "B02").mkdir(parents=True)
    (new / "B02/input.json").write_text("new")
    prepare.replace_directory(new, target)
    assert (target / "B02/input.json").read_text() == "new"
    assert not (target / "B03").exists()
    assert sorted(p.name for p in (tmp_path / "inputs").iterdir()) == ["G"]


def test_replace_directory_creates_a_new_granule(tmp_path: Path) -> None:
    new = tmp_path / "inputs/.G.staging"
    new.mkdir(parents=True)
    (new / "B02.json").write_text("new")
    prepare.replace_directory(new, tmp_path / "inputs/G")
    assert (tmp_path / "inputs/G/B02.json").read_text() == "new"
    assert not new.exists()


def test_an_interrupted_swap_is_recovered_not_deleted(tmp_path: Path) -> None:
    # Stopped after the old set moved to its backup, before the new set moved in.
    target = tmp_path / "inputs/G"
    old = tmp_path / "inputs/.G.old"
    old.mkdir(parents=True)
    (old / "B02.json").write_text("last whole set")
    prepare.recover_directory(target)
    assert (target / "B02.json").read_text() == "last whole set"
    assert not old.exists()


def test_a_completed_swap_drops_its_stale_backup(tmp_path: Path) -> None:
    target = tmp_path / "inputs/G"
    target.mkdir(parents=True)
    (target / "B02.json").write_text("current")
    old = tmp_path / "inputs/.G.old"
    old.mkdir()
    prepare.recover_directory(target)
    assert (target / "B02.json").read_text() == "current"
    assert not old.exists()


def test_a_failed_install_restores_the_old_set(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "inputs/G"
    target.mkdir(parents=True)
    (target / "B02.json").write_text("old")
    new = tmp_path / "inputs/.G.staging"
    new.mkdir()
    real_rename = Path.rename

    def rename(self, destination):
        if self == new:
            raise OSError("disk full")
        return real_rename(self, destination)

    monkeypatch.setattr(Path, "rename", rename)
    try:
        prepare.replace_directory(new, target)
    except OSError:
        pass
    assert (target / "B02.json").read_text() == "old"
    assert not (tmp_path / "inputs/.G.old").exists()
