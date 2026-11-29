# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
NOTICES = ROOT / "deploy/images/third-party"
SPEC = importlib.util.spec_from_file_location(
    "verify_dependency_notices", ROOT / "deploy/images/verify_dependency_notices.py"
)
notice = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(notice)


class DependencyNoticeTest(unittest.TestCase):
    def test_lock_package_and_source_evidence_must_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            notice_root = root / "notice"
            shutil.copytree(NOTICES, notice_root)
            original = (ROOT / "uv.lock").read_text(encoding="utf-8")
            lock = root / "uv.lock"
            lock.write_text(original, encoding="utf-8")
            versions = {name: item["version"] for name, item in notice.PACKAGES.items()}
            members = root / "members"
            members.mkdir()
            for filename in notice.PACKAGES["nvidia-ml-py"]["members"]:
                (members / filename).write_text(filename, encoding="utf-8")
            digests = {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in members.iterdir()
            }
            distribution = unittest.mock.Mock()
            distribution.locate_file.side_effect = lambda name: members / name
            with (
                patch.object(notice.importlib.metadata, "version", side_effect=versions.get),
                patch.object(notice.importlib.metadata, "distribution", return_value=distribution),
                patch.dict(notice.PACKAGES["nvidia-ml-py"], {"members": digests}),
            ):
                notice.verify(lock, notice_root)
                for name, expected in notice.PACKAGES.items():
                    if name == "nvidia-ml-py":
                        continue
                    with self.subTest(package=name):
                        license_path = notice_root / name / "LICENSE"
                        license_path.write_text("altered", encoding="utf-8")
                        with self.assertRaisesRegex(ValueError, "source license"):
                            notice.verify(lock, notice_root)
                        shutil.copy(NOTICES / name / "LICENSE", license_path)
                        readme = notice_root / name / "README.md"
                        readme.unlink()
                        with self.assertRaisesRegex(ValueError, "provenance"):
                            notice.verify(lock, notice_root)
                        shutil.copy(NOTICES / name / "README.md", readme)
                        lock.write_text(
                            original.replace(expected["wheel_sha256"], "0" * 64), encoding="utf-8"
                        )
                        with self.assertRaisesRegex(ValueError, "wheel"):
                            notice.verify(lock, notice_root)
                        lock.write_text(original, encoding="utf-8")
                        versions[name] = "wrong"
                        with self.assertRaisesRegex(ValueError, "installed"):
                            notice.verify(lock, notice_root)
                        versions[name] = expected["version"]

                name = "nvidia-ml-py"
                expected = notice.PACKAGES[name]
                for filename in expected["notices"]:
                    path = notice_root / name / filename
                    data = path.read_bytes()
                    path.write_bytes(b"changed")
                    with self.assertRaises(ValueError):
                        notice.verify(lock, notice_root)
                    path.unlink()
                    with self.assertRaises(FileNotFoundError):
                        notice.verify(lock, notice_root)
                    path.write_bytes(data)
                for filename in digests:
                    path = members / filename
                    data = path.read_bytes()
                    path.write_bytes(b"changed")
                    with self.assertRaises(ValueError):
                        notice.verify(lock, notice_root)
                    path.write_bytes(data)
                for old in (expected["version"], expected["wheel_sha256"]):
                    lock.write_text(original.replace(old, "wrong"), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        notice.verify(lock, notice_root)
                lock.write_text(original, encoding="utf-8")
                versions[name] = "wrong"
                with self.assertRaises(ValueError):
                    notice.verify(lock, notice_root)


if __name__ == "__main__":
    unittest.main()
