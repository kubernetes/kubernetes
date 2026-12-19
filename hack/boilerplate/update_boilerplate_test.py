# Copyright The Kubernetes Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


HACK_DIR = Path(__file__).resolve().parent.parent
UPDATE = HACK_DIR / "update-boilerplate.py"
VERIFY = HACK_DIR / "boilerplate" / "boilerplate.py"


class TestUpdateBoilerplate(unittest.TestCase):
    def test_adds_headers_and_preserves_prefixes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            go = root / "example.go"
            shell = root / "example.sh"
            python = root / "example.py"
            go.write_text("//go:build linux\n\npackage example\n")
            shell.write_text("#!/bin/sh\necho hello\n")
            python.write_text("#!/usr/bin/env python3\n# coding: utf-8\nprint('hello')\n")
            subprocess.run([sys.executable, UPDATE, go, shell, python], check=True)
            self.assertTrue(shell.read_text().startswith("#!/bin/sh\n"))
            self.assertTrue(python.read_text().startswith("#!/usr/bin/env python3\n# coding: utf-8\n"))
            self.assertIn("//go:build linux\n\npackage example", go.read_text())
            result = subprocess.run([sys.executable, VERIFY, go, shell, python], check=True, capture_output=True, text=True)
            self.assertEqual(result.stdout, "")
            before = go.read_bytes()
            subprocess.run([sys.executable, UPDATE, go], check=True)
            self.assertEqual(go.read_bytes(), before)

    def test_preserves_generated_and_existing_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            generated = root / "zz_generated.example.go"
            existing = root / "existing.go"
            generated.write_text("package example\n")
            existing.write_text("// Copyright Another Author\npackage example\n")
            result = subprocess.run([sys.executable, UPDATE, generated, existing], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(generated.read_text(), "package example\n")
            self.assertEqual(existing.read_text(), "// Copyright Another Author\npackage example\n")


if __name__ == "__main__":
    unittest.main()
