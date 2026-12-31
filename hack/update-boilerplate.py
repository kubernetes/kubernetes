#!/usr/bin/env python3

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

"""Add Kubernetes boilerplate to the explicitly named files."""

import argparse
import re
import sys
from pathlib import Path


BOILERPLATE_DIR = Path(__file__).resolve().parent / "boilerplate"


def add_boilerplate(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected a regular file")
    if path.name.startswith("zz_generated.") or path.name.endswith(".pb.go"):
        raise ValueError("generated files cannot be modified")

    extension = path.suffix.lstrip(".").lower() or path.name
    template = BOILERPLATE_DIR / f"boilerplate.{extension}.txt"
    if not template.is_file() or extension == "generatego":
        raise ValueError("no boilerplate template for this file type")

    data = path.read_bytes()
    text = data.decode("utf-8")
    if re.search(r"^[/*#]+\s+.*DO NOT EDIT\.$", text, re.MULTILINE):
        raise ValueError("generated files cannot be modified")
    if re.search(r"Copyright|SPDX-License-Identifier", "\n".join(text.splitlines()[:30]), re.IGNORECASE):
        return False

    newline = "\r\n" if b"\r\n" in data else "\n"
    lines = text.splitlines(keepends=True)
    prefix = 0
    if lines and lines[0].startswith("#!"):
        prefix = 1
    if extension == "py" and len(lines) > prefix and re.match(r"^#.*coding[:=]\s*[-\w.]+", lines[prefix]):
        prefix += 1
    header = template.read_text(encoding="utf-8").replace("\n", newline)
    leading = "".join(lines[:prefix])
    if leading and not leading.endswith(("\n", "\r")):
        leading += newline
    path.write_bytes((leading + header + "".join(lines[prefix:])).encode("utf-8"))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    failed = False
    for path in args.files:
        try:
            if add_boilerplate(path):
                print(path)
        except (OSError, UnicodeError, ValueError) as error:
            print(f"{path}: {error}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
