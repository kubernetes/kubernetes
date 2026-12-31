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

"""Checks that selector fields in the versioned API types say what happens
when the selector is null and when it is empty.

The convention and its canonical wording live in
docs/devel/selector-semantics.md. This check only looks for an explicit
statement about each condition; whether the documented behavior is correct is
an API review decision. Fields that do not have both statements are listed in
hack/.selector_docs_failures, which may only shrink.
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API_DIR = os.path.join(ROOT, "staging", "src", "k8s.io", "api")
FAILURE_FILE = os.path.join(ROOT, "hack", ".selector_docs_failures")

STRUCT = re.compile(r"^type (\w+) struct \{")
# Pointer, value and slice metav1.LabelSelector fields, plus legacy
# map[string]string selectors named like a selector.
FIELD = re.compile(r"^\s*([A-Z]\w*)\s+(\*?(?:\[\])?metav1\.LabelSelector|map\[string\]string)\s+`")

# An explicit statement about an empty selector. Bare "empty" is not enough:
# comments often discuss unrelated empty lists or JSON examples.
EMPTY = re.compile(r"""(?ix)
    empty\s+(?:label\s+)?selector
  | an?\s+empty\s+\w*selector
  | if\s+(?:set\s+but\s+|present\s+but\s+)?empty
  | empty\s+(?:podselector|namespaceselector|nodetopology|nodeselector|selector)
  | default(?:s|ed)?\s+to\s+(?:an?\s+)?empty\s+(?:label\s+)?selector
  | selector:\s*\{\}
  | empty\s+or\s+not\s+present
  | defaults\s+to\s+an?\s+empty\s+selector
""")

# An explicit statement about a null/unset selector. "A null object" and
# "If one is set, the other must be unset" are not such statements.
NULL = re.compile(r"""(?ix)
    null\s+(?:label\s+)?selector
  | null\s+(?:podselector|namespaceselector|nodetopology|nodeselector|selector)
  | null\s+or\s+empty
  | nil\s+or\s+empty
  | if\s+(?:it(?:'s|\s+is)?\s+)?unset
  | if\s+not\s+set
  | not\s+present
  | not\s+specified
  | if\s+(?:it(?:'s|\s+is)?\s+)?null
  | a\s+nil\s+selector
""")


def api_files():
    for dirpath, _, filenames in os.walk(API_DIR):
        for name in filenames:
            if name == "types.go":
                yield os.path.join(dirpath, name)


def violations():
    found = set()
    for path in api_files():
        struct = ""
        comment = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                match = STRUCT.match(line)
                if match:
                    struct = match.group(1)
                    comment = []
                    continue
                if line.lstrip().startswith("//"):
                    comment.append(line.lstrip()[2:].strip())
                    continue
                match = FIELD.match(line)
                if match:
                    name, typ = match.group(1), match.group(2)
                    if typ != "map[string]string" or "selector" in name.lower():
                        doc = " ".join(comment)
                        if not (EMPTY.search(doc) and NULL.search(doc)):
                            rel = os.path.relpath(path, ROOT)
                            found.add("%s:%s.%s" % (rel, struct, name))
                comment = []
    return found


def main():
    with open(FAILURE_FILE, encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    failures = set(lines)
    if lines != sorted(lines) or len(failures) != len(lines):
        print("ERROR: %s must be in alphabetical order with no duplicates" % FAILURE_FILE)
        return 1

    found = violations()
    result = 0
    new = sorted(found - failures)
    if new:
        print("These selector fields do not state both a null and an empty selector:")
        print("\n".join(new))
        print("State what a null selector and an empty selector do in each field's comment.")
        result = 1
    stale = sorted(failures - found)
    if stale:
        print("These fields in %s now have the required documentation; remove them:" % FAILURE_FILE)
        print("\n".join(stale))
        result = 1
    if result == 0:
        print("No new selector fields are missing an explicit null/empty statement.")
    return result


if __name__ == "__main__":
    sys.exit(main())
