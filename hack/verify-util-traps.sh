#!/usr/bin/env bash

# Copyright 2026 The Kubernetes Authors.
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

set -o errexit
set -o nounset
set -o pipefail

KUBE_ROOT=$(dirname "${BASH_SOURCE[0]}")/..
source "${KUBE_ROOT}/hack/lib/util.sh"

failures=0
function check_exit_trap() {
  local description=$1
  local original=$2
  local expected=$3
  local actual

  if actual=$(
    if [[ -n "${original}" ]]; then
      trap "${original}" EXIT
    else
      trap - EXIT
    fi
    kube::util::trap_add 'printf "added\n"' EXIT
  ) && [[ "${actual}" == "${expected}" ]]; then
    echo "PASS: ${description}"
  else
    printf 'FAIL: %s: expected %q, got %q\n' "${description}" "${expected}" "${actual}" >&2
    failures=$((failures + 1))
  fi
}

check_exit_trap 'no existing handler' '' 'added'
check_exit_trap 'unquoted handler' 'echo original' $'added\noriginal'
check_exit_trap 'single quotes' "printf '%s\\n' 'original value'" $'added\noriginal value'
check_exit_trap 'double quotes' 'printf "%s\n" "original value"' $'added\noriginal value'
check_exit_trap 'embedded apostrophe' "printf '%s\\n' \"it's quoted\"" $'added\n'"it's quoted"
check_exit_trap 'multiline handler' $'echo first\necho second' $'added\nfirst\nsecond'
check_exit_trap 'command substitution at exit' 'printf "%s\n" "$(echo original)"' $'added\noriginal'
check_exit_trap 'backslashes' "printf '%s\\n' 'a\\b'" $'added\na\\b'

actual=$(
  value=before
  trap 'printf "%s\n" "${value}"' EXIT
  kube::util::trap_add 'printf "added\n"' EXIT
  value=after
)
if [[ "${actual}" != $'added\nafter' ]]; then
  echo 'FAIL: handler expanded before exit' >&2
  failures=$((failures + 1))
else
  echo 'PASS: deferred expansion'
fi

actual=$(
  trap 'echo original' EXIT
  kube::util::trap_add 'echo first' EXIT
  kube::util::trap_add 'echo second' EXIT
)
if [[ "${actual}" != $'second\nfirst\noriginal' ]]; then
  echo 'FAIL: repeated registration changed handler order' >&2
  failures=$((failures + 1))
else
  echo 'PASS: repeated registration order'
fi

actual=$(
  trap "printf '%s\\n' first" USR1
  trap "printf '%s\\n' second" USR2
  kube::util::trap_add 'echo added' USR1 USR2
  kill -s USR1 "${BASHPID}"
  kill -s USR2 "${BASHPID}"
)
if [[ "${actual}" != $'added\nfirst\nadded\nsecond' ]]; then
  echo 'FAIL: multiple signals lost their original handlers' >&2
  failures=$((failures + 1))
else
  echo 'PASS: multiple signals'
fi

if [[ "${failures}" -ne 0 ]]; then
  echo "${failures} trap tests failed" >&2
  exit 1
fi
