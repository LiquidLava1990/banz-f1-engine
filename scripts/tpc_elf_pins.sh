#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Holds listed TPC ELFs at a pinned build while their source change waits for a card A/B. kernels/elf_pins/PINS.tsv
# rows: kernel, sha256 of the pinned ELF (kernels/elf_pins/<kernel>.o), the held change, the release condition.
# The bulk ELF build (scripts/build_on_gaudi.sh) applies the pins after compiling; a ship build can --check its dir.
#   tpc_elf_pins.sh <repo root> <elf dir>          copy each pinned ELF over <elf dir>/<kernel>.o
#   tpc_elf_pins.sh --check <repo root> <elf dir>  exit 1 unless <elf dir> holds every pinned build
# A pinned ELF that is missing or differs from its row fails both modes before anything is copied.
# Release a pin by deleting its row and its ELF once the A/B and C840 pass; with no row left, delete kernels/elf_pins.
set -euo pipefail

check=0
if [[ "${1:-}" == "--check" ]]; then
  check=1
  shift
fi
root="${1:?usage: tpc_elf_pins.sh [--check] <repo root> <elf dir>}"
dir="${2:?usage: tpc_elf_pins.sh [--check] <repo root> <elf dir>}"
pins="$root/kernels/elf_pins/PINS.tsv"
[[ -f "$pins" ]] || exit 0
bad=0

sha_of() {
  if [[ -f "$1" ]]; then sha256sum "$1" | cut -d' ' -f1; fi
}

# Calls "$1" kernel sha held release for every pin row (comments and blank lines skipped).
for_each_pin() {
  local fn="$1" kernel want held release
  while IFS=$'\t' read -r kernel want held release || [[ -n "$kernel" ]]; do
    [[ -z "$kernel" || "$kernel" == \#* ]] && continue
    "$fn" "$kernel" "$want" "$held" "$release"
  done < "$pins"
}

verify_pin() {
  [[ "$(sha_of "$root/kernels/elf_pins/$1.o")" == "$2" ]] && return 0
  echo "[TPC_ELF_FAIL] kernels/elf_pins/$1.o is missing or is not the pinned build (sha256 $2)" >&2
  exit 1
}

apply_pin() {
  cp "$root/kernels/elf_pins/$1.o" "$dir/$1.o"
  echo "[TPC_ELF_PINNED] $1.o held at its pinned build: $3 (release: $4)"
}

check_pin() {
  [[ "$(sha_of "$dir/$1.o")" == "$2" ]] && return 0
  echo "[TPC_ELF_UNPINNED] $dir/$1.o is not the pinned build: $3 waits for $4" >&2
  bad=1
}

for_each_pin verify_pin
if (( check )); then
  for_each_pin check_pin
  exit "$bad"
fi
for_each_pin apply_pin
