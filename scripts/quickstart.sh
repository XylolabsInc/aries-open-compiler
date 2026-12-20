#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Hardware-free end-to-end smoke: generate ONNX -> compile .mxq -> validate -> check vs FP32.
set -euo pipefail

HERE=$(cd -- "$(dirname -- "$0")/.." && pwd)
KIND="${1:-linear}"
MXCC="${MXCC:-}"

if [[ -z $MXCC ]]; then
    if command -v mxcc >/dev/null 2>&1; then
        MXCC=$(command -v mxcc)
    elif [[ -x "${PREFIX:-$HOME/.local}/bin/mxcc" ]]; then
        MXCC="${PREFIX:-$HOME/.local}/bin/mxcc"
    elif [[ -x "$HERE/target/release/mxcc" ]]; then
        MXCC="$HERE/target/release/mxcc"
    elif [[ -n ${CARGO_TARGET_DIR:-} && -x "$CARGO_TARGET_DIR/release/mxcc" ]]; then
        MXCC="${CARGO_TARGET_DIR}/release/mxcc"
    else
        echo "mxcc not found. Run ./scripts/install.sh first." >&2
        exit 1
    fi
fi

WORK=$(mktemp -d "${TMPDIR:-/tmp}/mxcc-quickstart.XXXXXX")
trap 'rm -rf "$WORK"' EXIT

echo "[1/4] Generating synthetic ONNX ($KIND)..."
"$MXCC" testgen "$KIND" -o "$WORK/model.onnx"

echo "[2/4] Compiling ONNX to INT8 .mxq..."
"$MXCC" compile "$WORK/model.onnx" -o "$WORK/model.mxq" --weights mse --bits 8 --mode single

echo "[3/4] Validating .mxq container and MLA100 ISA rules..."
"$MXCC" validate "$WORK/model.mxq"

echo "[4/4] Checking simulated INT8 output against FP32 reference..."
"$MXCC" check "$WORK/model.onnx" "$WORK/model.mxq" --samples 4 --min-cosine 0.99

echo "mxcc quickstart PASS ($KIND)"
