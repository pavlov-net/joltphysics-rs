#!/usr/bin/env bash
# Generates the bindings that the published crate includes, so that its users don't need libclang.
# A build prefers them over generating its own, so delete the bindings directory when you're done.
set -euo pipefail

cd "$(dirname "$0")"
rm -rf bindings
export JOLT_BINDINGS_ONLY=1
# Each directory is named after its features, which is how the build script finds it.
for features in default debug-renderer double-precision debug-renderer,double-precision; do
    out=$(cargo check --locked --package joltphysics-sys --features "${features#default}" \
        --message-format json \
        | jq -r 'select(.reason == "build-script-executed" and (.package_id | contains("joltphysics-sys"))).out_dir')
    mkdir -p "bindings/$features"
    cp "$out/bindings.rs" "$out/bridge.cpp" "bindings/$features/"
done
