#!/bin/bash
# Obtain the two independent Metamath verifiers used for differential testing of crucible6.formal (workstream H,
# contract v4 5.6 T6) at pinned versions, into /workspace/crucible6-work/formal-tools/ (outside the repo).
# Records sha256 of every fetched or built file in $DEST/MANIFEST.sha256. CPU only, CPUs 88-95.
#   mmverify.py      github.com/david-a-wheeler/mmverify.py @ 63a2aa3815cd5bf67892dbfc7f2048cbb177524c (MIT)
#   metamath-knife   github.com/metamath/metamath-knife tag v0.3.9 @ 5268bcfccbbea251e9b24568938c184ee17fb604
#                    (MIT/Apache-2.0), built with cargo --locked by a pinned Rust toolchain (rustup, minimal)
# Nothing outside $DEST is modified: rustup runs with --no-modify-path and private RUSTUP_HOME / CARGO_HOME.
set -euo pipefail
DEST=${DEST:-/workspace/crucible6-work/formal-tools}
MMVERIFY_COMMIT=63a2aa3815cd5bf67892dbfc7f2048cbb177524c
KNIFE_TAG=v0.3.9
KNIFE_COMMIT=5268bcfccbbea251e9b24568938c184ee17fb604
RUST_TOOLCHAIN=1.83.0
mkdir -p "$DEST"/src "$DEST"/rust
cd "$DEST"

# 1. mmverify.py (single file; run with python3 -I from outside its directory)
if [ ! -d src/mmverify.py ]; then git clone -q https://github.com/david-a-wheeler/mmverify.py src/mmverify.py; fi
git -C src/mmverify.py checkout -q "$MMVERIFY_COMMIT"
test "$(git -C src/mmverify.py rev-parse HEAD)" = "$MMVERIFY_COMMIT"

# 2. Rust toolchain (rustup-init verified against its published sha256)
export RUSTUP_HOME="$DEST/rust/rustup" CARGO_HOME="$DEST/rust/cargo"
if [ ! -x "$CARGO_HOME/bin/cargo" ]; then
  mkdir -p rust/dl
  curl -sSf -o rust/dl/rustup-init https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init
  curl -sSf -o rust/dl/rustup-init.sha256 https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init.sha256
  (cd rust/dl && echo "$(cut -d' ' -f1 rustup-init.sha256)  rustup-init" | sha256sum -c -)
  chmod +x rust/dl/rustup-init
  rust/dl/rustup-init -y --no-modify-path --profile minimal --default-toolchain "$RUST_TOOLCHAIN"
fi

# 3. metamath-knife (Cargo.lock pinned by the tag; --locked refuses to change it)
if [ ! -d src/metamath-knife ]; then git clone -q https://github.com/metamath/metamath-knife src/metamath-knife; fi
git -C src/metamath-knife checkout -q "$KNIFE_TAG"
test "$(git -C src/metamath-knife rev-parse HEAD)" = "$KNIFE_COMMIT"
(cd src/metamath-knife && CARGO_TARGET_DIR="$DEST/build/knife" taskset -c 88-95 "$CARGO_HOME/bin/cargo" build \
   --release --locked -j 8)
mkdir -p bin
cp "$DEST/build/knife/release/metamath-knife" bin/metamath-knife

# 4. Manifest
{
  echo "# formal-tools manifest $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "# mmverify.py commit $(git -C src/mmverify.py rev-parse HEAD)"
  echo "# metamath-knife tag $KNIFE_TAG commit $(git -C src/metamath-knife rev-parse HEAD)"
  echo "# $("$CARGO_HOME/bin/rustc" --version)"
  echo "# $("$CARGO_HOME/bin/cargo" --version)"
  echo "# $(bin/metamath-knife --version 2>&1 | head -1)"
  sha256sum src/mmverify.py/mmverify.py src/metamath-knife/Cargo.lock bin/metamath-knife rust/dl/rustup-init
} > MANIFEST.sha256
cat MANIFEST.sha256
