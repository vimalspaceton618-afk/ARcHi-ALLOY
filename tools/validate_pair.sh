#!/usr/bin/env bash
# Build a single backend and exercise it on public, synthetic inputs only.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# != 2 || ! $2 =~ ^[0-9]+,[0-9]+$ ]]; then
  echo "Usage: bash tools/validate_pair.sh dp-cuda|dp-rocm|dp-flex 0,1" >&2
  exit 2
fi
backend=$1
devices=$2
case "$backend" in
  dp-cuda) feature=multi-cuda ;;
  dp-rocm) feature=multi-rocm ;;
  dp-flex) feature=burn-flex ;;
  *) echo "Select dp-cuda, dp-rocm or dp-flex explicitly" >&2; exit 2 ;;
esac

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
ada=ed970d452979eea5decebd88457282f0610b685f
tars=b9f5f2fdc04f9cf096c5361b758c6ab2a636f54f
source_hash=b67e694b40072ee3707545e4cb8df7f2580e416dbc7ce4c66ea8d984e599913a
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
alloy="$CARGO_TARGET_DIR/debug/alloy"
# Reserve stdout for a complete report. Stop before installing Python packages
# if this host cannot run the selected pair.
{
  cargo build --locked -p alloy-cli --features "$feature"
  timeout 600 "$alloy" dp-preflight --backend "$backend" --devices "$devices"
  python3 -m venv "$work/env"
  source "$work/env/bin/activate"
  git clone -q https://github.com/vimalspaceton618-afk/ADA-Datasets.git "$work/ada"
  git -C "$work/ada" checkout -q --detach "$ada"
  test "$(git -C "$work/ada" rev-parse HEAD)" = "$ada"
  python -m pip install -q "$work/ada[release]"
  python -m pip install -q torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
  mkdir -p "$work/tars"
  curl -fsSL --retry 3 -o "$work/tars/neural.py" \
    "https://raw.githubusercontent.com/vimalspaceton618-afk/ADA/$tars/Next-gen-src/Tars/tars/neural.py"
  echo "$source_hash  $work/tars/neural.py" | sha256sum -c -
  python tools/tars_gate0_reference.py --tars-root "$work" --output "$work/trace.json"
  python "$work/ada/examples/make_release_fixture.py" --output-dir "$work/fixture"
  python -m ada_datasets.cli governance --status "$work/status.json" init
  python -m ada_datasets.cli release --recipe "$work/fixture/recipe.json" \
    --work-dir "$work/build" --output "$work/release" --workers 2 --status "$work/status.json"
  pin=$(sha256sum "$work/release/manifest.json" | cut -d ' ' -f 1)
  python -m ada_datasets.cli verify --output "$work/release" --expected-manifest-sha256 "$pin"
} >&2
python tools/validate_pair.py --backend "$backend" --devices "$devices" --alloy "$alloy" \
  --fixture "$work/trace.json" --release-dir "$work/release" --pin "$pin" --status "$work/status.json"
