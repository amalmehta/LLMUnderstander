#!/bin/bash
# Builds the iPhone app, runs it in the iOS Simulator with --snapshots, and saves a
# screenshot of the first screen of every page (light mode, 9:41 status bar).
#
#   scripts/take-ios-screenshots.sh                    → docs/screenshots/iPhone
#   scripts/take-ios-screenshots.sh <folder> --long    also renders each whole page into <folder>/long
#   DEVICE=<name or UDID> scripts/take-ios-screenshots.sh   (default: iPhone 17 Pro)
#
# The app trains its tiny model, then opens each page and writes ready.txt naming it;
# this script screenshots the Simulator, deletes the file, and the app moves on.
set -euo pipefail
cd "$(dirname "$0")/.."

DEVICE="${DEVICE:-iPhone 17 Pro}"
OUT="$(cd "$(dirname "${1:-docs/screenshots/iPhone}")" && pwd)/$(basename "${1:-docs/screenshots/iPhone}")"
EXTRA="${2:-}"
BUNDLE=com.amalmehta.LLMUnderstander
DD=build/ios-screenshots

xcodebuild -project "LLM Understander.xcodeproj" -scheme "LLM Understander iOS" -configuration Release \
  -sdk iphonesimulator -destination "generic/platform=iOS Simulator" -derivedDataPath "$DD" build | tail -1
APP="$DD/Build/Products/Release-iphonesimulator/LLM Understander.app"

xcrun simctl boot "$DEVICE" 2>/dev/null || true
xcrun simctl bootstatus "$DEVICE" -b >/dev/null
xcrun simctl ui "$DEVICE" appearance light
xcrun simctl status_bar "$DEVICE" override --time 9:41 --batteryState charged --batteryLevel 100 \
  --wifiBars 3 --cellularMode active --cellularBars 4
xcrun simctl install "$DEVICE" "$APP"

mkdir -p "$OUT"
WORK=$(mktemp -d)
xcrun simctl launch --terminate-running-process "$DEVICE" "$BUNDLE" --snapshots "$WORK" $EXTRA >/dev/null
DEADLINE=$((SECONDS + 1200))
while [ ! -f "$WORK/done.txt" ]; do
  if [ $SECONDS -gt $DEADLINE ]; then echo "Timed out waiting for the app." >&2; exit 1; fi
  if [ -f "$WORK/ready.txt" ]; then
    NAME=$(cat "$WORK/ready.txt")
    xcrun simctl io "$DEVICE" screenshot --type=png "$OUT/$NAME.png" >/dev/null 2>&1
    rm "$WORK/ready.txt"
    echo "$NAME"
  fi
  sleep 0.2
done
[ -d "$WORK/long" ] && rm -rf "$OUT/long" && mv "$WORK/long" "$OUT/long"
xcrun simctl terminate "$DEVICE" "$BUNDLE" || true
xcrun simctl status_bar "$DEVICE" clear
rm -rf "$WORK"
echo "Saved to $OUT"
