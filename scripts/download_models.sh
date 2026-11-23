#!/bin/sh
# The speaker models chatnotes uses (sherpa-onnx builds): pyannote segmentation-3.0 (MIT) and 3D-Speaker CAM++
# (Apache-2.0). Whisper downloads itself on first use (faster-whisper).
#   scripts/download_models.sh [dir]        default ~/chatnotes-models
set -e
D="${1:-$HOME/chatnotes-models}"
mkdir -p "$D" && cd "$D"
B=https://github.com/k2-fsa/sherpa-onnx/releases/download
[ -f sherpa-onnx-pyannote-segmentation-3-0/model.onnx ] || {
  curl -L -o seg.tar.bz2 "$B/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
  tar xjf seg.tar.bz2 && rm seg.tar.bz2; }
[ -f 3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx ] || \
  curl -L -O "$B/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
ls -la "$D"
