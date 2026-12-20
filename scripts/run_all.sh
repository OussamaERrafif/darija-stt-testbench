#!/usr/bin/env bash
# Transcribe every test input, score, and render the videos. ~7x slower than real time on a 4-core CPU.
set -euo pipefail
cd "$(dirname "$0")/.."
(cd scripts && npm install --silent)
T="node scripts/transcribe.mjs"
for f in A_darija B_numbers C_noise D_speed E_silence; do $T data/tests/$f.f32 data/tests/$f.json; done
for c in GWFCtXJRlp4_300 egVK3ZGgi0c_1200 GWFCtXJRlp4_1100; do $T data/tests/clean_$c.f32 data/tests/clean_$c.json; done
$T data/demo/bank.f32 data/demo/bank.json
$T data/casa/casa.f32 data/casa/casa.json
python scripts/cer.py data/casa/refs.json data/casa/casa.json
python scripts/render_testbench.py configs/testbench_full.json videos/darija_stt_testbench.mp4
python scripts/render_testbench.py configs/testbench_short.json videos/darija_stt_short.mp4
export PYTHONPATH=scripts
python scripts/divergence.py data/tests/clean_GWFCtXJRlp4_300.json data/tests/C_noise.json "اليوم هو"
python scripts/divergence.py data/tests/clean_egVK3ZGgi0c_1200.json data/tests/D_speed.json "محدده"
