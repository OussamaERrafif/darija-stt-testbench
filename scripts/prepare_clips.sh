#!/usr/bin/env bash
# Rebuilds the test clips under data/. Needs yt-dlp and ffmpeg.
# Parliament footage: official channel Parlement_ma (House of Representatives of Morocco).
# Raw clips are not redistributed in this repo; they are downloaded from the source.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/clips data/tests data/demo
dl() { # id start
  yt-dlp -f "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]" --merge-output-format mp4 \
    --download-sections "*$2-$(( $2 + 90 ))" --force-keyframes-at-cuts -o "data/clips/$1_$2.%(ext)s" "https://www.youtube.com/watch?v=$1"
}
dl QPVCKwQkCS0 2700   # 26 Oct 2026 session
dl GWFCtXJRlp4 1500   # 14 Dec 2026 session
dl GWFCtXJRlp4 300
dl GWFCtXJRlp4 1100
dl GWFCtXJRlp4 700
dl egVK3ZGgi0c 1200   # 30 Nov 2026 session
dl egVK3ZGgi0c 2400
dl egVK3ZGgi0c 3600
dl QPVCKwQkCS0 900
S=data/clips; D=data/tests; enc="-c:v libx264 -preset veryfast -crf 18 -c:a aac"
# 00 spontaneous Darija
ffmpeg -y -ss 28 -t 40 -i $S/QPVCKwQkCS0_2700.mp4 $enc $D/A_darija.mp4
# 02 numerals
ffmpeg -y -ss 26 -t 24 -i $S/GWFCtXJRlp4_1500.mp4 $enc $D/B_numbers.mp4
# 03 babble noise: 4 other speakers, -20 vs -23 LUFS (~3 dB SNR)
ffmpeg -y -ss 30 -t 20 -i $S/GWFCtXJRlp4_300.mp4 -ss 10 -t 20 -i $S/egVK3ZGgi0c_2400.mp4 -ss 40 -t 20 -i $S/egVK3ZGgi0c_3600.mp4 \
  -ss 50 -t 20 -i $S/QPVCKwQkCS0_900.mp4 -ss 20 -t 20 -i $S/GWFCtXJRlp4_700.mp4 \
  -filter_complex "[0:a]aformat=channel_layouts=mono,loudnorm=I=-20[s];[1:a][2:a][3:a][4:a]amix=inputs=4,aformat=channel_layouts=mono,highpass=f=200,loudnorm=I=-23[b];[s][b]amix=inputs=2:normalize=0[a]" \
  -map 0:v -map "[a]" $enc -ac 1 $D/C_noise.mp4
# 04 time-stretch 1.3x (pitch preserved)
ffmpeg -y -ss 30 -t 18 -i $S/egVK3ZGgi0c_1200.mp4 -filter_complex "[0:v]setpts=PTS/1.3[v];[0:a]atempo=1.3[a]" -map "[v]" -map "[a]" $enc $D/D_speed.mp4
# 05 hard mute 7-11 s
ffmpeg -y -ss 30 -t 20 -i $S/GWFCtXJRlp4_1100.mp4 -af "volume=enable='between(t,7,11)':volume=0" $enc $D/E_silence.mp4
# clean 20 s references for tests 03-05 (same windows, original audio)
for c in GWFCtXJRlp4_300 egVK3ZGgi0c_1200 GWFCtXJRlp4_1100; do ffmpeg -y -ss 30 -t 20 -i $S/$c.mp4 -ac 1 -ar 16000 -f f32le data/tests/clean_$c.f32; done
# 01 code-switching: official sample from the model card
curl -fsSL -o data/demo/bank.wav https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-Arabic/resolve/main/assets/bank-take-2.wav
# 16 kHz float32 inputs for transcribe.mjs
for f in $D/*.mp4 data/demo/bank.wav; do ffmpeg -y -i "$f" -ac 1 -ar 16000 -f f32le "${f%.*}.f32"; done
