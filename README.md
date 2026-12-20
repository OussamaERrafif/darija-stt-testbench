# Darija speech-to-text test bench: Voxtral Mini 4B Realtime Arabic

A quick, reproducible stress test of **[Voxtral Mini 4B Realtime Arabic](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-Arabic)**, the streaming speech-to-text model for Arabic dialects co-developed by **Mistral AI** and **Morocco's Ministry of Digital Transition and Administrative Reform (MTNRA)**. It was run on real Moroccan parliament audio plus a set of controlled hard cases, and the output is rendered as a video that shows the transcript as it streams.

<p align="center">
  <img src="docs/media/preview_parliament.gif" width="800" alt="Live streaming transcript of a Darija question in the Moroccan parliament">
</p>

## Videos

Click a thumbnail to open or download the full video.

<table>
  <tr>
    <td align="center" width="50%">
      <a href="videos/darija_stt_short.mp4"><img src="docs/media/poster_short.jpg" alt="Short cut"></a><br>
      <b><a href="videos/darija_stt_short.mp4">Short cut</a></b> · 60 s · 16:9<br>
      Parliament, code-switching, noise, silence, results
    </td>
    <td align="center" width="50%">
      <a href="videos/darija_stt_testbench.mp4"><img src="docs/media/poster_testbench.jpg" alt="Full test bench"></a><br>
      <b><a href="videos/darija_stt_testbench.mp4">Full test bench</a></b> · 89 s · 16:9<br>
      Setup card, tests 00–05, results (test 06 is score only)
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="docs/media/preview_codeswitch.gif" width="640" alt="Darija and French code-switching with spectrogram and token stream"><br>
      Test 01: Darija ↔ French code-switching, with spectrogram and raw token stream
    </td>
  </tr>
</table>

> This is a quick check on a handful of clips, not a benchmark. For the full evaluation, see the model card.

## Results

| # | Test | Condition | Metric | Result |
|---|---|---|---|---|
| 00 | Spontaneous Darija | MP's question, House of Representatives, 26 Oct 2026 (12 s excerpt) | qualitative (no reference) | Dialect forms kept as spoken (واللي، باش، واش كاين) |
| 01 | Darija ↔ French code-switching | Model-card customer-service sample | qualitative | French kept inline in Latin script ("le mot de passe", "trois fois") |
| 02 | Numerals | Budget debate, 14 Dec 2026 (11 s excerpt) | exact match vs audio | Figures exact (19.5 مليار درهم، 25%) |
| 03 | Babble noise | 4 other speakers mixed in, ≈3 dB SNR | divergence vs clean-audio output | **3.7 %** |
| 04 | Fast speech | time-stretched 1.3×, pitch preserved | divergence vs clean-audio output | **0.6 %** |
| 05 | Silence | 4 s hard mute | text tokens emitted in mute window | **0** (no hallucination) |
| 06 | Moroccan TV dialogue | 6 clips, UBC-NLP/Casablanca (Morocco test), not shown in the videos | CER vs human transcript | **12.2 %** (many errors are spelling variants) |

The **divergence** figures (03 and 04) compare the model's output on the stressed clip with its own output on the clean clip. They measure robustness, not accuracy. The **CER** (06) is against the dataset's human transcripts. Both use light normalization (diacritics, tatweel, alef/ya/ta-marbuta, punctuation), see [`scripts/cer.py`](scripts/cer.py). All scores measure the speech-recognition model's output. They say nothing about the speakers or about the accuracy of what they said. Raw model outputs for tests 00–05, with per-step timings, are in [`results/transcripts/`](results/transcripts). The test 06 output is not published because it closely follows the licensed dataset transcripts.

<img src="docs/media/results.jpg" width="800" alt="Results table">

For reference, the model card reports a CER of 9.69 % on *Darija in the Wild* and 20.34 % on *Casablanca*, at a 480 ms delay.

## Setup

| | |
|---|---|
| Model | `onnx-community/Voxtral-Mini-4B-Realtime-Arabic-ONNX`, `dtype: q4` (≈3 GB) |
| Runtime | transformers.js (onnxruntime-node), CPU, 4 cores. About 7× slower than real time, so the video replays the stream in sync with the audio |
| Streaming | 1 decoding step per 80 ms of audio, 480 ms delay, greedy, no prompt, no post-processing |
| Timing | Each generated token is time-stamped at the audio position it was decoded at: `t = first_chunk + step × 80 ms` |

## Reproduce

```bash
# 1. Inputs: parliament clips (yt-dlp), stress variants (ffmpeg), model-card sample
bash scripts/prepare_clips.sh
python scripts/fetch_casablanca.py          # CC BY-NC-ND 4.0, downloaded locally only
# 2. Transcribe, score, render
bash scripts/run_all.sh
```

Requirements: Node 20+, Python 3.10+ with `numpy pillow pyarrow` (Pillow needs libraqm for Arabic shaping), ffmpeg, yt-dlp, and Noto Naskh/Kufi/Sans Arabic and Inter fonts.

```
scripts/
  transcribe.mjs        streaming transcription with per-step token timings
  render_testbench.py   16:9 test-bench video (spec panel, token stream, spectrogram)
  cer.py, divergence.py metrics
  prepare_clips.sh, fetch_casablanca.py, run_all.sh
configs/                timelines for each video
results/transcripts/    raw model outputs (text + per-step tokens)
docs/linkedin_post.md   post draft
```

## Credits and licences

- **Model**: Voxtral Mini 4B Realtime Arabic by Mistral AI × MTNRA, Apache-2.0. ONNX conversion by onnx-community.
- **Parliament footage**: Parlement_ma, the official channel of the House of Representatives of Morocco. Sessions of [26 Oct 2026](https://www.youtube.com/watch?v=QPVCKwQkCS0), [30 Nov 2026](https://www.youtube.com/watch?v=egVK3ZGgi0c) and [14 Dec 2026](https://www.youtube.com/watch?v=GWFCtXJRlp4). The videos use only short excerpts (10–12 s each), credited on screen, as test inputs. Altered clips are labelled (noise added, 1.3× speed, audio muted). Raw recordings are not redistributed.
- **Casablanca dataset**: [UBC-NLP/Casablanca](https://huggingface.co/datasets/UBC-NLP/Casablanca), licensed [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). Its audio and transcripts do not appear in this repository or in the videos. Only the aggregate CER is reported. `fetch_casablanca.py` downloads the data from its official source, subject to its licence.
- **Code-switching sample**: `bank-take-2.wav`, shipped in the [model repository](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-Arabic) under Apache-2.0.

## Disclaimer and third-party materials

This repository is an independent, non-commercial technical experiment for educational and research purposes. It is not affiliated with, endorsed by, or sponsored by Mistral AI, Morocco's Ministry of Digital Transition and Administrative Reform (MTNRA), or the House of Representatives.

- Parliamentary audiovisual excerpts are credited to Parlement_ma and remain subject to their respective copyright and related rights.
- Dataset materials are obtained from their official source and remain subject to their original licence (CC BY-NC-ND 4.0 for Casablanca).
- Third-party audio samples remain the property of their respective rights holders.

The MIT licence (`LICENSE`) applies only to the original code written for this repository. It does not extend to third-party recordings, transcripts, datasets, trademarks, or the excerpts shown in the videos.

Model-generated transcripts and metrics are presented for technical demonstration. Error rates measure speech-recognition performance, not the speakers or the accuracy of their statements. Rights holders who want an excerpt removed can open an issue.
