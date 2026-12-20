I put Mistral × Morocco's new Darija speech model through 6 stress tests 🇲🇦

Voxtral Mini 4B Realtime Arabic was co-developed by Mistral AI and Morocco's Ministry of Digital Transition (MTNRA). It's a streaming speech-to-text model for Arabic dialects, with open weights (Apache-2.0). It writes text as the audio comes in, with a 480 ms delay.

I ran the quantized ONNX version on a plain CPU and tested it on real audio from the House of Representatives, plus some deliberately hard cases:

▪️ Spontaneous Darija from an MP → dialect forms kept as spoken (واللي، باش، واش كاين)
▪️ Darija ↔ French code-switching → French kept inline in Latin script ("le mot de passe", "trois fois")
▪️ Budget figures → figures exact (19.5 مليار درهم، 25%)
▪️ Crowd chatter at ≈3 dB SNR → 3.7% character divergence vs. the clean-audio output
▪️ Speech sped up 1.3× → 0.6% divergence
▪️ 4 s of muted audio → no text emitted, so no hallucination
▪️ Moroccan TV drama dialogue (its weakest benchmark) → 12.2% CER vs. human transcripts, mostly spelling variants (score only; that audio is licensed CC BY-NC-ND, so it isn't in the video)

My takeaway:
✅ Ready to try for: live captioning of institutional speech (parliament, press conferences), call-centre transcription where people switch to French, and voice interfaces that need text while the user is still talking.
⚠️ Watch out for: fast, casual, overlapping conversation (drama, street interviews). Darija has no standard spelling, so expect variants and normalize before you measure or search. On CPU it runs well below real time, so live use needs a GPU or WebGPU.

This is a quick check on a handful of clips, not a benchmark. Code, full video and methodology are on GitHub (link in the comments).

Model: huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-Arabic
Footage: Parlement_ma, official channel of the House of Representatives

Independent, non-commercial test; not affiliated with Mistral AI, MTNRA or the House of Representatives.

#Darija #SpeechRecognition #ASR #Morocco #OpenSource #AI #MistralAI

---

First comment (pin it):
Code, full test-bench video and methodology: https://github.com/OussamaERrafif/darija-stt-testbench
How I measured: noise and speed are compared with the model's own transcript of the clean clip; the TV-dialogue CER is against the dataset's human transcripts (UBC-NLP/Casablanca, Morocco split), with light normalization (diacritics, alef/ya/ta-marbuta, punctuation).
