import { env, VoxtralRealtimeForConditionalGeneration, VoxtralRealtimeProcessor } from "@huggingface/transformers";
import { readFileSync, writeFileSync } from "fs";
// Uses the Hugging Face hub by default. Set MODEL_DIR=/path/containing/<folder> and MODEL_ID=<folder> to load a local copy.
let id = process.env.MODEL_ID || "onnx-community/Voxtral-Mini-4B-Realtime-Arabic-ONNX";
if (process.env.MODEL_DIR) { env.localModelPath = process.env.MODEL_DIR; env.allowRemoteModels = false; }
// usage: node transcribe.mjs input.f32 (16 kHz mono float32 PCM) output.json
const [,, rawPath, outPath] = process.argv;
const buf = readFileSync(rawPath);
const raw = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength/4);
const audio = new Float32Array(raw.length + 32000); audio.set(raw);
const t0 = Date.now();
const processor = await VoxtralRealtimeProcessor.from_pretrained(id);
const model = await VoxtralRealtimeForConditionalGeneration.from_pretrained(id, { dtype: "q4", device: "cpu" });
console.error("loaded in", (Date.now()-t0)/1000, "s");
async function* inputFeatures(audio) {
  const { hop_length, n_fft } = processor.feature_extractor.config;
  const winHalf = Math.floor(n_fft / 2);
  const first = await processor(audio.subarray(0, processor.num_samples_first_audio_chunk), { is_streaming: true, is_first_audio_chunk: true });
  yield first.input_features;
  let melFrame = processor.num_mel_frames_first_audio_chunk;
  let start = melFrame * hop_length - winHalf;
  while (start + processor.num_samples_per_audio_chunk < audio.length) {
    const chunk = await processor(audio.slice(start, start + processor.num_samples_per_audio_chunk), { is_streaming: true, is_first_audio_chunk: false });
    yield chunk.input_features;
    melFrame += processor.audio_length_per_tok;
    start = melFrame * hop_length - winHalf;
  }
}
console.error("first chunk samples", processor.num_samples_first_audio_chunk, "per chunk", processor.num_samples_per_audio_chunk, "len", audio.length);
const first = await processor(audio.subarray(0, processor.num_samples_first_audio_chunk), { is_streaming: true, is_first_audio_chunk: true });
const t1 = Date.now();
const outputs = await model.generate({ input_ids: first.input_ids, input_features: inputFeatures(audio), max_new_tokens: Math.ceil(audio.length/1280)+64 });
const secs=(Date.now()-t1)/1000;
const ids = Array.from(outputs.tolist()[0], Number);
const promptLen = first.input_ids.dims.at(-1);
const toks = ids.map(i => processor.tokenizer.decode([i], { skip_special_tokens: false }));
const text = processor.batch_decode(outputs, { skip_special_tokens: true })[0];
console.error("gen secs", secs, "audio secs", audio.length/16000, "promptLen", promptLen, "ntok", ids.length);
const firstSecs = processor.num_samples_first_audio_chunk/16000;
const gen = ids.slice(promptLen).map((id,j)=>({ id, tok: toks[promptLen+j], t: +(firstSecs + j*0.08).toFixed(3) }));
writeFileSync(outPath, JSON.stringify({ text, gen, promptLen, audioSecs: raw.length/16000, genSecs: secs }, null, 0));
console.log(text);
