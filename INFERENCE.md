# Run NEO-Omni locally

Run commands from the repository root. Use Python 3.12 and a CUDA GPU with BF16 support. Install FFmpeg 6 or newer with both `ffmpeg` and `ffprobe` on your PATH for video. Use `--device cpu` for short smoke tests.

```bash
python -m pip install -r requirements.txt
export MODEL=checkpoints/NEO-Omni-2B
python -m examples.infer --checkpoint "$MODEL" --question "What is 2 + 2?"
```

Set `MODEL` to an unpacked 2B or 9B checkpoint containing `config.json`, tokenizer files, `model.safetensors.index.json` and every shard listed in the index. The loader reads local files only. The first CUDA call compiles the attention kernel.

## Media examples

Replace the sample paths with local files. Each command starts a new conversation.

```bash
python -m examples.infer --checkpoint "$MODEL" --audio speech.wav \
    --question "Transcribe the speech in this audio."

python -m examples.infer --checkpoint "$MODEL" --image photo.jpg \
    --question "What is on the table?"

python -m examples.infer --checkpoint "$MODEL" --video scene.mp4 \
    --question "What happens when the music stops?"

python -m examples.infer --checkpoint "$MODEL" --video scene.mp4 --silent \
    --question "Describe the camera movement."
```

Video uses the embedded soundtrack by default. Supply `--video scene.mp4 --audio scene.wav` to use a separate synchronized track. For clips without audio, pass `--silent`. Use unrotated videos of up to ten minutes. Video defaults to 1 frame per second, with uniform sampling across the clip when the count exceeds 256. Audio is resampled to 16 kHz mono. The available context depends on the media length, resolution and generation budget.

## Python

Load the model once to run several independent questions.

```python
import os
from neo_omni import NeoOmni

model = NeoOmni.from_pretrained(os.environ["MODEL"], device="cuda")
print(model.generate("What sound stands out?", audio="scene.wav")["prediction"])

result = model.generate(
    "How do the sounds match the action?",
    video="scene.mp4",
    mode="direct",
    max_new_tokens=512,
)
print(result["prediction"])
if result["truncated"]:
    print("Generation reached the token limit.")
```

Use `audio=["first.wav", "second.wav"]` to compare recordings. The four prompt modes are `direct` (default), `assistant` (spoken instructions), `structured` (reasoning inside think tags) and `unstructured` (free-form reasoning). The CLI allows 512 new tokens by default and the Python method allows 128. Both use greedy decoding by default.

See the [CLI](examples/infer.py), [generation loop](neo_omni/inference.py), [input preparation](neo_omni/prompt.py) and [benchmark guide](benchmarks/README.md).
