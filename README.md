<p align="center">
  <img src="assets/neo-omni.png" width="100%" alt="NEO-Omni: From Pixels to Sounds – Towards Native Omni-Modal Understanding">
</p>

<p align="center">
  Ningning Wang<sup>1,2</sup> · Zhiyuan Han<sup>1,2</sup> · Wenwen Tong<sup>2</sup> · Hewei Guo<sup>2</sup> · Haiwen Diao<sup>3</sup><br>
  Jiahao Wang<sup>2</sup> · Lewei Lu<sup>2</sup> · Ziwei Liu<sup>3</sup> · Beier Zhu<sup>1</sup> · Xun Yang<sup>1</sup>
</p>
<p align="center">
  <sup>1</sup>USTC &nbsp;&nbsp; <sup>2</sup>SenseTime Research &nbsp;&nbsp; <sup>3</sup>NTU
</p>

<p align="center">
  <strong><a href="#quick-start">Quick start</a></strong>
  &nbsp; · &nbsp; <a href="INFERENCE.md">Inference</a>
  &nbsp; · &nbsp; <a href="#evaluation">Evaluation</a>
  &nbsp; · &nbsp; <a href="#architecture">Architecture</a>
  &nbsp; · &nbsp; <a href="#results">Results</a>
  &nbsp; · &nbsp; <a href="#citation">Citation</a>
</p>

**NEO-Omni** is a family of native omni-modal models that understand audio, images, video, and text in a single encoder-free backbone. The **2B** and **9B** variants align sounds with video frames on a shared timeline and generate text responses.

**Available now:** [Inference code](neo_omni/) for both model sizes and [evaluation tools](benchmarks/README.md) for 13 benchmarks. Select **Live Demo** on the project page to try NEO-Omni-9B in your browser. The arXiv preprint is coming soon.

**Hugging Face:** [NEO-Omni-9B](https://huggingface.co/nn-wang/Neo-Omni-v1-1226-9B) · [NEO-Omni-2B](https://huggingface.co/nn-wang/Neo-Omni-v1-1226-2B). Access may be restricted until the weights finish uploading.

[Project page](https://beierlab.github.io/NEO-Omni/) · [Page source](https://github.com/BeierLab/NEO-Omni/tree/project-page) · [Offline preview](https://github.com/BeierLab/NEO-Omni/archive/refs/heads/project-page.zip) (extract and open `index.html`)

## Quick start

Use Python 3.12 and a CUDA GPU with BF16 support. For video, install FFmpeg 6 or newer with both `ffmpeg` and `ffprobe` on your PATH.

```bash
git clone https://github.com/BeierLab/NEO-Omni.git
cd NEO-Omni
python -m pip install -r requirements.txt
python -m examples.infer --help
```

**Running inference requires a local checkpoint.** Set `MODEL` to an unpacked 2B or 9B checkpoint and replace the example media paths with your own files. The loader does not download weights.

```bash
export MODEL=checkpoints/NEO-Omni-2B
python -m examples.infer --checkpoint "$MODEL" --audio speech.wav \
    --question "Transcribe the speech in this audio."
```

To ask about a video and its soundtrack together, pass the video file directly:

```python
import os
from neo_omni import NeoOmni

model = NeoOmni.from_pretrained(os.environ["MODEL"], device="cuda")
result = model.generate(
    "What happens on screen when the music stops?",
    video="scene.mp4",
    max_new_tokens=512,
)
print(result["prediction"])
```

The [inference guide](INFERENCE.md) covers checkpoint layout, images, multiple audio clips, silent video, separate audio tracks, and reasoning modes.

## Evaluation

The [benchmark runner](benchmarks/run.py) supports the 5 audio and 6 audio-video benchmarks in [Results](#results), plus LibriSpeech and MMLU-Redux. Install the evaluation dependencies and run the tests without a checkpoint or datasets:

```bash
python -m pip install -r benchmarks/requirements.txt
python -m unittest discover -s tests -v
```

With `MODEL` set and MMAU downloaded separately, check two examples before running the full split:

```bash
python -m benchmarks.run mmau --checkpoint "$MODEL" \
    --data data/MMAU-test-mini --output outputs/mmau-check.jsonl --limit 2
```

See the [evaluation guide](benchmarks/README.md) for dataset layouts, decoding settings, and metrics. **Big Bench Audio**, **MER-UniBench**, and the open-ended and instruction-following questions in **MMAU-Pro** require separate judging. The runner exports predictions locally. Strict automatic scores may differ from the reviewed results below.

## Architecture

<p align="center">
  <img src="https://raw.githubusercontent.com/BeierLab/NEO-Omni/project-page/assets/overview.png" width="100%" alt="Audio, visual patches, and text enter a single NEO-Omni backbone as an interleaved sequence.">
</p>

- **One backbone.** Lightweight embedding layers map audio, visual patches, and words into the same token space without separate pretrained audio or vision encoders.
- **A shared timeline.** NEO-Omni interleaves video frames with the corresponding audio segments. Native RoPE gives synchronized inputs the same temporal position while preserving spatial information.
- **Three training stages.** Training progresses from speech recognition and translation to general audio and audio-video understanding, followed by supervised fine-tuning. The training data comprises an estimated 80.81B additional tokens.

## Results

Across 11 benchmarks, **NEO-Omni-9B** outperforms Gemma 4 12B Unified on **10 of 11** and gains **8.34 points** on average. Both variants surpass Gemma on all six audio-video benchmarks. The 9B model also outperforms Qwen3-Omni-30B-A3B on four of those six.

| Model | Audio (5) | Audio-video (6) | Overall (11) |
| :--- | ---: | ---: | ---: |
| **NEO-Omni-9B** | **61.61** | **58.08** | **59.68** |
| **NEO-Omni-2B** | **56.33** | **56.20** | **56.26** |
| Gemma 4 12B Unified | 57.33 | 46.35 | 51.34 |
| Qwen3-Omni-30B-A3B | 70.78 | 57.00 | 63.26 |
| MiniCPM-o 4.5 | 63.61 | 61.09 | 62.24 |

Each benchmark contributes equally to the overall mean. Higher scores are better.

<details>
<summary><strong>Audio understanding</strong></summary>

| Benchmark | NEO-Omni-2B | NEO-Omni-9B |
| :--- | ---: | ---: |
| MMAU | 73.40 | 75.50 |
| MMAU-Pro | 52.08 | 56.27 |
| MMAR | 52.80 | 56.80 |
| MMSU | 54.38 | 59.98 |
| Big Bench Audio (speech-to-text) | 49.00 | 59.50 |

</details>

<details>
<summary><strong>Audio-video understanding</strong></summary>

| Benchmark | NEO-Omni-2B | NEO-Omni-9B |
| :--- | ---: | ---: |
| Daily-Omni | 70.68 | 73.18 |
| Video-Holmes | 56.23 | 56.61 |
| WorldSense | 45.62 | 45.68 |
| JointAVBench | 56.89 | 62.25 |
| OmniVideoBench | 36.20 | 37.60 |
| MER-UniBench | 71.57 | 73.15 |

</details>

## Citation

```bibtex
@misc{wang_neo_omni,
  title  = {From Pixels to Sounds -- Towards Native Omni-Modal Understanding},
  author = {Wang, Ningning and Han, Zhiyuan and Tong, Wenwen and Guo, Hewei
            and Diao, Haiwen and Wang, Jiahao and Lu, Lewei and Liu, Ziwei
            and Zhu, Beier and Yang, Xun},
  url    = {https://github.com/BeierLab/NEO-Omni}
}
```
