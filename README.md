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
  <a href="https://beierlab.github.io/NEO-Omni/"><img alt="Project Page" src="https://img.shields.io/badge/Project%20Page-155AEC?style=flat-square&amp;logo=googlechrome&amp;logoColor=white"></a>
  <a href="https://arxiv.org/abs/2612.46057"><img alt="arXiv:2612.46057" src="https://img.shields.io/badge/arXiv-2612.46057-B31B1B?style=flat-square&amp;logo=arxiv&amp;logoColor=white"></a>
  <a href="https://huggingface.co/nn-wang/Neo-Omni-v1-1226-2B"><img alt="Hugging Face 2B" src="https://img.shields.io/badge/Hugging%20Face-2B-2457A7?style=flat-square&amp;logo=huggingface&amp;logoColor=FFD21E"></a>
  <a href="https://huggingface.co/nn-wang/Neo-Omni-v1-1226-9B"><img alt="Hugging Face 9B" src="https://img.shields.io/badge/Hugging%20Face-9B-2457A7?style=flat-square&amp;logo=huggingface&amp;logoColor=FFD21E"></a>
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

Try **NEO-Omni-9B** in the [live demo](https://beierlab.github.io/NEO-Omni/#demo), or run either checkpoint locally with the [inference code](neo_omni/).

## Quick start

Use Python 3.12 and a CUDA GPU with BF16 support. For video, install FFmpeg 6 or newer with both `ffmpeg` and `ffprobe` on your PATH.

```bash
git clone https://github.com/BeierLab/NEO-Omni.git
cd NEO-Omni
python -m pip install -r requirements.txt
python -m examples.infer --help
```

Download the 2B checkpoint with the Hugging Face CLI, or set `SIZE=9B` for the larger model. The model loader reads local files only. Replace the example media paths with your own files.

```bash
SIZE=2B
export MODEL="checkpoints/NEO-Omni-$SIZE"
hf download "nn-wang/Neo-Omni-v1-1226-$SIZE" --local-dir "$MODEL"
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

The [benchmark runner](benchmarks/run.py) supports the 4 audio and 6 audio-video benchmarks in [Results](#results). See the [evaluation guide](benchmarks/README.md) for additional tasks. Install the evaluation dependencies and run the tests without a checkpoint or datasets:

```bash
python -m pip install -r benchmarks/requirements.txt
python -m unittest discover -s tests -v
```

With `MODEL` set and MMAU downloaded separately, check two examples before running the full split:

```bash
python -m benchmarks.run mmau --checkpoint "$MODEL" \
    --data data/MMAU-test-mini --output outputs/mmau-check.jsonl --limit 2
```

The runner exports predictions locally. **MER-UniBench** and the open-ended and instruction-following parts of **MMAU-Pro** require separate judging. Strict automatic scores may differ from the reviewed results below.

## Architecture

<p align="center">
  <img src="https://raw.githubusercontent.com/BeierLab/NEO-Omni/project-page/assets/overview.png" width="100%" alt="Audio, visual patches, and text enter a single NEO-Omni backbone as an interleaved sequence.">
</p>

- **One backbone.** Lightweight embedding layers map audio, visual patches, and words into the same token space without separate pretrained audio or vision encoders.
- **A shared timeline.** NEO-Omni interleaves video frames with the corresponding audio segments. Native RoPE gives synchronized inputs the same temporal position while preserving spatial information.
- **Three training stages.** Training progresses from speech recognition and translation to general audio and audio-video understanding, followed by supervised fine-tuning. The training data comprises an estimated 80.81B additional tokens.

## Results

**NEO-Omni-9B** outperforms Gemma 4 12B Unified on **all 10 benchmarks** by an average of **9.58 points**. **NEO-Omni-2B** leads on **8 of 10**, with an average gain of **6.86 points** across the full set. Both variants outperform Gemma on all 6 audio-video benchmarks.

| Model | Audio (4) | Audio-video (6) | Overall (10) |
| :--- | ---: | ---: | ---: |
| **NEO-Omni-9B** | 62.14 | 58.08 | 59.70 |
| **NEO-Omni-2B** | 58.17 | 56.20 | 56.99 |
| Gemma 4 12B Unified | 55.79 | 46.35 | 50.12 |
| Qwen3-Omni-30B-A3B | 68.53 | 57.00 | 61.61 |
| MiniCPM-o 4.5 | 58.32 | 61.09 | 59.98 |
| Qwen2.5-Omni-7B | 59.63 | 49.66 | 53.65 |

Each of the 10 benchmarks has equal weight. We calculate means and differences before rounding to two decimal places. MER-UniBench counts as one benchmark and reports the mean across its nine subsets.

On audio-video understanding, NEO-Omni-9B outperforms Qwen3-Omni-30B-A3B on **4 of 6** benchmarks, averaging **58.08 vs. 57.00**. The 9B and 2B variants rank first and second on MER-UniBench among the models in the paper.

<details>
<summary><strong>Audio understanding</strong></summary>

| Benchmark | NEO-Omni-2B | NEO-Omni-9B |
| :--- | ---: | ---: |
| MMAU | 73.40 | 75.50 |
| MMAU-Pro | 52.08 | 56.27 |
| MMAR | 52.80 | 56.80 |
| MMSU | 54.38 | 59.98 |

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
@misc{wang2026pixelssoundsnative,
  title={From Pixels to Sounds -- Towards Native Omni-Modal Understanding},
  author={Ningning Wang and Zhiyuan Han and Wenwen Tong and Hewei Guo
          and Haiwen Diao and Jiahao Wang and Lewei Lu and Ziwei Liu
          and Beier Zhu and Xun Yang},
  year={2026},
  eprint={2612.46057},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2612.46057},
}
```
